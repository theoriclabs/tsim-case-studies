"""Tinker CISPO / TRLOO training for the later preregistered phases."""

from __future__ import annotations

import argparse
import asyncio
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics
import time
from uuid import uuid4

import tinker
from tinker.lib.retry_handler import RetryConfig

from .config import (GROUP_SIZE, KL, LR, PROMPTS_PER_STEP, RANK, RESULTS, ROOT, SAVE_EVERY,
                     SEED, BudgetExceeded, BudgetLedger, append_jsonl, load_locked, lock_json,
                     progress, reward, tinker_run_lock, tsim_event_launch_floor_us)
from .dataset.build_kernelbench_raw import MANIFEST
from .env.kernel_rl_env import KernelEnv, RolloutInfrastructureError, episode_record, joined_gather, rollout
from .modal_billing import h200_usage
from .preflight import get_bank_key, parse_cached_images, read_hosted_tsim
from .tinker_policy import TinkerPolicy, available_model, cispo_datum, sampling_client


def returns(turn1, turn2):
    r1 = reward(turn1["status"], turn1.get("speedup_vs_ref"))
    r2 = reward(turn2["status"], turn2.get("speedup_vs_ref"))
    return (None if r1 is None else 0.3 * r1 + 0.7 * max(r1, r2 if r2 is not None else r1), r2)


def trloo(group):
    valid = [v for v in group if v is not None]
    if len(valid) < 2 or max(valid) == min(valid):
        return [0.0] * len(group)
    total = sum(valid)
    return [v - (total - v) / (len(valid) - 1) if v is not None else 0.0 for v in group]


async def training_batch(episodes, reference_sampler):
    pending = []
    for group in episodes:
        outcome = [returns(ep["turn1"], ep["turn2"]) for ep in group]
        for i, tag in enumerate(("sample1", "sample2")):
            rt = [p[i] for p in outcome]
            adv = trloo(rt)
            if not any(adv):
                continue
            for ep, a, r in zip(group, adv, rt, strict=True):
                if r is not None:
                    pending.append((ep[tag], a))

    sem = asyncio.Semaphore(12)

    async def prepare(sample, advantage):
        async with sem:
            base = await reference_sampler.compute_logprobs(
                tinker.ModelInput.from_ints(sample.prompt + sample.tokens),
                prompt_logprobs_last_n=len(sample.tokens),
            )
        return cispo_datum(sample, advantage, base, KL)

    return await joined_gather(*(prepare(*item) for item in pending))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def tasks_for_attempt(tasks, attempt):
    offset = (attempt - 1) * PROMPTS_PER_STEP
    return [tasks[(offset + i) % len(tasks)] for i in range(PROMPTS_PER_STEP)]


def latest_optimizer_state(rows):
    return next((r for r in reversed(rows) if r.get("state_path")), None)


def sampler_milestone(step, iso_step):
    return step % SAVE_EVERY == 0 or step in (45, 55, iso_step)


async def prune_recoveries(journal, rest, retry, run_id):
    live = {}
    for row in read_jsonl(journal):
        if row["name"] in {"recovery-a", "recovery-b"}:
            path = row["state_path"]
            if not path.startswith("tinker://") or path.split("/")[3:] != ["weights", f"{run_id}-{row['name']}"]:
                raise ValueError("rolling recovery path does not belong to this run")
            live.pop(path, None)
            live[path] = row
        elif row["name"] == "prune-recovery":
            live.pop(row["pruned_path"], None)
    if not live:
        return
    _, newest = live.popitem()
    for path in live:
        async def delete():
            try:
                await rest.delete_checkpoint_from_tinker_path(path)
            except tinker.APIStatusError as exc:
                if exc.status_code != 404:
                    raise

        await retry(delete, "prune-recovery")
        append_jsonl(journal, {"name": "prune-recovery", "step": newest["step"],
                              "pruned_path": path, "kept_path": newest["state_path"]})


def turn_metrics(rows):
    valid = [r for r in rows if r["status"] != "infra_error"]
    rewards = [reward(r["status"], r.get("speedup_vs_ref")) for r in valid]
    rewards = [r for r in rewards if r is not None]
    positive = [r["speedup_vs_ref"] for r in valid if r["correct"]]
    n = len(valid)
    return {
        "mean_reward": statistics.mean(rewards) if rewards else None,
        "compile_rate": sum(r["compiled"] for r in valid) / n if n else None,
        "fast0": len(positive) / n if n else None,
        **{name: sum(x > cut for x in positive) / n if n else None
           for name, cut in (("fast1", 1), ("fast15", 1.5), ("fast2", 2))},
        "geomean_passing": statistics.geometric_mean(positive) if positive else None,
    }


def sampling_metrics(events):
    return {"tinker_429_count": sum(e["status"] == 429 for e in events),
            "tinker_wait_s": sum(e.get("wait_s", 0.0) for e in events),
            "tinker_queue_wait_s": sum(e.get("queue_wait_s", 0.0) for e in events),
            "tinker_api_wall_s": sum(e.get("api_wall_s", 0.0) for e in events)}


def evaluation_metrics(timing):
    cvs = timing.pop("timing_cvs", [])
    return {"ima_crash_count": 0, "timing_cv_flagged_count": 0,
            "turn1_unique_ratio": None, "turn2_unique_ratio": None, **timing,
            "timing_cv_median": statistics.median(cvs) if cvs else None, "timing_cv_count": len(cvs)}


def record_rollouts(out, step, attempt, groups):
    # A gzip member per batch keeps exact candidate sources available for replay.
    with gzip.open(out / "rollouts.jsonl.gz", "at", compresslevel=4, encoding="utf-8") as file:
        for group in groups:
            for ep in group:
                for index in (1, 2):
                    row = ep[f"turn{index}"]
                    record = {"step": step, "attempt": attempt, "task": ep["task"]["id"], "turn": index,
                              "source": ep[f"sample{index}"].text,
                              "reward": reward(row["status"], row.get("speedup_vs_ref")),
                              **{key: value for key, value in row.items() if key not in {"readyz", "checks"}}}
                    file.write(json.dumps(record, allow_nan=False) + "\n")


def transient(exc):
    return (isinstance(exc, (RolloutInfrastructureError, tinker.APIConnectionError, TimeoutError, ConnectionError))
            or isinstance(exc, tinker.APIStatusError) and (exc.status_code in {408, 409, 429} or exc.status_code >= 500))


def finite_metrics(metrics):
    result = dict(metrics or {})
    if any(not math.isfinite(value) for value in result.values()):
        raise FloatingPointError("Tinker returned nonfinite training metrics")
    return result


def display(value):
    return "—" if value is None else f"{value:.3f}"


async def train(args):
    from .env.modal_runtime import ModalPool

    manifest, manifest_hash = load_locked(MANIFEST)
    preflight, preflight_hash = load_locked(RESULTS / "phase0_preflight.json")
    binaries, _ = load_locked(ROOT / ".cache" / "baseline_programs.json")
    base_path = RESULTS / "phase1_base_eval.json"
    base, _ = load_locked(base_path) if base_path.exists() else ({}, None)
    if not all(r["manifest_sha256"] == manifest_hash for r in (preflight, binaries)) or (
        base and base["manifest_sha256"] != manifest_hash
    ):
        raise ValueError("training artifacts disagree on the manifest")
    bank = get_bank_key()
    bank_digest = sha256(bank.encode()).hexdigest()
    if preflight.get("bank_sha256", bank_digest) != bank_digest:
        raise ValueError("The expected-output bank key differs from preflight")
    hosted = args.hosted_tsim
    backend_identity = preflight.get("tsim_backend")
    if args.arm != "modal_h200":
        identity = await hosted.identify() if hosted else None
        if identity != backend_identity:
            raise ValueError("TSim backend must match the frozen preflight; recalibrate after a backend change")
    deferred = base.get("status") != "ok"
    if preflight["status"] != "ok" or (deferred and not (args.allow_deferred_base_eval and args.arm == "tsim_parity")):
        raise ValueError("training requires verified preflight and an explicit Arm 2a base-eval deferral")
    if args.resume_dir:
        out = args.resume_dir.resolve()
        metadata, _ = load_locked(out / "run.json")
        if (metadata["arm"], metadata["manifest_sha256"], metadata["preflight_sha256"]) != (args.arm, manifest_hash, preflight_hash):
            raise ValueError("resume directory does not match this arm and frozen calibration")
        if args.budget_usd > metadata["budget_usd"] or args.max_wall_hours > metadata["max_wall_hours"]:
            raise ValueError("resume exceeds the run's original budget or wall clock cap")
        run_id = metadata["run_id"]
        latest = latest_optimizer_state(read_jsonl(out / "checkpoints.jsonl"))
        if latest is None:
            raise ValueError("resume directory has no optimizer checkpoint")
        step, attempts = latest["step"], latest["attempts"]
        if latest.get("step_metrics") and not any(r.get("step") == step and r.get("datums", 0)
                                                  for r in read_jsonl(out / "steps.jsonl")):
            append_jsonl(out / "steps.jsonl", latest["step_metrics"])
    else:
        run_id = uuid4().hex[:12]
        out = RESULTS / f"{args.arm}-{run_id}"
        metadata = {"run_id": run_id, "arm": args.arm, "manifest_sha256": manifest_hash,
                    "preflight_sha256": preflight_hash, "tsim_backend": backend_identity,
                    "base_eval_deferred": deferred,
                    "started_at": time.time(), "budget_usd": args.budget_usd,
                    "max_wall_hours": args.max_wall_hours, "max_steps": args.max_steps,
                    "iso_checkpoint_step": args.iso_checkpoint_step, "seed": SEED}
        latest = None
        step = attempts = 0

    default_log = {"modal_h200": "arm1_progress.log", "tsim_parity": "arm2a_progress.log"}
    if args.progress_log:
        metadata["progress_log"] = args.progress_log
    filename = metadata.get("progress_log", default_log.get(args.arm, f"{args.arm}_progress.log"))

    def log(message):
        progress(message, filename=filename)

    def wall():
        return time.time() - metadata["started_at"]

    deadline = asyncio.get_running_loop().time() + args.max_wall_hours * 3600 - wall()
    work_deadline = deadline - min(120.0, args.max_wall_hours * 360)
    if asyncio.get_running_loop().time() >= work_deadline:
        raise ValueError("the run's wall clock cap leaves no time for training and checkpointing")
    async with asyncio.timeout_at(work_deadline):
        model = await available_model()
        if metadata.get("model", model) != model:
            raise ValueError("resume model differs from the saved run")
        metadata["model"] = model
        lock_json(out / "run.json", metadata)
        log(f"Arm {args.arm} run {run_id} at step={step} attempt={attempts} concurrency={args.concurrency} directory={out.name}")
        service = tinker.ServiceClient()
        rest = tinker.RestClient()
        training = (await service.create_training_client_from_state_with_optimizer(latest["state_path"], base_model=model)
                    if latest else await service.create_lora_training_client(base_model=model, rank=RANK, seed=SEED))
        base_sampler = await sampling_client(service, model)
    ledger = BudgetLedger(out / "budget_ledger.jsonl", args.budget_usd, args.arm)
    field = "baseline_h200_us" if args.arm == "modal_h200" else "baseline_tsim_us"
    backend = "h200" if args.arm == "modal_h200" else "tsim"
    launch_floor_us = (
        tsim_event_launch_floor_us(preflight["baselines"], manifest["tasks"])
        if backend == "tsim" else 0.0
    )
    if metadata.get("tsim_launch_floor_us") is None:
        metadata["tsim_launch_floor_us"] = launch_floor_us
        lock_json(out / "run.json", metadata)
    else:
        launch_floor_us = float(metadata["tsim_launch_floor_us"])
    tasks = [t for t in manifest["tasks"] if t["split"] == "train"]
    validation = [t for t in manifest["tasks"] if t["split"] == "val"]
    random.Random(SEED).shuffle(tasks)
    reason = "step_limit"
    last_step_metrics = None
    uncertain_update = False
    journal = out / "checkpoints.jsonl"

    async def retry(call, label, recover=None):
        for trial in range(1, 4):
            try:
                return await call()
            except Exception as exc:
                if not transient(exc):
                    raise
                log(f"retry stage={label} step={step} attempt={attempts} try={trial}/3 error={type(exc).__name__}")
                if recover:
                    await recover()
                if trial == 3:
                    raise
                await asyncio.sleep(2**trial)

    async def save_optimizer(label, *, metrics=None):
        nonlocal latest
        state = await retry(lambda: training.save_state(f"{run_id}-{label}", overwrite=True), "checkpoint-state")
        row = {"step": step, "attempts": attempts, "name": label, "state_path": state.path, "wall_s": wall()}
        if metrics is not None:
            row["step_metrics"] = metrics
        append_jsonl(journal, row)
        latest = row
        log(f"checkpoint step={step} attempt={attempts} name={label}")

    async def save_sampler(label):
        for row in reversed(read_jsonl(journal)):
            if row["step"] == step and row["name"] == label and row.get("sampler_path"):
                return row["sampler_path"]
        weights = await retry(lambda: training.save_weights_for_sampler(f"{run_id}-{label}"), "checkpoint-sampler")
        append_jsonl(journal, {"step": step, "attempts": attempts, "name": label,
                              "sampler_path": weights.path, "wall_s": wall()})
        log(f"sampler checkpoint step={step} attempt={attempts} name={label}")
        return weights.path

    async def make_policy():
        client = await training.save_weights_and_get_sampling_client(
            retry_config=RetryConfig(enable_retry_logic=False, progress_timeout=180),
        )
        return TinkerPolicy(client, concurrency=args.concurrency)

    async def validate(env, sampler_path):
        if any(row["step"] == step for row in read_jsonl(out / "validation_metrics.jsonl")):
            return
        started = time.monotonic()
        started_at = time.time()
        client = await retry(lambda: sampling_client(service, model, model_path=sampler_path), "validation-sampler")
        policy = TinkerPolicy(client, concurrency=args.concurrency)
        pending, timing = {}, {}
        batch = [(task, 1, 0.0, SEED + i) for i, task in enumerate(validation)]
        groups = await retry(lambda: rollout(env, policy, batch, resume=dict(pending), save=pending.__setitem__,
                                             timing=timing), "validation")
        rows = [episode_record(group[0]) for group in groups]
        for row in rows:
            append_jsonl(out / "validation.jsonl", {"step": step, **row})
        result = {"step": step, "wall_s": wall(), "step_wall_s": time.monotonic() - started,
                  "turn1": turn_metrics([r["turn1"] for r in rows]),
                  "turn2": turn_metrics([r["turn2"] for r in rows]), **evaluation_metrics(timing),
                  **ledger.spend_since(started_at),
                  **sampling_metrics(policy.events), "budget": ledger.totals()}
        append_jsonl(out / "validation_metrics.jsonl", result)
        log_status(log, "val", result, result["turn1"], result["turn2"])

    async def restore():
        nonlocal training, uncertain_update
        training = await retry(lambda: service.create_training_client_from_state_with_optimizer(
            latest["state_path"], base_model=model), "restore-optimizer-state")
        uncertain_update = False

    async def train_step(env):
        nonlocal step, attempts, last_step_metrics, uncertain_update
        started = time.monotonic()
        started_at = time.time()
        attempts += 1
        policy = await retry(make_policy, "training-sampler")
        batch = [(task, GROUP_SIZE, .9, SEED + attempts * 100 + i * GROUP_SIZE)
                 for i, task in enumerate(tasks_for_attempt(tasks, attempts))]
        pending, timing = {}, {}
        groups = None
        data = []
        train_s = 0.0
        lr = LR * min(1.0, (step + 1) / 5)
        loss, optimizer = {}, {}
        error = None
        try:
            groups = await retry(lambda: rollout(env, policy, batch, resume=dict(pending), save=pending.__setitem__,
                                                 timing=timing), "training-rollout")
            record_rollouts(out, step + 1, attempts, groups)
            then = time.monotonic()
            try:
                data = await retry(lambda: training_batch(groups, base_sampler), "reference-logprobs")
                if data:
                    async def update():
                        nonlocal uncertain_update
                        uncertain_update = True
                        backward = await training.forward_backward(data, loss_fn="cispo")
                        metrics = finite_metrics(backward.metrics)
                        if not backward.loss_fn_outputs or not metrics:
                            raise FloatingPointError("Tinker returned no CISPO loss")
                        result = await training.optim_step(tinker.AdamParams(learning_rate=lr, beta1=.9,
                                                                             beta2=.95, eps=1e-8))
                        optimizer_metrics = finite_metrics(result.metrics)
                        uncertain_update = False
                        return metrics, optimizer_metrics

                    try:
                        loss, optimizer = await retry(update, "CISPO-update", recover=restore)
                    except FloatingPointError:
                        await restore()
                        raise
                    step += 1
            finally:
                train_s = time.monotonic() - then
        except (Exception, asyncio.CancelledError) as exc:
            error = exc
        flat = [ep for group in groups or [] for ep in group]
        first, second = [turn_metrics([ep[key] for ep in flat]) for key in ("turn1", "turn2")]
        result = {"step": step, "attempt": attempts, "wall_s": wall(), "step_wall_s": time.monotonic() - started,
                  "tinker_sample_s": 0.0, "env_eval_s": 0.0, "refusal_count": 0, "infra_error_count": 0,
                  "rollouts_evaluated": 0, "oracle_requests": 0, **evaluation_metrics(timing),
                  **ledger.spend_since(started_at),
                  "tinker_train_s": train_s, "lr": lr, "datums": len(data),
                  **{f"{key}_t{turn}": value for turn, stats in ((1, first), (2, second)) for key, value in stats.items()},
                  **sampling_metrics(policy.events), "budget": ledger.totals(), "loss": loss,
                  "optimizer": optimizer, "discarded": not data and error is None,
                  "updated": bool(loss) and error is None}
        if error is not None:
            result["error_type"] = type(error).__name__
        if result["updated"]:
            last_step_metrics = result
            await save_optimizer(f"recovery-{'ab'[step % 2]}", metrics=result)
        append_jsonl(out / "steps.jsonl", result)
        log_status(log, "train" if result["updated"] else "attempt", result, first, second)
        if result["updated"]:
            await prune_recoveries(journal, rest, retry, run_id)
        if error is not None:
            raise error
        return result

    async def finish(env):
        await save_optimizer("final", metrics=last_step_metrics)
        label = f"step-{step:04d}" if sampler_milestone(step, args.iso_checkpoint_step) else "final"
        sampler_path = await save_sampler(label)
        append_jsonl(journal, {**latest, "sampler_path": sampler_path})
        if reason in {"step_limit", "wall_limit"}:
            await validate(env, sampler_path)

    async def checkpoint_and_validate(env):
        sampler_path = await save_sampler(f"step-{step:04d}")
        if step % SAVE_EVERY == 0:
            await validate(env, sampler_path)

    async def anchor_billing():
        if args.arm != "modal_h200":
            return
        app_ids = {row["app_id"] for row in read_jsonl(out / "modal_apps.jsonl")}
        for trial in range(1, 4):
            try:
                usage = await h200_usage(metadata["started_at"], app_ids, run_id)
                ledger.anchor_h200_usage(step=step, **usage)
                log(f"provider usage step={step} observed_usd={usage['observed_usd']} covered_usd={usage['covered_usd']}")
                if float(ledger.totals()["phase_liability_usd"]) >= args.budget_usd * .97:
                    raise BudgetExceeded("H200 would reach 97% of its budget")
                return
            except BudgetExceeded:
                raise
            except Exception as exc:
                log(f"provider usage retry step={step} try={trial}/3 error={type(exc).__name__}")
                if trial < 3:
                    await asyncio.sleep(2**trial)

    async def work(env):
        nonlocal reason
        await prune_recoveries(journal, rest, retry, run_id)
        if latest is None:
            await save_optimizer("recovery-a")
        if sampler_milestone(step, args.iso_checkpoint_step):
            await checkpoint_and_validate(env)
            if step % SAVE_EVERY == 0:
                await anchor_billing()
        while step < args.max_steps:
            row = await train_step(env)
            if row["updated"] and sampler_milestone(step, args.iso_checkpoint_step):
                await checkpoint_and_validate(env)
            if args.arm == "modal_h200" and (row["updated"] and step % SAVE_EVERY == 0 or
                                               float(row["budget"]["phase_liability_usd"]) >= args.budget_usd * .85):
                await anchor_billing()
            if args.arm == "tsim_parity" and step <= 1 and args.concurrency > 8 and row["tinker_429_count"] >= 3:
                reason = "sampling_rate_limit"
                return

    try:
        async with ModalPool(ledger, backends=("nvcc", backend), cached_images=args.cached_images,
                             h200_queue_grace_s=300 if backend == "h200" else 0,
                             strict_h200_errors=False, experiment_run_id=run_id, hosted_tsim=hosted) as pool:
            append_jsonl(out / "modal_apps.jsonl", {"app_id": pool.app_id, "time": time.time()})
            env = KernelEnv(pool, args.arm, {k: v[field] for k, v in preflight["baselines"].items()},
                            binaries["programs"], bank, manifest_sha256=manifest_hash,
                            expected={k: v["h200"].get("expected_sha256") for k, v in preflight["baselines"].items()},
                            refusals_path=out / "refusals.jsonl", launch_floor_us=launch_floor_us)
            try:
                async with asyncio.timeout_at(work_deadline):
                    await work(env)
            except BudgetExceeded:
                reason = "budget_limit"
            except TimeoutError:
                reason = "wall_limit" if asyncio.get_running_loop().time() >= work_deadline else "transient_exhausted"
            except (KeyboardInterrupt, asyncio.CancelledError):
                reason = "interrupted"
            except Exception as exc:
                if isinstance(exc, tinker.RequestFailedError) and "Free checkpoint storage limit reached" in str(exc):
                    reason = "checkpoint_storage_limit"
                else:
                    reason = "transient_exhausted" if transient(exc) else type(exc).__name__
                log(f"training stop step={step} attempt={attempts} reason={reason}")
            if reason != "checkpoint_storage_limit":
                try:
                    async with asyncio.timeout_at(deadline):
                        if uncertain_update:
                            await restore()
                        await finish(env)
                except (BudgetExceeded, TimeoutError) as exc:
                    log(f"final checkpoint or validation reached {type(exc).__name__}")
    except Exception as exc:
        reason = type(exc).__name__ if reason == "step_limit" and step < args.max_steps else reason
        log(f"training supervisor exit reason={type(exc).__name__}")
    finally:
        result = {"step": step, "attempts": attempts, "reason": reason, "wall_s": wall(), "budget": ledger.totals()}
        lock_json(out / "run_result.json", result)
        log(f"run stopped step={step} attempt={attempts} reason={reason} wall_s={wall():.1f} usd={result['budget']['phase_metered_usd']}")


def log_status(log, label, row, first, second):
    log(f"{label} step={row['step']} attempt={row.get('attempt', '—')} "
        f"mean_r1={display(first['mean_reward'])} mean_r2={display(second['mean_reward'])} "
        f"compile={display(second['compile_rate'])} fast0={display(second['fast0'])} fast1={display(second['fast1'])} "
        f"fast15={display(second['fast15'])} fast2={display(second['fast2'])} "
        f"geomean={display(second['geomean_passing'])} refusals={row.get('refusal_count', 0)} "
        f"infra={row.get('infra_error_count', 0)} 429s={row['tinker_429_count']} "
        f"ima={row['ima_crash_count']} cv={display(row['timing_cv_median'])} cv_flags={row['timing_cv_flagged_count']} "
        f"t1_uniq={display(row.get('turn1_unique_ratio'))} t2_uniq={display(row.get('turn2_unique_ratio'))} "
        f"active_usd={float(row['active_usd']):.4f} dwell_usd={float(row['dwell_usd']):.4f} "
        f"wall_s={row['wall_s']:.1f} step_s={row['step_wall_s']:.1f} sample_s={row.get('tinker_sample_s', 0):.1f} "
        f"eval_s={row.get('env_eval_s', 0):.1f} train_s={display(row.get('tinker_train_s'))} "
        f"datums={row.get('datums', '—')} loss={display(row.get('loss', {}).get('loss:sum'))} "
        f"usd={row['budget']['phase_metered_usd']} liability_usd={row['budget']['phase_liability_usd']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("modal_h200", "tsim_parity", "tsim_stalls"), required=True)
    parser.add_argument("--budget-usd", type=float, required=True)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--max-wall-hours", type=float, default=8)
    parser.add_argument("--iso-checkpoint-step", type=int)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--progress-log", metavar="FILENAME", help="write progress to this log in the results directory")
    parser.add_argument("--allow-deferred-base-eval", action="store_true")
    parser.add_argument("--concurrency", type=int, choices=(8, 12, 16), default=16)
    parser.add_argument("--cached-image", action="append", default=[], metavar="BACKEND=im-ID")
    parser.add_argument("--hosted-tsim", action="store_true", help="use TSIM_API_KEY and the hosted H200 oracle")
    parser.add_argument("--execute-training", action="store_true",
                        help="enable a later training phase after supervisor approval")
    args = parser.parse_args()
    if not args.execute_training:
        parser.error("training requires --execute-training")
    if not (0 < args.budget_usd <= 50 and args.max_steps > 0 and 0 < args.max_wall_hours <= 8):
        parser.error("invalid budget, step limit, or wall clock limit")
    if args.progress_log and (Path(args.progress_log).name != args.progress_log or not args.progress_log.endswith(".log")):
        parser.error("--progress-log must be a .log filename")
    if args.hosted_tsim and args.arm == "modal_h200":
        parser.error("--hosted-tsim is for the virtual arms")
    backends = {"nvcc", "h200" if args.arm == "modal_h200" else "tsim"}
    if args.hosted_tsim:
        backends.remove("tsim")
    args.cached_images = parse_cached_images(parser, args.cached_image, backends)
    args.hosted_tsim = read_hosted_tsim(parser) if args.hosted_tsim else None
    with tinker_run_lock():
        asyncio.run(train(args))


if __name__ == "__main__":
    main()
