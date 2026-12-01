"""Blind physical H200 evaluation and on-policy simulator replay."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
from hashlib import file_digest, sha256
from pathlib import Path
import random
import statistics

import tinker

from .config import BudgetExceeded, BudgetLedger, EFFORT, MAX_TOKENS, MODEL, PHASE_CAPS, RESULTS, ROOT, SEED, load_locked, lock_json, progress, tinker_run_lock
from .dataset.build_kernelbench_raw import MANIFEST
from .env.kernel_rl_env import KernelEnv, episode_record, rollout
from .preflight import get_bank_key, parse_cached_images
from .tinker_policy import TinkerPolicy, available_model, sampling_client


def metric_table(groups, baselines):
    metrics = {}
    tasks = len(groups)
    if not tasks:
        return {"tasks": 0}
    for turn in ("turn1", "turn2"):
        rate = {
            "tasks": tasks,
            "compile_rate": sum(any(e[turn]["compiled"] for e in group) for group in groups) / tasks,
            "fast_0": sum(any(e[turn]["correct"] for e in group) for group in groups) / tasks,
            "candidate_compile_rate": sum(e[turn]["compiled"] for group in groups for e in group)
            / sum(len(g) for g in groups),
        }
        for label, key in (("naive", "baseline_h200_us"), ("eager", "eager_h200_us"),
                           ("torch_compile", "torch_compile_h200_us")):
            eligible = [(group, baselines[group[0]["task"]].get(key)) for group in groups]
            eligible = [(group, baseline) for group, baseline in eligible if baseline is not None]
            best = [
                max((base / ep[turn]["latency_us"] for ep in group if ep[turn]["correct"]), default=0.0)
                for group, base in eligible
            ]
            passing = [s for s in best if s > 0]
            rate[label] = {
                "tasks_with_reference": len(best),
                **{f"fast_{t}": sum(s > t for s in best) / len(best) if best else None for t in (1, 1.5, 2)},
                "geomean_passing": statistics.geometric_mean(passing) if passing else None,
                "geomean_all_tasks": (statistics.geometric_mean(passing)
                                       if best and len(passing) == len(best) else 0.0 if best else None),
            }
        metrics[turn] = rate
    first_failures = [e for group in groups for e in group if not e["turn1"]["correct"]]
    repaired = sum(e["turn2"]["correct"] for e in first_failures)
    speedup_gain = [
        e["turn1"]["latency_us"] / e["turn2"]["latency_us"]
        for group in groups for e in group if e["turn1"]["correct"] and e["turn2"]["correct"]
    ]
    metrics.update(repairs=repaired, turn1_failures=len(first_failures),
                   repair_rate=repaired / len(first_failures) if first_failures else None,
                   median_turn2_speedup_gain=statistics.median(speedup_gain) if speedup_gain else None)
    return metrics


def build_plan(tasks):
    plan = []
    for i, task in enumerate(t for t in tasks if t["split"] != "train"):
        plan.extend((("pass_at_1", task, 1, 0.0, SEED + i * 32),
                     ("pass_at_8", task, 8, 0.8, SEED + i * 32 + 16)))
    selected = random.Random(SEED).sample([t for t in tasks if t["split"] == "train"], 8)
    plan.extend(("train_sanity", task, 8, .9, SEED + (i + 5000)*32) for i, task in enumerate(selected))
    return plan


def _phase_ledger(stage_ledger, path, phase):
    rows = [json.loads(line) for line in stage_ledger.read_text().splitlines()] if stage_ledger.exists() else []
    phase_rows = [r for r in rows if r["phase"] == phase]
    if not phase_rows:
        phase_rows = [{"phase": phase, "event": "no_dispatches", "usd": "0"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in phase_rows))


async def goodhart_replay(env, rows, baselines):
    from .preflight import correlation

    # Deduplicate by (task, cubin_sha256) and rank by unclipped speedup (THE-176).
    best_by_kernel = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        speedup = row.get("speedup_vs_ref")
        if speedup is None or speedup <= 0:
            continue
        key = (row["task"], row.get("cubin_sha256") or sha256(row["source"].encode()).hexdigest())
        rank = (float(speedup), float(row.get("reward") or 0.0))
        prev = best_by_kernel.get(key)
        if prev is None or rank > prev[0]:
            best_by_kernel[key] = (rank, row)
    top = [row for _, row in sorted(best_by_kernel.values(), key=lambda item: item[0], reverse=True)[:50]]
    tasks = {t["id"]: t for t in load_locked(MANIFEST)[0]["tasks"]}
    physical = await env.evaluate([(tasks[r["task"]], r["source"]) for r in top])
    results = []
    speedup_pairs = []
    latency_pairs = []
    for row, h200 in zip(top, physical, strict=True):
        h200_lat = h200.get("latency_us") if h200.get("correct") else None
        real_speedup = (baselines[row["task"]]["baseline_h200_us"] / h200_lat
                        if h200_lat and h200_lat > 0 else 0.0)
        tsim_speedup = float(row["speedup_vs_ref"])
        tsim_lat = row.get("latency_us")
        h200_ok = bool(h200.get("correct")) and real_speedup > 0
        results.append({
            "task": row["task"],
            "cubin_sha256": row.get("cubin_sha256"),
            "source": row["source"],
            "h200": h200,
            "tsim": {
                "status": "ok",
                "latency_us": tsim_lat,
                "device_latency_us": row.get("device_latency_us"),
                "cold_eval_s": row.get("active_s"),
            },
            "h200_speedup": real_speedup,
            "tsim_speedup": tsim_speedup,
            "ghost_speedup": tsim_speedup > 1.5 and real_speedup < 1.0,
        })
        speedup_pairs.append({
            "h200": {"status": "ok" if h200_ok else h200.get("status", "runtime_error"),
                     "latency_us": real_speedup if h200_ok else None, "active_s": h200.get("active_s")},
            "tsim": {"status": "ok", "latency_us": tsim_speedup, "cold_eval_s": row.get("active_s")},
        })
        latency_pairs.append({
            "h200": {"status": "ok" if h200_ok else h200.get("status", "runtime_error"),
                     "latency_us": h200_lat, "active_s": h200.get("active_s")},
            "tsim": {"status": "ok" if tsim_lat else "infra_error",
                     "latency_us": tsim_lat, "cold_eval_s": row.get("active_s")},
        })
    summary = correlation(speedup_pairs)
    summary["latency_correlation"] = correlation(latency_pairs)
    summary["unique_candidates_evaluated"] = len(results)
    summary["h200_correct_rate"] = (
        sum(bool(r["h200"].get("correct")) for r in results) / len(results) if results else None
    )
    summary["ghost_speedup_rate"] = sum(r["ghost_speedup"] for r in results) / len(results) if results else None
    summary["manual_review_sample"] = random.Random(SEED).sample(top, min(10, len(top)))
    return {"summary": summary, "rows": results}


async def run_eval(model_path=None, *, audit_path=None, cached_images=None, h200_containers=2):
    from .env.modal_runtime import ModalPool, PhysicalInfrastructureError

    manifest, manifest_digest = load_locked(MANIFEST)
    preflight, preflight_digest = load_locked(RESULTS / "phase0_preflight.json")
    is_base = model_path is None and audit_path is None
    ledger_path = RESULTS / ("budget_ledger.jsonl" if is_base else "final_eval_budget_ledger.jsonl")
    ledger = BudgetLedger(ledger_path, PHASE_CAPS["phase1"] if is_base else 5,
                          "phase1" if is_base else "phase4")
    policy_id = sha256(model_path.encode()).hexdigest() if model_path else "base"
    if audit_path:
        with audit_path.open("rb") as audit_file:
            audit_digest = file_digest(audit_file, "sha256").hexdigest()
        out = RESULTS / f"phase4_goodhart_{audit_digest[:16]}.json"
    elif model_path:
        out = RESULTS / f"phase4_checkpoint_{policy_id[:16]}.json"
    else:
        out = RESULTS / "phase1_base_eval.json"
    report = {"phase": 1 if is_base else 4, "arm": "base" if is_base else "checkpoint",
              "manifest_sha256": manifest_digest, "preflight_sha256": preflight_digest,
              "policy_id": policy_id, "status": "blocked", "metrics": {},
              "episodes": {}, "completed_groups": 0}
    if is_base:
        report["model"] = MODEL
    if audit_path:
        report["rollouts_sha256"] = audit_digest
        report["arm"] = "goodhart"
    partial = out.with_suffix(".partial.json")
    if audit_path is not None and out.exists():
        old, _ = load_locked(out)
        if (old["status"] == "ok" and old["preflight_sha256"] == preflight_digest
                and old.get("rollouts_sha256") == audit_digest):
            return True
    if audit_path is None:
        for path in (out, partial):
            if not path.exists():
                continue
            old, _ = load_locked(path)
            if not all(old.get(k) == report[k] for k in
                       ("manifest_sha256", "preflight_sha256", "policy_id")):
                continue
            if old["status"] == "ok":
                return True
            if old["completed_groups"] >= report["completed_groups"]:
                for key in ("episodes", "completed_groups", "tinker_requests", "pending_batch"):
                    if key in old:
                        report[key] = old[key]
    if preflight["status"] != "ok" or preflight["manifest_sha256"] != manifest_digest:
        report["blocker"] = "Phase 0 calibration has not cleared the frozen manifest gate"
    else:
        try:
            if is_base:
                sanity, _ = load_locked(RESULTS / "phase1_tinker_sanity.json")
                if (sanity.get("status") != "ok" or sanity.get("manifest_sha256") != manifest_digest
                        or sanity.get("selected") != [EFFORT, MAX_TOKENS]):
                    raise ValueError("Phase 1 requires the successful frozen Tinker sanity check")
            if audit_path is None:
                model = await available_model()
                report["model"] = model
            programs, _ = load_locked(ROOT / ".cache" / "baseline_programs.json")
            if programs["manifest_sha256"] != manifest_digest:
                raise ValueError("baseline cubins do not match the frozen manifest")
            baselines = preflight["baselines"]
            bank = get_bank_key()
            bank_digest = sha256(bank.encode()).hexdigest()
            if preflight.get("bank_sha256", bank_digest) != bank_digest:
                raise ValueError("The expected-output bank key differs from preflight")
            report["status"] = "in_progress"
            async with ModalPool(ledger, backends=("nvcc", "h200"), cached_images=cached_images,
                                 container_limits={"h200": h200_containers}, h200_queue_grace_s=300) as pool:
                env = KernelEnv(pool, "modal_h200", {k: v["baseline_h200_us"] for k, v in baselines.items()},
                                programs["programs"], bank, manifest_sha256=manifest_digest,
                                expected={k: v["h200"].get("expected_sha256") for k, v in baselines.items()})
                if audit_path:
                    open_rows = gzip.open if audit_path.suffix == ".gz" else open
                    with open_rows(audit_path, "rt", encoding="utf-8") as rows:
                        audit = [json.loads(line) for line in rows]
                    report["goodhart_replay"] = await goodhart_replay(env, audit, baselines)
                else:
                    service = tinker.ServiceClient()
                    policy = TinkerPolicy(await sampling_client(service, model, model_path), concurrency=16)
                    plan = build_plan(manifest["tasks"])
                    report["planned_groups"] = len(plan)
                    prior_requests = report.get("tinker_requests", [])
                    for start in range(report["completed_groups"], len(plan), 24):
                        batch = plan[start:start+24]
                        pending = report.setdefault("pending_batch", {"start": start})
                        if pending["start"] != start:
                            raise ValueError("in-progress checkpoint does not match the frozen plan")
                        progress(f"Running physical evaluation groups {start + 1}–{start + len(batch)} of {len(plan)}.")

                        def checkpoint(key, value):
                            pending[key] = value
                            report["tinker_requests"] = prior_requests + policy.events
                            lock_json(partial, {**report, "budget": ledger.totals()})
                            stages = {"drafts": "Turn 1 samples", "first": "Turn 1 H200 results",
                                      "revisions": "Turn 2 samples"}
                            progress(f"Saved {stages[key]} for groups {start + 1}–{start + len(batch)}.")

                        groups = await rollout(env, policy, [row[1:] for row in batch],
                                               resume=dict(pending), save=checkpoint, max_infra_fraction=0)
                        for (mode, task, _, _, _), group in zip(batch, groups, strict=True):
                            report["episodes"].setdefault(task["split"], {}).setdefault(mode, []).append(
                                [episode_record(ep, include_source=True) for ep in group]
                            )
                        report["completed_groups"] += len(groups)
                        del report["pending_batch"]
                        report["tinker_requests"] = prior_requests + policy.events
                        lock_json(partial, {**report, "budget": ledger.totals()})
                        progress(f"Physical evaluation completed {report['completed_groups']}/{len(plan)} groups.")
                report["status"] = "ok"
        except Exception as exc:
            report["status"] = "incomplete"
            report["blocker"] = str(exc) if isinstance(exc, (BudgetExceeded, PhysicalInfrastructureError, ValueError)) else type(exc).__name__
    for split, modes in report["episodes"].items():
        report["metrics"][split] = {mode: metric_table(groups, preflight["baselines"])
                                    for mode, groups in modes.items()}
    train_groups = report["episodes"].get("train", {}).get("train_sanity", [])
    report["train_sanity"] = {
        "groups": len(train_groups),
        "all_fail": sum(not any(r["turn2"]["correct"] for r in g) for g in train_groups),
        "all_pass": sum(all(r["turn2"]["correct"] for r in g) for g in train_groups),
        "mixed": sum(0 < sum(r["turn2"]["correct"] for r in g) < len(g) for g in train_groups),
    }
    report["budget"] = ledger.totals()
    if is_base:
        _phase_ledger(ledger.path, RESULTS / "phase1_budget_ledger.jsonl", "phase1")
        if report["budget"]["phase_liability_usd"] == "0":
            report["modal_spend_usd"] = "0"
    final = dict(report)
    pending = final.pop("pending_batch", None)
    if pending and "drafts" in pending:
        final["checkpointed_draft_groups"] = len(pending["drafts"])
    lock_json(out, final)
    progress(f"Physical evaluation {report['status']}. {report.get('blocker', '')}".strip())
    if is_base and report["metrics"]:
        from .report_results import arm0_tables

        print("\n".join(arm0_tables(report)), flush=True)
    return report["status"] == "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--cached-image", action="append", default=[], metavar="BACKEND=im-ID")
    parser.add_argument("--h200-containers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    images = parse_cached_images(parser, args.cached_image, {"nvcc", "h200"})
    with tinker_run_lock():
        if not asyncio.run(run_eval(args.checkpoint, audit_path=args.audit, cached_images=images,
                                    h200_containers=args.h200_containers)):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
