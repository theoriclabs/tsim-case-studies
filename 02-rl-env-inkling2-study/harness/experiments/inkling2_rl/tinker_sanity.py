"""Sample the frozen CUDA prompt and exercise one free Tinker mini-step."""

from __future__ import annotations

import asyncio
import statistics
import time

import tinker

from .config import EFFORT, LR, MAX_TOKENS, RANK, RESULTS, SEED, load_locked, lock_json, progress
from .dataset.build_kernelbench_raw import MANIFEST
from .env.contract import ContractError, parse_candidate, render_prompt
from .tinker_policy import InklingRenderer, TinkerPolicy, available_model, sampling_client
from .train_tinker_rl import training_batch

SETTINGS = ((0.9, 2048), (.25, 3072), (.5, 3072))


async def run():
    manifest, digest = load_locked(MANIFEST)
    model = await available_model()
    service = tinker.ServiceClient()
    sampler = await sampling_client(service, model)
    tasks = {t["id"]: t for t in manifest["tasks"]}
    report = {"manifest_sha256": digest, "model": model, "modal_spend_usd": "0",
              "status": "in_progress", "settings": []}
    path = RESULTS / "phase1_tinker_sanity.json"
    prompts = [(tasks[name], us) for name, us in (
        ("kb1-021/train", 2.0), ("kb1-024/val", 4.0), ("kb1-001/tier_a", 10.0),
    )]
    completed = {}
    try:
        async def test(effort, max_tokens, task, us):
            policy = TinkerPolicy(sampler, InklingRenderer(effort))
            then = time.monotonic()
            sample = (await policy.sample(
                [{"role": "user", "content": render_prompt(task, us)}],
                max_tokens=max_tokens, temperature=.2, seed=SEED,
            ))[0]
            try:
                parse_candidate(sample.text, task)
                error = None
            except ContractError as exc:
                error = str(exc)
            return sample, {
                "task": task["id"], "parsed": error is None, "error": error,
                "launch_line": next((line.strip()[:350] for line in sample.text.splitlines()
                                     if "LAUNCH_SPEC:" in line), None),
                "tokens": len(sample.tokens), "stop_reason": sample.stop_reason,
                "thinking_only_at_limit": len(sample.tokens) >= max_tokens and bool(sample.reasoning)
                and not sample.text.strip(),
                "wall_s": time.monotonic() - then,
                "http_429": sum(e["status"] == 429 for e in policy.events),
            }

        for setting in SETTINGS:
            samples = await asyncio.gather(*(test(*setting, task, us) for task, us in prompts))
            completed[setting] = samples
            rows = [receipt for _, receipt in samples]
            report["settings"].append({
                "effort": setting[0], "max_tokens": setting[1], "parsed": sum(r["parsed"] for r in rows),
                "median_s": statistics.median(r["wall_s"] for r in rows),
                "median_tokens": statistics.median(r["tokens"] for r in rows), "rows": rows,
            })
            lock_json(path, report)
            progress(f"Tinker sanity effort {setting[0]} parsed {sum(r['parsed'] for r in rows)}/3.")
        eligible = [r for r in report["settings"][1:] if r["parsed"] >= 2]
        if not eligible:
            raise ValueError("neither alternative met the parse threshold")
        chosen = min(eligible, key=lambda r: (-r["parsed"], r["median_tokens"], r["median_s"]))
        setting = chosen["effort"], chosen["max_tokens"]
        report["selected"] = list(setting)
        lock_json(path, report)

        # One frozen prompt, two scored completions with distinct synthetic
        # outcomes. This exercises the same TRLOO and KL code as training.
        task, us = prompts[0]
        policy = TinkerPolicy(sampler, InklingRenderer(setting[0]))
        prompt = [{"role": "user", "content": render_prompt(task, us)}]
        first = completed[setting][0][0]
        second = (await policy.sample(prompt, temperature=.8, max_tokens=setting[1], seed=SEED+1))[0]
        valid = {"status": "ok", "speedup_vs_ref": 1.0}
        invalid = {"status": "format_error"}
        group = [
            {"sample1": first, "sample2": first, "turn1": valid, "turn2": valid},
            {"sample1": second, "sample2": second, "turn1": invalid, "turn2": invalid},
        ]
        async with asyncio.timeout(360):
            datums = await training_batch([group], sampler)
            if len(datums) != 4:
                raise ValueError("expected four aligned CISPO datums")
            lora = await service.create_lora_training_client(base_model=model, rank=RANK, seed=SEED)
            result = await lora.forward_backward(datums, loss_fn="cispo")
            if not result.loss_fn_outputs:
                raise RuntimeError("CISPO returned no losses")
            await lora.optim_step(tinker.AdamParams(learning_rate=LR))
            saved_sampler = await lora.save_weights_and_get_sampling_client()
            await TinkerPolicy(saved_sampler, InklingRenderer(setting[0])).sample(prompt, max_tokens=8)
        report["mini_step"] = {"status": "ok", "datums": len(datums), "optimizer_steps": 1,
                               "ref_logprobs": "aligned", "saved_sampler": "sampled"}
        report["status"] = "ok"
    except Exception as exc:
        report.update(status="blocked", error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
    lock_json(path, report)
    progress(f"Free Tinker sanity {report['status']}.")
    return report


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(run())["status"] == "ok" else 2)
