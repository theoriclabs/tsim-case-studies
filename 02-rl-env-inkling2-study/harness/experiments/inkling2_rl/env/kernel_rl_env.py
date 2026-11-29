"""Two-turn rollout shared by all arms and the blind physical evaluation."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from hashlib import sha256
import json
import time

from ..config import RESULTS, SEED, TIMING_CV_LIMIT, append_jsonl
from .contract import ContractError, parse_candidate, render_prompt
from .cases import full_scale


class KernelEnv:
    def __init__(self, pool, arm, baselines, programs, bank_key, *, manifest_sha256=None,
                 expected=None, refusals_path=None, launch_floor_us: float = 0.0):
        if arm not in ("modal_h200", "tsim_parity", "tsim_stalls"):
            raise ValueError("unknown kernel evaluator arm")
        if launch_floor_us < 0:
            raise ValueError("launch_floor_us must be non-negative")
        self.pool = pool
        self.arm = arm
        self.launch_floor_us = float(launch_floor_us) if arm != "modal_h200" else 0.0
        self.baselines = {
            k: (v + self.launch_floor_us if v is not None else None)
            for k, v in baselines.items()
        }
        self.programs = programs
        self.bank_key = bank_key
        self.manifest_sha256 = manifest_sha256
        self.expected = expected or {}
        self.refusals_path = refusals_path or RESULTS / "refusals.jsonl"

    def prompt(self, task):
        return [{"role": "user", "content": render_prompt(task, self.baselines[task["id"]])}]

    async def evaluate(self, entries):
        rows = [None] * len(entries)
        parsed = []
        compile_sources = {}
        for i, (task, text) in enumerate(entries):
            try:
                source, launch = parse_candidate(text, task)
            except ContractError as exc:
                rows[i] = {"compiled": False, "correct": False, "status": "format_error", "error": str(exc)}
                continue
            digest = sha256(source.encode()).hexdigest()
            compile_sources[digest] = source
            parsed.append((i, task, launch, digest))
        compiled = await compile_programs(self.pool, compile_sources)
        pending = []
        for i, task, launch, digest in parsed:
            binary = compiled[digest]
            if binary["status"] != "ok":
                rows[i] = {"compiled": False, "correct": False, **binary}
                continue
            program = {"binary": binary, "launch": launch}
            pending.append((i, task, program))
        backend = "h200" if self.arm == "modal_h200" else "tsim"
        evaluated = [None] * len(pending)
        for large in (False, True):
            indices = [i for i, (_, task, _) in enumerate(pending) if full_scale(task) == large]
            if not indices:
                continue
            selected = [pending[i] for i in indices]
            receipts = await self.pool.run(backend, [
                job(task, program, self.programs[task["id"]], self.bank_key, self.arm == "tsim_stalls",
                    manifest_sha256=self.manifest_sha256, expected=self.expected.get(task["id"]))
                for _, task, program in selected
            ], chunk_size=(3 if large else 20) if backend == "h200" else None)
            receipts = collect_receipts(receipts, [task for _, task, _ in selected], self.refusals_path)
            for i, row in zip(indices, receipts, strict=True):
                evaluated[i] = row
        for (i, task, program), result in zip(pending, evaluated, strict=True):
            aligned = dict(result)
            speedup = None
            if aligned["status"] == "ok":
                if self.launch_floor_us > 0.0:
                    raw_latency = aligned["latency_us"]
                    aligned["device_latency_us"] = raw_latency
                    aligned["launch_floor_us"] = self.launch_floor_us
                    aligned["latency_us"] = raw_latency + self.launch_floor_us
                speedup = self.baselines[task["id"]] / aligned["latency_us"]
            rows[i] = {
                **aligned, "compiled": True, "correct": aligned["status"] == "ok",
                "speedup_vs_ref": speedup, "registers": program["binary"]["registers"],
                "smem": program["binary"]["smem"], "cubin_sha256": program["binary"]["sha256"],
            }
        return rows


def job(task, candidate, reference, bank_key, stalls=False, *, manifest_sha256=None, expected=None):
    return {"task": task, "candidate": candidate, "reference": reference, "bank_key": bank_key,
            "stalls": stalls, "manifest_sha256": manifest_sha256, "expected_sha256": expected}


async def compile_programs(pool, source_by_id):
    receipts = await pool.run("nvcc", list(source_by_id.values()))
    return dict(zip(source_by_id, (r for batch in receipts for r in batch["rows"]), strict=True))


def collect_receipts(receipts, tasks, refusals_path=RESULTS / "refusals.jsonl"):
    results = []
    offset = 0
    for batch in receipts:
        demand = batch.get("demand", [])
        for row in batch["rows"]:
            task = tasks[offset]
            offset += 1
            for refusal in row.get("refusals", []):
                append_jsonl(refusals_path, {
                    "task": task["id"], **refusal,
                    "demand": [d for d in demand if d.get("job_id") == refusal.get("job_id")],
                })
            results.append({**row, "readyz": batch["readyz"]} if "readyz" in batch else row)
    if len(results) != len(tasks):
        raise RuntimeError("oracle response count differs from request count")
    return results


def feedback(row):
    msg = {
        "compiled": row["compiled"], "correct": row["correct"],
        "error": row.get("error"), "latency_us": row.get("latency_us"),
        "speedup_vs_ref": row.get("speedup_vs_ref"),
    }
    if row["correct"]:
        msg.update(registers=row["registers"], smem=row["smem"])
    if row.get("summary_counters"):
        msg["stalls"] = row["summary_counters"]
    return json.dumps(msg, allow_nan=False) + "\nReturn a complete revised CUDA kernel and LAUNCH_SPEC."


class RolloutInfrastructureError(RuntimeError):
    pass


async def joined_gather(*calls):
    tasks = [asyncio.ensure_future(call) for call in calls]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def rollout(env, policy, groups, *, resume=None, save=None, timing=None, max_infra_fraction=.20):
    """Groups are (task, count, temperature, seed) in fixed evaluation order."""
    prompts = [env.prompt(task) for task, _, _, _ in groups]
    resume = resume or {}

    async def timed(key, call):
        start = time.monotonic()
        try:
            return await call
        finally:
            if timing is not None:
                timing[key] = timing.get(key, 0.0) + time.monotonic() - start

    async def evaluate(turn, entries):
        rows = await timed("env_eval_s", env.evaluate(entries))
        count = sum(row["status"] == "infra_error" for row in rows)
        if timing is not None:
            cvs = [r["timing_cv"] for r in rows if r.get("timing_cv") is not None]
            timing.setdefault("timing_cvs", []).extend(cvs)
            for key, value in (("rollouts_evaluated", len(rows)), ("infra_error_count", count),
                               ("refusal_count", sum(r["status"] == "refused" for r in rows)),
                               ("oracle_requests", sum(r["compiled"] for r in rows)),
                               ("ima_crash_count", sum(r.get("ima_crash", 0) for r in rows)),
                               ("timing_cv_flagged_count", sum(cv > TIMING_CV_LIMIT for cv in cvs))):
                timing[key] = timing.get(key, 0) + value
        if count > len(rows) * max_infra_fraction:
            raise RolloutInfrastructureError(f"turn {turn} has {count}/{len(rows)} infrastructure failures")
        return rows

    if "drafts" in resume:
        from ..tinker_policy import Sample

        drafts = [[Sample(**sample) for sample in group] for group in resume["drafts"]]
    else:
        drafts = await timed("tinker_sample_s", joined_gather(*(
            policy.sample(prompt, count, temperature, seed=seed)
            for prompt, (_, count, temperature, seed) in zip(prompts, groups, strict=True)
        )))
        if save:
            save("drafts", [[asdict(sample) for sample in group] for group in drafts])
    flat = [
        (task, prompt, sample, temp, seed + i)
        for prompt, group, (task, count, temp, seed) in zip(prompts, drafts, groups, strict=True)
        for i, sample in enumerate(group)
    ]
    if any(len(samples) != group[1] for samples, group in zip(drafts, groups, strict=True)):
        raise RuntimeError("Tinker sample count does not match group size")
    first = resume.get("first")
    if first is None:
        first = await evaluate(1, [(task, s1.text) for task, _, s1, _, _ in flat])
    if save and "first" not in resume:
        save("first", first)
    if "revisions" in resume:
        from ..tinker_policy import Sample

        revisions = [[Sample(**sample)] for sample in resume["revisions"]]
    else:
        revisions = await timed("tinker_sample_s", joined_gather(*(
            policy.sample([
                *prompt, {"role": "assistant", "content": s1.text, "reasoning_content": s1.reasoning},
                {"role": "user", "content": feedback(row)},
            ], 1, temp, seed=(seed + 500_000) % (2**31 - 1))
            for (task, prompt, s1, temp, seed), row in zip(flat, first, strict=True)
        )))
        if save:
            save("revisions", [asdict(group[0]) for group in revisions])
    second = await evaluate(2, [(entry[0], s2[0].text) for entry, s2 in zip(flat, revisions, strict=True)])
    episodes = [
        {"task": entry[0], "sample1": entry[2], "sample2": s2[0], "turn1": r1, "turn2": r2}
        for entry, s2, r1, r2 in zip(flat, revisions, first, second, strict=True)
    ]
    grouped = []
    for _, count, _, _ in groups:
        grouped.append(episodes[:count])
        del episodes[:count]
    if timing is not None:
        multi = [group for group in grouped if len(group) > 1]
        if multi:
            timing["turn1_unique_ratio"] = sum(
                len({ep["sample1"].text for ep in group}) / len(group) for group in multi
            ) / len(multi)
            timing["turn2_unique_ratio"] = sum(
                len({ep["sample2"].text for ep in group}) / len(group) for group in multi
            ) / len(multi)
    return grouped


def episode_record(episode, *, include_source=False):
    record = {"task": episode["task"]["id"], "turn1": episode["turn1"], "turn2": episode["turn2"]}
    if include_source:
        record.update(source1=episode["sample1"].text, source2=episode["sample2"].text)
    return record
