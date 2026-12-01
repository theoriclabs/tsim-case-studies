"""Measure and gate Phase 0 before opening any Arm 0 GPU work."""

from __future__ import annotations

import argparse
import asyncio
from hashlib import sha256
import json
import math
import os
from secrets import token_hex
import statistics

from .config import BudgetExceeded, BudgetLedger, PHASE_CAPS, RESULTS, ROOT, load_locked, lock_json, progress
from .dataset.build_kernelbench_raw import MANIFEST
from .env.cases import full_scale
from .env.contract import parse_candidate
from .env.expected import TSIM_SPLITS
from .env.kernel_rl_env import collect_receipts, compile_programs, job

TSIM_AUDIT_STRATEGY = "isolated_primary_then_parallel_secondary"


def get_bank_key():
    path = ROOT / ".cache" / "hidden_bank_key"
    path.parent.mkdir(exist_ok=True)
    try:
        with open(path, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as file:
            file.write(token_hex(32))
    except FileExistsError:
        pass
    return path.read_text().strip()


def programs_from(tasks, binaries):
    result = {}
    for task in tasks:
        _, launch = parse_candidate(task["baseline"], task)
        result[task["id"]] = {"binary": binaries[task["baseline_sha256"]], "launch": launch}
    return result


def calibration_repair(task):
    """Stabilize a supported scalar reduction that failed independent calibration."""
    source = task["baseline"]
    group = "F.group_norm(" in task["forward"] and "int width=N/" in source
    dot = task["family"] == "matmul" and full_scale(task) and task["dims"].get("K", 0) >= 2048
    accumulation = "for (int k = 0; k < K; ++k) sum = fmaf(A[(batch*M + row)*K + k], W[col*K + k], sum);"
    if not (group or dot) or accumulation not in source:
        return None
    block = 16 if group else 32
    substitutions = {
        accumulation: f"""for (int start = 0; start < K; start += {block}) {{
        float partial = 0.f;
        for (int k = start; k < K && k < start + {block}; ++k) {{
            partial = fmaf(A[(batch*M + row)*K + k], W[col*K + k], partial);
        }}
        sum += partial;
    }}""",
    }
    if group:
        substitutions.update({
            "float mean=0.f, sq=0.f;": "float origin=0.f, mean=0.f, sq=0.f;",
            "mean += v; sq += v*v;": "if (j == first) origin = v; v -= origin; mean += v; sq += v*v;",
            "v = (v-mean)*rsqrtf": "v = ((v-origin)-mean)*rsqrtf",
        })
    for old, new in substitutions.items():
        if source.count(old) != 1:
            raise ValueError(f"unrecognized scalar reduction reference for {task['id']}")
        source = source.replace(old, new)
    return source, "centered_group_variance_and_blocked_dot" if group else "blocked_dot"


def rowwise_repair_source(task):
    source = task["baseline"]
    substitutions = {
        '"ceil((M*N) / 128)"': '"ceil(M / 128)"',
    }
    if task["id"] == "kb2-051/train":
        substitutions.update({
            "if (index >= M*N) return;\n    int row = index/N, batch = 0;":
                "if (index >= M) return;\n    int row = index, batch = 0;",
            "out[index] = gelu(total/N)+A[index];":
                "float offset = gelu(total/N);\n    for (int col = 0; col < N; ++col) {\n"
                "        long long output = index*N + col;\n        out[output] = offset + A[output];\n    }",
        })
    elif task["id"] == "kb2-099/train":
        substitutions["""if (index >= M*N) return;
    int col = index % N;
    int row = index / N % M;
    int batch = index / N / M;
    float v = dot(A, W, bias, batch, row, col, M, N, K);
    float own = gelu(v);"""] = "if (index >= M) return;\n    int row = index, batch = 0;"
        substitutions["out[index] = expf(own-hi)/total;"] = """for (int col = 0; col < N; ++col) {
        float own = gelu(dot(A, W, bias, batch, row, col, M, N, K));
        out[index*N + col] = expf(own-hi)/total;
    }"""
    else:
        raise ValueError(f"unrecognized rowwise reference for {task['id']}")
    for old, new in substitutions.items():
        if source.count(old) != 1:
            raise ValueError(f"unrecognized rowwise reference for {task['id']}")
        source = source.replace(old, new)
    return source


def audit_sources(task):
    source = task["baseline"]
    header, body = source.split("\n", 1)
    original = json.loads(header.removeprefix("// LAUNCH_SPEC: "))
    variants = {"baseline": source}
    for threads in (64, 128, 256, 512):
        if threads == original["block"][0]:
            continue
        spec = {**original, "block": [threads, 1, 1]}
        spec["grid"] = [original["grid"][0].replace(" / 128)", f" / {threads})"), 1, 1]
        variants[f"block{threads}"] = "// LAUNCH_SPEC: " + json.dumps(spec) + "\n" + body

    index = "    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;"
    begin = body.index(index)
    loop_body = body[begin:].removesuffix("\n}\n")
    condition = loop_body.splitlines()[1].strip().removeprefix("if (index >= ").removesuffix(") return;")
    work = original["grid"][0]
    for width in (2, 4):
        # Coalesced per-thread work over multiple contiguous warps in a CTA.
        steps = f"""    for (int i=0; i<{width}; ++i) {{
    long long index = (long long)blockIdx.x * (blockDim.x*{width}) + threadIdx.x + i*blockDim.x;
    if (index >= {condition}) continue;
"""
        inner = "\n".join(loop_body.splitlines()[2:]).replace("out[index]=0.f; return;", "out[index]=0.f; continue;")
        spec = {**original, "grid": [work.replace(" / 128)", f" / {128*width})"), 1, 1]}
        variants[f"items{width}"] = (
            "// LAUNCH_SPEC: " + json.dumps(spec) + "\n" + body[:begin] + steps + inner + "\n    }\n}\n"
        )
    return variants


def correlation(rows):
    from scipy.stats import spearmanr

    matched = [r for r in rows if r["h200"]["status"] == r["tsim"]["status"] == "ok"]
    physical = [r["h200"]["latency_us"] for r in matched]
    virtual = [r["tsim"]["latency_us"] for r in matched]
    rho = float(spearmanr(physical, virtual).statistic) if len(matched) >= 2 else math.nan
    qualified = inversions = ties = 0
    for i, (a, b) in enumerate(zip(physical, virtual, strict=True)):
        for c, d in zip(physical[i+1:], virtual[i+1:], strict=True):
            if max(a, c) / min(a, c) <= 1.1:
                continue
            qualified += 1
            inversions += (a - c) * (b - d) < 0
            ties += b == d
    unsupported = sum(any(e.get("code") == "UNSUPPORTED_OPCODE"
                          for e in r["tsim"].get("refusals", [])) for r in rows)
    refusal = sum(r["tsim"]["status"] == "refused" for r in rows)

    def median(items):
        return statistics.median(items) if items else None

    return {
        "candidate_count": len(rows), "paired_timings": len(matched),
        "spearman_rho": rho if math.isfinite(rho) else None,
        "qualified_pairs": qualified, "inversions": inversions, "sim_ties": ties,
        "inversion_rate": inversions / qualified if qualified else None,
        "unsupported_opcode_rate": unsupported / len(rows) if rows else None,
        "tsim_refusal_rate": refusal / len(rows) if rows else None,
        "tsim_median_cold_eval_s": median([r["tsim"]["cold_eval_s"] for r in matched]),
        "tsim_median_candidate_s": median([r["tsim"]["active_s"] for r in matched
                                          if r["tsim"].get("active_s") is not None]),
        "h200_median_eval_s": median([r["h200"]["active_s"] for r in rows
                                     if r["h200"].get("active_s") is not None]),
        "harness_errors": sum(r[b]["status"] == "infra_error" for r in rows for b in ("h200", "tsim")),
    }


def verification_summary(report, tasks):
    by_id = {t["id"]: t for t in tasks}
    rows = report["baselines"]
    return {
        "h200_ok": sum(r.get("h200", {}).get("status") == "ok" for r in rows.values()),
        "expected_banks": sum(len(r.get("h200", {}).get("expected_sha256", {})) == 4
                              for r in rows.values()),
        "tsim_ok": sum(by_id[k]["split"] in TSIM_SPLITS and r.get("tsim", {}).get("status") == "ok"
                       for k, r in rows.items()),
        "pytorch_pairs": sum(by_id[k]["split"] in {"tier_a", "tier_b", "tier_c"}
                             and r.get("eager_h200_us") is not None
                             and r.get("torch_compile_h200_us") is not None for k, r in rows.items()),
    }


def calibration_gate(value, counts):
    audit_ok = (value["paired_timings"] == 30 and value["spearman_rho"] is not None
                and value["spearman_rho"] >= .90 and value["unsupported_opcode_rate"] < .10
                and value["tsim_refusal_rate"] < .10 and value["harness_errors"] == 0
                and value["tsim_median_candidate_s"] is not None and value["tsim_median_candidate_s"] < 6.0)
    baseline_ok = counts == {"h200_ok": 124, "expected_banks": 92, "tsim_ok": 92, "pytorch_pairs": 56}
    return {"audit_passed": audit_ok, "baseline_calibration_passed": baseline_ok,
            "arm0_eligible": audit_ok and baseline_ok}


async def main_run(baseline_wave_size=4, torch_wave_timeout=None, tier_c_first=False, cached_images=None,
                   hosted_tsim=None):
    from .env.modal_runtime import ModalPool

    ledger = BudgetLedger(RESULTS / "budget_ledger.jsonl", PHASE_CAPS["phase0"], "phase0")
    prior_billing = RESULTS / "stage1_modal_billing.json"
    if prior_billing.exists():
        snapshot, _ = load_locked(prior_billing)
        ledger.anchor_provider_usage(snapshot)
    latest_billing = RESULTS / "stage1b_modal_billing.json"
    if latest_billing.exists():
        snapshot, _ = load_locked(latest_billing)
        if snapshot["status"] == "provider_snapshot":
            ledger.anchor_provider_usage(snapshot)
    probe, _ = load_locked(RESULTS / "phase0a_tinker_probe.json")
    manifest, digest = load_locked(MANIFEST)
    out = RESULTS / "phase0_preflight.json"
    backend = await hosted_tsim.identify() if hosted_tsim else None
    report = {"manifest_sha256": digest, "status": "in_progress", "baselines": {},
              "tsim_backend": backend,
              "correlation": correlation([]), "audit": [], "tinker_probe_status": probe["status"]}
    if probe["status"] != "ok":
        report.update(status="blocked", blocker="Phase 0a did not verify sampling and CISPO",
                      budget=ledger.totals())
        lock_json(out, report)
        return False
    bank = get_bank_key()
    report["bank_sha256"] = sha256(bank.encode()).hexdigest()
    tasks = manifest["tasks"]
    if tier_c_first:
        tasks = sorted(tasks, key=lambda task: task["split"] != "tier_c")
    physical_tasks = tasks if tier_c_first else sorted(tasks, key=lambda task: task["split"] not in TSIM_SPLITS)
    by_id = {t["id"]: t for t in tasks}
    audit_ids = ("kb1-001/tier_a", "kb1-036/train", "kb1-047/train", "kb1-021/train", "kb2-009/tier_a")
    if out.exists():
        previous, _ = load_locked(out)
        if previous["manifest_sha256"] == digest:
            if previous.get("tsim_backend") != backend:
                raise ValueError("Preflight backend changed; use a fresh working copy for recalibration")
            if previous.get("bank_sha256", report["bank_sha256"]) != report["bank_sha256"]:
                raise ValueError("The expected-output bank changed; restore the bank key or recalibrate")
            if previous["status"] == "ok":
                return True
            for key in ("audit", "correlation", "baselines", "manifest_amendment", "tsim_audit_strategy"):
                if key in previous:
                    report[key] = previous[key]

    def save():
        report["verification"] = verification_summary(report, tasks)
        report["gate"] = calibration_gate(report["correlation"], report["verification"])
        report["budget"] = ledger.totals()
        lock_json(out, report)

    def baseline_job(task, candidate=None):
        program = programs[task["id"]]
        hashes = report["baselines"].get(task["id"], {}).get("h200", {}).get("expected_sha256")
        data = job(task, candidate or program, program, bank, manifest_sha256=digest, expected=hashes)
        if program.get("calibration_repair", {}).get("method") in {"blocked_dot", "centered_group_variance_and_blocked_dot"}:
            data["independent_fp64"] = True
        return data

    def has_expected(task):
        row = report["baselines"].get(task["id"], {}).get("h200", {})
        return row.get("status") == "ok" and len(row.get("expected_sha256", {})) == 4

    def physical_complete(task):
        row = report["baselines"].get(task["id"], {})
        physical = row.get("h200", {})
        if physical.get("status") != "ok":
            return False
        if task["split"] in TSIM_SPLITS and not has_expected(task):
            return False
        return (task["split"] not in {"tier_a", "tier_b", "tier_c"}
                or row.get("eager_h200_us") is not None and row.get("torch_compile_h200_us") is not None)

    async def physical_batch(pool, section):
        waiting = [t for t in section if not physical_complete(t)]
        if not waiting:
            return
        receipts = await pool.run("torch", [baseline_job(t) for t in waiting],
                                  time_limit=torch_wave_timeout)
        for task, h in zip(waiting, collect_receipts(receipts, waiting), strict=True):
            row = report["baselines"].setdefault(task["id"], {})
            row.update(h200=h, baseline_h200_us=h.get("latency_us"),
                       eager_h200_us=h.get("eager_us"), torch_compile_h200_us=h.get("torch_compile_us"))
            if task["split"] not in TSIM_SPLITS:
                row.update(tsim={"status": "skipped_h200_only"}, baseline_tsim_us=None)
        save()
        progress(f"Independent H200 checks passed for {report['verification']['h200_ok']}/{len(tasks)} baselines.")

    async def simulated_baselines(pool):
        work = [t for t in tasks if t["split"] in TSIM_SPLITS and has_expected(t)
                and report["baselines"][t["id"]].get("tsim", {}).get("status") != "ok"]
        retry = []
        for task in work:
            previous = report["baselines"][task["id"]].get("tsim", {})
            if previous.get("status") == "timeout" or previous.get("http_status") == 429:
                retry.append(task)
        retry_ids = {t["id"] for t in retry}
        new = [t for t in work if t["id"] not in retry_ids]
        sections = [(retry, 1)] if retry else []
        sections.extend((new[i:i + 16], 4) for i in range(0, len(new), 16))
        for section, chunk in sections:
            receipts = await pool.run("tsim", [baseline_job(t) for t in section], chunk_size=chunk)
            for task, sim in zip(section, collect_receipts(receipts, section), strict=True):
                if sim.get("status") == "timeout" and (chunk == 1 or len(section) == 1):
                    sim["isolated"] = True
                report["baselines"][task["id"]].update(tsim=sim, baseline_tsim_us=sim.get("latency_us"))
            save()
            progress(f"TSim checks and timings passed for {report['verification']['tsim_ok']}/92 baselines.")

    async def compile_repairs(pool, repairs):
        if not repairs:
            return
        binaries = await compile_programs(pool, {name: source for name, (source, _) in repairs.items()})
        for name, (source, method) in repairs.items():
            binary = binaries[name]
            if binary["status"] != "ok":
                raise RuntimeError(f"calibration repair failed to compile for {name}")
            task = by_id[name]
            old_program = programs[name]
            programs[name] = {"binary": binary, "launch": parse_candidate(source, task)[1],
                              "calibration_repair": {"method": method,
                                                     "frozen_source_sha256": task["baseline_sha256"],
                                                     "frozen_cubin_sha256": old_program["binary"]["sha256"],
                                                     "calibrated_source_sha256": sha256(source.encode()).hexdigest()}}
            row = report["baselines"][name]
            row["frozen_h200_attempt"] = row["h200"]
            if "tsim" in row:
                row["frozen_tsim_attempt"] = row.pop("tsim")
            row["h200"] = {"status": "pending_recalibration"}
        lock_json(cache, {"manifest_sha256": digest, "programs": programs})
        record_compilation()
        save()
        progress(f"Compiled adjusted calibration programs for {', '.join(repairs)}.")

    def record_compilation():
        rows = {}
        for name, program in programs.items():
            rows[name] = {k: v for k, v in program["binary"].items() if k != "cubin"}
            if program.get("calibration_repair"):
                rows[name]["calibration_repair"] = program["calibration_repair"]
        lock_json(RESULTS / "phase0_baseline_compilation.json", {
            "manifest_sha256": digest, "compiler": "nvcc 12.9", "platform": "Modal CPU",
            "flags": ["-O3", "-arch=sm_90a", "--cubin", "-Xptxas=-v"],
            "task_instances": len(rows), "unique_cubins": len({r["sha256"] for r in rows.values()}),
            "all_compiled": True, "programs": rows,
        })

    def pending_rowwise_repairs():
        repairs = {}
        for name in ("kb2-051/train", "kb2-099/train"):
            sim = report["baselines"].get(name, {}).get("tsim", {})
            if sim.get("isolated") and sim["status"] == "timeout" and not programs[name].get("calibration_repair"):
                repairs[name] = (rowwise_repair_source(by_id[name]), "rowwise_reduction")
        return repairs

    save()
    try:
        async with ModalPool(ledger, backends=("nvcc", "torch", "h200", "tsim"),
                             cached_images=cached_images, hosted_tsim=hosted_tsim) as pool:
            cache = ROOT / ".cache" / "baseline_programs.json"
            cached = load_locked(cache)[0] if cache.exists() else None
            if cached and cached["manifest_sha256"] == digest:
                programs = cached["programs"]
            else:
                progress("Compiling the amended manifest's naive kernels on Modal CPU.")
                sources = {t["baseline_sha256"]: t["baseline"] for t in tasks}
                binaries = await compile_programs(pool, sources)
                programs = programs_from(tasks, binaries)
                broken = {i: p["binary"]["error"] for i, p in programs.items() if p["binary"]["status"] != "ok"}
                if broken:
                    report["compile_errors"] = broken
                    raise RuntimeError("at least one naive reference failed nvcc")
                lock_json(cache, {"manifest_sha256": digest, "programs": programs})

            repairs = pending_rowwise_repairs()
            for name, row in report["baselines"].items():
                if row.get("h200", {}).get("status") == "numerical_mismatch" and not programs[name].get("calibration_repair"):
                    repair = calibration_repair(by_id[name])
                    if repair is not None:
                        repairs[name] = repair
            if repairs:
                await compile_repairs(pool, repairs)
            else:
                record_compilation()

            audit_tasks = [by_id[i] for i in audit_ids]
            for start in range(0, len(audit_tasks), baseline_wave_size):
                await physical_batch(pool, audit_tasks[start:start + baseline_wave_size])

            if all(has_expected(t) for t in audit_tasks):
                variants = [(t, label, source) for t in audit_tasks for label, source in audit_sources(t).items()]
                prior_audit = {(r["task"], r["variant"]): r for r in report["audit"]}
                pending_audit = {"h200": [], "tsim": []}
                audit_sources_by_key = {}
                for task, label, source in variants:
                    key = task["id"], label
                    row = prior_audit.setdefault(key, {"task": task["id"], "family": task["family"],
                                                       "variant": label})
                    for backend, waiting in pending_audit.items():
                        strategy_changed = backend == "tsim" and report.get("tsim_audit_strategy") != TSIM_AUDIT_STRATEGY
                        if strategy_changed or row.get(backend, {}).get("status") != "ok":
                            waiting.append(key)
                            audit_sources_by_key[key] = source
                if audit_sources_by_key:
                    binaries = await compile_programs(pool, {
                        key: source for key, source in audit_sources_by_key.items()
                    })
                    audit_jobs = {}
                    for key, source in audit_sources_by_key.items():
                        task = by_id[key[0]]
                        binary = binaries[key]
                        if binary["status"] != "ok":
                            raise RuntimeError(f"audit compilation failed for {key[0]}/{key[1]}")
                        audit_jobs[key] = baseline_job(task, {"binary": binary,
                                                             "launch": parse_candidate(source, task)[1]})
                    progress("Running the 30-kernel audit against independent expected outputs.")
                    for backend, waiting in pending_audit.items():
                        if not waiting:
                            continue
                        rows = collect_receipts(
                            await pool.run(backend, [audit_jobs[key] for key in waiting],
                                           chunk_size=30 if backend == "h200" else 1),
                            [by_id[key[0]] for key in waiting],
                        )
                        for key, receipt in zip(waiting, rows, strict=True):
                            prior_audit[key][backend] = receipt
                    report["tsim_audit_strategy"] = TSIM_AUDIT_STRATEGY
                    report["audit"] = [prior_audit[t["id"], label] for t, label, _ in variants]
                    report["correlation"] = correlation(report["audit"])
                    save()
                    progress(f"Amended audit paired {report['correlation']['paired_timings']}/30 cases.")
            else:
                progress("Amended audit is waiting on independently verified expected outputs.")

            if len(report["baselines"]) > len(audit_tasks):
                await simulated_baselines(pool)
            await compile_repairs(pool, pending_rowwise_repairs())
            physical_budget_error = None
            try:
                retry = [t for t in tasks if report["baselines"].get(t["id"], {}).get("h200", {}).get("status")
                         == "numerical_mismatch"]
                for task in retry:
                    await physical_batch(pool, [task])
                for start in range(0, len(physical_tasks), baseline_wave_size):
                    section = [t for t in physical_tasks[start:start + baseline_wave_size] if t not in retry]
                    await physical_batch(pool, section)
            except BudgetExceeded as exc:
                physical_budget_error = exc
                progress("The H200 reservation gate closed. Checking the independently verified rows on TSim.")
            await simulated_baselines(pool)
            if physical_budget_error is not None:
                raise physical_budget_error

        report["status"] = "ok" if report["gate"]["arm0_eligible"] else "no_go"
        if report["status"] != "ok":
            report["blocker"] = "amended calibration criteria did not all pass"
    except Exception as exc:
        report["status"] = "incomplete"
        report["blocker"] = str(exc)[:500] if isinstance(exc, (BudgetExceeded, RuntimeError, ValueError)) else type(exc).__name__
    save()
    progress(f"Phase 0 calibration {report['status']}. {report.get('blocker', '')}".strip())
    return report["status"] == "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-wave-size", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--torch-wave-timeout", type=int, default=None)
    parser.add_argument("--tier-c-first", action="store_true")
    parser.add_argument("--cached-image", action="append", default=[], metavar="BACKEND=im-ID")
    parser.add_argument("--hosted-tsim", action="store_true", help="use TSIM_API_KEY and the hosted H200 oracle")
    args = parser.parse_args()
    backends = {"nvcc", "h200", "torch"} if args.hosted_tsim else {"nvcc", "tsim", "h200", "torch"}
    images = parse_cached_images(parser, args.cached_image, backends)
    hosted = read_hosted_tsim(parser) if args.hosted_tsim else None
    if not asyncio.run(main_run(args.baseline_wave_size, args.torch_wave_timeout, args.tier_c_first, images, hosted)):
        raise SystemExit(2)


def read_hosted_tsim(parser):
    from .env.hosted_tsim import HostedTSim

    try:
        return HostedTSim.from_env()
    except ValueError as exc:
        parser.error(str(exc))


def parse_cached_images(parser, values, backends):
    images = {}
    for image in values:
        backend, separator, image_id = image.partition("=")
        if not separator or backend not in backends or not image_id.startswith("im-"):
            parser.error("--cached-image requires a known backend and Modal image ID")
        images[backend] = image_id
    return images


if __name__ == "__main__":
    main()
