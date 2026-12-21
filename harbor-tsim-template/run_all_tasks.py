#!/usr/bin/env python3
"""Run all 4 Harbor gpus=0 sample tasks (offline self-test or live against TSim CPU API)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
TASKS = (
    ("01-fused-residual-rmsnorm", "kernel.cu"),
    ("02-fused-swiglu-mlp", "kernel.cu"),
    ("03-tiled-gemm-smem", "kernel.cu"),
    ("04-triton-row-softmax", "kernel.py"),
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run all gpus=0 Harbor TSim sample tasks.")
    p.add_argument("--offline-selftest", action="store_true", help="Validate all 4 tasks offline (no network/API key).")
    p.add_argument("--target", default=os.environ.get("TSIM_TARGET", "nvidia/b200_sxm"))
    p.add_argument("--url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--transport", default=os.environ.get("TSIM_TRANSPORT", "http"), choices=["http", "cli", "auto"])
    p.add_argument("--skip-negative-control", action="store_true")
    args = p.parse_args(argv)

    if args.offline_selftest:
        for name, _ in TASKS:
            task_dir = ROOT / "tasks" / name
            toml_text = (task_dir / "task.toml").read_text(encoding="utf-8")
            assert "gpus = 0" in toml_text, f"{name}/task.toml missing gpus = 0"
            proc = subprocess.run(
                [sys.executable, str(task_dir / "tests" / "grade.py"), "--offline-selftest"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                sys.stderr.write(f"FAILED {name}: {proc.stderr or proc.stdout}\n")
                return 1
            print(proc.stdout.strip())
        print(f"All {len(TASKS)} gpus=0 Harbor sample tasks passed offline self-test.")
        return 0

    rows = []
    for name, filename in TASKS:
        task_dir = ROOT / "tasks" / name
        cmd = [
            sys.executable,
            str(task_dir / "tests" / "grade.py"),
            "--candidate",
            str(task_dir / "solution" / filename),
            "--baseline",
            str(task_dir / "starter" / filename),
            "--target",
            args.target,
            "--transport",
            args.transport,
        ]
        if args.url:
            cmd += ["--url", args.url]
        if args.api_key:
            cmd += ["--api-key", args.api_key]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            sys.stderr.write(f"FAILED {name} ({dt:.1f}s):\n{proc.stdout}\n{proc.stderr}\n")
            return 1
        data = json.loads(proc.stdout)
        tinfo = data["stage2_timing"]
        rows.append((name, dt, tinfo["baseline_us"], tinfo["candidate_us"], data["speedup"], data["passed"]))
        print(
            f"[PASS] {name:28s} | {tinfo['baseline_us']:8.2f} -> {tinfo['candidate_us']:8.2f} us "
            f"| {data['speedup']:5.2f}x | wall {dt:5.1f}s"
        )

    if not args.skip_negative_control:
        # Anti-cheat negative control: intentionally broken SwiGLU (drops * up[i]) must be rejected with reward=0.0
        task_dir = ROOT / "tasks" / "02-fused-swiglu-mlp"
        broken_src = (task_dir / "starter" / "kernel.cu").read_text(encoding="utf-8").replace(
            "out[i] = silu * u;", "out[i] = silu;"
        )
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "broken.cu"
            bad_path.write_text(broken_src, encoding="utf-8")
            cmd = [
                sys.executable,
                str(task_dir / "tests" / "grade.py"),
                "--candidate",
                str(bad_path),
                "--baseline",
                str(task_dir / "starter" / "kernel.cu"),
                "--target",
                args.target,
                "--transport",
                args.transport,
            ]
            if args.url:
                cmd += ["--url", args.url]
            if args.api_key:
                cmd += ["--api-key", args.api_key]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            dt = time.perf_counter() - t0
            data = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
            if proc.returncode == 0 or data.get("passed") is True or float(data.get("reward", 1.0)) != 0.0:
                sys.stderr.write(f"NEGATIVE CONTROL FAILED: broken kernel was not rejected: {proc.stdout}\n")
                return 1
            print(f"[PASS] anti-cheat-negative-control | broken kernel rejected cleanly (reward=0.0) | wall {dt:5.1f}s")

    print(f"\nAll {len(rows)} gpus=0 Harbor tasks + negative control PASSED on {args.target}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
