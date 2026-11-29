"""Private, deterministic input construction shared by both oracles."""

from __future__ import annotations

from hashlib import sha256
import math

import numpy as np

from ..config import POISON, TIMED_LAUNCHES, WARMUP, WATCHDOG
from .contract import dimension


def cases(task):
    return [(f"seed_{i}", task["dims"], i) for i in range(3)] + [("boundary", task["boundary"], 3)]


def buffer_shapes(task, dims):
    return {b["name"]: tuple(dimension(x, dims) for x in b["shape"]) for b in task["buffers"]}


def inputs(task, dims, seed, secret):
    identity = task["id"].rsplit("/", 1)[0]
    entropy = sha256(f"{secret}:{identity}:{seed}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(entropy[:16], "little"))
    tensors = {}
    for name, shape in buffer_shapes(task, dims).items():
        if name == "out":
            continue
        if seed == 1:
            values = rng.random(shape, dtype=np.float32)
            values *= np.float32(1.75)
            values -= np.float32(0.6)
        else:
            values = rng.standard_normal(shape, dtype=np.float32)
            values *= np.float32(2 if seed == 2 else 0.5)
        if (name == "weight" and len(shape) >= 2) or (name == "W" and task.get("kb_level") == 2):
            values *= np.float32(1 / math.sqrt(math.prod(shape[1:])))
        if task.get("kb_level") == 1 and task.get("kb_id") in (13, 14, 15):
            op = task["kb_id"]
            if op == 13:
                values = (values + values.T) * np.float32(0.5)
            else:
                values = np.triu(values) if op == 14 else np.tril(values)
        if name == "limit":
            values.fill(2)
        if name in ("cs", "sn"):
            rng_angle = np.random.default_rng(int.from_bytes(entropy[16:], "little"))
            angle = rng_angle.standard_normal(shape, dtype=np.float32)
            values = np.cos(angle) if name == "cs" else np.sin(angle)
        tensors[name] = np.ascontiguousarray(values, dtype="<f4")
    return tensors


def compare(observed, expected, tolerance=1e-4):
    if observed.shape != expected.shape:
        return {"passed": False, "reason": "output shape differs"}
    if (not np.isfinite(observed).all() or not np.isfinite(expected).all()
            or (observed.view("<u4") == POISON).any() or (expected.view("<u4") == POISON).any()):
        return {"passed": False, "reason": "nonfinite or unwritten output"}
    difference = np.abs(observed - expected)
    abs_err = float(np.max(difference, initial=0))
    rel_err = float(np.max(difference / np.maximum(np.abs(expected), 1e-30), initial=0))
    return {
        "passed": bool((difference <= tolerance * (1 + np.abs(expected))).all()),
        "max_abs_err": abs_err if math.isfinite(abs_err) else None,
        "max_rel_err": rel_err if math.isfinite(rel_err) else None,
    }


def full_scale(task):
    return task["split"] in {"tier_b", "tier_c"}


def tolerance(task, dims):
    if full_scale(task) and task["family"] in {"matmul", "gemm", "fused"} and dims.get("K", 0) >= 2048:
        return 1e-3
    return 1e-4


def timing_counts(task, probe_us=0):
    return (5, 20) if full_scale(task) and probe_us > 5000 else (WARMUP, TIMED_LAUNCHES)


def child_watchdog(task):
    return 60 if full_scale(task) else WATCHDOG
