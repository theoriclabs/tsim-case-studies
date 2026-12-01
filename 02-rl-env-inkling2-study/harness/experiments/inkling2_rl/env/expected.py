"""Content-checked PyTorch outputs indexed by manifest, input bank, task and case."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

from ..config import VOLUME_NAME
from .cases import buffer_shapes, cases

ROOT = Path("/expected")
TSIM_SPLITS = frozenset({"train", "val", "tier_a"})


def output_key(job, case):
    task = job["task"]
    namespace = job["manifest_sha256"]
    bank = sha256(job["bank_key"].encode()).hexdigest()
    identity = sha256(task["id"].encode()).hexdigest()
    return Path(namespace, bank, identity, case)


def save_outputs(staging, job, root=ROOT):
    """Publish only after all independent CUDA comparisons passed."""
    hashes = {}
    for case, dims, _ in cases(job["task"]):
        data = (staging / f"{case}.f32").read_bytes()
        shape = buffer_shapes(job["task"], dims)["out"]
        observed = np.frombuffer(data, dtype="<f4")
        if observed.size != np.prod(shape) or not np.isfinite(observed).all():
            raise ValueError(f"Invalid independent output for {case}")
        digest = sha256(data).hexdigest()
        target = root / output_key(job, case)
        target.mkdir(parents=True, exist_ok=True)
        (target / digest).write_bytes(data)
        hashes[case] = digest
    return hashes


def load_output(job, case, dims, root=ROOT, *, read_bytes=None):
    hashes = job.get("expected_sha256") or {}
    digest = hashes.get(case)
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"Missing expected output digest for {case}")
    path = output_key(job, case) / digest
    data = read_bytes(path) if read_bytes is not None else (root / path).read_bytes()
    shape = buffer_shapes(job["task"], dims)["out"]
    if sha256(data).hexdigest() != digest or len(data) != np.prod(shape) * 4:
        raise ValueError(f"Expected output failed SHA-256 or shape check for {case}")
    return data


def read_volume():
    import modal

    return modal.Volume.from_name(VOLUME_NAME, version=2).read_only()


def refresh_volume(jobs):
    if any(not (ROOT / output_key(job, case) / digest).is_file()
           for job in jobs for case, digest in (job.get("expected_sha256") or {}).items()):
        read_volume().reload()


def commit_outputs():
    subprocess.run(["sync", "-f", str(ROOT)], check=True, capture_output=True, timeout=20)
