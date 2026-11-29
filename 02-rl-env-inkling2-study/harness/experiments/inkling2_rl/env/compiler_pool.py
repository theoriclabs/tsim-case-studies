"""CPU-only CUDA 12.9 compiler worker. Processes run in an offline Modal Sandbox."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import time


def compile_one(source, executable="nvcc"):
    with tempfile.TemporaryDirectory() as directory:
        source_file = Path(directory, "kernel.cu")
        cubin = Path(directory, "kernel.cubin")
        source_file.write_text(source)
        try:
            proc = subprocess.run(
                [executable, "-O3", "-arch=sm_90a", "--cubin", "-Xptxas=-v",
                 str(source_file), "-o", str(cubin)],
                capture_output=True, text=True, timeout=12,
            )
        except subprocess.TimeoutExpired:
            return {"status": "compile_error", "error": "nvcc timed out"}
        if proc.returncode:
            return {"status": "compile_error", "error": proc.stderr.replace(directory + "/", "")[:1200]}
        regs = re.search(r"Used (\d+) registers", proc.stderr)
        smem = re.search(r"(\d+) bytes smem", proc.stderr)
        binary = cubin.read_bytes()
        return {
            "status": "ok", "cubin": base64.b64encode(binary).decode(),
            "sha256": hashlib.sha256(binary).hexdigest(),
            "registers": int(regs[1]) if regs else None,
            "smem": int(smem[1]) if smem else 0,
        }


def compile_batch(payload):
    version = subprocess.check_output(["nvcc", "--version"], text=True)
    if not re.search(r"release 12\.9,", version):
        raise RuntimeError("compiler image must provide nvcc 12.9")
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(compile_one, payload))
    return {"rows": rows, "active_s": time.monotonic() - start}
