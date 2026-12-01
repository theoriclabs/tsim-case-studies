"""Exercise the hosted RL evaluator with known correct and incorrect CUDA."""

from __future__ import annotations

import argparse
import asyncio
import base64
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .config import lock_json, reward
from .env.cases import cases, inputs
from .env.expected import load_output, output_key
from .env.hosted_tsim import TARGET
from .preflight import read_hosted_tsim


def compile_candidate(client, expression):
    source = """
extern "C" __global__ void kernel_entry(const float *x, float *out, long long n) {
    long long i = threadIdx.x;
    if (i < n) out[i] = EXPRESSION;
}
""".replace("EXPRESSION", expression)
    compiled = client.compile(language="cuda", target=TARGET, entry="kernel_entry", source=source, flags=["-O3"])
    if compiled.get("status") != "ok":
        raise RuntimeError(f"Hosted CUDA compilation returned {compiled.get('status', 'no status')}")
    raw = client.get_blob(compiled["blob_ref"])
    return {"binary": {"cubin": base64.b64encode(raw).decode(), "sha256": compiled["sha256"]},
            "launch": {"grid": [1, 1, 1], "block": [32, 1, 1]}}


async def smoke(hosted):
    identity = await hosted.identify()
    client = hosted.client()
    task = {"id": "hosted-smoke/train", "split": "train", "dims": {"N": 32},
            "boundary": {"N": 17}, "dim_order": ["N"],
            "buffers": [{"name": "x", "shape": ["N"]}, {"name": "out", "shape": ["N"]}]}
    job = {"task": task, "bank_key": "public-hosted-smoke", "manifest_sha256": "hosted-smoke"}
    hashes = {}
    truth = {}
    for case, dims, seed in cases(task):
        data = inputs(task, dims, seed, job["bank_key"])
        expected = np.asarray(data["x"] * np.float32(2), dtype="<f4").tobytes()
        digest = sha256(expected).hexdigest()
        hashes[case] = digest
        truth[output_key(job, case) / digest] = expected
    job["expected_sha256"] = hashes

    def load(job, case, dims):
        return load_output(job, case, dims, read_bytes=truth.__getitem__)

    results = {}
    for label, expression in (("correct", "x[i] * 2.0f"), ("incorrect", "0.0f")):
        candidate = await asyncio.to_thread(compile_candidate, client, expression)
        results[label] = await asyncio.to_thread(hosted.evaluate, {**job, "candidate": candidate},
                                                 output_loader=load)
    correct = results["correct"]
    wrong = results["incorrect"]
    if correct["status"] != "ok" or len(correct["checks"]) != 4:
        raise RuntimeError(f"Hosted RL evaluator did not verify all four cases ({correct['status']})")
    if wrong["status"] != "numerical_mismatch":
        raise RuntimeError(f"Hosted RL evaluator did not reject wrong output ({wrong['status']})")
    return {"status": "ok", "tsim_backend": identity, "checks": correct["checks"],
            "latency_us": correct["latency_us"], "incorrect_status": wrong["status"],
            "correct_reward_at_parity": reward("ok", 1.0), "incorrect_reward": reward(wrong["status"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a checksum-locked smoke-test receipt")
    args = parser.parse_args()
    hosted = read_hosted_tsim(parser)
    try:
        result = asyncio.run(smoke(hosted))
    except (RuntimeError, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Hosted TSim smoke test failed: {exc}\n")
    if args.output:
        lock_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
