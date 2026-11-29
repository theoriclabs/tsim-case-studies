"""Run exact-byte replay for four archived Qwen3.5 vLLM launches on virtual H200."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from tsim_client import TSimClient

MANIFEST = Path(__file__).resolve().parent / "receipts/qwen35-capture-manifest.json"


def request_body(client, case, captures):
    program = (captures / case["cubin"]).read_bytes()
    if sha256(program).hexdigest() != case["cubin_sha256"]:
        raise ValueError("Archived Cubin digest mismatch")
    artifact = client.ensure_blob_bytes(program)["ref"]
    directory = captures / case["tag"]
    buffers, expected, arguments = {}, {}, []
    for arg in case["args"]:
        if "buf" not in arg:
            arguments.append({"u64": int(next(iter(arg.values())))})
            continue
        position = arg["buf"]
        name = f"b{position}"
        arguments.append(f"buf:{name}")
        if name in buffers:
            continue
        before = (directory / f"in{position}.bin").read_bytes()
        after = (directory / f"out{position}.bin").read_bytes()
        if len(before) != len(after):
            raise ValueError(f"Buffer size changed for {case['tag']} {name}")
        access = "ro" if before == after else "rw"
        buffers[name] = {
            "blob_ref": client.ensure_blob_bytes(before)["ref"], "size_bytes": len(before),
            "dtype": "uint8", "shape": [len(before)], "access": access,
        }
        if access == "rw":
            expected[name] = client.ensure_blob_bytes(after)["ref"]
    if not expected:
        raise ValueError("Capture contains no output bytes to verify")
    return {
        "job_id": f"case-study-qwen-{case['tag']}", "target": "nvidia/h200_sxm",
        "artifact": {"format": "cubin", "blob_ref": artifact, "entry": case["kernel"],
                     "toolchain": {"compiler": "triton", "version": "3.x", "flags": ["-arch=sm_90a"]}},
        "buffers": buffers,
        "cases": [{"case_id": case["tag"], "launches": [{
            "grid": [case["grid"][axis] for axis in "xyz"],
            "block": [case["block"][axis] for axis in "xyz"],
            "shared_mem_bytes": int(case["sharedBytes"]), "args": arguments,
        }]}],
        "verification": {"comparator": "exact_bytes", "expected_outputs": expected},
        "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
        "diagnostics": {"level": "instruction_hotspots", "top_k": 5},
        "limits": {"timeout_ms": 60000},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("TSIM_API_URL", "https://api.sim.theoric.com"))
    parser.add_argument("--captures", type=Path, required=True, help="directory of independently obtained capture files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.captures.is_dir():
        parser.error("capture directory does not exist")

    manifest = json.loads(MANIFEST.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    client = TSimClient(url=args.url, transport="http")
    failed = False
    for case in manifest:
        result = client.evaluate(request_body(client, case, args.captures))
        (args.output / f"{case['tag']}.json").write_text(json.dumps(result, indent=2) + "\n")
        first = (result.get("cases") or [{}])[0]
        passed = first.get("status") == "ok" and (first.get("correctness") or {}).get("passed") is True
        failed |= not passed
        print(f"{case['tag']}: {'exact bytes' if passed else first.get('status', 'failed')}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
