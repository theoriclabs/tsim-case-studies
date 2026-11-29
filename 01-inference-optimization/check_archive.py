"""Validate the campaign receipt chain, reviewed sources, and archived Cubins offline."""
import base64
from hashlib import sha256
import json
from pathlib import Path

from run_study import load_candidates

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text())


def check():
    releases = load("receipts/release-provenance.json")["files"]
    for relative, hashes in releases.items():
        assert sha256((ROOT / relative).read_bytes()).hexdigest() == hashes["export_sha256"]
    for chip, count in (("h200", 20), ("b300", 18)):
        target = f"nvidia/{chip}_sxm"
        path = ROOT / "receipts" / f"{chip}-preregistered.json"
        bundle = json.loads(path.read_text())
        report = load(f"receipts/{chip}-cupti.json")
        history = load(f"traces/{chip}-campaign.json")
        assert history["target"] == bundle["target"] == target
        proof = releases[f"receipts/{chip}-preregistered.json"]
        assert proof["source_sha256"] == report["preregistered_sha256"]
        assert proof["export_sha256"] == report["published_preregistered_sha256"]
        assert sum(len(task["candidates"]) for task in report["results"]) == count
        rounds = 0
        for prereg, recorded, measured in zip(bundle["tasks"], history["tasks"], report["results"], strict=True):
            task = prereg["name"]
            assert task == recorded["task"] == measured["task"]
            candidates = {row["id"]: row for row in load_candidates(target, task)}
            summary = {row["id"]: row for row in recorded["rounds"]}
            assert list(candidates) == list(summary)
            locked = {row["id"]: row for row in prereg["candidates"]}
            assert set(locked) == {row["id"] for row in measured["candidates"]}
            for row in measured["candidates"]:
                name = row["id"]
                candidate = locked[name]
                assert row["correct"]
                assert candidates[name]["source"] == candidate["cuda_source"]
                binary = base64.b64decode(candidate["cubin_b64"], validate=True)
                assert sha256(binary).hexdigest() == row["cubin_sha256"] == summary[name]["cubin_sha256"]
            rounds += len(summary)
        assert rounds == 40
        print(f"{chip.upper()}: {rounds} source rounds and {count} correct CUPTI receipts verified")


if __name__ == "__main__":
    check()
