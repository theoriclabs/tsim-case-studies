"""Validate the campaign receipt chain, reviewed sources, archived Cubins, and calibrated replay offline."""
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

    calibrated = load("receipts/calibrated-replay.json")
    cal_rows = calibrated["rows"]
    verified_cal = 0

    for chip, count in (("h200", 20), ("b200", 19), ("b300", 18)):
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
        med_key = "h200_median_us" if chip == "h200" else "gpu_median_us"
        rounds = 0
        assert len(bundle["tasks"]) == len(history["tasks"]) == len(report["results"])
        for prereg, recorded, measured in zip(bundle["tasks"], history["tasks"], report["results"]):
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
                cal_key = f"{chip.upper()}/{task}/{name}"
                assert cal_key in cal_rows, f"Missing calibrated replay row: {cal_key}"
                cal = cal_rows[cal_key]
                assert cal["cubin_sha256"] == row["cubin_sha256"]
                assert abs(cal["physical_us"] - row[med_key]) < 1e-6
                verified_cal += 1
            rounds += len(summary)
        assert rounds == 40
        mae = calibrated["summary"][chip.upper()]["mae_pct"]
        print(f"{chip.upper()}: {rounds} source rounds, {count} correct CUPTI receipts, calibrated MAE {mae:.2f}% verified")

    assert verified_cal == 57


if __name__ == "__main__":
    check()
