#!/usr/bin/env python3
"""Replay one locked campaign bundle on already-provisioned matching CUDA hardware."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from lib.cuda_harness import measure_preregistered_bundle_cupti

ROOT = Path(__file__).resolve().parent
DEVICES = {
    "h200": ("H200", 4.54, 96, "h200"),
    "b200": ("B200", 6.25, 160, "gpu"),
    "b300": ("B300", 6.25, 160, "gpu"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=DEVICES)
    parser.add_argument("--bundle", type=Path, help="fresh preregistered bundle with its SHA-256 sidecar")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")

    bundle = args.bundle or ROOT / "receipts" / f"{args.chip}-preregistered.json"
    source = bundle.read_text()
    digest = sha256(source.encode()).hexdigest()
    if args.bundle is None:
        archive = json.loads((ROOT / "receipts" / f"{args.chip}-cupti.json").read_text())
        expected = archive["published_preregistered_sha256"]
    else:
        expected, name = bundle.with_suffix(bundle.suffix + ".sha256").read_text().split()
        if name != bundle.name:
            parser.error("sidecar does not name the bundle")
    if digest != expected or json.loads(source)["target"] != f"nvidia/{args.chip}_sxm":
        parser.error("bundle digest or architecture mismatch")

    sku, historical_rate, flush, prefix = DEVICES[args.chip]
    report = measure_preregistered_bundle_cupti(
        source, sku_label=sku, rate_usd_per_hr=historical_rate, warmup=20, launches=200,
        cold_l2=True, l2_flush_mib=flush, median_field=f"{prefix}_median_us",
        p10_field=f"{prefix}_p10_us", p90_field=f"{prefix}_p90_us",
        speedup_field=f"{prefix}_speedup",
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
