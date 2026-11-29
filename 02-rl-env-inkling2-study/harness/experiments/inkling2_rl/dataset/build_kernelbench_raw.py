"""Freeze upstream CUDA-Raw adaptations at an immutable KernelBench revision."""

from __future__ import annotations

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import tarfile
from urllib.request import urlopen

from ..config import ROOT, lock_json
from .reference_baselines import SPECS, frontier_tasks, make_task

REVISION = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
UPSTREAM = "https://github.com/ScalingIntelligence/KernelBench"
ARCHIVE_URL = f"https://codeload.github.com/ScalingIntelligence/KernelBench/tar.gz/{REVISION}"
MANIFEST = ROOT / "dataset" / "manifest.json"

# Tier B is derived mechanically from Tier A. IDs stay fixed across sizes.
HELD_OUT = {
    1: (1, 2, 12, 13, 14, 15, 16, 17, 18, 55, 56, 62),
    2: (9, 12, 29, 53, 54, 57, 63, 69, 70, 71, 81, 86),
}
VAL = {1: (3, 24, 26, 48), 2: (4, 40, 59, 76)}


def load_sources():
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    tree = cache / f"KernelBench-{REVISION}" / "KernelBench"
    for level in (1, 2):
        if not (tree / f"level{level}").is_dir():
            with urlopen(ARCHIVE_URL, timeout=60) as response, tarfile.open(
                mode="r|gz", fileobj=response,
            ) as archive:
                for member in archive:
                    parts = Path(member.name).parts
                    if (len(parts) == 4 and parts[:2] == (f"KernelBench-{REVISION}", "KernelBench")
                            and parts[2] in ("level1", "level2") and parts[3].endswith(".py")
                            and member.isfile()):
                        output = tree / parts[2] / parts[3]
                        output.parent.mkdir(parents=True, exist_ok=True)
                        output.write_bytes(archive.extractfile(member).read())
            break
    return tree


def forward_only(source):
    model = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Model")
    return ast.unparse(next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "forward"))


def build():
    tree = load_sources()
    manifest = {
        "version": 1,
        "upstream": UPSTREAM,
        "revision": REVISION,
        "baseline_verification": "pending live H200 and TSim",
        "tasks": [],
        "inclusion": [],
    }
    for level, recipes in SPECS.items():
        for path in sorted((tree / f"level{level}").glob("*.py"), key=lambda p: int(p.name.split("_")[0])):
            index = int(path.name.split("_")[0])
            source = path.read_text()
            sha = sha256(source.encode()).hexdigest()
            upstream = {"kb_level": level, "kb_id": index, "filename": path.name, "source_sha256": sha}
            if index not in recipes:
                manifest["inclusion"].append({
                    **upstream, "included": False,
                    "reason": "no single-kernel CUDA-Raw adapter selected for this operator",
                })
                continue
            split = "tier_a" if index in HELD_OUT[level] else "val" if index in VAL[level] else "train"
            manifest["inclusion"].append({**upstream, "included": True, "split": split})
            task_meta = {**upstream, "name": path.stem.split("_", 1)[1],
                         "upstream_forward": forward_only(source)}
            manifest["tasks"].append(make_task(task_meta, recipes[index], split))
            if split == "tier_a":
                manifest["tasks"].append(make_task(task_meta, recipes[index], "tier_b"))
    manifest["tasks"].extend(frontier_tasks())
    counts = {split: sum(t["split"] == split for t in manifest["tasks"])
              for split in ("train", "val", "tier_a", "tier_b", "tier_c")}
    assert counts == {"train": 60, "val": 8, "tier_a": 24, "tier_b": 24, "tier_c": 8}, counts
    manifest["counts"] = counts
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MANIFEST)
    args = parser.parse_args()
    manifest = build()
    print(manifest["counts"], lock_json(args.output, manifest))


if __name__ == "__main__":
    main()
