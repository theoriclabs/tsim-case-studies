#!/usr/bin/env python3
"""Public-repository hygiene gate for tsim-case-studies.

Fails if internal Linear ticket IDs, personal CLI profiles, local paths,
private repo references, internal codenames, or broken relative markdown links
appear in tracked public files.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent

SKIP_EXTS = {".png", ".svg", ".gz", ".cubin", ".sha256"}
SKIP_FILES = {"scripts/check_public_hygiene.py", "SHA256SUMS"}

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("personal_cli_profile", re.compile(r"--profile\s+\S+|harshwork|harsh-2", re.I)),
    ("linear_ticket_id", re.compile(r"\bTHE-\d+\b")),
    ("local_filesystem_path", re.compile(r"(/Users/|/home/|C:\\Users\\)")),
    ("private_repo_or_codename", re.compile(r"\b(theoriclabs/tsim(?!-case-studies)|Yellow|railway_load|inkling2-rl|docs/benchmarks/|scripts/modal_)\b")),
    ("internal_todo_or_quota", re.compile(r"(\[NEED:|free checkpoint-storage limit|website launch plan)", re.I)),
    ("internal_jargon_in_docs", re.compile(r"\b(Law 5|Law 7|InstrRow|Refusal Moat)\b")),
]

MD_LINK_RX = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def check() -> int:
    errors: list[str] = []

    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in {".git", ".venv", "__pycache__"}]
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            rel = fp.relative_to(ROOT).as_posix()
            if rel in SKIP_FILES or fp.suffix.lower() in SKIP_EXTS:
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            # Apply strict jargon check to markdown/top-level scripts; apply leak checks everywhere
            for label, rx in FORBIDDEN_PATTERNS:
                if label == "internal_jargon_in_docs" and fp.suffix.lower() not in {".md", ".py"}:
                    continue
                for m in rx.finditer(text):
                    ln = text[: m.start()].count("\n") + 1
                    line = text.splitlines()[ln - 1].strip()[:120]
                    errors.append(f"[{label}] {rel}:{ln} ({m.group(0)!r}) -> {line}")

            if fp.suffix.lower() == ".md":
                for m in MD_LINK_RX.finditer(text):
                    target = m.group(1)
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    path_part = target.split("#", 1)[0]
                    if not path_part:
                        continue
                    resolved = (fp.parent / path_part).resolve()
                    if not resolved.exists():
                        ln = text[: m.start()].count("\n") + 1
                        errors.append(f"[broken_md_link] {rel}:{ln} -> {target}")

    if errors:
        print(f"Public hygiene check FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Public hygiene check PASSED: 0 internal leaks, 0 broken markdown links.")
    return 0


if __name__ == "__main__":
    raise SystemExit(check())
