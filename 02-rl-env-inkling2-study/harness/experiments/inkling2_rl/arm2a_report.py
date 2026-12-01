"""Reconcile a stopped Arm 2a run and render its checkpoint learning curves."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import gzip
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import modal

from .config import RESULTS, load_locked, lock_json
from .train_tinker_rl import latest_optimizer_state, read_jsonl


def modal_rows(*command):
    output = subprocess.run([sys.executable, "-m", "modal", *command, "--json", "--profile",
                             os.environ.get("MODAL_PROFILE", "default")],
                            check=True, capture_output=True, text=True, timeout=30)
    return json.loads(output.stdout)


async def reconcile(run, metadata):
    app_ids = {row["app_id"] for row in read_jsonl(run / "modal_apps.jsonl")}
    apps = await asyncio.to_thread(modal_rows, "app", "list")
    active = [r["app_id"] for r in apps if r["app_id"] in app_ids and
              (r["state"] != "stopped" or int(r["tasks"]) > 0)]
    stopped_at = max((datetime.fromisoformat(r["stopped_at"]) for r in apps
                      if r["app_id"] in app_ids and r.get("stopped_at")), default=None)
    containers = await asyncio.to_thread(modal_rows, "container", "list")
    start = datetime.fromtimestamp(metadata["started_at"], timezone.utc).replace(minute=0, second=0, microsecond=0)
    observed = datetime.now(timezone.utc)
    end = observed.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    report = await modal.Workspace.from_context().billing.report.aio(
        start=start, end=end, resolution="h", tag_names=["inkling2_phase", "inkling2_run"],
    )
    items = [r for r in report if r.object_id in app_ids or r.tags.get("inkling2_run") == metadata["run_id"]]
    by_resource = Counter()
    for row in items:
        by_resource.update(row.cost_by_resource)
    missing = sorted(app_ids - {r.object_id for r in items})
    return {
        "status": "provider_snapshot" if items and not active and not missing else "partial_provider_report",
        "run_id": metadata["run_id"], "observed_at": observed.isoformat(), "interval_start": start.isoformat(),
        "interval_end": end.isoformat(), "app_ids": sorted(app_ids), "active_apps": active,
        "last_app_stopped_at": stopped_at.isoformat() if stopped_at else None,
        "workspace_running_containers": len(containers), "apps_without_usage_rows": missing,
        "total_usd": str(sum((r.cost for r in items), Decimal(0))) if items else None,
        "resource_usd": {k: str(v) for k, v in sorted(by_resource.items())},
        "items": [{"app_id": r.object_id, "description": r.description, "usd": str(r.cost),
                   "resource_usd": {k: str(v) for k, v in r.cost_by_resource.items()}} for r in items],
    }


def scalar(value):
    return "—" if value is None else f"{value:.4g}"


def missing_instructions(refusals):
    counts = Counter()
    for r in refusals:
        if r.get("code") != "UNSUPPORTED_OPCODE":
            continue
        demand = r.get("demand", [])
        opcodes = {d.get("opcode") or d.get("mnemonic") for d in demand} - {None}
        counts.update(opcodes or {r.get("opcode") or r.get("mnemonic") or r.get("detail", "Unspecified")})
    return counts


def valid_oracle_replies(run):
    path = run / "rollouts.jsonl.gz"
    valid = 0
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                valid += bool(row["compiled"] and row["status"] not in {"refused", "infra_error"})
    for row in read_jsonl(run / "validation.jsonl"):
        for turn in ("turn1", "turn2"):
            item = row[turn]
            valid += bool(item["compiled"] and item["status"] not in {"refused", "infra_error"})
    return valid


def summary(run, result, billing, *, title="Arm 2a TSim-H200-RL Parity", backend="CPU-only", learning_plot=None):
    attempts = read_jsonl(run / "steps.jsonl")
    steps = [r for r in attempts if r.get("updated")]
    val = read_jsonl(run / "validation_metrics.jsonl")
    ledger = read_jsonl(run / "budget_ledger.jsonl")
    checkpoints = read_jsonl(run / "checkpoints.jsonl")
    refusals = read_jsonl(run / "refusals.jsonl")
    events = attempts + val
    train_rollouts = sum(r["rollouts_evaluated"] for r in attempts)
    val_rollouts = sum(r["rollouts_evaluated"] for r in val)
    oracle = sum(r["oracle_requests"] for r in events)
    recorded_refusals = sum(r["refusal_count"] for r in events)
    infra_errors = sum(r["infra_error_count"] for r in events)
    valid_turns = train_rollouts + val_rollouts - recorded_refusals - infra_errors
    valid_oracle = valid_oracle_replies(run)
    usd = Decimal(billing["total_usd"]) if billing["status"] == "provider_snapshot" else None
    settled = [r for r in ledger if r["event"] in {"settle", "settle_error"} and not r.get("unknown")]
    active = sum((Decimal(r["active_usd"]) for r in settled), Decimal(0))
    dwell = sum((Decimal(r["usd"]) - Decimal(r["active_usd"]) for r in settled), Decimal(0))
    uncertain = sum((Decimal(r["usd"]) for r in ledger if r["event"] == "settle_error" and r.get("unknown")), Decimal(0))
    last = latest_optimizer_state(checkpoints) or {}
    interruption_path = run / "checkpoint_storage_stop.json"
    interruption, _ = load_locked(interruption_path) if interruption_path.exists() else ({}, None)
    cleanup_path = run / "checkpoint_cleanup.json"
    cleanup, _ = load_locked(cleanup_path) if cleanup_path.exists() else ({}, None)
    reason = interruption["reason"] if interruption.get("result") == result else result["reason"]
    lines = [f"# {title}", "", f"Run `{run.name}` ended at **{result['step']} updates** and "
             f"{result['wall_s'] / 3600:.3f} hours. Stop reason `{reason}`.", "",
             f"Evaluated {train_rollouts:,} training candidate turns and {val_rollouts:,} validation candidate turns.",
             f"There were {valid_turns:,} candidate turns and {valid_oracle:,} compiled oracle replies after excluding "
             "refusals and infrastructure errors.",
             f"Sampling logged {sum(r['tinker_429_count'] for r in events)} HTTP 429s. "
             f"The environment reported {infra_errors} candidate infrastructure errors.", ""]
    if interruption:
        stopped_step = interruption["result"]["step"]
        lines.extend((f"Tinker closed the training client at step {stopped_step} when the organization reached its "
                      "free checkpoint-storage limit. The optimizer state at that step was verified in Tinker.", ""))
    if cleanup:
        lines.extend((f"Tinker verified removal of {len(cleanup['removed'])} superseded recovery states and retention of "
                      f"{len(cleanup['preserved'])} protected checkpoint paths before resume.", ""))
    interrupted_turns = sum(r["rollouts_evaluated"] for r in attempts if r.get("error_type") == "CancelledError")
    if interrupted_turns:
        lines.extend((f"Interrupted attempts evaluated {interrupted_turns} candidate turns before cancellation. "
                      "The rollout and refusal totals include those turns.", ""))
    if usd is not None:
        per_step = f"${usd / result['step']:.6f}" if result["step"] else "—"
        per_rollout = f"${usd / valid_turns:.8f}" if valid_turns else "—"
        per_oracle = f"${usd / valid_oracle:.8f}" if valid_oracle else "—"
        lines.extend((f"Modal billed **${usd}** for the {backend} run, {per_step} per optimizer update and "
                      f"{per_rollout} per valid candidate turn. Each valid compiled oracle reply cost {per_oracle}.",
                      f"The ledger estimated ${active:.6f} active and ${dwell:.6f} dwell and dispatch overhead. "
                      f"Uncertain calls reserved ${uncertain:.6f}. Modal reports resource totals at the app level.",
                      f"The provider total minus the local estimate was ${usd - active - dwell - uncertain:.6f}.", ""))
    lines.extend((f"Refusal log contains {len(refusals)} entries. Candidate receipts report {recorded_refusals}/{oracle} "
                  f"refusals among compiled candidates ({recorded_refusals / oracle:.2%})." if oracle else
                  f"Refusal log contains {len(refusals)} entries. No candidate oracle replies were recorded.", ""))
    opcodes = missing_instructions(refusals)
    if opcodes:
        lines.extend(("| Missing SASS form | Refusals |", "| --- | ---: |"))
        lines.extend(f"| {op} | {count} |" for op, count in opcodes.most_common(10))
        lines.append("")
    if steps:
        lines.extend(("## Median time per successful update", "", "| Sampling s | Environment s | Training s | Total s |",
                      "| ---: | ---: | ---: | ---: |",
                      "| " + " | ".join(f"{statistics.median(r[key] for r in steps):.2f}"
                                         for key in ("tinker_sample_s", "env_eval_s", "tinker_train_s", "step_wall_s")) + " |", ""))
        if all(not row.get("optimizer") for row in steps):
            lines.extend(("Training diagnostics included finite CISPO loss and acknowledged optimizer updates. "
                          "Tinker supplied no gradient norm in these receipts.", ""))
    lines.extend(("## Learning curves", "", "The step column identifies the policy that generated the rollouts. "
                  "Training rollouts for a step precede the next optimizer update. Metrics use Turn 2.", ""))
    if learning_plot:
        lines.extend((f"![Training and held-out validation reward and Fast 1 over optimizer updates]({learning_plot})", ""))
    lines.extend(("| Split | Step | Compile rate | Fast 0 | Fast 1 | Fast 1.5 | Fast 2 | Geomean passing | Mean reward |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
    selected = {0, result["step"] - 1, *(r["step"] for r in checkpoints if r["name"].startswith("step-"))}
    for row in steps:
        policy_step = row["step"] - 1
        if policy_step in selected:
            learning_row(lines, "Train", policy_step,
                         {k.removesuffix("_t2"): v for k, v in row.items() if k.endswith("_t2")})
    for row in val:
        learning_row(lines, "Val", row["step"], row["turn2"])
    lines.extend(("", "## Checkpoints", ""))
    if last:
        lines.append(f"- Latest optimizer state at step {last['step']}. `{last['state_path']}`")
    sampler = next((r for r in reversed(checkpoints) if r.get("sampler_path")), None)
    if sampler:
        lines.append(f"- Latest sampler at step {sampler['step']}. `{sampler['sampler_path']}`")
    milestones = sorted({r["step"] for r in checkpoints if r["name"].startswith("step-") and r.get("sampler_path")})
    if milestones:
        lines.append(f"- Milestone samplers at steps {', '.join(map(str, milestones))}.")
    return "\n".join(lines) + "\n"


def learning_row(lines, split, step, metrics):
    keys = ("compile_rate", "fast0", "fast1", "fast15", "fast2", "geomean_passing", "mean_reward")
    lines.append("| " + " | ".join([split, str(step), *(scalar(metrics.get(k)) for k in keys)]) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir
    metadata, _ = load_locked(run / "run.json")
    result, _ = load_locked(run / "run_result.json")
    if metadata["arm"] != "tsim_parity":
        raise ValueError("expected an Arm 2a run")
    billing = asyncio.run(reconcile(run, metadata))
    lock_json(RESULTS / "arm2a_modal_billing.json", billing)
    hosted = (metadata.get("tsim_backend") or {}).get("mode") == "hosted"
    backend = "hosted TSim" if hosted else "CPU-only"
    (RESULTS / "arm2a_summary.md").write_text(summary(run, result, billing, backend=backend))
    print(json.dumps({k: v for k, v in billing.items() if k != "items"}))
    if billing["status"] != "provider_snapshot" or billing["workspace_running_containers"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
