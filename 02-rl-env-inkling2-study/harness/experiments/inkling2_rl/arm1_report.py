"""Reconcile and compare a stopped Modal H200 RL run."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta
from decimal import Decimal
import gzip
import json
import os
from pathlib import Path
import statistics

from .arm2a_report import modal_rows, reconcile, scalar, summary
from .config import RESULTS, load_locked, lock_json
from .train_tinker_rl import read_jsonl


def h200_receipts(run):
    trace = run / "rollouts.jsonl.gz"
    if trace.exists():
        with gzip.open(trace, "rt") as file:
            yield from (json.loads(line) for line in file)
    for row in read_jsonl(run / "validation.jsonl"):
        yield row["turn1"]
        yield row["turn2"]


def reliability(run):
    events = read_jsonl(run / "steps.jsonl") + read_jsonl(run / "validation_metrics.jsonl")
    cvs = [row["timing_cv"] for row in h200_receipts(run) if row.get("timing_cv") is not None]
    crashes = sum(row["ima_crash_count"] for row in events)
    flagged = sum(row["timing_cv_flagged_count"] for row in events)
    count = sum(row["timing_cv_count"] for row in events)
    median = f"{statistics.median(cvs):.2%}" if cvs else "—"
    return ["", "## H200 reliability", "",
            f"The evaluator recorded {crashes} illegal memory access or child process crashes and "
            f"{flagged}/{count} timings above 10% CV. Median CV was {median} across the "
            f"{len(cvs):,} candidate timings retained in the rollout and validation receipts."]


async def reconcile_h200(run, metadata, *, v2=False):
    billing = await reconcile(run, metadata)
    if v2:
        await verify_v2_app_lifecycle(billing)
        return billing
    apps = read_jsonl(run / "modal_apps.jsonl")
    startup_path = run / "startup_stop.json"
    if not apps or not startup_path.exists():
        return billing
    startup, _ = load_locked(startup_path)
    app_id = apps[0]["app_id"]
    missing = billing["apps_without_usage_rows"]
    if startup["reason"] != "compiler_startup_missing_numpy" or app_id not in missing:
        return billing

    stats = await asyncio.to_thread(modal_rows, "app", "stats", app_id, "--since", billing["interval_start"])
    lifecycle = stats["lifecycle"]
    functions = stats["functions"]
    calls = functions["total"]["calls"]
    h200_calls = functions["by_name"]["h200_batch"]["counts"]["calls"]["total"]
    if lifecycle["state"] != "stopped" or calls["succeeded"] or h200_calls:
        return billing
    stopped = datetime.fromisoformat(lifecycle["stopped_at"])
    bucket_ready = stopped.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1, minutes=5)
    if datetime.fromisoformat(billing["observed_at"]) < bucket_ready:
        return billing

    billing["startup_app_without_billed_usage"] = {
        "app_id": app_id, "stopped_at": stopped.isoformat(), "failed_calls": calls["failed"],
        "successful_calls": calls["succeeded"], "h200_calls": h200_calls,
    }
    missing.remove(app_id)
    if billing["items"] and not billing["active_apps"] and not missing:
        billing["status"] = "provider_snapshot"
    return billing


async def verify_v2_app_lifecycle(billing):
    app_ids = sorted({*billing["app_ids"], *(row["app_id"] for row in billing["items"])})
    observed = datetime.fromisoformat(billing["observed_at"])
    stats = await asyncio.gather(*(asyncio.to_thread(modal_rows, "app", "stats", app_id,
                                                    "--since", billing["interval_start"]) for app_id in app_ids))
    missing = set(app_ids) - {row["app_id"] for row in billing["items"]}
    active, stopped, empty = [], [], []
    for app_id, app in zip(app_ids, stats, strict=True):
        lifecycle = app["lifecycle"]
        if lifecycle["state"] != "stopped" or not lifecycle.get("stopped_at"):
            active.append(app_id)
            continue
        stopped_at = datetime.fromisoformat(lifecycle["stopped_at"])
        stopped.append(stopped_at)
        totals = app["functions"]["total"]
        if (app_id in missing and observed >= stopped_at + timedelta(minutes=5)
                and totals["calls"]["total"] == totals["containers"]["total"] == 0):
            empty.append({"app_id": app_id, "stopped_at": stopped_at.isoformat(), "calls": 0, "containers": 0})
            missing.remove(app_id)
    billing.update(
        app_ids=app_ids, active_apps=sorted(set(active) | set(billing["active_apps"])),
        last_app_stopped_at=max(stopped).isoformat() if stopped else None,
        apps_without_usage_rows=sorted(missing), stopped_apps_without_dispatch=empty,
    )
    billing["status"] = ("provider_snapshot" if billing["items"] and not billing["active_apps"] and not missing
                         else "partial_provider_report")


def update_timings(run):
    lines = ["", "## Time by optimizer update", "",
             "| Step | Sampling s | Evaluation s | Training s | Total s |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for row in read_jsonl(run / "steps.jsonl"):
        if row.get("updated"):
            times = (row[key] for key in ("tinker_sample_s", "env_eval_s", "tinker_train_s", "step_wall_s"))
            lines.append(f"| {row['step']} | " + " | ".join(f"{seconds:.2f}" for seconds in times) + " |")
    return lines


def plot_learning_curves(run, output, final_training=None):
    os.environ.setdefault("MPLCONFIGDIR", str(RESULTS.parent / ".cache" / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    train = [(row["step"] - 1, row) for row in read_jsonl(run / "steps.jsonl") if row.get("updated")]
    if final_training is not None:
        train.append((final_training["step"], final_training))
    validation = read_jsonl(run / "validation_metrics.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, key, label in zip(axes, ("mean_reward", "fast1"), ("Mean Turn 2 reward", "Turn 2 Fast 1"), strict=True):
        ax.plot([step for step, _ in train], [row[f"{key}_t2"] for _, row in train],
                color="#2563eb", linewidth=1, marker=".", label="Train")
        ax.plot([row["step"] for row in validation], [row["turn2"][key] for row in validation],
                color="#a44b15", linewidth=2, marker="o", markersize=4, label="Held-out validation")
        ax.set(xlabel="Optimizer updates at sampling", ylabel=label)
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.grid(axis="y", color="#e2e8f0")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def usd_curve(run, billing, val):
    meta, _ = load_locked(run / "run.json")
    settled = [r for r in read_jsonl(run / "budget_ledger.jsonl") if r["event"] in ("settle", "settle_error")]
    local = sum((Decimal(r["usd"]) for r in settled), Decimal(0))
    if not local or billing["status"] != "provider_snapshot":
        return []
    scale = Decimal(billing["total_usd"]) / local
    return [(row, scale * sum((Decimal(r["usd"]) for r in settled
                              if r["time"] <= meta["started_at"] + row["wall_s"]), Decimal(0))) for row in val]


def comparison(run, billing, parity, parity_bill):
    physical_val = read_jsonl(run / "validation_metrics.jsonl")
    parity_val = read_jsonl(parity / "validation_metrics.jsonl")
    physical_40 = next((r["turn2"] for r in physical_val if r["step"] == 40), {})
    parity_40 = next((r["turn2"] for r in parity_val if r["step"] == 40), {})
    lines = ["", "## Step 40 validation preview", "",
             "Each arm scored the same eight held-out tasks using its own training oracle.", "",
             "| Turn 2 metric | Arm 1 physical H200 | Arm 2a TSim parity |", "| --- | ---: | ---: |"]
    for key, label, fmt in (("fast0", "Fast 0", ".1%"), ("fast1", "Fast 1", ".1%"),
                            ("fast2", "Fast 2", ".1%"), ("geomean_passing", "Passing geomean", ".3f"),
                            ("mean_reward", "Mean reward", ".3f")):
        values = [f"{row[key]:{fmt}}" if row.get(key) is not None else "—" for row in (physical_40, parity_40)]
        lines.append(f"| {label} | {values[0]} | {values[1]} |")
    if not physical_40:
        lines.extend(("", "The run ended before Arm 1 produced Step 40 validation."))
    if billing["status"] == parity_bill["status"] == "provider_snapshot":
        lines.extend(("", "## Modal cost and validation per dollar", "",
                      "| Arm | Updates | Reconciled Modal USD | USD per update | Updates per USD |",
                      "| --- | ---: | ---: | ---: | ---: |"))
        for arm, path, bill in (("Arm 1", run, billing), ("Arm 2a", parity, parity_bill)):
            result, _ = load_locked(path / "run_result.json")
            steps, cost = result["step"], Decimal(bill["total_usd"])
            lines.append(f"| {arm} | {steps} | {cost:.6f} | {scalar(cost / steps if steps else None)} | "
                         f"{scalar(steps / cost if cost else None)} |")
        common = min(Decimal(billing["total_usd"]), Decimal(parity_bill["total_usd"]))
        lines.extend(("", f"At a common **${common:.6f}** budget, the latest affordable validation checkpoints were estimated "
                           "by scaling cumulative ledger settlements to each arm’s reconciled bill.", "",
                      "| Arm | Step | Estimated USD | Fast 1 | Fast 2 | Reward |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"))
        for arm, curve in (("Arm 1", usd_curve(run, billing, physical_val)),
                           ("Arm 2a", usd_curve(parity, parity_bill, parity_val))):
            affordable = [(row, cost) for row, cost in curve if cost <= common]
            if affordable:
                row, cost = affordable[-1]
                metrics = row["turn2"]
                lines.append(f"| {arm} | {row['step']} | {cost:.6f} | {scalar(metrics['fast1'])} | "
                             f"{scalar(metrics['fast2'])} | {scalar(metrics['mean_reward'])} |")
            else:
                lines.append(f"| {arm} | — | — | — | — | — |")
    return lines


def v2_sampling_lines(run):
    rows = [r for r in read_jsonl(run / "steps.jsonl") if r.get("updated")]
    if not rows:
        return []
    first = rows[0]
    lines = ["", "## Within-prompt completion diversity", "",
             "All 440 Arm 1 v1 Turn 1 prompt groups contained eight identical drafts (unique ratio 0.125). "
             "Arm 1 v2 requested each Turn 1 draft with a distinct seed. Each ratio averages the fraction "
             "of distinct response texts across the eight prompt groups.", "",
             "| Turn | First update | Mean over updates | Median | Minimum | Updates above 0.70 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for turn in (1, 2):
        key = f"turn{turn}_unique_ratio"
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            lines.append(f"| {turn} | {scalar(first.get(key))} | {statistics.mean(values):.4f} | "
                         f"{statistics.median(values):.4f} | {min(values):.4f} | "
                         f"{sum(value > .70 for value in values)}/{len(values)} |")
    lines.extend(("", f"The first update used {first['datums']} datums with CISPO loss sum "
                   f"{first['loss']['loss:sum']:.6g} and {first['infra_error_count']} infrastructure errors."))
    return lines


def v2_run_lines(run, metadata, result, billing, final_training):
    lines = ["", "## Arm 1 v2 run and budget", "",
             f"`N_modal_v2 = {result['step']}` completed optimizer updates over {result['wall_s']:.3f} wall-clock seconds. "
             f"The run used seed {metadata['seed']} "
             f"and limits of {metadata['max_steps']} updates, {metadata['max_wall_hours']} hours and "
             f"${metadata['budget_usd']:.2f} of Modal spend.", ""]
    if billing["status"] == "provider_snapshot":
        lines.extend((f"Arm 1 v1 and v2 together cost **${billing['combined_arm1_usd']}**. "
                      f"The v2 per-app snapshot recorded {len(billing['active_apps'])} active run apps "
                      f"and {billing['workspace_running_containers']} running workspace containers.", ""))
    failed = [row for row in read_jsonl(run / "steps.jsonl") if row.get("error_type") and not row.get("updated")]
    if failed:
        lines.extend((f"{len(failed)} aborted training attempts recorded "
                      f"{sum(row['infra_error_count'] for row in failed)} infrastructure-error evaluations. "
                      "These attempts produced no optimizer update.", ""))
    cleanup_path = run / "v1_checkpoint_cleanup.json"
    if cleanup_path.exists():
        cleanup, _ = load_locked(cleanup_path)
        lines.extend((f"The Tinker inventory dropped from {cleanup['before_inventory_bytes'] / 1e9:.2f} GB to "
                      f"{cleanup['after_inventory_bytes'] / 1e9:.2f} GB before launch. The cleanup removed "
                      f"{len(cleanup['deleted'])} checkpoints and retained {len(cleanup['kept'])} v1 samplers.", ""))
    budget = result["budget"]
    lines.append(f"At shutdown the ledger reported ${budget['phase_metered_usd']} metered, "
                 f"${budget['phase_liability_usd']} in liability, and {budget['unsettled']} unsettled reservations. "
                 "Each recent known settlement contributes 1.15 times its estimate to liability. "
                 "The ledger also retains outstanding reservation windows and anchors against available provider usage.")
    lines.extend(v2_sampling_lines(run))
    if final_training is not None:
        lines.extend(("", f"The final policy at step {final_training['step']} generated a complete training batch "
                      f"with Turn 2 mean reward {final_training['mean_reward_t2']:.3f} "
                      f"and Fast 1 of {final_training['fast1_t2']:.1%}. "
                      "The learning curve includes this batch. It produced no optimizer update."))
    validated = {row["step"] for row in read_jsonl(run / "validation_metrics.jsonl")}
    if result["step"] not in validated:
        lines.extend(("", f"The final sampler at step {result['step']} has no held-out validation receipt. "
                      f"The latest recorded validation step is {max(validated) if validated else 'unavailable'}."))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--v2", action="store_true", help="write the Arm 1 v2 receipts and learning curves")
    args = parser.parse_args()
    run = args.run_dir
    metadata, _ = load_locked(run / "run.json")
    result, _ = load_locked(run / "run_result.json")
    if metadata["arm"] != "modal_h200":
        raise ValueError("expected an Arm 1 run")
    if args.v2 != (metadata.get("progress_log") == "arm1_v2_progress.log"):
        raise ValueError("the report version must match the run's progress log")
    billing = asyncio.run(reconcile_h200(run, metadata, v2=args.v2))
    prefix = "arm1_v2" if args.v2 else "arm1"
    if args.v2 and billing["total_usd"] is not None:
        v1, _ = load_locked(RESULTS / "arm1_modal_billing.json")
        if set(billing["app_ids"]) & set(v1["app_ids"]):
            raise ValueError("Arm 1 v2 and v1 billing apps overlap")
        billing["arm1_v1_usd"] = v1["total_usd"]
        billing["combined_arm1_usd"] = str(Decimal(v1["total_usd"]) + Decimal(billing["total_usd"]))
    lock_json(RESULTS / f"{prefix}_modal_billing.json", billing)
    plot_path = run / f"{prefix}_learning_curves.png"
    final_training = None
    if args.v2:
        final_training = next((row for row in reversed(read_jsonl(run / "steps.jsonl"))
                               if row["step"] == result["step"] and not row.get("updated")
                               and row.get("turn2_unique_ratio") is not None and row.get("mean_reward_t2") is not None), None)
    plot_learning_curves(run, plot_path, final_training)
    title = "Arm 1 v2 Modal-H200-RL" if args.v2 else "Arm 1 Modal-H200-RL"
    report = summary(run, result, billing, title=title, backend="physical H200",
                     learning_plot=f"{run.name}/{plot_path.name}")
    lines = []
    startup = run / "startup_stop.json"
    if startup.exists():
        stopped, _ = load_locked(startup)
        lines.extend(("", "## Startup recovery", "",
                      f"The initial compiler image failed to start at step {stopped['result']['step']} because a local import "
                      "required NumPy. The fixed runner restored the saved optimizer state under the same wall clock, "
                      "budget, and run ID."))
    if billing.get("startup_app_without_billed_usage"):
        failed = billing["startup_app_without_billed_usage"]["failed_calls"]
        lines.append(f"Modal reported {failed} failed startup calls, zero H200 calls, and no billed usage row for that app.")
    lines.extend(reliability(run) + update_timings(run))
    if args.v2:
        lines.extend(v2_run_lines(run, metadata, result, billing, final_training))
    else:
        parity_bill, _ = load_locked(RESULTS / "arm2a_modal_billing.json")
        parity = RESULTS / f"tsim_parity-{parity_bill['run_id']}"
        lines.extend(comparison(run, billing, parity, parity_bill))
    (RESULTS / f"{prefix}_summary.md").write_text(report + "\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in billing.items() if k != "items"}))
    stopped_at = billing["last_app_stopped_at"]
    recent_stop = bool(stopped_at and datetime.fromisoformat(billing["observed_at"]) <
                       datetime.fromisoformat(stopped_at) + timedelta(minutes=5))
    if billing["status"] != "provider_snapshot" or billing["workspace_running_containers"] or recent_stop:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
