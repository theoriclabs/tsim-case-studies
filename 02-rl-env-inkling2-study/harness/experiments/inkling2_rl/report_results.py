"""Generate a scorecard and cost, step, and wall-time learning curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .config import RESULTS, load_locked


def value(x, percentage=False):
    if x is None:
        return "—"
    return f"{x:.1%}" if percentage else f"{x:.4g}"


def arm0_tables(base):
    lines = []
    if base["metrics"]:
        lines.extend(("## Arm 0 correctness and repair", "",
                      "| Split | Pass | Tasks | Turn 1 compile | Turn 1 Fast 0 | Turn 2 compile | Turn 2 Fast 0 | Repair |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"))
        for split, modes in base["metrics"].items():
            for mode, scores in modes.items():
                fields = [split, mode, str(scores["turn1"]["tasks"])]
                for turn in ("turn1", "turn2"):
                    fields.extend(value(scores[turn][key], True) for key in ("compile_rate", "fast_0"))
                fields.append(value(scores["repair_rate"], True))
                lines.append("| " + " | ".join(fields) + " |")

        for reference, label in (("naive", "naive CUDA"), ("eager", "PyTorch Eager"),
                                 ("torch_compile", "torch.compile")):
            lines.extend(("", f"## Arm 0 speedup vs {label}", "",
                          "| Split | Pass | Turn | Tasks with reference | Fast 1 | Fast 1.5 | Fast 2 | Geomean passing | Geomean all tasks |",
                          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"))
            for split, modes in base["metrics"].items():
                for mode, scores in modes.items():
                    for turn in ("turn1", "turn2"):
                        stats = scores[turn][reference]
                        fields = [split, mode, turn, str(stats["tasks_with_reference"])]
                        fields.extend(value(stats[f"fast_{limit}"], True) for limit in (1, 1.5, 2))
                        fields.extend(value(stats[key]) for key in ("geomean_passing", "geomean_all_tasks"))
                        lines.append("| " + " | ".join(fields) + " |")

    sanity = base.get("train_sanity", {})
    if sanity.get("groups"):
        lines.extend(("", f"Train sanity groups {sanity['groups']}, with {sanity['all_fail']} all-fail, "
                         f"{sanity['mixed']} mixed and {sanity['all_pass']} all-pass."))
    return lines


def markdown(preflight, base, billing=None):
    lines = ["# Inkling 2 Mini H200 experiment", "", f"Phase 0 **{preflight['status']}**",
             f"Phase 1 **{base['status']}**", "",
             "| Preflight metric | Result |", "| --- | ---: |"]
    for key, percentage in [("spearman_rho", False), ("inversion_rate", True),
                            ("tsim_refusal_rate", True), ("unsupported_opcode_rate", True),
                            ("tsim_median_cold_eval_s", False), ("tsim_median_candidate_s", False),
                            ("h200_median_eval_s", False)]:
        lines.append(f"| {key} | {value(preflight['correlation'].get(key), percentage)} |")
    audit = preflight["correlation"]
    lines.extend((f"| Paired audit timings | {audit['paired_timings']}/{audit['candidate_count']} |",
                  f"| Qualified inverted pairs | {audit['inversions']}/{audit['qualified_pairs']} |",
                  f"| Harness errors | {audit['harness_errors']} |"))
    baselines = list(preflight["baselines"].values())
    lines.extend(("", "| Baseline receipts | Count |", "| --- | ---: |",
                  f"| Tasks attempted | {len(baselines)} |",
                  f"| H200 independently verified | {sum(r['h200']['status'] == 'ok' for r in baselines)}/124 |",
                  f"| Verified expected-output banks | {preflight.get('verification', {}).get('expected_banks', 0)}/92 |",
                  f"| TSim verified and timed | {sum(r.get('tsim', {}).get('status') == 'ok' for r in baselines)}/92 |",
                  f"| Eager and Inductor timings | {sum(r.get('eager_h200_us') is not None and r.get('torch_compile_h200_us') is not None for r in baselines)}/56 |"))
    repaired = sorted(name for name, row in preflight["baselines"].items() if row.get("frozen_h200_attempt"))
    if repaired:
        lines.extend(("", "Calibration repairs with original attempts retained include "
                      + ", ".join(f"`{name}`" for name in repaired) + ". The compilation receipt records the source and cubin digests."))
    if base.get("planned_groups"):
        lines.extend(("", f"Arm 0 completed **{base['completed_groups']}/{base['planned_groups']}** evaluation groups."))
    if base.get("checkpointed_draft_groups"):
        lines.extend(("", f"The local checkpoint contains Turn 1 samples for {base['checkpointed_draft_groups']} additional groups."))
    events = base.get("tinker_requests", [])
    successful = [event["wall_s"] for event in events if event["status"] == 200]
    if successful:
        limits = sum(event["status"] == 429 for event in events)
        lines.extend(("", f"Tinker recorded {len(successful)} successful requests and {limits} HTTP 429 responses. "
                          f"The median request wall time including queueing was {statistics.median(successful):.2f} s."))
    lines.extend(["", *arm0_tables(base)])
    lines.extend(("", "| Phase | Reserved or metered USD | Settled meter USD | Modal billed USD |",
                  "| --- | ---: | ---: | ---: |"))
    for label, report in (("Phase 0", preflight), ("Phase 1", base)):
        budget = report["budget"]
        phase = label.lower().replace(" ", "")
        actual = billing["phase_usd"].get(phase, "0") if billing and billing["status"] == "provider_snapshot" else "—"
        lines.append(f"| {label} | {budget['phase_liability_usd']} | {budget['phase_metered_usd']} | {actual} |")
    if billing and billing.get("total_usd") is not None:
        stage1c = billing.get("stage1c_usd")
        stages = "Stage 1" if billing.get("stage1_final_usd") else (
            "Stages 1a, 1b, and 1c combined" if stage1c is not None else "Stages 1a and 1b combined"
        )
        latest = f"Stage 1c accounted for ${stage1c}. " if stage1c is not None else ""
        if billing.get("stage1_final_usd"):
            latest += f"The final Arm 0 resume accounted for ${billing['stage1_final_usd']}. "
        lines.extend(("", f"Modal recorded **${billing['total_usd']}** for {stages}. "
                         f"{latest}"
                         f"Stage 1b accounted for ${billing.get('stage1b_usd', '—')}. "
                         f"Phase 0 accounted for ${billing['phase_usd'].get('phase0', '0')} and "
                         f"Phase 1 for ${billing['phase_usd'].get('phase1', '0')}."))
    for label, report in (("Phase 0", preflight), ("Phase 1", base)):
        if report.get("blocker"):
            lines.extend(("", f"{label} status detail — {report['blocker']}"))
    return "\n".join(lines) + "\n"


def plot(runs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    cost_quality = []
    for run in runs:
        step_rows = [json.loads(x) for x in (run / "steps.jsonl").read_text().splitlines()]
        metadata = {r["step"]: r for r in step_rows if "wall_s" in r}
        results = {}
        for line in (run / "validation.jsonl").read_text().splitlines():
            row = json.loads(line)
            results.setdefault(row["step"], []).append(row["turn2"])
        steps = sorted(results)
        quality = [sum(r["correct"] and r["speedup_vs_ref"] > 1 for r in results[s]) / len(results[s])
                   for s in steps]
        series = ([float(metadata[s]["budget"]["phase_metered_usd"]) for s in steps],
                  steps, [metadata[s]["wall_s"] / 3600 for s in steps])
        cost_quality.extend(zip(series[0], quality))
        for ax, xs in zip(axes, series, strict=True):
            ax.plot(xs, quality, marker="o", label=run.name)
    frontier = []
    for cost, quality in sorted(cost_quality, key=lambda pair: (pair[0], -pair[1])):
        if not frontier or quality > frontier[-1][1]:
            frontier.append((cost, quality))
    if frontier:
        xs, ys = zip(*frontier, strict=True)
        axes[0].step(xs, ys, where="post", linestyle="--", color="black", label="Pareto frontier")
    for ax, label in zip(axes, ("Modal USD", "RL step", "Hours"), strict=True):
        ax.set(xlabel=label, ylabel="Validation Fast 1", ylim=(0, 1))
        ax.legend()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "stage1_report.md")
    parser.add_argument("--training-run", type=Path, action="append", default=[])
    args = parser.parse_args()
    preflight, _ = load_locked(RESULTS / "phase0_preflight.json")
    base, _ = load_locked(RESULTS / "phase1_base_eval.json")
    billing = None
    for name in ("stage1_final_modal_billing.json", "stage1c_modal_billing.json", "stage1b_modal_billing.json"):
        if (RESULTS / name).exists():
            billing, _ = load_locked(RESULTS / name)
            break
    args.output.write_text(markdown(preflight, base, billing))
    if args.training_run:
        plot(args.training_run, args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
