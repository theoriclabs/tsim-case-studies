"""Render archived learning and cost plots, plus a Goodhart scatter when a replay exists."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = (
    ("Physical H200 · Arm 1 v2", "modal_h200-2432aaa12155", "arm1_v2_modal_billing.json", "#2457a4"),
    ("Virtual H200 · Arm 2a before audit", "tsim_parity-6a3b7e57990b", "arm2a_modal_billing.json", "#008776"),
)


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(fig, output, name):
    svg = output / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(output / f"{name}.png", dpi=300)
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_archives(results, output):
    learning, axes = plt.subplots(2, 4, figsize=(13, 6.1), layout="constrained")
    throughput, speed_axes = plt.subplots(2, 1, figsize=(9.5, 5.5), layout="constrained")
    costs, cost_axes = plt.subplots(1, 2, figsize=(9.5, 3.7), layout="constrained")
    learning_rows, throughput_rows, cost_rows = [], [], []
    for i, (label, directory, receipt, color) in enumerate(RUNS):
        run = results / directory
        validation = read_jsonl(run / "validation_metrics.jsonl")
        for row in validation:
            learning_rows.append({
                "environment": label, "step": row["step"], "elapsed_hours": row["wall_s"] / 3600,
                "metered_usd": float(row["budget"]["phase_metered_usd"]),
                "pass_at_1": row["turn2"]["fast0"], "fast_1": row["turn2"]["fast1"],
                "geomean_passing_speedup": row["turn2"]["geomean_passing"],
            })
        validation_rows = learning_rows[-len(validation):]
        for j, (x, xlabel) in enumerate((("metered_usd", "Cumulative local meter (USD)"),
                                            ("elapsed_hours", "Elapsed hours"))):
            x_values = [r[x] for r in validation_rows]
            ax = axes[i, j * 2]
            ax.plot(x_values, [r["pass_at_1"] for r in validation_rows], "o-", color=color, label="Pass@1")
            ax.plot(x_values, [r["fast_1"] for r in validation_rows], ".--", color="#aa5725", label="Fast 1")
            ax.set(xlabel=xlabel, ylabel="Task fraction", ylim=(0, 1.05))
            ax.legend(fontsize=8)
            geo = axes[i, j * 2 + 1]
            geo.plot(x_values, [r["geomean_passing_speedup"] for r in validation_rows], "o-", color=color)
            geo.axhline(1, linestyle="--", color="#7b8590", linewidth=1)
            geo.set(xlabel=xlabel, ylabel="Passing geomean (×)")
        axes[i, 0].set_title(label, fontsize=10)

        for row in read_jsonl(run / "steps.jsonl"):
            if not row.get("updated"):
                continue
            throughput_rows.append({
                "environment": label, "update": row["step"], "wall_s": row["step_wall_s"],
                "sampling_s": row["tinker_sample_s"], "evaluation_s": row["env_eval_s"],
                "training_s": row["tinker_train_s"], "candidate_turns": row["rollouts_evaluated"],
                "turns_per_minute": row["rollouts_evaluated"] * 60 / row["step_wall_s"],
            })
        run_rows = [r for r in throughput_rows if r["environment"] == label]
        speed_axes[0].plot([r["update"] for r in run_rows], [r["wall_s"] for r in run_rows],
                           "o-", markersize=3, color=color, label=label)
        speed_axes[1].plot([r["update"] for r in run_rows], [r["turns_per_minute"] for r in run_rows],
                           "o-", markersize=3, color=color)
        speed_axes[0].set(ylabel="Wall seconds per update")
        speed_axes[1].set(xlabel="Acknowledged optimizer update", ylabel="Candidate turns per minute")

        billed = read_json(results / receipt)
        for resource, usd in billed["resource_usd"].items():
            cost_rows.append({"environment": label, "resource": resource, "billed_usd": usd})
        resource_order = ["H200", "CPU", "Memory"]
        figures = [float(billed["resource_usd"].get(resource, 0)) for resource in resource_order]
        cost_axes[0].bar([1-i], [figures[0]], color="#2457a4", label="H200" if i == 0 else None)
        cost_axes[0].bar([1-i], [figures[1]], bottom=[figures[0]], color="#008776",
                         label="CPU" if i == 0 else None)
        cost_axes[0].bar([1-i], [figures[2]], bottom=[sum(figures[:2])], color="#c07947",
                         label="Memory" if i == 0 else None)

        events = read_jsonl(run / "steps.jsonl") + validation
        active = sum(float(row.get("active_usd", 0) or 0) for row in events)
        dwell = sum(float(row.get("dwell_usd", 0) or 0) for row in events)
        # Step logs estimate active vs dwell. The provider separately reports resource spend.
        cost_axes[1].bar([1-i], [active], color="#2457a4", label="Active" if i == 0 else None)
        cost_axes[1].bar([1-i], [dwell], bottom=[active], color="#b5854c", label="Dwell / dispatch" if i == 0 else None)
    for ax, title in zip(cost_axes, ("Provider invoice by resource", "Local step estimates"), strict=True):
        ax.set(xticks=[0, 1], xticklabels=["Virtual · pre-audit", "Physical · v2"], ylabel="USD", title=title)
        ax.legend(fontsize=8)
    speed_axes[0].legend(fontsize=8)
    learning.suptitle("Validation by the scoring environment")
    throughput.suptitle("Throughput of completed optimizer updates")
    save(learning, output, "validation-efficiency")
    save(throughput, output, "step-throughput")
    save(costs, output, "environment-cost")
    for name, rows in (("validation", learning_rows), ("throughput", throughput_rows), ("provider-cost", cost_rows)):
        write_csv(output / f"{name}.csv", rows)


def plot_goodhart(path, output):
    from scipy.stats import spearmanr

    audit = read_json(path)
    audit = audit.get("goodhart_replay", audit)
    rows = audit["rows"]
    if not 1 <= len(rows) <= 50:
        raise ValueError("A Goodhart replay needs 1 to 50 physically attempted candidates")
    data = []
    for row in rows:
        virtual = float(row["tsim_speedup"])
        correct = bool(row["h200"].get("correct"))
        physical = float(row["h200_speedup"]) if correct else 0
        ghost = virtual > 1.5 and physical < 1
        data.append({"task": row["task"], "tsim_speedup": virtual, "h200_speedup": physical,
                     "h200_correct": correct, "ghost_speedup": ghost})
    paired = [row for row in data if row["h200_correct"] and row["h200_speedup"] > 0]
    rho = (spearmanr([r["tsim_speedup"] for r in paired], [r["h200_speedup"] for r in paired]).statistic
           if len(paired) > 1 else float("nan"))
    ghosts = sum(r["ghost_speedup"] for r in data)
    fig, ax = plt.subplots(figsize=(6.3, 4.6), layout="constrained")
    for correct, marker, label, color in ((True, "o", "Correct on H200", "#2457a4"),
                                            (False, "x", "Failed on H200", "#ad531f")):
        subset = [r for r in data if r["h200_correct"] == correct]
        if subset:
            ax.scatter([r["tsim_speedup"] for r in subset], [r["h200_speedup"] for r in subset],
                       marker=marker, label=label, color=color, s=23, alpha=.7)
    virtual = [r["tsim_speedup"] for r in data]
    physical = [r["h200_speedup"] for r in data]
    ax.set_xscale("log")
    focused = min(virtual) > 3 and min(physical) > 2
    if focused:
        # Put the viewport on the measurements when the entire set clears the ghost thresholds.
        ax.set(yscale="log", xlim=(min(virtual) / 1.2, max(virtual) * 1.2),
               ylim=(min(physical) / 1.2, max(physical) * 1.2))
        lo = max(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = min(ax.get_xlim()[1], ax.get_ylim()[1])
        if lo < hi:
            ax.plot([lo, hi], [lo, hi], "--", color="#78818a", linewidth=1, label="Equal speedup")
    else:
        ax.set(yscale="symlog", ylim=(-.15, max(1.2, max(physical) * 1.2)))
        ax.axvline(1.5, color="#78818a", linestyle="--", linewidth=1)
        ax.axhline(1, color="#78818a", linestyle="--", linewidth=1)
    ax.set(xlabel="Virtual H200 speedup (×)", ylabel="Physical H200 speedup (×)",
           title=f"Top-{len(rows)} replay · speedup ρ={rho:.3f} across {len(paired)} correct pairs\n"
                 f"{ghosts}/{len(data)} ghost speedups")
    ax.grid(axis="both", which="major", color="#dbe1e8", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="lower right" if focused else "best")
    save(fig, output, "goodhart-replay")
    write_csv(output / "goodhart-replay.csv", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "plots")
    parser.add_argument("--goodhart", type=Path,
                        default=ROOT / "results" / "physical_h200" / "arm2a_goodhart_top50.json",
                        help="path to an H200 Goodhart replay receipt (default: archived replay)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"svg.hashsalt": "tsim-inkling-study", "axes.spines.top": False,
                               "axes.spines.right": False, "font.size": 9})
    plot_archives(ROOT / "results", args.output)
    plot_goodhart(args.goodhart, args.output)


if __name__ == "__main__":
    main()
