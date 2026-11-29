"""Regenerate the study figures and paired-candidate table from archived receipts."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

from check_archive import ROOT, check, load

CHIPS = ("h200", "b300")
TASKS = ("Residual RMSNorm", "SwiGLU", "Decode projection")
COLORS = ("#2558a0", "#008478", "#b86220")
PLOTS = ROOT / "plots"


def save(fig, name):
    svg = PLOTS / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.close(fig)


def candidate_rows(chip, recorded, measured, label):
    physical_key = "h200_median_us" if chip == "h200" else "gpu_median_us"
    physical = {row["id"]: row for row in measured["candidates"]}
    baseline = physical[recorded["baseline_id"]][physical_key]
    for row in recorded["rounds"]:
        if row["id"] not in physical:
            continue
        other = physical[row["id"]]
        prediction = other["tsim_predicted_us"]
        if prediction is None:
            prediction = other["tsim_cycles"] / 2032 + 1.540
        yield {
            "gpu": chip.upper(), "task": label, "round": row["round"], "id": row["id"],
            "simulated_us": prediction, "physical_us": other[physical_key],
            "physical_speedup": baseline / other[physical_key],
        }


def main():
    check()
    PLOTS.mkdir(exist_ok=True)
    matplotlib.rcParams.update({"svg.hashsalt": "tsim-inference-study", "axes.spines.top": False,
                               "axes.spines.right": False, "font.size": 10})
    progression, curves = plt.subplots(2, 3, figsize=(10.8, 5.7), layout="constrained")
    parity, scatter = plt.subplots(1, 2, figsize=(8.5, 4.2), layout="constrained")
    stalls, composition = plt.subplots(2, 3, figsize=(10.8, 4.8), layout="constrained")
    rows = []
    for i, chip in enumerate(CHIPS):
        history = load(f"traces/{chip}-campaign.json")
        receipt = load(f"receipts/{chip}-cupti.json")
        for j, (label, recorded, measured) in enumerate(zip(TASKS, history["tasks"], receipt["results"])):
            pairs = list(candidate_rows(chip, recorded, measured, label))
            rows.extend(pairs)
            axis = curves[i, j]
            baseline = recorded["rounds"][0]["cycles"]
            axis.plot([r["round"] for r in recorded["rounds"]],
                      [baseline / r["cycles"] for r in recorded["rounds"]],
                      ".-", color=COLORS[j], label="TSim cycles")
            axis.scatter([r["round"] for r in pairs], [r["physical_speedup"] for r in pairs],
                         marker="s", edgecolors=COLORS[j], facecolors="white", label="CUPTI kernel")
            axis.set(title=f"{chip.upper()} · {label}", xlabel="Candidate round", yscale="log")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_yticks(([1, 10, 100], [.5, 1, 1.5, 2], [.5, 1, 2, 3, 4])[j])
            axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.yaxis.set_minor_formatter(NullFormatter())
            axis.grid(axis="y", alpha=.2)
            scatter[i].scatter([r["physical_us"] for r in pairs], [r["simulated_us"] for r in pairs],
                               color=COLORS[j], label=label)
            by_id = {r["id"]: r for r in recorded["rounds"]}
            before, after = [by_id[recorded[key]] for key in ("baseline_id", "winner_id")]
            series = [before["stall_breakdown_pct"], after["stall_breakdown_pct"]]
            shown = ("long_scoreboard", "math_pipe", "barrier", "fixed_stall", "icache_miss", "not_selected")
            bottom = [0.0, 0.0]
            for name, color in zip(shown, ("#2558a0", "#b86220", "#008478", "#95a6b8", "#8662a2", "#e0bd60")):
                heights = [row.get(name, 0) for row in series]
                composition[i, j].bar(["Baseline", "Winner"], heights, bottom=bottom, color=color,
                                      label=name.replace("_", " "))
                bottom = [b + h for b, h in zip(bottom, heights)]
            composition[i, j].set(title=f"{chip.upper()} · {label}", ylim=(0, 100))
        axis = scatter[i]
        axis.plot([1, 600], [1, 600], color="#687685", linestyle="--", linewidth=1)
        axis.set(title=chip.upper(), xscale="log", yscale="log", xlabel="Physical CUPTI duration (µs)",
                 ylabel="Simulated duration (µs)")
        axis.grid(alpha=.2)
    curves[0, 0].legend(fontsize=8)
    scatter[0].legend(fontsize=8)
    composition[0, 0].legend(fontsize=7, loc="lower center")
    for i in range(2):
        curves[i, 0].set_ylabel("Speedup over round 0")
        composition[i, 0].set_ylabel("Share of recorded stalls (%)")
    progression.suptitle("Candidate progression and physical spot checks")
    stalls.suptitle("Where simulated stalls moved")
    parity.suptitle("Parity for preregistered cold-L2 kernels")
    save(progression, "speedup-progression")
    save(stalls, "stall-composition")
    save(parity, "sim-vs-silicon")
    with (PLOTS / "paired-candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
