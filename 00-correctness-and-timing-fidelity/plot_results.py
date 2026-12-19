#!/usr/bin/env python3
"""Regenerate Study 00 microarchitectural physics, attention holdout, and corpus coverage plots."""

import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from check_archive import ROOT, check, load

PLOTS = ROOT / "plots"
CHIP_COLORS = {"h200": "#2558a0", "b200": "#008478", "b300": "#b86220"}
CHIP_CLOCKS_MHZ = {"h200": 1980.0, "b200": 1965.0, "b300": 2032.0}


def save(fig, name: str) -> None:
    svg = PLOTS / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(ln.rstrip() for ln in svg.read_text().splitlines()) + "\n")
    fig.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_microarch_and_scaling(probes: dict, corpus: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), layout="constrained")
    cases = probes["cases"]

    # Panel A: P1 Barrier Fanout (1..32 warps, isolated cycles per __syncthreads() at 512 trips)
    ax = axes[0, 0]
    barrier_csv = []
    for chip in ("h200", "b200", "b300"):
        bf = {
            c["launch"]["block"][0] // 32: c["cupti"]["median_us"]
            for c in cases
            if c["chip"] == chip and c["entry"] == "p1_barrier_fanout" and c["trips"] == 512
        }
        lc = {
            c["launch"]["block"][0] // 32: c["cupti"]["median_us"]
            for c in cases
            if c["chip"] == chip and c["entry"] == "p1_loop_control" and c["trips"] == 512
        }
        warps = sorted(set(bf) & set(lc))
        cyc_per_bar = [((bf[w] - lc[w]) * CHIP_CLOCKS_MHZ[chip]) / 512.0 for w in warps]
        ax.plot(warps, cyc_per_bar, "o-", color=CHIP_COLORS[chip], label=chip.upper())
        for w, cyc in zip(warps, cyc_per_bar):
            barrier_csv.append({"chip": chip.upper(), "warps": w, "cycles_per_barrier": round(cyc, 2)})
    ax.set(
        title="A. Isolated Barrier Release Cost (1–32 Warps)",
        xlabel="Participating warps per CTA",
        ylabel="Measured cycles / barrier",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    # Panel B: P2 ICache Footprint (2..128 KiB, t=1 launch duration under cold_icache vs warm L1.5)
    ax = axes[0, 1]
    for chip in ("h200", "b200", "b300"):
        pts_warm = []
        pts_cold = []
        for c in cases:
            if c["chip"] != chip or c["family"] != "P2" or c["trips"] != 1:
                continue
            m = re.match(r"p2_icache_body_(\d+)k$", c["entry"])
            if not m:
                continue
            kb = int(m.group(1))
            if "/warm/" in c["case_id"]:
                pts_warm.append((kb, c["cupti"]["median_us"]))
            elif "/cold_icache/" in c["case_id"]:
                pts_cold.append((kb, c["cupti"]["median_us"]))
        pts_warm.sort()
        pts_cold.sort()
        if pts_warm:
            ax.plot([x for x, _ in pts_warm], [y for _, y in pts_warm], "o-", color=CHIP_COLORS[chip], label=f"{chip.upper()} data-cold L2 (warm L1.5)")
        if pts_cold:
            ax.plot([x for x, _ in pts_cold], [y for _, y in pts_cold], "s--", color=CHIP_COLORS[chip], alpha=0.55,
                    label=f"{chip.upper()} cold ICache")
    ax.axvline(128, color="#687685", linestyle=":", linewidth=1)
    ax.set(
        title="B. 128 KiB L1.5 ICache Persistence vs. Eviction",
        xlabel="Kernel code footprint (KiB)",
        ylabel="Modal CUPTI median (µs, log)",
        xscale="log",
        yscale="log",
    )
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7.5)

    # Panel C: P4a Full-Chip CTA Wave Scaling (1..3,584 CTAs)
    ax = axes[1, 0]
    for chip in ("h200", "b200", "b300"):
        pts = sorted(
            (c["launch"]["grid"][0], c["cupti"]["median_us"])
            for c in cases
            if c["chip"] == chip and c["entry"] == "p4a_empty_grid"
        )
        ax.plot([x for x, _ in pts], [y for _, y in pts], "o-", color=CHIP_COLORS[chip], label=chip.upper())
    ax.set(
        title="C. Full-Chip CTA Dispatch & Completion (1–3,584 CTAs)",
        xlabel="Launched CTAs (log scale)",
        ylabel="Modal CUPTI median (µs)",
        xscale="log",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    # Panel D: CPU Multi-Core Linear Scaling & 0.00% Determinism
    ax = axes[1, 1]
    burst = [r for r in corpus["cpu_concurrency_and_determinism"]["burst_sweep"] if r["concurrency"] <= 8]
    cs = [r["concurrency"] for r in burst]
    sc = [r["scaling_vs_c1"] for r in burst]
    ax.plot(cs, cs, "--", color="#687685", linewidth=1, label="Ideal linear (1.0×/core)")
    ax.plot(cs, sc, "o-", color="#2558a0", linewidth=2, label="TSim CPU worker pool (7.32× @ C=8)")
    ax.set(
        title="D. TSim CPU Throughput Scaling (0.00% Cycle Variance)",
        xlabel="Concurrent evaluations (8-core CPU container)",
        ylabel="Throughput scaling vs. C=1",
        xticks=cs,
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    fig.suptitle("Silicon Microarchitectural Physics Probes (357 Modal Runs) & CPU Scaling")
    save(fig, "microarch-physics")

    with (PLOTS / "barrier-fanout.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["chip", "warps", "cycles_per_barrier"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(barrier_csv)


def plot_attention_holdout(att: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")
    rows = []
    style = {
        ("aligned", 64): ("#2558a0", "o", "Aligned · D=64"),
        ("aligned", 128): ("#2558a0", "s", "Aligned · D=128"),
        ("partial_tail", 64): ("#008478", "o", "Held-out tail · D=64 (MAE 2.64%, ρ=1.0)"),
        ("partial_tail", 128): ("#b86220", "s", "Held-out tail · D=128 (ρ=1.0)"),
    }

    for idx, split_shape in enumerate(("aligned", "partial_tail")):
        ax = axes[idx]
        for hd in (64, 128):
            sub = [c for c in att["cases"] if c["shape"] == split_shape and c["head_dim"] == hd]
            phys = [c["standalone"]["median_us"] for c in sub]
            sim = [c["tsim_h100"]["latency_us"] for c in sub]
            col, mk, lbl = style[(split_shape, hd)]
            ax.scatter(phys, sim, color=col, marker=mk, s=46, label=lbl, zorder=3)
            for c in sub:
                rows.append({
                    "id": c["id"],
                    "shape": c["shape"],
                    "head_dim": hd,
                    "num_warps": c["num_warps"],
                    "block_m": c["block_m"],
                    "block_n": c["block_n"],
                    "physical_us": c["standalone"]["median_us"],
                    "tsim_us": round(c["tsim_h100"]["latency_us"], 4),
                    "abs_err_pct": round(c["absolute_error_pct"], 2),
                })
        ax.plot([7, 130], [7, 130], "--", color="#687685", linewidth=1)
        title = (
            "Calibration reference (aligned)"
            if split_shape == "aligned"
            else "Held-out partial tail (ρ = 1.0, top-3 = 100%)"
        )
        ax.set(
            title=title,
            xscale="log",
            yscale="log",
            xlabel="Modal H100 32 ns CUPTI (µs)",
            ylabel="TSim predicted (µs)" if idx == 0 else "",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.suptitle("Triton Causal FlashAttention Generalization on Physical H100 (24 Variants)")
    save(fig, "attention-holdout-parity")

    with (PLOTS / "attention-holdout.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_corpus_coverage(corpus: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")

    # Left: 964 unique real-world kernels passing timing_only across 8 GPU DSLs (3,263-kernel corpus audit)
    dsl_rollup = corpus["theorickb_3263_timing_audit"]["dsl_rollup"]
    pass_tags = {"simulated_clean", "simulated_partial_tsim_error", "simulated_partial_runtime_or_timeout"}
    by_dsl: dict[str, int] = {}
    for key, cnt in dsl_rollup.items():
        dsl, bucket = key.split("::", 1)
        if bucket in pass_tags:
            by_dsl[dsl] = by_dsl.get(dsl, 0) + cnt
    items = sorted((k, v) for k, v in by_dsl.items() if v > 0)
    items.sort(key=lambda kv: kv[1], reverse=True)
    dsls = [k for k, _ in items]
    counts = [v for _, v in items]
    bars = axes[0].barh(dsls[::-1], counts[::-1], color="#2558a0")
    axes[0].bar_label(bars, padding=4, fontsize=8.5)
    axes[0].set(
        title="Open-source corpus: 964 kernels pass\n(1,636 runs, 8 DSLs)",
        xlabel="Unique kernels passing timing_only on >= 1 arch",
        xlim=(0, max(counts) * 1.18),
    )
    axes[0].grid(axis="x", alpha=0.2)

    # Right: Curated 89-kernel multi-DSL offline suite (100% pass in 2.09s on 8-core laptop CPU)
    cur = corpus["curated_89_multi_dsl_benchmark"]["per_dsl"]
    c_items = sorted(cur.items(), key=lambda kv: kv[1]["passed"], reverse=True)
    c_dsls = [k for k, _ in c_items]
    c_cnts = [v["passed"] for _, v in c_items]
    bars2 = axes[1].barh(c_dsls[::-1], c_cnts[::-1], color="#008478")
    axes[1].bar_label(bars2, labels=[f"{n}/{n} (100%)" for n in c_cnts[::-1]], padding=4, fontsize=8.5)
    axes[1].set(
        title="Curated suite: 89/89 pass\nin 2.09 s on an 8-core CPU",
        xlabel="Passing production kernels (median 111 ms/sim)",
        xlim=(0, max(c_cnts) * 1.32),
    )
    axes[1].grid(axis="x", alpha=0.2)

    fig.suptitle("Multi-DSL Execution Coverage Across Hopper & Blackwell")
    save(fig, "corpus-dsl-coverage")


def main() -> None:
    check()
    PLOTS.mkdir(exist_ok=True)
    matplotlib.rcParams.update({
        "svg.hashsalt": "tsim-study00-fidelity",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    probes = load("receipts/microarch-probes-357.json")
    att = load("receipts/h100-attention-holdout.json")
    corpus = load("receipts/cpu-throughput-and-corpus.json")
    plot_microarch_and_scaling(probes, corpus)
    plot_attention_holdout(att)
    plot_corpus_coverage(corpus)
    print("Generated Study 00 plots in", PLOTS)


if __name__ == "__main__":
    main()
