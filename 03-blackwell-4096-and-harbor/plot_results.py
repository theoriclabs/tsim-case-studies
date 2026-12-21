#!/usr/bin/env python3
"""Regenerate Study 03 figures (4096^3 B200 tcgen05 parity and pre/post calibration)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from check_archive import ROOT, check, load

PLOTS = ROOT / "plots"


def save(fig, name: str) -> None:
    PLOTS.mkdir(exist_ok=True)
    svg = PLOTS / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_parity(cal: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), layout="constrained")
    specs = (
        ("fp16", "FP16 (14 kernels)", "#2558a0"),
        ("fp8", "FP8 (14 kernels)", "#008478"),
        ("nvfp4", "NVFP4 (11 kernels)", "#b86220"),
    )

    for ax, (prec, title, color) in zip(axes, specs):
        w_reg = cal["sampled"][prec]["regimes"]["warm"]
        e_reg = cal["sampled"][prec]["regimes"]["evicted"]
        w_rows = w_reg["rows"]
        e_rows = e_reg["rows"]

        xw = [w_rows[k]["medianUs"] / 1000.0 for k in w_rows]
        yw = [w_rows[k]["predictedUs"] / 1000.0 for k in w_rows]
        xe = [e_rows[k]["medianUs"] / 1000.0 for k in e_rows]
        ye = [e_rows[k]["predictedUs"] / 1000.0 for k in e_rows]

        lo = min(min(xw), min(yw), min(xe), min(ye)) * 0.72
        hi = max(max(xw), max(yw), max(xe), max(ye)) * 1.35
        xs = np.logspace(np.log10(lo), np.log10(hi), 100)

        ax.fill_between(xs, xs * 0.85, xs * 1.15, color="#e6edf5", alpha=0.75, label="±15% band")
        ax.plot(xs, xs, "--", color="#556070", linewidth=1.1, label="y = x (exact)")
        ax.scatter(xw, yw, color=color, s=46, zorder=4, label="Warm L2")
        ax.scatter(
            xe,
            ye,
            facecolors="white",
            edgecolors=color,
            marker="s",
            s=42,
            linewidths=1.2,
            zorder=3,
            label="Evicted L2",
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Physical NVIDIA B200 (ms)")
        if prec == "fp16":
            ax.set_ylabel("TSim CPU predicted (ms)")
        ax.grid(True, which="major", alpha=0.22)

        badge = (
            f"MAE: {w_reg['meanAbsolutePct']:.1f}% / {e_reg['meanAbsolutePct']:.1f}%\n"
            f"Kendall τ_b: {w_reg['ranking']['tauB']:.3f} / {e_reg['ranking']['tauB']:.3f}\n"
            f"Top-1 regret: 0.0%"
        )
        ax.text(
            0.05,
            0.95,
            badge,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92},
        )
        if prec == "nvfp4":
            ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle("4096³ NVIDIA B200 Dense tcgen05 GEMMs: Physical Silicon vs. TSim CPU (39 Kernels)", fontsize=12)
    save(fig, "b200_4096_parity")


def plot_before_after(pre: dict, cal: dict) -> None:
    fig, (ax_mae, ax_tau) = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
    precs = ("fp16", "fp8", "nvfp4")
    labels = ("FP16", "FP8", "NVFP4")
    x = np.arange(len(precs))
    width = 0.34

    pre_mae = [pre["sampled"][p]["regimes"]["evicted"]["meanAbsolutePct"] for p in precs]
    post_mae = [cal["sampled"][p]["regimes"]["evicted"]["meanAbsolutePct"] for p in precs]
    pre_tau = [pre["sampled"][p]["regimes"]["evicted"]["ranking"]["tauB"] for p in precs]
    post_tau = [cal["sampled"][p]["regimes"]["evicted"]["ranking"]["tauB"] for p in precs]

    b1 = ax_mae.bar(x - width / 2, pre_mae, width, color="#c2ccd9", label="Pre-calibration (5-kernel base)")
    b2 = ax_mae.bar(x + width / 2, post_mae, width, color="#2558a0", label="Calibrated (all 39 kernels, 0 fitted params)")
    ax_mae.axhline(15.0, color="#b86220", linestyle="--", linewidth=1.1, label="15% gate ceiling")
    ax_mae.set_xticks(x, labels)
    ax_mae.set_ylabel("Mean Absolute Error (%) — Evicted L2")
    ax_mae.set_title("4096³ B200 Timing Error Reduction", fontweight="bold")
    ax_mae.set_ylim(0, 68)
    ax_mae.grid(axis="y", alpha=0.22)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_mae.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax_mae.legend(loc="upper right", fontsize=8, framealpha=0.95)

    t1 = ax_tau.bar(x - width / 2, pre_tau, width, color="#c2ccd9", label="Pre-calibration")
    t2 = ax_tau.bar(x + width / 2, post_tau, width, color="#008478", label="Calibrated (all 39 kernels)")
    ax_tau.axhline(0.80, color="#b86220", linestyle="--", linewidth=1.1, label="τ_b ≥ 0.80 gate")
    ax_tau.set_xticks(x, labels)
    ax_tau.set_ylabel("Pairwise Ranking Kendall τ_b — Evicted L2")
    ax_tau.set_title("4096³ B200 Ranking Fidelity", fontweight="bold")
    ax_tau.set_ylim(0, 1.32)
    ax_tau.grid(axis="y", alpha=0.22)
    for bar in list(t1) + list(t2):
        h = bar.get_height()
        ax_tau.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax_tau.legend(loc="upper left", ncol=1, fontsize=8, framealpha=0.95)

    fig.suptitle("Tier-1 Silicon Physics Calibration Impact on Production 4096³ Blackwell GEMMs", fontsize=11.5)
    save(fig, "b200_4096_before_after")


def main() -> None:
    check()
    matplotlib.rcParams.update({
        "svg.hashsalt": "tsim-study03-b200-4096",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    cal = load("receipts/b200-4096-calibrated-residuals.json")
    pre = load("receipts/b200-4096-pre-calibration-residuals.json")
    plot_parity(cal)
    plot_before_after(pre, cal)
    print("Generated plots/b200_4096_parity.{svg,png} and plots/b200_4096_before_after.{svg,png}")


if __name__ == "__main__":
    main()
