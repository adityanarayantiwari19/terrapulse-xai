"""
Generate High-DPI (300 DPI) Publication Figures for the New Base Paper
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
ART_DIR = ROOT_DIR / "artifacts"
FIG_DIR = ROOT_DIR / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    }
)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    boxes = [
        (0.3, 2.7, 2.1, 1.5, "#ecfdf5", "#059669", "1. Multi-Source Panel\n• Govt. India APY (246k)\n• 10 Major Crops (86,865)\n• NASA POWER MERRA-2\n  & Soil Wetness (271 cells)"),
        (2.8, 2.7, 2.2, 1.5, "#eff6ff", "#2563eb", "2. Anti-Leakage + Graph\n• Strictly Past Lags (k >= 1)\n• Train-Only Cosine Net\n• Causal Simpson Diversity\n• Temporal & State Splits"),
        (5.4, 2.7, 2.5, 1.5, "#fef3c7", "#d97706", "3. Trending 2025-26 Suite\n• CatBoost, LightGBM, XGB\n  (Optuna TPE Tuned)\n• PyTorch FT-Transformer\n• PyTorch TabGatedNet"),
        (8.3, 2.7, 3.4, 1.5, "#f3e8ff", "#7c3aed", "4. TerraFormer-Stack + XAI\n• Non-Negative Ridge Meta-Learner\n• Mondrian Split Conformal (90% CI)\n• TreeSHAP + CLS Attention\n• Crop-Switch & Stress Advisory"),
        (1.6, 0.5, 8.8, 1.35, "#f8fafc", "#334155", "5. Interactive TerraPulse-XAI Dashboard & Scientific Verification\n• Live Yield + 90% CI Gauge  • 640-District India Choropleth  • Frontiers 2026 GitHub Benchmarks  • What-If Simulator"),
    ]

    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.2, color="#0f172a", linespacing=1.32)

    arrows = [
        ((2.48, 3.45), (2.74, 3.45)),
        ((5.08, 3.45), (5.34, 3.45)),
        ((7.98, 3.45), (8.24, 3.45)),
        ((10.0, 2.62), (8.2, 1.92)),
        ((6.6, 2.62), (6.0, 1.92)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))

    ax.set_title("TerraPulse-XAI: End-to-End Leakage-Free Multi-Source & Causal Network Architecture", fontsize=12, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_benchmark(temporal_df: pd.DataFrame) -> None:
    df = temporal_df.sort_values("RMSE_t_ha", ascending=False).reset_index(drop=True)
    color_map = {
        "Non-ML Baseline": "#94a3b8",
        "Base Paper + GitHub (2026)": "#ef4444",
        "Classical Tree Baseline": "#fb7185",
        "Published Literature": "#f59e0b",
        "Trending DL (2025-26)": "#3b82f6",
        "Trending GBDT (2025-26)": "#0ea5e9",
        "Proposed Hybrid": "#10b981",
    }
    colors = [color_map.get(c, "#64748b") for c in df["Category"]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=300, sharey=True)
    axes[0].barh(df["Model"], df["RMSE_t_ha"], color=colors, edgecolor="#1e293b", linewidth=0.5)
    axes[0].set_xlabel("Test RMSE (tonnes/ha) — Lower is Better", fontsize=10, fontweight="bold")
    axes[0].set_title("Unseen Future Test RMSE (2013–2015, N=10,141)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x")
    for i, v in enumerate(df["RMSE_t_ha"]):
        axes[0].text(v + 0.08, i, f"{v:.3f}", va="center", fontsize=8)

    axes[1].barh(df["Model"], df["MAE_t_ha"], color=colors, edgecolor="#1e293b", linewidth=0.5)
    axes[1].set_xlabel("Test MAE (tonnes/ha) — Lower is Better", fontsize=10, fontweight="bold")
    axes[1].set_title("Unseen Future Test MAE (2013–2015, N=10,141)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="x")
    for i, v in enumerate(df["MAE_t_ha"]):
        axes[1].text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=8)

    handles = [mpatches.Patch(color=v, label=k) for k, v in color_map.items()]
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.01), fontsize=8.3)
    fig.savefig(FIG_DIR / "fig2_model_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_per_crop(per_crop_df: pd.DataFrame) -> None:
    df = per_crop_df.sort_values("RMSE_Gain_vs_Shiny_RF_pct", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    bar_colors = ["#f43f5e" if v < 0 else "#10b981" for v in df["RMSE_Gain_vs_Shiny_RF_pct"]]
    axes[0].barh(df["Crop"], df["RMSE_Gain_vs_Shiny_RF_pct"], color=bar_colors, edgecolor="#1e293b", linewidth=0.6)
    axes[0].axvline(0.0, color="#475569", linewidth=1.0)
    min_x = min(-10.0, float(df["RMSE_Gain_vs_Shiny_RF_pct"].min()) - 4.0)
    max_x = max(25.0, float(df["RMSE_Gain_vs_Shiny_RF_pct"].max()) + 6.0)
    axes[0].set_xlim(min_x, max_x)
    axes[0].set_xlabel("RMSE Gain vs. Shinyclimensa & Parthiban (2026 GitHub RF) (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("Crop-Wise Error Reduction Over Published GitHub RF", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x")
    for i, v in enumerate(df["RMSE_Gain_vs_Shiny_RF_pct"]):
        offset = 0.55 if v >= 0 else -0.55
        ha = "left" if v >= 0 else "right"
        axes[0].text(v + offset, i, f"{v:+.1f}%", va="center", ha=ha, fontsize=8)

    axes[1].bar(df["Crop"], df["Conformal_PICP_90_pct"], color="#3b82f6", edgecolor="#1e3a8a")
    axes[1].axhline(90.0, color="#f59e0b", linestyle="--", linewidth=1.8, label="90% Target Coverage")
    axes[1].set_ylabel("Empirical Coverage PICP (%)", fontsize=10, fontweight="bold")
    axes[1].set_title("Mondrian Split Conformal 90% Calibration", fontsize=10.5, fontweight="bold")
    axes[1].set_ylim(74, 103)
    plt.setp(axes[1].get_xticklabels(), rotation=32, ha="right", fontsize=8.5)
    axes[1].grid(axis="y")
    axes[1].legend(frameon=False, loc="upper left")
    for i, v in enumerate(df["Conformal_PICP_90_pct"]):
        axes[1].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_per_crop_gain_and_conformal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_spatial_and_leakage(spatial_df: pd.DataFrame, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)

    sp = spatial_df.sort_values("R2", ascending=True)
    sp_colors = ["#ef4444" if "Shinyclimensa" in m else "#10b981" if "TerraFormer" in m else "#0ea5e9" for m in sp["Model"]]
    axes[0].barh(sp["Model"], sp["R2"], color=sp_colors)
    axes[0].set_xlim(0, 0.94)
    axes[0].set_xlabel("5-Fold State-Held-Out R² (Zero Yield Lags)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("Spatial Transferability (Unseen States, Climate-Only)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x")
    for i, v in enumerate(sp["R2"]):
        axes[0].text(max(0.02, v + 0.01), i, f"{v:.4f}", va="center", fontsize=8)

    leak = summary["leakage_audit"]
    sh_audit = leak["shinyclimensa_github_audit"]
    labels = [
        "Shinyclimensa GitHub\n(Leaky diff(1)+Prod)",
        "Yenkikar Hybrid\n(Random 80/20)",
        "Shinyclimensa RF 300\n(Causal 2013–15)",
        "TerraFormer-Stack\n(Causal 2013–15)",
    ]
    terra_rmse = float(pd.read_csv(ART_DIR / "temporal_benchmark.csv").query("Model == 'TerraFormer-Stack (Proposed)'")["RMSE_t_ha"].iloc[0])
    rmses = [
        sh_audit["leaky_rf_metrics"]["RMSE_t_ha"],
        leak["random_80_20_split"]["RMSE_t_ha"],
        sh_audit["causal_rf_metrics"]["RMSE_t_ha"],
        terra_rmse,
    ]
    axes[1].bar(labels, rmses, color=["#ef4444", "#f59e0b", "#64748b", "#10b981"], width=0.52)
    axes[1].set_ylim(0, max(rmses) * 1.18)
    axes[1].set_ylabel("Test RMSE (tonnes/ha)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("GitHub Target-Leakage Audit vs. Strict Temporal Deployment", fontsize=10.2, fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=8.0)
    axes[1].grid(axis="y")
    for i, v in enumerate(rmses):
        axes[1].text(i, v + max(rmses) * 0.025, f"{v:.3f}", ha="center", fontsize=8.3, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_spatial_and_leakage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_xai_and_productivity(shap_df: pd.DataFrame, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    top12 = shap_df.head(12).iloc[::-1]
    axes[0].barh(top12["Feature"], top12["Share_Pct"], color="#059669")
    axes[0].set_xlabel("Share of Mean |SHAP| Attribution (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("Global TreeSHAP Driver Contributions", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x")
    for i, v in enumerate(top12["Share_Pct"]):
        axes[0].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)

    prod = summary["productivity_simulation"]
    strats = ["Observed\nMean", "Persistence\nCrop Shift", "Shinyclimensa\n2026 RF", "TerraFormer\nStack"]
    vals = [
        prod["observed_mean_t_ha"],
        prod["persistence_guided_t_ha"],
        prod.get("shiny_rf_guided_t_ha", prod["persistence_guided_t_ha"]),
        prod["terraformer_guided_t_ha"],
    ]
    axes[1].bar(strats, vals, color=["#94a3b8", "#f59e0b", "#ef4444", "#10b981"], width=0.52)
    axes[1].tick_params(axis="x", labelsize=8.4)
    axes[1].set_ylabel("Realized Ground-Truth Yield (t/ha)", fontsize=9.5, fontweight="bold")
    axes[1].set_title(
        f"Multi-Crop Decision Productivity (+{prod['crop_selection_gain_vs_observed_pct']:.1f}% vs. Observed)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[1].grid(axis="y")
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.03, f"{v:.3f} t/ha", ha="center", fontsize=8.2, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_xai_and_productivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    temporal_df = pd.read_csv(ART_DIR / "temporal_benchmark.csv")
    spatial_df = pd.read_csv(ART_DIR / "spatial_benchmark.csv")
    per_crop_df = pd.read_csv(ART_DIR / "per_crop_benchmark.csv")
    shap_df = pd.read_csv(ART_DIR / "shap_global_importance.csv")
    summary = json.loads((ART_DIR / "experiment_summary.json").read_text(encoding="utf-8"))

    make_fig1_architecture()
    make_fig2_benchmark(temporal_df)
    make_fig3_per_crop(per_crop_df)
    make_fig4_spatial_and_leakage(spatial_df, summary)
    make_fig5_xai_and_productivity(shap_df, summary)
    print("Generated 5 publication figures in", FIG_DIR)


if __name__ == "__main__":
    main()
