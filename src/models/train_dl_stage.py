"""
Standalone PyTorch Tabular Deep Learning Stage (Zero OpenMP GBDT Contention)
---------------------------------------------------------------------------
Trains FT-Transformer and TabGatedNet on the Crop-Normalized Residual target
Z_delta = (Yield - Anchor) / sigma_crop using HuberLoss, eliminating Sugarcane
scale bias and log-exp Jensen distortion.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

torch.set_num_threads(4)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.shinyclimensa_baseline import add_causal_diversity_and_network  # noqa: E402
from src.models.tabular_dl import (  # noqa: E402
    DLTrainConfig,
    FTTransformerNet,
    TabGatedNet,
    TabularPreprocessor,
    extract_ft_attention,
    predict_tabular_dl,
    train_tabular_dl,
)

DATA_PATH = ROOT_DIR / "data" / "processed" / "agri_yield_panel.parquet"
ART_DIR = ROOT_DIR / "artifacts"

# Use smooth state/season/crop categories + continuous geo coordinates (avoids raw 640-district memorization)
DL_CAT_COLS = ["State_Name", "Season", "Crop", "Crop_Group"]
DL_NUM_COLS = [
    "Yield_Lag1",
    "Yield_Lag2",
    "Yield_Lag3",
    "Yield_Roll3_Mean",
    "Yield_Roll3_Std",
    "Yield_Momentum",
    "Yield_Trend_Slope",
    "Lag1_Minus_Roll3",
    "State_Crop_Expanding_Mean",
    "Area_Lag1",
    "District_Total_Area_Lag1",
    "Crop_Area_Share_Lag1",
    "Area_Change_Pct",
    "Area",
    "Log_Area",
    "Latitude",
    "Longitude",
    "Seasonal_Rainfall_mm",
    "Temp_Mean_C",
    "Temp_Max_C",
    "Temp_Min_C",
    "Diurnal_Temp_Range_C",
    "Relative_Humidity_pct",
    "Solar_Radiation_MJ",
    "Soil_Wetness_Top",
    "Aridity_Moisture_Index",
    "Heat_Stress_Excess_C",
    "GDD_Proxy",
    "Past_Rain_Baseline",
    "Past_Temp_Baseline",
    "Rainfall_Anomaly_Pct",
    "Temp_Anomaly_C",
    "Dist_Simpson_Diversity_Past",
    "Dist_Net_Degree_Train",
    "Dist_Net_Eigenvector_Train",
]


def add_engineered_anchor(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Lag1_Minus_Roll3"] = out["Yield_Lag1"] - out["Yield_Roll3_Mean"]
    out, _, _ = add_causal_diversity_and_network(out, out["Crop_Year"] <= 2010)
    return out


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    df = add_engineered_anchor(pd.read_parquet(DATA_PATH))
    df_tr = df[df["Crop_Year"] <= 2010].copy().reset_index(drop=True)
    df_val = df[df["Crop_Year"] == 2011].copy().reset_index(drop=True)
    df_cal = df[df["Crop_Year"] == 2012].copy().reset_index(drop=True)
    df_te = df[df["Crop_Year"] >= 2013].copy().reset_index(drop=True)

    crop_stds = df_tr.groupby("Crop")["Yield_t_ha"].std().to_dict()

    def make_targets(d: pd.DataFrame):
        anchor = 0.50 * d["Yield_Lag1"].values + 0.50 * d["Yield_Roll3_Mean"].values
        scale = d["Crop"].map(crop_stds).values.astype(np.float32)
        z_delta = ((d["Yield_t_ha"].values - anchor) / scale).astype(np.float32)
        return anchor, scale, z_delta

    anc_tr, sc_tr, z_tr = make_targets(df_tr)
    anc_val, sc_val, z_val = make_targets(df_val)
    anc_cal, sc_cal, _ = make_targets(df_cal)
    anc_te, sc_te, _ = make_targets(df_te)
    y_te = df_te["Yield_t_ha"].values

    dl_prep = TabularPreprocessor(DL_NUM_COLS, DL_CAT_COLS).fit(df_tr)
    xn_tr, xc_tr = dl_prep.transform(df_tr)
    xn_val, xc_val = dl_prep.transform(df_val)
    xn_cal, xc_cal = dl_prep.transform(df_cal)
    xn_te, xc_te = dl_prep.transform(df_te)
    joblib.dump(dl_prep, ART_DIR / "dl_preprocessor.joblib")

    print("Training PyTorch FT-Transformer (d_token=24, 2 layers, 4 heads) on Crop-Normalized Residual...", flush=True)
    st = time.time()
    ft_net = FTTransformerNet(
        n_num=len(DL_NUM_COLS),
        cat_cardinalities=dl_prep.cat_cardinalities,
        d_token=24,
        n_layers=2,
        n_heads=4,
        dropout=0.12,
    )
    ft_net, ft_hist = train_tabular_dl(
        ft_net, xn_tr, xc_tr, z_tr, xn_val, xc_val, z_val,
        cfg=DLTrainConfig(epochs=12, batch_size=4096, lr=3.5e-3, patience=3, seed=42),
    )
    ft_val = np.clip(anc_val + predict_tabular_dl(ft_net, xn_val, xc_val) * sc_val, 0.0, None)
    ft_cal = np.clip(anc_cal + predict_tabular_dl(ft_net, xn_cal, xc_cal) * sc_cal, 0.0, None)
    ft_te = np.clip(anc_te + predict_tabular_dl(ft_net, xn_te, xc_te) * sc_te, 0.0, None)
    ft_time = round(time.time() - st, 2)
    print(f"FT-Transformer Done in {ft_time}s | Test R2={r2_score(y_te, ft_te):.4f} | RMSE={np.sqrt(mean_squared_error(y_te, ft_te)):.4f} | MAE={mean_absolute_error(y_te, ft_te):.4f}", flush=True)

    shap_sample = df_te.sample(n=min(2500, len(df_te)), random_state=42).copy()
    sn, sc = dl_prep.transform(shap_sample)
    ft_attn_mean = extract_ft_attention(ft_net, sn, sc).mean(axis=0)

    print("Training PyTorch TabGatedNet (3-step sparse attention GLU) on Crop-Normalized Residual...", flush=True)
    st = time.time()
    tg_net = TabGatedNet(
        n_num=len(DL_NUM_COLS),
        cat_cardinalities=dl_prep.cat_cardinalities,
        cat_embed_dim=8,
        hidden_dim=144,
        n_steps=3,
        dropout=0.12,
    )
    tg_net, tg_hist = train_tabular_dl(
        tg_net, xn_tr, xc_tr, z_tr, xn_val, xc_val, z_val,
        cfg=DLTrainConfig(epochs=12, batch_size=2048, lr=3.0e-3, patience=3, seed=42),
    )
    tg_val = np.clip(anc_val + predict_tabular_dl(tg_net, xn_val, xc_val) * sc_val, 0.0, None)
    tg_cal = np.clip(anc_cal + predict_tabular_dl(tg_net, xn_cal, xc_cal) * sc_cal, 0.0, None)
    tg_te = np.clip(anc_te + predict_tabular_dl(tg_net, xn_te, xc_te) * sc_te, 0.0, None)
    tg_time = round(time.time() - st, 2)
    print(f"TabGatedNet Done in {tg_time}s | Test R2={r2_score(y_te, tg_te):.4f} | RMSE={np.sqrt(mean_squared_error(y_te, tg_te)):.4f} | MAE={mean_absolute_error(y_te, tg_te):.4f}", flush=True)

    torch.save(
        {
            "state_dict": ft_net.state_dict(),
            "n_num": len(DL_NUM_COLS),
            "cat_cardinalities": dl_prep.cat_cardinalities,
            "d_token": 24,
            "n_layers": 2,
            "n_heads": 4,
            "dropout": 0.12,
            "history": ft_hist,
            "num_cols": DL_NUM_COLS,
            "cat_cols": DL_CAT_COLS,
        },
        ART_DIR / "ft_transformer.pt",
    )
    torch.save(
        {
            "state_dict": tg_net.state_dict(),
            "n_num": len(DL_NUM_COLS),
            "cat_cardinalities": dl_prep.cat_cardinalities,
            "cat_embed_dim": 8,
            "hidden_dim": 144,
            "n_steps": 3,
            "dropout": 0.12,
            "history": tg_hist,
            "num_cols": DL_NUM_COLS,
            "cat_cols": DL_CAT_COLS,
        },
        ART_DIR / "tab_gated_net.pt",
    )
    np.savez(
        ART_DIR / "dl_predictions.npz",
        ft_val=ft_val,
        ft_cal=ft_cal,
        ft_te=ft_te,
        tg_val=tg_val,
        tg_cal=tg_cal,
        tg_te=tg_te,
        ft_attn_mean=ft_attn_mean,
        ft_time=np.array([ft_time]),
        tg_time=np.array([tg_time]),
        feature_names=np.array(DL_NUM_COLS + DL_CAT_COLS),
    )
    print("Saved DL residual-anchored predictions & checkpoints cleanly.", flush=True)


if __name__ == "__main__":
    main()
