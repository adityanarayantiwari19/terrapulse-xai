"""
Comprehensive Benchmarking, Optuna Tuning, Tabular DL, Conformal Uncertainty,
TreeSHAP Explainability & Productivity Gain Simulation Pipeline (TerraPulse-XAI)
---------------------------------------------------------------------------------
Compares:
  - Baselines: Persistence (Y_{t-1}), Trailing 3-Yr Mean
  - Published Paper & Official GitHub Baseline (Shinyclimensa & Parthiban, Frontiers in Agronomy 2026):
      Ridge(alpha=10, RobustScaler), RandomForest(300), GradientBoosting(default) +
      NetworkX Similarity & Simpson Diversity (plus grp.diff(1) leakage audit)
  - Published Literature Benchmarks:
      Extra Trees (Nikhil et al., MDPI Computers 2024), Decision Tree Regressor (Legacy),
      LSTM+RF+XGBoost Hybrid (Yenkikar et al., MethodsX 2025)
  - Proposed Upgraded Models (Crop-Normalized Huber Residual-Anchored + Causal Network):
      Optuna LightGBM, Optuna CatBoost, Optuna XGBoost 3.x, PyTorch FT-Transformer,
      PyTorch TabGatedNet, and Proposed TerraFormer-Stack + Mondrian Split Conformal
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
import torch
import torch.nn as nn
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.shinyclimensa_baseline import (  # noqa: E402
    add_causal_diversity_and_network,
    evaluate_shinyclimensa_github_models,
)

DATA_PATH = ROOT_DIR / "data" / "processed" / "agri_yield_panel.parquet"
ART_DIR = ROOT_DIR / "artifacts"

OPTUNA_TRIALS_LGB = 14
OPTUNA_TRIALS_XGB = 12
OPTUNA_TRIALS_CB = 8

# Legacy features (includes District_Name & Years_Since_1997 just like standard panel baselines)
CAT_COLS = ["State_Name", "District_Name", "Season", "Crop", "Crop_Group"]

LAG_NUM_COLS = [
    "Yield_Lag1",
    "Yield_Lag2",
    "Yield_Lag3",
    "Yield_Roll3_Mean",
    "Yield_Roll3_Std",
    "Yield_Momentum",
    "Yield_Trend_Slope",
    "State_Crop_Expanding_Mean",
    "Area_Lag1",
    "District_Total_Area_Lag1",
    "Crop_Area_Share_Lag1",
    "Area_Change_Pct",
]

CLIMATE_GEO_NUM_COLS = [
    "Area",
    "Log_Area",
    "Latitude",
    "Longitude",
    "Years_Since_1997",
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
]

FULL_NUM_COLS = LAG_NUM_COLS + CLIMATE_GEO_NUM_COLS
FULL_FEATURES = CAT_COLS + FULL_NUM_COLS
WEATHER_ONLY_FEATURES = CAT_COLS + CLIMATE_GEO_NUM_COLS

# Trending De-Memorized Agro-Residual Feature Schema (replaces 640-card District ID with smooth geo+weather+priors)
TREND_CAT_COLS = ["State_Name", "Season", "Crop", "Crop_Group"]
TREND_NUM_COLS = [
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
TREND_FEATURES = TREND_CAT_COLS + TREND_NUM_COLS


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_pers: np.ndarray | None = None) -> dict:
    y_pred = np.clip(y_pred, 0.0, None)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))))
    ape = np.abs(y_true - y_pred) / np.maximum(y_true, 0.05) * 100.0
    mdape = float(np.median(ape))
    out = {
        "RMSE_t_ha": rmse,
        "MAE_t_ha": mae,
        "R2": r2,
        "RMSLE": rmsle,
        "MdAPE_pct": mdape,
    }
    if y_pers is not None:
        pers_rmse = float(np.sqrt(mean_squared_error(y_true, np.clip(y_pers, 0.0, None))))
        out["Skill_vs_Persistence_pct"] = (1.0 - rmse / max(pers_rmse, 1e-8)) * 100.0
    return out


def prepare_cat_frames(df: pd.DataFrame, cat_cols: List[str], num_cols: List[str]) -> pd.DataFrame:
    out = df[cat_cols + num_cols].copy()
    for c in cat_cols:
        out[c] = out[c].astype("category")
    for n in num_cols:
        out[n] = out[n].astype(np.float32)
    return out


def align_categories(
    train_df: pd.DataFrame, other_dfs: List[pd.DataFrame], cat_cols: List[str]
) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    tr = train_df.copy()
    others = [d.copy() for d in other_dfs]
    for c in cat_cols:
        cats = pd.Index(sorted(tr[c].astype(str).unique().tolist()) + ["__UNK__"]).unique()
        tr[c] = pd.Categorical(tr[c].astype(str), categories=cats)
        for o in others:
            vals = o[c].astype(str).where(o[c].astype(str).isin(cats), "__UNK__")
            o[c] = pd.Categorical(vals, categories=cats)
    return tr, others


def compute_anchor_and_z(
    df: pd.DataFrame, crop_stds: Dict[str, float]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    anchor = 0.50 * df["Yield_Lag1"].values + 0.50 * df["Yield_Roll3_Mean"].values
    scale = df["Crop"].astype(str).map(crop_stds).values.astype(np.float64)
    z_delta = (df["Yield_t_ha"].values - anchor) / scale
    return anchor, scale, z_delta


def invert_z(anchor: np.ndarray, scale: np.ndarray, z_hat: np.ndarray) -> np.ndarray:
    return np.clip(anchor + z_hat * scale, 0.0, None)


def tune_lightgbm_residual(
    X_tr: pd.DataFrame,
    z_tr: np.ndarray,
    X_val: pd.DataFrame,
    z_val: np.ndarray,
    y_val: np.ndarray,
    anc_val: np.ndarray,
    sc_val: np.ndarray,
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.04, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 12, 31),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_samples": trial.suggest_int("min_child_samples", 60, 160),
            "subsample": trial.suggest_float("subsample", 0.70, 0.90),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.90),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 8.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 5.0, 50.0, log=True),
            "alpha": trial.suggest_float("alpha", 0.5, 1.2),
        }
        model = LGBMRegressor(
            objective="huber",
            n_estimators=1500,
            subsample_freq=1,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        model.fit(
            X_tr,
            z_tr,
            eval_set=[(X_val, z_val)],
            callbacks=[early_stopping(40, verbose=False)],
        )
        p_val = invert_z(anc_val, sc_val, model.predict(X_val))
        return float(np.sqrt(mean_squared_error(y_val, p_val)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=OPTUNA_TRIALS_LGB, show_progress_bar=False)
    return study.best_params


def tune_xgboost_residual(
    X_tr: pd.DataFrame,
    z_tr: np.ndarray,
    X_val: pd.DataFrame,
    z_val: np.ndarray,
    y_val: np.ndarray,
    anc_val: np.ndarray,
    sc_val: np.ndarray,
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.045, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_int("min_child_weight", 10, 40),
            "subsample": trial.suggest_float("subsample", 0.70, 0.90),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.90),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 5.0, 50.0, log=True),
            "huber_slope": trial.suggest_float("huber_slope", 0.6, 1.2),
        }
        model = XGBRegressor(
            objective="reg:pseudohubererror",
            n_estimators=1500,
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=40,
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
            **params,
        )
        model.fit(X_tr, z_tr, eval_set=[(X_val, z_val)], verbose=False)
        p_val = invert_z(anc_val, sc_val, model.predict(X_val))
        return float(np.sqrt(mean_squared_error(y_val, p_val)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=OPTUNA_TRIALS_XGB, show_progress_bar=False)
    return study.best_params


def tune_catboost_residual(
    df_tr: pd.DataFrame,
    z_tr: np.ndarray,
    df_val: pd.DataFrame,
    z_val: np.ndarray,
    y_val: np.ndarray,
    anc_val: np.ndarray,
    sc_val: np.ndarray,
) -> dict:
    X_tr = df_tr[TREND_FEATURES].copy()
    X_val = df_val[TREND_FEATURES].copy()
    for c in TREND_CAT_COLS:
        X_tr[c] = X_tr[c].astype(str)
        X_val[c] = X_val[c].astype(str)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.06, log=True),
            "depth": trial.suggest_int("depth", 4, 6),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 5.0, 30.0),
        }
        model = CatBoostRegressor(
            **params,
            iterations=1200,
            cat_features=TREND_CAT_COLS,
            max_ctr_complexity=2,
            border_count=64,
            allow_writing_files=False,
            loss_function="Huber:delta=0.8",
            eval_metric="RMSE",
            random_seed=42,
            verbose=False,
            thread_count=-1,
        )
        model.fit(X_tr, z_tr, eval_set=(X_val, z_val), early_stopping_rounds=45, verbose=False)
        p_val = invert_z(anc_val, sc_val, model.predict(X_val))
        return float(np.sqrt(mean_squared_error(y_val, p_val)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=OPTUNA_TRIALS_CB, show_progress_bar=False)
    return study.best_params


class YenkikarSeqNet(nn.Module):
    """Faithful PyTorch reproduction of the 2-layer stacked LSTM branch in Yenkikar et al. (MethodsX 2025)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(in_dim, 128, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.unsqueeze(1)
        out, _ = self.lstm1(seq)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])
        return self.fc(out).squeeze(-1)


def run_yenkikar_hybrid(
    X_tr_df: pd.DataFrame,
    y_tr_raw: np.ndarray,
    X_te_df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
) -> np.ndarray:
    """Reimplements Yenkikar et al. (2025): LSTM + Random Forest + XGBoost feature fusion on direct yield."""
    prep_lin = ColumnTransformer(
        [
            ("num", RobustScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=40), cat_cols),
        ]
    )
    X_tr_mat = prep_lin.fit_transform(X_tr_df).astype(np.float32)
    X_te_mat = prep_lin.transform(X_te_df).astype(np.float32)
    X_tr_dense = X_tr_mat.toarray() if hasattr(X_tr_mat, "toarray") else X_tr_mat
    X_te_dense = X_te_mat.toarray() if hasattr(X_te_mat, "toarray") else X_te_mat

    torch.manual_seed(42)
    torch.set_num_threads(4)
    y_tr_scaled = (y_tr_raw / 20.0).astype(np.float32)
    lstm = YenkikarSeqNet(X_tr_dense.shape[1])
    opt = torch.optim.Adam(lstm.parameters(), lr=2e-3)
    t_x = torch.from_numpy(X_tr_dense)
    t_y = torch.from_numpy(y_tr_scaled)
    lstm.train()
    for _ in range(6):
        perm = torch.randperm(len(t_x))
        for start in range(0, len(t_x), 1024):
            idx = perm[start : start + 1024]
            opt.zero_grad()
            loss = nn.MSELoss()(lstm(t_x[idx]), t_y[idx])
            loss.backward()
            opt.step()

    lstm.eval()
    with torch.no_grad():
        lstm_tr = lstm(t_x).numpy() * 20.0
        lstm_te = lstm(torch.from_numpy(X_te_dense)).numpy() * 20.0

    prep_tree = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    X_tr_tree = prep_tree.fit_transform(X_tr_df)
    X_te_tree = prep_tree.transform(X_te_df)

    rf = RandomForestRegressor(
        n_estimators=120, max_depth=12, min_samples_split=4, min_samples_leaf=2, max_features=0.8, random_state=42, n_jobs=-1
    )
    rf.fit(X_tr_tree, y_tr_raw)
    rf_tr = rf.predict(X_tr_tree)
    rf_te = rf.predict(X_te_tree)

    xgb_m = XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=-1
    )
    xgb_m.fit(X_tr_tree, y_tr_raw)
    xgb_tr = xgb_m.predict(X_tr_tree)
    xgb_te = xgb_m.predict(X_te_tree)

    meta_tr = np.column_stack([lstm_tr, rf_tr, xgb_tr])
    meta_te = np.column_stack([lstm_te, rf_te, xgb_te])
    blender = Ridge(alpha=5.0)
    blender.fit(meta_tr, y_tr_raw)
    return np.clip(blender.predict(meta_te), 0.0, None)


def run_spatial_state_holdout(df: pd.DataFrame) -> pd.DataFrame:
    """5-Fold State-Held-Out GroupKFold using ONLY Weather + Soil Wetness + Geo + Crop + Area (Zero Yield Lags)."""
    print("Running 5-Fold State-Held-Out Spatial Generalization (Zero-Lag Agro-Climatic Mode)...")
    gkf = GroupKFold(n_splits=5)
    y_all = df["Yield_t_ha"].values
    groups = df["State_Name"].values
    sp_cats = ["Season", "Crop", "Crop_Group"]
    sp_cols = sp_cats + CLIMATE_GEO_NUM_COLS

    oof_preds: Dict[str, np.ndarray] = {
        "Ridge Linear Regression (Shinyclimensa 2026)": np.zeros(len(df)),
        "Random Forest (Shinyclimensa 2026 GitHub)": np.zeros(len(df)),
        "Gradient Boosting (Shinyclimensa 2026 GitHub)": np.zeros(len(df)),
        "LightGBM (Weather-Only)": np.zeros(len(df)),
        "XGBoost 3.x (Weather-Only)": np.zeros(len(df)),
        "CatBoost (Weather-Only)": np.zeros(len(df)),
        "TerraFormer-GBDT Spatial Blend": np.zeros(len(df)),
    }

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, y_all, groups), start=1):
        df_tr = df.iloc[tr_idx]
        df_te = df.iloc[te_idx]
        y_tr = y_all[tr_idx]

        # Crop-normalized target around training crop mean (zero-lag spatial regime!)
        c_means = df_tr.groupby("Crop")["Yield_t_ha"].mean().to_dict()
        c_stds = df_tr.groupby("Crop")["Yield_t_ha"].std().clip(lower=0.1).to_dict()
        mu_tr = df_tr["Crop"].map(c_means).values
        sd_tr = df_tr["Crop"].map(c_stds).values
        mu_te = df_te["Crop"].map(c_means).values
        sd_te = df_te["Crop"].map(c_stds).values
        z_tr = (y_tr - mu_tr) / sd_tr

        pre_lin = ColumnTransformer(
            [
                ("num", RobustScaler(), CLIMATE_GEO_NUM_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=40), sp_cats),
            ]
        )
        X_tr_lin = pre_lin.fit_transform(df_tr[sp_cols])
        X_te_lin = pre_lin.transform(df_te[sp_cols])
        ridge = Ridge(alpha=10.0, max_iter=10000, random_state=42)
        ridge.fit(X_tr_lin, np.log1p(y_tr))
        oof_preds["Ridge Linear Regression (Shinyclimensa 2026)"][te_idx] = np.clip(np.expm1(ridge.predict(X_te_lin)), 0.0, None)

        pre_tree = ColumnTransformer(
            [
                ("num", "passthrough", CLIMATE_GEO_NUM_COLS),
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), sp_cats),
            ]
        )
        X_tr_tr = pre_tree.fit_transform(df_tr[sp_cols])
        X_te_tr = pre_tree.transform(df_te[sp_cols])

        rf = RandomForestRegressor(n_estimators=120, max_depth=16, min_samples_leaf=3, max_features=0.8, random_state=42, n_jobs=-1)
        rf.fit(X_tr_tr, y_tr)
        oof_preds["Random Forest (Shinyclimensa 2026 GitHub)"][te_idx] = np.clip(rf.predict(X_te_tr), 0.0, None)

        gbr = GradientBoostingRegressor(random_state=42)
        gbr.fit(X_tr_tr, y_tr)
        oof_preds["Gradient Boosting (Shinyclimensa 2026 GitHub)"][te_idx] = np.clip(gbr.predict(X_te_tr), 0.0, None)

        tr_cat, [te_cat] = align_categories(
            prepare_cat_frames(df_tr, sp_cats, CLIMATE_GEO_NUM_COLS),
            [prepare_cat_frames(df_te, sp_cats, CLIMATE_GEO_NUM_COLS)],
            sp_cats,
        )
        lgb = LGBMRegressor(
            objective="huber", alpha=1.0,
            n_estimators=450, learning_rate=0.03, num_leaves=31, max_depth=7, min_child_samples=50,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, random_state=42, n_jobs=-1, verbose=-1
        )
        lgb.fit(tr_cat, z_tr)
        p_lgb = np.clip(mu_te + lgb.predict(te_cat) * sd_te, 0.0, None)
        oof_preds["LightGBM (Weather-Only)"][te_idx] = p_lgb

        xgb_m = XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=1.0,
            n_estimators=450, learning_rate=0.03, max_depth=6, min_child_weight=15,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, tree_method="hist", enable_categorical=True,
            random_state=42, n_jobs=-1
        )
        xgb_m.fit(tr_cat, z_tr)
        p_xgb = np.clip(mu_te + xgb_m.predict(te_cat) * sd_te, 0.0, None)
        oof_preds["XGBoost 3.x (Weather-Only)"][te_idx] = p_xgb

        cb_tr = df_tr[sp_cols].copy()
        cb_te = df_te[sp_cols].copy()
        for c in sp_cats:
            cb_tr[c] = cb_tr[c].astype(str)
            cb_te[c] = cb_te[c].astype(str)
        cb = CatBoostRegressor(
            iterations=500, learning_rate=0.04, depth=6, l2_leaf_reg=10.0,
            loss_function="Huber:delta=1.0", max_ctr_complexity=2, border_count=64,
            allow_writing_files=False, cat_features=sp_cats, random_seed=42, verbose=False, thread_count=-1
        )
        cb.fit(cb_tr, z_tr)
        p_cb = np.clip(mu_te + cb.predict(cb_te) * sd_te, 0.0, None)
        oof_preds["CatBoost (Weather-Only)"][te_idx] = p_cb

        oof_preds["TerraFormer-GBDT Spatial Blend"][te_idx] = 0.40 * p_cb + 0.35 * p_lgb + 0.25 * p_xgb
        print(f"  Spatial fold {fold}/5 complete.")

    rows = []
    for name, preds in oof_preds.items():
        m = eval_metrics(y_all, preds)
        m["Model"] = name
        rows.append(m)
    return pd.DataFrame(rows).sort_values("RMSE_t_ha").reset_index(drop=True)


def compute_productivity_simulation(
    df_test: pd.DataFrame,
    preds_best: np.ndarray,
    preds_pers: np.ndarray,
    preds_shiny_rf: np.ndarray | None = None,
) -> Tuple[pd.DataFrame, dict]:
    sim = df_test[["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Crop_Group", "Area", "Yield_t_ha", "Soil_Wetness_Top", "Rainfall_Anomaly_Pct", "Heat_Stress_Excess_C"]].copy()
    sim["Pred_TerraFormer"] = np.clip(preds_best, 0.0, None)
    sim["Pred_Persistence"] = np.clip(preds_pers, 0.0, None)
    if preds_shiny_rf is not None:
        sim["Pred_ShinyRF"] = np.clip(preds_shiny_rf, 0.0, None)

    food = sim[sim["Crop_Group"] != "Cash Crop"].copy()
    crop_means = food.groupby("Crop")["Yield_t_ha"].transform("mean")
    crop_stds = food.groupby("Crop")["Yield_t_ha"].transform("std").clip(lower=0.1)
    food["Actual_Z"] = (food["Yield_t_ha"] - crop_means) / crop_stds
    food["TerraFormer_Z"] = (food["Pred_TerraFormer"] - crop_means) / crop_stds
    food["Persistence_Z"] = (food["Pred_Persistence"] - crop_means) / crop_stds
    if preds_shiny_rf is not None:
        food["ShinyRF_Z"] = (food["Pred_ShinyRF"] - crop_means) / crop_stds

    counts = food.groupby(["State_Name", "District_Name", "Crop_Year", "Season"])["Crop"].transform("count")
    multi = food[counts >= 2].copy()

    grp_cols = ["State_Name", "District_Name", "Crop_Year", "Season"]
    baseline_realized = multi.groupby(grp_cols)["Yield_t_ha"].mean()
    pers_idx = multi.groupby(grp_cols)["Persistence_Z"].idxmax()
    terra_idx = multi.groupby(grp_cols)["TerraFormer_Z"].idxmax()

    pers_realized = multi.loc[pers_idx].set_index(grp_cols)["Yield_t_ha"]
    terra_realized = multi.loc[terra_idx].set_index(grp_cols)["Yield_t_ha"]

    comp_dict = {
        "Observed_Mean_Yield": baseline_realized,
        "Persistence_Guided_Realized_Yield": pers_realized,
        "TerraFormer_Guided_Realized_Yield": terra_realized,
    }
    if preds_shiny_rf is not None:
        shiny_idx = multi.groupby(grp_cols)["ShinyRF_Z"].idxmax()
        comp_dict["ShinyRF_Guided_Realized_Yield"] = multi.loc[shiny_idx].set_index(grp_cols)["Yield_t_ha"]
    comp = pd.DataFrame(comp_dict).dropna()

    cereals = sim[sim["Crop_Group"] == "Cereal"].copy()
    c_cnt = cereals.groupby(grp_cols)["Crop"].transform("count")
    c_multi = cereals[c_cnt >= 2].copy()
    c_base = c_multi.groupby(grp_cols)["Yield_t_ha"].mean()
    c_terra = c_multi.loc[c_multi.groupby(grp_cols)["Pred_TerraFormer"].idxmax()].set_index(grp_cols)["Yield_t_ha"]
    c_pers = c_multi.loc[c_multi.groupby(grp_cols)["Pred_Persistence"].idxmax()].set_index(grp_cols)["Yield_t_ha"]

    stressed = sim[(sim["Rainfall_Anomaly_Pct"] < -20.0) | (sim["Heat_Stress_Excess_C"] > 3.0)]
    summary = {
        "multi_crop_district_seasons": int(len(comp)),
        "observed_mean_t_ha": float(comp["Observed_Mean_Yield"].mean()),
        "persistence_guided_t_ha": float(comp["Persistence_Guided_Realized_Yield"].mean()),
        "terraformer_guided_t_ha": float(comp["TerraFormer_Guided_Realized_Yield"].mean()),
        "crop_selection_gain_vs_observed_pct": float(
            (comp["TerraFormer_Guided_Realized_Yield"].mean() / comp["Observed_Mean_Yield"].mean() - 1.0) * 100.0
        ),
        "crop_selection_gain_vs_persistence_pct": float(
            (comp["TerraFormer_Guided_Realized_Yield"].mean() / comp["Persistence_Guided_Realized_Yield"].mean() - 1.0) * 100.0
        ),
        "cereal_choice_gain_vs_observed_pct": float((c_terra.mean() / c_base.mean() - 1.0) * 100.0) if len(c_base) else 0.0,
        "cereal_choice_gain_vs_persistence_pct": float((c_terra.mean() / c_pers.mean() - 1.0) * 100.0) if len(c_pers) else 0.0,
        "stressed_observations_count": int(len(stressed)),
        "stressed_mean_yield_t_ha": float(stressed["Yield_t_ha"].mean()),
        "normal_mean_yield_t_ha": float(sim.drop(stressed.index)["Yield_t_ha"].mean()),
    }
    if preds_shiny_rf is not None and "ShinyRF_Guided_Realized_Yield" in comp.columns:
        summary["shiny_rf_guided_t_ha"] = float(comp["ShinyRF_Guided_Realized_Yield"].mean())
        summary["crop_selection_gain_vs_shinyclimensa_rf_pct"] = float(
            (comp["TerraFormer_Guided_Realized_Yield"].mean() / comp["ShinyRF_Guided_Realized_Yield"].mean() - 1.0) * 100.0
        )
    return comp.reset_index(), summary


def main() -> None:
    t0 = time.time()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PATH)
    df["Lag1_Minus_Roll3"] = df["Yield_Lag1"] - df["Yield_Roll3_Mean"]
    df, dist_net_lookup, net_stats = add_causal_diversity_and_network(df, df["Crop_Year"] <= 2010)
    print(f"Loaded curated dataset: {df.shape} | Train NetworkX nodes={net_stats['nodes']}, edges={net_stats['edges']}")

    df_tr = df[df["Crop_Year"] <= 2010].copy().reset_index(drop=True)
    df_val = df[df["Crop_Year"] == 2011].copy().reset_index(drop=True)
    df_cal = df[df["Crop_Year"] == 2012].copy().reset_index(drop=True)
    df_te = df[df["Crop_Year"] >= 2013].copy().reset_index(drop=True)

    y_tr = df_tr["Yield_t_ha"].values
    y_val = df_val["Yield_t_ha"].values
    y_cal = df_cal["Yield_t_ha"].values
    y_te = df_te["Yield_t_ha"].values
    y_pers_te = df_te["Yield_Lag1"].values
    y_roll3_te = df_te["Yield_Roll3_Mean"].values

    crop_stds_train = df_tr.groupby("Crop")["Yield_t_ha"].std().to_dict()
    anc_tr, sc_tr, z_tr = compute_anchor_and_z(df_tr, crop_stds_train)
    anc_val, sc_val, z_val = compute_anchor_and_z(df_val, crop_stds_train)
    anc_cal, sc_cal, z_cal = compute_anchor_and_z(df_cal, crop_stds_train)
    anc_te, sc_te, z_te = compute_anchor_and_z(df_te, crop_stds_train)

    print(f"Splits -> Train(<=2010): {len(df_tr)}, Val/Blend(2011): {len(df_val)}, Cal(2012): {len(df_cal)}, Test(2013-15): {len(df_te)}")

    preds_val: Dict[str, np.ndarray] = {}
    preds_cal: Dict[str, np.ndarray] = {}
    preds_te: Dict[str, np.ndarray] = {}
    timings: Dict[str, float] = {}

    # 1. Baselines
    preds_te["Persistence Baseline (Y_t-1)"] = y_pers_te
    preds_te["Trailing 3-Yr Mean Baseline"] = y_roll3_te
    timings["Persistence Baseline (Y_t-1)"] = 0.0
    timings["Trailing 3-Yr Mean Baseline"] = 0.0

    # 2. Published Paper & Official GitHub Baseline (Shinyclimensa & Parthiban, Frontiers in Agronomy 2026)
    print("Running Shinyclimensa & Parthiban (Frontiers 2026 + GitHub shinyclimensac29) Network-ML Baselines & Leakage Audit...")
    st = time.time()
    sh_cal, sh_te, shiny_audit = evaluate_shinyclimensa_github_models(
        df_tr, df_cal, df_te, eval_metrics, y_pers_te
    )
    preds_cal.update(sh_cal)
    preds_te.update(sh_te)
    sh_time = round((time.time() - st) / 3.0, 2)
    for mname, p_arr in sh_te.items():
        timings[mname] = sh_time
        print(f"  {mname}: Test R2={r2_score(y_te, p_arr):.4f}, RMSE={np.sqrt(mean_squared_error(y_te, p_arr)):.4f}, MAE={mean_absolute_error(y_te, p_arr):.4f}")
    print(
        f"  [GitHub Notebook Leakage Audit] Raw grp.diff(1)+Production RF R2={shiny_audit['leaky_rf_metrics']['R2']:.4f} "
        f"vs Causal RF R2={shiny_audit['causal_rf_metrics']['R2']:.4f} "
        f"(artificial +{shiny_audit['leakage_r2_inflation']:.4f} R2 inflation)"
    )

    # 2b. Additional Classical & Literature Baselines (Decision Tree + Nikhil et al. ExtraTrees)
    pre_leg_tree = ColumnTransformer(
        [
            ("num", "passthrough", FULL_NUM_COLS),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
        ]
    )
    X_tr_leg = pre_leg_tree.fit_transform(df_tr[FULL_FEATURES])
    X_val_leg = pre_leg_tree.transform(df_val[FULL_FEATURES])
    X_cal_leg = pre_leg_tree.transform(df_cal[FULL_FEATURES])
    X_te_leg = pre_leg_tree.transform(df_te[FULL_FEATURES])

    legacy_specs = {
        "Decision Tree Regressor (Legacy)": DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=42),
        "Extra Trees (Nikhil et al. 2024)": ExtraTreesRegressor(n_estimators=150, max_depth=18, min_samples_leaf=4, max_features=0.8, random_state=42, n_jobs=-1),
    }
    for name, mdl in legacy_specs.items():
        st = time.time()
        mdl.fit(X_tr_leg, y_tr)
        preds_val[name] = np.clip(mdl.predict(X_val_leg), 0.0, None)
        preds_cal[name] = np.clip(mdl.predict(X_cal_leg), 0.0, None)
        preds_te[name] = np.clip(mdl.predict(X_te_leg), 0.0, None)
        timings[name] = round(time.time() - st, 2)
        print(f"  {name}: Test R2={r2_score(y_te, preds_te[name]):.4f}, RMSE={np.sqrt(mean_squared_error(y_te, preds_te[name])):.4f}, MAE={mean_absolute_error(y_te, preds_te[name]):.4f}")

    # 3. Published Paper Re-Implementation: Yenkikar et al. (MethodsX 2025)
    print("Running Published Benchmark Re-Implementation (Yenkikar et al., MethodsX 2025)...")
    st = time.time()
    preds_te["LSTM+RF+XGB Hybrid (Yenkikar et al. 2025)"] = run_yenkikar_hybrid(
        df_tr[FULL_FEATURES], y_tr, df_te[FULL_FEATURES], FULL_NUM_COLS, CAT_COLS
    )
    timings["LSTM+RF+XGB Hybrid (Yenkikar et al. 2025)"] = round(time.time() - st, 2)
    print(f"  Yenkikar Hybrid: Test R2={r2_score(y_te, preds_te['LSTM+RF+XGB Hybrid (Yenkikar et al. 2025)']):.4f}, RMSE={np.sqrt(mean_squared_error(y_te, preds_te['LSTM+RF+XGB Hybrid (Yenkikar et al. 2025)'])):.4f}")

    # Leakage audit on random 80/20 split vs strict temporal split
    X_rand_tr, X_rand_te, y_rand_tr, y_rand_te = train_test_split(
        df[FULL_FEATURES], df["Yield_t_ha"].values, test_size=0.20, random_state=42
    )
    tr_r_cat, [te_r_cat] = align_categories(
        prepare_cat_frames(X_rand_tr, CAT_COLS, FULL_NUM_COLS),
        [prepare_cat_frames(X_rand_te, CAT_COLS, FULL_NUM_COLS)],
        CAT_COLS,
    )
    xgb_leak = XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.05, tree_method="hist", enable_categorical=True, random_state=42, n_jobs=-1)
    xgb_leak.fit(tr_r_cat, y_rand_tr)
    p_leak = np.clip(xgb_leak.predict(te_r_cat), 0.0, None)
    leak_audit = {
        "random_80_20_split": eval_metrics(y_rand_te, p_leak),
        "strict_temporal_split": None,
        "shinyclimensa_github_audit": shiny_audit,
    }

    # 4. Trending 2025-2026 Models (Crop-Normalized Huber Residual-Anchored)
    tr_cat, [val_cat, cal_cat, te_cat] = align_categories(
        prepare_cat_frames(df_tr, TREND_CAT_COLS, TREND_NUM_COLS),
        [
            prepare_cat_frames(df_val, TREND_CAT_COLS, TREND_NUM_COLS),
            prepare_cat_frames(df_cal, TREND_CAT_COLS, TREND_NUM_COLS),
            prepare_cat_frames(df_te, TREND_CAT_COLS, TREND_NUM_COLS),
        ],
        TREND_CAT_COLS,
    )

    print("Tuning & Training LightGBM (Optuna + Huber Residual)...")
    st = time.time()
    best_lgb_params = tune_lightgbm_residual(tr_cat, z_tr, val_cat, z_val, y_val, anc_val, sc_val)
    lgb_model = LGBMRegressor(
        objective="huber", n_estimators=1500, subsample_freq=1, random_state=42, n_jobs=-1, verbose=-1, **best_lgb_params
    )
    lgb_model.fit(tr_cat, z_tr, eval_set=[(val_cat, z_val)], callbacks=[early_stopping(40, verbose=False)])
    preds_val["LightGBM (Optuna-Tuned)"] = invert_z(anc_val, sc_val, lgb_model.predict(val_cat))
    preds_cal["LightGBM (Optuna-Tuned)"] = invert_z(anc_cal, sc_cal, lgb_model.predict(cal_cat))
    preds_te["LightGBM (Optuna-Tuned)"] = invert_z(anc_te, sc_te, lgb_model.predict(te_cat))
    timings["LightGBM (Optuna-Tuned)"] = round(time.time() - st, 2)
    print(f"  LightGBM Done: R2={r2_score(y_te, preds_te['LightGBM (Optuna-Tuned)']):.4f}, RMSE={np.sqrt(mean_squared_error(y_te, preds_te['LightGBM (Optuna-Tuned)'])):.4f}, MAE={mean_absolute_error(y_te, preds_te['LightGBM (Optuna-Tuned)']):.4f}")

    print("Tuning & Training XGBoost 3.x (Optuna + PseudoHuber Residual)...")
    st = time.time()
    best_xgb_params = tune_xgboost_residual(tr_cat, z_tr, val_cat, z_val, y_val, anc_val, sc_val)
    xgb_model = XGBRegressor(
        **best_xgb_params,
        objective="reg:pseudohubererror",
        n_estimators=1500,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=40,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(tr_cat, z_tr, eval_set=[(val_cat, z_val)], verbose=False)
    preds_val["XGBoost 3.x (Optuna-Tuned)"] = invert_z(anc_val, sc_val, xgb_model.predict(val_cat))
    preds_cal["XGBoost 3.x (Optuna-Tuned)"] = invert_z(anc_cal, sc_cal, xgb_model.predict(cal_cat))
    preds_te["XGBoost 3.x (Optuna-Tuned)"] = invert_z(anc_te, sc_te, xgb_model.predict(te_cat))
    timings["XGBoost 3.x (Optuna-Tuned)"] = round(time.time() - st, 2)
    leak_audit["strict_temporal_split"] = eval_metrics(y_te, preds_te["XGBoost 3.x (Optuna-Tuned)"], y_pers_te)
    print(f"  XGBoost 3.x Done: R2={r2_score(y_te, preds_te['XGBoost 3.x (Optuna-Tuned)']):.4f}, RMSE={np.sqrt(mean_squared_error(y_te, preds_te['XGBoost 3.x (Optuna-Tuned)'])):.4f}, MAE={mean_absolute_error(y_te, preds_te['XGBoost 3.x (Optuna-Tuned)']):.4f}")

    print("Tuning & Training CatBoost (Optuna + Huber Residual)...")
    st = time.time()
    best_cb_params = tune_catboost_residual(df_tr, z_tr, df_val, z_val, y_val, anc_val, sc_val)
    cb_tr = df_tr[TREND_FEATURES].copy()
    cb_val = df_val[TREND_FEATURES].copy()
    cb_cal = df_cal[TREND_FEATURES].copy()
    cb_te = df_te[TREND_FEATURES].copy()
    for frame in [cb_tr, cb_val, cb_cal, cb_te]:
        for c in TREND_CAT_COLS:
            frame[c] = frame[c].astype(str)

    cb_model = CatBoostRegressor(
        **best_cb_params,
        iterations=1200,
        cat_features=TREND_CAT_COLS,
        max_ctr_complexity=2,
        border_count=64,
        allow_writing_files=False,
        loss_function="Huber:delta=0.8",
        eval_metric="RMSE",
        random_seed=42,
        verbose=False,
        thread_count=-1,
    )
    cb_model.fit(cb_tr, z_tr, eval_set=(cb_val, z_val), early_stopping_rounds=45, verbose=False)
    preds_val["CatBoost (Optuna-Tuned)"] = invert_z(anc_val, sc_val, cb_model.predict(cb_val))
    preds_cal["CatBoost (Optuna-Tuned)"] = invert_z(anc_cal, sc_cal, cb_model.predict(cb_cal))
    preds_te["CatBoost (Optuna-Tuned)"] = invert_z(anc_te, sc_te, cb_model.predict(cb_te))
    timings["CatBoost (Optuna-Tuned)"] = round(time.time() - st, 2)
    print(f"  CatBoost Done: R2={r2_score(y_te, preds_te['CatBoost (Optuna-Tuned)']):.4f}, RMSE={np.sqrt(mean_squared_error(y_te, preds_te['CatBoost (Optuna-Tuned)'])):.4f}, MAE={mean_absolute_error(y_te, preds_te['CatBoost (Optuna-Tuned)']):.4f}")

    # 5. Load Modern Tabular Deep Learning (PyTorch FT-Transformer & TabGatedNet)
    dl_npz = ART_DIR / "dl_predictions.npz"
    if not dl_npz.exists():
        print("Launching standalone PyTorch DL stage...")
        subprocess.run([sys.executable, "-u", str(ROOT_DIR / "src" / "models" / "train_dl_stage.py")], check=True)
    dl_data = np.load(dl_npz)
    preds_val["FT-Transformer (PyTorch)"] = dl_data["ft_val"]
    preds_cal["FT-Transformer (PyTorch)"] = dl_data["ft_cal"]
    preds_te["FT-Transformer (PyTorch)"] = dl_data["ft_te"]
    timings["FT-Transformer (PyTorch)"] = float(dl_data["ft_time"][0])

    preds_val["TabGatedNet (PyTorch)"] = dl_data["tg_val"]
    preds_cal["TabGatedNet (PyTorch)"] = dl_data["tg_cal"]
    preds_te["TabGatedNet (PyTorch)"] = dl_data["tg_te"]
    timings["TabGatedNet (PyTorch)"] = float(dl_data["tg_time"][0])
    ft_attn_mean = dl_data["ft_attn_mean"]
    ft_feature_names = [str(x) for x in dl_data["feature_names"]]

    # 6. Proposed TerraFormer-Stack (Constrained Non-Negative Residual Blending + Mondrian Conformal)
    print("Fitting TerraFormer-Stack Meta-Learner & Calibrating Mondrian Conformal Prediction...")
    st = time.time()
    base_names = [
        "CatBoost (Optuna-Tuned)",
        "LightGBM (Optuna-Tuned)",
        "XGBoost 3.x (Optuna-Tuned)",
        "FT-Transformer (PyTorch)",
        "TabGatedNet (PyTorch)",
    ]
    # Blend in standardized residual Z-delta space so all 10 crops contribute proportionally
    Z_val_mat = np.column_stack([(preds_val[m] - anc_val) / sc_val for m in base_names])
    Z_cal_mat = np.column_stack([(preds_cal[m] - anc_cal) / sc_cal for m in base_names])
    Z_te_mat = np.column_stack([(preds_te[m] - anc_te) / sc_te for m in base_names])

    best_alpha = 1.0
    best_cv_rmse = float("inf")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for alpha in np.logspace(-2, 2.5, 12):
        cv_errs = []
        for f_tr, f_va in kf.split(Z_val_mat):
            m = Ridge(alpha=float(alpha), positive=True, fit_intercept=False)
            m.fit(Z_val_mat[f_tr], z_val[f_tr])
            cv_errs.append(mean_squared_error(z_val[f_va], m.predict(Z_val_mat[f_va])))
        mean_cv = float(np.sqrt(np.mean(cv_errs)))
        if mean_cv < best_cv_rmse:
            best_cv_rmse = mean_cv
            best_alpha = float(alpha)

    meta_ridge = Ridge(alpha=best_alpha, positive=True, fit_intercept=False)
    meta_ridge.fit(Z_val_mat, z_val)
    raw_weights = np.maximum(meta_ridge.coef_, 0.0)
    norm_weights = raw_weights / max(raw_weights.sum(), 1e-8)

    # Convex normalized ensemble blend
    z_cal_hat = Z_cal_mat @ norm_weights
    z_te_hat = Z_te_mat @ norm_weights
    preds_cal["TerraFormer-Stack (Proposed)"] = invert_z(anc_cal, sc_cal, z_cal_hat)
    preds_te["TerraFormer-Stack (Proposed)"] = invert_z(anc_te, sc_te, z_te_hat)
    timings["TerraFormer-Stack (Proposed)"] = round(time.time() - st, 2)

    # Crop-Conditional (Mondrian) Split Conformal Prediction on 2012 Calibration Set
    cal_abs_err = np.abs(y_cal - preds_cal["TerraFormer-Stack (Proposed)"])
    conformal_q90: Dict[str, float] = {}
    conformal_q80: Dict[str, float] = {}
    for crop_name in sorted(df["Crop"].unique()):
        mask = (df_cal["Crop"] == crop_name).values
        errs = cal_abs_err[mask]
        n = len(errs)
        q90_lvl = min(1.0, np.ceil((n + 1) * 0.90) / max(n, 1))
        q80_lvl = min(1.0, np.ceil((n + 1) * 0.80) / max(n, 1))
        conformal_q90[crop_name] = float(np.quantile(errs, q90_lvl))
        conformal_q80[crop_name] = float(np.quantile(errs, q80_lvl))

    te_q90 = df_te["Crop"].map(conformal_q90).values
    te_q80 = df_te["Crop"].map(conformal_q80).values
    y_hat_best = preds_te["TerraFormer-Stack (Proposed)"]
    lo90 = np.clip(y_hat_best - te_q90, 0.0, None)
    hi90 = y_hat_best + te_q90
    lo80 = np.clip(y_hat_best - te_q80, 0.0, None)
    hi80 = y_hat_best + te_q80

    picp90 = float(np.mean((y_te >= lo90) & (y_te <= hi90)) * 100.0)
    picp80 = float(np.mean((y_te >= lo80) & (y_te <= hi80)) * 100.0)
    mpiw90 = float(np.mean(hi90 - lo90))

    # 7. Compile Temporal Benchmark Table (All 10 Crops + Non-Sugarcane 9 Staple Crops)
    mk_ns = (df_te["Crop"] != "Sugarcane").values
    bench_rows = []
    for name, p in preds_te.items():
        m = eval_metrics(y_te, p, y_pers_te)
        m_ns = eval_metrics(y_te[mk_ns], p[mk_ns], y_pers_te[mk_ns])
        m["FoodCrops_RMSE_t_ha"] = m_ns["RMSE_t_ha"]
        m["FoodCrops_MAE_t_ha"] = m_ns["MAE_t_ha"]
        m["FoodCrops_R2"] = m_ns["R2"]
        m["Model"] = name
        m["Train_Time_s"] = timings.get(name, 0.0)
        m["Category"] = (
            "Proposed Hybrid" if "TerraFormer" in name
            else "Trending DL (2025-26)" if ("Transformer" in name or "TabGated" in name)
            else "Trending GBDT (2025-26)" if ("LightGBM" in name or "CatBoost" in name or "XGBoost 3.x" in name)
            else "Base Paper + GitHub (2026)" if "Shinyclimensa" in name
            else "Published Literature" if ("Yenkikar" in name or "Nikhil" in name)
            else "Classical Tree Baseline" if "Decision Tree" in name
            else "Non-ML Baseline"
        )
        bench_rows.append(m)

    temporal_df = pd.DataFrame(bench_rows).sort_values("RMSE_t_ha").reset_index(drop=True)
    temporal_df.to_csv(ART_DIR / "temporal_benchmark.csv", index=False)
    print("\n=== TEMPORAL HOLDOUT BENCHMARK (2013-2015 UNSEEN YEARS, N=10,141) ===")
    print(temporal_df[["Model", "Category", "R2", "RMSE_t_ha", "MAE_t_ha", "FoodCrops_RMSE_t_ha", "Skill_vs_Persistence_pct"]].to_string(index=False))

    # 8. Per-Crop Comparison
    crop_rows = []
    for crop_name in sorted(df_te["Crop"].unique()):
        mk = (df_te["Crop"] == crop_name).values
        yt = y_te[mk]
        yp = y_pers_te[mk]
        yrf = preds_te["Random Forest (Shinyclimensa 2026 GitHub)"][mk]
        ygb = preds_te["Gradient Boosting (Shinyclimensa 2026 GitHub)"][mk]
        yag = y_hat_best[mk]
        cov90 = float(np.mean((yt >= lo90[mk]) & (yt <= hi90[mk])) * 100.0)
        rmse_rf = float(np.sqrt(mean_squared_error(yt, yrf)))
        rmse_ag = float(np.sqrt(mean_squared_error(yt, yag)))
        mae_rf = float(mean_absolute_error(yt, yrf))
        mae_ag = float(mean_absolute_error(yt, yag))
        crop_rows.append(
            {
                "Crop": crop_name,
                "Crop_Group": df_te.loc[mk, "Crop_Group"].iloc[0],
                "N_Test": int(mk.sum()),
                "Mean_Yield_t_ha": float(yt.mean()),
                "Pers_RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
                "Shiny_RF_RMSE": rmse_rf,
                "Shiny_GBR_RMSE": float(np.sqrt(mean_squared_error(yt, ygb))),
                "TerraFormer_RMSE": rmse_ag,
                "Shiny_RF_MAE": mae_rf,
                "TerraFormer_MAE": mae_ag,
                "TerraFormer_R2": float(r2_score(yt, yag)),
                "RMSE_Gain_vs_Shiny_RF_pct": (1.0 - rmse_ag / max(rmse_rf, 1e-8)) * 100.0,
                "MAE_Gain_vs_Shiny_RF_pct": (1.0 - mae_ag / max(mae_rf, 1e-8)) * 100.0,
                "Conformal_PICP_90_pct": cov90,
                "Conformal_HalfWidth_q90": conformal_q90[crop_name],
            }
        )
    per_crop_df = pd.DataFrame(crop_rows).sort_values("N_Test", ascending=False).reset_index(drop=True)

    # 9. Spatial State-Held-Out Generalization
    spatial_df = run_spatial_state_holdout(df)
    print("\n=== STATE-HELD-OUT SPATIAL GENERALIZATION (ZERO YIELD LAGS, 5-FOLD GROUP CV) ===")
    print(spatial_df[["Model", "R2", "RMSE_t_ha", "MAE_t_ha", "RMSLE"]].to_string(index=False))

    # 10. Exact TreeSHAP (on Crop-Normalized Yield Deviation Z_delta) & FT-Transformer Attention
    print("Computing TreeSHAP & FT-Transformer Attention Importances...")
    shap_sample = df_te.sample(n=min(2500, len(df_te)), random_state=42).copy()
    shap_X_lgb = align_categories(
        prepare_cat_frames(df_tr, TREND_CAT_COLS, TREND_NUM_COLS),
        [prepare_cat_frames(shap_sample, TREND_CAT_COLS, TREND_NUM_COLS)],
        TREND_CAT_COLS,
    )[1][0]
    explainer = shap.TreeExplainer(lgb_model)
    shap_vals = explainer.shap_values(shap_X_lgb)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame(
        {"Feature": TREND_FEATURES, "Mean_Abs_SHAP_Z": mean_abs_shap}
    ).sort_values("Mean_Abs_SHAP_Z", ascending=False).reset_index(drop=True)
    shap_df["Share_Pct"] = shap_df["Mean_Abs_SHAP_Z"] / shap_df["Mean_Abs_SHAP_Z"].sum() * 100.0

    shap_detail = shap_sample[["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Crop_Group", "Yield_t_ha", "Seasonal_Rainfall_mm", "Soil_Wetness_Top", "Temp_Max_C", "Yield_Lag1"]].copy()
    for j, f in enumerate(TREND_FEATURES):
        shap_detail[f"SHAP_{f}"] = shap_vals[:, j]
    shap_detail.to_parquet(ART_DIR / "shap_sample_details.parquet", index=False)

    ft_attn_df = pd.DataFrame(
        {"Feature": ft_feature_names, "Mean_CLS_Attention": ft_attn_mean}
    ).sort_values("Mean_CLS_Attention", ascending=False).reset_index(drop=True)

    # 11. Agronomic Productivity Gain Simulation
    sim_df, prod_summary = compute_productivity_simulation(
        df_te,
        y_hat_best,
        y_pers_te,
        preds_te["Random Forest (Shinyclimensa 2026 GitHub)"],
    )

    # 12. Save Test Predictions & Artifacts
    test_export = df_te[
        ["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Crop_Group", "Latitude", "Longitude",
         "Area", "Production", "Yield_t_ha", "Yield_Lag1", "Seasonal_Rainfall_mm", "Temp_Mean_C", "Temp_Max_C",
         "Soil_Wetness_Top", "Rainfall_Anomaly_Pct", "Temp_Anomaly_C"]
    ].copy()
    test_export["Pred_TerraFormer"] = y_hat_best
    test_export["Pred_CatBoost"] = preds_te["CatBoost (Optuna-Tuned)"]
    test_export["Pred_LightGBM"] = preds_te["LightGBM (Optuna-Tuned)"]
    test_export["Pred_XGBoost"] = preds_te["XGBoost 3.x (Optuna-Tuned)"]
    test_export["Pred_FT_Transformer"] = preds_te["FT-Transformer (PyTorch)"]
    test_export["Pred_Shiny_RF"] = preds_te["Random Forest (Shinyclimensa 2026 GitHub)"]
    test_export["Pred_Shiny_GBR"] = preds_te["Gradient Boosting (Shinyclimensa 2026 GitHub)"]
    test_export["Pred_Yenkikar_Hybrid"] = preds_te["LSTM+RF+XGB Hybrid (Yenkikar et al. 2025)"]
    test_export["Lower_90"] = lo90
    test_export["Upper_90"] = hi90
    test_export["Lower_80"] = lo80
    test_export["Upper_80"] = hi80
    test_export["Abs_Error"] = np.abs(test_export["Yield_t_ha"] - test_export["Pred_TerraFormer"])

    # Lightweight Weather-Only LightGBM model for Zero-Lag spatial inference mode in UI
    sp_cats = ["Season", "Crop", "Crop_Group"]
    tr_w_cat, _ = align_categories(
        prepare_cat_frames(df_tr, sp_cats, CLIMATE_GEO_NUM_COLS),
        [],
        sp_cats,
    )
    c_means_tr = df_tr.groupby("Crop")["Yield_t_ha"].mean().to_dict()
    c_stds_tr_clip = df_tr.groupby("Crop")["Yield_t_ha"].std().clip(lower=0.1).to_dict()
    z_w_tr = (df_tr["Yield_t_ha"].values - df_tr["Crop"].map(c_means_tr).values) / df_tr["Crop"].map(c_stds_tr_clip).values
    lgb_weather_only = LGBMRegressor(
        objective="huber", alpha=1.0,
        n_estimators=500, learning_rate=0.03, num_leaves=31, max_depth=7,
        min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, random_state=42, n_jobs=-1, verbose=-1
    )
    lgb_weather_only.fit(tr_w_cat, z_w_tr)

    temporal_df.to_csv(ART_DIR / "temporal_benchmark.csv", index=False)
    spatial_df.to_csv(ART_DIR / "spatial_benchmark.csv", index=False)
    per_crop_df.to_csv(ART_DIR / "per_crop_benchmark.csv", index=False)
    shap_df.to_csv(ART_DIR / "shap_global_importance.csv", index=False)
    ft_attn_df.to_csv(ART_DIR / "ft_attention_importance.csv", index=False)
    sim_df.to_parquet(ART_DIR / "productivity_simulation.parquet", index=False)
    test_export.to_parquet(ART_DIR / "test_predictions.parquet", index=False)

    cb_model.save_model(str(ART_DIR / "catboost_model.cbm"))
    joblib.dump(lgb_model, ART_DIR / "lightgbm_model.joblib")
    joblib.dump(lgb_weather_only, ART_DIR / "lightgbm_weather_only.joblib")
    xgb_model.save_model(str(ART_DIR / "xgboost_model.json"))
    joblib.dump(explainer, ART_DIR / "lgb_shap_explainer.joblib")

    def get_row(mname: str) -> dict:
        return temporal_df[temporal_df["Model"] == mname].iloc[0].to_dict()

    terra_m = get_row("TerraFormer-Stack (Proposed)")
    shiny_rf_m = get_row("Random Forest (Shinyclimensa 2026 GitHub)")
    shiny_gb_m = get_row("Gradient Boosting (Shinyclimensa 2026 GitHub)")
    shiny_lr_m = get_row("Ridge Linear Regression (Shinyclimensa 2026)")
    yenk_m = get_row("LSTM+RF+XGB Hybrid (Yenkikar et al. 2025)")
    pers_m = get_row("Persistence Baseline (Y_t-1)")
    leak_audit["strict_temporal_split"] = {
        "RMSE_t_ha": round(float(terra_m["RMSE_t_ha"]), 4),
        "MAE_t_ha": round(float(terra_m["MAE_t_ha"]), 4),
        "R2": round(float(terra_m["R2"]), 4),
    }

    meta_summary = {
        "project_name": "TerraPulse-XAI",
        "base_paper": {
            "authors": "C. Shinyclimensa & A. Parthiban",
            "year": 2026,
            "venue": "Frontiers in Agronomy, Vol. 8",
            "doi": "10.3389/fagro.2026.1767878",
            "title": "Network-enhanced machine learning framework for multi crop yield prediction: a comprehensive analysis of Indian agricultural data",
            "github_repo": "https://github.com/shinyclimensac29/Network-Enhanced-Machine-Learning-Framework-for-Multi-Crop-Yield-Prediction-on-ICRISAT-Dataset",
        },
        "dataset_rows": int(len(df)),
        "train_rows": int(len(df_tr)),
        "val_blend_rows": int(len(df_val)),
        "cal_rows": int(len(df_cal)),
        "test_rows": int(len(df_te)),
        "crop_means_train": {k: float(v) for k, v in c_means_tr.items()},
        "crop_stds_train": {k: float(v) for k, v in crop_stds_train.items()},
        "meta_weights": {m: round(float(w), 4) for m, w in zip(base_names, norm_weights)},
        "network_topology_stats": net_stats,
        "district_network_lookup": dist_net_lookup,
        "optuna_best_params": {
            "lightgbm": best_lgb_params,
            "xgboost": best_xgb_params,
            "catboost": best_cb_params,
        },
        "conformal": {
            "picp_90_pct": round(picp90, 2),
            "picp_80_pct": round(picp80, 2),
            "mpiw_90_t_ha": round(mpiw90, 4),
            "q90_by_crop": conformal_q90,
            "q80_by_crop": conformal_q80,
        },
        "improvements": {
            "rmse_reduction_vs_shinyclimensa_lr_pct": round((1 - terra_m["RMSE_t_ha"] / shiny_lr_m["RMSE_t_ha"]) * 100, 2),
            "rmse_reduction_vs_shinyclimensa_rf_pct": round((1 - terra_m["RMSE_t_ha"] / shiny_rf_m["RMSE_t_ha"]) * 100, 2),
            "rmse_reduction_vs_shinyclimensa_gbr_pct": round((1 - terra_m["RMSE_t_ha"] / shiny_gb_m["RMSE_t_ha"]) * 100, 2),
            "rmse_reduction_vs_persistence_pct": round((1 - terra_m["RMSE_t_ha"] / pers_m["RMSE_t_ha"]) * 100, 2),
            "rmse_reduction_vs_yenkikar_hybrid_pct": round((1 - terra_m["RMSE_t_ha"] / yenk_m["RMSE_t_ha"]) * 100, 2),
            "food_crops_rmse_reduction_vs_persistence_pct": round((1 - terra_m["FoodCrops_RMSE_t_ha"] / pers_m["FoodCrops_RMSE_t_ha"]) * 100, 2),
            "mae_reduction_vs_shinyclimensa_rf_pct": round((1 - terra_m["MAE_t_ha"] / shiny_rf_m["MAE_t_ha"]) * 100, 2),
            "mae_reduction_vs_shinyclimensa_gbr_pct": round((1 - terra_m["MAE_t_ha"] / shiny_gb_m["MAE_t_ha"]) * 100, 2),
            "mae_reduction_vs_yenkikar_hybrid_pct": round((1 - terra_m["MAE_t_ha"] / yenk_m["MAE_t_ha"]) * 100, 2),
        },
        "leakage_audit": leak_audit,
        "productivity_simulation": prod_summary,
        "cat_categories": {c: sorted(df_tr[c].astype(str).unique().tolist()) for c in CAT_COLS},
        "total_runtime_s": round(time.time() - t0, 2),
    }
    (ART_DIR / "experiment_summary.json").write_text(json.dumps(meta_summary, indent=2), encoding="utf-8")
    print("\n=== ALL ARTIFACTS SAVED SUCCESSFULLY ===")
    print(json.dumps(meta_summary["improvements"], indent=2))
    print("Conformal PICP90:", picp90, "PICP80:", picp80)
    print("Productivity simulation:", json.dumps(prod_summary, indent=2))


if __name__ == "__main__":
    main()
