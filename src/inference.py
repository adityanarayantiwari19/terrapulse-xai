"""
Live Multi-Model Inference, Mondrian Conformal Uncertainty,
Local TreeSHAP Waterfall & Counterfactual Crop-Recommendation Engine
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from src.data_pipeline import CROP_GROUP_MAP
from src.models.tabular_dl import FTTransformerNet, TabGatedNet, predict_tabular_dl
from src.models.train_benchmark import (
    CLIMATE_GEO_NUM_COLS,
    TREND_CAT_COLS,
    TREND_FEATURES,
    TREND_NUM_COLS,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ART_DIR = ROOT_DIR / "artifacts"
DATA_PATH = ROOT_DIR / "data" / "processed" / "agri_yield_panel.parquet"
GEOJSON_PATH = ROOT_DIR / "data" / "raw" / "india_states.geojson"


class AgriInferenceEngine:
    def __init__(self) -> None:
        self.summary = json.loads((ART_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
        self.cat_categories: Dict[str, List[str]] = self.summary["cat_categories"]
        self.conformal_q90: Dict[str, float] = self.summary["conformal"]["q90_by_crop"]
        self.conformal_q80: Dict[str, float] = self.summary["conformal"]["q80_by_crop"]
        self.crop_means: Dict[str, float] = self.summary["crop_means_train"]
        self.crop_stds: Dict[str, float] = self.summary["crop_stds_train"]
        self.meta_weights: Dict[str, float] = self.summary["meta_weights"]
        self.dist_net_lookup: Dict[str, dict] = self.summary.get("district_network_lookup", {})

        self.cb_model = CatBoostRegressor()
        self.cb_model.load_model(str(ART_DIR / "catboost_model.cbm"))
        self.lgb_model = joblib.load(ART_DIR / "lightgbm_model.joblib")
        self.lgb_weather_only = joblib.load(ART_DIR / "lightgbm_weather_only.joblib")
        self.xgb_model = XGBRegressor()
        self.xgb_model.load_model(str(ART_DIR / "xgboost_model.json"))

        self.dl_prep = joblib.load(ART_DIR / "dl_preprocessor.joblib")
        ft_ckpt = torch.load(ART_DIR / "ft_transformer.pt", map_location="cpu", weights_only=False)
        self.ft_net = FTTransformerNet(
            n_num=ft_ckpt["n_num"],
            cat_cardinalities=ft_ckpt["cat_cardinalities"],
            d_token=ft_ckpt.get("d_token", 32),
            n_layers=ft_ckpt.get("n_layers", 3),
            n_heads=ft_ckpt.get("n_heads", 4),
            dropout=ft_ckpt.get("dropout", 0.12),
        )
        self.ft_net.load_state_dict(ft_ckpt["state_dict"])
        self.ft_net.eval()

        tg_ckpt = torch.load(ART_DIR / "tab_gated_net.pt", map_location="cpu", weights_only=False)
        self.tg_net = TabGatedNet(
            n_num=tg_ckpt["n_num"],
            cat_cardinalities=tg_ckpt["cat_cardinalities"],
            cat_embed_dim=tg_ckpt.get("cat_embed_dim", 8),
            hidden_dim=tg_ckpt.get("hidden_dim", 160),
            n_steps=tg_ckpt.get("n_steps", 4),
            dropout=tg_ckpt.get("dropout", 0.12),
        )
        self.tg_net.load_state_dict(tg_ckpt["state_dict"])
        self.tg_net.eval()

        self.shap_explainer = joblib.load(ART_DIR / "lgb_shap_explainer.joblib")

    def _to_cat_df(self, df_row: pd.DataFrame, cat_cols: List[str], num_cols: List[str]) -> pd.DataFrame:
        out = df_row[cat_cols + num_cols].copy()
        for c in cat_cols:
            cats = pd.Index(self.cat_categories[c] + ["__UNK__"]).unique()
            vals = out[c].astype(str).where(out[c].astype(str).isin(cats), "__UNK__")
            out[c] = pd.Categorical(vals, categories=cats)
        for n in num_cols:
            out[n] = out[n].astype(np.float32)
        return out

    def build_feature_row(
        self,
        state: str,
        district: str,
        season: str,
        crop: str,
        year: int,
        area: float,
        lat: float,
        lon: float,
        rainfall_mm: float,
        temp_mean: float,
        temp_max: float,
        temp_min: float,
        humidity_pct: float,
        solar_mj: float,
        soil_wetness: float,
        yield_lag1: float,
        yield_roll3_mean: float,
        yield_roll3_std: float,
        state_crop_mean: float,
        past_rain_base: float,
        past_temp_base: float,
        area_lag1: float,
        dist_total_area_lag1: float,
        dist_simpson_past: float | None = None,
        dist_net_degree: float | None = None,
        dist_net_eigen: float | None = None,
    ) -> pd.DataFrame:
        crop_group = CROP_GROUP_MAP.get(crop, "Cereal")
        season_months = {"Kharif": 5, "Rabi": 5, "Autumn": 4, "Winter": 4, "Summer": 4, "Whole Year": 12}.get(season, 5)
        diurnal = max(0.0, temp_max - temp_min)
        aridity = rainfall_mm / (temp_mean + 10.0)
        heat_excess = max(0.0, temp_max - 35.0)
        gdd = max(0.0, ((temp_max + temp_min) / 2.0) - 10.0) * season_months * 30.0
        rain_anom = ((rainfall_mm - past_rain_base) / max(past_rain_base, 10.0)) * 100.0
        temp_anom = temp_mean - past_temp_base
        net_def = self.dist_net_lookup.get("__DEFAULT__", {})
        net_rec = self.dist_net_lookup.get(f"{state}|{district}", net_def)
        simpson_val = dist_simpson_past if dist_simpson_past is not None else float(net_def.get("Dist_Simpson_Diversity_Past", 0.55))
        deg_val = dist_net_degree if dist_net_degree is not None else float(net_rec.get("Dist_Net_Degree_Train", 0.0))
        eig_val = dist_net_eigen if dist_net_eigen is not None else float(net_rec.get("Dist_Net_Eigenvector_Train", 0.0))

        row = {
            "State_Name": state,
            "District_Name": district,
            "Season": season,
            "Crop": crop,
            "Crop_Group": crop_group,
            "Yield_Lag1": yield_lag1,
            "Yield_Lag2": yield_roll3_mean,
            "Yield_Lag3": yield_roll3_mean,
            "Yield_Roll3_Mean": yield_roll3_mean,
            "Yield_Roll3_Std": yield_roll3_std,
            "Yield_Momentum": yield_lag1 - yield_roll3_mean,
            "Yield_Trend_Slope": yield_lag1 - yield_roll3_mean,
            "Lag1_Minus_Roll3": yield_lag1 - yield_roll3_mean,
            "State_Crop_Expanding_Mean": state_crop_mean,
            "Area_Lag1": area_lag1,
            "District_Total_Area_Lag1": max(dist_total_area_lag1, area_lag1),
            "Crop_Area_Share_Lag1": np.clip(area_lag1 / max(dist_total_area_lag1, area_lag1, 1.0), 0.0, 1.0),
            "Area_Change_Pct": np.clip((area - area_lag1) / (area_lag1 + 1.0), -2.0, 5.0),
            "Area": area,
            "Log_Area": float(np.log1p(area)),
            "Latitude": lat,
            "Longitude": lon,
            "Years_Since_1997": year - 1997,
            "Seasonal_Rainfall_mm": rainfall_mm,
            "Temp_Mean_C": temp_mean,
            "Temp_Max_C": temp_max,
            "Temp_Min_C": temp_min,
            "Diurnal_Temp_Range_C": diurnal,
            "Relative_Humidity_pct": humidity_pct,
            "Solar_Radiation_MJ": solar_mj,
            "Soil_Wetness_Top": soil_wetness,
            "Aridity_Moisture_Index": aridity,
            "Heat_Stress_Excess_C": heat_excess,
            "GDD_Proxy": gdd,
            "Past_Rain_Baseline": past_rain_base,
            "Past_Temp_Baseline": past_temp_base,
            "Rainfall_Anomaly_Pct": rain_anom,
            "Temp_Anomaly_C": temp_anom,
            "Dist_Simpson_Diversity_Past": simpson_val,
            "Dist_Net_Degree_Train": deg_val,
            "Dist_Net_Eigenvector_Train": eig_val,
        }
        return pd.DataFrame([row])

    def predict(self, df_row: pd.DataFrame, weather_only: bool = False) -> dict:
        crop = str(df_row["Crop"].iloc[0])
        area = float(df_row["Area"].iloc[0])
        scale = float(self.crop_stds.get(crop, 1.0))

        if weather_only:
            sp_cats = ["Season", "Crop", "Crop_Group"]
            X_w = self._to_cat_df(df_row, sp_cats, CLIMATE_GEO_NUM_COLS)
            z_w = float(self.lgb_weather_only.predict(X_w)[0])
            mu = float(self.crop_means.get(crop, 1.5))
            pred = max(0.0, mu + z_w * max(scale, 0.1))
            q90 = self.conformal_q90.get(crop, 1.0) * 1.45
            q80 = self.conformal_q80.get(crop, 0.7) * 1.45
            return {
                "mode": "Zero-Lag Climate-Only Spatial Inference",
                "pred_yield": pred,
                "pred_production_t": pred * area,
                "lo90": max(0.0, pred - q90),
                "hi90": pred + q90,
                "lo80": max(0.0, pred - q80),
                "hi80": pred + q80,
                "model_breakdown": {"LightGBM (Climate-Only)": pred},
                "shap_factors": [],
            }

        anchor = 0.50 * float(df_row["Yield_Lag1"].iloc[0]) + 0.50 * float(df_row["Yield_Roll3_Mean"].iloc[0])
        X_cat = self._to_cat_df(df_row, TREND_CAT_COLS, TREND_NUM_COLS)
        X_cb = df_row[TREND_FEATURES].copy()
        for c in TREND_CAT_COLS:
            X_cb[c] = X_cb[c].astype(str)

        z_cb = float(self.cb_model.predict(X_cb)[0])
        z_lgb = float(self.lgb_model.predict(X_cat)[0])
        z_xgb = float(self.xgb_model.predict(X_cat)[0])

        xn, xc = self.dl_prep.transform(df_row)
        z_ft = float(predict_tabular_dl(self.ft_net, xn, xc)[0])
        z_tg = float(predict_tabular_dl(self.tg_net, xn, xc)[0])

        w_map = {
            "CatBoost (Optuna-Tuned)": z_cb,
            "LightGBM (Optuna-Tuned)": z_lgb,
            "XGBoost 3.x (Optuna-Tuned)": z_xgb,
            "FT-Transformer (PyTorch)": z_ft,
            "TabGatedNet (PyTorch)": z_tg,
        }
        z_meta = sum(self.meta_weights.get(k, 0.2) * val for k, val in w_map.items())
        pred = max(0.0, anchor + z_meta * scale)

        q90 = self.conformal_q90.get(crop, 1.0)
        q80 = self.conformal_q80.get(crop, 0.7)

        sv = self.shap_explainer.shap_values(X_cat)[0]
        # Express SHAP values in t/ha shift relative to anchor!
        shap_pairs = sorted(
            [
                {
                    "feature": f,
                    "value": df_row[f].iloc[0],
                    "shap_log": float(val) * scale,
                    "abs_shap": abs(float(val) * scale),
                }
                for f, val in zip(TREND_FEATURES, sv)
            ],
            key=lambda x: x["abs_shap"],
            reverse=True,
        )

        return {
            "mode": "Full TerraFormer-Stack + Mondrian Conformal",
            "pred_yield": pred,
            "pred_production_t": pred * area,
            "lo90": max(0.0, pred - q90),
            "hi90": pred + q90,
            "lo80": max(0.0, pred - q80),
            "hi80": pred + q80,
            "model_breakdown": {
                "TerraFormer-Stack (Proposed)": pred,
                "CatBoost (Optuna)": max(0.0, anchor + z_cb * scale),
                "LightGBM (Optuna)": max(0.0, anchor + z_lgb * scale),
                "XGBoost 3.x (Optuna)": max(0.0, anchor + z_xgb * scale),
                "FT-Transformer (PyTorch)": max(0.0, anchor + z_ft * scale),
                "TabGatedNet (PyTorch)": max(0.0, anchor + z_tg * scale),
            },
            "shap_factors": shap_pairs,
        }

    def generate_advisory(self, df_row: pd.DataFrame, res: dict, crop_baselines: pd.DataFrame) -> List[dict]:
        advisories = []
        rain_anom = float(df_row["Rainfall_Anomaly_Pct"].iloc[0])
        soil_wet = float(df_row["Soil_Wetness_Top"].iloc[0])
        heat_ex = float(df_row["Heat_Stress_Excess_C"].iloc[0])
        crop = str(df_row["Crop"].iloc[0])
        pred = res["pred_yield"]
        lag1 = float(df_row["Yield_Lag1"].iloc[0])

        cb_row = crop_baselines[crop_baselines["Crop"] == crop]
        if not cb_row.empty:
            mu = float(cb_row["Mean_Yield"].iloc[0])
            sd = max(float(cb_row["Std_Yield"].iloc[0]), 0.1)
            z_score = (pred - mu) / sd
            if z_score >= 0.4:
                advisories.append({
                    "level": "positive",
                    "title": f"High Yield Advantage (Z = +{z_score:.2f})",
                    "detail": f"Projected {crop} yield ({pred:.2f} t/ha) outperforms the national benchmark ({mu:.2f} t/ha) under current season conditions.",
                })
            elif z_score <= -0.4:
                advisories.append({
                    "level": "warning",
                    "title": f"Below-Baseline Productivity Alert (Z = {z_score:.2f})",
                    "detail": f"Projected {crop} yield ({pred:.2f} t/ha) trails historical norms ({mu:.2f} t/ha). Consider stress-tolerant varieties or crop diversification.",
                })

        if soil_wet < 0.45 or rain_anom < -15.0:
            advisories.append({
                "level": "danger",
                "title": "Moisture Deficit & Supplemental Irrigation Priority",
                "detail": f"Surface soil wetness ({soil_wet:.2f}) and rainfall anomaly ({rain_anom:+.1f}%) indicate root-zone moisture deficit. Prioritize micro-irrigation / life-saving irrigation at flowering and grain-filling.",
            })
        elif rain_anom > 30.0 and soil_wet > 0.78:
            advisories.append({
                "level": "warning",
                "title": "Excess Moisture & Drainage Risk",
                "detail": f"Rainfall surplus ({rain_anom:+.1f}%) and high soil wetness ({soil_wet:.2f}) increase waterlogging and foliar disease risk; ensure field drainage.",
            })

        if heat_ex > 2.0:
            advisories.append({
                "level": "danger",
                "title": "Terminal Heat-Stress Mitigation Required",
                "detail": f"Peak temperature exceeds 35 °C threshold by +{heat_ex:.1f} °C. Advance sowing by 10–14 days or deploy heat-tolerant cultivars and mulching.",
            })

        delta_lag = ((pred - lag1) / max(lag1, 0.05)) * 100.0
        if abs(delta_lag) >= 5.0:
            direction = "increase" if delta_lag > 0 else "decline"
            advisories.append({
                "level": "info",
                "title": f"Projected {abs(delta_lag):.1f}% {direction} vs. Prior Season",
                "detail": f"Forecast moves from prior-year {lag1:.2f} t/ha to {pred:.2f} t/ha (90% Conformal CI: {res['lo90']:.2f}–{res['hi90']:.2f} t/ha).",
            })

        if not advisories:
            advisories.append({
                "level": "positive",
                "title": "Stable Agro-Climatic Regime",
                "detail": "Temperature, rainfall, and surface soil moisture lie within favorable operational thresholds for the selected crop.",
            })
        return advisories
