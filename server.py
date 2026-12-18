"""
TerraPulse-XAI — FastAPI Production Backend & Cultiva-Inspired Web Server
-----------------------------------------------------------------------------
Serves the editorial Cultiva-inspired web frontend and real-time REST APIs
backed by trained CatBoost, LightGBM, XGBoost 3.x, PyTorch FT-Transformer,
TabGatedNet, Mondrian Split Conformal Uncertainty, and TreeSHAP.

Run with: uvicorn server:app --host 127.0.0.1 --port 8501
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.inference import ART_DIR, DATA_PATH, GEOJSON_PATH, AgriInferenceEngine

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="TerraPulse-XAI API",
    description="Leakage-Free Geo-Climatic & Network-Aware Crop Yield Intelligence Engine",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    engine: Optional[AgriInferenceEngine] = None
    df_panel: Optional[pd.DataFrame] = None
    temporal_df: Optional[pd.DataFrame] = None
    spatial_df: Optional[pd.DataFrame] = None
    per_crop_df: Optional[pd.DataFrame] = None
    shap_global: Optional[pd.DataFrame] = None
    ft_attn: Optional[pd.DataFrame] = None
    shap_details: Optional[pd.DataFrame] = None
    crop_baselines: Optional[pd.DataFrame] = None
    summary: Optional[dict] = None
    geojson: Optional[dict] = None
    state_districts: Optional[Dict[str, List[str]]] = None


STATE = AppState()


@app.on_event("startup")
def load_resources() -> None:
    STATE.engine = AgriInferenceEngine()
    STATE.df_panel = pd.read_parquet(DATA_PATH)
    STATE.temporal_df = pd.read_csv(ART_DIR / "temporal_benchmark.csv")
    STATE.spatial_df = pd.read_csv(ART_DIR / "spatial_benchmark.csv")
    STATE.per_crop_df = pd.read_csv(ART_DIR / "per_crop_benchmark.csv")
    STATE.shap_global = pd.read_csv(ART_DIR / "shap_global_importance.csv")
    STATE.ft_attn = pd.read_csv(ART_DIR / "ft_attention_importance.csv")
    STATE.shap_details = pd.read_parquet(ART_DIR / "shap_sample_details.parquet")
    # Enrich shap_details with raw anomaly columns from panel for full stress dependence exploration
    anom_cols = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Temp_Anomaly_C", "Rainfall_Anomaly_Pct"]
    STATE.shap_details = STATE.shap_details.merge(
        STATE.df_panel[anom_cols].drop_duplicates(subset=["State_Name", "District_Name", "Crop_Year", "Season", "Crop"]),
        on=["State_Name", "District_Name", "Crop_Year", "Season", "Crop"],
        how="left",
    )
    STATE.summary = json.loads((ART_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
    STATE.geojson = json.loads(Path(GEOJSON_PATH).read_text(encoding="utf-8"))
    STATE.crop_baselines = (
        STATE.df_panel.groupby("Crop", as_index=False)
        .agg(Mean_Yield=("Yield_t_ha", "mean"), Std_Yield=("Yield_t_ha", "std"))
    )
    STATE.state_districts = {
        st: sorted(grp["District_Name"].unique().tolist())
        for st, grp in STATE.df_panel.groupby("State_Name")
    }


class PredictRequest(BaseModel):
    state: str = Field(default="Punjab")
    district: str = Field(default="LUDHIANA")
    crop: str = Field(default="Wheat")
    season: str = Field(default="Rabi")
    area: float = Field(default=1000.0, ge=1.0, le=5_000_000.0)
    year: int = Field(default=2015, ge=1998, le=2030)
    rainfall_mm: float = Field(default=150.0, ge=0.0, le=6000.0)
    temp_max: float = Field(default=29.0, ge=0.0, le=55.0)
    temp_min: float = Field(default=10.0, ge=-10.0, le=45.0)
    humidity_pct: float = Field(default=62.0, ge=5.0, le=100.0)
    soil_wetness: float = Field(default=0.52, ge=0.05, le=1.0)
    weather_only: bool = Field(default=False)


def _get_latest_context(state: str, district: str, crop: str, season: str) -> tuple[pd.Series, pd.DataFrame]:
    df = STATE.df_panel
    dist_df = df[(df["State_Name"] == state) & (df["District_Name"] == district)]
    if dist_df.empty:
        dist_df = df[df["State_Name"] == state]
    if dist_df.empty:
        raise HTTPException(status_code=404, detail=f"Unknown state/district: {state} / {district}")

    sub = dist_df[(dist_df["Crop"] == crop) & (dist_df["Season"] == season)].sort_values("Crop_Year")
    if sub.empty:
        sub = dist_df[dist_df["Crop"] == crop].sort_values("Crop_Year")
    if sub.empty:
        sub = dist_df.sort_values("Crop_Year")
    return sub.iloc[-1], dist_df


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model": "TerraFormer-Stack v3.0", "rows": int(len(STATE.df_panel))}


@app.get("/api/bootstrap")
def bootstrap() -> Dict[str, Any]:
    summary_public = {k: v for k, v in (STATE.summary or {}).items() if k != "district_network_lookup"}
    return {
        "summary": summary_public,
        "states": sorted(STATE.state_districts.keys()),
        "state_districts": STATE.state_districts,
        "crops": sorted(STATE.df_panel["Crop"].unique().tolist()),
        "seasons": sorted(STATE.df_panel["Season"].unique().tolist()),
        "temporal_benchmark": STATE.temporal_df.to_dict(orient="records"),
        "spatial_benchmark": STATE.spatial_df.to_dict(orient="records"),
        "per_crop_benchmark": STATE.per_crop_df.to_dict(orient="records"),
        "shap_global": STATE.shap_global.head(15).to_dict(orient="records"),
        "ft_attention": STATE.ft_attn.head(15).to_dict(orient="records"),
        "crop_baselines": STATE.crop_baselines.to_dict(orient="records"),
    }


@app.get("/api/district-context")
def district_context(
    state: str = Query(...),
    district: str = Query(...),
    crop: Optional[str] = Query(None),
    season: Optional[str] = Query(None),
) -> Dict[str, Any]:
    df = STATE.df_panel
    dist_df = df[(df["State_Name"] == state) & (df["District_Name"] == district)]
    if dist_df.empty:
        dist_df = df[df["State_Name"] == state]
    if dist_df.empty:
        raise HTTPException(status_code=404, detail="Location not found")

    crops_avail = sorted(dist_df["Crop"].unique().tolist())
    sel_crop = crop if (crop in crops_avail) else crops_avail[0]
    crop_df = dist_df[dist_df["Crop"] == sel_crop]
    seasons_avail = sorted(crop_df["Season"].unique().tolist())
    sel_season = season if (season in seasons_avail) else seasons_avail[0]

    latest = crop_df[crop_df["Season"] == sel_season].sort_values("Crop_Year").iloc[-1]
    return {
        "crops_available": crops_avail,
        "seasons_available": seasons_avail,
        "selected_crop": sel_crop,
        "selected_season": sel_season,
        "defaults": {
            "area": round(float(max(10.0, latest["Area"])), 1),
            "rainfall_mm": round(float(latest["Seasonal_Rainfall_mm"]), 1),
            "temp_max": round(float(latest["Temp_Max_C"]), 1),
            "temp_min": round(float(latest["Temp_Min_C"]), 1),
            "humidity_pct": round(float(latest["Relative_Humidity_pct"]), 1),
            "soil_wetness": round(float(latest["Soil_Wetness_Top"]), 2),
            "last_yield": round(float(latest["Yield_t_ha"]), 2),
            "last_year": int(latest["Crop_Year"]),
        },
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    latest, dist_df = _get_latest_context(req.state, req.district, req.crop, req.season)
    temp_mean = (req.temp_max + req.temp_min) / 2.0

    feat_row = STATE.engine.build_feature_row(
        state=req.state,
        district=req.district,
        season=req.season,
        crop=req.crop,
        year=req.year,
        area=req.area,
        lat=float(latest["Latitude"]),
        lon=float(latest["Longitude"]),
        rainfall_mm=req.rainfall_mm,
        temp_mean=temp_mean,
        temp_max=req.temp_max,
        temp_min=req.temp_min,
        humidity_pct=req.humidity_pct,
        solar_mj=float(latest["Solar_Radiation_MJ"]),
        soil_wetness=req.soil_wetness,
        yield_lag1=float(latest["Yield_t_ha"]),
        yield_roll3_mean=float(latest["Yield_Roll3_Mean"]),
        yield_roll3_std=float(latest["Yield_Roll3_Std"]),
        state_crop_mean=float(latest["State_Crop_Expanding_Mean"]),
        past_rain_base=float(latest["Past_Rain_Baseline"]),
        past_temp_base=float(latest["Past_Temp_Baseline"]),
        area_lag1=float(latest["Area"]),
        dist_total_area_lag1=float(latest["District_Total_Area_Lag1"]),
    )
    res = STATE.engine.predict(feat_row, weather_only=req.weather_only)
    advisories = STATE.engine.generate_advisory(feat_row, res, STATE.crop_baselines)

    # Cross-crop relative Z ranking for the same district
    cross_crop = []
    if not req.weather_only:
        cand_crops = sorted(dist_df[dist_df["Crop"] != "Sugarcane"]["Crop"].unique().tolist())
        for cc in cand_crops:
            cc_hist = dist_df[(dist_df["Crop"] == cc) & (dist_df["Season"] == req.season)].sort_values("Crop_Year")
            if cc_hist.empty:
                cc_hist = dist_df[dist_df["Crop"] == cc].sort_values("Crop_Year")
            cc_lat = cc_hist.iloc[-1]
            f_cc = STATE.engine.build_feature_row(
                state=req.state,
                district=req.district,
                season=req.season,
                crop=cc,
                year=req.year,
                area=req.area,
                lat=float(cc_lat["Latitude"]),
                lon=float(cc_lat["Longitude"]),
                rainfall_mm=req.rainfall_mm,
                temp_mean=temp_mean,
                temp_max=req.temp_max,
                temp_min=req.temp_min,
                humidity_pct=req.humidity_pct,
                solar_mj=float(cc_lat["Solar_Radiation_MJ"]),
                soil_wetness=req.soil_wetness,
                yield_lag1=float(cc_lat["Yield_t_ha"]),
                yield_roll3_mean=float(cc_lat["Yield_Roll3_Mean"]),
                yield_roll3_std=float(cc_lat["Yield_Roll3_Std"]),
                state_crop_mean=float(cc_lat["State_Crop_Expanding_Mean"]),
                past_rain_base=float(cc_lat["Past_Rain_Baseline"]),
                past_temp_base=float(cc_lat["Past_Temp_Baseline"]),
                area_lag1=float(cc_lat["Area"]),
                dist_total_area_lag1=float(cc_lat["District_Total_Area_Lag1"]),
            )
            r_cc = STATE.engine.predict(f_cc, weather_only=False)
            cb_row = STATE.crop_baselines[STATE.crop_baselines["Crop"] == cc].iloc[0]
            z_cc = (r_cc["pred_yield"] - float(cb_row["Mean_Yield"])) / max(float(cb_row["Std_Yield"]), 0.1)
            cross_crop.append(
                {
                    "crop": cc,
                    "predicted_t_ha": round(float(r_cc["pred_yield"]), 2),
                    "ci_90": f"{r_cc['lo90']:.2f} – {r_cc['hi90']:.2f}",
                    "national_mean_t_ha": round(float(cb_row["Mean_Yield"]), 2),
                    "relative_z": round(float(z_cc), 2),
                }
            )
        cross_crop.sort(key=lambda x: x["relative_z"], reverse=True)

    return {
        "mode": res["mode"],
        "prior_yield": round(float(latest["Yield_t_ha"]), 2),
        "pred_yield": round(float(res["pred_yield"]), 3),
        "pred_production_t": round(float(res["pred_production_t"]), 1),
        "lo90": round(float(res["lo90"]), 2),
        "hi90": round(float(res["hi90"]), 2),
        "lo80": round(float(res["lo80"]), 2),
        "hi80": round(float(res["hi80"]), 2),
        "model_breakdown": {k: round(float(v), 3) for k, v in res["model_breakdown"].items()},
        "shap_factors": [
            {
                "feature": sf["feature"],
                "value": sf["value"] if isinstance(sf["value"], str) else round(float(sf["value"]), 3),
                "shap_t_ha": round(float(sf["shap_log"]), 4),
            }
            for sf in res["shap_factors"][:10]
        ],
        "advisories": advisories,
        "cross_crop": cross_crop,
    }


@app.get("/api/geo-explorer")
def geo_explorer(
    crop: str = Query("Rice"),
    season: str = Query("All Seasons"),
    year_min: int = Query(2010),
    year_max: int = Query(2015),
    metric: str = Query("Mean Yield (t/ha)"),
) -> Dict[str, Any]:
    sub = STATE.df_panel[
        (STATE.df_panel["Crop_Year"] >= year_min) & (STATE.df_panel["Crop_Year"] <= year_max)
    ].copy()
    if crop != "All Crops":
        sub = sub[sub["Crop"] == crop]
    if season != "All Seasons":
        sub = sub[sub["Season"] == season]

    col_map = {
        "Mean Yield (t/ha)": "Yield_t_ha",
        "Seasonal Rainfall (mm)": "Seasonal_Rainfall_mm",
        "Surface Soil Wetness": "Soil_Wetness_Top",
        "Peak Max Temp (°C)": "Temp_Max_C",
    }
    mcol = col_map.get(metric, "Yield_t_ha")

    geo_alias = {
        "Andaman and Nicobar Islands": "Andaman & Nicobar Island",
        "Arunachal Pradesh": "Arunanchal Pradesh",
        "Dadra and Nagar Haveli": "Dadra and Nagar Haveli",
        "Jammu and Kashmir": "Jammu & Kashmir",
    }
    sub["Geo_State"] = sub["State_Name"].map(lambda s: geo_alias.get(s, s))

    state_agg = (
        sub.groupby("Geo_State", as_index=False)
        .agg(
            value=(mcol, "mean"),
            records=("Yield_t_ha", "count"),
            total_area=("Area", "sum"),
            mean_rain=("Seasonal_Rainfall_mm", "mean"),
        )
    )
    dist_agg = (
        sub.groupby(["State_Name", "District_Name"], as_index=False)
        .agg(
            lat=("Latitude", "first"),
            lon=("Longitude", "first"),
            value=(mcol, "mean"),
            area=("Area", "mean"),
            rainfall=("Seasonal_Rainfall_mm", "mean"),
        )
    )
    yr_agg = (
        sub.groupby("Crop_Year", as_index=False)
        .agg(
            mean_yield=("Yield_t_ha", "mean"),
            mean_rain=("Seasonal_Rainfall_mm", "mean"),
            mean_temp=("Temp_Mean_C", "mean"),
        )
        .sort_values("Crop_Year")
    )

    return {
        "geojson": STATE.geojson,
        "states": state_agg.round(3).to_dict(orient="records"),
        "districts": dist_agg.round(3).to_dict(orient="records"),
        "timeline": yr_agg.round(3).to_dict(orient="records"),
    }


@app.get("/api/shap-dependence")
def shap_dependence(feature: str = Query("Temp_Anomaly_C")) -> Dict[str, Any]:
    col = f"SHAP_{feature}"
    if col not in STATE.shap_details.columns or feature not in STATE.shap_details.columns:
        # Fallback if a feature wasn't in shap_details directly
        df_sub = STATE.shap_details.head(600)
        return {"points": []}
    pts = STATE.shap_details[
        ["State_Name", "District_Name", "Crop", "Crop_Group", "Crop_Year", "Yield_t_ha", feature, col]
    ].sample(n=min(1200, len(STATE.shap_details)), random_state=42)
    return {
        "feature": feature,
        "points": pts.rename(columns={feature: "x", col: "shap_y"}).round(4).to_dict(orient="records"),
    }


FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
(FRONTEND_DIR / "assets").mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))
