"""
Automated Verification Suite for Data Invariants, Anti-Leakage Guarantees,
and Multi-Model Inference Artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "agri_yield_panel.parquet"
ART_DIR = ROOT_DIR / "artifacts"


def test_dataset_scale_and_cleanliness() -> None:
    df = pd.read_parquet(DATA_PATH)
    assert 50_000 <= len(df) <= 100_000, f"Dataset size {len(df)} outside 50k-100k range"
    assert df.isna().sum().sum() == 0, "Processed panel must have zero missing values"
    assert (df["Yield_t_ha"] > 0).all(), "Yield must be strictly positive"
    assert (df["Area"] >= 1.0).all(), "Area must be >= 1.0 ha"
    assert "Coconut" not in df["Crop"].unique(), "Coconut unit-mismatch must be excluded"


def test_past_only_lag_invariants() -> None:
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["State_Name", "District_Name", "Season", "Crop", "Crop_Year"])
    # Check that Yield_Lag1 matches strictly prior observed yield when consecutive years exist
    grp = df.groupby(["State_Name", "District_Name", "Season", "Crop"], sort=False)
    prev_y = grp["Yield_t_ha"].shift(1)
    prev_yr = grp["Crop_Year"].shift(1)
    consec = (df["Crop_Year"] - prev_yr) == 1
    diff = (df.loc[consec, "Yield_Lag1"] - prev_y.loc[consec]).abs().max()
    assert diff < 1e-6, f"Lag1 mismatch detected: max diff = {diff}"


def test_artifacts_and_conformal_coverage() -> None:
    summary = json.loads((ART_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
    assert summary["conformal"]["picp_90_pct"] >= 88.0, "Conformal 90% coverage drifted too low"
    temporal_df = pd.read_csv(ART_DIR / "temporal_benchmark.csv")
    assert "TerraFormer-Stack (Proposed)" in temporal_df["Model"].values
    assert "Random Forest (Shinyclimensa 2026 GitHub)" in temporal_df["Model"].values
    assert "Old Paper" not in " ".join(temporal_df["Model"].astype(str).tolist())
    assert (ART_DIR / "catboost_model.cbm").exists()
    assert (ART_DIR / "ft_transformer.pt").exists()
    assert (ART_DIR / "tab_gated_net.pt").exists()


def test_live_inference_and_zero_lag_mode() -> None:
    import sys
    sys.path.insert(0, str(ROOT_DIR))
    from src.inference import AgriInferenceEngine

    df = pd.read_parquet(DATA_PATH)
    row = df.iloc[-1]
    eng = AgriInferenceEngine()
    feat = eng.build_feature_row(
        state=str(row["State_Name"]),
        district=str(row["District_Name"]),
        season=str(row["Season"]),
        crop=str(row["Crop"]),
        year=int(row["Crop_Year"]),
        area=float(row["Area"]),
        lat=float(row["Latitude"]),
        lon=float(row["Longitude"]),
        rainfall_mm=float(row["Seasonal_Rainfall_mm"]),
        temp_mean=float(row["Temp_Mean_C"]),
        temp_max=float(row["Temp_Max_C"]),
        temp_min=float(row["Temp_Min_C"]),
        humidity_pct=float(row["Relative_Humidity_pct"]),
        solar_mj=float(row["Solar_Radiation_MJ"]),
        soil_wetness=float(row["Soil_Wetness_Top"]),
        yield_lag1=float(row["Yield_Lag1"]),
        yield_roll3_mean=float(row["Yield_Roll3_Mean"]),
        yield_roll3_std=float(row["Yield_Roll3_Std"]),
        state_crop_mean=float(row["State_Crop_Expanding_Mean"]),
        past_rain_base=float(row["Past_Rain_Baseline"]),
        past_temp_base=float(row["Past_Temp_Baseline"]),
        area_lag1=float(row["Area_Lag1"]),
        dist_total_area_lag1=float(row["District_Total_Area_Lag1"]),
    )
    res_full = eng.predict(feat, weather_only=False)
    assert res_full["pred_yield"] >= 0.0
    assert res_full["lo90"] <= res_full["pred_yield"] <= res_full["hi90"]
    assert len(res_full["shap_factors"]) > 0

    res_weather = eng.predict(feat, weather_only=True)
    assert res_weather["pred_yield"] >= 0.0
    assert res_weather["lo90"] <= res_weather["pred_yield"] <= res_weather["hi90"]


def test_fastapi_endpoints_and_assets() -> None:
    import sys
    from fastapi.testclient import TestClient

    sys.path.insert(0, str(ROOT_DIR))
    from server import app

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/assets/images/hero_tractor_farm.jpg").status_code == 200
        assert client.get("/api/health").status_code == 200
        boot = client.get("/api/bootstrap")
        assert boot.status_code == 200
        assert len(boot.json()["temporal_benchmark"]) >= 14
        pred = client.post(
            "/api/predict",
            json={
                "state": "Punjab",
                "district": "LUDHIANA",
                "crop": "Wheat",
                "season": "Rabi",
                "area": 1000.0,
                "year": 2015,
                "rainfall_mm": 120.0,
                "temp_max": 28.0,
                "temp_min": 10.0,
                "humidity_pct": 60.0,
                "soil_wetness": 0.50,
                "weather_only": False,
            },
        )
        assert pred.status_code == 200
        pjson = pred.json()
        assert pjson["pred_yield"] > 0.0
        assert pjson["lo90"] <= pjson["pred_yield"] <= pjson["hi90"]
        assert client.get("/api/geo-explorer?crop=Rice").status_code == 200
        dep = client.get("/api/shap-dependence?feature=Temp_Anomaly_C")
        assert dep.status_code == 200
        assert len(dep.json()["points"]) > 100
        dep_rain = client.get("/api/shap-dependence?feature=Rainfall_Anomaly_Pct")
        assert dep_rain.status_code == 200
        assert len(dep_rain.json()["points"]) > 100


