"""
Build Self-Contained Netlify Deployment Bundle for AgriPulse-XAI 360
--------------------------------------------------------------------
Exports:
  1. netlify_dist/          Static Cultiva-inspired web assets & images
  2. netlify/data/          Compact model weights, tree structures, conformal quantiles,
                            8,342 latest district contexts, geo panel & SHAP dependence data
  3. netlify.toml           Netlify static + serverless routing configuration
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor, Pool

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_pipeline import CROP_GROUP_MAP
from src.inference import ART_DIR, DATA_PATH, GEOJSON_PATH
from src.models.shinyclimensa_baseline import add_causal_diversity_and_network
from src.models.train_benchmark import CLIMATE_GEO_NUM_COLS, TREND_CAT_COLS, TREND_FEATURES, TREND_NUM_COLS

NETLIFY_DIST = ROOT_DIR / "netlify_dist"
NETLIFY_DATA = ROOT_DIR / "netlify" / "data"
NETLIFY_FUNCS = ROOT_DIR / "netlify" / "functions"
FRONTEND_DIR = ROOT_DIR / "frontend"


def _prune_lgb_node(node: Dict[str, Any]) -> Dict[str, Any]:
    if "leaf_value" in node:
        return {
            "v": float(node["leaf_value"]),
            "c": float(node.get("leaf_count", 1)),
        }
    out: Dict[str, Any] = {
        "f": int(node["split_feature"]),
        "dt": node["decision_type"],
        "t": node["threshold"] if isinstance(node["threshold"], str) else float(node["threshold"]),
        "dl": bool(node.get("default_left", True)),
        "c": float(node.get("internal_count", 1)),
        "iv": float(node.get("internal_value", 0.0)),
        "l": _prune_lgb_node(node["left_child"]),
        "r": _prune_lgb_node(node["right_child"]),
    }
    return out


def _export_lightgbm(joblib_path: Path, expected_val: float | None = None) -> Dict[str, Any]:
    model = joblib.load(joblib_path)
    dump = model.booster_.dump_model()
    trees = [_prune_lgb_node(tr["tree_structure"]) for tr in dump["tree_info"]]
    out = {
        "trees": trees,
        "pandas_categorical": dump.get("pandas_categorical", []),
        "feature_names": dump.get("feature_names", []),
        "average_output": bool(dump.get("average_output", False)),
    }
    if expected_val is not None:
        out["expected_value"] = float(expected_val)
    return out


def _export_xgboost(xgb_json_path: Path) -> Dict[str, Any]:
    raw = json.loads(xgb_json_path.read_text(encoding="utf-8"))
    learner = raw["learner"]
    base_score_raw = learner["learner_model_param"]["base_score"]
    if isinstance(base_score_raw, str) and base_score_raw.startswith("["):
        base_score = float(json.loads(base_score_raw)[0])
    elif isinstance(base_score_raw, list):
        base_score = float(base_score_raw[0])
    else:
        base_score = float(base_score_raw)

    raw_trees = learner["gradient_booster"]["model"]["trees"]
    best_iter_attr = learner.get("attributes", {}).get("best_iteration")
    n_active = min(len(raw_trees), int(best_iter_attr) + 1) if best_iter_attr is not None else len(raw_trees)

    trees = []
    for tr in raw_trees[:n_active]:
        trees.append(
            {
                "bw": [float(x) for x in tr["base_weights"]],
                "lc": [int(x) for x in tr["left_children"]],
                "rc": [int(x) for x in tr["right_children"]],
                "si": [int(x) for x in tr["split_indices"]],
                "sc": [float(x) for x in tr["split_conditions"]],
                "st": [int(x) for x in tr["split_type"]],
                "dl": [int(x) for x in tr["default_left"]],
                "cats": [int(x) for x in tr.get("categories", [])],
                "cn": [int(x) for x in tr.get("categories_nodes", [])],
                "cs": [int(x) for x in tr.get("categories_segments", [])],
                "cz": [int(x) for x in tr.get("categories_sizes", [])],
            }
        )
    return {"base_score": base_score, "trees": trees}


def _export_catboost(cbm_path: Path, df_panel: pd.DataFrame) -> Dict[str, Any]:
    df_tmp = df_panel.copy()
    df_tmp["Lag1_Minus_Roll3"] = df_tmp["Yield_Lag1"] - df_tmp["Yield_Roll3_Mean"]
    df_tmp, _, _ = add_causal_diversity_and_network(df_tmp, df_tmp["Crop_Year"] <= 2010)
    X_cb = df_tmp[TREND_FEATURES].copy()
    for c in TREND_CAT_COLS:
        X_cb[c] = X_cb[c].astype(str)
    pool = Pool(X_cb, cat_features=TREND_CAT_COLS)

    cb = CatBoostRegressor()
    cb.load_model(str(cbm_path))

    with tempfile.TemporaryDirectory() as td:
        py_path = Path(td) / "cb_export.py"
        cb.save_model(str(py_path), format="python", pool=pool)
        spec = importlib.util.spec_from_file_location("cb_export", str(py_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore

    m = mod.catboost_model
    mc = m.model_ctrs
    compressed_ctrs = []
    for comp in mc.compressed_model_ctrs:
        proj = comp.projection
        mctrs = [
            {
                "base_hash": str(c.base_hash),
                "base_ctr_type": str(c.base_ctr_type),
                "target_border_idx": int(c.target_border_idx),
                "prior_num": float(c.prior_num),
                "prior_denom": float(c.prior_denom),
                "shift": float(c.shift),
                "scale": float(c.scale),
            }
            for c in comp.model_ctrs
        ]
        compressed_ctrs.append(
            {
                "tci": [int(x) for x in proj.transposed_cat_feature_indexes],
                "bi": [
                    {"bi": int(b.bin_index), "eq": bool(b.check_value_equal), "v": int(b.value)}
                    for b in proj.binarized_indexes
                ],
                "model_ctrs": mctrs,
            }
        )

    learn_ctrs = {}
    for k, tbl in mc.ctr_data.learn_ctrs.items():
        learn_ctrs[str(k)] = {
            "ihv": {str(h): int(idx) for h, idx in tbl.index_hash_viewer.items()},
            "tcc": int(tbl.target_classes_count),
            "cd": int(tbl.counter_denominator),
            "cmh": [[float(x.sum), float(x.count)] for x in tbl.ctr_mean_history],
            "ct": [int(x) for x in tbl.ctr_total],
        }

    return {
        "float_features_index": [int(x) for x in m.float_features_index],
        "float_feature_count": int(m.float_feature_count),
        "cat_feature_count": int(m.cat_feature_count),
        "binary_feature_count": int(m.binary_feature_count),
        "tree_count": int(m.tree_count),
        "scale": float(m.scale),
        "biases": [float(x) for x in m.biases],
        "dimension": int(m.dimension),
        "float_feature_borders": [[float(b) for b in row] for row in m.float_feature_borders],
        "tree_depth": [int(x) for x in m.tree_depth],
        "tree_split_border": [int(x) for x in m.tree_split_border],
        "tree_split_feature_index": [int(x) for x in m.tree_split_feature_index],
        "tree_split_xor_mask": [int(x) for x in m.tree_split_xor_mask],
        "cat_features_index": [int(x) for x in m.cat_features_index],
        "one_hot_cat_feature_index": [int(x) for x in m.one_hot_cat_feature_index],
        "one_hot_hash_values": [[int(v) for v in row] for row in m.one_hot_hash_values],
        "ctr_feature_borders": [[float(b) for b in row] for row in m.ctr_feature_borders],
        "leaf_values": [float(v[0]) for v in m.leaf_values],
        "cat_features_hashes": {str(k): int(v) for k, v in mod.cat_features_hashes.items()},
        "used_model_ctrs_count": int(mc.used_model_ctrs_count),
        "compressed_model_ctrs": compressed_ctrs,
        "learn_ctrs": learn_ctrs,
    }


def _tensor_to_list(t: torch.Tensor) -> Any:
    return np.round(t.detach().cpu().numpy().astype(np.float64), 7).tolist()


def _export_dl_models() -> Dict[str, Any]:
    prep = joblib.load(ART_DIR / "dl_preprocessor.joblib")
    ft_ckpt = torch.load(ART_DIR / "ft_transformer.pt", map_location="cpu", weights_only=False)
    tg_ckpt = torch.load(ART_DIR / "tab_gated_net.pt", map_location="cpu", weights_only=False)

    ft_sd = {k: _tensor_to_list(v) for k, v in ft_ckpt["state_dict"].items()}
    tg_sd = {k: _tensor_to_list(v) for k, v in tg_ckpt["state_dict"].items()}

    return {
        "prep": {
            "num_cols": list(prep.num_cols),
            "cat_cols": list(prep.cat_cols),
            "num_medians": {k: float(v) for k, v in prep.num_medians.items()},
            "center": [float(x) for x in prep.scaler.center_],
            "scale": [float(x) for x in prep.scaler.scale_],
            "cat_maps": {k: {str(ck): int(cv) for ck, cv in vm.items()} for k, vm in prep.cat_maps.items()},
        },
        "ft": {
            "n_num": int(ft_ckpt["n_num"]),
            "d_token": int(ft_ckpt.get("d_token", 24)),
            "n_layers": int(ft_ckpt.get("n_layers", 2)),
            "n_heads": int(ft_ckpt.get("n_heads", 4)),
            "weights": ft_sd,
        },
        "tg": {
            "n_num": int(tg_ckpt["n_num"]),
            "n_steps": int(tg_ckpt.get("n_steps", 3)),
            "weights": tg_sd,
        },
    }


def _export_bootstrap_and_contexts(df_panel: pd.DataFrame, summary: dict) -> tuple[dict, dict, dict, dict]:
    temporal_df = pd.read_csv(ART_DIR / "temporal_benchmark.csv")
    spatial_df = pd.read_csv(ART_DIR / "spatial_benchmark.csv")
    per_crop_df = pd.read_csv(ART_DIR / "per_crop_benchmark.csv")
    shap_global = pd.read_csv(ART_DIR / "shap_global_importance.csv")
    ft_attn = pd.read_csv(ART_DIR / "ft_attention_importance.csv")
    crop_baselines = df_panel.groupby("Crop", as_index=False).agg(
        Mean_Yield=("Yield_t_ha", "mean"), Std_Yield=("Yield_t_ha", "std")
    )
    state_districts = {
        st: sorted(grp["District_Name"].unique().tolist())
        for st, grp in df_panel.groupby("State_Name")
    }
    summary_clean = {k: v for k, v in summary.items() if k != "district_network_lookup"}
    bootstrap = {
        "summary": summary_clean,
        "states": sorted(state_districts.keys()),
        "state_districts": state_districts,
        "crops": sorted(df_panel["Crop"].unique().tolist()),
        "seasons": sorted(df_panel["Season"].unique().tolist()),
        "temporal_benchmark": temporal_df.to_dict(orient="records"),
        "spatial_benchmark": spatial_df.to_dict(orient="records"),
        "per_crop_benchmark": per_crop_df.to_dict(orient="records"),
        "shap_global": shap_global.head(15).to_dict(orient="records"),
        "ft_attention": ft_attn.head(15).to_dict(orient="records"),
        "crop_baselines": crop_baselines.to_dict(orient="records"),
    }

    # Latest context rows per State_Name|District_Name -> Crop -> Season
    ctx_cols = [
        "State_Name",
        "District_Name",
        "Crop",
        "Season",
        "Crop_Year",
        "Area",
        "Seasonal_Rainfall_mm",
        "Temp_Max_C",
        "Temp_Min_C",
        "Relative_Humidity_pct",
        "Solar_Radiation_MJ",
        "Soil_Wetness_Top",
        "Yield_t_ha",
        "Latitude",
        "Longitude",
        "Yield_Roll3_Mean",
        "Yield_Roll3_Std",
        "State_Crop_Expanding_Mean",
        "Past_Rain_Baseline",
        "Past_Temp_Baseline",
        "District_Total_Area_Lag1",
    ]
    latest_rows = (
        df_panel.sort_values("Crop_Year")
        .groupby(["State_Name", "District_Name", "Crop", "Season"], as_index=False)
        .last()[ctx_cols]
    )
    by_dist: Dict[str, List[dict]] = {}
    for rec in latest_rows.to_dict(orient="records"):
        key = f"{rec['State_Name']}|{rec['District_Name']}"
        row_obj = {
            "Crop": rec["Crop"],
            "Season": rec["Season"],
            "Crop_Year": int(rec["Crop_Year"]),
            "Area": round(float(rec["Area"]), 2),
            "Seasonal_Rainfall_mm": round(float(rec["Seasonal_Rainfall_mm"]), 2),
            "Temp_Max_C": round(float(rec["Temp_Max_C"]), 2),
            "Temp_Min_C": round(float(rec["Temp_Min_C"]), 2),
            "Relative_Humidity_pct": round(float(rec["Relative_Humidity_pct"]), 2),
            "Solar_Radiation_MJ": round(float(rec["Solar_Radiation_MJ"]), 3),
            "Soil_Wetness_Top": round(float(rec["Soil_Wetness_Top"]), 4),
            "Yield_t_ha": round(float(rec["Yield_t_ha"]), 5),
            "Latitude": round(float(rec["Latitude"]), 5),
            "Longitude": round(float(rec["Longitude"]), 5),
            "Yield_Roll3_Mean": round(float(rec["Yield_Roll3_Mean"]), 5),
            "Yield_Roll3_Std": round(float(rec["Yield_Roll3_Std"]), 5),
            "State_Crop_Expanding_Mean": round(float(rec["State_Crop_Expanding_Mean"]), 5),
            "Past_Rain_Baseline": round(float(rec["Past_Rain_Baseline"]), 3),
            "Past_Temp_Baseline": round(float(rec["Past_Temp_Baseline"]), 3),
            "District_Total_Area_Lag1": round(float(rec["District_Total_Area_Lag1"]), 2),
        }
        by_dist.setdefault(key, []).append(row_obj)

    # Sort each district's records chronologically so JS can take latest directly
    for key in by_dist:
        by_dist[key].sort(key=lambda r: r["Crop_Year"])

    # Geo-panel compact columnar representation
    geo_alias = {
        "Andaman and Nicobar Islands": "Andaman & Nicobar Island",
        "Arunachal Pradesh": "Arunanchal Pradesh",
        "Dadra and Nagar Haveli": "Dadra and Nagar Haveli",
        "Jammu and Kashmir": "Jammu & Kashmir",
    }
    geojson = json.loads(Path(GEOJSON_PATH).read_text(encoding="utf-8"))
    states_u = sorted(df_panel["State_Name"].unique().tolist())
    geo_states_u = sorted(df_panel["State_Name"].map(lambda s: geo_alias.get(s, s)).unique().tolist())
    dists_u = sorted(df_panel[["State_Name", "District_Name"]].drop_duplicates().itertuples(index=False, name=None))
    crops_u = sorted(df_panel["Crop"].unique().tolist())
    seasons_u = sorted(df_panel["Season"].unique().tolist())

    st_idx = {s: i for i, s in enumerate(states_u)}
    gs_idx = {s: i for i, s in enumerate(geo_states_u)}
    dt_idx = {pair: i for i, pair in enumerate(dists_u)}
    cr_idx = {c: i for i, c in enumerate(crops_u)}
    ss_idx = {s: i for i, s in enumerate(seasons_u)}

    dist_coords_first = (
        df_panel.groupby(["State_Name", "District_Name"], as_index=False)
        .agg(lat=("Latitude", "first"), lon=("Longitude", "first"))
        .set_index(["State_Name", "District_Name"])
    )
    dist_meta = [
        [
            st_idx[st],
            dt_name,
            round(float(dist_coords_first.loc[(st, dt_name), "lat"]), 4),
            round(float(dist_coords_first.loc[(st, dt_name), "lon"]), 4),
        ]
        for (st, dt_name) in dists_u
    ]

    geo_compact = {
        "geojson": geojson,
        "states": states_u,
        "geo_states": geo_states_u,
        "districts": dist_meta,  # [state_idx, district_name, lat, lon]
        "crops": crops_u,
        "seasons": seasons_u,
        "st": [st_idx[s] for s in df_panel["State_Name"]],
        "gs": [gs_idx[geo_alias.get(s, s)] for s in df_panel["State_Name"]],
        "dt": [dt_idx[(st, dt)] for st, dt in zip(df_panel["State_Name"], df_panel["District_Name"])],
        "cr": [cr_idx[c] for c in df_panel["Crop"]],
        "ss": [ss_idx[s] for s in df_panel["Season"]],
        "yr": [int(y) for y in df_panel["Crop_Year"]],
        "y": [round(float(v), 3) for v in df_panel["Yield_t_ha"]],
        "rn": [round(float(v), 1) for v in df_panel["Seasonal_Rainfall_mm"]],
        "wt": [round(float(v), 3) for v in df_panel["Soil_Wetness_Top"]],
        "tx": [round(float(v), 2) for v in df_panel["Temp_Max_C"]],
        "tm": [round(float(v), 2) for v in df_panel["Temp_Mean_C"]],
        "ar": [round(float(v), 1) for v in df_panel["Area"]],
    }

    # SHAP dependence exact 1,200-sample projections
    shap_details = pd.read_parquet(ART_DIR / "shap_sample_details.parquet")
    anom_cols = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Temp_Anomaly_C", "Rainfall_Anomaly_Pct"]
    shap_details = shap_details.merge(
        df_panel[anom_cols].drop_duplicates(subset=["State_Name", "District_Name", "Crop_Year", "Season", "Crop"]),
        on=["State_Name", "District_Name", "Crop_Year", "Season", "Crop"],
        how="left",
    )
    shap_dep = {}
    for feat in ["Temp_Anomaly_C", "Rainfall_Anomaly_Pct", "Yield_Lag1", "Seasonal_Rainfall_mm"]:
        col = f"SHAP_{feat}"
        pts = shap_details[
            ["State_Name", "District_Name", "Crop", "Crop_Group", "Crop_Year", "Yield_t_ha", feat, col]
        ].sample(n=min(1200, len(shap_details)), random_state=42)
        shap_dep[feat] = pts.rename(columns={feat: "x", col: "shap_y"}).round(4).to_dict(orient="records")

    return bootstrap, by_dist, geo_compact, shap_dep


def build() -> None:
    print("Building TerraPulse-XAI Netlify deployment bundle...")
    NETLIFY_DIST.mkdir(parents=True, exist_ok=True)
    (NETLIFY_DIST / "static").mkdir(parents=True, exist_ok=True)
    (NETLIFY_DIST / "assets" / "images").mkdir(parents=True, exist_ok=True)
    NETLIFY_DATA.mkdir(parents=True, exist_ok=True)
    NETLIFY_FUNCS.mkdir(parents=True, exist_ok=True)

    # 1. Copy static site files preserving /static/* and /assets/* URL paths
    shutil.copy2(FRONTEND_DIR / "index.html", NETLIFY_DIST / "index.html")
    shutil.copy2(FRONTEND_DIR / "styles.css", NETLIFY_DIST / "static" / "styles.css")
    shutil.copy2(FRONTEND_DIR / "app.js", NETLIFY_DIST / "static" / "app.js")
    for img_path in (FRONTEND_DIR / "assets" / "images").glob("*"):
        if img_path.is_file():
            shutil.copy2(img_path, NETLIFY_DIST / "assets" / "images" / img_path.name)

    # 2. Load source dataset + artifacts
    df_panel = pd.read_parquet(DATA_PATH)
    summary = json.loads((ART_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
    exp = joblib.load(ART_DIR / "lgb_shap_explainer.joblib")

    bootstrap, contexts, geo_compact, shap_dep = _export_bootstrap_and_contexts(df_panel, summary)
    (NETLIFY_DATA / "bootstrap.json").write_text(json.dumps(bootstrap, separators=(",", ":")), encoding="utf-8")
    (NETLIFY_DATA / "contexts.json").write_text(json.dumps(contexts, separators=(",", ":")), encoding="utf-8")
    (NETLIFY_DATA / "geo_compact.json").write_text(json.dumps(geo_compact, separators=(",", ":")), encoding="utf-8")
    (NETLIFY_DATA / "shap_dependence.json").write_text(json.dumps(shap_dep, separators=(",", ":")), encoding="utf-8")

    models_gbdt = {
        "schema": {
            "trend_features": TREND_FEATURES,
            "trend_cat_cols": TREND_CAT_COLS,
            "trend_num_cols": TREND_NUM_COLS,
            "climate_geo_num_cols": CLIMATE_GEO_NUM_COLS,
            "spatial_cat_cols": ["Season", "Crop", "Crop_Group"],
            "crop_group_map": CROP_GROUP_MAP,
        },
        "summary": {
            "cat_categories": summary["cat_categories"],
            "conformal": summary["conformal"],
            "crop_means_train": summary["crop_means_train"],
            "crop_stds_train": summary["crop_stds_train"],
            "meta_weights": summary["meta_weights"],
            "district_network_lookup": summary.get("district_network_lookup", {}),
        },
        "crop_baselines": bootstrap["crop_baselines"],
        "lightgbm": _export_lightgbm(ART_DIR / "lightgbm_model.joblib", float(np.asarray(exp.expected_value).ravel()[0])),
        "lightgbm_weather_only": _export_lightgbm(ART_DIR / "lightgbm_weather_only.joblib"),
        "xgboost": _export_xgboost(ART_DIR / "xgboost_model.json"),
        "catboost": _export_catboost(ART_DIR / "catboost_model.cbm", df_panel),
    }
    (NETLIFY_DATA / "models_gbdt.json").write_text(json.dumps(models_gbdt, separators=(",", ":")), encoding="utf-8")

    models_dl = _export_dl_models()
    (NETLIFY_DATA / "models_dl.json").write_text(json.dumps(models_dl, separators=(",", ":")), encoding="utf-8")

    print("Export complete! Bundle sizes:")
    for p in sorted(NETLIFY_DATA.glob("*.json")):
        print(f"  {p.name:24s} {p.stat().st_size / 1e6:.3f} MB")


if __name__ == "__main__":
    build()
