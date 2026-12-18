"""
Faithful Implementation, Leakage Audit & Causal Network Upgrade of:
  C. Shinyclimensa & A. Parthiban (2026),
  "Network-enhanced machine learning framework for multi crop yield prediction:
   a comprehensive analysis of Indian agricultural data,"
  Frontiers in Agronomy, Vol. 8, DOI: 10.3389/fagro.2026.1767878
  Official GitHub: https://github.com/shinyclimensac29/Network-Enhanced-Machine-Learning-Framework-for-Multi-Crop-Yield-Prediction-on-ICRISAT-Dataset
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler


NETWORK_CENTRALITY_COLS = [
    "Dist_Net_Degree_Train",
    "Dist_Net_Strength_Train",
    "Dist_Net_Closeness_Train",
    "Dist_Net_Betweenness_Train",
    "Dist_Net_Eigenvector_Train",
    "Dist_Net_Clustering_Train",
]


def compute_train_similarity_network(
    df_train: pd.DataFrame,
    threshold: float = 0.80,
    max_edges_per_node: int = 15,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]], dict]:
    """
    Construct the cosine-similarity district yield network (threshold >= 0.80, top-k = 15)
    using ONLY training-window observations to prevent future yield leakage across splits.
    Computes the 6 NetworkX centrality features matching Shinyclimensa & Parthiban (2026).
    """
    work = df_train.copy()
    work["Dist_Key"] = work["State_Name"].astype(str) + "|" + work["District_Name"].astype(str)
    prof = (
        work.groupby(["Dist_Key", "Crop"])["Yield_t_ha"]
        .mean()
        .unstack(fill_value=0.0)
        .fillna(0.0)
    )
    dist_keys = prof.index.tolist()
    if not dist_keys:
        empty_df = pd.DataFrame(columns=["Dist_Key"] + NETWORK_CENTRALITY_COLS)
        return empty_df, {}, {"nodes": 0, "edges": 0, "density": 0.0}

    arr = prof.values.astype(np.float64)
    norms = np.linalg.norm(arr, axis=1)
    norms_safe = np.where(norms == 0.0, 1.0, norms)
    arr_norm = arr / norms_safe[:, None]
    sim = arr_norm @ arr_norm.T

    G = nx.Graph()
    for dk in dist_keys:
        G.add_node(dk)

    n = len(dist_keys)
    node_edges: Dict[str, list] = {dk: [] for dk in dist_keys}
    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim[i, j])
            if w >= threshold:
                d1, d2 = dist_keys[i], dist_keys[j]
                node_edges[d1].append((d2, w))
                node_edges[d2].append((d1, w))

    for dk in dist_keys:
        top_edges = sorted(node_edges[dk], key=lambda x: x[1], reverse=True)[:max_edges_per_node]
        for nbr, w in top_edges:
            if not G.has_edge(dk, nbr):
                G.add_edge(dk, nbr, weight=w)

    deg = dict(G.degree())
    strength = {u: float(sum(d["weight"] for _, _, d in G.edges(u, data=True))) for u in G.nodes}

    if nx.is_connected(G):
        closeness = nx.closeness_centrality(G)
        betweenness = nx.betweenness_centrality(G, normalized=True)
    else:
        closeness = {}
        betweenness = {}
        for comp in nx.connected_components(G):
            sub_g = G.subgraph(comp)
            closeness.update(nx.closeness_centrality(sub_g))
            betweenness.update(nx.betweenness_centrality(sub_g, normalized=True))

    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000, weight="weight")
    except nx.PowerIterationFailedConvergence:
        eigenvector = {u: float(deg[u]) / max(n - 1, 1) for u in G.nodes}

    clustering = nx.clustering(G, weight="weight")

    rows = []
    lookup: Dict[str, Dict[str, float]] = {}
    for dk in dist_keys:
        rec = {
            "Dist_Net_Degree_Train": float(deg[dk]),
            "Dist_Net_Strength_Train": float(strength[dk]),
            "Dist_Net_Closeness_Train": float(closeness.get(dk, 0.0)),
            "Dist_Net_Betweenness_Train": float(betweenness.get(dk, 0.0)),
            "Dist_Net_Eigenvector_Train": float(eigenvector.get(dk, 0.0)),
            "Dist_Net_Clustering_Train": float(clustering.get(dk, 0.0)),
        }
        rows.append({"Dist_Key": dk, **rec})
        lookup[dk] = rec

    net_stats = {
        "nodes": int(G.number_of_nodes()),
        "edges": int(G.number_of_edges()),
        "density": float(nx.density(G)),
    }
    return pd.DataFrame(rows), lookup, net_stats


def add_causal_diversity_and_network(
    df: pd.DataFrame,
    train_mask: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]], dict]:
    """
    Append strictly past-only District Simpson Crop Diversity (`Dist_Simpson_Diversity_Past`)
    computed from k >= 1 lagged areas, plus train-only 6 NetworkX centrality features.
    """
    out = df.copy()
    share_sq = (
        out.assign(
            _s2=np.square(
                np.clip(
                    out["Area_Lag1"].values / np.maximum(out["District_Total_Area_Lag1"].values, 1.0),
                    0.0,
                    1.0,
                )
            )
        )
        .groupby(["State_Name", "District_Name", "Crop_Year"])["_s2"]
        .transform("sum")
    )
    out["Dist_Simpson_Diversity_Past"] = np.clip(1.0 - np.clip(share_sq, 0.0, 1.0), 0.0, 1.0).astype(np.float32)

    # Drop existing network columns if recomputing across folds
    drop_existing = [c for c in NETWORK_CENTRALITY_COLS if c in out.columns]
    if drop_existing:
        out = out.drop(columns=drop_existing)

    net_df, lookup, net_stats = compute_train_similarity_network(out.loc[train_mask])
    out["Dist_Key"] = out["State_Name"].astype(str) + "|" + out["District_Name"].astype(str)
    out = out.merge(net_df, on="Dist_Key", how="left")
    for c in NETWORK_CENTRALITY_COLS:
        med = float(net_df[c].median()) if len(net_df) else 0.0
        out[c] = out[c].fillna(med).astype(np.float32)

    out = out.drop(columns=["Dist_Key"])
    lookup["__DEFAULT__"] = {
        c: (float(net_df[c].median()) if len(net_df) else 0.0) for c in NETWORK_CENTRALITY_COLS
    }
    lookup["__DEFAULT__"]["Dist_Simpson_Diversity_Past"] = float(
        out.loc[train_mask, "Dist_Simpson_Diversity_Past"].median()
    )
    return out, lookup, net_stats


def evaluate_shinyclimensa_github_models(
    df_train_all: pd.DataFrame,
    df_cal: pd.DataFrame,
    df_te: pd.DataFrame,
    eval_metrics_fn: Callable[[np.ndarray, np.ndarray, np.ndarray | None], dict],
    y_pers_te: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
    """
    Reproduce Shinyclimensa & Parthiban (Frontiers in Agronomy 2026 + GitHub shinyclimensac29):
      1. Causal Network ML models: Ridge(alpha=10, RobustScaler), RF(300 trees), GBR(default)
         using historical lags, lagged area, Simpson diversity, and 6 NetworkX centralities
         WITHOUT weather/soil/anchoring.
      2. Leakage Audit: Quantify artificial inflation caused by line 5693 (`yoy_change = grp.diff(1)`)
         + unexcluded contemporaneous `Production`/`Area` in the reference GitHub notebook.
    """
    for frame in (df_train_all, df_cal, df_te):
        frame["Causal_YoY_Delta"] = (frame["Yield_Lag1"] - frame["Yield_Lag2"]).astype(np.float32)

    cat_cols = ["Crop", "Season"]
    num_cols = [
        "Yield_Lag1",
        "Yield_Lag2",
        "Yield_Lag3",
        "Yield_Roll3_Mean",
        "Yield_Roll3_Std",
        "Causal_YoY_Delta",
        "Area_Lag1",
        "Log_Area",
        "Dist_Simpson_Diversity_Past",
    ] + NETWORK_CENTRALITY_COLS
    feat_cols = cat_cols + num_cols

    X_tr = df_train_all[feat_cols].copy()
    y_tr = df_train_all["Yield_t_ha"].values
    X_cal = df_cal[feat_cols].copy()
    X_te = df_te[feat_cols].copy()

    # Exact Ridge(alpha=10.0) + RobustScaler from ref_code.py
    lin_pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", RobustScaler(), num_cols),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                    ]
                ),
            ),
            ("model", Ridge(alpha=10.0, max_iter=10000, random_state=42)),
        ]
    )
    lin_pipe.fit(X_tr, y_tr)
    ridge_cal = np.clip(lin_pipe.predict(X_cal), 0.0, None)
    ridge_te = np.clip(lin_pipe.predict(X_te), 0.0, None)

    tree_prep = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    X_tr_tree = tree_prep.fit_transform(X_tr)
    X_cal_tree = tree_prep.transform(X_cal)
    X_te_tree = tree_prep.transform(X_te)

    # Exact RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=1) from ref_code.py
    rf_ref = RandomForestRegressor(
        n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1
    )
    rf_ref.fit(X_tr_tree, y_tr)
    rf_cal = np.clip(rf_ref.predict(X_cal_tree), 0.0, None)
    rf_te = np.clip(rf_ref.predict(X_te_tree), 0.0, None)

    # Exact GradientBoostingRegressor(random_state=42) default hyperparameters from ref_code.py
    gb_ref = GradientBoostingRegressor(random_state=42)
    gb_ref.fit(X_tr_tree, y_tr)
    gb_cal = np.clip(gb_ref.predict(X_cal_tree), 0.0, None)
    gb_te = np.clip(gb_ref.predict(X_te_tree), 0.0, None)

    preds_cal = {
        "Ridge Linear Regression (Shinyclimensa 2026)": ridge_cal,
        "Random Forest (Shinyclimensa 2026 GitHub)": rf_cal,
        "Gradient Boosting (Shinyclimensa 2026 GitHub)": gb_cal,
    }
    preds_te = {
        "Ridge Linear Regression (Shinyclimensa 2026)": ridge_te,
        "Random Forest (Shinyclimensa 2026 GitHub)": rf_te,
        "Gradient Boosting (Shinyclimensa 2026 GitHub)": gb_te,
    }

    # --- Leakage Audit: Reproduce line 5693 `grp.diff(1)` + contemporaneous Production/Area ---
    leaky_tr = X_tr.copy()
    leaky_te = X_te.copy()
    leaky_tr["Leaky_YoY_Diff1"] = (df_train_all["Yield_t_ha"] - df_train_all["Yield_Lag1"]).values
    leaky_te["Leaky_YoY_Diff1"] = (df_te["Yield_t_ha"] - df_te["Yield_Lag1"]).values
    leaky_tr["Production_SameYear"] = df_train_all["Production"].values
    leaky_te["Production_SameYear"] = df_te["Production"].values
    leaky_cols = cat_cols + num_cols + ["Leaky_YoY_Diff1", "Production_SameYear"]

    leaky_prep = ColumnTransformer(
        [
            ("num", "passthrough", [c for c in leaky_cols if c not in cat_cols]),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    rf_leaky = RandomForestRegressor(
        n_estimators=150, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1
    )
    rf_leaky.fit(leaky_prep.fit_transform(leaky_tr[leaky_cols]), y_tr)
    p_leaky_te = np.clip(rf_leaky.predict(leaky_prep.transform(leaky_te[leaky_cols])), 0.0, None)
    leaky_m = eval_metrics_fn(df_te["Yield_t_ha"].values, p_leaky_te, y_pers_te)
    clean_m = eval_metrics_fn(df_te["Yield_t_ha"].values, rf_te, y_pers_te)

    audit_info = {
        "paper_citation": "Shinyclimensa & Parthiban (2026), Frontiers in Agronomy, Vol. 8, DOI: 10.3389/fagro.2026.1767878",
        "github_repo": "https://github.com/shinyclimensac29/Network-Enhanced-Machine-Learning-Framework-for-Multi-Crop-Yield-Prediction-on-ICRISAT-Dataset",
        "leaky_rf_metrics": leaky_m,
        "causal_rf_metrics": clean_m,
        "leakage_r2_inflation": float(leaky_m["R2"] - clean_m["R2"]),
        "leakage_rmse_illusion_pct": float((1.0 - leaky_m["RMSE_t_ha"] / max(clean_m["RMSE_t_ha"], 1e-8)) * 100.0),
        "identified_gaps": [
            "Target identity leakage in ICRISAT_District_Level.ipynb line 5693 (`yoy_change = grp.diff(1)` encodes Y_t - Y_{t-1} alongside Y_{t-1}) plus unexcluded same-year Production.",
            "Future-window cosine similarity matrix (2008-2017) leaks later test years into earlier folds.",
            "Zero satellite weather, rainfall anomaly, soil wetness, or terminal heat-stress modalities.",
            "Default 2001-era Ridge/RF/GBDT learners without Huber crop-normalized residual anchoring, Optuna tuning, Tabular Transformers, or Conformal Uncertainty.",
        ],
    }
    return preds_cal, preds_te, audit_info
