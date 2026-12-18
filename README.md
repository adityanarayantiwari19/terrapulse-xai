# TerraPulse-XAI: Auditing & Extending Network-Enhanced Crop Yield Prediction via Residual Transformers, NASA POWER Physics & Mondrian Conformal Uncertainty

**Live Web Dashboard (Netlify):** **https://terrapulse-xai.netlify.app**  
**Authors:** Agrim Sharma · Aditya Narayan Tiwari  
**Affiliation:** Department of Computer Science and Engineering (AI/ML), Galgotias University, Greater Noida, Uttar Pradesh, India  
**IEEE Research Paper:** [Compiled 4-Page Two-Column IEEE PDF](paper/TerraPulse_XAI_IEEE_Paper.pdf) · [Overleaf LaTeX Source](paper/TerraPulse_XAI_IEEE_Paper.tex)

---

## Overview & Published Baseline Audit

**TerraPulse-XAI** is an end-to-end, strictly causal agricultural yield forecasting, uncertainty quantification, and crop-switching intelligence platform built on an audited **86,865-row** Indian panel (`1998–2015`, `33` States/UTs, `640` Districts, `10` major Cereals, Pulses, Oilseeds, and Cash Crops), fusing official **Ministry of Agriculture & Farmers Welfare (APY)** census statistics with **271 NASA POWER MERRA-2/CERES** weather and soil-wetness (`GWETTOP`) grid cells.

This project audits and upgrades **C. Shinyclimensa & A. Parthiban (2026)**, *"Network-enhanced machine learning framework for multi crop yield prediction: a comprehensive analysis of Indian agricultural data,"* ***Frontiers in Agronomy***, Vol. 8 (`DOI: 10.3389/fagro.2026.1767878`) and its official GitHub repository (`shinyclimensac29/Network-Enhanced-Machine-Learning-Framework-for-Multi-Crop-Yield-Prediction-on-ICRISAT-Dataset`).

### What We Audited & Repaired in the Published Codebase
1. **Target-Identity Leakage Audit:** In `ICRISAT_District_Level.ipynb` (line 5693), `yoy_change = grp.diff(1)` encodes current-year $Y_t - Y_{t-1}$ alongside `lag1` ($Y_{t-1}$), while same-year `Production` remains unexcluded—creating a **71.11% RMSE illusion** (`R² = 0.9947` vs. true causal `R² = 0.9360`).
2. **Train-Only Cosine Similarity Network:** Rather than computing similarity over future years (`2008–2017`), TerraPulse-XAI builds the NetworkX cosine-similarity graph ($\ge 0.80$, top-$k = 15$) strictly inside training years ($\le 2010$; `621` nodes, `6,251` edges) paired with strictly $k \ge 1$ lagged Simpson crop diversity.
3. **NASA POWER Soil-Climate Physics + Heterogeneous Residual Learning:** Fuses satellite rainfall anomalies, terminal heat stress ($T_{\max} > 35\,^\circ\text{C}$), and `GWETTOP` into **TerraFormer-Stack** (`0.3808` PyTorch FT-Transformer + `0.3205` Optuna XGBoost 3.x + `0.2987` Optuna LightGBM) predicting standardized residuals $Z_\Delta = (Y_t - \hat{Y}_{\text{anc}}) / \sigma_{\text{crop}}$.

### Empirical Highlights (Strict Unseen Future Test `2013–2015`, $N = 10,141$)
- **TerraFormer-Stack (Proposed):** **`R² = 0.9626`**, **`RMSE = 3.3338 t/ha`**, **`MAE = 0.8010 t/ha`**.
- **Improvements Over Published Paper + GitHub & Literature:**
  - **-23.54% RMSE** & **-21.10% MAE** vs. causal **Shinyclimensa & Parthiban (2026 GitHub)** Random Forest (`300` trees).
  - **-25.31% RMSE** & **-17.82% MAE** vs. causal **Shinyclimensa & Parthiban (2026 GitHub)** Gradient Boosting.
  - **-4.08% RMSE** vs. **Shinyclimensa & Parthiban (2026)** Ridge (`alpha=10`).
  - **-36.99% RMSE** & **-26.29% MAE** vs. **Yenkikar et al. (*MethodsX*, 2025)** hybrid re-implementation.
  - **10/10 Crops Improved** vs. GitHub RF (`+1.21%` Arhar/Tur up to `+23.86%` Sugarcane); **`+7.58%` overall skill** (**`+12.69%`** on staple food crops) vs. prior-year persistence ($Y_{t-1}$).
- **Zero-Lag Spatial Generalization (5-Fold State-Held-Out):** Weather-Only XGBoost 3.x reaches `R² = 0.8193` (`RMSE = 7.136 t/ha`) vs. Shinyclimensa 2026 GitHub RF (`R² = 0.7627`, `RMSE = 8.177 t/ha`).
- **Mondrian Split Conformal Uncertainty:** Guarantees **91.05%** empirical 90%-interval coverage (`81.66%` 80% coverage).
- **Prescriptive Productivity Lift:** Cross-crop switching across `2,207` held-out district-seasons achieves **`+24.26%`** realized yield gain over observed allocations (`1.541 → 1.916 t/ha`) and **`+4.01%`** over Shinyclimensa 2026 GitHub RF-guided allocations (`1.842 t/ha`).

---

## Architecture & Repository Layout

```text
├── frontend/                     # Cultiva-inspired TerraPulse-XAI UI, Plotly explorers & crop photography
├── server.py                     # FastAPI REST backend & static host (PyTorch, LightGBM, XGBoost, CatBoost, SHAP)
├── netlify.toml                  # Netlify CDN + Node.js Serverless Functions routing (/api/* -> api.mjs)
├── netlify_dist/                 # Published Netlify static frontend & crop imagery assets
├── netlify/
│   ├── functions/api.mjs         # Self-contained Netlify Function v2 handler matching FastAPI endpoints
│   ├── lib/inference_engine.mjs  # Pure-JS execution of GBDTs, CatBoost CTRs, DL nets & exact TreeSHAP
│   └── data/                     # Compact exported trees/weights, conformal quantiles, geo panel & contexts
├── src/
│   ├── data_pipeline.py          # Leakage-free APY + NASA POWER curation & phenological season aggregation
│   ├── inference.py              # Unified Python multi-model inference & Mondrian conformal advisory engine
│   └── models/
│       ├── shinyclimensa_baseline.py # Faithful Shinyclimensa & Parthiban (2026) baseline, network & audit
│       ├── train_dl_stage.py         # PyTorch FT-Transformer & TabGatedNet residual training
│       └── train_benchmark.py        # Optuna GBDT tuning, TerraFormer-Stack & empirical validation
├── paper/                        # IEEE Conference 2-column PDF, LaTeX (.tex), HTML & 300-DPI figures
├── scripts/
│   ├── build_netlify_bundle.py   # Exports Python ML/DL artifacts into netlify_dist/ & netlify/data/
│   └── verify_netlify_parity.py  # Verifies exact 0.00000 JS vs. Python parity across models & SHAP
└── tests/                        # Automated dataset & inference test suite (pytest)
```

---

## Quickstart

### 1. Run Locally (FastAPI Web App)
```bash
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8501
```
Open `http://127.0.0.1:8501/` in your browser.

### 2. Re-Run DL Stage, Benchmark, Figures, Tests & Netlify Export
```bash
python src/models/train_dl_stage.py
python src/models/train_benchmark.py
python paper/generate_figures.py
pytest tests/test_pipeline.py -v
python scripts/build_netlify_bundle.py
python scripts/verify_netlify_parity.py
```

### 3. Deploy to Netlify
```bash
netlify deploy --prod --no-build
```
Live production dashboard: **https://terrapulse-xai.netlify.app**
