/* TerraPulse-XAI — Simple, Human-Friendly Frontend Controller */

const CROP_IMAGES = {
  Rice: "/assets/images/crop_rice.jpg",
  Wheat: "/assets/images/crop_wheat.jpg",
  Maize: "/assets/images/crop_maize.jpg",
  Sugarcane: "/assets/images/crop_sugarcane.jpg",
  Groundnut: "/assets/images/crop_pulses_oilseeds.jpg",
  "Moong (Green Gram)": "/assets/images/crop_pulses_oilseeds.jpg",
  Urad: "/assets/images/crop_pulses_oilseeds.jpg",
  "Arhar / Tur": "/assets/images/crop_pulses_oilseeds.jpg",
  Sesamum: "/assets/images/crop_pulses_oilseeds.jpg",
  "Rapeseed & Mustard": "/assets/images/crop_pulses_oilseeds.jpg",
};

const CROP_FEATURED_CARDS = [
  {
    crop: "Rice",
    seasonLabel: "Kharif Monsoon",
    img: "/assets/images/crop_rice.jpg",
    presetState: "Maharashtra",
    presetDist: "NAGPUR",
    presetSeason: "Kharif",
    blurb: "India's main Kharif food crop—sensitive to monsoon breaks and soil wetness."
  },
  {
    crop: "Wheat",
    seasonLabel: "Rabi Winter",
    img: "/assets/images/crop_wheat.jpg",
    presetState: "Punjab",
    presetDist: "LUDHIANA",
    presetSeason: "Rabi",
    blurb: "Winter grain staple where high late-season heat can lower grain filling."
  },
  {
    crop: "Maize",
    seasonLabel: "Kharif & Rabi",
    img: "/assets/images/crop_maize.jpg",
    presetState: "Madhya Pradesh",
    presetDist: "INDORE",
    presetSeason: "Kharif",
    blurb: "Adaptable cereal grown across central and southern rainfed districts."
  },
  {
    crop: "Sugarcane",
    seasonLabel: "Whole Year",
    img: "/assets/images/crop_sugarcane.jpg",
    presetState: "Uttar Pradesh",
    presetDist: "MEERUT",
    presetSeason: "Whole Year",
    blurb: "High-tonnage commercial crop improved by 23.9% RMSE vs. 2026 GitHub RF."
  },
  {
    crop: "Groundnut",
    seasonLabel: "Pulses & Oilseeds",
    img: "/assets/images/crop_pulses_oilseeds.jpg",
    presetState: "Gujarat",
    presetDist: "JUNAGADH",
    presetSeason: "Kharif",
    blurb: "Represents pulses and oilseeds with 90–96% reliable safe forecast bounds."
  }
];

const PRESETS = {
  punjab: { state: "Punjab", district: "LUDHIANA", crop: "Wheat", season: "Rabi" },
  maharashtra: { state: "Maharashtra", district: "NAGPUR", crop: "Rice", season: "Kharif", rain: 540, tmax: 38.5, wet: 0.38 },
  up: { state: "Uttar Pradesh", district: "MEERUT", crop: "Sugarcane", season: "Whole Year", tmax: 41.0 },
  mp: { state: "Madhya Pradesh", district: "INDORE", crop: "Maize", season: "Kharif", tmax: 37.5 },
  gujarat: { state: "Gujarat", district: "JUNAGADH", crop: "Groundnut", season: "Kharif" },
};

const HUMAN_FEATURE_LABELS = {
  Yield_Momentum: "Recent Yield Growth",
  Yield_Trend_Slope: "3-Yr Yield Trend",
  Yield_Lag1: "Last Season Yield",
  Yield_Roll3_Mean: "3-Yr Avg Yield",
  Lag1_Minus_Roll3: "Recent Shift vs Avg",
  State_Crop_Expanding_Mean: "State Track Record",
  Temp_Anomaly_C: "Temp Shock vs Normal",
  Rainfall_Anomaly_Pct: "Rainfall vs Normal",
  Seasonal_Rainfall_mm: "Seasonal Rainfall",
  Soil_Wetness_Top: "Soil Moisture",
  Heat_Stress_Excess_C: "Heat Above 35°C",
  GDD_Proxy: "Heat Units (GDD)",
  Past_Rain_Baseline: "Historical Avg Rain",
  State_Name: "State Region",
  Crop_Group: "Crop Family",
};

const KEY_VIVA_MODELS = new Set([
  "TerraFormer-Stack (Proposed)",
  "FT-Transformer (PyTorch)",
  "LightGBM (Optuna-Tuned)",
  "XGBoost 3.x (Optuna-Tuned)",
  "CatBoost (Optuna-Tuned)",
  "Persistence Baseline (Y_t-1)",
  "Random Forest (Shinyclimensa 2026 GitHub)",
  "Gradient Boosting (Shinyclimensa 2026 GitHub)",
  "LSTM+RF+XGB Hybrid (Yenkikar et al. 2025)",
]);

let BOOTSTRAP = null;
const PLOTLY_CFG = { responsive: true, displayModeBar: false };
const LIGHT_LAYOUT_BASE = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "#faf9f5",
  font: { family: "Plus Jakarta Sans, sans-serif", color: "#18231d", size: 12 },
  margin: { l: 14, r: 22, t: 18, b: 42 },
};

function el(id) {
  return document.getElementById(id);
}

function humanFeature(name) {
  return HUMAN_FEATURE_LABELS[name] || String(name).replace(/_/g, " ");
}

function populateSelect(selectEl, items, selectedVal) {
  selectEl.innerHTML = "";
  items.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    if (v === selectedVal) opt.selected = true;
    selectEl.appendChild(opt);
  });
}

function updateSliderLabels() {
  el("val-rain").textContent = `${Number(el("in-rain").value).toFixed(0)} mm`;
  el("val-tmax").textContent = `${Number(el("in-tmax").value).toFixed(1)} °C`;
  el("val-tmin").textContent = `${Number(el("in-tmin").value).toFixed(1)} °C`;
  el("val-wet").textContent = `${Number(el("in-wet").value).toFixed(2)}`;
  el("val-hum").textContent = `${Number(el("in-hum").value).toFixed(0)} %`;
}

async function loadDistrictContext(state, district, preferredCrop = null, preferredSeason = null, overrides = null) {
  const params = new URLSearchParams({ state, district });
  if (preferredCrop) params.set("crop", preferredCrop);
  if (preferredSeason) params.set("season", preferredSeason);

  const res = await fetch(`/api/district-context?${params.toString()}`);
  if (!res.ok) return;
  const ctx = await res.json();

  populateSelect(el("in-crop"), ctx.crops_available, ctx.selected_crop);
  populateSelect(el("in-season"), ctx.seasons_available, ctx.selected_season);

  const d = ctx.defaults || ctx;
  el("in-area").value = Math.round(d.area);
  el("in-rain").value = overrides?.rain ?? Math.round(d.rainfall_mm);
  el("in-tmax").value = overrides?.tmax ?? Number(d.temp_max.toFixed(1));
  el("in-tmin").value = Number(d.temp_min.toFixed(1));
  el("in-wet").value = overrides?.wet ?? Number(d.soil_wetness.toFixed(2));
  el("in-hum").value = Math.round(d.humidity_pct);
  updateSliderLabels();

  await runPrediction();
}

async function runPrediction() {
  const payload = {
    state: el("in-state").value,
    district: el("in-district").value,
    crop: el("in-crop").value,
    season: el("in-season").value,
    area: Number(el("in-area").value) || 1000,
    year: Number(el("in-year").value) || 2015,
    rainfall_mm: Number(el("in-rain").value),
    temp_max: Number(el("in-tmax").value),
    temp_min: Number(el("in-tmin").value),
    humidity_pct: Number(el("in-hum").value),
    soil_wetness: Number(el("in-wet").value),
    weather_only: el("in-weather-only").checked,
  };

  const resp = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) return;
  const data = await resp.json();

  el("res-crop-img").src = CROP_IMAGES[payload.crop] || "/assets/images/crop_wheat.jpg";
  el("res-yield").textContent = `${data.pred_yield.toFixed(2)} t/ha`;
  const diff = data.pred_yield - data.prior_yield;
  el("res-delta").textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(2)} t/ha vs prior (${data.prior_yield})`;
  el("res-prod").textContent = `${Math.round(data.pred_production_t).toLocaleString()} t`;
  el("res-mode").textContent = payload.weather_only ? "Weather-Only Mode" : "TerraFormer-Stack Ensemble";
  el("res-ci").textContent = `${data.lo90.toFixed(2)} – ${data.hi90.toFixed(2)} t/ha`;
  el("res-ci80").textContent = `9 out of 10 harvests fall here`;

  // Plain-English Verdict Summary
  const pctVsPrior = ((data.pred_yield - data.prior_yield) / Math.max(data.prior_yield, 0.05)) * 100.0;
  const trendWord = pctVsPrior >= 2 ? "higher than" : pctVsPrior <= -2 ? "lower than" : "similar to";
  el("res-plain-verdict").innerHTML = `For <strong>${payload.district} (${payload.crop})</strong>, expected harvest is <strong>${data.pred_yield.toFixed(2)} t/ha</strong> (safe range: ${data.lo90.toFixed(2)}–${data.hi90.toFixed(2)} t/ha), ${Math.abs(pctVsPrior).toFixed(1)}% ${trendWord} last year.`;

  const badgeEl = el("res-regime-badge");
  if (payload.temp_max > 38.0 || payload.soil_wetness < 0.35 || payload.rainfall_mm < 200) {
    badgeEl.className = "regime-pill regime-risk";
    badgeEl.textContent = payload.temp_max > 38.0 ? "High Heat Stress" : "Dry Soil / Low Rain Risk";
  } else if (payload.temp_max > 35.5 || payload.soil_wetness < 0.45 || payload.soil_wetness > 0.80) {
    badgeEl.className = "regime-pill regime-warn";
    badgeEl.textContent = "Moderate Weather Watch";
  } else {
    badgeEl.className = "regime-pill regime-ok";
    badgeEl.textContent = "Healthy Growing Regime";
  }

  // Single Clear Model Breakdown Chart
  const mbEntries = Object.entries(data.model_breakdown).sort((a, b) => a[1] - b[1]);
  const maxX = Math.max(...mbEntries.map((x) => x[1]), data.hi90, 0.5) * 1.18;
  Plotly.newPlot(
    "chart-consensus",
    [
      {
        type: "bar",
        orientation: "h",
        y: mbEntries.map((x) => x[0].replace(" (Proposed)", "").replace(" (Optuna)", "").replace(" (PyTorch)", "")),
        x: mbEntries.map((x) => x[1]),
        text: mbEntries.map((x) => `${x[1].toFixed(2)} t/ha`),
        textposition: "outside",
        cliponaxis: false,
        marker: {
          color: mbEntries.map((x) => (x[0].includes("TerraFormer") ? "#163024" : "#5ea183")),
        },
      },
    ],
    {
      ...LIGHT_LAYOUT_BASE,
      xaxis: { title: "Predicted Yield (tonnes/ha)", range: [0, maxX], automargin: true },
      yaxis: { automargin: true },
    },
    PLOTLY_CFG
  );

  // Advisories
  el("advisory-list").innerHTML = data.advisories
    .map(
      (a) => `
      <div class="adv-item adv-${a.level}">
        <h4>${a.title}</h4>
        <p>${a.detail}</p>
      </div>`
    )
    .join("");

  // Top 5 Alternative Crops Table
  const ccBody = el("cross-crop-body");
  if (data.cross_crop && data.cross_crop.length > 0) {
    ccBody.innerHTML = data.cross_crop
      .slice(0, 5)
      .map(
        (r, i) => `
        <tr class="${i === 0 ? "highlight-row" : ""}">
          <td>${r.crop}${i === 0 ? " ★ Best Fit" : ""}</td>
          <td>${Number(r.predicted_t_ha).toFixed(2)} t/ha</td>
          <td>${r.ci_90 || "—"}</td>
          <td>${Number(r.national_mean_t_ha).toFixed(2)} t/ha</td>
          <td>${Number(r.relative_z) >= 0 ? "+" : ""}${Number(r.relative_z).toFixed(2)} SD</td>
        </tr>`
      )
      .join("");
  } else {
    ccBody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:#4c5a52;">Crop comparison is shown in standard mode.</td></tr>`;
  }
}

async function renderGeoExplorer() {
  const crop = el("geo-crop").value;
  const season = el("geo-season").value;
  const metric = el("geo-metric").value;
  const yearMin = el("geo-ymin").value;

  const params = new URLSearchParams({ crop, season, metric, year_min: yearMin, year_max: "2015" });
  const res = await fetch(`/api/geo-explorer?${params.toString()}`);
  if (!res.ok) return;
  const data = await res.json();

  Plotly.newPlot(
    "chart-india-state",
    [
      {
        type: "choropleth",
        geojson: data.geojson,
        featureidkey: "properties.ST_NM",
        locations: data.states.map((s) => s.Geo_State),
        z: data.states.map((s) => s.value),
        text: data.states.map((s) => `${s.Geo_State}: ${s.value}`),
        hovertemplate: "%{text}<extra></extra>",
        colorscale: "YlGn",
        colorbar: { title: metric.split(" ")[0], thickness: 12 },
      },
    ],
    {
      ...LIGHT_LAYOUT_BASE,
      margin: { l: 0, r: 0, t: 10, b: 10 },
      geo: {
        fitbounds: "locations",
        visible: false,
        bgcolor: "rgba(0,0,0,0)",
      },
    },
    PLOTLY_CFG
  );

  Plotly.newPlot(
    "chart-timeline",
    [
      {
        type: "bar",
        name: "Seasonal Rainfall (mm)",
        x: data.timeline.map((t) => t.Crop_Year),
        y: data.timeline.map((t) => t.mean_rain),
        marker: { color: "rgba(219, 175, 92, 0.45)" },
        yaxis: "y2",
      },
      {
        type: "scatter",
        mode: "lines+markers",
        name: "Average Crop Yield (t/ha)",
        x: data.timeline.map((t) => t.Crop_Year),
        y: data.timeline.map((t) => t.mean_yield),
        line: { color: "#163024", width: 3 },
        marker: { size: 6, color: "#216e52" },
      },
    ],
    {
      ...LIGHT_LAYOUT_BASE,
      margin: { l: 48, r: 48, t: 22, b: 36 },
      yaxis: { title: "Avg Yield (t/ha)" },
      yaxis2: { title: "Rainfall (mm)", overlaying: "y", side: "right", showgrid: false },
      legend: { orientation: "h", y: 1.12 },
    },
    PLOTLY_CFG
  );
}

function renderStaticAnalytics() {
  const { summary, temporal_benchmark, per_crop_benchmark, shap_global } = BOOTSTRAP;
  const imp = summary.improvements;
  const conf = summary.conformal;
  const prod = summary.productivity_simulation;
  const terraRow = temporal_benchmark.find((r) => r.Model === "TerraFormer-Stack (Proposed)");

  // Hero Stats
  el("kpi-rows").textContent = summary.dataset_rows.toLocaleString();
  el("kpi-r2").textContent = `${(terraRow.R2 * 100).toFixed(1)}% (${terraRow.R2.toFixed(4)} R²)`;
  el("kpi-rmse-gain").textContent = `${imp.rmse_reduction_vs_shinyclimensa_rf_pct}% less error than Shinyclimensa 2026 RF`;
  el("kpi-lift").textContent = `+${prod.crop_selection_gain_vs_observed_pct.toFixed(1)}% Yield Gain`;
  el("kpi-picp").textContent = `${conf.picp_90_pct}% Safe Forecast Range Coverage`;

  // Crop Cards
  const gallery = el("crop-gallery");
  gallery.innerHTML = CROP_FEATURED_CARDS.map((card) => {
    const pc = per_crop_benchmark.find((c) => c.Crop === card.crop);
    const gainVal = pc ? `+${pc.RMSE_Gain_vs_Shiny_RF_pct.toFixed(1)}%` : "—";
    const covVal = pc ? `${pc.Conformal_PICP_90_pct.toFixed(1)}%` : "—";
    return `
      <div class="crop-card">
        <div class="crop-img-wrap">
          <img src="${card.img}" alt="${card.crop}" loading="lazy" />
          <span class="crop-season-badge">${card.seasonLabel}</span>
        </div>
        <div class="crop-body">
          <h3>${card.crop}</h3>
          <p class="crop-meta">${card.blurb}</p>
          <div class="crop-metrics-mini">
            <div><span>Error Cut</span><strong>${gainVal}</strong></div>
            <div><span>Safe CI</span><strong>${covVal}</strong></div>
          </div>
          <button class="crop-action-btn" data-crop="${card.crop}" data-state="${card.presetState}" data-dist="${card.presetDist}" data-season="${card.presetSeason}">
            Test ${card.crop}
          </button>
        </div>
      </div>`;
  }).join("");

  gallery.querySelectorAll(".crop-action-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const st = btn.getAttribute("data-state");
      const dt = btn.getAttribute("data-dist");
      const cr = btn.getAttribute("data-crop");
      const ss = btn.getAttribute("data-season");
      el("in-state").value = st;
      populateSelect(el("in-district"), BOOTSTRAP.state_districts[st], dt);
      await loadDistrictContext(st, dt, cr, ss);
      el("studio").scrollIntoView({ behavior: "smooth" });
    });
  });

  // 1. Clean 8-Model Error Comparison Bar Chart (No overload)
  const keyRows = temporal_benchmark
    .filter((r) => KEY_VIVA_MODELS.has(r.Model))
    .sort((a, b) => b.RMSE_t_ha - a.RMSE_t_ha);
  const colorCat = {
    "Proposed Hybrid": "#163024",
    "Trending DL (2025-26)": "#216e52",
    "Trending GBDT (2025-26)": "#4c956c",
    "Non-ML Baseline": "#8e9a92",
    "Base Paper + GitHub (2026)": "#c8523b",
    "Published Literature": "#d18f2b",
  };

  Plotly.newPlot(
    "chart-bench-rmse",
    [
      {
        type: "bar",
        orientation: "h",
        y: keyRows.map((r) => r.Model.replace(" (Optuna-Tuned)", "").replace(" (PyTorch)", "")),
        x: keyRows.map((r) => r.RMSE_t_ha),
        text: keyRows.map((r) => r.RMSE_t_ha.toFixed(2)),
        textposition: "outside",
        cliponaxis: false,
        marker: { color: keyRows.map((r) => colorCat[r.Category] || "#64748b") },
      },
    ],
    {
      ...LIGHT_LAYOUT_BASE,
      xaxis: { title: "Error RMSE (t/ha) — Lower is Better", range: [0, 6.2], automargin: true },
      yaxis: { automargin: true },
    },
    PLOTLY_CFG
  );

  // 2. Per-Crop Error Reduction Bar Chart
  const pcAsc = [...per_crop_benchmark].sort((a, b) => a.RMSE_Gain_vs_Shiny_RF_pct - b.RMSE_Gain_vs_Shiny_RF_pct);
  Plotly.newPlot(
    "chart-per-crop",
    [
      {
        type: "bar",
        orientation: "h",
        y: pcAsc.map((r) => r.Crop),
        x: pcAsc.map((r) => r.RMSE_Gain_vs_Shiny_RF_pct),
        text: pcAsc.map((r) => `+${r.RMSE_Gain_vs_Shiny_RF_pct.toFixed(1)}%`),
        textposition: "outside",
        cliponaxis: false,
        marker: { color: "#216e52" },
      },
    ],
    {
      ...LIGHT_LAYOUT_BASE,
      xaxis: { title: "Error Cut vs. 2026 GitHub RF (%)", range: [0, 29], automargin: true },
      yaxis: { automargin: true },
    },
    PLOTLY_CFG
  );

  // 3. Top 8 Plain-English Factors Chart
  const topFactors = shap_global.slice(0, 8).reverse();
  Plotly.newPlot(
    "chart-global-shap",
    [
      {
        type: "bar",
        orientation: "h",
        y: topFactors.map((r) => humanFeature(r.Feature)),
        x: topFactors.map((r) => r.Share_Pct),
        text: topFactors.map((r) => `${r.Share_Pct.toFixed(1)}%`),
        textposition: "outside",
        cliponaxis: false,
        marker: { color: "#216e52" },
      },
    ],
    {
      ...LIGHT_LAYOUT_BASE,
      xaxis: { title: "Importance Share (%)", range: [0, 29], automargin: true },
      yaxis: { automargin: true },
    },
    PLOTLY_CFG
  );

  // 4. Crop-Switching Productivity Lift Chart
  const prodItems = [
    ["Actual Farm Avg", prod.observed_mean_t_ha, "#8e9a92"],
    ["GitHub 2026 RF Choice", prod.shiny_rf_guided_t_ha ?? prod.persistence_guided_t_ha, "#c8523b"],
    ["TerraFormer-Stack Choice", prod.terraformer_guided_t_ha, "#216e52"],
  ];
  Plotly.newPlot(
    "chart-prod-lift",
    [
      {
        type: "bar",
        x: prodItems.map((p) => p[0]),
        y: prodItems.map((p) => p[1]),
        text: prodItems.map((p) => `${p[1].toFixed(2)} t/ha`),
        textposition: "outside",
        cliponaxis: false,
        marker: { color: prodItems.map((p) => p[2]) },
      },
    ],
    {
      ...LIGHT_LAYOUT_BASE,
      yaxis: { title: "Average Harvest Yield (t/ha)", range: [0, 2.35], automargin: true },
      xaxis: { automargin: true },
    },
    PLOTLY_CFG
  );

  // Clean Summary Benchmark Table (8 key models)
  const tableRows = temporal_benchmark.filter((r) => KEY_VIVA_MODELS.has(r.Model));
  el("bench-table-body").innerHTML = tableRows
    .map(
      (r, idx) => `
      <tr class="${idx === 0 ? "highlight-row" : ""}">
        <td>${r.Model}</td>
        <td>${r.Category}</td>
        <td>${r.R2.toFixed(4)}</td>
        <td>${r.RMSE_t_ha.toFixed(4)}</td>
        <td>${r.MAE_t_ha.toFixed(4)}</td>
      </tr>`
    )
    .join("");
}

async function init() {
  const resp = await fetch("/api/bootstrap");
  BOOTSTRAP = await resp.json();

  populateSelect(el("in-state"), BOOTSTRAP.states, "Punjab");
  populateSelect(el("in-district"), BOOTSTRAP.state_districts["Punjab"], "LUDHIANA");
  populateSelect(el("geo-crop"), ["All Crops", ...BOOTSTRAP.crops], "Rice");
  populateSelect(el("geo-season"), ["All Seasons", ...BOOTSTRAP.seasons], "All Seasons");

  renderStaticAnalytics();
  await loadDistrictContext("Punjab", "LUDHIANA", "Wheat", "Rabi");
  await renderGeoExplorer();

  // Preset Quick Pills
  document.querySelectorAll(".scenario-chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      const key = chip.getAttribute("data-preset");
      const p = PRESETS[key];
      if (!p) return;
      document.querySelectorAll(".scenario-chip").forEach((c) => c.classList.toggle("active", c === chip));
      el("in-state").value = p.state;
      populateSelect(el("in-district"), BOOTSTRAP.state_districts[p.state], p.district);
      await loadDistrictContext(p.state, p.district, p.crop, p.season, p);
    });
  });

  // Mobile Menu Drawer
  const mobBtn = el("nav-mobile-btn");
  const navLinks = el("nav-links");
  if (mobBtn && navLinks) {
    mobBtn.addEventListener("click", () => navLinks.classList.toggle("open"));
    navLinks.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => navLinks.classList.remove("open")));
  }

  el("in-state").addEventListener("change", async (e) => {
    const st = e.target.value;
    const dists = BOOTSTRAP.state_districts[st] || [];
    populateSelect(el("in-district"), dists, dists[0]);
    await loadDistrictContext(st, dists[0]);
  });

  el("in-district").addEventListener("change", async () => {
    await loadDistrictContext(el("in-state").value, el("in-district").value);
  });

  el("in-crop").addEventListener("change", async () => {
    await loadDistrictContext(el("in-state").value, el("in-district").value, el("in-crop").value);
  });

  el("in-season").addEventListener("change", async () => {
    await loadDistrictContext(el("in-state").value, el("in-district").value, el("in-crop").value, el("in-season").value);
  });

  let sliderTimer = null;
  ["in-rain", "in-tmax", "in-tmin", "in-wet", "in-hum"].forEach((id) => {
    el(id).addEventListener("input", () => {
      updateSliderLabels();
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(runPrediction, 220);
    });
    el(id).addEventListener("change", runPrediction);
  });

  ["in-area", "in-year", "in-weather-only"].forEach((id) => {
    el(id).addEventListener("change", runPrediction);
  });
  el("btn-predict").addEventListener("click", runPrediction);

  ["geo-crop", "geo-season", "geo-metric", "geo-ymin"].forEach((id) => {
    el(id).addEventListener("change", renderGeoExplorer);
  });
}

init().catch((err) => console.error("Dashboard initialization failed:", err));
