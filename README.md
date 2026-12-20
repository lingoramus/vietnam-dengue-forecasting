# District-Level Dengue Forecasting & Outbreak Early Warning in Vietnam (1998–2020)

A probabilistic forecasting and outbreak-alert modeling pipeline for monthly dengue incidence across **62 districts in 4 Vietnamese provinces** (Dak Lak, Dong Nai, Ha Noi, and Khanh Hoa). The project benchmarks six global and baseline forecasting models across 1- to 3-month horizons ($h \in \{1, 2, 3\}$), calibrates prediction intervals with **Mondrian Conformalized Quantile Regression (CQR)**, and evaluates operational outbreak alerts against **Negative Binomial Farrington (NB-Farrington)** thresholds.

---

## Key Highlights

- **Strict Leak-Free Temporal Protocol:**
  - **Train:** `2001–2015` (with `2015` held out for early stopping in `LightGBM`, `TiDE`, and `NHITS`)
  - **Validation & Calibration:** `2016–2018` (model selection + fitting frozen `(province, horizon)` Mondrian CQR offsets)
  - **Holdout Test:** `2019–2020` (frozen, inference-only evaluation spanning the major 2019 surge and 2020 decline)
- **ZINB-Aware Outbreak Thresholds:** Monthly district counts exhibit extreme overdispersion and heavy zero-inflation. Outbreak ground truth is defined using causal 7-year **NB-Farrington** upper quantiles paired with a minimum case floor (`MIN_CASES = 5`).
- **Six-Model Benchmark Suite:**
  - **Baselines:** `Persistence`, `Seasonal_Avg`, `Linear_Quantile`
  - **Gradient Boosting:** Global `LightGBM` Quantile Regression (`q05`, `q50`, `q95`)
  - **Deep Learning:** Global `TiDE` and `NHITS` (`NeuralForecast`)
- **Explainability:** Paired **SHAP** (`LightGBM`) and **Integrated Gradients** (`TiDE` / `NHITS`) case studies on the same peak outbreak (`Hoang Mai, Ha Noi — Aug 2017`) to diagnose feature reliance and multi-horizon behavior.

---

## Pipeline Shape

The workflow splits into a shared data-preparation trunk, parallel modeling and threshold branches, and a frozen holdout evaluation funnel:

```text
Raw Surveillance CSV (rorygibb/dengue_vietnam_ms)
        │
        ▼
[01] EDA & Data Audit ──► [02] Feature Engineering (df_stacked.parquet, 36 features)
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
[03] Val NB-Farrington       [04–06] Model Training      [07] Test NB-Farrington
    (2016–2018 Labels)       & Mondrian CQR Fitting          (2019–2020 Labels)
          │                  (Baselines, LGB, TiDE, NHITS)        │
          └──────────────┬────────────┘                           │
                         ▼                                        │
            Validation Evaluation (2016–2018)                     │
            & Frozen Models + CQR Offsets                         │
                         │                                        │
                         └───────────────────┬────────────────────┘
                                             ▼
                        [08] Frozen Test Inference (2019–2020)
                                             │
                                             ▼
                       [09] Cross-Model Comparison & Synthesis

---

## Repository Structure

```text
vietnam-dengue-forecasting/
├── notebooks/
│   ├── 01_eda_dengue_districts.ipynb           # Panel validation, ZINB diagnostics, seasonality & urbanization
│   ├── 02_feature_engineering.ipynb            # Contiguous grid, causal lags, rolling stats, LODO spillover
│   ├── 03_validation_outbreak_thresholds.ipynb # Causal NB-Farrington thresholds for 2016–2018
│   ├── 04_model_baselines.ipynb                # Persistence, Seasonal_Avg, Linear_Quantile + CQR
│   ├── 05_model_lightgbm.ipynb                 # Global LightGBM Quantile Regression + CQR + SHAP
│   ├── 06_model_neural_nets_tide_nhits.ipynb   # Global TiDE & NHITS + CQR + Integrated Gradients
│   ├── 07_test_outbreak_thresholds.ipynb       # Causal NB-Farrington thresholds for 2019–2020
│   ├── 08_test_evaluation_2019_2020.ipynb      # Frozen 6-model test inference, CQR inversion & diagnostics
│   └── 09_result_comparison_and_analysis.ipynb # Full 6-model comparison across accuracy, alerts & trajectory
├── results/                                    # Exported test & validation evaluation tables (CSV)
└── README.md
