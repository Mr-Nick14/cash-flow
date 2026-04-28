# Hedonic AVM — Russian Real Estate Pricing Model

A forward-looking automated valuation model (AVM) for Russian primary residential real estate. Given a developer name, project location, and a future date, it predicts price per square meter with macro-conditional scenarios (key rate, CPI, FX). The model covers 19 cities; Moscow is the primary development and validation target.

## Project Overview

This project implements a **4-stage orthogonalized hedonic regression model** that decomposes `log(price/sqm)` into market, geographic, quality, and project-premium components. A residual LightGBM booster is added on top for improved accuracy.

### Core Value

Predict future price/sqm for a specific developer project with enough accuracy (target ≤7% MAPE, pushing toward 3–4%) to be actionable for cashflow and investment decisions.

### Target Architecture

```
log_price = market(t, macro)      ← linear model on macro features (EXTRAPOLATES)
          + geo_score(location)   ← linear model on POI (stable)
          + quality_score(object) ← linear model on object features
          + project_premium       ← Empirical Bayes shrinkage
          + f_boost(x)            ← LightGBM on RESIDUALS (doesn't extrapolate)
```

**Key invariant:** Only the linear market block extrapolates; LightGBM sees no time-varying macro features.

### Constraints

- **Tech stack**: Python + Jupyter notebooks only; no build system; all code in .ipynb files
- **Data access**: bnMAP data is proprietary broker feed — no public alternative
- **Path**: Must update PROJECT_DIR at top of each notebook when running locally (Windows vs Linux)
- **Leakage discipline**: k-NN, repeat-sales, H3 encoding must use strictly past data only
- **Macro extrapolation invariant**: Only the linear market block extrapolates; LightGBM sees no time-varying macro features

## Data Flow

```
data/deals/           (Excel, from bnMAP broker)
    └─> xlsx_to_parquet.ipynb
data/deals_parquet/   (~601MB, one file per city)
    └─> geo_enrichment.ipynb  (uses data/russia_poi.csv)
data/geo_enriched/    (~238MB, deals_with_real_geo_{City}.parquet)
    └─> hedonic_model.ipynb
data/model_artifacts/ (pkl pipelines, parquet index tables, csv coefs)
```

## Execution

No build system. Run notebooks in order:

1. `data/xlsx_to_parquet.ipynb` — converts raw Excel files to Parquet
2. `data/geo_enrichment.ipynb` — adds POI-based geographic features to deals
3. `hedonic/hedonic_model.ipynb` — trains the 4-stage hedonic model

Set `REGION_KEY` (e.g. `"Moscow"`, `"SPb"`, `"Ekaterinburg"`) consistently across notebooks 2 and 3 before running.

### Standalone Scripts

- `data/geo_enrich_projects.py` — standalone script to enrich projects data with geographic features (similar to `geo_enrichment.ipynb` but for projects data)

```bash
# Process single region
python data/geo_enrich_projects.py --region Moscow

# Process all regions
python data/geo_enrich_projects.py --all

# List available regions
python data/geo_enrich_projects.py --list
```

- `data/macro/download_macro.py` — standalone script to download macro time series from CBR, World Bank, yfinance

## Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib pyarrow openpyxl python_calamine requests tqdm seaborn h3 lightgbm statsmodels scipy geopy yfinance
```

## Model Stages

| Stage | Target | Features | Method |
|-------|--------|----------|--------|
| 1 – Market | `log_price_sqm` | district + quarter/year | OneHotEncoder + RidgeCV |
| 2 – Geo | market_residual | POI distances → PCA | ColumnTransformer + PCA + ElasticNetCV |
| 3 – Quality | geo_residual | area, floor, rooms, condition | StandardScaler + RidgeCV |
| 4 – Project premium | quality_residual | project_name groups | Empirical Bayes shrinkage: `(n_j/(n_j+τ)) * mean_residual` |
| 5 – Residual boost | final_residual | all features | LightGBM |

## Geographic Features

For each deal, distances to POI categories (metro, bus, kindergarten, school, mall, park, rail, hospital) are computed and transformed into:

- Raw distances: `dist_{type}_m`
- Log-transformed: `log1p_dist_{type}`
- Accessibility scores: `acc_{type}_l{lambda}` = `exp(-dist/lambda)` for λ ∈ {5000, 12000, 25000}
- Counts within radius: `poi_count_{type}`
- Composite: `geo_score`

## Key Artifacts

| File | Contents |
|------|----------|
| `geo_model_{Region}.pkl` | sklearn Pipeline for geo stage |
| `quality_model_{Region}.pkl` | sklearn Pipeline for quality stage |
| `pca_geo_{Region}.pkl` | PCA transformer for geographic features |
| `lgb_residual_model_{Region}.pkl` | LightGBM residual booster |
| `project_premium_{Region}.parquet` | Per-project Empirical Bayes premiums |
| `market_index_{Region}.parquet` | District × quarter temporal effects |
| `geo_coefs_{Region}.csv` | Geographic regression coefficients |

## Supported Regions

- Москва (Moscow)
- Новая Москва (New Moscow)
- Московская область (Moscow Region)
- Санкт-Петербург (SPb)
- Ленинградская область (LenRegion)
- Екатеринбург (Ekaterinburg)
- Новосибирск (Novosibirsk)
- Казань (Kazan)
- Краснодар (Krasnodar)
- Краснодарский край (Krasnodar Region)
- Уфа (Ufa)
- Пермь (Perm)
- Тюмень (Tyumen)
- Тюменская область (Tyumen Region)
- Владивосток (Vladivostok)
- Приморский край (Primorsky Krai)
- Хабаровск (Khabarovsk)
- Хабаровский край (Khabarovsk Krai)
- Воронеж (Voronezh)
- Ижевск (Izhevsk)

## Path Configuration

All notebooks hardcode `PROJECT_DIR = "/root/cashflow_project"` (Linux). On other machines, update `PROJECT_DIR` at the top of each notebook:

- Windows: `C:/cashflow_project`
- macOS: `/Users/nick/Programming/cashflow_project`

## Technology Stack

- **Python**: 3.14.3
- **Jupyter**: JupyterLab 4.5.5 / Notebook 7.5.4
- **Core Libraries**: pandas, numpy, scikit-learn, lightgbm, statsmodels, scipy, h3, geopy, requests, pyarrow, matplotlib, seaborn, tqdm, yfinance

## Data Formats

| Format | Usage | Location |
|--------|-------|----------|
| `.xlsx` | Raw input from bnMAP broker | `data/deals/`, `data/projects/` |
| `.parquet` (snappy) | Intermediate and final deal data | `data/deals_parquet/`, `data/projects_parquet/`, `data/geo_enriched/`, `data/model_artifacts/` |
| `.json` | Geocoding address cache | `data/geo_enriched/geo_cache.json` |
| `.csv` | Macro time series, geo regression coefficients | `data/macro/*.csv`, `data/russia_poi.csv`, `data/model_artifacts/geo_coefs_{Region}.csv` |
| `.pkl` | Serialized sklearn Pipelines and LightGBM model | `data/model_artifacts/*.pkl` |

## Improvement Roadmap (v2)

### Priorities

**Week 1 — Core forward prognosis:**
| # | Improvement | Expected MAE Effect | Status |
|---|-------------|---------------------|--------|
| 1 | Macro block for market_log_price (key rate, mortgage, CPI, USD/RUB, OFZ 10y, policy dummies) | −5…−10% | In progress |
| 2 | Residual LightGBM on additive backbone | −15…−25% | ✅ Implemented |
| 3 | Extrapolation diagnostics (forced out-of-range + scenario sanity check) | — | ✅ Implemented |

**Week 2 — Signal enhancement:**
| # | Improvement | Expected MAE Effect |
|---|-------------|---------------------|
| 4 | k-NN price features (leakage-safe, only past neighbors, radii 500/1000/2000m) | −5…−10% |
| 5 | H3 target encoding with shrinkage instead of district (resolution 8-9, ~170-460m) | −2…−5% |
| 6 | Quantile regression + conformal prediction (MAPIE, P10/P50/P90) | intervals needed |
| 9 | Spatial cross-validation as diagnostics (holdout 10% districts) | diagnostics |

**Week 3+ — Expensive data and final polish:**
| # | Improvement | Expected MAE Effect |
|---|-------------|---------------------|
| 7 | Parse additional project features (CIAN/Domclick: view, layout, parking, infrastructure) | −3…−8% |
| 8 | Text features from descriptions (keywords → TF-IDF → rubert-tiny2 embeddings) | −2…−5% |
| 10 | GPBoost (Gaussian Process + boosting on coordinates) — optional | −3…−7% on top of LightGBM |

### What NOT to Do

- ❌ Naive LightGBM with all features including `market_log_price` — breaks forward prognosis
- ❌ Feeding macro features to final boosting as regular features — same reason
- ❌ Deep learning on tabular data — boosting is consistently better
- ❌ Graph Neural Networks — lose to boosting on real estate (Gyger & Sigrist 2025)
- ❌ News parser with sentiment — all macro signal is already in key rate

### Macro Data Sources for Market Block

All free, monthly:
- **Key rate (CBR)**: https://www.cbr.ru/hd_base/keyrate/
- **Mortgage rate**: https://дом.рф/analytics/
- **CPI inflation**: https://rosstat.gov.ru/
- **USD/RUB**: https://www.cbr.ru/currency_base/dynamics/
- **OFZ 10y**: https://www.cbr.ru/hd_base/zcyc_params/
- **Mortgage volume**: https://www.cbr.ru/statistics/bank_sector/mortgage/
- **Brent**: yfinance (BZ=F)

Policy dummies (structural shifts): `lgotnaya_active`, `semeynaya_pre_2024q3`, `semeynaya_post_2024q3`, `it_ipoteka_active`. Aggregation at month level (not quarter).

### Extrapolation Diagnostics Checklist

After each model change, verify:
1. **Forced shift test**: shift `base_pred` by +0.20, `lgb_boost` should stay unchanged → `delta ≈ 0.20` everywhere
2. **Scenario sanity check**: prediction monotonically grows when rate falls / `market_log_price` grows
3. **Macro model coefficients**: `key_rate` negative, `lgotnaya_active` positive, `cpi_yoy` positive

## License

Proprietary — bnMAP broker data is confidential.