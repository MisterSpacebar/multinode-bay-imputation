# Multinode Bay Imputation

Environmental water-quality analysis platform for **Biscayne Bay, Miami**. The project combines a spatio-temporal graph neural network (ST-GNN) for sensor data imputation, Fuzzy Cognitive Map (FCM) causal modeling, and an observed-only validation/forecasting workflow to study hypoxia (low dissolved-oxygen) risk and die-off events across a multi-node sensor network.

## What this project does

1. **Imputation (ST-GNN):** reconstructs missing 5-minute water-quality readings (temperature, salinity, dissolved oxygen, turbidity, etc.) across 7 monitoring nodes using spatial attention (GAT) over neighboring stations and a temporal GRU encoder/decoder.
2. **Causal modeling (FCM):** learns lagged relationships between physical forcing (rainfall, temperature), sensor features, and nutrient indicators as a Fuzzy Cognitive Map, to organize hypotheses about drivers of hypoxia and die-off events.
3. **Observed-only validation:** a separate, stricter pipeline (`trustworthy/`, `fcm_v2/`) that never trains or backtests on imputed values, used to honestly assess forecast skill against naive baselines (persistence, climatology, etc.).

> Learned FCM associations are **not** causal claims — see [FCM/presentation_rundown.md](FCM/presentation_rundown.md) for evidence boundaries and validation caveats.

## Data pipeline

```
Raw sensor/grab-sample data (water_data/)
  → preprocess.py            harmonize schemas into (time, node, feature) arrays + spatial graph
  → train.py / model.py      train ST-GNN with random masking → checkpoints/
  → (imputation)             imputed_output/  (GNN-reconstructed, node-separated)
  → trustworthy/quality.py   QA pass → trustworthy_outputs/ (observed-only daily targets, flags)
  → fcm.py / fcm_v2/         fit FCM weights → analysis/, fcm_v2_outputs/
  → analyze.py               channel/spatial importance, attention weights → analysis/
  → visualize.py, map_viz.py, multinode_visuals.py, canal_stress_map*.py
                              figures → visualizations/, multinode_visuals/, report/
```

## Repository layout

| Path | Contents |
|---|---|
| [preprocess.py](preprocess.py) | Multi-schema data loader; harmonizes raw station data into canonical arrays |
| [model.py](model.py) | ST-GNN architecture (node encoder → GAT spatial attention → GRU temporal decoder) |
| [train.py](train.py) | Windowed training loop with masked reconstruction |
| [analyze.py](analyze.py) | Post-hoc channel/spatial importance and attention analysis |
| [fcm.py](fcm.py) | Legacy FCM v1 (physical + nutrient concept maps, ridge-fit edges) |
| `fcm_v2/` | Experimental observed-only, station-aware FCM — see [fcm_v2/README.md](fcm_v2/README.md) |
| `trustworthy/` | Quality audit + retrospective backtesting pipeline — see [trustworthy/README.md](trustworthy/README.md) |
| `baseline_models.py`, `fcm_validate.py`, `fcm_predictive_check.py`, `north_bay_holdout.py` | Baseline comparisons and hold-out validation scripts |
| `dieoff_analysis.py`, `north_bay_hypoxia.py`, `fcm_vs_gnn_north_bay.py` | Event-focused analyses (Sept 2021 / Oct 2022 die-offs, hypoxia tracking) |
| `visualize.py`, `map_viz*.py`, `canal_stress_map*.py`, `multinode_visuals.py`, `fcm_presentation.py`, `fcm_explainer.py`, `fcm_roadmap.py` | Figure/report generation |
| `generate_report*.py` | Auto-generated plain-text summaries of analysis CSVs |
| `data_quality_check.py`, `fetch_historical_weather.py` | Data auditing and external weather ingestion utilities |
| `datasets/` | Dataset registry (`registry.json`) and reproducibility tooling — see [datasets/README.md](datasets/README.md) |
| `scripts/datasets.py` | CLI for dataset `inventory` / `verify` / `restore` via checksums |
| `water_data/` | Raw sensor and grab-sample inputs (local, not all tracked in git) |
| `imputed_output/` | GNN-imputed, node-separated sensor outputs |
| `trustworthy_outputs/` | Observed-only daily targets, station audits, event flags |
| `analysis/`, `fcm_v2_outputs/` | Model outputs: weights, importance tables, backtest metrics |
| `checkpoints/` | Trained ST-GNN weights (`best.pt`) and feature normalizer |
| `visualizations/`, `multinode_visuals/`, `FCM/graphics/`, `report/` | Generated figures and slide-ready graphics |
| `presentations/`, `project_workflow/` | Slide decks, progress notes, roadmap status |
| `tests/` | Unit tests for dataset registry and related utilities |

## Getting started

This repo does not yet have a pinned dependency file. Core dependencies inferred from the code:

- PyTorch (ST-GNN model/training)
- NumPy, Pandas, scikit-learn (preprocessing, ridge regression, FCM fitting)
- Matplotlib, Contextily, Pyproj (geographic/figure plotting)

```powershell
# from the repo root, with a virtual environment activated
pip install torch numpy pandas scikit-learn matplotlib contextily pyproj

# inspect/fetch the local dataset profile you need (test/research/full)
python scripts/datasets.py inventory

# run the pipeline
python preprocess.py
python train.py
python analyze.py
python fcm.py
python visualize.py
```

See [datasets/README.md](datasets/README.md) for how raw/imputed data is tracked and restored, and [trustworthy/README.md](trustworthy/README.md) / [fcm_v2/README.md](fcm_v2/README.md) for the observed-only validation workflow.

## Domain context

- **Monitoring network:** 7 sensor nodes/platforms across North and South Bay, plus buoys, recording at 5-minute resolution (temperature, salinity, dissolved oxygen, turbidity, conductivity, pressure/depth).
- **Historical data:** bi-monthly grab samples (2021–2024) with nutrient measurements (NO₂+NO₃, DIN, Chl-a, Secchi depth) used for the nutrient FCM.
- **Forcing data:** daily rainfall and air temperature, tidal water-level records.
- **Documented events:** fish/seagrass die-off (September 2021), seagrass die-off (October 2022) — used as case studies in `dieoff_analysis.py` and `canal_stress_map*.py`.
- **Canal/outfall stress:** Miami River and Biscayne Canal inlets are tracked as potential nutrient/freshwater stress sources.

## Caveats

- Imputed data (`imputed_output/`) is never used as a training target in the observed-only validation pipeline (`trustworthy/`, `fcm_v2/`) to avoid leakage.
- FCM-learned edge weights represent learned statistical associations, not verified causal mechanisms; hindcast R² is inflated in-sample and FCM forecasts can lose to simple persistence baselines on held-out data — see [FCM/presentation_rundown.md](FCM/presentation_rundown.md).
