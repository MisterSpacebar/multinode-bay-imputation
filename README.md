# North Biscayne Bay water-quality research

**Multiple Pathways to Hypoxia in North Biscayne Bay: Environmental Drivers, Episode Dynamics, and Retrospective Risk Assessment**

Research code and reproducibility materials for a graduate capstone investigating low dissolved oxygen (DO), environmental associations, episode persistence and retrospective forecast skill in Biscayne Bay, Florida. The historical surface surveys cover 2021–2024; the continuous sensor analyses include 2025–2026 records. Individual stations and analysis periods have different coverage.

The aim is to understand environmental stress and assess what can actually be predicted from the available observations—not to deliver an operational warning system.

## Research workflow

| Component | Purpose | Evidence boundary |
|---|---|---|
| Spatio-temporal graph neural network (ST-GNN) | Reconstruct missing five-minute sensor measurements using graph attention and a GRU | Retrospective imputation, not future forecasting |
| Legacy fuzzy cognitive maps (FCMs) and event studies | Explore physical and nutrient associations and historical die-offs | Hypothesis generation; learned weights do not establish causation |
| Observed-only QC and FCM v2 | Derive measured daily exposure and compare direct-horizon models with simple baselines | Missing observations are never replaced with reconstructions for evaluation |
| Episode dynamics and survival | Characterize onset, duration, recovery, state transitions and censoring | Descriptive statistics conditional on observation coverage |
| Generalized additive models (GAMs) | Examine nonlinear temperature/salinity associations and held-out performance | Conditional associations, not causal effects |
| Markov and logistic risk models | Estimate historical 1-, 3- and 7-day severe-hypoxia risk; assess uncertainty and alert burden | Retrospective, chronological hindcasts; no validated live alerts |

```text
Raw sensor records --> ST-GNN training / export
                         |
                         v
                   Source-flagged exports
                      /              \
            Reconstructions      Measured values only
                   |                   |
          Exploratory analyses    QC + daily targets
                                       |
                    +------------------+-------------------+
                    |                  |                   |
               Baselines / FCM v2   Regimes / onset     Episode dynamics
                                                           |
                                                  State transitions
                                                   /             \
                                             Survival / GAM    Warning hindcasts
                                                                    |
                                                         Policy / episode evaluation
                                                                    |
                                                             Research viewer

Historical surveys + archived exploratory results + observed-only outputs
                              --> manuscript figures
```

## Quick start

Use Python 3.11 (the version used by the synthetic CI workflow). Run commands from the repository root.

```bash
git clone https://github.com/MisterSpacebar/multinode-bay-imputation.git
cd multinode-bay-imputation
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in macOS/Linux Bash. Then:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s trustworthy/tests -v
python -m unittest discover -s fcm_v2/tests -v
python -m unittest discover -s tests -p "test_dataset_registry.py" -v
python -m trustworthy.publication_figures --public-only --out trustworthy_outputs/publication_public
```

This path requires neither PyTorch nor the complete local research archive. It checks synthetic cases and renders the available checked-in figure sources. It does **not** reproduce all numerical results from the historical sensor archive. Use a new or empty figure output directory on subsequent runs.

## Choose a workflow

| Goal | Start here |
|---|---|
| Reproduce available figures or inspect results | [Publication figures](trustworthy/PUBLICATION_FIGURES.md) |
| Restore or verify the research data | [Dataset inventory](datasets/README.md) |
| Train the ST-GNN and export station series | [Reproduction guide](docs/REPRODUCING.md#2-regenerate-sensor-exports-if-needed) |
| Reproduce observed-only forecasts and episode results | [Reproduction guide](docs/REPRODUCING.md#3-observed-only-analysis) |
| Explore historical risks through the desktop GUI or CLI | [Warning viewer guide](trustworthy/WARNING_DASHBOARD.md) |
| Understand code, scientific definitions and limitations | [Methods and code map](docs/METHODS.md) |

## Repository layout

| Path | Role |
|---|---|
| `preprocess.py`, `model.py`, `train.py` | Sensor harmonization, graph construction, ST-GNN training and export |
| `trustworthy/` | Observed-only quality checks, daily targets, baseline forecasts, episodes, survival, GAMs, risk and warning evaluation |
| `fcm_v2/` | Observed-only, station-aware direct-horizon concept maps and diagnostics |
| `fcm.py`, `fcm_*.py`, `baseline_models.py`, `analyze.py` | Legacy exploratory modeling and retrospective diagnostics (not interchangeable with the observed-only pipeline) |
| `dieoff_analysis.py`, `north_bay_hypoxia.py`, `map_viz*.py`, `paper_figure.py`, `visualize.py` and related scripts | Historical event analyses, mapping and legacy figures |
| `analysis/`, `report/`, `visualizations/`, `multinode_visuals/`, `FCM/` | Archived analysis tables and graphics; not all results use the same station definitions or masks |
| `water_data/` | Sensor, survey and environmental forcing inputs; some files are checked in, but do not assume the checkout contains the complete research snapshot |
| `datasets/`, `scripts/datasets.py` | Dataset profiles, checksum inventory, verification and local restore tooling |
| `imputed_output/`, `checkpoints/`, `trustworthy_outputs/`, `fcm_v2_outputs/` | Generated local artifacts, ignored by Git |
| `presentations/`, `project_workflow/` | Historical presentation and development materials |
| `tests/`, `trustworthy/tests/`, `fcm_v2/tests/` | Synthetic regression tests |

## Interpreting the results

- DO exposure is measured in hours below 4 or 2 mg/L. Days below the default 95% valid-DO coverage requirement are unknown; qualifying incomplete days report lower bounds, not estimated full-day exposure.
- Stations are source-separated by default. Geographic proximity is a graph-neighborhood prior, not proof of hydraulic connectivity, instrument continuity or independent observations.
- Legacy seven-node figures describe historical merged graph nodes. Do not assume that count or identity applies to the current source-separated pipeline.
- Compare forecast scores on the same eligible cases and examine sample counts, exclusions and uncertainty. Overlapping risk windows are not independent events.
- Retrospective warning probabilities and alert thresholds are research prototypes, not calibrated operational guidance or bay-wide probabilities.

See [methods and code map](docs/METHODS.md), [observed-only analysis](trustworthy/README.md), and [FCM evidence boundaries](FCM/presentation_rundown.md) for details.

## Reproducibility and data handling

Record the Git commit, Python/package versions, input snapshot hashes, model parameters and generated outputs used in any reported result. The dependency file specifies compatible ranges, not an exact lockfile. Keep local manifests, unreviewed station-level predictions and private source data out of new commits. Existing tracked artifacts require their own provenance and redistribution review; a checksum does not establish scientific validity or permission to redistribute.

For academic use, identify the capstone title, repository URL, exact commit and relevant data sources. No new code or data license is asserted by this documentation.

