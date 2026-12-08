# Reproducing the research

Use Python 3.11 and the repository root as the working directory for all commands. See the [README](../README.md) for environment setup. Commands are separate so each stage can be inspected before running the next; stop if a command fails. Do not mix products from different source snapshots or station definitions.

## 1. Data and environment

```bash
python -m pip install -r requirements.txt
python -m pip freeze
git rev-parse HEAD
python -m scripts.datasets inventory --profile test
python -m scripts.datasets verify --profile test
```

The test profile is synthetic. The research profile includes raw inputs and observed-only outputs; full additionally requires imputed exports, checkpoints and FCM v2 outputs. Some source files are committed, but the registry is a directory-level inventory, not a guarantee of archive completeness. Once the required local directories are available:

```bash
python -m scripts.datasets inventory --profile full
python -m scripts.datasets verify --profile full
```

For an existing archived snapshot, restore its original manifest and **verify it before generating a replacement manifest**. See [dataset backup and restore](../datasets/README.md). Preserve original files, record any missing sources, and keep the manifest private. Inventory after a successful run to record generated artifacts as well.

## 2. Regenerate sensor exports if needed

Skip training if you have compatible, source-separated exports with the original observation flags and provenance manifest. If the archive already has validated daily targets and downstream products, later stages can consume them directly.

```bash
python -m pip install -r requirements-legacy.txt
python preprocess.py
python train.py --train
python train.py --impute --checkpoint checkpoints/best.pt
```

Preprocessing is an optional inspection run; training calls it internally. The checkpoint and `checkpoints/normaliser.pkl` must belong to the same training run, feature order and source graph as the export. Only load trusted checkpoint/pickle files. Preserve existing artifacts before rerunning these commands: they write to default local locations.

The source-separated path is the default. Older distance-merged exports cannot be unmerged reliably. Do not pass them off as current station-separated research data. The GNN uses retrospective windows and weather forcing; its reconstruction scores are not future-forecast scores.

## 3. Observed-only analysis

### A. Quality, continuous exposure forecasts and concept maps

```bash
python -m trustworthy.quality --input-dir imputed_output --out-dir trustworthy_outputs
python -m trustworthy.coverage_report
python -m trustworthy.backtest
python -m fcm_v2.evaluate
python -m fcm_v2.diagnostics
```

Inspect `station_audit.csv`, `sensor_events.csv`, `daily_targets.csv` and `backtest_exclusions.csv` in `trustworthy_outputs/`. The input directory name is historical: QC selects observed values using per-feature flags and never substitutes GNN reconstructions. Missing or false flags must not be fabricated. See [QC and baselines](../trustworthy/README.md) and [FCM v2](../fcm_v2/README.md).

### B. Threshold-specific onset and episodes

```bash
python -m trustworthy.regimes
python -m trustworthy.onset
python -m trustworthy.onset_uncertainty
python -m trustworthy.episode_dynamics
python -m trustworthy.episode_transitions --episodes trustworthy_outputs/episode_dynamics/episode_table.csv
python -m trustworthy.episode_survival
python -m trustworthy.environmental_gam
```

The onset study requires two previous eligible normal days at the relevant threshold; the later transition-warning study conditions on a currently non-Severe day. Do not combine their denominators. Episode survival is conditional on identifiable onsets. See [episodes](../trustworthy/EPISODE_DYNAMICS.md), [transitions](../trustworthy/EPISODE_TRANSITIONS.md), [survival](../trustworthy/EPISODE_SURVIVAL.md), and [GAM](../trustworthy/ENVIRONMENTAL_GAM.md).

Optional: pass `--exports-dir imputed_output` to episode_dynamics to produce measured subdaily episode details. The default daily analyses do not need this additional step.

### C. Environmental forcing experiment (optional)

```bash
python -m trustworthy.time_valid_forcing --forcing water_data/forcing_daily.csv
python -m trustworthy.onset_forcing --forcing water_data/forcing_daily.csv
```

Use the forcing CSV corresponding to the current snapshot. To rebuild it, run `python -m trustworthy.build_forcing` first; this may access NOAA services and change local caches/output. Preserve the original forcing file before rebuilding. Inspect provenance, availability timestamps and missingness. See [forcing and onset uncertainty](../trustworthy/ONSET_FORCING.md).

### D. Transition warnings and evaluation

```bash
python -m trustworthy.transition_warning
python -m trustworthy.warning_evaluation
python -m trustworthy.episode_warning_evaluation
python -m trustworthy.warning_burden
python -m trustworthy.warning_evaluation_figures
```

The first stage produces matched hindcast predictions; the others evaluate them against historical reference models and examine time-valid alert choices and distinct-event detection. Read the [transition model](../trustworthy/TRANSITION_WARNING.md) and [warning evaluation](../trustworthy/WARNING_EVALUATION.md) definitions before interpreting alert rates.

## 4. Inspect historical predictions

```bash
python -m trustworthy.warning_dashboard
python -m trustworthy.warning_dashboard --interactive --no-figures --no-snapshot
python -m trustworthy.warning_viewer
```

The viewer needs Tkinter and a graphical desktop; on Linux install the platform's Python Tk package if necessary. Windows users can also use the checked-in launcher. See [viewer documentation](../trustworthy/WARNING_DASHBOARD.md) for historical queries and exact station IDs. Use a recorded date, not necessarily today's date. A cached monthly hindcast and an as-of refit use different training cutoffs and are labeled separately.

## 5. Publication figures

```bash
python -m trustworthy.publication_figures --public-only --out trustworthy_outputs/publication_public
python -m trustworthy.publication_figures --out trustworthy_outputs/publication_figures
```

Use new or empty output folders. Public-only uses checked-in sources; full mode additionally requires the baseline, FCM v2, transition, survival and warning-evaluation artifacts from stages A–D. The optional survey and online basemap have separate provenance requirements. Inspect `manifest.json` and compare the plotted values and denominators to the paper. See the [figure inventory](../trustworthy/PUBLICATION_FIGURES.md).

Legacy scripts may expect the old merged node filenames or overwrite archived figures and weight matrices. Run those separately, with the appropriate historical inputs in a disposable checkout, only when reproducing the legacy analysis. Do not silently regenerate archived inputs to the publication builder.

## 6. Verification and troubleshooting

| Symptom | Check |
|---|---|
| Module not found | Activate the environment, run from the repository root, install the appropriate requirements file |
| Missing daily targets or hindcast files | Run the upstream stage, or restore the matching snapshot |
| Missing observation flags, duplicate timestamps | Resolve provenance or timestamp errors at ingestion; never manufacture flags |
| Empty/insufficient forecast cases | Check coverage, dates, feature availability and event-count exclusions |
| Figure output directory not empty | Choose another output directory; do not combine old and new runs |
| Viewer fails on a server | Use the command-line dashboard; GUI needs Tkinter and a desktop |
| Checkpoint mismatch | Restore the matching normalizer, checkpoint and source graph, or retrain |

Run all three test suites listed in the [README](../README.md). Synthetic CI does not prove real-data accuracy. For real-output regression checks, consult the dataset guide and run the relevant opt-in tests against your own verified snapshot. Record command arguments, random seeds, package versions and output hashes; retain the original outputs before any rerun.
