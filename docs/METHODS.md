# Methods and code map

This guide connects the scientific questions to implementation. Detailed method documents remain the authority for each stage's parameters and outputs.

## 1. Reconstruct missing measurements without confusing them with evidence

- [preprocess.py](../preprocess.py): map heterogeneous records to time × node × feature arrays, quarantine out-of-bounds values and build geographic neighborhoods. Source identity and graph adjacency are separate.
- [model.py](../model.py): encode observed sensor channels, masks, time and forcing; aggregate neighboring representations with graph attention; model temporal information with a GRU.
- [train.py](../train.py): train on windows with deliberately hidden observations; fit normalization on the training portion; export both reconstructed series and original observation masks. This is retrospective reconstruction.

The legacy FCM ([fcm.py](../fcm.py)) estimates directed lagged associations, including historical nutrient concepts. It uses older merged/interpolated inputs and is not a leakage-safe forecasting benchmark. See [FCM background](../FCM/presentation_rundown.md).

## 2. Define outcomes before modeling

[quality.py](../trustworthy/quality.py), [targets.py](../trustworthy/targets.py) and [events.py](../trustworthy/events.py) distinguish valid measured values, unavailable observations and sensor-quality flags. Local days in Miami can contain 23, 24 or 25 hours due to daylight saving time. The coverage denominator accounts for this.

DO is dissolved oxygen in mg/L. Daily exposure is the counted valid observation time below a specified threshold; at incomplete coverage it is a lower bound. Severe hypoxia is operationally defined here as at least one observed value strictly below 2 mg/L on an eligible day. The 4 mg/L threshold captures broader low-oxygen exposure. These are study definitions, not universal biological limits.

A plausible zero is not automatically deleted. A suspect sensor-quality flag is not proof of a sensor failure. Unknown days are not normal days, and a gap is not recovery.

## 3. Compare against honest references

[backtest.py](../trustworthy/backtest.py) evaluates persistence, historical mean and other historical predictors of daily hours below 4 mg/L. [fcm_v2/model.py](../fcm_v2/model.py) fits direct-horizon maps of lagged physical concepts using training pairs whose targets precede the issue date. [fcm_v2/evaluate.py](../fcm_v2/evaluate.py) builds chronological forecasts and [diagnostics.py](../fcm_v2/diagnostics.py) audits common cases, edge stability and uncertainty.

RMSE is the square root of mean squared prediction error (hours here); MAE is mean absolute error. A coefficient indicates an association within a fitted model, not a controlled physical effect. A model with fewer eligible cases may appear better merely because the available cases are easier: use paired dates and inspect exclusions.

## 4. Describe the dynamics of hypoxia

| Module | Role |
|---|---|
| [regimes.py](../trustworthy/regimes.py) | Threshold-specific onset, persistence, recovery, normal and unknown daily regimes |
| [onset.py](../trustworthy/onset.py) | Future onset windows and historical event-rate/logistic references |
| [episode_dynamics.py](../trustworthy/episode_dynamics.py) | Identify contiguous episodes; distinguish unknown onset/recovery boundaries |
| [episode_transitions.py](../trustworthy/episode_transitions.py) | Classify Normal/Moderate/Severe states and count consecutive eligible transitions |
| [episode_survival.py](../trustworthy/episode_survival.py) | Kaplan–Meier persistence, recovery hazard and Markov/Monte Carlo summaries |
| [environmental_gam.py](../trustworthy/environmental_gam.py) | Penalized nonlinear smooths for temperature/salinity and conditional recovery/severity comparisons |

Kaplan–Meier estimates the fraction of onset-defined episodes still persisting after a given duration, accounting for right censoring. Censoring means that the true recovery time is unknown, not that recovery occurred. GAM smooths model conditional nonlinear associations; they are not proof of a mechanism.

## 5. Evaluate retrospective event risks

[transition_warning.py](../trustworthy/transition_warning.py) estimates the probability of at least one Severe day in the next 1, 3 or 7 days, conditional on a currently eligible non-Severe state. It uses three model families: a station-informed Markov transition baseline, DO-history logistic regression and logistic regression with environmental covariates.

A Markov first-hit probability is not merely the probability of being Severe at the end of the horizon. It is one minus the probability of remaining in non-Severe states throughout the horizon. Monte Carlo samples trajectories from the fitted transition matrix; it does not introduce independent environmental information.

[warning_evaluation.py](../trustworthy/warning_evaluation.py) evaluates matched held-out probabilities against state-conditioned climatology and chooses cost-sensitive thresholds using earlier completed hindcast windows. [episode_warning_evaluation.py](../trustworthy/episode_warning_evaluation.py) separates distinct episode detection from the repeated positive windows produced by overlapping horizons. [warning_burden.py](../trustworthy/warning_burden.py) describes alert burden.

Brier score is mean squared probability error for a binary outcome; lower is better. The publication's Brier difference is reference score minus model score, so positive values favor the model. Block/cluster uncertainty intervals are approximate and do not eliminate dependence among overlapping windows or nearby stations.

The desktop viewer and dashboard consume these outputs; neither is a live monitoring system. No alert threshold, model ranking, or environmental predictor should be presented as operationally validated solely because a synthetic test or retrospective comparison succeeds.

## 6. Trace the paper's visuals

[publication_figures.py](../trustworthy/publication_figures.py) reads existing tables and graphics, validates required inputs, selects common forecast cases, and writes figures and a hash manifest. It does not retrain models or fill unavailable results with manuscript constants. [Publication figure documentation](../trustworthy/PUBLICATION_FIGURES.md) maps individual visuals to their data sources.

## Maintenance conventions

When editing scientific code, document why a mask, cutoff, time boundary or transformation exists, its units and assumptions, and the difference between descriptive and held-out calculations. Avoid comments that simply restate syntax. Keep historical exploratory products distinct from measured-only outputs. Any change to target definitions, time splits, thresholds, model selection or station identity is a scientific change and needs its own validation and result review.
