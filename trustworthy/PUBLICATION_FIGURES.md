# Publication figures and manuscript alignment

This package renders figures for *Multiple Pathways to Hypoxia in North Biscayne Bay: Environmental Drivers, Episode Dynamics, and Retrospective Risk Assessment*. It consumes existing analysis products and does not train models, change eligibility, reconstruct observations, or optimize alert thresholds.

## Reproduce

From the repository root, install the same numpy, pandas and matplotlib dependencies as the trustworthy CI workflow.

```bash
python -m trustworthy.publication_figures --public-only --out trustworthy_outputs/publication_public
python -m trustworthy.publication_figures --out trustworthy_outputs/publication_figures
python -m unittest discover -s trustworthy/tests -p test_publication_figures.py -v
```

The full build requires the real local outputs from the episode transitions, survival, FCM v2 evaluation, trustworthy backtest and warning evaluation pipelines. See their respective README/phase documents. The output directory must be empty or new. No approximate manuscript constants are substituted for unavailable data. Public-only mode deliberately omits all observed-only result figures requiring local exports. Figures are exported in 300 dpi PNG, PDF and SVG; existing raster figures are copied as-is and not artificially upscaled. A JSON manifest records input and output hashes and selected plotted aggregates. Inspect the manifest and visually review each figure before publication. Keep outputs under the ignored trustworthy_outputs directory until disclosure review; do not commit raw predictions, station-level data or deployment records.

## Figure inventory

| Manuscript figure | Output basename | Source and status |
|---|---|---|
| 1 | seasonal_maps | Existing report/paper_seasonal_maps.png; historical surface samples and legacy sensor aggregates. Audit observation mask availability before claiming observed-only. |
| 2 | coverage_heatmap | Existing multinode_visuals/02_coverage_heatmap.png; legacy graph nodes, not daily eligibility |
| 3 | environmental_pathways | Conceptual diagram; hypothesized mechanisms, not estimated causal effects |
| 4 | nutrient_associations | analysis/fcm_weights_nutrient.csv; fixed selection of eight directed weights, also in manifest |
| 5 | event_anomalies | analysis/dieoff_anomalies.csv; two event-month standardized anomalies, redrawn; original heatmap copied separately |
| 6 | event_spatial | Existing visualizations/17a_dieoff_spatial_basemap.png; audit attribution and station aggregation before submission |
| 7 | transition_matrix | Local transition_matrix_pooled.csv; counts and row probabilities validated |
| 8 | markov_first_hit | Same local matrix; analytical full-sample first-hit probabilities, not held-out predictions |
| 9 | exposure_forecast | Local FCM and baseline predictions; intersection of the four named models at horizon seven |
| 10 | warning_tradeoff | Local episode_policy_summary.csv; one-to-one credited onset detection and chronological alert burden for both models and three cost ratios |
| Recommended additional | episode_survival | Local survival_curves.csv; pooled Kaplan–Meier steps and censor marks, conditional on identifiable onsets |
| Recommended additional | brier_skill | Local brier_comparisons.csv; paired state-climatology minus model Brier difference with approximate cluster intervals; positive favors model |

The four-model exposure intersection may differ from the all-available-model intersection or individual pairwise bootstrap comparisons. Reconcile denominators and reported errors rather than assuming the archived 473 cases describe every intersection. The warning plot does not connect policy points into curves, use an unverified random-alert diagonal, or mix raw risk-ranked detection with one-to-one credited policy detection. It is not an equal-burden comparison. The Brier intervals are exploratory and do not address all spatial/temporal dependence.

## Manuscript corrections to verify

At base commit 42d6e12141878234fe12cc9aedf748558e09b7b0, the selected nutrient weights in the checked-in matrix are +0.4301, +0.4238, +0.1441, +0.4839, +0.4050, +0.3486, +0.4003, −0.3177 (in manuscript Table II order). These differ from the manuscript values. If an alternate archived fit is intended, supply its matrix and provenance; otherwise use the checked-in matrix for both table and figure. The physical matrix shows Water Temp → ODO (mg/L) −0.1877 and Water Temp → ODO (%Sat) +0.0630, not negative for both. September 2021 salinity anomaly is only −0.051; avoid describing substantial event-wide freshening without site-specific evidence. October 2022 NH4 and DIN anomalies are +0.855 and +0.466; individual station maxima are distinct from pooled anomalies.

The current manuscript gives no quantitative held-out Brier or GAM result despite describing both methods. Retrieve the real local paired scores, denominators, and intervals before making comparative claims. Add the survival figure to the main text; consider moving the analytical Markov first-hit plot and graph coverage to supplementary material. The seasonal map generator only masks unobserved data if an observed column exists, so the current raster cannot by itself certify observed-only medians. Verify spatial basemap credits and map readability at final column width. No journal-specific formatting is assumed.

This PR deliberately does not edit the manuscript itself or publish any local-data figure; the uploaded manuscript is not tracked in the repository.
