# Extra appendix figures

Independent supplementary assets for the North Biscayne Bay manuscript. Existing publication plots and the primary workflow are unchanged. SVG files are vector artwork; use Inkscape's Export PDF or `inkscape input.svg --export-filename=output.pdf` for LaTeX. Keep these separate from the main-text figures.

| Figure | Basis |
|---|---|
| gnn_architecture | Simplified architecture and illustrative scalar example |
| ridge_regularization | Illustrative one-coefficient ridge objective |
| fcm_activation / fcm_propagation | Sigmoid and selected actual nutrient weights (analysis/fcm_weights_nutrient.csv), illustrative inputs |
| recovery_link | Mathematical logistic and complementary log-log links |
| markov_state_occupancy | Archived Table D1 counts [[265,68,4],[59,311,59],[7,48,282]], Severe origin, row-normalized, fixed full-sample matrix |
| monte_carlo_convergence | Fixed same matrix, Moderate origin, H=3; 100,000 paths; LCG seed 2026, update s=(1664525*s+1013904223) mod 2^32; one uniform per transition, first-hit counted once; approximate normal sampling envelope, not matrix uncertainty |
| brier_loss | Binary mathematical loss |

The figures use the archive described in the manuscript and trustworthy/EPISODE_SURVIVAL.md, not current independently validated forecasts. Analytical 3-day Moderate first-hit probability: 0.317422824. Simulation checkpoints: [[100,0.3],[200,0.31],[500,0.304],[1000,0.304],[2000,0.3075],[5000,0.3196],[10000,0.3191],[20000,0.319],[50000,0.31898],[100000,0.31848]]. Figure 7 already covers empirical survival; no redundant plot is added.

## Local-only empirical plots

Run `python report/extra_figures/render_local.py --gam PATH_TO_gam_smooth_effects.csv --predictions PATH_TO_hindcast_predictions.csv --hazard PATH_TO_recovery_hazard.csv --risk PATH_TO_recovery_risk_days.csv` from the root (all input flags optional; specify hazard and risk together). The script writes into ignored trustworthy_outputs/extra_figures by default. Do not commit raw station-level exports. Existing GAM exports are conditional curves without uncertainty bands; no fabricated bands are added. Reliability uses matched observed-only cases among available requested models, fixed equal-width bins, and bin counts; not a formal calibration test. Recovery surface uses pooled baseline cloglog coefficients and masks unsupported duration/exposure bins, not a GAM surface. No fitting is repeated.
