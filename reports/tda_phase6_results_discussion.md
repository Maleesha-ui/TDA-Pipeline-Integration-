# Phase 6 — Updated Results and Discussion

**Status:** Completed from saved phase reports and the frozen test registry.
**Paper integration:** This is the corrected results/discussion text for Phase 7 integration. The existing DOCX is intentionally unchanged in this phase.

## Reporting boundary

The evidence is presented in two distinct stages. Stage 1 is the base CSE NewsPredict project: event study, five-fold validation, feature ablations, and the one-time locked 2024–2025 test. Stage 2 is the TDA extension: five-fold validation and a finite feature-stability audit. The locked test was not used for Stage 2 and no TDA test performance is reported.

## Stage 1 — Base project

### Event-study results

The corrected event inventory contains 142 master events after seven exact duplicate records were removed. The event study evaluates 138 events in 128 clusters across 361 stocks. Counts differ because the master inventory, clustered events, and events with usable event-study observations are different populations.

For the reported `[0,+5]` event window, the pooled CAAR is negative, but the result is not robust across the study's inference methods:

| Event group | Events | Stock-event observations | CAAR (%) | BMP-FDR p | Cluster-FDR p | Placebo-FDR p |
|---|---:|---:|---:|---:|---:|---:|
| All political events | 138 | 20,785 | -0.2526 | 0.35784 | 0.31665 | 0.61149 |
| Government policy | 63 | 9,447 | -0.1190 | 0.38342 | 0.67130 | 0.80973 |
| Political arrest | 34 | 5,671 | -0.3488 | 0.02479 | 0.43281 | 0.67462 |
| Election | 41 | 5,667 | -0.3790 | 0.38342 | 0.43527 | 0.58015 |

The arrest estimate is significant under the reported BMP-FDR procedure alone, but not under cluster-FDR or placebo-FDR inference. It should therefore be described as method-sensitive rather than as a robust category effect. The overall and other category estimates are not statistically significant under these reported corrections. These findings do not establish that political events have no market effect; they indicate that the pooled evidence is not robust to the alternative inference procedures used here.

### Five-fold machine-learning validation

The five expanding-window folds cover validation origins from 2014 through 2023, with a five-session primary target and a configured purge of at least 21 sessions. The split helper's saved folds have a 22-session index distance from the latest training origin to the first validation origin. At `h=5`, the pooled validation file contains 45,457 out-of-fold stock-date outcomes.

The selected `Ensemble_XGBoost_HistGB` records MAE `0.033229`, RMSE `0.053001`, OOS \(R^2=0.012487\), and directional accuracy `52.824%` in the five-fold results. The historical-mean benchmark has OOS \(R^2=0\). This is a modest positive validation result, not strong predictive performance. The base project's hyperparameter search used these same five folds to select parameters, so these pooled figures are model-selection/CV evidence and can be optimistic after tuning; the locked test is the separate post-selection evaluation.

### Political-feature ablation

The base project's h=5 ablation holds the test rows fixed and compares market-only, market-plus-macro, category-specific political, and full political feature sets. Point estimates are mixed:

| Test feature set | OOS \(R^2\) | 95% CI for OOS \(R^2\) (chart artifact) | MAE | Directional accuracy |
|---|---:|---:|---:|---:|
| Market only (Set A) | 0.025706 | [-0.00818, 0.06437] | 0.031117 | 55.262% |
| Market + macro (Set B) | 0.025967 | [-0.01539, 0.06681] | 0.031061 | 56.038% |
| Set B + policy | 0.023735 | [-0.01238, 0.06109] | 0.031075 | 55.348% |
| Set B + arrest | 0.033409 | [-0.00221, 0.07138] | 0.030956 | 56.006% |
| Set B + election | 0.034240 | [0.00170, 0.07116] | 0.031025 | 54.131% |
| Full Set C | 0.033110 | See artifact note below | 0.031016 | 53.722% |

On the identical 9,283 test outcomes, full Set C improves OOS \(R^2\) by `0.007143` relative to Set B, but the paired 95% interval `[-0.01549, 0.03220]` includes zero. The paired tests likewise do not support an incremental political-feature benefit: Diebold–Mariano two-sided `p=0.5324`, Clark–West one-sided `p=0.1284`, Holm-adjusted DM `p=1.000`. The mean-error difference is only `-0.000045`. In the 1,049 test stock-date observations inside the defined event windows, Set B has OOS \(R^2=0.0973\) and directional accuracy `62.15%`, versus Set C's `0.0438` and `53.00%`; this subgroup comparison is descriptive and should not be generalized beyond that slice.

The defensible conclusion is that the full political feature set did not produce a statistically supported improvement over Market + Macro on the held-out test. Some individual ablation point estimates are higher, but they are not a consistent or multiplicity-robust result.

### Locked 2024–2025 test

The frozen test was executed once for five-session returns (`n=9,283`, `n_train=80,318`) using the saved commit `2eec963` and configuration hash `fd6b569a289b4944`. The champion ensemble's test results are:

- MAE `0.031016` and RMSE `0.044286` in decimal log-return units.
- OOS \(R^2=0.03311\), with the frozen registry's 95% interval `[-0.00035, 0.07052]`; the interval includes zero.
- Directional accuracy `53.722%` versus `50.436%` for the always-up reference. The paired test is nominally significant (`p=0.0199`), but this should be interpreted alongside the other tests and the model-selection process.
- The DM comparison with the expanding-mean benchmark has two-sided `p=0.0276` before correction and Holm-adjusted `p=0.1931`; the one-sided Clark–West result is `p=0.000531` (`p=0.003717` after the recorded Holm correction). These tests answer different comparison questions and should not be collapsed into a single claim of decisive superiority.
- The h=5 adaptive conformal intervals cover `77.93%` of outcomes for nominal 80% intervals and `95.02%` for nominal 95% intervals.

Tree models have positive test OOS \(R^2\) point estimates, but several model estimates have intervals spanning zero. The test evidence is compatible with modest forecasting skill during this specific 2024–2025 period; it is not evidence that political features caused the improvement or that the result generalizes to other periods.

## Stage 2 — TDA extension

### Five-fold comparison

The experiment adds 32 fixed-grid integrated \(H_1\) Betti features to the 73-feature `Set_C_Full` baseline. It compares all four model families on identical rows with complete continuous TDA windows: 37,347 validation stock-date rows across five folds. Each fold's filtration grid is fitted from its purged training rows only. The locked 2024–2025 test was excluded before TDA feature generation, fitting, comparison, and selection.

The pooled paired metric changes below are **TDA minus base**. Negative MAE/RMSE deltas favor TDA; positive OOS \(R^2\) and directional-accuracy deltas favor TDA. Confidence intervals are the recorded paired moving-block bootstrap intervals (1,000 replicates, 20 origin dates per block); the comparisons are exploratory and no multiple-comparison adjustment was applied.

| Model | Base MAE → TDA MAE | ΔMAE (95% CI) | ΔRMSE (95% CI) | ΔOOS \(R^2\) (95% CI) | ΔDirection (95% CI, pp) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.036445 → 0.036859 | +0.000413 [-0.000023, +0.000948] | +0.001489 [+0.000073, +0.003374] | -0.0561 [-0.1363, -0.0026] | -0.519 [-0.984, -0.051] |
| RBF-SVR (Nyström) | 0.034712 → 0.034986 | +0.000274 [+0.000169, +0.000381] | +0.000180 [+0.000061, +0.000318] | -0.0066 [-0.0119, -0.0023] | -0.244 [-1.007, +0.389] |
| Random Forest | 0.035131 → 0.035046 | -0.000085 [-0.000239, +0.000056] | -0.000074 [-0.000282, +0.000095] | +0.0027 [-0.0034, +0.0103] | -1.730 [-2.643, -0.862] |
| XGBoost | 0.035095 → 0.034885 | -0.000209 [-0.000346, -0.000068] | +0.000070 [-0.000171, +0.000302] | -0.0026 [-0.0107, +0.0066] | -0.118 [-0.733, +0.435] |

The evidence is mixed, not a consistent TDA gain. XGBoost has a small pooled MAE reduction, but its RMSE, OOS \(R^2\), and directional-accuracy intervals include zero. Random Forest's MAE/RMSE changes are also inconclusive while directional accuracy falls. Nyström SVR worsens on MAE, RMSE, and OOS \(R^2\); Linear Regression worsens on RMSE and OOS \(R^2\). All four models have negative pooled OOS \(R^2\) relative to their fold training-mean benchmark on the common-window sample. No result justifies selecting TDA as a generally superior feature set.

### Stability audit

The Phase 3 audit tested 1,000 perturbed training windows in each of the five folds using that fold's saved training-only grid. After correcting the aggregate bound to account for unmatched bars on both diagram sides, all 5,000 sampled checks passed again. The largest observed integrated-Betti feature-vector \(L_1\) change was `0.00163614`; the largest recalculated bound was `0.02076463`. No finite \(H_1\) death exceeded the shared filtration cutoff; right-censored intervals remain censored as persistence observations and are clipped to the grid endpoint only for finite-domain feature integration.

This is finite numerical evidence for the implemented feature calculations under the stated input perturbations and filtration. It is not a proof of a general stability theorem, does not verify the supplied abstract's separate bound, and does not bound changes in predictions or forecast errors. Feature stability and forecast usefulness are distinct claims.

## Cross-artifact reconciliation required for Phase 7

The registry records two Set C rows: the selected `Ensemble_XGBoost_HistGB` champion has a 95% OOS-\(R^2\) interval of `[-0.00035, 0.07052]`, while `Ablation_Ensemble_Set_C_Full` has `[-0.00028, 0.06991]`. Chart 11's Set C row matches the latter ablation-model interval; both rows have the same point estimate (`0.03311`). This is a model-row distinction, not evidence that the point estimate changed. In Phase 7, keep the champion interval with the champion result and label the ablation interval as the ablation-model result. The `reports/gates/gate_10_11_test_and_stats.md` report is the run summary for the one-time frozen test.

Use the corrected five-fold TDA results and 5,000-window stability audit from `reports/tda_phase2_comparison.md` and `reports/tda_phase3_stability_report.md`. Do not carry forward the earlier fold-5-only TDA metrics or its 40-window-only stability audit as current findings.

## Overall discussion and conclusion

The results support a cautious, staged conclusion. First, the event study's negative pooled `[0,+5]` CAAR is not significant under the reported corrected inference methods; an isolated BMP-FDR arrest result is not confirmed by cluster or placebo inference. Second, the base forecasting system achieves modest positive performance on the locked 2024–2025 period, but the champion's OOS-\(R^2\) interval includes zero and the apparent gain over the historical mean is sensitive to the comparison and multiplicity correction. Third, the political-feature ablation does not show a statistically supported full-Set-C improvement over Market + Macro. Finally, the TDA extension passes a large finite feature-stability audit but does not yield consistent predictive gains across models or metrics.

Accordingly, the paper should present political features and TDA as research extensions whose incremental predictive value remains unconfirmed in this evaluation. It should avoid claiming that the stability audit proves forecast robustness, that the TDA model was tested on 2024–2025, or that a single favorable MAE/CAAR point estimate establishes a general effect. Data-source and CV-tuning limitations documented in `reports/tda_phase5_reproducibility.md` should remain visible in the final discussion.

## Evidence files

- Event study: `reports/v2_phase4_event_study.json`; event counts: `reports/v2_phase3_events.json`.
- Five-fold base validation and feature ablations: `reports/v2_validation_metrics.csv`.
- Frozen test and ablation inference: `results/registry.json`, `results/final_test_run_lock.json`, `reports/gates/gate_10_11_test_and_stats.md`, and `reports/figures_v2/chart_11_ablation_data.csv`.
- TDA five-fold comparison: `reports/tda_phase2_comparison.md`, `reports/tda_validation_metrics.csv`, and `reports/tda_regime_metrics.csv`.
- TDA stability: `reports/tda_phase3_stability_report.md` and `reports/tda_phase3_stability_verification.json`.
