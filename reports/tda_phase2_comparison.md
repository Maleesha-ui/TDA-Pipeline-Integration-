# Phase 2 — Five-fold TDA comparison

**Status:** Complete. The locked 2024–2025 test partition was excluded from
TDA feature generation, training, validation, and model comparison.

## Design and leakage controls

- Forecast target: five-session log return (`h=5`).
- Compared the same four fixed model families on the 73-feature `Set_C_Full`
  baseline and the 105-feature `Set_C_Full_Plus_TDA` set.
- The 32 TDA predictors are fixed-grid integrated H1 Betti-curve features from
  60 consecutive one-session adjusted-log-return intervals (`d=2`, `tau=1`).
- Each walk-forward fold fitted its own 32-bin filtration grid using purged
  training rows only. Training and validation comparisons use the same rows
  with a complete continuous TDA window; discontinuous windows are excluded
  from both feature-set variants.
- Each fold retained the configured 22-session purge gap. No validation fold
  was used for hyperparameter tuning or feature/model selection.
- Paired 95% confidence intervals use 1,000 moving-block bootstrap replicates,
  resampling 20 consecutive origin dates within each fold. The fold-5 crisis
  and recovery periods are also reported separately. These are exploratory
  intervals; no adjustment for multiple comparisons was applied.

## Fold coverage and filtration grids

| Fold | Validation regime | Common train rows | Common validation rows | Training-only grid maximum |
|---:|---|---:|---:|---:|
| 1 | 2014–2015 transition | 20,944 | 7,291 | 0.19497950 |
| 2 | 2016–2017 IMF EFF | 28,238 | 6,597 | 0.18379887 |
| 3 | 2018 crisis / 2019 elections | 34,845 | 6,541 | 0.17338605 |
| 4 | 2020–2021 COVID-19 | 41,320 | 8,524 | 0.16797628 |
| 5 | 2022 crisis / 2023 recovery | 49,792 | 8,394 | 0.18117451 |

The five folds contribute 37,347 common validation stock-date rows. Counts
refer to rows with valid five-session targets and complete continuous TDA
windows, not to the full validation panel.

## Pooled validation results

Metric deltas are **TDA minus base**; negative MAE/RMSE and positive OOS R² or
directional-accuracy deltas favor the TDA-augmented model. Return errors and
their deltas are in decimal log-return units. Directional-accuracy changes are
percentage points. OOS R² is relative to each fold's training-mean benchmark.

| Model | MAE base → TDA | ΔMAE [95% CI] | ΔRMSE [95% CI] | ΔOOS R² [95% CI] | Δdirection [95% CI, pp] |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.036445 → 0.036859 | +0.000413 [−0.000023, +0.000948] | +0.001489 [+0.000073, +0.003374] | −0.0561 [−0.1363, −0.0026] | −0.519 [−0.984, −0.051] |
| RBF-SVR (Nyström) | 0.034712 → 0.034986 | +0.000274 [+0.000169, +0.000381] | +0.000180 [+0.000061, +0.000318] | −0.0066 [−0.0119, −0.0023] | −0.244 [−1.007, +0.389] |
| Random Forest | 0.035131 → 0.035046 | −0.000085 [−0.000239, +0.000056] | −0.000074 [−0.000282, +0.000095] | +0.0027 [−0.0034, +0.0103] | −1.730 [−2.643, −0.862] |
| XGBoost | 0.035095 → 0.034885 | −0.000209 [−0.000346, −0.000068] | +0.000070 [−0.000171, +0.000302] | −0.0026 [−0.0107, +0.0066] | −0.118 [−0.733, +0.435] |

All pooled models had negative OOS R² relative to the fold-specific
training-mean benchmark on this common-window sample. Adding TDA significantly
increased the pooled MAE and RMSE for the Nyström SVR, and decreased
directional accuracy for Random Forest. XGBoost had a small paired MAE
improvement, but no corresponding significant improvement in RMSE, OOS R², or
directional accuracy. Linear Regression's OOS R² and directional accuracy
declined; its pooled MAE interval included zero.

Effects varied by fold rather than showing a stable benefit. For example,
Linear Regression improved in fold 1 but its MAE increased in folds 2–4;
XGBoost's MAE improvement was clearest in folds 3–4, while its pooled RMSE and
OOS R² intervals included zero. In the fold-5 year split, Nyström SVR's 2022
MAE increase was positive under the paired interval, while its 2023 interval
included zero. This regime split is exploratory and does not support selecting
a model or claiming a general regime effect.

## Stability verification

The numerical stability audit was recomputed on the same 40 training windows
per fold and the same fold-specific filtration grids, using the corrected
aggregate that accounts for unmatched bars on both diagram sides. **All
200/200 sampled checks passed.** Across folds, the largest observed feature
L1 change was `0.0012819321`; the largest recalculated bound was
`0.0191988665`. These finite sampled checks are not a proof of a general
theorem or of forecast stability.

## Conclusion and limitations

The five-fold rerun does not show a consistent predictive advantage from
adding the 32 TDA features. There is a small pooled XGBoost MAE gain, but other
metrics and models are mixed or unfavorable, and performance changes across
folds. The results are validation evidence on the subset with complete
continuous windows only; they must not be presented as held-out 2024–2025 test
performance. No TDA model was selected using the locked test data.

The fold metrics and paired intervals are in
[`tda_validation_metrics.csv`](./tda_validation_metrics.csv) and
[`tda_regime_metrics.csv`](./tda_regime_metrics.csv). Full fold grids, counts,
model specifications, and pooled comparisons are in
[`tda_experiment.json`](./tda_experiment.json); the per-fold sampled checks are
in [`tda_stability_audit.json`](./tda_stability_audit.json). The research paper
has not been revised in this phase.
