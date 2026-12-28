# Phase 5 — Reproducibility and Methodology Appendix

**Status:** Completed from repository code, configuration, and saved outputs.
**Evidence snapshot:** 27 December 2026.
**Scope:** CSE NewsPredict v2 data preparation and the Phase 2/3 TDA extension.
**Important constraint:** The local `stock-data/` directory contains only `.gitkeep`; the original price archives are not present. Existing processed `data/v2/` Parquet files are present, so the recorded TDA experiment can be rerun against those prepared inputs, but the complete raw-to-results rebuild cannot currently be repeated from this checkout.

## 1. Data sources, periods, and availability

| Data | Repository input and period | Evidence / local availability |
|---|---|---|
| CSE equity prices | Four annual ZIP archives expected under `stock-data/`, covering 1991–2025; the v2 analysis retains records from 2000-01-03 through 2025-12-31. | The archive names are recorded in `reports/v2_phase1_audit.json`; the local `stock-data/` folder is empty apart from `.gitkeep`. The prepared `data/v2/cleaned_stock_data.parquet` is present. The repository does not identify a separate vendor or acquisition URL for these historical files. |
| CSE indices and market statistics | `07Market Indices - Daily.xls` (ASPI 1985–2025), `11Market Statistics-Daily.xls` (1994–2025), and `10Market Ratios - Daily.xls` (1996–2025). | These inputs are also expected under `stock-data/` and are not present locally. The saved audit reports 9,772 unique ASPI dates after one duplicate date was removed and 6,198 CSE trading sessions from 2000 through 2025. |
| Political events | `events-data/Master_Events.csv`, `Elections.csv`, `Government_Policies.csv`, and `Sri_Lanka_Events_CSE_2000_2025.xlsx`; the master inventory spans 2000-02-14 to 2025-02-17. | These four files are present. Master event rows include source names/URLs, source quality, and verification-status fields. The pipeline uses the supplied inventory; it does not independently refetch and re-verify the cited web pages. |
| Prepared v2 inputs and outputs | `data/v2/` includes the trading calendar, cleaned stock panel, aligned events, event-study impacts, feature panel, and TDA outputs. | Present locally. These prepared files allow downstream reproduction without the absent raw price archives, provided their provenance is accepted. |

The cleaning audit records 1,258,679 parsed stock rows, then removes non-equity security types, duplicate `(date, stock_symbol)` rows, and dates not found on the CSE calendar. The resulting panel contains 1,234,429 rows across 397 equity symbols and 372 company codes. The frozen research universe contains 20 symbols.

## 2. Cleaning, corporate actions, and adjusted prices

The v2 stock cleaner reads annual CSE price archives with several layout-specific parsers, maps rows to the trading-session calendar, keeps ordinary voting (`N`) and non-voting (`X`) ordinary shares with subtype `0000`, and removes duplicate symbol-date keys. It preserves source-file names in the cleaned panel and records cleaning counts in `reports/v2_phase2_cleaning.json`.

The `adj_close` series applies backward price adjustment for documented share splits parsed from `05Sub Division (Share Splits).xls`. For each effective date, the cleaner applies the old-to-new share ratio to prices before the split when the observed price series indicates the raw split discontinuity; adjusted volume is divided by the same factor. The split adjustment log is `reports/v2_split_adjustment_log.csv`. A saved check for JKH on 2024-11-06 reports an unadjusted log return of `-2.3049` and a split-adjusted log return of `-0.0024`.

This is **split-adjusted price return**, not a total-return series: dividend reinvestment is not part of `adj_close`. Other corporate-action tables are not equivalent to the split adjustment applied here. The CSE v2 target at horizon \(h\) is

\[
y_{t,h} = \log\left(\frac{\mathrm{adj\_close}_{t+h}}{\mathrm{adj\_close}_{t}}\right),
\]

where \(t+h\) is the \(h\)-th subsequent CSE trading session, not \(h\) calendar days.

## 3. Political-event verification and alignment

The event audit starts with 149 date-only records. Seven explicitly mapped exact semantic duplicates are removed, leaving 142 master events on 141 unique event dates. They form 131 event clusters; the event-study eligibility filters yield 138 evaluated events in 128 clusters across 361 stocks. Those counts describe different stages and should not be conflated.

The inventory carries source and verification metadata for each event, but the pipeline does not automate source-page verification. Event categories are standardized as government policy, political arrest, or election; election type/stage is assigned from the supplied event fields and title text. The primary alignment is conservative Rule B: the event's \(t_0\) is the first CSE trading session whose date is **strictly after** the event date. This is used because the inventory has no intraday publication timestamps. Events that land after the final available calendar session are omitted. Events with \(t_0\) at most three sessions after the preceding event are grouped into a cluster by the implementation.

At forecast origin \(t\), political features only include events available by the next-session opening under that date-only convention. Completed event-window CAR summaries require the `[0,+5]` event window to have completed by \(t\). Upcoming-election features are permitted only for an election result date paired with a preceding announcement/dissolution event. The exact feature availability rules are implemented in `src/v2/feature_engineering.py`.

## 4. Stock selection and frozen universe

The selection is recorded as frozen on 2026-11-25 and uses training-period events only. An event is eligible for selection only if its `t0` leaves the full 21-session event window within the training end date of 2021-12-31. The 52-stock qualified universe must satisfy all of these filters:

- At least 30 training events total and at least five in each of the three categories.
- Median event-estimation coverage of at least 70 traded sessions.
- Median daily turnover of at least LKR 500,000.
- At least 150 observed trading days in 2020–2021.

For each category, the sensitivity score equally averages the 95%-winsorized mean absolute standardized CAR for `[0,+1]` and `[0,+5]`. The three category scores then receive equal weight in the primary composite score. The top 20 are fixed in `config/frozen_top20_stocks.yaml`; they are not reselected using validation or test performance. The file also records ranking-robustness comparisons under alternative weights.

## 5. Feature construction and target timing

The frozen 20-stock panel contains 91,897 rows from 2000-02-03 to 2025-12-31. The full `Set_C_Full` baseline has 73 predictors: stock technical/return features, market and macro features, and causal political-event features. Stock-level histories are reindexed to the full trading-session calendar before calculating lags, targets, and rolling features. The base target horizons are 1, 2, 5, 10, and 21 sessions; the primary TDA comparison uses `target_ret_5`.

Features use observations available at the close of origin session \(t\), for a forecast made before session \(t+1\). The `data/v2/ml_panel.parquet` has 73,342 training rows (through 2021), 9,144 validation rows (2022–2023), and 9,411 locked-test rows (2024–2025). Fold preprocessing such as median imputation and standardization is fitted within each training fold in the model pipeline.

## 6. Chronological validation and test protection

`config/splits.yaml` specifies:

- Training period: 2000-01-03 through 2021-12-31.
- Validation period: 2022-01-01 through 2023-12-31.
- Locked test period: 2024-01-01 through 2025-12-31.
- Five expanding-window validation folds spanning 2014–2023.
- No shuffling and a configured purge/embargo of at least 21 sessions.

The split helper uses the maximum of the configured purge, requested purge, and forecast horizon, then sets the last training session at least one additional index step before the gap boundary. The saved folds therefore report a 22-session index distance between the maximum training session and the first validation session. The leakage audit records a minimum of 22 and reports that its implemented checks passed.

For the TDA experiment, each fold uses only its purged training keys to fit the filtration grid. The base and augmented models use the same rows with valid continuous 60-return windows. The five validation folds contain 37,347 common stock-date rows in total. The 2024–2025 test partition is removed before TDA feature generation and is not used for model selection, tuning, confidence intervals, or the Phase 3 stability audit.

The base project's saved hyperparameter-search artifacts show six Optuna trials per family on the same five h=5 walk-forward folds. Consequently, those folds are used for tuning and should be described as model-selection/CV evidence rather than an untouched post-selection estimate. The locked test is the separate final holdout. This tuning procedure is distinct from the Phase 2 TDA comparison, which compares the documented fixed model specifications below and does not tune them against the validation folds.

## 7. TDA configuration and calculation

`config/tda.yaml` records the experiment settings:

| Setting | Value |
|---|---:|
| Return-window length | 60 consecutive one-session returns |
| Takens dimension / delay | \(d=2,\ \tau=1\) |
| Betti-curve bins | 32 |
| Training-distance quantile for grid maximum | 0.995 |
| Per-stock training-origin stride for grid fitting | 63, plus final eligible origin |
| TDA parallel jobs | 4 |
| Primary forecast horizon | 5 sessions |
| Nyström components | 128 |
| Paired bootstrap replicates / block length | 1,000 / 20 origin sessions |
| Phase 2 stability samples | 40 per fold |
| Phase 3 stability samples | 1,000 per fold |
| Stability input perturbation | \(\epsilon=10^{-4}\) |

For each fold, the grid fitter samples continuous windows from that fold's purged training rows, embeds each 60-return window into 59 two-dimensional delay points, computes the positive finite Euclidean pair distances, and takes their 99.5th percentile as the grid maximum. It creates 33 equally spaced edges (32 bins) between zero and that maximum. The same final edge is passed as the Vietoris–Rips `H1` cutoff and used as the feature integration endpoint. Intervals still alive at the cutoff are clipped at that endpoint when their bin integrals are calculated. Any window crossing a missing CSE session is invalid.

The 32 integrated \(H_1\) Betti features are appended to the same 73 baseline features, giving 105 augmented predictors. The feature grid is fitted separately within each fold; validation data do not fit it.

### TDA comparison model specifications

All four models are fitted to each feature set and each fold; no TDA-specific hyperparameter search is performed.

| Model | Preprocessing and fixed specification |
|---|---|
| Linear Regression | Median imputation, `StandardScaler`, ordinary least squares. |
| RBF-SVR (Nyström) | Median imputation, `StandardScaler`, RBF Nyström map with 128 components and seed 42, then `LinearSVR(C=1.0, epsilon=0.01, max_iter=5000, random_state=42)`. |
| Random Forest | Median imputation; 120 trees, `max_depth=8`, `min_samples_leaf=50`, `max_features=0.5`, seed 42, 4 jobs. |
| XGBoost | Median imputation; 120 trees, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=10`, `reg_lambda=10`, squared-error objective, histogram method, CPU, seed 42, 4 jobs. |

The paired confidence intervals resample 20 consecutive origin dates within folds for 1,000 replicates. The experiment uses seed 42 with deterministic offsets by model/fold/scope for bootstrap runs. The Phase 3 audit perturbs training-window returns with its recorded deterministic seed and uses the fold-specific saved grids. The finite audit is not a proof of a general theorem or a bound on forecast changes.

### Base-model h=5 tuning record

The separate base v2 tuning code uses a seeded Optuna TPE sampler (`seed=42`), six trials per family, and maximizes pooled h=5 walk-forward OOS \(R^2\). The saved checkpoints list these selected settings; they are **not** the fixed hyperparameters used in the TDA comparison above.

| Family | Saved selected parameters |
|---|---|
| Ridge | `alpha=7701.7983` |
| Random Forest | `n_estimators=100`, `max_depth=6`, `min_samples_leaf=145`, `max_features=0.5928` |
| Extra Trees | `n_estimators=80`, `max_depth=5`, `min_samples_leaf=155`, `max_features=0.4196` |
| HistGradientBoosting | `max_iter=146`, `max_depth=3`, `learning_rate=0.01836`, `min_samples_leaf=92`, `l2_regularization=5.9546` |
| XGBoost | `n_estimators=82`, `max_depth=3`, `learning_rate=0.02142`, `subsample=0.7368`, `colsample_bytree=0.7926`, `reg_lambda=9.0939`, `min_child_weight=87` |
| LightGBM | `n_estimators=108`, `num_leaves=20`, `max_depth=4`, `learning_rate=0.01832`, `subsample=0.7836`, `colsample_bytree=0.4697`, `reg_lambda=11.9966`, `min_child_samples=92` |
| CatBoost | `iterations=152`, `depth=5`, `learning_rate=0.01553`, `l2_leaf_reg=73.5966`, `border_count=64` |

Full trial records are in `reports/v2_optuna_trials.csv`; individual selected-parameter checkpoints are in `models/v2/checkpoints/`.

## 8. Python and package environment

The project's active virtual environment is Python **3.12.10** on Windows. The following installed versions were observed in that environment for this Phase 5 snapshot:

| Package | Version |
|---|---:|
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.5.0 |
| Ripser | 0.7.1 |
| PyArrow | 26.0.1 |
| joblib | 1.6.0 |
| PyYAML | 6.0.5 |
| python-calamine | 0.11.0 |
| Optuna | 5.1.0 |
| LightGBM | 4.7.0 |
| CatBoost | 1.2.10 |

`requirements.txt` specifies minimum versions rather than an exact lock. The direct Optuna, LightGBM, and CatBoost dependencies have been added because `src/v2/modeling_and_tuning.py` imports them. The package table is a snapshot of the current venv, not proof that the original saved experiment was produced with these exact versions: `reports/tda_experiment.json` does not embed package versions or a source commit.

The TDA experiment artifact records configuration hash `0a09396826327568`, settings, folds, and model specifications. Its Phase 2 stability sample setting is 40 windows per fold; the later Phase 3 audit uses the separately configured 1,000-window setting. Do not interpret the Phase 2 setting as the expanded Phase 3 sample count.

## 9. Reproduction procedure

### Rerun the TDA comparison from prepared v2 data

From the repository root, with the prepared files under `data/v2/`:

```powershell
.\.venv\Scripts\python.exe -m src.v2.tda_experiment
.\.venv\Scripts\python.exe -m scripts.run_tda_phase3_stability
```

The first command writes the fold features, validation predictions, metrics, and Phase 2 audit. The second uses the saved fold grids for the 1,000-window-per-fold Phase 3 verification.

### Rebuild v2 data from raw files

First restore the full CSE stock archives and market/corporate-action workbooks into `stock-data/`. The project has no working download URL in the README, so the raw files must be obtained from the study's data custodian and their provenance/licensing recorded. Then run the v2 modules in dependency order:

```powershell
.\.venv\Scripts\python.exe -m src.v2.stock_cleaning
.\.venv\Scripts\python.exe -m src.v2.event_alignment
.\.venv\Scripts\python.exe -m src.v2.event_study
.\.venv\Scripts\python.exe -m src.v2.stock_selection
.\.venv\Scripts\python.exe -m src.v2.feature_engineering
.\.venv\Scripts\python.exe -m src.v2.modeling_and_tuning
.\.venv\Scripts\python.exe -m src.v2.tda_experiment
.\.venv\Scripts\python.exe -m scripts.run_tda_phase3_stability
```

Install the declared dependencies first with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. The top-level `pipeline.py --step all` invokes the older `src/` pipeline, not this v2 module sequence, and should not be presented as the command that regenerates the v2/TDA evidence.

## 10. Reproducibility limitations and next-paper-use notes

1. The raw stock archives and market workbooks are absent from this local checkout. The full cleaning and adjusted-price derivation cannot be independently rerun until these exact source files are restored.
2. The event inventory is present and includes source/verification fields, but automated source re-verification, an acquisition log, and data checksums are not part of the v2 pipeline.
3. `requirements.txt` is range-based rather than a lockfile; the installed-version table is a current environment snapshot. The saved TDA experiment records a config hash but not its commit SHA or package snapshot.
4. The base model-selection metrics reuse the five folds used for hyperparameter search. Treat them as tuning/CV evidence, not an untouched post-selection estimate. The locked 2024–2025 test remains a separate holdout and was not used for the Phase 2/3 TDA work.
5. Corporate-action handling documented here adjusts for share splits; it does not create dividend-reinvested total returns.
6. This appendix documents the implemented pipeline and available evidence. It does not substitute for a data license statement, a source-custodian confirmation, a pinned environment, or the final paper's Phase 7 integration and citation review.
