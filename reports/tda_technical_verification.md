# TDA Technical Verification — Phase 1

**Status:** Complete; TDA performance outputs from the earlier implementation are superseded.
**Scope:** Event counts, stock-session continuity, forecast-origin alignment, persistence filtration, and the sampled stability calculation.
**Test partition:** No 2024–2025 labels or metrics were used in this verification.

## Summary

The base event counts are consistent once the event inventory is distinguished from the event-study-eligible subset. Three implementation issues were found in the prior TDA experiment: return windows could bridge missing CSE sessions, the stability aggregation did not account for unmatched bars on both diagram sides, and the stability diagrams did not explicitly pass the same filtration cutoff as feature generation.

The TDA code now requires adjacent CSE sessions throughout every return window, shares one H1 diagram helper between feature generation and stability auditing, and reports a calculated bound rather than calling a finite check a proof. Focused tests pass. The original TDA feature counts, metrics, and stability JSON remain available as historical artifacts, but they must not be used as corrected results.

## Verification findings

| Check | Evidence and conclusion | Action |
|---|---|---|
| Event and cluster counts | The event audit records 149 raw rows, 7 exact duplicates removed, 142 master events, and 131 total event clusters. The event-study audit evaluates 138 of those events in 128 clusters across 361 stocks. These counts describe different populations and are not contradictory. | No data change. Future reporting must distinguish **142 verified master events / 131 clusters** from **138 event-study-eligible events / 128 evaluated clusters**. |
| TDA session continuity | The prior return builder took price differences between successive recorded stock rows without requiring adjacent CSE `session_idx_2000` values. In the 20-stock panel, the audit found 2,151 non-adjacent observation intervals. Of 91,156 previously accepted windows, 23,478 crossed at least one missing session. Only 67,678 panel origins satisfy the 60-return continuity rule, before target-label filtering. | Return increments are now finite only when their two closes are on adjacent CSE sessions. `_return_window` already rejects any window containing a non-finite return, so a window cannot bridge a gap. |
| Forecast-origin alignment | The base target is `log(close[t+h] / close[t])` after reindexing stock history to the complete trading-session calendar. TDA rows are keyed to the exact origin session, and their rolling input ends at that session; Takens vectors use the current and past returns only. A focused synthetic test verifies that post-origin return values do not enter the point cloud. | No target-alignment code change was required. A regression test now protects the origin cutoff. The project’s TDA evaluation filters out the test partition before model fitting and scoring; the existing feature-building command may calculate causal feature rows for test dates, but it does not use test labels or scores for TDA evaluation or selection. |
| Stability-bound aggregation | With input perturbation `||r-r'||∞ ≤ ε`, each embedded point moves by at most `√d ε`, so Rips edge distortion is `δ_R ≤ 2√d ε`. If `M` pairs are matched and `U,U'` bars are unmatched, matched pairs and each unmatched bar contribute at most `2δ_R`; hence the total is `2δ_R(M+U+U') = 2δ_R(|D|+|D'|-M) ≤ 4N_pairδ_R = 8N_pair√d ε`, where `N_pair=max(|D|,|D'|)`. The old `4N_pair√d ε` aggregate omitted simultaneous unmatched bars on both sides. | Phase 1 and Phase 2's unchanged 40-window audits and Phase 3's 5,000-window audit were recomputed with the corrected aggregate. Phase 3 per-window bounds, ratios, quantiles, violation counts, fold summaries, JSON, and CSV were regenerated; the locked test remained excluded. |
| Filtration consistency | Feature generation used `ripser(..., thresh=grid_max)`, while the previous stability check ran Ripser without an explicit threshold. Although the same grid was used to integrate the returned diagrams, the persistence computations were not configured identically. | Both paths now call the same H1 helper with `thresh=grid_edges[-1]`, then integrate over the same fixed grid. |
| Training-only grid | The fold-5 grid is derived from purged fold-5 training keys only. After enforcing continuous return windows, a corrected grid fit on 71,185 fold-5 training rows has 32 bins and maximum filtration value `0.1811745116498647`. The prior maximum was `0.1902115309644933`; it was derived from windows that could cross gaps. | The corrected fold-5 grid is recorded in `tda_phase1_stability_verification.json`. A five-fold experiment must fit a separate grid using each fold’s training data; reusing the fold-5 grid for earlier folds would expose those folds to later-regime scale information. |

## Historical Phase 1 and corrected Phase 3 stability audits

The deterministic Phase 1 audit was recomputed on the same 40 complete, continuous training windows with `ε = 0.0001`, embedding dimension `d = 2`, and the same fold-5 training-only grid:

- Maximum observed L1 feature-vector difference: `0.0008046120`
- Corrected maximum calculated bound: `0.0169625980`
- Sampled checks passed: `40 / 40`
- Test partition used: `false`

The corrected Phase 3 audit is reported separately below.

This is a numerical check on the sampled windows under the stated norms and filtration. It is **not** a proof of a general stability theorem or downstream forecast stability. The derivation relies on the stated point-cloud perturbation, Vietoris–Rips distance convention, persistence matching, and fixed-grid interval-integral representation; see the Phase 4 review for the distinction between this implementation-specific calculation and the cited general stability literature.

## Code and validation evidence

- Corrected implementation: `src/v2/tda_experiment.py`
- Focused regression tests: `tests/test_v2_tda.py`
- Fold-5 corrected stability evidence: `reports/tda_phase1_stability_verification.json`
- Event inventory audit: `reports/v2_phase3_events.json`
- Event-study eligibility audit: `reports/v2_phase4_event_study.json`
- Split/target implementation: `src/v2/feature_engineering.py` and `src/v2/splits_and_leakage.py`
- Current validation command: `python -m pytest tests/test_v2_tda.py -q` — **20 passed**

The existing fold-5-only outputs predate these corrections. Their reported 91,156 valid rows and fold-5 metrics are historical and superseded by the completed five-fold evaluation in `reports/tda_experiment.json`, `reports/tda_validation_metrics.csv`, `reports/tda_regime_metrics.csv`, and `reports/tda_stability_audit.json`. The Phase 2 results and interpretation are documented in `reports/tda_phase2_comparison.md`. The research paper has not been updated with the new TDA findings.

## Phase 2 completion

Phase 2 completed all four requirements: it fitted a separate training-only
filtration grid per fold; evaluated the 73-feature base and 105-feature
augmented models on the same continuous-window rows; excluded the locked
2024–2025 test partition before TDA feature generation; and reported MAE, RMSE,
OOS R², directional accuracy, paired block-bootstrap intervals, and fold/regime
comparisons. See `reports/tda_phase2_comparison.md` for findings and caveats.

## Phase 3 completion

The expanded stability verification checked 1,000 deterministic training
windows per fold (5,000 total), reused the Phase 2 fold-specific grids, and
measured the Takens point-displacement, Rips edge-distortion, H1 diagram
cutoff, and integrated-Betti feature inequalities. All sampled checks passed;
this is not a formal proof of the general stability theorem or a bound on
forecast changes. See `reports/tda_phase3_stability_report.md`,
`reports/tda_phase3_stability_verification.json`, and
`reports/tda_phase3_stability_samples.csv`.

## Phase 4 completion

The focused literature review is in `reports/tda_phase4_literature_review.md`.
It covers financial forecasting, Takens embeddings, Vietoris–Rips persistence,
Betti-curve vectorization, stability, and the political-event-aware CSE research
gap. It identifies the two Peradeniya documents as author-supplied abstracts,
distinguishes their claims from established references and project results, and
does not treat the finite Phase 3 audit as a proof. This review and its verified
references are integrated into the Phase 7 paper.

## Phase 5 completion

The reproducibility appendix is in `reports/tda_phase5_reproducibility.md`.
It records the CSE input provenance and periods, split-only adjusted-price
construction, event alignment, frozen Top-20 criteria, causal feature/target
timing, walk-forward folds and purge gap, TDA filtration and model settings,
current Python/package versions, and commands for rerunning the v2 workflow.
The appendix also records two limits: the original stock archives are missing
from this checkout, and the base hyperparameter search uses its walk-forward
folds for both tuning and reported CV evidence. Added the missing direct
Optuna, LightGBM, and CatBoost dependencies to `requirements.txt`; the paper
includes the available reproducibility details and raw-source availability
limitation.

## Phase 6 completion

The corrected results and discussion draft is in
`reports/tda_phase6_results_discussion.md`. It separates the base event study,
five-fold validation, one-time locked 2024–2025 test and political-feature
ablation from the validation-only TDA experiment and the finite Phase 3
stability audit. It reports nonsignificant or mixed results without claiming a
general political-feature or TDA gain. The draft also distinguishes the
champion and ablation confidence-interval rows in the frozen test registry.
These corrected results are integrated in the final paper.

## Phase 7 completion

The final integrated paper is
`docs/Final_Research_Paper_CSE_NewsPredict_TDA_Final.docx`. It replaces the
superseded one-fold TDA results and 40-window audit with the five-fold
validation comparison and 5,000-window numerical audit; corrects the
implementation-specific stability multiplier; integrates the literature and
reproducibility material; and renumbers citations and references consistently.
The TDA comparison figure is refreshed from pooled paired intervals. The
2024–2025 test remains restricted to the base-project analysis, and the final
paper does not claim that TDA improves forecasting or proves general
stability. The source drafts were preserved.
