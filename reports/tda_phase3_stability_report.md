# Phase 3 — TDA stability verification

**Status:** The expanded numerical audit is complete. The theoretical feature
bound is derived conditionally on the stated assumptions; the finite audit is
not a proof of that general result. Only eligible training windows and the
exact fold-specific filtration grids saved by Phase 2 were used. No locked
2024–2025 test rows were used.

## What was checked

For each fold, the audit selected 1,000 keys uniformly at random without
replacement from its eligible continuous-window training candidates
(seed 42), then perturbed every input return
independently by a value in `[-epsilon, +epsilon]`, with
`epsilon = 0.0001`. The embedding, H1 diagram, and Betti-bin features were
recomputed for each perturbed window using that fold's saved grid maximum as
the Ripser cutoff and the integration endpoint.

| Fold | Eligible training windows | Sampled | Grid maximum | Max feature L1 change | Max calculated bound | Max point displacement / bound | Max edge change / bound | Max pair count | Max right-censored pairs/window |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20,944 | 1,000 | 0.19497950 | 0.00149654 | 0.02252240 | 0.000141080 / 0.000141420 | 0.000273811 / 0.000282839 | 20 | 0 |
| 2 | 28,238 | 1,000 | 0.18379887 | 0.00148178 | 0.01916867 | 0.000141080 / 0.000141420 | 0.000275643 / 0.000282839 | 17 | 0 |
| 3 | 34,845 | 1,000 | 0.17338605 | 0.00134442 | 0.02016479 | 0.000141080 / 0.000141420 | 0.000274358 / 0.000282839 | 18 | 0 |
| 4 | 41,320 | 1,000 | 0.16797628 | 0.00149193 | 0.02116469 | 0.000141080 / 0.000141420 | 0.000276718 / 0.000282839 | 19 | 0 |
| 5 | 49,792 | 1,000 | 0.18117451 | 0.00168605 | 0.02363787 | 0.000141080 / 0.000141420 | 0.000274891 / 0.000282839 | 21 | 0 |

**Results:** 5,000/5,000 checks passed. All embedded-point and pairwise-edge
inequalities passed; all 10,000 base/perturbed H1 diagrams passed the cutoff
checks; no finite death exceeded its fold cutoff, and no sampled window
contained a right-censored interval. Right-censored handling remains part of
the feature definition: infinite reported deaths would be integrated only
through the shared final grid edge. The largest observed
feature-vector L1 change was `0.00168605`, below the largest recalculated
bound, `0.02363787`.

### Observed-to-bound ratios

For each sampled window, the ratio is
`observed_feature_l1 / calculated_bound`. The per-window calculated bound uses
that window's realized maximum absolute return perturbation (which is at most
the configured `epsilon`), rather than assuming each random draw reached the
configured maximum.

| Statistic | Observed/bound ratio |
|---|---:|
| Median | 0.0411 |
| 90th percentile | 0.0747 |
| 95th percentile | 0.0857 |
| 99th percentile | 0.1162 |
| Maximum | 0.2024 |
| Bound violations | 0 / 5,000 |

The per-fold medians ranged from `0.0402` to `0.0427`, and per-fold maxima
ranged from `0.1422` to `0.2024`. Ratios are recomputed against the corrected
per-window bound and are also included in the sample CSV. These statistics
describe the finite audited cases; they do not establish the inequality for
unsampled windows.

### Audit design and interpretation

The Phase 3 configuration expanded the earlier 40-window-per-fold check to
1,000 windows per fold. This is a finite audit budget selected to broaden
reproducible coverage while keeping the run practical; it is not a statistical
power calculation. The keys were drawn uniformly at random without
replacement from each fold's eligible training stock/session candidates using
a fixed seed (42). The observed audit covered 19 or 20 stocks per fold.

The configured `epsilon = 0.0001` is a fixed numerical perturbation scale, not
a value estimated from market noise, selected by optimization, or prescribed
by a theorem. Each return coordinate received an independent seeded draw from
`Uniform[-epsilon, +epsilon]`, which samples perturbations inside the specified
input L-infinity ball. It is not an adversarial or exhaustive search over that
ball. Claims about behavior across perturbation scales would require a
separate sensitivity analysis.

Each fold reused its saved, training-only filtration grid and used the same
final edge `T` for the original and perturbed diagrams. Holding `T` fixed
isolates feature changes caused by the input perturbation; refitting `T` would
mix grid-estimation changes into the comparison. Only eligible training keys
were audited. The 2024–2025 locked test contributed zero rows.

## Bound and assumptions

Let the 60-return input windows differ by at most `epsilon` in the
coordinate-wise `L-infinity` norm. A Takens embedded point repeats `d`
coordinates from the input window, so its Euclidean displacement is at most
`eta`:

```text
eta = ||p_i - p'_i||_2 <= sqrt(d) * epsilon.
```

By the reverse triangle inequality, each corresponding Vietoris–Rips edge
length changes by at most `2*eta`. Write `delta_R` for this edge-length
distortion, which is also the filtration shift:

```text
delta_R = 2 * eta <= 2 * sqrt(d) * epsilon.
```

### Right-censoring and the common cutoff

Let `T` be the final grid edge in a fold. Ripser is run with `thresh=T`.
A returned H1 pair with `death=+infinity` is **right-censored**: the class was
still alive at the largest computed filtration value, so its actual death time
was not observed by `T`. The report of `+infinity` is retained as censoring;
it is not claimed that the class actually dies at `T`. For finite-domain
feature integration only, the interval is computationally clipped to
`d_T=min(d,T)=T`. Finite deaths above `T` are rejected by the audit. The same
`T` is used for the original and perturbed diagrams.

To state the truncation assumption explicitly, define a capped Rips filtration
by replacing every pairwise edge weight `w` with `w_T=min(w,T)` and assigning a
simplex the maximum capped weight of its edges. The cap is 1-Lipschitz, so the
corresponding edge weights, and therefore simplex filtration values, still
differ by at most `delta_R`. Below `T`, this is the usual thresholded Rips
filtration; at `T`, all edges and hence the full simplex are present, so H1
bars still alive are assigned death `T` in the capped barcode. This represents
the same Betti curve on
`[0,T]` for integration: the value at the single endpoint `T` does not change
an integral. Persistence-diagram stability is applied to these capped
filtrations, not asserted automatically for an uncapped, threshold-truncated
diagram. Under that matching, both finite deaths and right-censored deaths
clipped to `T` have endpoint errors at most `delta_R`.

For a matched pair, the L1 difference between its interval indicator functions
is bounded by the sum of endpoint changes:

```text
|b - b'| + |d - d'| <= 2 * delta_R = 4 * eta.
```

Let `M` be the number of matched bar pairs, and let `U` and `U'` be the
unmatched bars on the two respective sides. Every unmatched bar is matched to
the diagonal; its lifetime is therefore at most `2*delta_R`. A matched pair
contributes at most `2*delta_R`, while **unmatched bars on both sides each
contribute separately**. Applying the triangle inequality to the matched and
unmatched interval indicators gives

```text
||beta_1 - beta'_1||_1
    <= 2*delta_R*(M + U + U')
    = 2*delta_R*(|D_T| + |D'_T| - M)
    <= 2*delta_R*(|D_T| + |D'_T|)
    <= 4*N*delta_R,
where N = max(|D_T|, |D'_T|).
```

Thus `2*N*delta_R` is not justified in general: for `N=1`, `delta_R=0.1`,
the diagrams `[(0.1,0.3)]` and `[(0.7,0.9)]` can both match their bars to the
diagonal, yet their disjoint-bin raw integrals differ by `0.4`, exceeding
`2*N*delta_R = 0.2`. The conservative aggregate bound is `4*N*delta_R`.

The implementation uses `m=32` equal-width bins on `[0,T]`, with boundaries
`a_k=k*T/m`, `k=0,...,m`. Each feature is a **raw, unnormalized integral**
`phi_k=integral_[a_k,a_(k+1)] beta_1(t) dt`. For the difference between the
two feature vectors, the triangle inequality gives

```text
sum_k |integral_[a_k,a_(k+1)] (beta_1-beta'_1) dt|
    <= integral_0^T |beta_1-beta'_1| dt.
```

Consequently, fixed-bin integration cannot increase the underlying Betti-curve
L1 difference, and

```text
||phi - phi'||_1 <= 4 * N * delta_R
                 = 8 * N * eta
                 <= 8 * N * sqrt(d) * epsilon.
```

Here `delta_R` is the edge/filtration shift, not the embedded-point
displacement `eta`. Cohen-Steiner, Edelsbrunner, and Harer (2007) support the
persistence-diagram stability step. The capping, right-censor handling,
unmatched-bar aggregation, and fixed-bin integral argument above are the
project's explicit derivation and assumptions, not claims attributed to that
reference.

The derived inequality is conditional on the specified `L-infinity` input
perturbation, capped Euclidean Rips filtration, stability matching, and
fixed-grid raw-integral representation. The audit checks the implementation
and reports finite-sample ratios; it does not establish the mathematical
inequality for all inputs. The result is **not a proof of a general theorem,
not evidence that observed market-data perturbations satisfy the model, and
not a bound on forecast or model-output changes**.

## Reproducibility

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_tda_phase3_stability
```

The command reads the Phase 2 saved grids and writes:

- `reports/tda_phase3_stability_verification.json` — assumptions, derivation,
  per-fold aggregates, grid edges, and test-isolation flags.
- `reports/tda_phase3_stability_samples.csv` — the 5,000 selected
  stock/session keys and their per-window perturbation, geometry, diagram, and
  feature-bound checks. Ratios in this report are computed from these saved
  per-window measurements.

The sample is random without replacement (seed 42) over eligible training
keys in each fold. Each fold covers 19 or 20 selected stocks. Runtime is omitted from this
narrative because it is environment dependent; the machine-specific timing is
retained in the generated JSON.

## References and source verification

- Cohen-Steiner, D., Edelsbrunner, H., & Harer, J. (2007). “Stability of
  Persistence Diagrams.” *Discrete & Computational Geometry*, 37(1), 103–120.
  [doi:10.1007/s00454-006-1276-5](https://doi.org/10.1007/s00454-006-1276-5).
  Crossref metadata confirmed the authors, journal, volume, issue, pages, and
  DOI. The reference supports the persistence-diagram stability principle;
  the capped-filtration and fixed-bin feature derivations are stated here.
- [Ripser.py `ripser` API reference](https://ripser.scikit-tda.org/en/latest/reference/stubs/ripser.ripser.html):
  documents `maxdim`, `thresh`, and birth/death diagram output.

The final manuscript's stability derivation and sampled-audit reporting were
updated alongside this verification report.
