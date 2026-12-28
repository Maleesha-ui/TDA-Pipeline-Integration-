# Phase 3 — TDA stability verification

**Status:** Complete. The expanded numerical audit used only eligible
training windows and the exact fold-specific filtration grids saved by Phase 2.
No locked 2024–2025 test rows were used.

## What was checked

For each fold, the audit selected 1,000 evenly spaced keys from its sorted,
continuous-window training candidates, then perturbed every input return
independently by a value in `[-epsilon, +epsilon]`, with
`epsilon = 0.0001`. The embedding, H1 diagram, and Betti-bin features were
recomputed for each perturbed window using that fold's saved grid maximum as
the Ripser cutoff and the integration endpoint.

| Fold | Eligible training windows | Sampled | Grid maximum | Max feature L1 change | Max calculated bound | Max point displacement / bound | Max edge change / bound | Max pair count | Max right-censored pairs/window |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20,944 | 1,000 | 0.19497950 | 0.00152061 | 0.01011563 | 0.000141080 / 0.000141420 | 0.000273648 / 0.000282839 | 18 | 0 |
| 2 | 28,238 | 1,000 | 0.18379887 | 0.00163614 | 0.01000068 | 0.000141080 / 0.000141420 | 0.000272628 / 0.000282839 | 18 | 0 |
| 3 | 34,845 | 1,000 | 0.17338605 | 0.00155566 | 0.00954015 | 0.000141080 / 0.000141420 | 0.000272590 / 0.000282839 | 18 | 0 |
| 4 | 41,320 | 1,000 | 0.16797628 | 0.00151818 | 0.00953771 | 0.000141080 / 0.000141420 | 0.000271406 / 0.000282839 | 17 | 2 |
| 5 | 49,792 | 1,000 | 0.18117451 | 0.00143731 | 0.01038231 | 0.000141080 / 0.000141420 | 0.000274690 / 0.000282839 | 19 | 2 |

**Results:** 5,000/5,000 checks passed. All embedded-point and pairwise-edge
inequalities passed; all 10,000 base/perturbed H1 diagrams passed the cutoff
checks; no finite death exceeded its fold cutoff. Some truncated diagrams
contained right-censored intervals with infinite reported death, which are
integrated only through the shared final grid edge. The largest observed
feature-vector L1 change was `0.00163614`, below the largest calculated bound,
`0.01038231`.

## Bound and assumptions

Let the 60-return input windows differ by at most `epsilon` in the
coordinate-wise `L-infinity` norm. A Takens vector with dimension `d` and fixed
delay repeats `d` input coordinates, so each corresponding embedded point
moves in Euclidean norm by at most

```text
||p_i - p'_i||_2 <= sqrt(d) * epsilon.
```

By the reverse triangle inequality, corresponding Vietoris–Rips edge lengths
then differ by at most

```text
delta = 2 * sqrt(d) * epsilon.
```

For the same point correspondence, this bounds the filtration shift between
the Euclidean Rips filtrations. Under persistence-diagram stability, matched
birth/death endpoints differ by at most `delta`. For a matched interval, the
L1 difference of its indicator functions is at most the sum of its endpoint
changes, `2*delta`; matching an unmatched interval to the diagonal gives the
same bound. Integrating over the fixed bins and clipping to the shared
filtration interval `[0, T]` cannot increase that L1 difference. Thus, for
`N = max(number of H1 intervals in the two returned diagrams)`, the calculated
bound for the fixed-bin feature vector is

```text
||B - B'||_1 <= 2 * N * delta = 4 * N * sqrt(d) * epsilon.
```

The audit additionally checks the two upstream numerical inequalities directly:
maximum Takens point displacement versus `sqrt(d)*epsilon`, and maximum Rips
edge-length change versus `2*sqrt(d)*epsilon`. `N` uses the larger of the two
diagram counts, so it accommodates differing bar counts and diagonal matches.
Ripser's `thresh` is the maximum distance used in the filtration; the code
passes the same final grid edge to both perturbed and unperturbed H1 calls.
Ripser reports classes still alive at that cutoff with infinite death; the
feature integral clips them at `T`, the shared grid endpoint. Runtime checks
confirmed this behavior on a synthetic circle and validated all sampled
project diagrams.

The bound is conditional on the specified `L-infinity` input perturbation,
coordinate-wise delay embedding, Euclidean edge-length filtration, stable
persistence matching on the common truncated range, and fixed-grid
interval-integral representation. The 5,000-window audit is empirical evidence
for those implementation calculations, **not a proof of the general theorem,
not evidence that observed market-data perturbations satisfy the model, and not
a bound on forecast or model-output changes**.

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
  feature-bound checks.

The sample is deterministic (seed 42 and evenly spaced eligible training
keys). Each fold covers 19 or 20 selected stocks. The audit completed in
12.24 seconds in the recorded environment.

## References and source verification

- Cohen-Steiner, D., Edelsbrunner, H., & Harer, J. (2007). “Stability of
  Persistence Diagrams.” *Discrete & Computational Geometry*, 37(1), 103–120.
  [doi:10.1007/s00454-006-1276-5](https://doi.org/10.1007/s00454-006-1276-5).
  Crossref metadata confirmed the authors, journal, volume, issue, pages, and
  DOI. The publisher full-text endpoint was unavailable during this audit, so
  no theorem number is asserted.
- [Ripser.py `ripser` API reference](https://ripser.scikit-tda.org/en/latest/reference/stubs/ripser.ripser.html):
  documents `maxdim`, `thresh`, and birth/death diagram output.

The research paper has not been edited in this phase.
