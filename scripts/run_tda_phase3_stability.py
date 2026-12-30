"""Expand the fold-specific, training-only TDA numerical stability audit."""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.v2.config_loader import CONFIG_DIR, DATA_V2_DIR, REPORTS_DIR, SEED, load_yaml
from src.v2.splits_and_leakage import get_purged_walk_forward_folds
from src.v2.tda_experiment import _prepare_stock_series, run_stability_audit


PHASE2_STABILITY_PATH = REPORTS_DIR / "tda_stability_audit.json"
PHASE2_SUMMARY_PATH = REPORTS_DIR / "tda_experiment.json"
OUTPUT_JSON_PATH = REPORTS_DIR / "tda_phase3_stability_verification.json"
OUTPUT_CSV_PATH = REPORTS_DIR / "tda_phase3_stability_samples.csv"


def _observed_to_bound_summary(checks: pd.DataFrame) -> Dict[str, Any]:
    observed = checks["observed_feature_l1"].to_numpy(dtype=float)
    bounds = checks["calculated_bound"].to_numpy(dtype=float)
    if (
        len(observed) == 0
        or not np.isfinite(observed).all()
        or not np.isfinite(bounds).all()
        or (observed < 0).any()
        or (bounds <= 0).any()
    ):
        raise ValueError("stability audit values must be finite with positive bounds")
    ratios = pd.Series(observed / bounds, index=checks.index)
    if not np.isfinite(ratios.to_numpy()).all():
        raise ValueError("stability audit ratios must be finite and non-negative")

    def summarize(values: pd.Series) -> Dict[str, Any]:
        array = values.to_numpy(dtype=float)
        return {
            "n": int(len(array)),
            "median": float(np.quantile(array, 0.50)),
            "p90": float(np.quantile(array, 0.90)),
            "p95": float(np.quantile(array, 0.95)),
            "p99": float(np.quantile(array, 0.99)),
            "maximum": float(array.max()),
            "exceedances_above_1": int(np.count_nonzero(array > 1.0)),
        }

    by_fold = {
        str(int(fold_id)): summarize(group["ratio"])
        for fold_id, group in checks.assign(ratio=ratios).groupby("fold_id", sort=True)
    }
    return {
        "definition": "observed_feature_l1 / calculated_bound",
        "interpretation": (
            "descriptive summary of the sampled perturbations; it does not prove "
            "the bound for unsampled inputs"
        ),
        "overall": summarize(ratios),
        "by_fold": by_fold,
    }


def run_phase3_stability_verification() -> Dict[str, Any]:
    started = time.time()
    settings = load_yaml(CONFIG_DIR / "tda.yaml")
    splits = load_yaml(CONFIG_DIR / "splits.yaml")
    sample_settings = dict(settings)
    sample_settings["stability_sample_windows"] = int(
        settings["phase3_stability_sample_windows"]
    )
    horizon = int(settings["primary_horizon"])
    target = f"target_ret_{horizon}"

    phase2_summary = json.loads(PHASE2_SUMMARY_PATH.read_text(encoding="utf-8"))
    phase2_audit = json.loads(PHASE2_STABILITY_PATH.read_text(encoding="utf-8"))
    if (
        phase2_summary["test_partition_used"]
        or phase2_audit["test_partition_used"] is not False
    ):
        raise ValueError("Phase 2 artifacts do not certify locked-test exclusion")

    panel = pd.read_parquet(DATA_V2_DIR / "ml_panel.parquet")
    pretest_panel = panel.loc[panel["partition"] != "test"].copy()
    model_panel = pretest_panel.dropna(subset=[target]).reset_index(drop=True)
    symbols = sorted(pretest_panel["stock_symbol"].dropna().astype(str).unique())
    max_session = int(pretest_panel["session_idx_2000"].max())
    stock_data = pd.read_parquet(
        DATA_V2_DIR / "cleaned_stock_data.parquet",
        columns=["stock_symbol", "session_idx_2000", "adj_close"],
    )
    stock_data = stock_data.loc[
        stock_data["stock_symbol"].isin(symbols)
        & (stock_data["session_idx_2000"] <= max_session)
    ].copy()
    series_by_symbol = _prepare_stock_series(stock_data, symbols)
    folds = get_purged_walk_forward_folds(model_panel, horizon=horizon)
    expected_fold_ids = [int(item["fold_id"]) for item in splits["walk_forward_cv"]["folds"]]
    if [int(item["fold_id"]) for item in folds] != expected_fold_ids:
        raise ValueError("Available walk-forward folds do not match the saved Phase 2 configuration")

    saved_folds = {int(item["fold_id"]): item for item in phase2_audit["folds"]}
    if sorted(saved_folds) != expected_fold_ids:
        raise ValueError("Phase 2 stability artifact is missing one or more fold grids")

    fold_results = []
    sample_rows = []
    dimension = int(settings["embedding_dimension"])
    for fold in folds:
        fold_id = int(fold["fold_id"])
        stored = saved_folds[fold_id]
        grid_edges = np.asarray(stored["grid_edges"], dtype=float)
        if (
            len(grid_edges) != int(settings["betti_grid_bins"]) + 1
            or not np.isfinite(grid_edges).all()
            or not np.all(np.diff(grid_edges) > 0)
            or not np.isclose(grid_edges[-1], stored["grid_max"], rtol=0, atol=1e-14)
        ):
            raise ValueError(f"fold {fold_id} has an invalid or inconsistent saved filtration grid")

        train_keys = model_panel.loc[
            fold["train_idx"], ["stock_symbol", "session_idx_2000"]
        ].copy()
        if len(train_keys) != int(stored["training_rows_for_grid"]):
            raise ValueError(f"fold {fold_id} training rows differ from the Phase 2 grid-fit rows")

        print(
            f"Fold {fold_id}: checking up to {sample_settings['stability_sample_windows']} "
            f"training windows on saved cutoff {grid_edges[-1]:.8f}.",
            flush=True,
        )
        audit = run_stability_audit(
            series_by_symbol,
            train_keys,
            grid_edges,
            sample_settings,
            include_checks=True,
        )
        checks = audit.pop("checks")
        for check in checks:
            sample_rows.append(
                {
                    "fold_id": fold_id,
                    "regime": fold["regime"],
                    "filtration_max": float(grid_edges[-1]),
                    **check,
                }
            )
        fold_results.append(
            {
                "fold_id": fold_id,
                "regime": fold["regime"],
                "training_rows_used_for_grid": len(train_keys),
                "filtration_grid_max": float(grid_edges[-1]),
                "grid_edges": [float(value) for value in grid_edges],
                **audit,
                "embedding_inequality_passed": bool(
                    all(item["embedding_bound_passed"] for item in checks)
                ),
                "pairwise_distance_inequality_passed": bool(
                    all(item["pairwise_distance_bound_passed"] for item in checks)
                ),
                "diagram_cutoff_checks_passed": bool(
                    all(item["diagram_valid"] for item in checks)
                ),
            }
        )

    checks_df = pd.DataFrame(sample_rows)
    if checks_df.empty:
        raise RuntimeError("expanded stability audit produced no sampled windows")
    checks_df["observed_to_bound_ratio"] = (
        checks_df["observed_feature_l1"] / checks_df["calculated_bound"]
    )
    checks_df.to_csv(OUTPUT_CSV_PATH, index=False)
    all_bounds_passed = all(item["passed"] for item in fold_results)
    report: Dict[str, Any] = {
        "phase": 3,
        "status": "complete" if all_bounds_passed else "failed_checks",
        "source_phase2_config_hash": phase2_summary["config_hash"],
        "sample_windows_per_fold_requested": int(sample_settings["stability_sample_windows"]),
        "sample_windows_total": int(len(checks_df)),
        "sample_selection": (
            "random sample without replacement over eligible training "
            "stock/session keys in each fold (numpy default_rng seed 42)"
        ),
        "sample_size_rationale": (
            "1,000 per fold is an expanded finite-audit budget chosen for "
            "reproducible coverage at manageable runtime; it is not a "
            "statistical power calculation"
        ),
        "perturbation": {
            "distribution": "independent Uniform[-epsilon, +epsilon] per return",
            "epsilon": float(settings["stability_epsilon"]),
            "epsilon_rationale": (
                "fixed numerical audit scale from config/tda.yaml; not estimated "
                "from market noise and not an optimized or theorem-prescribed value"
            ),
            "input_norm": "L-infinity on the 60-return input window",
            "random_seed": SEED,
            "scope": (
                "random perturbations inside the configured L-infinity ball; "
                "not an adversarial or exhaustive perturbation search"
            ),
        },
        "feature_definition": {
            "embedding_dimension": dimension,
            "delay": int(settings["delay"]),
            "filtration": "Euclidean Vietoris-Rips H1 with each fold's saved training-only grid",
            "cutoff_rule": "same final grid edge passed as Ripser thresh and as the integration endpoint",
            "common_filtration_interval": "[0,T], with T equal to the fold-specific final grid edge",
            "grid_bins": int(settings["betti_grid_bins"]),
            "bin_boundaries": (
                "a_k = k*T/m for k=0,...,m; fold-specific saved grid edges"
            ),
            "feature_values": "raw, unnormalized integrals of beta_1 over each bin",
            "right_censoring": (
                "death=+infinity from the Ripser threshold is clipped to T "
                "when integrating the Betti curve"
            ),
            "feature_norm": "L1 of fixed-bin integrated Betti-1 vector",
            "pair_count_rule": (
                "max(number of returned H1 pairs); right-censored pairs are "
                "assigned death T in the capped-barcode interpretation"
            ),
            "locked_test_rows_used": 0,
        },
        "audit_bound_scale": (
            "Each per-window calculated bound uses that window's realized maximum "
            "absolute return perturbation, which is no greater than configured epsilon."
        ),
        "observed_to_bound_ratio": _observed_to_bound_summary(checks_df),
        "bound_derivation": {
            "step_1": (
                "For a coordinate-wise delay embedding of dimension d and input "
                "L-infinity change at most epsilon, each embedded point moves at "
                "most eta=sqrt(d)*epsilon in Euclidean norm."
            ),
            "step_2": (
                "By the reverse triangle inequality, each corresponding Rips "
                "edge length changes by at most delta_R=2*eta=2*sqrt(d)*epsilon."
            ),
            "step_3": (
                "Cap every Rips edge weight at the common cutoff T. The cap "
                "min(weight,T) is 1-Lipschitz, so the capped filtrations retain "
                "edge distortion at most delta_R. They agree with the thresholded "
                "filtrations below T; at T every edge and hence the full simplex "
                "is present, so bars still alive are assigned death T. "
                "Apply persistence-diagram stability to these capped filtrations "
                "to obtain a matching with endpoint error at most delta_R."
            ),
            "step_4": (
                "Let M be the number of matched pairs and U,U_prime the "
                "unmatched bars in the respective diagrams. Each matched pair "
                "contributes at most 2*delta_R; each unmatched bar has lifetime "
                "at most 2*delta_R by its diagonal match. Thus the Betti-curve "
                "L1 difference is at most 2*delta_R*(M+U+U_prime) = "
                "2*delta_R*(|D|+|D_prime|-M) <= 4*N*delta_R, where "
                "N=max(|D|,|D_prime|). For bins I_k partitioning [0,T], the "
                "triangle inequality gives sum_k |integral_I_k(beta-beta_prime)| "
                "<= integral_0^T |beta-beta_prime|; raw bin integration "
                "therefore cannot increase the L1 difference."
            ),
            "result": (
                "With N=max(|D|,|D_prime|), including bars matched to the "
                "diagonal on either side, the calculated feature bound is "
                "4*N*delta_R = 8*N*eta = 8*N*sqrt(d)*epsilon. Here delta_R "
                "denotes edge/filtration shift; eta denotes embedded-point "
                "displacement. In each audit row, epsilon in this expression "
                "is replaced by that window's realized maximum absolute "
                "coordinate perturbation."
            ),
            "scope_limit": (
                "This bound is conditional on the stated coordinate-wise "
                "perturbation, capped Euclidean edge filtration, persistence "
                "matching, and fixed-grid interval-integral feature. The finite "
                "sample audit is not a proof of the general theorem."
            ),
        },
        "literature": [
            {
                "citation": (
                    "Cohen-Steiner, D., Edelsbrunner, H., & Harer, J. (2007). "
                    "Stability of Persistence Diagrams. Discrete & Computational "
                    "Geometry, 37(1), 103-120."
                ),
                "doi": "10.1007/s00454-006-1276-5",
                "verification": (
                    "Bibliographic metadata verified via Crossref. Cited for the "
                    "persistence-diagram stability principle only; the capped "
                    "filtration and feature-vector derivation are stated here."
                ),
            },
            {
                "citation": "Ripser.py API documentation, ripser.ripser",
                "url": "https://ripser.scikit-tda.org/en/latest/reference/stubs/ripser.ripser.html",
                "verified_behavior": (
                    "maxdim=1 computes H0 and H1; thresh is the maximum distance "
                    "considered; diagram entries are birth/death pairs."
                ),
            },
        ],
        "folds": fold_results,
        "all_folds_passed": all_bounds_passed,
        "locked_test_partition_used": False,
        "locked_test_rows_used": 0,
        "sample_checks_file": str(OUTPUT_CSV_PATH),
        "elapsed_seconds": round(time.time() - started, 2),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "sample_windows_total": report["sample_windows_total"],
                "all_folds_passed": report["all_folds_passed"],
                "elapsed_seconds": report["elapsed_seconds"],
                "report": str(OUTPUT_JSON_PATH),
                "samples": str(OUTPUT_CSV_PATH),
            },
            indent=2,
        ),
        flush=True,
    )
    if not all_bounds_passed:
        raise RuntimeError("one or more expanded TDA stability checks failed")
    return report


if __name__ == "__main__":
    run_phase3_stability_verification()
