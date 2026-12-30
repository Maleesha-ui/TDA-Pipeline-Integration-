"""Leakage-aware TDA Betti-curve features and validation experiment."""

from __future__ import annotations

import json
import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from ripser import ripser
from scipy.spatial.distance import pdist
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
from sklearn.ensemble import RandomForestRegressor

from src.v2.config_loader import (
    CONFIG_DIR,
    DATA_V2_DIR,
    REPORTS_DIR,
    SEED,
    compute_config_hash,
    load_yaml,
)
from src.v2.splits_and_leakage import get_purged_walk_forward_folds

FEATURE_PREFIX = "tda_h1_betti_integral_"
PANEL_PATH = DATA_V2_DIR / "tda_fold_feature_panel.parquet"
METRICS_PATH = REPORTS_DIR / "tda_validation_metrics.csv"
REGIME_METRICS_PATH = REPORTS_DIR / "tda_regime_metrics.csv"
PREDICTIONS_PATH = DATA_V2_DIR / "tda_oof_predictions.parquet"
STABILITY_PATH = REPORTS_DIR / "tda_stability_audit.json"
SUMMARY_PATH = REPORTS_DIR / "tda_experiment.json"

StockSeries = Tuple[np.ndarray, np.ndarray]


def takens_embedding(
    values: np.ndarray,
    dimension: int = 2,
    delay: int = 1,
) -> np.ndarray:
    """Create delay vectors ordered current-to-past, using only supplied values."""
    series = np.asarray(values, dtype=float)
    if series.ndim != 1:
        raise ValueError("values must be a one-dimensional return series")
    if dimension < 1 or delay < 1:
        raise ValueError("dimension and delay must both be positive")
    if not np.isfinite(series).all():
        raise ValueError("values must contain only finite returns")

    n_points = len(series) - (dimension - 1) * delay
    if n_points < 1:
        raise ValueError("return window is too short for the requested embedding")

    offsets = range((dimension - 1) * delay, -1, -delay)
    return np.column_stack(
        [series[offset : offset + n_points] for offset in offsets]
    )


def betti_curve_bin_integrals(
    diagram: np.ndarray,
    grid_edges: np.ndarray,
) -> np.ndarray:
    """Integrate beta_1 over fixed bins; clip right-censored deaths to the grid end."""
    edges = np.asarray(grid_edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("grid_edges must contain at least two values")
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("grid_edges must be finite and strictly increasing")

    bars = np.asarray(diagram, dtype=float)
    if bars.size == 0:
        return np.zeros(len(edges) - 1, dtype=float)
    if bars.ndim != 2 or bars.shape[1] != 2:
        raise ValueError("persistence diagram must have shape (n, 2)")
    if not np.isfinite(bars[:, 0]).all() or np.isnan(bars[:, 1]).any():
        raise ValueError("persistence births must be finite and deaths cannot be NaN")
    if np.any(bars[:, 1] < bars[:, 0]):
        raise ValueError("persistence deaths cannot precede births")

    # Infinite deaths from Ripser's thresholded diagram remain alive to the last edge.
    lower = np.maximum(bars[:, 0, None], edges[:-1])
    upper = np.minimum(bars[:, 1, None], edges[1:])
    return np.maximum(upper - lower, 0.0).sum(axis=0)


def _h1_persistence_diagram(
    point_cloud: np.ndarray,
    filtration_max: float,
) -> np.ndarray:
    """Compute H1 with the same truncation used by feature generation."""
    return ripser(
        point_cloud,
        maxdim=1,
        thresh=float(filtration_max),
    )["dgms"][1]


def _validate_h1_diagram(diagram: np.ndarray, filtration_max: float) -> Dict[str, Any]:
    bars = np.asarray(diagram, dtype=float)
    if bars.size == 0:
        bars = np.empty((0, 2), dtype=float)
    valid_shape = bars.ndim == 2 and bars.shape[1] == 2
    if not valid_shape:
        return {
            "valid": False,
            "n_pairs": 0,
            "right_censored_pairs": 0,
            "finite_deaths_above_cutoff": 0,
        }

    births = bars[:, 0]
    deaths = bars[:, 1]
    tolerance = max(1e-12, abs(float(filtration_max)) * 1e-10)
    invalid_births = (
        not np.isfinite(births).all()
        or np.any(births < -tolerance)
        or np.any(births > filtration_max + tolerance)
    )
    invalid_deaths = (
        np.isnan(deaths).any()
        or np.any(deaths < births - tolerance)
    )
    finite_deaths = deaths[np.isfinite(deaths)]
    finite_deaths_above_cutoff = int(np.sum(finite_deaths > filtration_max + tolerance))
    return {
        "valid": bool(not invalid_births and not invalid_deaths and finite_deaths_above_cutoff == 0),
        "n_pairs": int(len(bars)),
        "right_censored_pairs": int(np.isposinf(deaths).sum()),
        "finite_deaths_above_cutoff": finite_deaths_above_cutoff,
    }


def _prepare_stock_series(df_stock: pd.DataFrame, symbols: List[str]) -> Dict[str, StockSeries]:
    """Build adjusted-log-return series, leaving nonconsecutive intervals missing."""
    required = {"stock_symbol", "session_idx_2000", "adj_close"}
    missing = required - set(df_stock.columns)
    if missing:
        raise ValueError(f"cleaned stock data is missing required columns: {sorted(missing)}")

    out: Dict[str, StockSeries] = {}
    selected = df_stock[df_stock["stock_symbol"].isin(symbols)]
    for symbol, group in selected.groupby("stock_symbol", sort=False):
        group = group.sort_values("session_idx_2000")
        sessions = group["session_idx_2000"].to_numpy(dtype=int)
        prices = group["adj_close"].to_numpy(dtype=float)
        if len(np.unique(sessions)) != len(sessions):
            raise ValueError(f"duplicate stock sessions found for {symbol}")
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError(f"adjusted close values must be finite and positive for {symbol}")

        returns = np.full(len(prices), np.nan, dtype=float)
        if len(prices) > 1:
            log_returns = np.diff(np.log(prices))
            consecutive_sessions = np.diff(sessions) == 1
            returns[1:] = np.where(consecutive_sessions, log_returns, np.nan)
        out[str(symbol)] = (sessions, returns)

    absent = sorted(set(symbols) - set(out))
    if absent:
        raise ValueError(f"selected stocks are missing from cleaned data: {absent}")
    return out


def _position_for_session(sessions: np.ndarray, session_idx: int, symbol: str) -> int:
    pos = int(np.searchsorted(sessions, session_idx))
    if pos >= len(sessions) or int(sessions[pos]) != int(session_idx):
        raise ValueError(f"no adjusted-close observation for {symbol} at session {session_idx}")
    return pos


def _return_window(
    returns: np.ndarray,
    position: int,
    window_observations: int,
) -> np.ndarray | None:
    if position < window_observations:
        return None
    window = returns[position - window_observations + 1 : position + 1]
    if len(window) != window_observations or not np.isfinite(window).all():
        return None
    return window


def _fit_filtration_grid(
    series_by_symbol: Dict[str, StockSeries],
    train_keys: pd.DataFrame,
    settings: Dict[str, Any],
) -> np.ndarray:
    distances: List[np.ndarray] = []
    window_size = int(settings["window_observations"])
    dimension = int(settings["embedding_dimension"])
    delay = int(settings["delay"])
    stride = int(settings["grid_fit_stride"])

    for symbol, group in train_keys.groupby("stock_symbol", sort=True):
        if symbol not in series_by_symbol:
            raise ValueError(f"training panel contains unknown stock {symbol}")
        sessions, returns = series_by_symbol[symbol]
        origins = np.sort(group["session_idx_2000"].unique().astype(int))
        positions = np.array(
            [_position_for_session(sessions, int(s), str(symbol)) for s in origins],
            dtype=int,
        )
        sampled_positions = positions[::stride]
        if len(positions) and (not len(sampled_positions) or sampled_positions[-1] != positions[-1]):
            sampled_positions = np.append(sampled_positions, positions[-1])

        for pos in sampled_positions:
            window = _return_window(returns, int(pos), window_size)
            if window is None:
                continue
            cloud = takens_embedding(window, dimension, delay)
            pair_distances = pdist(cloud, metric="euclidean")
            if len(pair_distances):
                distances.append(pair_distances)

    if not distances:
        raise ValueError("could not fit a filtration scale from training return windows")
    all_distances = np.concatenate(distances)
    all_distances = all_distances[np.isfinite(all_distances) & (all_distances > 0)]
    if not len(all_distances):
        raise ValueError("training return windows produced no positive pairwise distances")

    grid_max = float(np.quantile(all_distances, float(settings["distance_quantile"])))
    if not np.isfinite(grid_max) or grid_max <= 0:
        raise ValueError(f"invalid training-only filtration maximum: {grid_max}")
    return np.linspace(0.0, grid_max, int(settings["betti_grid_bins"]) + 1)


def _build_symbol_feature_rows(
    symbol: str,
    sessions: np.ndarray,
    returns: np.ndarray,
    origin_sessions: np.ndarray,
    grid_edges: np.ndarray,
    settings: Dict[str, Any],
) -> pd.DataFrame:
    bins = len(grid_edges) - 1
    values = np.full((len(origin_sessions), bins), np.nan, dtype=float)
    valid = np.zeros(len(origin_sessions), dtype=np.int8)
    window_size = int(settings["window_observations"])
    dimension = int(settings["embedding_dimension"])
    delay = int(settings["delay"])

    for row_idx, session_idx in enumerate(origin_sessions):
        pos = _position_for_session(sessions, int(session_idx), symbol)
        window = _return_window(returns, pos, window_size)
        if window is None:
            continue
        cloud = takens_embedding(window, dimension, delay)
        diagram = _h1_persistence_diagram(cloud, float(grid_edges[-1]))
        values[row_idx] = betti_curve_bin_integrals(diagram, grid_edges)
        valid[row_idx] = 1

    feature_names = [f"{FEATURE_PREFIX}{i:02d}" for i in range(bins)]
    out = pd.DataFrame(values, columns=feature_names)
    out.insert(0, "session_idx_2000", origin_sessions.astype(int))
    out.insert(0, "stock_symbol", symbol)
    out["tda_valid"] = valid
    return out


def build_tda_feature_panel(
    df_stock: pd.DataFrame,
    df_panel: pd.DataFrame,
    train_keys: pd.DataFrame,
    settings: Dict[str, Any],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build one causal TDA vector for each stock-date row in the base panel."""
    symbols = sorted(df_panel["stock_symbol"].dropna().astype(str).unique().tolist())
    series_by_symbol = _prepare_stock_series(df_stock, symbols)
    grid_edges = _fit_filtration_grid(series_by_symbol, train_keys, settings)

    tasks = []
    for symbol, group in df_panel.groupby("stock_symbol", sort=True):
        sessions, returns = series_by_symbol[str(symbol)]
        origins = group["session_idx_2000"].to_numpy(dtype=int)
        tasks.append(
            delayed(_build_symbol_feature_rows)(
                str(symbol), sessions, returns, origins, grid_edges, settings
            )
        )

    n_jobs = max(1, int(settings["n_jobs"]))
    frames = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(tasks)
    features = pd.concat(frames, ignore_index=True)
    keys = ["stock_symbol", "session_idx_2000"]
    if features.duplicated(keys).any():
        raise ValueError("TDA feature output contains duplicate stock/session keys")
    if len(features) != len(df_panel):
        raise ValueError(
            f"TDA output row count {len(features)} does not match base panel {len(df_panel)}"
        )
    return features, grid_edges


def _stability_bound_check(
    diagram: np.ndarray,
    perturbed_diagram: np.ndarray,
    grid_edges: np.ndarray,
    max_input_delta: float,
    dimension: int,
    base_cloud: np.ndarray | None = None,
    perturbed_cloud: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Apply a conservative bound to the fixed-bin integrated Betti features.

    An input sup-norm perturbation ε moves each embedded point by at most
    √d ε; the Rips distance distortion is at most 2√d ε. Matched bars each
    contribute at most twice that distortion, and unmatched bars on either
    side each contribute at most twice the distortion. With N the larger
    diagram cardinality, the resulting feature bound is 8N√d ε.
    """
    base_features = betti_curve_bin_integrals(diagram, grid_edges)
    perturbed_features = betti_curve_bin_integrals(perturbed_diagram, grid_edges)
    observed_l1 = float(np.abs(base_features - perturbed_features).sum())
    n_pairs = max(len(diagram), len(perturbed_diagram))
    bound = float(8.0 * n_pairs * max_input_delta * np.sqrt(dimension))
    tolerance = max(1e-12, bound * 1e-8)
    result = {
        "observed_feature_l1": observed_l1,
        "calculated_bound": bound,
        "persistence_pairs": int(n_pairs),
        "max_input_delta": float(max_input_delta),
        "passed": bool(observed_l1 <= bound + tolerance),
    }
    if base_cloud is not None and perturbed_cloud is not None:
        point_displacements = np.linalg.norm(base_cloud - perturbed_cloud, axis=1)
        pair_distance_changes = np.abs(
            pdist(base_cloud, metric="euclidean")
            - pdist(perturbed_cloud, metric="euclidean")
        )
        point_bound = float(np.sqrt(dimension) * max_input_delta)
        distance_bound = float(2.0 * np.sqrt(dimension) * max_input_delta)
        observed_point = float(point_displacements.max(initial=0.0))
        observed_distance = float(pair_distance_changes.max(initial=0.0))
        geometry_tolerance = max(1e-12, distance_bound * 1e-8)
        result.update(
            {
                "max_embedding_point_displacement": observed_point,
                "embedding_point_displacement_bound": point_bound,
                "max_pairwise_distance_change": observed_distance,
                "pairwise_distance_change_bound": distance_bound,
                "embedding_bound_passed": bool(
                    observed_point <= point_bound + geometry_tolerance
                ),
                "pairwise_distance_bound_passed": bool(
                    observed_distance <= distance_bound + geometry_tolerance
                ),
            }
        )
    return result


def run_stability_audit(
    series_by_symbol: Dict[str, StockSeries],
    train_keys: pd.DataFrame,
    grid_edges: np.ndarray,
    settings: Dict[str, Any],
    include_checks: bool = False,
) -> Dict[str, Any]:
    """Run train-only numerical checks against the calculated feature bound."""
    candidates: List[Tuple[str, int]] = []
    window_size = int(settings["window_observations"])
    for symbol, group in train_keys.sort_values(
        ["stock_symbol", "session_idx_2000"]
    ).groupby("stock_symbol", sort=True):
        sessions, returns = series_by_symbol[str(symbol)]
        for session_idx in group["session_idx_2000"].to_numpy(dtype=int):
            pos = _position_for_session(sessions, int(session_idx), str(symbol))
            if _return_window(returns, pos, window_size) is not None:
                candidates.append((str(symbol), int(session_idx)))

    if not candidates:
        raise ValueError("no complete training windows are available for stability audit")

    sample_count = min(int(settings["stability_sample_windows"]), len(candidates))
    if str(settings.get("stability_sample_method", "evenly_spaced")).lower() == "random":
        selection_rng = np.random.default_rng(SEED)
        sample_indices = np.sort(
            selection_rng.choice(len(candidates), size=sample_count, replace=False)
        )
        sample_method = "random without replacement over eligible training stock/session keys (seed 42)"
    else:
        sample_indices = np.linspace(0, len(candidates) - 1, sample_count, dtype=int)
        sample_method = "evenly spaced over sorted eligible training stock/session keys"
    epsilon = float(settings["stability_epsilon"])
    dimension = int(settings["embedding_dimension"])
    delay = int(settings["delay"])
    rng = np.random.default_rng(SEED)
    checks: List[Dict[str, Any]] = []

    for sample_idx in sample_indices:
        symbol, session_idx = candidates[int(sample_idx)]
        sessions, returns = series_by_symbol[symbol]
        pos = _position_for_session(sessions, session_idx, symbol)
        window = _return_window(returns, pos, window_size)
        if window is None:
            raise RuntimeError("stability sample became invalid after candidate selection")
        perturbation = rng.uniform(-epsilon, epsilon, size=len(window))
        perturbed_window = window + perturbation
        max_delta = float(np.max(np.abs(perturbed_window - window)))
        base_cloud = takens_embedding(window, dimension, delay)
        perturbed_cloud = takens_embedding(perturbed_window, dimension, delay)
        filtration_max = float(grid_edges[-1])
        base_diagram = _h1_persistence_diagram(base_cloud, filtration_max)
        perturbed_diagram = _h1_persistence_diagram(
            perturbed_cloud, filtration_max
        )
        base_diagram_check = _validate_h1_diagram(base_diagram, filtration_max)
        perturbed_diagram_check = _validate_h1_diagram(
            perturbed_diagram, filtration_max
        )
        check = _stability_bound_check(
            base_diagram,
            perturbed_diagram,
            grid_edges,
            max_delta,
            dimension,
            base_cloud,
            perturbed_cloud,
        )
        check["diagram_valid"] = bool(
            base_diagram_check["valid"] and perturbed_diagram_check["valid"]
        )
        check["base_h1_pairs"] = base_diagram_check["n_pairs"]
        check["perturbed_h1_pairs"] = perturbed_diagram_check["n_pairs"]
        check["right_censored_h1_pairs"] = (
            base_diagram_check["right_censored_pairs"]
            + perturbed_diagram_check["right_censored_pairs"]
        )
        check["finite_deaths_above_cutoff"] = (
            base_diagram_check["finite_deaths_above_cutoff"]
            + perturbed_diagram_check["finite_deaths_above_cutoff"]
        )
        check["passed"] = bool(
            check["passed"]
            and check["diagram_valid"]
            and check["embedding_bound_passed"]
            and check["pairwise_distance_bound_passed"]
        )
        check["stock_symbol"] = symbol
        check["session_idx_2000"] = session_idx
        checks.append(check)

    failures = [c for c in checks if not c["passed"]]
    result = {
        "norm": "L1 of fixed-bin integrated Betti-1 feature vector",
        "input_norm": "L-infinity on the observed return window",
        "epsilon": epsilon,
        "embedding_dimension": dimension,
        "windows_checked": len(checks),
        "eligible_training_windows": len(candidates),
        "sample_method": sample_method,
        "sampled_stocks": len({c["stock_symbol"] for c in checks}),
        "passed": not failures,
        "diagram_valid_count": sum(c["diagram_valid"] for c in checks),
        "finite_deaths_above_cutoff_count": sum(
            c["finite_deaths_above_cutoff"] for c in checks
        ),
        "max_persistence_pairs": max(c["persistence_pairs"] for c in checks),
        "max_right_censored_h1_pairs_per_window": max(
            c["right_censored_h1_pairs"] for c in checks
        ),
        "max_embedding_point_displacement": max(
            c["max_embedding_point_displacement"] for c in checks
        ),
        "max_embedding_point_displacement_bound": max(
            c["embedding_point_displacement_bound"] for c in checks
        ),
        "max_pairwise_distance_change": max(
            c["max_pairwise_distance_change"] for c in checks
        ),
        "max_pairwise_distance_change_bound": max(
            c["pairwise_distance_change_bound"] for c in checks
        ),
        "bound_basis": (
            "conservative finite-window calculation using the Rips distance "
            "distortion and L1 interval-integral bound; sampled checks are not a proof"
        ),
        "max_observed_feature_l1": max(c["observed_feature_l1"] for c in checks),
        "max_calculated_bound": max(c["calculated_bound"] for c in checks),
        "failures": failures,
    }
    if include_checks:
        result["checks"] = checks
    if failures:
        warnings.warn(
            f"Betti-feature stability bound failed for {len(failures)} sampled windows",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


def _make_regressor(
    model_name: str,
    random_state: int,
    n_jobs: int,
    nystroem_components: int,
) -> Any:
    imputer = SimpleImputer(strategy="median")
    if model_name == "LinearRegression":
        return Pipeline(
            [("imputer", imputer), ("scaler", StandardScaler()), ("model", LinearRegression())]
        )
    if model_name == "SVR_RBF_Nystroem":
        return Pipeline(
            [
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                (
                    "kernel_map",
                    Nystroem(
                        kernel="rbf",
                        n_components=nystroem_components,
                        random_state=random_state,
                    ),
                ),
                (
                    "model",
                    LinearSVR(C=1.0, epsilon=0.01, max_iter=5000, random_state=random_state),
                ),
            ]
        )
    if model_name == "RandomForest":
        return Pipeline(
            [
                ("imputer", imputer),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=8,
                        min_samples_leaf=50,
                        max_features=0.5,
                        random_state=random_state,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
    if model_name == "XGBoost":
        return Pipeline(
            [
                ("imputer", imputer),
                (
                    "model",
                    xgb.XGBRegressor(
                        n_estimators=120,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=10,
                        reg_lambda=10.0,
                        objective="reg:squarederror",
                        tree_method="hist",
                        device="cpu",
                        n_jobs=n_jobs,
                        random_state=random_state,
                        verbosity=0,
                    ),
                ),
            ]
        )
    raise ValueError(f"unknown TDA comparison model: {model_name}")


def _regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    benchmark: np.ndarray | float,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    benchmark_values = np.broadcast_to(np.asarray(benchmark, dtype=float), y_true.shape)
    sse = float(np.sum((y_true - y_pred) ** 2))
    benchmark_sse = float(np.sum((y_true - benchmark_values) ** 2))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "oos_r2_vs_train_mean": float(1.0 - sse / benchmark_sse) if benchmark_sse > 0 else 0.0,
        "directional_accuracy_pct": float(np.mean((y_pred > 0) == (y_true > 0)) * 100.0),
    }


def _paired_block_bootstrap(
    paired: pd.DataFrame,
    replicates: int,
    block_sessions: int,
    random_state: int,
) -> Dict[str, List[float]]:
    """Estimate paired metric-difference intervals by resampling date blocks within folds."""
    required = {
        "fold_id",
        "origin_date",
        "y_true",
        "pred_base",
        "pred_tda",
        "train_mean",
    }
    if not required.issubset(paired.columns):
        raise ValueError(f"paired predictions are missing columns: {sorted(required - set(paired.columns))}")
    if paired.empty:
        raise ValueError("cannot bootstrap an empty paired prediction frame")

    frame = paired.copy()
    frame["origin_date"] = pd.to_datetime(frame["origin_date"])
    frame["abs_base"] = np.abs(frame["y_true"] - frame["pred_base"])
    frame["abs_tda"] = np.abs(frame["y_true"] - frame["pred_tda"])
    frame["sq_base"] = np.square(frame["y_true"] - frame["pred_base"])
    frame["sq_tda"] = np.square(frame["y_true"] - frame["pred_tda"])
    frame["sq_benchmark"] = np.square(frame["y_true"] - frame["train_mean"])
    frame["correct_base"] = ((frame["pred_base"] > 0) == (frame["y_true"] > 0)).astype(float)
    frame["correct_tda"] = ((frame["pred_tda"] > 0) == (frame["y_true"] > 0)).astype(float)
    columns = [
        "n",
        "abs_base",
        "abs_tda",
        "sq_base",
        "sq_tda",
        "sq_benchmark",
        "correct_base",
        "correct_tda",
    ]
    daily = (
        frame.groupby(["fold_id", "origin_date"], sort=True)
        .agg(
            n=("y_true", "size"),
            abs_base=("abs_base", "sum"),
            abs_tda=("abs_tda", "sum"),
            sq_base=("sq_base", "sum"),
            sq_tda=("sq_tda", "sum"),
            sq_benchmark=("sq_benchmark", "sum"),
            correct_base=("correct_base", "sum"),
            correct_tda=("correct_tda", "sum"),
        )
        .reset_index()
    )
    fold_daily = [
        group[columns].to_numpy(dtype=float)
        for _, group in daily.groupby("fold_id", sort=True)
    ]
    rng = np.random.default_rng(random_state)
    block = max(1, int(block_sessions))
    deltas = np.empty((int(replicates), 4), dtype=float)

    for replicate in range(int(replicates)):
        totals = np.zeros(len(columns), dtype=float)
        for values in fold_daily:
            n_dates = len(values)
            n_blocks = (n_dates + block - 1) // block
            starts = rng.integers(0, n_dates, size=n_blocks)
            day_offsets = np.arange(block, dtype=int)
            sampled = ((starts[:, None] + day_offsets[None, :]) % n_dates).ravel()[:n_dates]
            totals += values[sampled].sum(axis=0)

        n_rows, abs_base, abs_tda, sq_base, sq_tda, sq_benchmark, correct_base, correct_tda = totals
        mae_delta = (abs_tda - abs_base) / n_rows
        rmse_delta = np.sqrt(sq_tda / n_rows) - np.sqrt(sq_base / n_rows)
        r2_delta = (sq_base - sq_tda) / sq_benchmark if sq_benchmark > 0 else 0.0
        direction_delta = (correct_tda - correct_base) / n_rows * 100.0
        deltas[replicate] = [mae_delta, rmse_delta, r2_delta, direction_delta]

    return {
        metric: [
            float(np.quantile(deltas[:, idx], 0.025)),
            float(np.quantile(deltas[:, idx], 0.975)),
        ]
        for idx, metric in enumerate(
            ["mae_delta", "rmse_delta", "oos_r2_delta", "directional_accuracy_delta_pct"]
        )
    }


def _paired_comparison(
    paired: pd.DataFrame,
    scope: str,
    model_name: str,
    settings: Dict[str, Any],
    random_state: int,
    fold_id: int | None = None,
    regime: str | None = None,
) -> Dict[str, Any]:
    y_true = paired["y_true"].to_numpy(dtype=float)
    train_mean = paired["train_mean"].to_numpy(dtype=float)
    base_metrics = _regression_metrics(y_true, paired["pred_base"].to_numpy(float), train_mean)
    tda_metrics = _regression_metrics(y_true, paired["pred_tda"].to_numpy(float), train_mean)
    result: Dict[str, Any] = {
        "scope": scope,
        "model": model_name,
        "fold_id": fold_id,
        "regime": regime,
        "n_validation": int(len(paired)),
        "n_origin_dates": int(paired["origin_date"].nunique()),
        "base_metrics": base_metrics,
        "tda_metrics": tda_metrics,
        "paired_delta_tda_minus_base": {
            "mae": tda_metrics["mae"] - base_metrics["mae"],
            "rmse": tda_metrics["rmse"] - base_metrics["rmse"],
            "oos_r2": tda_metrics["oos_r2_vs_train_mean"] - base_metrics["oos_r2_vs_train_mean"],
            "directional_accuracy_pct": (
                tda_metrics["directional_accuracy_pct"] - base_metrics["directional_accuracy_pct"]
            ),
        },
        "ci_method": "paired moving-block bootstrap over origin dates, stratified by fold",
        "confidence_level": 0.95,
        "bootstrap_replicates": int(settings["bootstrap_replicates"]),
        "bootstrap_block_sessions": int(settings["bootstrap_block_sessions"]),
        "paired_delta_ci95": _paired_block_bootstrap(
            paired,
            int(settings["bootstrap_replicates"]),
            int(settings["bootstrap_block_sessions"]),
            random_state,
        ),
    }
    return result


def run_tda_experiment() -> Dict[str, Any]:
    """Compare base and TDA-augmented models on all pre-test walk-forward folds."""
    started = time.time()
    settings = load_yaml(CONFIG_DIR / "tda.yaml")
    df_panel = pd.read_parquet(DATA_V2_DIR / "ml_panel.parquet")
    if df_panel.duplicated(["stock_symbol", "session_idx_2000"]).any():
        raise ValueError("base ML panel contains duplicate stock/session keys")

    horizon = int(settings["primary_horizon"])
    target = f"target_ret_{horizon}"
    pretest_panel = df_panel.loc[df_panel["partition"] != "test"].copy()
    panel_for_split = pretest_panel.dropna(subset=[target]).reset_index(drop=True)
    symbols = sorted(pretest_panel["stock_symbol"].dropna().astype(str).unique().tolist())
    max_pretest_session = int(pretest_panel["session_idx_2000"].max())
    df_stock = pd.read_parquet(
        DATA_V2_DIR / "cleaned_stock_data.parquet",
        columns=["stock_symbol", "session_idx_2000", "adj_close"],
    )
    df_stock = df_stock.loc[
        df_stock["stock_symbol"].isin(symbols)
        & (df_stock["session_idx_2000"] <= max_pretest_session)
    ].copy()
    folds = get_purged_walk_forward_folds(panel_for_split, horizon=horizon)
    split_settings = load_yaml(CONFIG_DIR / "splits.yaml")
    configured_fold_ids = [
        int(f["fold_id"]) for f in split_settings["walk_forward_cv"]["folds"]
    ]
    available_fold_ids = [int(f["fold_id"]) for f in folds]
    if available_fold_ids != configured_fold_ids:
        raise ValueError(
            f"expected all configured validation folds {configured_fold_ids}, got {available_fold_ids}"
        )

    series_by_symbol = _prepare_stock_series(df_stock, symbols)
    with open(DATA_V2_DIR / "feature_sets.json", "r", encoding="utf-8") as f:
        feature_sets = json.load(f)
    base_features = feature_sets["Set_C_Full"]
    tda_features = [f"{FEATURE_PREFIX}{i:02d}" for i in range(int(settings["betti_grid_bins"]))]
    if len(base_features) != 73 or len(base_features) + len(tda_features) != 105:
        raise ValueError(
            f"expected 73 base and 105 augmented features, got {len(base_features)} and "
            f"{len(base_features) + len(tda_features)}"
        )
    absent = sorted(set(base_features) - set(panel_for_split.columns))
    if absent:
        raise ValueError(f"base ML panel is missing required features: {absent}")

    n_jobs = max(1, int(settings["n_jobs"]))
    model_families = ["LinearRegression", "SVR_RBF_Nystroem", "RandomForest", "XGBoost"]
    model_specifications = {
        "LinearRegression": {
            "imputer": "median",
            "scaler": "StandardScaler",
            "estimator": "sklearn LinearRegression",
        },
        "SVR_RBF_Nystroem": {
            "imputer": "median",
            "scaler": "StandardScaler",
            "nystroem_kernel": "rbf",
            "nystroem_components": int(settings["nystroem_components"]),
            "linear_svr": {"C": 1.0, "epsilon": 0.01, "max_iter": 5000},
            "random_state": SEED,
        },
        "RandomForest": {
            "imputer": "median",
            "n_estimators": 120,
            "max_depth": 8,
            "min_samples_leaf": 50,
            "max_features": 0.5,
            "random_state": SEED,
            "n_jobs": n_jobs,
        },
        "XGBoost": {
            "imputer": "median",
            "n_estimators": 120,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 10,
            "reg_lambda": 10.0,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "device": "cpu",
            "random_state": SEED,
            "n_jobs": max(1, int(settings["n_jobs"])),
        },
    }
    feature_rows: List[pd.DataFrame] = []
    prediction_frames: List[pd.DataFrame] = []
    metric_records: List[Dict[str, Any]] = []
    stability_folds: List[Dict[str, Any]] = []
    fold_records: List[Dict[str, Any]] = []
    fold_paired: Dict[Tuple[int, str], pd.DataFrame] = {}

    for fold in folds:
        fold_id = int(fold["fold_id"])
        train_idx = np.asarray(fold["train_idx"], dtype=int)
        validation_idx = np.asarray(fold["val_idx"], dtype=int)
        if not len(train_idx) or not len(validation_idx):
            raise ValueError(f"fold {fold_id} has an empty train or validation partition")
        train_keys = panel_for_split.loc[
            train_idx, ["stock_symbol", "session_idx_2000"]
        ].copy()
        fold_rows = np.unique(np.concatenate([train_idx, validation_idx]))
        fold_panel = panel_for_split.loc[fold_rows].copy()
        fold_panel["__row_id"] = fold_panel.index
        grid_edges = _fit_filtration_grid(series_by_symbol, train_keys, settings)
        tasks = []
        for symbol, group in fold_panel.groupby("stock_symbol", sort=True):
            sessions, returns = series_by_symbol[str(symbol)]
            tasks.append(
                delayed(_build_symbol_feature_rows)(
                    str(symbol),
                    sessions,
                    returns,
                    group["session_idx_2000"].to_numpy(dtype=int),
                    grid_edges,
                    settings,
                )
            )
        fold_features = pd.concat(
            Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(tasks),
            ignore_index=True,
        )
        if fold_features.duplicated(["stock_symbol", "session_idx_2000"]).any():
            raise ValueError(f"fold {fold_id} TDA features contain duplicate stock/session keys")
        fold_features.insert(0, "fold_id", fold_id)
        feature_rows.append(fold_features)
        features_without_fold = fold_features.drop(columns="fold_id")
        fold_data = fold_panel.merge(
            features_without_fold,
            on=["stock_symbol", "session_idx_2000"],
            how="left",
            validate="one_to_one",
        )
        if fold_data["tda_valid"].isna().any():
            raise RuntimeError(f"fold {fold_id} did not receive aligned TDA features")
        valid = fold_data["tda_valid"].to_numpy(dtype=bool)
        row_ids = fold_data["__row_id"].to_numpy(dtype=int)
        train_mask = np.isin(row_ids, train_idx) & valid
        validation_mask = np.isin(row_ids, validation_idx) & valid
        train_data = fold_data.loc[train_mask]
        validation_data = fold_data.loc[validation_mask]
        if train_data.empty or validation_data.empty:
            raise ValueError(f"fold {fold_id} has no common continuous-window train/validation rows")
        y_train = train_data[target].to_numpy(dtype=float)
        y_val = validation_data[target].to_numpy(dtype=float)
        train_mean = float(np.mean(y_train))
        fold_stability = run_stability_audit(series_by_symbol, train_keys, grid_edges, settings)
        stability_folds.append(
            {
                "fold_id": fold_id,
                "regime": fold["regime"],
                "grid_max": float(grid_edges[-1]),
                "grid_edges": [float(value) for value in grid_edges],
                "training_rows_for_grid": int(len(train_keys)),
                "continuous_training_rows": int(len(train_data)),
                "continuous_validation_rows": int(len(validation_data)),
                **fold_stability,
            }
        )
        fold_records.append(
            {
                "fold_id": fold_id,
                "regime": fold["regime"],
                "train_end": fold["max_train_date"],
                "validation_start": fold["val_start_date"],
                "validation_end": fold["val_end_date"],
                "purge_gap_sessions": int(fold["gap_sessions"]),
                "n_training_targets_before_continuity_filter": int(len(train_idx)),
                "n_validation_targets_before_continuity_filter": int(len(validation_idx)),
                "n_train_common_rows": int(len(train_data)),
                "n_validation_common_rows": int(len(validation_data)),
                "tda_valid_train_rows": int(len(train_data)),
                "tda_valid_validation_rows": int(len(validation_data)),
                "filtration_grid_max": float(grid_edges[-1]),
                "test_partition_used": False,
            }
        )
        print(
            f"Fold {fold_id}: training-only grid max={grid_edges[-1]:.8f}; "
            f"common continuous rows train={len(train_data):,}, validation={len(validation_data):,}.",
            flush=True,
        )

        for model_index, model_name in enumerate(model_families):
            model_predictions: Dict[str, np.ndarray] = {}
            for feature_set_name, features in (
                ("Set_C_Full", base_features),
                ("Set_C_Full_Plus_TDA", base_features + tda_features),
            ):
                model = _make_regressor(
                    model_name,
                    SEED,
                    n_jobs,
                    int(settings["nystroem_components"]),
                )
                x_train = train_data[features].to_numpy(dtype=float)
                x_val = validation_data[features].to_numpy(dtype=float)
                predictions = np.asarray(
                    model.fit(x_train, y_train).predict(x_val), dtype=float
                )
                if not np.isfinite(predictions).all():
                    raise RuntimeError(
                        f"{model_name} produced non-finite predictions on fold {fold_id}"
                    )
                model_predictions[feature_set_name] = predictions
                metric_values = _regression_metrics(
                    y_val, predictions, np.full(len(y_val), train_mean)
                )
                metric_records.append(
                    {
                        "fold_id": fold_id,
                        "regime": fold["regime"],
                        "horizon": horizon,
                        "model": model_name,
                        "feature_set": feature_set_name,
                        "n_train": int(len(train_data)),
                        "n_validation": int(len(validation_data)),
                        "validation_start": fold["val_start_date"],
                        "validation_end": fold["val_end_date"],
                        "purge_gap_sessions": int(fold["gap_sessions"]),
                        "n_features": int(len(features)),
                        **metric_values,
                    }
                )
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "fold_id": fold_id,
                            "regime": fold["regime"],
                            "model": model_name,
                            "feature_set": feature_set_name,
                            "stock_symbol": validation_data["stock_symbol"].to_numpy(),
                            "session_idx_2000": validation_data["session_idx_2000"].to_numpy(),
                            "origin_date": validation_data["origin_date"].to_numpy(),
                            "y_true": y_val,
                            "prediction": predictions,
                            "train_mean": train_mean,
                        }
                    )
                )

            paired = pd.DataFrame(
                {
                    "fold_id": fold_id,
                    "regime": fold["regime"],
                    "model": model_name,
                    "stock_symbol": validation_data["stock_symbol"].to_numpy(),
                    "session_idx_2000": validation_data["session_idx_2000"].to_numpy(),
                    "origin_date": validation_data["origin_date"].to_numpy(),
                    "y_true": y_val,
                    "train_mean": train_mean,
                    "pred_base": model_predictions["Set_C_Full"],
                    "pred_tda": model_predictions["Set_C_Full_Plus_TDA"],
                }
            )
            fold_paired[(fold_id, model_name)] = paired

    prediction_frame = pd.concat(prediction_frames, ignore_index=True)
    prediction_wide = prediction_frame.pivot(
        index=[
            "fold_id",
            "regime",
            "model",
            "stock_symbol",
            "session_idx_2000",
            "origin_date",
            "y_true",
            "train_mean",
        ],
        columns="feature_set",
        values="prediction",
    ).reset_index()
    prediction_wide.columns.name = None
    prediction_wide = prediction_wide.rename(
        columns={
            "Set_C_Full": "pred_base",
            "Set_C_Full_Plus_TDA": "pred_tda",
        }
    )
    if prediction_wide[["pred_base", "pred_tda"]].isna().any().any():
        raise RuntimeError("paired validation predictions are not one-to-one across feature sets")

    comparisons: List[Dict[str, Any]] = []
    for model_index, model_name in enumerate(model_families):
        all_model_rows = prediction_wide.loc[prediction_wide["model"] == model_name]
        comparisons.append(
            _paired_comparison(
                all_model_rows,
                "all_validation_folds",
                model_name,
                settings,
                SEED + model_index,
            )
        )
        for fold in folds:
            fold_id = int(fold["fold_id"])
            paired = fold_paired[(fold_id, model_name)]
            comparisons.append(
                _paired_comparison(
                    paired,
                    f"fold_{fold_id}",
                    model_name,
                    settings,
                    SEED + fold_id * 100 + model_index,
                    fold_id,
                    fold["regime"],
                )
            )
            if fold_id == 5:
                dates = pd.to_datetime(paired["origin_date"])
                for year, label in ((2022, "2022 stress"), (2023, "2023 recovery")):
                    year_rows = paired.loc[dates.dt.year == year]
                    if not year_rows.empty:
                        comparisons.append(
                            _paired_comparison(
                                year_rows,
                                f"fold_5_{year}",
                                model_name,
                                settings,
                                SEED + year * 100 + model_index,
                                fold_id,
                                label,
                            )
                        )

    comparison_by_scope_model = {
        (entry["scope"], entry["model"]): entry for entry in comparisons
    }
    for record in metric_records:
        comparison = comparison_by_scope_model[
            (f"fold_{record['fold_id']}", record["model"])
        ]
        deltas = comparison["paired_delta_tda_minus_base"]
        intervals = comparison["paired_delta_ci95"]
        is_augmented = record["feature_set"] == "Set_C_Full_Plus_TDA"
        record["mae_delta_vs_base"] = deltas["mae"] if is_augmented else 0.0
        record["rmse_delta_vs_base"] = deltas["rmse"] if is_augmented else 0.0
        record["oos_r2_delta_vs_base"] = deltas["oos_r2"] if is_augmented else 0.0
        record["directional_accuracy_delta_pct_vs_base"] = (
            deltas["directional_accuracy_pct"] if is_augmented else 0.0
        )
        for metric, bounds in intervals.items():
            record[f"{metric}_ci95_low"] = bounds[0] if is_augmented else 0.0
            record[f"{metric}_ci95_high"] = bounds[1] if is_augmented else 0.0

    metrics = pd.DataFrame(metric_records)
    regime_metrics = pd.DataFrame(
        [
            {
                "scope": item["scope"],
                "fold_id": item["fold_id"],
                "regime": item["regime"],
                "model": item["model"],
                "n_validation": item["n_validation"],
                "n_origin_dates": item["n_origin_dates"],
                **{f"base_{key}": value for key, value in item["base_metrics"].items()},
                **{f"tda_{key}": value for key, value in item["tda_metrics"].items()},
                **{f"delta_{key}": value for key, value in item["paired_delta_tda_minus_base"].items()},
                **{
                    f"{key}_ci95_low": bounds[0]
                    for key, bounds in item["paired_delta_ci95"].items()
                },
                **{
                    f"{key}_ci95_high": bounds[1]
                    for key, bounds in item["paired_delta_ci95"].items()
                },
            }
            for item in comparisons
        ]
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_V2_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)
    regime_metrics.to_csv(REGIME_METRICS_PATH, index=False)
    prediction_wide.to_parquet(PREDICTIONS_PATH, index=False)
    pd.concat(feature_rows, ignore_index=True).to_parquet(PANEL_PATH, index=False)
    stability = {
        "norm": "L1 of fixed-bin integrated Betti-1 feature vector",
        "input_norm": "L-infinity on the observed return window",
        "test_partition_used": False,
        "all_folds_passed": all(item["passed"] for item in stability_folds),
        "folds": stability_folds,
        "bound_basis": (
            "partial-matching aggregate: matched and unmatched bars each contribute "
            "at most 2*delta_R, giving 4*N*delta_R = 8*N*sqrt(d)*epsilon; "
            "sampled checks are not a proof"
        ),
    }
    with open(STABILITY_PATH, "w", encoding="utf-8") as f:
        json.dump(stability, f, indent=2)

    config_hash = compute_config_hash(
        {
            "tda_settings": settings,
            "split_settings": split_settings,
            "model_specifications": model_specifications,
            "base_features": base_features,
            "tda_features": tda_features,
        }
    )
    result = {
        "experiment": "CSE v2 Set_C_Full versus Set_C_Full plus TDA Betti features",
        "config_hash": config_hash,
        "settings": settings,
        "models": model_specifications,
        "feature_sets": {
            "base": "Set_C_Full",
            "base_feature_count": len(base_features),
            "augmented": "Set_C_Full_Plus_TDA",
            "tda_feature_count": len(tda_features),
            "augmented_feature_count": len(base_features) + len(tda_features),
        },
        "source_stock_observations": int(len(df_stock)),
        "pretest_panel_rows": int(len(pretest_panel)),
        "folds": fold_records,
        "pooled_validation_comparisons": [
            item for item in comparisons if item["scope"] == "all_validation_folds"
        ],
        "fold_and_regime_comparisons": [
            item for item in comparisons if item["scope"] != "all_validation_folds"
        ],
        "stability_audit": stability,
        "metrics_file": str(METRICS_PATH),
        "regime_metrics_file": str(REGIME_METRICS_PATH),
        "oof_predictions_file": str(PREDICTIONS_PATH),
        "feature_panel_file": str(PANEL_PATH),
        "test_partition_excluded_before_feature_generation": True,
        "test_partition_used": False,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"TDA features saved: {PANEL_PATH}", flush=True)
    print(f"Five-fold validation metrics saved: {METRICS_PATH}", flush=True)
    print(metrics.to_string(index=False), flush=True)
    print(f"Stability audits passed: {stability['all_folds_passed']}", flush=True)
    print(f"Completed in {result['elapsed_seconds']:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    run_tda_experiment()
