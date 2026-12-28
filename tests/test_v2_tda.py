"""Focused tests for causal TDA embedding and Betti-curve vectorization."""

import numpy as np
import pandas as pd
import pytest

import src.v2.tda_experiment as tda_experiment
from src.v2.tda_experiment import (
    _build_symbol_feature_rows,
    _h1_persistence_diagram,
    _paired_block_bootstrap,
    _prepare_stock_series,
    _return_window,
    _stability_bound_check,
    _validate_h1_diagram,
    betti_curve_bin_integrals,
    takens_embedding,
)


def test_takens_embedding_uses_current_and_past_returns():
    embedded = takens_embedding(np.array([0.1, 0.2, 0.3, 0.4]), dimension=2, delay=1)

    np.testing.assert_allclose(
        embedded,
        np.array([[0.2, 0.1], [0.3, 0.2], [0.4, 0.3]]),
    )


def test_takens_embedding_rejects_invalid_windows():
    with pytest.raises(ValueError, match="finite"):
        takens_embedding(np.array([0.1, np.nan, 0.3]))
    with pytest.raises(ValueError, match="too short"):
        takens_embedding(np.array([0.1]), dimension=2, delay=1)


def test_betti_curve_integrals_bin_persistence_lifetimes():
    diagram = np.array([[0.1, 0.5], [0.25, 0.75]])
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    features = betti_curve_bin_integrals(diagram, edges)

    np.testing.assert_allclose(features, np.array([0.15, 0.5, 0.25, 0.0]))
    assert len(features) == len(edges) - 1


def test_tda_return_windows_do_not_bridge_missing_sessions():
    df = pd.DataFrame(
        {
            "stock_symbol": ["A"] * 9,
            "session_idx_2000": [0, 1, 2, 4, 5, 6, 7, 8, 9],
            "adj_close": [100, 101, 102, 103, 104, 105, 106, 107, 108],
        }
    )
    _, returns = _prepare_stock_series(df, ["A"])["A"]

    assert np.isnan(returns[3])
    assert _return_window(returns, position=5, window_observations=3) is None
    valid = _return_window(returns, position=8, window_observations=5)
    assert valid is not None
    assert np.isfinite(valid).all()


def test_tda_features_use_only_returns_through_the_origin_and_fixed_grid(monkeypatch):
    observed = {}

    def fake_ripser(point_cloud, maxdim, thresh):
        observed["point_cloud"] = point_cloud.copy()
        observed["maxdim"] = maxdim
        observed["thresh"] = thresh
        empty_diagram = np.empty((0, 2))
        return {"dgms": [empty_diagram, empty_diagram]}

    monkeypatch.setattr(tda_experiment, "ripser", fake_ripser)
    returns = np.array([np.nan, 0.1, 0.2, 0.3, 0.4, 0.5, 9.0, 10.0])
    features = _build_symbol_feature_rows(
        "A",
        sessions=np.arange(len(returns)),
        returns=returns,
        origin_sessions=np.array([5]),
        grid_edges=np.array([0.0, 1.0]),
        settings={
            "window_observations": 4,
            "embedding_dimension": 2,
            "delay": 1,
        },
    )

    np.testing.assert_allclose(
        observed["point_cloud"],
        np.array([[0.3, 0.2], [0.4, 0.3], [0.5, 0.4]]),
    )
    assert observed["maxdim"] == 1
    assert observed["thresh"] == 1.0
    assert features["tda_valid"].tolist() == [1]


def test_stability_audit_diagrams_use_feature_filtration_cutoff(monkeypatch):
    observed = []

    def fake_ripser(point_cloud, maxdim, thresh):
        observed.append((maxdim, thresh))
        empty_diagram = np.empty((0, 2))
        return {"dgms": [empty_diagram, empty_diagram]}

    monkeypatch.setattr(tda_experiment, "ripser", fake_ripser)
    _h1_persistence_diagram(np.array([[0.0, 0.0], [1.0, 0.0]]), 0.75)

    assert observed == [(1, 0.75)]


def test_betti_feature_vector_uses_conservative_stability_bound():
    base = np.array([[0.1, 0.6]])
    perturbed = np.array([[0.10001, 0.60001]])
    edges = np.linspace(0.0, 1.0, 33)

    result = _stability_bound_check(
        base,
        perturbed,
        edges,
        max_input_delta=0.00001,
        dimension=2,
    )

    assert result["passed"] is True
    expected_bound = 4.0 * 0.00001 * np.sqrt(2)
    assert result["calculated_bound"] == pytest.approx(expected_bound)
    assert result["observed_feature_l1"] <= result["calculated_bound"]


def test_stability_bound_checks_takens_point_and_rips_edge_perturbations():
    base_cloud = np.array([[0.0, 0.0], [0.2, 0.1], [0.4, 0.2]])
    perturbed_cloud = base_cloud + np.array([[0.00001, -0.00001]] * 3)
    epsilon = float(np.max(np.abs(perturbed_cloud - base_cloud)))

    result = _stability_bound_check(
        np.empty((0, 2)),
        np.empty((0, 2)),
        np.array([0.0, 0.5]),
        max_input_delta=epsilon,
        dimension=2,
        base_cloud=base_cloud,
        perturbed_cloud=perturbed_cloud,
    )

    assert result["embedding_bound_passed"] is True
    assert result["pairwise_distance_bound_passed"] is True
    assert result["max_embedding_point_displacement"] <= result[
        "embedding_point_displacement_bound"
    ]
    assert result["max_pairwise_distance_change"] <= result[
        "pairwise_distance_change_bound"
    ]


def test_h1_diagram_cutoff_validation_accepts_right_censoring_only():
    right_censored = _validate_h1_diagram(
        np.array([[0.1, np.inf]]),
        filtration_max=0.5,
    )
    beyond_cutoff = _validate_h1_diagram(
        np.array([[0.1, 0.6]]),
        filtration_max=0.5,
    )

    assert right_censored["valid"] is True
    assert right_censored["right_censored_pairs"] == 1
    assert beyond_cutoff["valid"] is False
    assert beyond_cutoff["finite_deaths_above_cutoff"] == 1


def test_paired_block_bootstrap_returns_zero_interval_for_identical_predictions():
    paired = pd.DataFrame(
        {
            "fold_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "origin_date": pd.to_datetime(
                [
                    "2015-01-01",
                    "2015-01-02",
                    "2015-01-03",
                    "2015-01-04",
                    "2017-01-01",
                    "2017-01-02",
                    "2017-01-03",
                    "2017-01-04",
                ]
            ),
            "y_true": [0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 0.4, -0.3],
            "pred_base": [0.0] * 8,
            "pred_tda": [0.0] * 8,
            "train_mean": [0.0] * 8,
        }
    )

    intervals = _paired_block_bootstrap(
        paired,
        replicates=100,
        block_sessions=2,
        random_state=42,
    )

    assert intervals == {
        "mae_delta": [0.0, 0.0],
        "rmse_delta": [0.0, 0.0],
        "oos_r2_delta": [0.0, 0.0],
        "directional_accuracy_delta_pct": [0.0, 0.0],
    }
