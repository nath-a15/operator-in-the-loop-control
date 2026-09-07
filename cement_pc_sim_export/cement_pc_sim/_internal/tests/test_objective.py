"""Tests for the ``Objective(weights)`` class — sub-objective decomposition,
score / cost duality, and inverse-RL plumbing.
"""

from __future__ import annotations

import pytest

from cement_pc_sim.task import (
    Objective,
    TaskMetrics,
)


@pytest.fixture
def in_band_metrics() -> TaskMetrics:
    return TaskMetrics(
        specific_fuel_gj_per_t=2.0,
        doc_error_pct=0.0,
        t_pc_soft_slack_lower=15.0,    # 15°C above soft band low
        t_pc_soft_slack_upper=15.0,    # 15°C below soft band high
        hard_violation=False,
    )


@pytest.fixture
def out_of_band_metrics() -> TaskMetrics:
    return TaskMetrics(
        specific_fuel_gj_per_t=4.0,
        doc_error_pct=-10.0,           # 10% below DoC band
        t_pc_soft_slack_lower=-5.0,    # 5°C below soft band low
        t_pc_soft_slack_upper=10.0,
        hard_violation=False,
    )


@pytest.fixture
def hard_violation_metrics() -> TaskMetrics:
    return TaskMetrics(
        specific_fuel_gj_per_t=2.0,
        doc_error_pct=0.0,
        t_pc_soft_slack_lower=20.0,
        t_pc_soft_slack_upper=20.0,
        hard_violation=True,
    )


class TestObjective:
    def test_in_band_cost_is_just_specific_fuel(self, in_band_metrics):
        # When DoC is in band and T is in soft band and no hard violation,
        # only the specific-fuel component contributes.
        obj = Objective()
        cost = obj.cost(in_band_metrics)
        assert cost == pytest.approx(obj.w_specific_fuel * 2.0)

    def test_score_is_negative_cost(self, in_band_metrics):
        obj = Objective()
        assert obj.score(in_band_metrics) == pytest.approx(-obj.cost(in_band_metrics))

    def test_decomposition_sums_to_cost(self, out_of_band_metrics):
        obj = Objective()
        components = obj.decompose(out_of_band_metrics)
        assert sum(components.values()) == pytest.approx(obj.cost(out_of_band_metrics))

    def test_decomposition_keys_are_named_components(self, out_of_band_metrics):
        obj = Objective()
        components = obj.decompose(out_of_band_metrics)
        assert set(components.keys()) == {
            "specific_fuel", "doc_error", "soft_violation", "hard_violation",
        }

    def test_doc_error_is_absolute(self):
        # An undershoot of 10% should cost the same as an overshoot of 10%.
        m_under = TaskMetrics(specific_fuel_gj_per_t=0, doc_error_pct=-10,
                              t_pc_soft_slack_lower=10, t_pc_soft_slack_upper=10,
                              hard_violation=False)
        m_over = TaskMetrics(specific_fuel_gj_per_t=0, doc_error_pct=10,
                             t_pc_soft_slack_lower=10, t_pc_soft_slack_upper=10,
                             hard_violation=False)
        obj = Objective()
        assert obj.cost(m_under) == pytest.approx(obj.cost(m_over))

    def test_soft_violation_only_when_outside_band(self):
        # Slacks of (15, 15) — both inside band → no soft cost.
        m_inside = TaskMetrics(specific_fuel_gj_per_t=0, doc_error_pct=0,
                               t_pc_soft_slack_lower=15, t_pc_soft_slack_upper=15,
                               hard_violation=False)
        # Slack of (-5, 15) — 5°C below soft band → 5°C of soft cost.
        m_below = TaskMetrics(specific_fuel_gj_per_t=0, doc_error_pct=0,
                              t_pc_soft_slack_lower=-5, t_pc_soft_slack_upper=15,
                              hard_violation=False)
        obj = Objective()
        assert obj.cost(m_inside) == pytest.approx(0.0)
        assert obj.cost(m_below) == pytest.approx(obj.w_soft_violation * 5.0)

    def test_hard_violation_dominates(self, hard_violation_metrics):
        obj = Objective()
        # Hard-violation weight is 100 by default; it must dominate the
        # other components so the optimizer doesn't trade them off.
        components = obj.decompose(hard_violation_metrics)
        other = sum(v for k, v in components.items() if k != "hard_violation")
        assert components["hard_violation"] > 10 * other

    def test_custom_weights_change_cost(self, out_of_band_metrics):
        # The whole point of weights: changing them changes the cost.
        # An inverse-RL learner must be able to fit weights that match
        # the operator's revealed preferences.
        a = Objective(w_doc_error=0.5).cost(out_of_band_metrics)
        b = Objective(w_doc_error=2.0).cost(out_of_band_metrics)
        assert a != b
        # Higher weight on doc_error → higher cost when DoC is off-band.
        assert b > a
