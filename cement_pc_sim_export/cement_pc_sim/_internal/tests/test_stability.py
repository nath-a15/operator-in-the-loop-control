"""Stability contract for the share package.

Reuses the scenarios in ``stability_check.CONTRACT`` but applies them to
the share package's :func:`process_env.default_config` (which lifts the
fuel cap). If a parameter or config change ever destabilises any
scenario, the share package will fail to ship — these tests gate the
export.
"""

from __future__ import annotations

import pytest

from cement_pc_sim._internal.stability_check import (
    CONTRACT,
    stability_penalty,
    stability_report,
)
from cement_pc_sim.process_env import default_config


@pytest.fixture(scope="module")
def report() -> dict[str, dict]:
    return stability_report(default_config())


@pytest.mark.parametrize("scenario", list(CONTRACT.keys()))
def test_scenario_passes_with_default_config(report, scenario):
    res = report[scenario]
    assert res["passed"], (
        f"Scenario {scenario!r} failed contract: "
        f"has_nan={res['has_nan']}, "
        f"t_pc range=[{res['t_pc_min']:.1f}, {res['t_pc_max']:.1f}], "
        f"settled={res['settled']}, final={res['final_t_pc']:.1f}"
    )


def test_no_scenario_produces_nan(report):
    for name, res in report.items():
        assert not res["has_nan"], f"{name} produced NaN in t_pc"


def test_jacobian_eigenvalues_have_damping_margin():
    # The default config must clear the linearised damping margin at every
    # reference grid point. Lifting the fuel cap must not destabilise it.
    assert stability_penalty(default_config()) == pytest.approx(0.0, abs=1e-9)
