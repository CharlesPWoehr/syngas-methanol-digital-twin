import numpy as np
import pytest

from methanol_twin.model import (
    INDEX,
    SCENARIOS,
    ProcessConfig,
    equilibrium_constants,
    equilibrium_flows,
    reaction_rates_mol_kg_s,
    simulate_loop,
)
from methanol_twin.optimization import monte_carlo, optimize_loop, sensitivity_analysis


def test_config_validation_rejects_bad_composition():
    config = ProcessConfig(composition={"H2": 0.8, "CO": 0.1})
    with pytest.raises(ValueError, match="sum to 1"):
        config.validate()


def test_stoichiometric_number_for_base_feed():
    assert ProcessConfig().stoichiometric_number() == pytest.approx(2.0333333)


def test_equilibrium_flows_satisfy_both_reaction_quotients():
    inlet = np.array([600.0, 150.0, 1800.0, 10.0, 10.0, 250.0, 60.0])
    temperature = 523.15
    pressure = 75.0
    outlet = equilibrium_flows(temperature, pressure, inlet)
    y = outlet / outlet.sum()
    p = pressure * y
    k1, k3 = equilibrium_constants(temperature)
    q1 = p[3] * p[4] / (p[1] * p[2] ** 3)
    q3 = p[1] * p[2] / (p[0] * p[4])
    assert q1 == pytest.approx(k1, rel=2e-6)
    assert q3 == pytest.approx(k3, rel=2e-6)
    assert np.all(outlet >= 0)


def test_rates_vanish_at_equilibrium():
    inlet = np.array([600.0, 150.0, 1800.0, 10.0, 10.0, 250.0, 60.0])
    equilibrium = equilibrium_flows(523.15, 75.0, inlet)
    rates = reaction_rates_mol_kg_s(523.15, 75.0, equilibrium)
    assert np.max(np.abs(rates)) < 2e-7


def test_base_loop_converges_and_closes_atom_balances():
    result = simulate_loop(ProcessConfig())
    assert result.tear_residual_kmol_h < 0.005
    assert max(result.atom_balance_relative_error.values()) < 1e-5
    assert 500 < result.kpis["methanol_production_tonne_day"] < 900
    assert 60 < result.kpis["carbon_efficiency_percent"] < 100
    assert result.kpis["hotspot_temperature_c"] < 310
    assert result.streams_kmol_h["recycle"].sum() > result.streams_kmol_h["fresh_feed"].sum()


def test_higher_pressure_improves_equilibrium_methanol():
    inlet = np.array([600.0, 150.0, 1800.0, 10.0, 10.0, 250.0, 60.0])
    low = equilibrium_flows(523.15, 50.0, inlet)
    high = equilibrium_flows(523.15, 100.0, inlet)
    assert high[INDEX["CH3OH"]] > low[INDEX["CH3OH"]]


def test_che210_scenarios_are_available_and_distinct():
    names = {"che210_original", "che210_high_h2", "che210_high_co"}
    assert names.issubset(SCENARIOS)
    assert SCENARIOS["che210_original"].stoichiometric_number() == pytest.approx(
        (0.60 - 0.07) / 0.37
    )


def test_small_optimization_returns_feasible_candidate():
    result = optimize_loop(samples=6, seed=3, local_refinement=False)
    assert result["best"]["methanol_production_tonne_day"] > 0
    assert result["candidates"]
    assert "pareto_front" in result


def test_sensitivity_and_monte_carlo_smoke():
    sensitivity = sensitivity_analysis()
    assert len(sensitivity) == 8
    assert all(np.isfinite(row["production_elasticity"]) for row in sensitivity)

    uncertainty = monte_carlo(samples=5, seed=5)
    assert uncertainty["summary"]["methanol_production_tonne_day"]["mean"] > 0
    assert len(uncertainty["samples"]) + uncertainty["failed_samples"] == 5
