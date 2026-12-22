"""Optimization, sensitivity, and uncertainty tools for the methanol loop."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Dict, List

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from .model import LoopResult, ProcessConfig, simulate_loop

VARIABLES = (
    "inlet_temperature_c",
    "coolant_temperature_c",
    "pressure_bar",
    "purge_fraction",
    "catalyst_kg",
)
BOUNDS = np.array(
    [
        [215.0, 260.0],  # inlet temperature, C
        [205.0, 255.0],  # coolant temperature, C
        [50.0, 100.0],  # pressure, bar
        [0.008, 0.12],  # purge fraction
        [25_000.0, 90_000.0],  # catalyst, kg
    ],
    dtype=float,
)


def _config_from_vector(base: ProcessConfig, vector: np.ndarray) -> ProcessConfig:
    values = {name: float(value) for name, value in zip(VARIABLES, vector)}
    # Keep coolant at or below the reactor inlet in the search space.
    values["coolant_temperature_c"] = min(
        values["coolant_temperature_c"], values["inlet_temperature_c"]
    )
    return replace(base, **values)


def _candidate_record(config: ProcessConfig, result: LoopResult) -> dict:
    return {
        **{name: float(getattr(config, name)) for name in VARIABLES},
        **{key: float(value) for key, value in result.kpis.items()},
    }


def _is_feasible(record: dict) -> bool:
    return (
        record["hotspot_temperature_c"] <= 300.0
        and record["recycle_to_fresh_feed_ratio"] <= 7.0
        and record["carbon_efficiency_percent"] >= 55.0
    )


def _score(record: dict) -> float:
    """Production-first score with explicit operability penalties.

    Catalyst inventory and compression are included so the optimizer does
    not simply drive every expensive variable to its upper bound.
    """

    score = record["methanol_production_tonne_day"]
    score -= 0.00055 * record["catalyst_kg"]
    score -= 0.035 * record["specific_compression_kwh_per_tonne"]
    # Loop throughput is a capital/operability proxy: without this term the
    # search favors very low pressure and an enormous recycle stream.
    score -= 0.0025 * record["reactor_inlet_kmol_h"]
    score += 0.35 * record["carbon_efficiency_percent"]
    score -= 8.0 * max(0.0, record["hotspot_temperature_c"] - 295.0)
    score -= 35.0 * max(0.0, record["recycle_to_fresh_feed_ratio"] - 6.0)
    score -= 3.0 * max(0.0, 70.0 - record["carbon_efficiency_percent"])
    return score


def pareto_front(records: List[dict]) -> List[dict]:
    """Nondominated feasible points: production up, energy/catalyst down."""

    feasible = [r for r in records if _is_feasible(r)]
    front: List[dict] = []
    for candidate in feasible:
        dominated = False
        for other in feasible:
            if other is candidate:
                continue
            no_worse = (
                other["methanol_production_tonne_day"]
                >= candidate["methanol_production_tonne_day"]
                and other["specific_compression_kwh_per_tonne"]
                <= candidate["specific_compression_kwh_per_tonne"]
                and other["catalyst_kg"] <= candidate["catalyst_kg"]
            )
            strictly_better = (
                other["methanol_production_tonne_day"]
                > candidate["methanol_production_tonne_day"]
                or other["specific_compression_kwh_per_tonne"]
                < candidate["specific_compression_kwh_per_tonne"]
                or other["catalyst_kg"] < candidate["catalyst_kg"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return sorted(
        front, key=lambda r: r["methanol_production_tonne_day"], reverse=True
    )


def optimize_loop(
    base: ProcessConfig | None = None,
    samples: int = 48,
    seed: int = 7,
    local_refinement: bool = True,
) -> dict:
    """Latin-hypercube search followed by local Nelder-Mead refinement."""

    base = base or ProcessConfig()
    sampler = qmc.LatinHypercube(d=len(VARIABLES), seed=seed)
    unit = sampler.random(n=samples)
    vectors = qmc.scale(unit, BOUNDS[:, 0], BOUNDS[:, 1])

    records: List[dict] = []
    failures = 0
    warm_recycle = None
    for vector in vectors:
        config = _config_from_vector(base, vector)
        try:
            result = simulate_loop(
                config, max_iterations=90, initial_recycle_kmol_h=warm_recycle
            )
            warm_recycle = result.streams_kmol_h["recycle"]
        except Exception:
            failures += 1
            continue
        record = _candidate_record(config, result)
        record["score"] = _score(record)
        record["feasible"] = _is_feasible(record)
        records.append(record)

    if not records:
        raise RuntimeError("optimization produced no converged candidates")

    records.sort(key=lambda r: r["score"], reverse=True)
    best = records[0]

    if local_refinement:
        x0 = np.array([best[name] for name in VARIABLES], dtype=float)
        scale = BOUNDS[:, 1] - BOUNDS[:, 0]

        def objective(z: np.ndarray) -> float:
            vector = np.clip(x0 + z * scale, BOUNDS[:, 0], BOUNDS[:, 1])
            config = _config_from_vector(base, vector)
            try:
                result = simulate_loop(
                    config, max_iterations=90, initial_recycle_kmol_h=warm_recycle
                )
            except Exception:
                return 1e9
            record = _candidate_record(config, result)
            return -_score(record)

        refined = minimize(
            objective,
            np.zeros(len(VARIABLES)),
            method="Nelder-Mead",
            options={"maxiter": 45, "xatol": 0.004, "fatol": 0.05},
        )
        vector = np.clip(x0 + refined.x * scale, BOUNDS[:, 0], BOUNDS[:, 1])
        config = _config_from_vector(base, vector)
        try:
            result = simulate_loop(
                config, max_iterations=100, initial_recycle_kmol_h=warm_recycle
            )
            record = _candidate_record(config, result)
            record["score"] = _score(record)
            record["feasible"] = _is_feasible(record)
            records.append(record)
            records.sort(key=lambda r: r["score"], reverse=True)
            best = records[0]
        except Exception:
            failures += 1

    return {
        "best": best,
        "pareto_front": pareto_front(records),
        "candidates": records,
        "failed_candidates": failures,
        "constraints": {
            "hotspot_temperature_c_max": 300.0,
            "recycle_to_fresh_feed_ratio_max": 7.0,
            "carbon_efficiency_percent_min": 55.0,
        },
    }


def sensitivity_analysis(
    base: ProcessConfig | None = None,
    fractional_step: float = 0.05,
) -> List[dict]:
    """One-at-a-time elasticities for production and carbon efficiency."""

    base = base or ProcessConfig()
    base_result = simulate_loop(base)
    base_production = base_result.kpis["methanol_production_tonne_day"]
    base_efficiency = base_result.kpis["carbon_efficiency_percent"]
    fields = [
        "pressure_bar",
        "inlet_temperature_c",
        "coolant_temperature_c",
        "catalyst_kg",
        "cooling_w_per_kg_k",
        "purge_fraction",
        "catalyst_activity",
        "methanol_recovery",
    ]
    rows: List[dict] = []
    for field_name in fields:
        value = float(getattr(base, field_name))
        # Temperature elasticities use a 5 K step rather than 5% of Celsius.
        # Recovery is already near one, so use a one-percentage-point step.
        if field_name.endswith("temperature_c"):
            step = 5.0
        elif field_name == "methanol_recovery":
            step = 0.01
        else:
            step = abs(value) * fractional_step
        low_config = replace(base, **{field_name: value - step})
        high_config = replace(base, **{field_name: value + step})
        warm = base_result.streams_kmol_h["recycle"]
        low = simulate_loop(low_config, initial_recycle_kmol_h=warm)
        high = simulate_loop(high_config, initial_recycle_kmol_h=warm)
        denominator = 2.0 * step / value if value != 0 else math.nan
        rows.append(
            {
                "variable": field_name,
                "base_value": value,
                "step": step,
                "production_elasticity": (
                    (high.kpis["methanol_production_tonne_day"] - low.kpis["methanol_production_tonne_day"])
                    / base_production
                    / denominator
                ),
                "carbon_efficiency_elasticity": (
                    (high.kpis["carbon_efficiency_percent"] - low.kpis["carbon_efficiency_percent"])
                    / base_efficiency
                    / denominator
                ),
                "production_low_tonne_day": low.kpis["methanol_production_tonne_day"],
                "production_high_tonne_day": high.kpis["methanol_production_tonne_day"],
                "hotspot_low_c": low.kpis["hotspot_temperature_c"],
                "hotspot_high_c": high.kpis["hotspot_temperature_c"],
            }
        )
    return sorted(rows, key=lambda r: abs(r["production_elasticity"]), reverse=True)


def monte_carlo(
    base: ProcessConfig | None = None,
    samples: int = 80,
    seed: int = 11,
) -> dict:
    """Propagate feed, activity, cooling, and recovery uncertainty."""

    base = base or ProcessConfig()
    rng = np.random.default_rng(seed)
    records: List[dict] = []
    failures = 0
    warm_recycle = None
    base_composition = np.array(
        [base.composition.get(s, 0.0) for s in ("CO", "CO2", "H2", "CH3OH", "H2O", "CH4", "N2")]
    )

    for _ in range(samples):
        composition = base_composition.copy()
        # Multiplicative perturbations preserve zeros and approximate
        # analyzer/feedstock variability; renormalize afterward.
        composition *= np.exp(rng.normal(0.0, 0.035, size=len(composition)))
        composition /= np.sum(composition)
        comp_dict = {
            species: float(composition[i])
            for i, species in enumerate(("CO", "CO2", "H2", "CH3OH", "H2O", "CH4", "N2"))
            if composition[i] > 1e-12
        }
        config = replace(
            base,
            composition=comp_dict,
            catalyst_activity=float(np.clip(rng.normal(1.0, 0.12), 0.65, 1.25)),
            cooling_w_per_kg_k=float(
                max(4.0, base.cooling_w_per_kg_k * rng.normal(1.0, 0.15))
            ),
            methanol_recovery=float(np.clip(rng.normal(base.methanol_recovery, 0.008), 0.90, 0.999)),
            pressure_bar=float(np.clip(rng.normal(base.pressure_bar, 1.5), 45.0, 105.0)),
            inlet_temperature_c=float(
                np.clip(rng.normal(base.inlet_temperature_c, 3.0), 200.0, 280.0)
            ),
        )
        try:
            result = simulate_loop(
                config, max_iterations=90, initial_recycle_kmol_h=warm_recycle
            )
            warm_recycle = result.streams_kmol_h["recycle"]
        except Exception:
            failures += 1
            continue
        records.append(
            {
                "methanol_production_tonne_day": result.kpis["methanol_production_tonne_day"],
                "carbon_efficiency_percent": result.kpis["carbon_efficiency_percent"],
                "hotspot_temperature_c": result.kpis["hotspot_temperature_c"],
                "recycle_to_fresh_feed_ratio": result.kpis["recycle_to_fresh_feed_ratio"],
                "catalyst_activity": config.catalyst_activity,
                "cooling_w_per_kg_k": config.cooling_w_per_kg_k,
            }
        )

    if not records:
        raise RuntimeError("Monte Carlo produced no converged samples")

    summary: Dict[str, dict] = {}
    for key in records[0]:
        values = np.array([r[key] for r in records], dtype=float)
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "p5": float(np.percentile(values, 5)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
        }
    return {"summary": summary, "samples": records, "failed_samples": failures}
