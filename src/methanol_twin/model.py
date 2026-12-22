"""Process model for a syngas-to-methanol synthesis loop.

The model couples three pieces that are often treated separately in
undergraduate projects:

1. Vanden Bussche-Froment kinetics for CO2 hydrogenation and reverse
   water-gas shift over Cu/ZnO/Al2O3.
2. A cooled plug-flow reactor energy balance, so catalyst hot spots are
   visible instead of assumed away.
3. A recycle/purge synthesis loop with inert accumulation and imperfect
   methanol/water recovery.

It is an educational digital twin, not a substitute for a validated
commercial process design package.  See README.md for assumptions and
limitations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import warnings
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve, root

SPECIES = ("CO", "CO2", "H2", "CH3OH", "H2O", "CH4", "N2")
INDEX = {name: i for i, name in enumerate(SPECIES)}
MOLECULAR_WEIGHT = np.array([28.01, 44.01, 2.016, 32.04, 18.015, 16.04, 28.014])

# Reaction 1: CO2 + 3 H2 <-> CH3OH + H2O
# Reaction 2: CO2 + H2  <-> CO + H2O       (reverse water-gas shift)
STOICH = np.array(
    [
        [0.0, -1.0, -3.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0],
    ]
)

# Ideal-gas heat-capacity polynomials, cp = A + B T + C T^2 + D T^3,
# J mol^-1 K^-1, in SPECIES order.
CP_COEFF = np.array(
    [
        [30.87, -1.285e-2, 2.789e-5, -1.272e-8],  # CO
        [19.80, 7.344e-2, -5.602e-5, 1.715e-8],  # CO2
        [27.14, 9.274e-3, -1.381e-5, 7.645e-9],  # H2
        [21.15, 7.092e-2, 2.587e-5, -2.852e-8],  # CH3OH
        [32.24, 1.924e-3, 1.055e-5, -3.596e-9],  # H2O
        [19.25, 5.213e-2, 1.197e-5, -1.132e-8],  # CH4
        [31.15, -1.357e-2, 2.680e-5, -1.168e-8],  # N2
    ]
)
FORMATION_ENTHALPY_J_MOL = np.array(
    [-110.53, -393.51, 0.0, -200.94, -241.83, -74.87, 0.0]
) * 1000.0

R_J_MOL_K = 8.314462618


@dataclass(frozen=True)
class ProcessConfig:
    """Inputs for one steady-state synthesis-loop simulation.

    Flows are kmol/h, pressure is bar, temperatures are degrees Celsius,
    and catalyst inventory is kg.
    """

    fresh_feed_kmol_h: float = 2500.0
    composition: Mapping[str, float] = field(
        default_factory=lambda: {
            "H2": 0.67,
            "CO": 0.24,
            "CO2": 0.06,
            "CH4": 0.02,
            "N2": 0.01,
        }
    )
    pressure_bar: float = 75.0
    inlet_temperature_c: float = 230.0
    coolant_temperature_c: float = 225.0
    catalyst_kg: float = 50_000.0
    cooling_w_per_kg_k: float = 18.0
    purge_fraction: float = 0.04
    methanol_recovery: float = 0.98
    water_recovery: float = 0.95
    catalyst_activity: float = 1.0

    def validate(self) -> None:
        if self.fresh_feed_kmol_h <= 0:
            raise ValueError("fresh_feed_kmol_h must be positive")
        if not 20.0 <= self.pressure_bar <= 120.0:
            raise ValueError("pressure_bar must be between 20 and 120 bar")
        if not 180.0 <= self.inlet_temperature_c <= 320.0:
            raise ValueError("inlet_temperature_c must be between 180 and 320 C")
        if not 150.0 <= self.coolant_temperature_c <= 320.0:
            raise ValueError("coolant_temperature_c must be between 150 and 320 C")
        if self.catalyst_kg <= 0:
            raise ValueError("catalyst_kg must be positive")
        if self.cooling_w_per_kg_k < 0:
            raise ValueError("cooling_w_per_kg_k cannot be negative")
        if not 0.0 < self.purge_fraction < 0.60:
            raise ValueError("purge_fraction must be between 0 and 0.60")
        for name in ("methanol_recovery", "water_recovery"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0.05 <= self.catalyst_activity <= 2.0:
            raise ValueError("catalyst_activity must be between 0.05 and 2")
        unknown = set(self.composition) - set(SPECIES)
        if unknown:
            raise ValueError(f"unknown species in composition: {sorted(unknown)}")
        if any(v < 0 for v in self.composition.values()):
            raise ValueError("composition fractions cannot be negative")
        total = sum(self.composition.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"composition must sum to 1; got {total:.8f}")
        if self.composition.get("H2", 0.0) <= 0:
            raise ValueError("feed must contain hydrogen")
        if self.composition.get("CO", 0.0) + self.composition.get("CO2", 0.0) <= 0:
            raise ValueError("feed must contain CO and/or CO2")

    def fresh_feed_vector(self) -> np.ndarray:
        self.validate()
        return np.array(
            [self.fresh_feed_kmol_h * self.composition.get(s, 0.0) for s in SPECIES],
            dtype=float,
        )

    def stoichiometric_number(self) -> float:
        """(H2 - CO2) / (CO + CO2), the standard methanol-loop feed metric."""
        self.validate()
        carbon_oxides = self.composition.get("CO", 0.0) + self.composition.get("CO2", 0.0)
        return (self.composition.get("H2", 0.0) - self.composition.get("CO2", 0.0)) / carbon_oxides


@dataclass
class ReactorResult:
    inlet_kmol_h: np.ndarray
    outlet_kmol_h: np.ndarray
    inlet_temperature_k: float
    outlet_temperature_k: float
    hotspot_temperature_k: float
    catalyst_kg: np.ndarray
    temperature_profile_k: np.ndarray
    methanol_profile_mol_percent: np.ndarray
    cooling_duty_mw: float
    reaction_heat_mw: float


@dataclass
class LoopResult:
    config: ProcessConfig
    streams_kmol_h: Dict[str, np.ndarray]
    reactor: ReactorResult
    kpis: Dict[str, float]
    iterations: int
    tear_residual_kmol_h: float
    atom_balance_relative_error: Dict[str, float]

    def to_dict(self, include_profiles: bool = False) -> dict:
        result = {
            "config": asdict(self.config),
            "stoichiometric_number": self.config.stoichiometric_number(),
            "streams_kmol_h": {
                stream: {species: float(flow[i]) for i, species in enumerate(SPECIES)}
                for stream, flow in self.streams_kmol_h.items()
            },
            "stream_totals_kmol_h": {
                stream: float(np.sum(flow)) for stream, flow in self.streams_kmol_h.items()
            },
            "kpis": {key: float(value) for key, value in self.kpis.items()},
            "solver": {
                "iterations": self.iterations,
                "tear_residual_kmol_h": float(self.tear_residual_kmol_h),
                "atom_balance_relative_error": {
                    key: float(value)
                    for key, value in self.atom_balance_relative_error.items()
                },
            },
        }
        if include_profiles:
            result["reactor_profile"] = {
                "catalyst_kg": self.reactor.catalyst_kg.tolist(),
                "temperature_c": (self.reactor.temperature_profile_k - 273.15).tolist(),
                "methanol_mol_percent": self.reactor.methanol_profile_mol_percent.tolist(),
            }
        return result


def heat_capacities_j_mol_k(temperature_k: float) -> np.ndarray:
    t = float(temperature_k)
    return CP_COEFF @ np.array([1.0, t, t * t, t**3])


def molar_enthalpies_j_mol(temperature_k: float) -> np.ndarray:
    t = float(temperature_k)
    t0 = 298.15
    integral = np.array(
        [
            t - t0,
            (t**2 - t0**2) / 2.0,
            (t**3 - t0**3) / 3.0,
            (t**4 - t0**4) / 4.0,
        ]
    )
    return FORMATION_ENTHALPY_J_MOL + CP_COEFF @ integral


_REACTION_CP_COEFF = STOICH @ CP_COEFF
_REACTION_FORMATION_ENTHALPY = STOICH @ FORMATION_ENTHALPY_J_MOL


def reaction_enthalpies_j_mol(temperature_k: float) -> np.ndarray:
    t = float(temperature_k)
    t0 = 298.15
    integral = np.array(
        [
            t - t0,
            (t**2 - t0**2) / 2.0,
            (t**3 - t0**3) / 3.0,
            (t**4 - t0**4) / 4.0,
        ]
    )
    return _REACTION_FORMATION_ENTHALPY + _REACTION_CP_COEFF @ integral


def equilibrium_constants(temperature_k: float) -> tuple[float, float]:
    """Graaf-style equilibrium constants for the two independent reactions.

    K1 is for CO2 + 3H2 <-> CH3OH + H2O and carries bar^-2 units when
    partial pressures are expressed in bar.  K3 is the dimensionless
    water-gas-shift constant for CO + H2O <-> CO2 + H2.
    """

    t = float(temperature_k)
    k1 = 10.0 ** (3066.0 / t - 10.592)
    k3 = 10.0 ** (2073.0 / t - 2.029)
    return k1, k3


def reaction_rates_mol_kg_s(
    temperature_k: float,
    pressure_bar: float,
    flows_kmol_h: Sequence[float],
    activity: float = 1.0,
) -> np.ndarray:
    """Vanden Bussche-Froment rates in mol kg_cat^-1 s^-1.

    Partial pressures are in bar.  The implementation uses the widely
    cited CO2-hydrogenation/RWGS form; CO is converted through the shift
    reaction rather than by a separate direct-hydrogenation rate.
    """

    flows = np.maximum(np.asarray(flows_kmol_h, dtype=float), 0.0)
    total = max(float(np.sum(flows)), 1e-12)
    partial = pressure_bar * flows / total
    p_co, p_co2, p_h2, p_meoh, p_h2o = [max(float(x), 1e-12) for x in partial[:5]]

    def k(a: float, b: float) -> float:
        return a * math.exp(b / (R_J_MOL_K * temperature_k))

    k1 = k(1.07, 36_696.0)
    k2 = 3453.38
    k3_ads = k(0.499, 17_197.0)
    k4 = k(6.62e-11, 124_119.0)
    k5 = k(1.22e10, -94_765.0)
    k_eq_1, k_eq_3 = equilibrium_constants(temperature_k)

    beta = 1.0 + k2 * p_h2o / p_h2 + k3_ads * math.sqrt(p_h2) + k4 * p_h2o
    driving_1 = 1.0 - (p_h2o * p_meoh) / (k_eq_1 * p_h2**3 * p_co2)
    driving_2 = 1.0 - k_eq_3 * (p_h2o * p_co) / (p_co2 * p_h2)

    r1 = activity * k1 * p_co2 * p_h2 * driving_1 / beta**3
    r2 = activity * k5 * p_co2 * driving_2 / beta
    return np.array([r1, r2], dtype=float)


def equilibrium_flows(
    temperature_k: float,
    pressure_bar: float,
    inlet_kmol_h: Sequence[float],
) -> np.ndarray:
    """Solve the two-reaction chemical equilibrium at fixed T and P."""

    inlet = np.asarray(inlet_kmol_h, dtype=float)
    k1, k3 = equilibrium_constants(temperature_k)

    def residuals(extents: np.ndarray) -> np.ndarray:
        flows = inlet + STOICH.T @ extents
        # A smooth floor keeps fsolve away from log(0) while still making
        # physically impossible negative-flow solutions unattractive.
        safe = np.maximum(flows, 1e-10)
        y = safe / np.sum(safe)
        p = pressure_bar * y
        r1 = math.log(max(p[3] * p[4], 1e-30)) - math.log(
            max(k1 * p[1] * p[2] ** 3, 1e-30)
        )
        r2 = math.log(max(p[1] * p[2], 1e-30)) - math.log(
            max(k3 * p[0] * p[4], 1e-30)
        )
        penalty = 100.0 * np.sum(np.minimum(flows, 0.0) ** 2)
        return np.array([r1 + penalty, r2 + penalty])

    # Start from a modest positive methanol extent.  fsolve is robust for
    # the composition range used by the dashboard and examples.
    carbon = inlet[INDEX["CO"]] + inlet[INDEX["CO2"]]
    guess = np.array([0.08 * carbon, 0.0])
    extents, _, ier, _ = fsolve(residuals, guess, full_output=True, xtol=1e-12)
    if ier != 1:
        # A second, more conservative start helps CO2-rich feeds.
        extents, _, ier, _ = fsolve(
            residuals, np.array([0.01 * carbon, 0.0]), full_output=True, xtol=1e-12
        )
    flows = inlet + STOICH.T @ extents
    if np.any(flows < -1e-6):
        raise RuntimeError("equilibrium solver returned negative flows")
    return np.maximum(flows, 0.0)


def simulate_reactor(
    config: ProcessConfig,
    inlet_kmol_h: Sequence[float],
    profile_points: int = 121,
) -> ReactorResult:
    """Integrate the cooled plug-flow reactor over catalyst mass."""

    config.validate()
    inlet = np.asarray(inlet_kmol_h, dtype=float)
    t_in = config.inlet_temperature_c + 273.15
    t_cool = config.coolant_temperature_c + 273.15

    # State: seven molar flows (kmol/h), temperature (K), cumulative
    # cooling and reaction heat (MJ/h).  Rates are mol/(kg s), hence the
    # 3.6 factor to kmol/(kg h).
    y0 = np.concatenate([inlet, [t_in, 0.0, 0.0]])

    def rhs(_w: float, y: np.ndarray) -> np.ndarray:
        flows = np.maximum(y[:7], 0.0)
        temperature = float(np.clip(y[7], 300.0, 900.0))
        rates = reaction_rates_mol_kg_s(
            temperature,
            config.pressure_bar,
            flows,
            activity=config.catalyst_activity,
        )
        dflows_dw = 3.6 * (STOICH.T @ rates)

        cp = heat_capacities_j_mol_k(temperature)
        # kmol/h * J/(mol K) = kJ/(h K); convert to J/(h K).
        heat_capacity_rate = 1000.0 * float(np.sum(flows * cp))
        reaction_heat_w_per_kg = float(
            np.sum(-reaction_enthalpies_j_mol(temperature) * rates)
        )
        cooling_w_per_kg = config.cooling_w_per_kg_k * (temperature - t_cool)
        dtemperature_dw = (
            3600.0 * (reaction_heat_w_per_kg - cooling_w_per_kg)
            / max(heat_capacity_rate, 1.0)
        )
        # MJ/h accumulated per kg of catalyst.
        dcooling_dw = cooling_w_per_kg * 3600.0 / 1e6
        dreaction_dw = reaction_heat_w_per_kg * 3600.0 / 1e6
        return np.concatenate([dflows_dw, [dtemperature_dw, dcooling_dw, dreaction_dw]])

    solution = solve_ivp(
        rhs,
        (0.0, config.catalyst_kg),
        y0,
        method="BDF",
        t_eval=np.linspace(0.0, config.catalyst_kg, profile_points),
        rtol=1e-7,
        atol=np.concatenate([np.full(7, 1e-7), [1e-6, 1e-5, 1e-5]]),
    )
    if not solution.success:
        raise RuntimeError(f"reactor integration failed: {solution.message}")

    outlet = np.maximum(solution.y[:7, -1], 0.0)
    temperatures = solution.y[7]
    totals = np.sum(np.maximum(solution.y[:7], 0.0), axis=0)
    methanol_percent = 100.0 * np.maximum(solution.y[3], 0.0) / np.maximum(totals, 1e-12)
    return ReactorResult(
        inlet_kmol_h=inlet,
        outlet_kmol_h=outlet,
        inlet_temperature_k=t_in,
        outlet_temperature_k=float(temperatures[-1]),
        hotspot_temperature_k=float(np.max(temperatures)),
        catalyst_kg=solution.t,
        temperature_profile_k=temperatures,
        methanol_profile_mol_percent=methanol_percent,
        cooling_duty_mw=float(solution.y[8, -1] / 3600.0),
        reaction_heat_mw=float(solution.y[9, -1] / 3600.0),
    )


def _atom_flows(flows: np.ndarray) -> Dict[str, float]:
    # Atom counts per molecule in SPECIES order.
    atoms = {
        "C": np.array([1, 1, 0, 1, 0, 1, 0], dtype=float),
        "H": np.array([0, 0, 2, 4, 2, 4, 0], dtype=float),
        "O": np.array([1, 2, 0, 1, 1, 0, 0], dtype=float),
        "N": np.array([0, 0, 0, 0, 0, 0, 2], dtype=float),
    }
    return {element: float(np.dot(flows, counts)) for element, counts in atoms.items()}


def _compression_power_mw(
    flow_kmol_h: float,
    suction_pressure_bar: float,
    discharge_pressure_bar: float,
    temperature_k: float = 313.15,
    efficiency: float = 0.72,
) -> float:
    """Ideal isothermal compression proxy, used only for comparisons."""

    if flow_kmol_h <= 0 or discharge_pressure_bar <= suction_pressure_bar:
        return 0.0
    molar_flow_mol_s = flow_kmol_h * 1000.0 / 3600.0
    power_w = (
        molar_flow_mol_s
        * R_J_MOL_K
        * temperature_k
        * math.log(discharge_pressure_bar / suction_pressure_bar)
        / efficiency
    )
    return power_w / 1e6


def simulate_loop(
    config: ProcessConfig,
    max_iterations: int = 120,
    tolerance_kmol_h: float = 0.005,
    initial_recycle_kmol_h: Sequence[float] | None = None,
) -> LoopResult:
    """Solve the steady-state reactor/separator/recycle/purge loop.

    Plain successive substitution converges very slowly here because the
    purge fraction is small: hydrogen and inerts have tear-stream
    eigenvalues close to one.  Anderson acceleration on the scaled
    recycle vector reduces the solve to a few dozen reactor integrations
    while keeping the physical stream calculations explicit.
    """

    config.validate()
    fresh = config.fresh_feed_vector()

    # A physically sensible first tear-stream guess: depleted in carbon
    # oxides, enriched in hydrogen and inerts, with only traces of the
    # condensable products surviving the separator.
    if initial_recycle_kmol_h is None:
        initial_recycle = fresh * np.array([1.2, 0.8, 4.2, 0.03, 0.03, 3.0, 3.0])
    else:
        initial_recycle = np.asarray(initial_recycle_kmol_h, dtype=float)
        if initial_recycle.shape != (len(SPECIES),):
            raise ValueError("initial_recycle_kmol_h must contain seven species flows")
    initial_recycle = np.maximum(initial_recycle, 1e-3)
    scale = np.maximum(initial_recycle, 0.01 * float(np.sum(fresh)))
    evaluations = 0
    best_recycle = initial_recycle.copy()
    best_residual = math.inf

    class _TearConverged(Exception):
        pass

    def evaluate(recycle: np.ndarray) -> tuple[np.ndarray, ReactorResult]:
        reactor_inlet = fresh + recycle
        reactor = simulate_reactor(config, reactor_inlet, profile_points=41)
        reactor_outlet = reactor.outlet_kmol_h
        crude_product = np.zeros_like(reactor_outlet)
        crude_product[INDEX["CH3OH"]] = (
            config.methanol_recovery * reactor_outlet[INDEX["CH3OH"]]
        )
        crude_product[INDEX["H2O"]] = (
            config.water_recovery * reactor_outlet[INDEX["H2O"]]
        )
        separator_gas = np.maximum(reactor_outlet - crude_product, 0.0)
        new_recycle = (1.0 - config.purge_fraction) * separator_gas
        return new_recycle, reactor

    def tear_residual(z: np.ndarray) -> np.ndarray:
        nonlocal evaluations, best_recycle, best_residual
        evaluations += 1
        recycle = np.maximum(z * scale, 0.0)
        new_recycle, _ = evaluate(recycle)
        residual = float(np.max(np.abs(new_recycle - recycle)))
        if residual < best_residual:
            best_residual = residual
            best_recycle = recycle.copy()
        if residual <= tolerance_kmol_h:
            raise _TearConverged
        return (new_recycle - recycle) / scale

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solution = root(
                tear_residual,
                initial_recycle / scale,
                method="anderson",
                options={"maxiter": min(max_iterations, 60), "xtol": 1e-11},
            )
        candidate = np.maximum(solution.x * scale, 0.0)
        candidate_new, _ = evaluate(candidate)
        evaluations += 1
        candidate_residual = float(np.max(np.abs(candidate_new - candidate)))
        if candidate_residual < best_residual:
            best_residual = candidate_residual
            best_recycle = candidate
    except _TearConverged:
        pass
    except Exception:
        # Anderson acceleration can occasionally wander on stiff cases.
        # The safeguarded Wegstein iteration below starts from the best
        # physical iterate observed rather than discarding that progress.
        pass

    recycle = best_recycle.copy()
    if best_residual > tolerance_kmol_h:
        previous_recycle: np.ndarray | None = None
        previous_new: np.ndarray | None = None
        for _ in range(max_iterations):
            new_recycle, _ = evaluate(recycle)
            evaluations += 1
            residual = float(np.max(np.abs(new_recycle - recycle)))
            if residual < best_residual:
                best_residual = residual
                best_recycle = recycle.copy()
            if residual <= tolerance_kmol_h:
                break
            if previous_recycle is None or previous_new is None:
                next_recycle = new_recycle
            else:
                denominator = recycle - previous_recycle
                slope = np.divide(
                    new_recycle - previous_new,
                    denominator,
                    out=np.zeros_like(new_recycle),
                    where=np.abs(denominator) > 1e-9,
                )
                q = np.clip(slope / (slope - 1.0), -5.0, 0.0)
                next_recycle = q * recycle + (1.0 - q) * new_recycle
            previous_recycle = recycle.copy()
            previous_new = new_recycle.copy()
            recycle = np.maximum(next_recycle, 0.0)
        recycle = best_recycle.copy()

    new_recycle, reactor = evaluate(recycle)
    evaluations += 1
    residual = float(np.max(np.abs(new_recycle - recycle)))
    iteration = evaluations
    if residual > max(tolerance_kmol_h, 0.05):
        raise RuntimeError(
            f"recycle loop did not converge; tear residual {residual:.3g} kmol/h"
        )

    assert reactor is not None
    # Re-run once at the converged tear stream with a denser profile for
    # reporting.  This also guarantees stream/KPI consistency.
    reactor_inlet = fresh + recycle
    reactor = simulate_reactor(config, reactor_inlet, profile_points=161)
    reactor_outlet = reactor.outlet_kmol_h
    crude_product = np.zeros_like(reactor_outlet)
    crude_product[INDEX["CH3OH"]] = config.methanol_recovery * reactor_outlet[INDEX["CH3OH"]]
    crude_product[INDEX["H2O"]] = config.water_recovery * reactor_outlet[INDEX["H2O"]]
    separator_gas = np.maximum(reactor_outlet - crude_product, 0.0)
    purge = config.purge_fraction * separator_gas
    recycle_final = separator_gas - purge
    streams = {
        "fresh_feed": fresh,
        "reactor_inlet": reactor_inlet,
        "reactor_outlet": reactor_outlet,
        "crude_methanol_product": crude_product,
        "separator_gas": separator_gas,
        "purge": purge,
        "recycle": recycle_final,
    }
    residual = float(np.max(np.abs(recycle_final - recycle)))

    methanol_kmol_h = float(crude_product[INDEX["CH3OH"]])
    methanol_tonne_day = methanol_kmol_h * MOLECULAR_WEIGHT[INDEX["CH3OH"]] * 24.0 / 1000.0
    fresh_carbon_oxides = float(fresh[INDEX["CO"]] + fresh[INDEX["CO2"]])
    purge_carbon_oxides = float(purge[INDEX["CO"]] + purge[INDEX["CO2"]])
    inlet_carbon_oxides = float(
        reactor_inlet[INDEX["CO"]] + reactor_inlet[INDEX["CO2"]]
    )
    outlet_carbon_oxides = float(
        reactor_outlet[INDEX["CO"]] + reactor_outlet[INDEX["CO2"]]
    )
    equilibrium = equilibrium_flows(
        reactor.outlet_temperature_k, config.pressure_bar, reactor_inlet
    )
    equilibrium_methanol = float(equilibrium[INDEX["CH3OH"]])
    actual_methanol_formed = float(
        reactor_outlet[INDEX["CH3OH"]] - reactor_inlet[INDEX["CH3OH"]]
    )
    equilibrium_methanol_formed = equilibrium_methanol - float(
        reactor_inlet[INDEX["CH3OH"]]
    )

    makeup_compression_mw = _compression_power_mw(
        float(np.sum(fresh)), 25.0, config.pressure_bar
    )
    recycle_compression_mw = _compression_power_mw(
        float(np.sum(recycle_final)),
        max(config.pressure_bar - 3.0, 1.0),
        config.pressure_bar,
    )
    total_compression_mw = makeup_compression_mw + recycle_compression_mw
    specific_compression_kwh_tonne = (
        total_compression_mw * 1000.0 * 24.0 / methanol_tonne_day
        if methanol_tonne_day > 0
        else math.inf
    )

    # Stoichiometric hydrogen demand associated with recovered methanol,
    # approximated from the fresh-feed CO/CO2 split.  This is a utilization
    # indicator, not an elemental balance.
    co_share = fresh[INDEX["CO"]] / max(fresh_carbon_oxides, 1e-12)
    h2_per_methanol = 2.0 * co_share + 3.0 * (1.0 - co_share)

    kpis = {
        "methanol_production_tonne_day": methanol_tonne_day,
        "methanol_product_kmol_h": methanol_kmol_h,
        "carbon_efficiency_percent": 100.0 * methanol_kmol_h / fresh_carbon_oxides,
        "overall_carbon_oxide_conversion_percent": 100.0
        * (1.0 - purge_carbon_oxides / fresh_carbon_oxides),
        "per_pass_carbon_oxide_conversion_percent": 100.0
        * (inlet_carbon_oxides - outlet_carbon_oxides)
        / max(inlet_carbon_oxides, 1e-12),
        "hydrogen_utilization_percent": 100.0
        * h2_per_methanol
        * methanol_kmol_h
        / max(float(fresh[INDEX["H2"]]), 1e-12),
        "purge_carbon_loss_percent": 100.0 * purge_carbon_oxides / fresh_carbon_oxides,
        "recycle_to_fresh_feed_ratio": float(np.sum(recycle_final) / np.sum(fresh)),
        "reactor_inlet_kmol_h": float(np.sum(reactor_inlet)),
        "reactor_outlet_methanol_mol_percent": 100.0
        * float(reactor_outlet[INDEX["CH3OH"]])
        / float(np.sum(reactor_outlet)),
        "approach_to_equilibrium_percent": 100.0
        * actual_methanol_formed
        / equilibrium_methanol_formed
        if equilibrium_methanol_formed > 1e-9
        else 0.0,
        "hotspot_temperature_c": reactor.hotspot_temperature_k - 273.15,
        "reactor_outlet_temperature_c": reactor.outlet_temperature_k - 273.15,
        "cooling_duty_mw": reactor.cooling_duty_mw,
        "reaction_heat_mw": reactor.reaction_heat_mw,
        "makeup_compression_mw": makeup_compression_mw,
        "recycle_compression_mw": recycle_compression_mw,
        "specific_compression_kwh_per_tonne": specific_compression_kwh_tonne,
        "loop_inert_mol_percent": 100.0
        * float(reactor_inlet[INDEX["CH4"]] + reactor_inlet[INDEX["N2"]])
        / float(np.sum(reactor_inlet)),
        "crude_methanol_mass_percent": 100.0
        * float(crude_product[INDEX["CH3OH"]] * MOLECULAR_WEIGHT[INDEX["CH3OH"]])
        / max(float(np.dot(crude_product, MOLECULAR_WEIGHT)), 1e-12),
    }

    atoms_in = _atom_flows(fresh)
    atoms_out = _atom_flows(crude_product + purge)
    atom_errors = {
        element: abs(atoms_out[element] - atoms_in[element])
        / max(abs(atoms_in[element]), 1e-12)
        for element in atoms_in
    }

    return LoopResult(
        config=config,
        streams_kmol_h=streams,
        reactor=reactor,
        kpis=kpis,
        iterations=iteration,
        tear_residual_kmol_h=residual,
        atom_balance_relative_error=atom_errors,
    )


SCENARIOS: Dict[str, ProcessConfig] = {
    "industrial_base": ProcessConfig(),
    "che210_original": ProcessConfig(
        fresh_feed_kmol_h=100.0,
        composition={"H2": 0.60, "CO": 0.30, "CO2": 0.07, "N2": 0.03},
        pressure_bar=70.0,
        inlet_temperature_c=280.0,
        coolant_temperature_c=275.0,
        catalyst_kg=2500.0,
        purge_fraction=1.0 / 11.0,  # recycle:purge = 10:1
    ),
    "che210_high_h2": ProcessConfig(
        fresh_feed_kmol_h=100.0,
        composition={"H2": 0.70, "CO": 0.20, "CO2": 0.07, "N2": 0.03},
        pressure_bar=70.0,
        inlet_temperature_c=280.0,
        coolant_temperature_c=275.0,
        catalyst_kg=2500.0,
        purge_fraction=1.0 / 11.0,
    ),
    "che210_high_co": ProcessConfig(
        fresh_feed_kmol_h=100.0,
        composition={"H2": 0.50, "CO": 0.40, "CO2": 0.07, "N2": 0.03},
        pressure_bar=70.0,
        inlet_temperature_c=280.0,
        coolant_temperature_c=275.0,
        catalyst_kg=2500.0,
        purge_fraction=1.0 / 11.0,
    ),
    "co2_rich_green": ProcessConfig(
        composition={"H2": 0.74, "CO": 0.05, "CO2": 0.20, "N2": 0.01},
        pressure_bar=80.0,
        inlet_temperature_c=240.0,
        coolant_temperature_c=235.0,
        purge_fraction=0.025,
    ),
    "hydrogen_rich": ProcessConfig(
        composition={"H2": 0.78, "CO": 0.15, "CO2": 0.04, "CH4": 0.02, "N2": 0.01},
        purge_fraction=0.07,
    ),
}


def scenario_names() -> Iterable[str]:
    return SCENARIOS.keys()
