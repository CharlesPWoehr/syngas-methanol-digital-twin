# Syngas-to-Methanol Digital Twin

[![CI](https://github.com/CharlesPWoehr/syngas-methanol-digital-twin/actions/workflows/ci.yml/badge.svg)](https://github.com/CharlesPWoehr/syngas-methanol-digital-twin/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-GitHub%20Pages-087f5b)](https://charlespwoehr.github.io/syngas-methanol-digital-twin/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An interactive process-systems model of a methanol synthesis loop, built by **Charles Woehr**, a Penn State chemical engineering student.

Most undergraduate methanol projects stop at a material balance around a reactor with an assumed conversion. This project goes further: it couples **reaction kinetics, reactor heat removal, chemical equilibrium, recycle/purge dynamics, inert accumulation, constrained optimization, sensitivity analysis, and uncertainty propagation** in one reproducible model.

**[Open the interactive simulator](https://charlespwoehr.github.io/syngas-methanol-digital-twin/)**

![Base-case reactor temperature profile and purge-policy tradeoff](assets/base_case_analysis.svg)

## What the model does

- Simulates CO₂ hydrogenation and reverse water-gas shift with Vanden Bussche–Froment kinetics for Cu/ZnO/Al₂O₃ catalyst.
- Integrates a cooled plug-flow reactor over catalyst mass, including temperature-dependent heat capacities and reaction enthalpies.
- Solves the full synthesis loop: fresh feed, recycle mixing, reactor, imperfect methanol/water recovery, purge, and inert accumulation.
- Uses Anderson acceleration with a safeguarded Wegstein fallback for the recycle tear stream.
- Reports production, carbon efficiency, per-pass conversion, hydrogen utilization, approach to equilibrium, hot-spot temperature, cooling duty, compression proxy, and atom-balance closure.
- Searches operating conditions with Latin-hypercube sampling, local refinement, feasibility constraints, and Pareto screening.
- Quantifies sensitivity elasticities and propagates feed/activity/cooling uncertainty with Monte Carlo sampling.
- Includes the three syngas compositions from my CHE 210 methanol plant design project so the original classroom cases can be revisited with kinetics and thermal effects included.

## Base-case result

For 2,500 kmol/h of syngas containing 67% H₂, 24% CO, 6% CO₂, 2% CH₄, and 1% N₂ at 75 bar:

| Metric | Result |
| --- | ---: |
| Stoichiometric number, $(H_2-CO_2)/(CO+CO_2)$ | 2.03 |
| Methanol production | **546 tonnes/day** |
| Carbon efficiency | **94.6%** |
| Per-pass carbon-oxide conversion | 41.7% |
| Reactor outlet methanol | 10.1 mol% |
| Approach to equilibrium | 93.1% |
| Catalyst hot spot | 285.9 °C |
| Recycle / fresh feed | 2.42 |
| Cooling duty | 18.1 MW |
| Atom-balance error | $<10^{-5}$ relative |

The interesting result is not just the production rate. The loop gas is very different from the fresh feed: CO₂ and inerts accumulate until purge losses balance their inlet rates, while the reactor operates close enough to equilibrium that adding catalyst or raising inlet temperature buys surprisingly little additional production.

## Optimization finding

A 24-point Latin-hypercube search with local refinement found an operating point at approximately 259 °C inlet, 206 °C coolant, 99 bar, 2.5% purge, and 37 tonnes of catalyst. Compared with the base case, it predicts:

- **553 tonnes/day** methanol instead of 546;
- **95.9%** carbon efficiency instead of 94.6%;
- about **13 tonnes less catalyst**;
- but higher pressure, higher specific compression work, and a hot spot of about 294 °C, leaving less thermal margin.

That is the central engineering tradeoff the project is designed to expose: the mathematical optimum is not automatically the best operating point once compression, equipment rating, catalyst life, and safety margin are considered.

## CHE 210 cases revisited

The built-in scenarios reproduce the three feed compositions from my methanol plant design memo at 70 bar and a 10:1 recycle-to-purge ratio, then add kinetics and reactor cooling:

| Feed case | SN | Methanol | Carbon efficiency | Hot spot |
| --- | ---: | ---: | ---: | ---: |
| Original: 60% H₂, 30% CO, 7% CO₂ | 1.43 | 18.64 t/day | 65.5% | 323.9 °C |
| High H₂: 70% H₂, 20% CO, 7% CO₂ | 2.33 | 17.54 t/day | 84.4% | 318.8 °C |
| High CO: 50% H₂, 40% CO, 7% CO₂ | 0.91 | 16.08 t/day | 44.5% | 319.5 °C |

The original feed makes the most methanol on a fixed molar-feed basis because it carries more carbon, but the high-H₂ feed converts that carbon far more efficiently. The thermal model also reveals a limitation of the original isothermal classroom analysis: at a 280 °C inlet, the predicted catalyst hot spot exceeds a prudent 300 °C guardrail.

## Quick start

```bash
git clone https://github.com/CharlesPWoehr/syngas-methanol-digital-twin.git
cd syngas-methanol-digital-twin
python -m pip install -e ".[dev]"
pytest -q
methanol-twin simulate
```

Compare every built-in scenario:

```bash
methanol-twin scenarios --output scenarios.csv
```

Run the operating-point search:

```bash
methanol-twin optimize --samples 48 --output optimization.json
```

Run sensitivity and uncertainty analyses:

```bash
methanol-twin sensitivity --output sensitivity.csv
methanol-twin monte-carlo --samples 80 --output uncertainty.json
```

Use a custom case:

```bash
methanol-twin simulate --config examples/base_case.json --profile
```

## Python API

```python
from methanol_twin import ProcessConfig, simulate_loop

config = ProcessConfig(
    pressure_bar=80,
    inlet_temperature_c=240,
    coolant_temperature_c=232,
    purge_fraction=0.03,
)
result = simulate_loop(config)

print(result.kpis["methanol_production_tonne_day"])
print(result.kpis["carbon_efficiency_percent"])
print(result.kpis["hotspot_temperature_c"])
print(result.streams_kmol_h["recycle"])
```

## Model structure

```text
Fresh syngas ──► Mixer ──► Cooled kinetic reactor ──► Separator ──► Crude methanol
                  ▲                                      │
                  │                                      ├──► Purge
                  └──────────────── Recycle ◄────────────┘
```

### Chemistry

The two independent reactions are

$$
\mathrm{CO_2 + 3H_2 \rightleftharpoons CH_3OH + H_2O}
$$

and

$$
\mathrm{CO_2 + H_2 \rightleftharpoons CO + H_2O}.
$$

CO hydrogenation is therefore represented through the coupled shift chemistry rather than as a third independent rate. Equilibrium constants use the Graaf-style correlations

$$
\log_{10} K_1 = \frac{3066}{T} - 10.592,
\qquad
\log_{10} K_3 = \frac{2073}{T} - 2.029,
$$

with partial pressures in bar.

### Reactor

The reactor is a one-dimensional plug-flow model integrated over catalyst mass:

$$
\frac{dF_i}{dW} = \sum_j \nu_{ij} r_j,
$$

$$
\left(\sum_i F_i C_{p,i}\right)\frac{dT}{dW}
= \sum_j (-\Delta H_j) r_j - Ua(T-T_c).
$$

The browser dashboard uses adaptive RK4 with step-doubling error control because fixed-step integration becomes unreliable near equilibrium. The Python implementation uses SciPy's stiff BDF integrator.

### Loop closure

The recycle stream is the tear stream. Anderson acceleration extrapolates from recent residuals; if it wanders on a stiff case, the solver falls back to safeguarded componentwise Wegstein iteration from the best physical iterate observed.

## Repository layout

```text
src/methanol_twin/
  model.py          kinetics, equilibrium, reactor, recycle loop, KPIs
  optimization.py   operating-point search, Pareto front, sensitivity, Monte Carlo
  cli.py            reproducible command-line workflows
tests/
  test_model.py     equilibrium, rate, balance, loop, and analysis tests
docs/
  index.html        interactive GitHub Pages simulator
  app.js            dependency-free browser model and charts
  styles.css        responsive dashboard styling
examples/
  base_case.json    editable process configuration
assets/
  base_case_analysis.svg
```

## Validation

The test suite checks that:

- both equilibrium reaction quotients match their equilibrium constants;
- kinetic rates vanish at chemical equilibrium;
- higher pressure increases equilibrium methanol formation;
- the converged loop closes C, H, O, and N atom balances;
- base-case production, carbon efficiency, recycle, and hot spot remain in physically sensible ranges;
- optimization, sensitivity, and Monte Carlo workflows return finite, usable results.

## Assumptions and limitations

This is an educational screening model, not a commercial plant design. It does **not** include:

- pressure drop or detailed tube-side hydrodynamics;
- intraparticle diffusion or catalyst pellet effectiveness;
- catalyst deactivation, sintering kinetics, or aging;
- rigorous fugacity/activity models or vapor-liquid equilibrium in the separator;
- methanol distillation and product purification;
- compressor curves, heat-integration design, mechanical design, relief sizing, or costing beyond simple proxies.

Those omissions are deliberate and documented so the model's conclusions can be interpreted at the right fidelity.

## References

1. Vanden Bussche, K. M.; Froment, G. F. “A Steady-State Kinetic Model for Methanol Synthesis and the Water Gas Shift Reaction on a Commercial Cu/ZnO/Al₂O₃ Catalyst.” *Journal of Catalysis* **1996**, *161*, 1–10.
2. Graaf, G. H.; Stamhuis, E. J.; Beenackers, A. A. C. M. “Kinetics of Low Pressure Methanol Synthesis.” *Chemical Engineering Science* **1988**, *43*, 3185–3195.
3. Graaf, G.; Winkelman, J. G. M. “Chemical Equilibria in Methanol Synthesis Including the Water–Gas Shift Reaction: A Critical Reassessment.” *Industrial & Engineering Chemistry Research* **2016**, *55*, 5854–5864. DOI: 10.1021/acs.iecr.6b00815.
4. Fiedler, E.; Grossmann, G.; Kersebohm, D. B.; Weiss, G.; Witte, C. “Methanol.” In *Ullmann's Encyclopedia of Industrial Chemistry*, Wiley.

## Author

**Charles Woehr** — B.S. Chemical Engineering candidate, Penn State College of Engineering, expected May 2028.

- Portfolio: https://charlespwoehr.github.io/
- LinkedIn: https://www.linkedin.com/in/charleswoehr

## License

MIT. See [LICENSE](LICENSE).
