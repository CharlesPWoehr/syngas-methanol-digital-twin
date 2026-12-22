# Learning and interview guide

This guide explains the project in plain language so it can be discussed honestly and confidently in interviews.

## One-sentence pitch

I built a syngas-to-methanol digital twin that couples published catalyst kinetics, a cooled plug-flow reactor energy balance, and a recycle/purge loop solver, then used it to study how feed composition and operating policy trade off production, carbon efficiency, catalyst inventory, and hot-spot risk.

## Why this is more than a material-balance exercise

A basic methanol project assumes a conversion and calculates stream flows. This model calculates conversion from kinetics and temperature, then feeds the result back through a recycle loop. That matters because the reactor inlet is not the fresh feed: hydrogen, CO₂, methane, and nitrogen accumulate until purge losses balance what enters.

## The chemistry

Two independent reactions are enough:

1. CO₂ + 3H₂ ⇌ CH₃OH + H₂O
2. CO₂ + H₂ ⇌ CO + H₂O

The familiar CO + 2H₂ ⇌ CH₃OH reaction is a combination of those two. Using CO₂ hydrogenation plus reverse water-gas shift matches the Vanden Bussche–Froment kinetic model for commercial Cu/ZnO/Al₂O₃ catalyst.

## Why water matters

Water is both a product and a kinetic inhibitor. In the rate expression, the adsorption term grows with the water-to-hydrogen ratio, so methanol formation slows as water builds up along the catalyst bed. That is one reason a small amount of CO₂ is useful but too much CO₂ can hurt performance by producing more water.

## Why the reactor has a hot spot

Methanol synthesis is exothermic. Near the inlet, reactant partial pressures are high and reaction is fast, so heat generation initially outruns cooling. Farther along the bed, reactants are depleted, equilibrium becomes limiting, and cooling brings the temperature back down. The maximum in between is the hot spot. If it gets too high, copper catalyst sintering and permanent activity loss become concerns.

## Why purge is unavoidable

Methane and nitrogen do not react appreciably in the synthesis loop. Without purge, they accumulate indefinitely and dilute the reactants. Purging controls inerts, but the purge also throws away hydrogen and carbon oxides. The purge-policy chart shows that tradeoff directly.

## Why Anderson acceleration is used

The recycle stream is unknown until the reactor and separator are solved, but the reactor inlet depends on recycle. That circular dependency is a tear-stream problem. Plain successive substitution converges slowly when purge is small. Anderson acceleration uses several previous residuals to extrapolate toward the fixed point. A Wegstein fallback protects stiff cases.

## Why the browser solver is adaptive

Near equilibrium, the kinetic and thermal equations become stiff. A fixed-step RK4 method can overshoot equilibrium, create a false temperature spike, and then oscillate. The dashboard therefore uses step-doubling error control: it compares one full step with two half steps and shrinks the step when they disagree too much.

## Results worth remembering

- Base case: 546 tonnes/day, 94.6% carbon efficiency, 285.9 °C hot spot, recycle ratio 2.42.
- The reactor reaches about 93% of its equilibrium methanol formation, so catalyst inventory and inlet temperature have weak marginal effects in the base case.
- Reducing purge improves carbon efficiency but increases loop inventory and inert concentration.
- The optimizer found 553 tonnes/day with less catalyst, but only by accepting higher pressure, more compression work, and a hot spot near 294 °C.
- In the CHE 210 feed comparison, the original feed made the most methanol because it contained more carbon, while the high-H₂ feed had much better carbon efficiency.
- Adding thermal effects showed that a 280 °C reactor inlet can create a hot spot above 318 °C, a risk hidden by an isothermal classroom model.

## Likely interview questions

### Why not model CO hydrogenation directly?

Because only two reactions are independent. The chosen pair matches the published kinetic mechanism and still accounts for CO through reverse water-gas shift.

### What does stoichiometric number mean?

SN = (H₂ − CO₂)/(CO + CO₂). A value near 2 means the feed contains approximately the hydrogen required to convert both carbon oxides to methanol. Much higher values waste hydrogen through purge; much lower values leave carbon unconverted.

### What is approach to equilibrium?

It compares actual methanol formed in the reactor with the methanol that would form if the same inlet reached equilibrium at outlet temperature and pressure. Near 100% means the reactor is equilibrium-limited; much lower means kinetics, catalyst inventory, or residence time are limiting.

### What would you add next?

The highest-value upgrades would be fugacity corrections with an equation of state, pressure drop, catalyst effectiveness/deactivation, a rigorous separator flash, heat integration, and an economic objective with equipment and utility costs.

### What are the biggest model limitations?

Ideal-gas partial pressures, lumped cooling, no pressure drop, no intraparticle diffusion, simplified separator recovery, and no catalyst aging. It is a screening and learning model, not a plant design package.

## Resume bullet options

- Built a Python syngas-to-methanol digital twin coupling Vanden Bussche–Froment kinetics, a cooled plug-flow reactor energy balance, and an Anderson-accelerated recycle/purge loop solver; predicted 546 t/day at 94.6% carbon efficiency for a 2,500 kmol/h base case.
- Developed an interactive GitHub Pages simulator and constrained optimizer to evaluate production, carbon efficiency, catalyst inventory, compression, and catalyst hot-spot tradeoffs across syngas compositions.
- Revisited CHE 210 methanol design cases with kinetic and thermal modeling, showing that high-H₂ feed improved carbon efficiency to 84.4% while a 280 °C inlet created a >318 °C hot-spot risk hidden by isothermal analysis.
