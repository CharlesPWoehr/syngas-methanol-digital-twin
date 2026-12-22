"use strict";

/*
 * Browser implementation of the same reduced-order loop used by the Python
 * package.  It is intentionally dependency-free so the GitHub Pages demo is
 * fast and inspectable.  Species order: CO, CO2, H2, CH3OH, H2O, CH4, N2.
 */
const SPECIES = ["CO", "CO2", "H2", "CH3OH", "H2O", "CH4", "N2"];
const STOICH = [
  [0, -1, -3, 1, 1, 0, 0],
  [1, -1, -1, 0, 1, 0, 0],
];
const CP = [
  [30.87, -1.285e-2, 2.789e-5, -1.272e-8],
  [19.80, 7.344e-2, -5.602e-5, 1.715e-8],
  [27.14, 9.274e-3, -1.381e-5, 7.645e-9],
  [21.15, 7.092e-2, 2.587e-5, -2.852e-8],
  [32.24, 1.924e-3, 1.055e-5, -3.596e-9],
  [19.25, 5.213e-2, 1.197e-5, -1.132e-8],
  [31.15, -1.357e-2, 2.680e-5, -1.168e-8],
];
const HF = [-110530, -393510, 0, -200940, -241830, -74870, 0];
const R = 8.314462618;

const PRESETS = {
  industrial: { h2: 67, co: 24, co2: 6, inert: 3, pressure: 75, inlet: 230, coolant: 225, catalyst: 50, purge: 4, activity: 100, fresh: 2500 },
  original: { h2: 60, co: 30, co2: 7, inert: 3, pressure: 70, inlet: 280, coolant: 275, catalyst: 2.5, purge: 9.1, activity: 100, fresh: 100 },
  highH2: { h2: 70, co: 20, co2: 7, inert: 3, pressure: 70, inlet: 280, coolant: 275, catalyst: 2.5, purge: 9.1, activity: 100, fresh: 100 },
  highCO: { h2: 50, co: 40, co2: 7, inert: 3, pressure: 70, inlet: 280, coolant: 275, catalyst: 2.5, purge: 9.1, activity: 100, fresh: 100 },
  green: { h2: 74, co: 5, co2: 20, inert: 1, pressure: 80, inlet: 240, coolant: 235, catalyst: 50, purge: 2.5, activity: 100, fresh: 2500 },
  hydrogen: { h2: 78, co: 15, co2: 4, inert: 3, pressure: 75, inlet: 230, coolant: 225, catalyst: 50, purge: 7, activity: 100, fresh: 2500 },
};

let freshFeed = 2500;
let currentResult = null;
let currentConfig = null;

const $ = (id) => document.getElementById(id);
const sum = (xs) => xs.reduce((a, b) => a + b, 0);
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

function heatCapacities(t) {
  return CP.map(([a, b, c, d]) => a + b * t + c * t * t + d * t ** 3);
}

function enthalpies(t) {
  const t0 = 298.15;
  const integral = [t - t0, (t ** 2 - t0 ** 2) / 2, (t ** 3 - t0 ** 3) / 3, (t ** 4 - t0 ** 4) / 4];
  return CP.map((row, i) => HF[i] + row.reduce((acc, coeff, j) => acc + coeff * integral[j], 0));
}

function equilibriumConstants(t) {
  return [10 ** (3066 / t - 10.592), 10 ** (2073 / t - 2.029)];
}

function rates(t, pressure, flows, activity) {
  const total = Math.max(sum(flows), 1e-12);
  const p = flows.map((f) => Math.max(pressure * Math.max(f, 0) / total, 1e-12));
  const k = (a, b) => a * Math.exp(b / (R * t));
  const k1 = k(1.07, 36696);
  const k2 = 3453.38;
  const k3 = k(0.499, 17197);
  const k4 = k(6.62e-11, 124119);
  const k5 = k(1.22e10, -94765);
  const [keq1, keq3] = equilibriumConstants(t);
  const beta = 1 + k2 * p[4] / p[2] + k3 * Math.sqrt(p[2]) + k4 * p[4];
  const drive1 = 1 - (p[4] * p[3]) / (keq1 * p[2] ** 3 * p[1]);
  const drive2 = 1 - keq3 * (p[4] * p[0]) / (p[1] * p[2]);
  return [
    activity * k1 * p[1] * p[2] * drive1 / beta ** 3,
    activity * k5 * p[1] * drive2 / beta,
  ];
}

function reactorDerivative(state, config) {
  const flows = state.slice(0, 7).map((x) => Math.max(x, 0));
  const t = clamp(state[7], 300, 900);
  const r = rates(t, config.pressure, flows, config.activity);
  const dFlows = SPECIES.map((_, i) => 3.6 * (STOICH[0][i] * r[0] + STOICH[1][i] * r[1]));
  const cp = heatCapacities(t);
  const heatCapacityRate = 1000 * flows.reduce((acc, f, i) => acc + f * cp[i], 0);
  const h = enthalpies(t);
  const reactionEnthalpy = STOICH.map((row) => row.reduce((acc, nu, i) => acc + nu * h[i], 0));
  const reactionHeat = -(reactionEnthalpy[0] * r[0] + reactionEnthalpy[1] * r[1]);
  const cooling = config.cooling * (t - (config.coolant + 273.15));
  const dT = 3600 * (reactionHeat - cooling) / Math.max(heatCapacityRate, 1);
  return [...dFlows, dT];
}

function rk4Step(state, dw, config) {
  const k1 = reactorDerivative(state, config);
  const s2 = state.map((x, i) => x + 0.5 * dw * k1[i]);
  const k2 = reactorDerivative(s2, config);
  const s3 = state.map((x, i) => x + 0.5 * dw * k2[i]);
  const k3 = reactorDerivative(s3, config);
  const s4 = state.map((x, i) => x + dw * k3[i]);
  const k4 = reactorDerivative(s4, config);
  return state.map((x, i) => x + dw * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6);
}

function simulateReactor(config, inlet) {
  // Adaptive RK4 with step-doubling error control.  A fixed-step method is
  // not reliable here: near equilibrium the kinetic/thermal system becomes
  // stiff enough that an oversized step can create a false hot spot.
  let state = [...inlet, config.inlet + 273.15];
  let catalyst = 0;
  let dw = config.catalystKg / 240;
  const minDw = config.catalystKg / 250000;
  const maxDw = config.catalystKg / 45;
  let hotspot = config.inlet;
  const profile = [{ catalyst: 0, temperature: config.inlet, methanol: 100 * inlet[3] / sum(inlet) }];
  let nextProfile = config.catalystKg / 45;
  let acceptedSteps = 0;

  while (catalyst < config.catalystKg - 1e-9 && acceptedSteps < 30000) {
    dw = Math.min(dw, config.catalystKg - catalyst);
    const oneStep = rk4Step(state, dw, config);
    const halfStep = rk4Step(state, dw / 2, config);
    const twoSteps = rk4Step(halfStep, dw / 2, config);

    let scaledError = 0;
    for (let i = 0; i < state.length; i++) {
      const scale = i === 7 ? 0.02 : Math.max(0.01, Math.abs(state[i]) * 2e-6);
      scaledError = Math.max(scaledError, Math.abs(twoSteps[i] - oneStep[i]) / scale);
    }

    if (scaledError <= 1 || dw <= minDw * 1.01) {
      // Richardson extrapolation removes the leading RK4 error term.
      state = twoSteps.map((x, i) => x + (x - oneStep[i]) / 15);
      for (let i = 0; i < 7; i++) state[i] = Math.max(state[i], 0);
      catalyst += dw;
      acceptedSteps += 1;
      hotspot = Math.max(hotspot, state[7] - 273.15);
      if (catalyst >= nextProfile || catalyst >= config.catalystKg) {
        profile.push({
          catalyst,
          temperature: state[7] - 273.15,
          methanol: 100 * state[3] / Math.max(sum(state.slice(0, 7)), 1e-12),
        });
        nextProfile += config.catalystKg / 45;
      }
      const growth = scaledError === 0 ? 2 : clamp(0.9 * scaledError ** -0.2, 0.35, 2.2);
      dw = clamp(dw * growth, minDw, maxDw);
    } else {
      dw = Math.max(dw * clamp(0.9 * scaledError ** -0.25, 0.12, 0.85), minDw);
    }
  }

  return {
    outlet: state.slice(0, 7),
    outletTemperature: state[7] - 273.15,
    hotspot,
    profile,
    acceptedSteps,
  };
}

function equilibriumMethanol(config, inlet, temperatureC) {
  // Two-extent Newton solve in log-residual form.  This is used only for
  // the approach-to-equilibrium KPI; the reactor itself is kinetic.
  const t = temperatureC + 273.15;
  const [k1, k3] = equilibriumConstants(t);
  let x = [0.08 * (inlet[0] + inlet[1]), 0];

  const residual = (extents) => {
    const flows = inlet.map((f, i) => Math.max(f + STOICH[0][i] * extents[0] + STOICH[1][i] * extents[1], 1e-10));
    const total = sum(flows);
    const p = flows.map((f) => config.pressure * f / total);
    return [
      Math.log(p[3] * p[4]) - Math.log(k1 * p[1] * p[2] ** 3),
      Math.log(p[1] * p[2]) - Math.log(k3 * p[0] * p[4]),
    ];
  };

  let lambda = 1e-3;
  for (let iteration = 0; iteration < 100; iteration++) {
    const f = residual(x);
    const norm = Math.hypot(...f);
    if (norm < 1e-11) break;
    const eps = [Math.max(1e-6, Math.abs(x[0]) * 1e-6), Math.max(1e-6, Math.abs(x[1]) * 1e-6)];
    const fx = residual([x[0] + eps[0], x[1]]);
    const fy = residual([x[0], x[1] + eps[1]]);
    const j = [
      [(fx[0] - f[0]) / eps[0], (fy[0] - f[0]) / eps[1]],
      [(fx[1] - f[1]) / eps[0], (fy[1] - f[1]) / eps[1]],
    ];
    const a00 = j[0][0] ** 2 + j[1][0] ** 2 + lambda;
    const a01 = j[0][0] * j[0][1] + j[1][0] * j[1][1];
    const a11 = j[0][1] ** 2 + j[1][1] ** 2 + lambda;
    const b0 = -(j[0][0] * f[0] + j[1][0] * f[1]);
    const b1 = -(j[0][1] * f[0] + j[1][1] * f[1]);
    const det = a00 * a11 - a01 * a01;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-18) break;
    const limit = 0.35 * sum(inlet);
    const dx = [
      clamp((b0 * a11 - b1 * a01) / det, -limit, limit),
      clamp((a00 * b1 - a01 * b0) / det, -limit, limit),
    ];
    const candidate = [x[0] + dx[0], x[1] + dx[1]];
    const candidateNorm = Math.hypot(...residual(candidate));
    if (candidateNorm < norm) {
      x = candidate;
      lambda = Math.max(lambda * 0.35, 1e-12);
    } else {
      lambda = Math.min(lambda * 8, 1e9);
      if (lambda >= 1e9) break;
    }
  }
  return Math.max(inlet[3] + x[0], 0);
}

function simulateLoop(config, initialRecycle = null) {
  const fresh = config.freshVector;
  let recycle = initialRecycle
    ? [...initialRecycle]
    : fresh.map((f, i) => f * [1.2, 0.8, 4.2, 0.03, 0.03, 3, 3][i]);

  const evaluate = (candidate) => {
    const inlet = fresh.map((f, i) => f + candidate[i]);
    const reactor = simulateReactor(config, inlet);
    const product = [0, 0, 0, 0.98 * reactor.outlet[3], 0.95 * reactor.outlet[4], 0, 0];
    const separatorGas = reactor.outlet.map((f, i) => Math.max(f - product[i], 0));
    const purge = separatorGas.map((f) => config.purgeFraction * f);
    const newRecycle = separatorGas.map((f, i) => f - purge[i]);
    return { fresh, inlet, reactor, product, separatorGas, purge, recycle: newRecycle };
  };

  // Anderson acceleration on the recycle tear stream.  Plain successive
  // substitution is slow when purge is small because hydrogen and inerts
  // accumulate over many passes; Anderson mixing uses the last few
  // residuals to extrapolate toward the fixed point.
  const historyX = [];
  const historyG = [];
  const historyF = [];
  let result = null;
  let residual = Infinity;
  let iterations = 0;

  for (iterations = 1; iterations <= 70; iterations++) {
    result = evaluate(recycle);
    const fixedPointResidual = result.recycle.map((f, i) => f - recycle[i]);
    residual = Math.max(...fixedPointResidual.map(Math.abs));
    result.iterations = iterations;
    result.residual = residual;
    if (residual < 0.005) break;

    historyX.push([...recycle]);
    historyG.push([...result.recycle]);
    historyF.push(fixedPointResidual);
    if (historyX.length > 6) {
      historyX.shift(); historyG.shift(); historyF.shift();
    }

    const m = historyF.length - 1;
    let nextRecycle;
    if (m === 0) {
      nextRecycle = result.recycle;
    } else {
      const dF = [];
      const dG = [];
      for (let j = 0; j < m; j++) {
        dF.push(historyF[j + 1].map((v, i) => v - historyF[j][i]));
        dG.push(historyG[j + 1].map((v, i) => v - historyG[j][i]));
      }
      const a = Array.from({ length: m }, () => Array(m).fill(0));
      const b = Array(m).fill(0);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < m; j++) {
          a[i][j] = dF[i].reduce((acc, v, k) => acc + v * dF[j][k], 0);
        }
        b[i] = dF[i].reduce((acc, v, k) => acc + v * historyF[m][k], 0);
        a[i][i] += 1e-9;
      }
      // Gaussian elimination with partial pivoting.
      for (let i = 0; i < m; i++) {
        let pivot = i;
        for (let r = i + 1; r < m; r++) if (Math.abs(a[r][i]) > Math.abs(a[pivot][i])) pivot = r;
        [a[i], a[pivot]] = [a[pivot], a[i]];
        [b[i], b[pivot]] = [b[pivot], b[i]];
        for (let r = i + 1; r < m; r++) {
          const factor = a[r][i] / a[i][i];
          for (let c = i; c < m; c++) a[r][c] -= factor * a[i][c];
          b[r] -= factor * b[i];
        }
      }
      const gamma = Array(m).fill(0);
      for (let i = m - 1; i >= 0; i--) {
        gamma[i] = (b[i] - a[i].reduce((acc, v, j) => j > i ? acc + v * gamma[j] : acc, 0)) / a[i][i];
      }
      nextRecycle = result.recycle.map((v, i) => v - dG.reduce((acc, d, j) => acc + gamma[j] * d[i], 0));
      if (!nextRecycle.every(Number.isFinite)) nextRecycle = result.recycle;
    }
    recycle = nextRecycle.map((x) => Math.max(x, 0));
  }

  const methanol = result.product[3];
  const freshCarbon = fresh[0] + fresh[1];
  const inletCarbon = result.inlet[0] + result.inlet[1];
  const outletCarbon = result.reactor.outlet[0] + result.reactor.outlet[1];
  const equilibrium = equilibriumMethanol(config, result.inlet, result.reactor.outletTemperature);
  result.kpis = {
    production: methanol * 32.04 * 24 / 1000,
    carbonEfficiency: 100 * methanol / freshCarbon,
    hotspot: result.reactor.hotspot,
    recycleRatio: sum(result.recycle) / sum(fresh),
    perPass: 100 * (inletCarbon - outletCarbon) / inletCarbon,
    approach: 100 * (result.reactor.outlet[3] - result.inlet[3]) / Math.max(equilibrium - result.inlet[3], 1e-9),
    outletMethanol: 100 * result.reactor.outlet[3] / sum(result.reactor.outlet),
  };
  return result;
}

function readConfig() {
  const raw = {
    h2: Number($("h2").value),
    co: Number($("co").value),
    co2: Number($("co2").value),
    inert: Number($("inert").value),
  };
  const total = sum(Object.values(raw));
  const frac = Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, v / total]));
  const methaneShare = 2 / 3;
  const config = {
    freshFeed,
    composition: {
      CO: frac.co,
      CO2: frac.co2,
      H2: frac.h2,
      CH4: frac.inert * methaneShare,
      N2: frac.inert * (1 - methaneShare),
    },
    pressure: Number($("pressure").value),
    inlet: Number($("inlet").value),
    coolant: Number($("coolant").value),
    catalystKg: Number($("catalyst").value) * 1000,
    purgeFraction: Number($("purge").value) / 100,
    activity: Number($("activity").value) / 100,
    cooling: 18,
  };
  config.freshVector = SPECIES.map((species) => freshFeed * (config.composition[species] || 0));
  config.stoichiometricNumber = (frac.h2 - frac.co2) / Math.max(frac.co + frac.co2, 1e-12);
  config.normalizedComposition = frac;
  return config;
}

function format(value, digits = 1) {
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

function updateOutputs(config) {
  const c = config.normalizedComposition;
  $("h2Out").textContent = `${format(100 * c.h2)}%`;
  $("coOut").textContent = `${format(100 * c.co)}%`;
  $("co2Out").textContent = `${format(100 * c.co2)}%`;
  $("inertOut").textContent = `${format(100 * c.inert)}%`;
  $("compositionNote").textContent = `Normalized to 100%. Stoichiometric number SN = ${format(config.stoichiometricNumber, 2)} (about 2.0–2.1 is the usual target). Fresh feed basis: ${format(freshFeed, 0)} kmol/h.`;
  $("pressureOut").textContent = `${$("pressure").value} bar`;
  $("inletOut").textContent = `${$("inlet").value} °C`;
  $("coolantOut").textContent = `${$("coolant").value} °C`;
  $("catalystOut").textContent = `${$("catalyst").value} t`;
  $("purgeOut").textContent = `${format(Number($("purge").value))}%`;
  $("activityOut").textContent = `${$("activity").value}%`;
}

function drawLineChart(canvas, points, options) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const pad = { left: 62, right: 22, top: 24, bottom: 48 };
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "rgba(255,255,255,.025)";
  ctx.fillRect(0, 0, width, height);

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  let xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...ys, options.yMin ?? Infinity), yMax = Math.max(...ys, options.yMax ?? -Infinity);
  if (options.includeZero) yMin = Math.min(yMin, 0);
  const yPad = Math.max((yMax - yMin) * 0.12, 1);
  yMin -= yPad; yMax += yPad;
  if (xMax === xMin) xMax += 1;

  const sx = (x) => pad.left + (x - xMin) / (xMax - xMin) * (width - pad.left - pad.right);
  const sy = (y) => height - pad.bottom - (y - yMin) / (yMax - yMin) * (height - pad.top - pad.bottom);

  ctx.strokeStyle = "rgba(190,220,255,.18)";
  ctx.fillStyle = "#a9bdd1";
  ctx.font = "22px Inter, system-ui, sans-serif";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = yMin + (yMax - yMin) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.left, sy(y)); ctx.lineTo(width - pad.right, sy(y)); ctx.stroke();
    ctx.fillText(format(y, options.yDigits ?? 0), 8, sy(y) + 7);
  }
  ctx.fillText(options.xLabel, width / 2 - 70, height - 10);
  ctx.save();
  ctx.translate(20, height / 2 + 55); ctx.rotate(-Math.PI / 2); ctx.fillText(options.yLabel, 0, 0); ctx.restore();

  if (options.threshold !== undefined && options.threshold > yMin && options.threshold < yMax) {
    ctx.strokeStyle = "rgba(255,122,122,.75)";
    ctx.setLineDash([8, 7]);
    ctx.beginPath(); ctx.moveTo(pad.left, sy(options.threshold)); ctx.lineTo(width - pad.right, sy(options.threshold)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#ff9a9a";
    ctx.fillText(options.thresholdLabel || "", pad.left + 8, sy(options.threshold) - 8);
  }

  const gradient = ctx.createLinearGradient(pad.left, 0, width - pad.right, 0);
  gradient.addColorStop(0, "#39d5e8");
  gradient.addColorStop(1, "#52e6a8");
  ctx.strokeStyle = gradient;
  ctx.lineWidth = 4;
  ctx.lineJoin = "round";
  ctx.beginPath();
  points.forEach((p, i) => i === 0 ? ctx.moveTo(sx(p.x), sy(p.y)) : ctx.lineTo(sx(p.x), sy(p.y)));
  ctx.stroke();

  if (options.marker) {
    ctx.fillStyle = "#ffc857";
    ctx.beginPath(); ctx.arc(sx(options.marker.x), sy(options.marker.y), 8, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#07111f"; ctx.lineWidth = 3; ctx.stroke();
  }
}

render.chartToken = 0;
function render(result, config) {
  currentResult = result;
  currentConfig = config;
  updateOutputs(config);
  $("kpiProduction").textContent = format(result.kpis.production, result.kpis.production < 100 ? 2 : 0);
  $("kpiCarbon").textContent = `${format(result.kpis.carbonEfficiency)}%`;
  $("kpiHotspot").textContent = `${format(result.kpis.hotspot, 0)} °C`;
  $("hotspotNote").textContent = result.kpis.hotspot > 300 ? "above 300 °C design guardrail" : result.kpis.hotspot > 295 ? "close to 295 °C optimizer guardrail" : "inside optimizer guardrail";
  $("kpiRecycle").textContent = format(result.kpis.recycleRatio, 2);
  $("kpiPerPass").textContent = `${format(result.kpis.perPass)}%`;
  $("kpiApproach").textContent = `${format(result.kpis.approach, 0)}%`;

  const status = $("loopStatus");
  status.textContent = result.residual < 0.01 ? `Converged · ${result.iterations} iterations` : `Approximate · residual ${format(result.residual, 3)}`;
  status.classList.toggle("warning", result.residual >= 0.01 || result.kpis.hotspot > 300);

  $("pfdFresh").textContent = format(sum(result.fresh), 0);
  $("pfdInlet").textContent = format(sum(result.inlet), 0);
  $("pfdOutletMeoh").textContent = format(result.kpis.outletMethanol);
  $("pfdProduct").textContent = format(sum(result.product), 0);
  $("pfdRecycle").textContent = format(sum(result.recycle), 0);
  $("pfdPurge").textContent = format(sum(result.purge), 0);

  const rows = [
    ["Fresh feed", result.fresh],
    ["Reactor inlet", result.inlet],
    ["Reactor outlet", result.reactor.outlet],
    ["Crude product", result.product],
    ["Purge", result.purge],
    ["Recycle", result.recycle],
  ];
  $("streamTable").innerHTML = rows.map(([name, flows]) => {
    const cells = [sum(flows), flows[2], flows[0], flows[1], flows[3], flows[4], flows[5] + flows[6]];
    return `<tr><td>${name}</td>${cells.map((v) => `<td>${format(v, v < 10 ? 2 : 0)}</td>`).join("")}</tr>`;
  }).join("");

  drawLineChart(
    $("temperatureChart"),
    result.reactor.profile.map((p) => ({ x: p.catalyst / 1000, y: p.temperature })),
    { xLabel: "Catalyst (tonnes)", yLabel: "Temperature (°C)", threshold: 300, thresholdLabel: "300 °C guardrail" }
  );

  const chartToken = ++render.chartToken;
  setTimeout(() => {
    if (chartToken !== render.chartToken) return;
    const purgePoints = [];
    let warmRecycle = result.recycle;
    for (const purgePercent of [0.8, 2, 3.5, 5, 7, 9.5, 12]) {
      const trial = { ...config, purgeFraction: purgePercent / 100 };
      const trialResult = simulateLoop(trial, warmRecycle);
      warmRecycle = trialResult.recycle;
      purgePoints.push({ x: purgePercent, y: trialResult.kpis.production });
    }
    drawLineChart($("purgeChart"), purgePoints, {
      xLabel: "Purge fraction (%)",
      yLabel: "Methanol (t/day)",
      marker: { x: config.purgeFraction * 100, y: result.kpis.production },
    });
  }, 180);
}

function run() {
  const config = readConfig();
  const warmRecycle = currentResult && currentConfig && currentConfig.freshFeed === config.freshFeed
    ? currentResult.recycle
    : null;
  render(simulateLoop(config, warmRecycle), config);
}

function applyPreset(name) {
  const preset = PRESETS[name];
  freshFeed = preset.fresh;
  for (const id of ["h2", "co", "co2", "inert", "pressure", "inlet", "coolant", "catalyst", "purge", "activity"]) {
    $(id).value = preset[id];
  }
  $("optimizerNote").textContent = "Optimizer searches temperature, pressure, purge, and catalyst inventory while penalizing hot spots above 295 °C.";
  run();
}

function scoreCandidate(result, config) {
  let score = result.kpis.production;
  score -= 0.00055 * config.catalystKg;
  score += 0.35 * result.kpis.carbonEfficiency;
  score -= 8 * Math.max(0, result.kpis.hotspot - 295);
  score -= 35 * Math.max(0, result.kpis.recycleRatio - 6);
  score -= 3 * Math.max(0, 70 - result.kpis.carbonEfficiency);
  return score;
}

function optimizeInBrowser() {
  const base = readConfig();
  const button = $("optimizeButton");
  button.disabled = true;
  button.textContent = "Searching operating points…";

  // Let the button state paint before the synchronous search.
  setTimeout(() => {
    let best = null;
    const candidates = [];
    for (const inlet of [220, 232, 244]) {
      for (const pressure of [60, 75, 90]) {
        for (const purgePercent of [1.5, 3.5, 6]) {
          for (const catalystTonnes of [40, 65]) {
            candidates.push({
              ...base,
              inlet,
              coolant: Math.min(base.coolant, inlet - 3),
              pressure,
              purgeFraction: purgePercent / 100,
              catalystKg: catalystTonnes * 1000,
            });
          }
        }
      }
    }
    // Include the current point so the optimizer never makes the case worse.
    candidates.push(base);

    let warmRecycle = currentResult ? currentResult.recycle : null;
    for (const candidate of candidates) {
      const result = simulateLoop(candidate, warmRecycle);
      warmRecycle = result.recycle;
      const score = scoreCandidate(result, candidate);
      if (!best || score > best.score) best = { candidate, result, score };
    }

    $("pressure").value = best.candidate.pressure;
    $("inlet").value = best.candidate.inlet;
    $("coolant").value = best.candidate.coolant;
    $("catalyst").value = best.candidate.catalystKg / 1000;
    $("purge").value = best.candidate.purgeFraction * 100;
    render(best.result, readConfig());
    $("optimizerNote").textContent = `Best grid point found: ${format(best.result.kpis.production, 0)} t/day, ${format(best.result.kpis.carbonEfficiency)}% carbon efficiency, ${format(best.result.kpis.hotspot, 0)} °C hot spot. Use the Python optimizer for a finer Latin-hypercube + local search.`;
    button.disabled = false;
    button.textContent = "Find better operating point";
  }, 30);
}

function downloadCase() {
  const payload = {
    config: {
      fresh_feed_kmol_h: currentConfig.freshFeed,
      composition: currentConfig.composition,
      pressure_bar: currentConfig.pressure,
      inlet_temperature_c: currentConfig.inlet,
      coolant_temperature_c: currentConfig.coolant,
      catalyst_kg: currentConfig.catalystKg,
      cooling_w_per_kg_k: currentConfig.cooling,
      purge_fraction: currentConfig.purgeFraction,
      methanol_recovery: 0.98,
      water_recovery: 0.95,
      catalyst_activity: currentConfig.activity,
    },
    browser_kpis: currentResult.kpis,
    streams_kmol_h: {
      fresh_feed: currentResult.fresh,
      reactor_inlet: currentResult.inlet,
      reactor_outlet: currentResult.reactor.outlet,
      crude_methanol_product: currentResult.product,
      purge: currentResult.purge,
      recycle: currentResult.recycle,
    },
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "methanol-loop-case.json";
  link.click();
  URL.revokeObjectURL(link.href);
}

if (typeof document !== "undefined") {
  document.querySelectorAll("#controls input[type='range']").forEach((input) => {
    input.addEventListener("input", run);
  });
  $("preset").addEventListener("change", (event) => applyPreset(event.target.value));
  $("optimizeButton").addEventListener("click", optimizeInBrowser);
  $("downloadButton").addEventListener("click", downloadCase);
  run();
}

if (typeof module !== "undefined") {
  module.exports = { simulateLoop, simulateReactor, equilibriumMethanol, PRESETS };
}
