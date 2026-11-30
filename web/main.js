// User interface: collects parameters, sends them to the Web Worker, plots results.
// No physics here; the model is the Python package firnmodel/.

const PRESETS = {
  dry: { T_mean_C: -25, T_amp_C: 15, warming_C_per_yr: 0, years: 10, depth: 30,
         ice_lens_depth: 0, runoff_tau_days: 0 },
  percolation: { T_mean_C: -12, T_amp_C: 14, warming_C_per_yr: 0.4, years: 5, depth: 20,
                 ice_lens_depth: 3.0, ice_lens_thickness: 0.3, runoff_tau_days: 0 },
  heavy: { T_mean_C: -9, T_amp_C: 14, warming_C_per_yr: 0, years: 5, depth: 20,
           ice_lens_depth: 0, runoff_tau_days: 0, free_drainage: false },
};

const form = document.getElementById("params");
const runBtn = document.getElementById("run");
const statusEl = document.getElementById("status");
const bar = document.getElementById("bar");
const presetSel = document.getElementById("preset");
let defaults = null;

const worker = new Worker("worker.js");

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "status") statusEl.textContent = m.text;
  else if (m.type === "ready") {
    defaults = m.defaults;
    document.getElementById("pyver").textContent = ` · Pyodide ${m.pyodideVersion}`;
    applyPreset(presetSel.value);
    runBtn.disabled = false;
    runBtn.textContent = "Run simulation";
    statusEl.textContent = "Ready.";
    run();
  } else if (m.type === "progress") {
    bar.style.width = `${(100 * m.value).toFixed(1)}%`;
  } else if (m.type === "result") {
    bar.style.width = "100%";
    runBtn.disabled = false;
    runBtn.textContent = "Run simulation";
    statusEl.textContent = `Finished in ${m.data.runtime_s.toFixed(1)} s.`;
    plotAll(m.data);
  } else if (m.type === "error") {
    runBtn.disabled = false;
    runBtn.textContent = "Run simulation";
    statusEl.textContent = "Error: " + m.text;
    statusEl.classList.add("error");
  }
};

function setForm(values) {
  for (const [k, v] of Object.entries(values)) {
    const el = form.elements.namedItem(k);
    if (!el) continue;
    if (el.type === "checkbox") el.checked = Boolean(v);
    else el.value = v;
  }
}

function applyPreset(name) {
  if (name === "custom") return;
  setForm(defaults);
  setForm(PRESETS[name]);
}

function readForm() {
  const p = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    if (el.type === "checkbox") p[el.name] = el.checked;
    else if (el.type === "number") {
      const v = parseFloat(el.value);
      if (Number.isNaN(v)) throw new Error(`${el.name} is empty`);
      p[el.name] = v;
    } else p[el.name] = el.value;
  }
  return p;
}

presetSel.addEventListener("change", () => applyPreset(presetSel.value));
form.addEventListener("input", () => { presetSel.value = "custom"; });
runBtn.addEventListener("click", run);

function run() {
  let params;
  try { params = readForm(); } catch (err) { statusEl.textContent = err.message; return; }
  statusEl.classList.remove("error");
  runBtn.disabled = true;
  runBtn.textContent = "Running…";
  bar.style.width = "0%";
  statusEl.textContent = "Running the model…";
  worker.postMessage({ type: "run", params });
}

// ----------------------------------------------------------------- plotting
const CONFIG = { responsive: true, displaylogo: false };
const FONT = { family: "system-ui, sans-serif", size: 12 };

function layout(title, xTitle, yTitle, extra = {}) {
  return Object.assign({
    title: { text: title, font: { size: 14 } },
    font: FONT,
    margin: { l: 60, r: 20, t: 40, b: 45 },
    xaxis: { title: { text: xTitle } },
    yaxis: { title: { text: yTitle } },
    legend: { orientation: "h", y: -0.25 },
  }, extra);
}

function heatmap(id, d, key, title, cbTitle, colorscale, zmin, zmax, reverse = false) {
  Plotly.react(id, [{
    type: "heatmap", x: d.t_years, y: d.z_m, z: d[key],
    colorscale, reversescale: reverse, zmin, zmax,
    colorbar: { title: { text: cbTitle, side: "right" } },
    hovertemplate: "t = %{x:.2f} yr<br>depth = %{y:.2f} m<br>%{z}<extra></extra>",
  }], layout(title, "Time (years)", "Depth below surface (m)",
    { yaxis: { title: { text: "Depth below surface (m)" }, autorange: "reversed" } }), CONFIG);
}

function steps(edges, values) {
  // turn layer edges + values into a step line (value vs depth)
  const x = [], y = [];
  for (let i = 0; i < values.length; i++) {
    x.push(values[i], values[i]);
    y.push(edges[i], edges[i + 1]);
  }
  return { x, y };
}

function fmt(v, d = 2) { return Number.isFinite(v) ? v.toFixed(d) : "∞"; }

function plotAll(d) {
  const s = d.summary;
  const p = d.params;
  const ratioClass = s.melt_to_accumulation > 1 ? "warn" : "";
  document.getElementById("summary").innerHTML = `
    <div><span>Snowfall</span><b>${fmt(s.accumulation_mwe)} m w.e.</b></div>
    <div><span>Surface melt</span><b>${fmt(s.melt_mwe)} m w.e.</b></div>
    <div class="${ratioClass}"><span>Melt ÷ snowfall</span><b>${fmt(s.melt_to_accumulation)}</b></div>
    <div><span>Refrozen</span><b>${fmt(s.refrozen_mwe)} m w.e.</b></div>
    <div><span>Drained at base</span><b>${fmt(s.drainage_mwe)} m w.e.</b></div>
    <div><span>Lateral runoff</span><b>${fmt(s.runoff_mwe)} m w.e.</b></div>
    <div><span>Max surface pond</span><b>${fmt(s.max_pond_m)} m</b></div>
    <div><span>Firn air content</span><b>${fmt(s.firn_air_start_m)} → ${fmt(s.firn_air_end_m)} m</b></div>
    <div><span>Mass balance error</span><b>${s.mass_balance_error_kg_m2.toExponential(1)} kg m⁻²</b></div>`;

  Plotly.react("plot-forcing", [
    { x: d.ts_years, y: d.T_surface_C, name: "Air / surface forcing temperature", line: { color: "#333", width: 1 } },
  ], layout("Surface temperature forcing", "Time (years)", "Temperature (°C)",
    { shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#aaa", dash: "dot" } }] }), CONFIG);

  heatmap("plot-T", d, "T_C", "Firn temperature", "°C", "RdBu", Math.min(-25, p.T_mean_C - p.T_amp_C), 0, false);
  heatmap("plot-rho", d, "rho", "Density", "kg m⁻³", "Viridis", p.rho_snow, 917);
  heatmap("plot-sat", d, "saturation", "Liquid water saturation (fraction of pore space)", "–", "Blues", 0, 1, true);

  Plotly.react("plot-water", [
    { x: d.ts_years, y: d.pond_m, name: "Surface pond depth (m)", line: { color: "#1f77b4" } },
    { x: d.ts_years, y: d.liquid_water_mwe, name: "Liquid water in firn (m w.e.)", line: { color: "#ff7f0e" } },
  ], layout("Ponded and stored liquid water", "Time (years)", "Water (m / m w.e.)"), CONFIG);

  Plotly.react("plot-budget", [
    { x: d.ts_years, y: d.cum_melt_mwe, name: "Melt" },
    { x: d.ts_years, y: d.cum_refrozen_mwe, name: "Refrozen" },
    { x: d.ts_years, y: d.cum_drainage_mwe, name: "Drained at base" },
    { x: d.ts_years, y: d.cum_runoff_mwe, name: "Lateral runoff" },
  ], layout("Cumulative water budget", "Time (years)", "m w.e."), CONFIG);

  const r0 = steps(d.init_edges, d.init_rho), r1 = steps(d.final_edges, d.final_rho);
  const zmax = Math.max(d.init_edges[d.init_edges.length - 1], d.final_edges[d.final_edges.length - 1]);
  Plotly.react("plot-prof-rho", [
    { x: r0.x, y: r0.y, name: "Initial", line: { color: "#999", dash: "dash" } },
    { x: r1.x, y: r1.y, name: "Final", line: { color: "#222" } },
    { x: [p.rho_impermeable, p.rho_impermeable], y: [0, zmax], name: "Impermeable density",
      line: { color: "#1f77b4", dash: "dot" }, mode: "lines" },
  ], layout("Density profile", "Density (kg m⁻³)", "Depth (m)",
    { yaxis: { title: { text: "Depth (m)" }, autorange: "reversed" }, xaxis: { title: { text: "Density (kg m⁻³)" }, range: [300, 930] } }), CONFIG);

  const T0 = steps(d.init_edges, d.init_T_C), T1 = steps(d.final_edges, d.final_T_C);
  Plotly.react("plot-prof-T", [
    { x: T0.x, y: T0.y, name: "Initial", line: { color: "#999", dash: "dash" } },
    { x: T1.x, y: T1.y, name: "Final", line: { color: "#c0392b" } },
  ], layout("Temperature profile", "Temperature (°C)", "Depth (m)",
    { yaxis: { title: { text: "Depth (m)" }, autorange: "reversed" } }), CONFIG);
}
