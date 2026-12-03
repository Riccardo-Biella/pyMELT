// pyMELT GUI - phase 3 frontend.
//
// Architecture:
// - Simulator: each sample carries its own components + seed; global sim params
//   (counts, background, smoothness, ps/ch, data_end, resolution, tau grid)
//   live in the middle column tabs.
// - Experimental: each file carries its own data + background params; global
//   resolution preset in the Resolution tab.
// - MELT model is bottom of the middle column, visually separated, independent
//   of which top tab is active.
//
// IMPORTANT: this script must be loaded BEFORE alpine.min.js. See base.html.

// --- SocketIO --------------------------------------------------------------

let socket = null;

document.addEventListener("DOMContentLoaded", () => {
  if (typeof io !== "undefined") {
    socket = io();
    socket.on("connect", () => console.info("[pymelt_gui] socket connected:", socket.id));
    socket.on("disconnect", (reason) => console.info("[pymelt_gui] socket disconnected:", reason));
  } else {
    console.warn("[pymelt_gui] socket.io client not loaded");
  }
});


// --- Fetch helper ----------------------------------------------------------

async function fetchJSON(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await resp.json().catch(() => ({ error: `non-JSON response (${resp.status})` }));
  if (!resp.ok || body.error) throw new Error(body.error || `HTTP ${resp.status}`);
  return body;
}

function triggerDownload(blob, filename) {
  // Browser-side blob download via temporary anchor. URL is revoked after
  // the click so we don't leak object URLs.
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // Give the browser a tick to start the download before we revoke
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}


// --- Defaults (mirror src/batch/batch_params.py) ---------------------------

const DATA_DEFAULTS = {
  left_of_max: 3,
  left_of_max_t0: 20,
  stop_data: 25800,
  binning: 10,
  psperchannel: 3.0,
};
const BACKGROUND_DEFAULTS = {
  start_bg: 25000,
  stop_bg: 25800,
};
const MELT_DEFAULTS = {
  Ntau: 250,
  cutoff: 1e-6,
  entweight_start: 1e-4,
  entweight_end: 1e-9,
  cutoff_chi2: 1.4,
};
const SIM_DATA_DEFAULTS = {
  // Per-sample sim Data tab: spectrum shape + target counts + monte-carlo size.
  psperchannel: 3.0,
  data_end: 25800,
  counts: 25_000_000,
  sim_smoothness: 1000,
};
const SIM_BG_DEFAULTS = {
  // Per-sample sim Background tab: single constant offset.
  const_background: 6.0,
};
const COMPONENT_TEMPLATES = [
  { mean: 125.0,  fwhm: 5.0,   intensity: 0.15 },
  { mean: 380.0,  fwhm: 5.0,   intensity: 0.15 },
  { mean: 1500.0, fwhm: 200.0, intensity: 0.70 },
];
// Phase 9 prep: every file/sample gets a style slot that future per-sample
// styling will populate (color: hex string or null = auto; linestyle: solid|
// dashed|dotted|dashdot). Empty defaults preserve current Plotly auto-styling.
const STYLE_DEFAULTS = { color: null, linestyle: "solid" };

function defaultMelt()         { return { ...MELT_DEFAULTS }; }
function defaultData()         { return { ...DATA_DEFAULTS }; }
function defaultBackground()   { return { ...BACKGROUND_DEFAULTS }; }
function defaultSimData()      { return { ...SIM_DATA_DEFAULTS }; }
function defaultSimBackground(){ return { ...SIM_BG_DEFAULTS }; }
function defaultStyle()        { return { ...STYLE_DEFAULTS }; }


// --- Plotly renderers ------------------------------------------------------

function renderRawSpectrum(spec) {
  const el = document.getElementById("plot-viewport");
  if (!el || typeof Plotly === "undefined") return;
  const data = [{
    x: spec.time,
    y: spec.counts.map(c => Math.max(c, 1)),
    type: "scattergl",
    mode: "lines",
    line: { width: 1, color: "#2563eb" },
    hovertemplate: "t = %{x:.0f} ps<br>counts = %{y}<extra></extra>",
  }];
  const layout = {
    autosize: true,
    margin: { l: 60, r: 20, t: 10, b: 40 },
    xaxis: { title: "t (ps)", zeroline: false },
    yaxis: { title: "counts", type: "log", zeroline: false },
    paper_bgcolor: "white", plot_bgcolor: "white", showlegend: false,
  };
  Plotly.react(el, data, layout, { displaylogo: false, responsive: true });
}

function renderPlotlyFigure(fig) {
  // Generic renderer: takes a {data, layout} dict from a Plotly builder endpoint.
  const el = document.getElementById("plot-viewport");
  if (!el || typeof Plotly === "undefined") return;
  if (!fig || !Array.isArray(fig.data) || !fig.layout) {
    throw new Error("The server returned an invalid plot figure.");
  }
  Plotly.react(el, fig.data, fig.layout, { displaylogo: false, responsive: true });
}

function renderTargetVsSimulated(result) {
  const el = document.getElementById("plot-viewport");
  if (!el || typeof Plotly === "undefined") return;
  const safeY = result.spectrum_y.map(c => Math.max(c, 1));
  const data = [
    { x: result.tau_grid, y: result.target_lt,
      type: "scatter", mode: "lines",
      line: { width: 1.6, color: "#16a34a" }, name: "target",
      xaxis: "x", yaxis: "y",
      hovertemplate: "τ = %{x:.0f} ps<br>p = %{y:.4f}<extra></extra>" },
    { x: result.spectrum_x, y: safeY,
      type: "scattergl", mode: "lines",
      line: { width: 1, color: "#2563eb" }, name: "simulated",
      xaxis: "x2", yaxis: "y2",
      hovertemplate: "t = %{x:.0f} ps<br>counts = %{y}<extra></extra>" },
  ];
  const layout = {
    autosize: true,
    margin: { l: 60, r: 20, t: 30, b: 40 },
    showlegend: false,
    grid: { rows: 1, columns: 2, pattern: "independent" },
    annotations: [
      { text: `<b>${result.name}</b> · target LT`, showarrow: false,
        xref: "paper", yref: "paper", x: 0.20, y: 1.04, xanchor: "center", font: { size: 11 } },
      { text: `simulated spectrum (peak ch ${result.peak_idx}, Σ=${result.total_counts.toLocaleString()})`,
        showarrow: false, xref: "paper", yref: "paper", x: 0.78, y: 1.04, xanchor: "center", font: { size: 11 } },
    ],
    xaxis:  { title: "τ (ps)", type: "log", zeroline: false, domain: [0, 0.45] },
    yaxis:  { title: "target prob.", zeroline: false },
    xaxis2: { title: "t (ps)", zeroline: false, domain: [0.55, 1] },
    yaxis2: { title: "counts", type: "log", zeroline: false },
    paper_bgcolor: "white", plot_bgcolor: "white",
  };
  Plotly.react(el, data, layout, { displaylogo: false, responsive: true });
}

function clearPlot() {
  const el = document.getElementById("plot-viewport");
  if (el && typeof Plotly !== "undefined") Plotly.purge(el);
}


// --- Helpers ---------------------------------------------------------------

function nextSampleName(existing) {
  // Default naming: SAMPLE-A, SAMPLE-B, …, SAMPLE-Z, SAMPLE-AA, …
  const taken = new Set(existing.map(s => s.name));
  let i = 0;
  while (true) {
    const letters = [];
    let n = i;
    do { letters.unshift(String.fromCharCode(65 + (n % 26))); n = Math.floor(n / 26) - 1; }
    while (n >= 0);
    const candidate = "SAMPLE-" + letters.join("");
    if (!taken.has(candidate)) return candidate;
    i++;
  }
}

function cloneDeep(obj) { return JSON.parse(JSON.stringify(obj)); }

// Locale-tolerant numeric parsers: accept "1e-5", "1.5", "1,5", trim
// whitespace. Used at form-submit time so the template can keep raw strings
// in the model and the user can type scientific notation freely.
function parseNum(v) {
  if (v == null || v === "") return null;
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  const s = String(v).trim().replace(",", ".");
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function parseInt10(v) {
  const n = parseNum(v);
  return n == null ? null : Math.trunc(n);
}


// --- Alpine component ------------------------------------------------------

document.addEventListener("alpine:init", () => {
  Alpine.data("pymeltApp", () => ({
    // --- UI mode ---
    dataSource: "experimental",
    // Two tab bars: top (data-side) and bottom (analysis-side).
    activeTopTab: "data",      // "data" | "resolution" | "background"
    activeBottomTab: "melt",   // "simulation" | "melt"
    activePlotKind: "raw",

    // --- Experimental: folder + per-file params ---
    folderPath: "",
    files: [],                  // each: { name, energy, resolution_key, cached, data, background, melt }
    selectedFileIdx: -1,
    loading: { files: false, spectrum: false, sim: false, run: false, export: false },

    // --- Batch run state ---
    currentJobId: null,
    lastResult: null,           // { tau, lt, lt_maxEnt, lt_taumeans, ..., param_hash, cached }
    lastSweep: null,            // { param_hashes, cached_count, ran_count, errored_count, axes_swept, ... }
    comparisonHashes: [],       // current checked-sample overlay, also used by export
    comparison: {
      mode: "current",         // "current" form values or a shared cached "variant"
      variants: [],
      variantId: "",
      varyingParameters: [],
      loading: false,
      scopeKey: "",
    },
    components: [],             // [{ tau, sigma, intensity, fwhm }, ...]
    annotatePeaks: false,       // §1 "Annotations default: off everywhere"

    // --- Sweep config (phase 5) ---
    // Batch mode sends the explicitly checked files through the existing
    // multi-file endpoint.  It can be combined with scalar/resolution sweeps.
    batchMode: { enabled: false },
    // When sweepMode.enabled, Run uses /api/batch/sweep (multi-file × multi-axis
    // Cartesian product). Per-axis: {mode: 'range'|'list', start, stop, n, values}.
    sweepMode: { enabled: false },
    // Phase 3: every MELT input is sweepable — Data + Background + MELT axes.
    // Swept Data/BG axes widen the cache key server-side (only when enabled).
    sweepAxes: {
      // MELT
      Ntau:            { enabled: false, mode: "range", start: "150", stop: "300", n: "3",  values: "" },
      cutoff:          { enabled: false, mode: "log",   start: "1e-7", stop: "1e-5", n: "3", values: "" },
      entweight_start: { enabled: false, mode: "log",   start: "1e-4", stop: "1e-5", n: "2", values: "" },
      entweight_end:   { enabled: false, mode: "log",   start: "1e-9", stop: "1e-7", n: "2", values: "" },
      cutoff_chi2:     { enabled: false, mode: "range", start: "1.4", stop: "1.5", n: "2",  values: "" },
      // Data
      binning:         { enabled: false, mode: "range", start: "7",   stop: "11",  n: "5",  values: "" },
      left_of_max:     { enabled: false, mode: "range", start: "1",   stop: "10",  n: "5",  values: "" },
      left_of_max_t0:  { enabled: false, mode: "range", start: "10",  stop: "100", n: "5",  values: "" },
      stop_data:       { enabled: false, mode: "range", start: "24002", stop: "28002", n: "5", values: "" },
      // Background
      start_bg:        { enabled: false, mode: "range", start: "24000", stop: "25500", n: "5", values: "" },
      stop_bg:         { enabled: false, mode: "range", start: "25500", stop: "27000", n: "5", values: "" },
    },
    sweepPreflightLast: null,   // { total, cached, pending, eta_seconds } from the last /api/batch/sweep response
    // Phase 5: resolution sweeping. One scalar (field of one Gaussian) of the
    // active preset is swept; the backend generates one ResolutionFunction per
    // value. Works in both modes (Deconvolute: pyMELT IRF; Simulate: sim IRF).
    resolutionSweep: { enabled: false, field: "FWHM", index: 0,
                       mode: "range", start: "150", stop: "250", n: "3", values: "" },
    paramsEffectChoice: { sample: "", parameter: "" },
    vsPropertyMap: "",          // textarea string: "sample: value\n..."

    // --- Resolution presets (phase 8) ---
    // Loaded once on init from /api/resolutions; mirrors src/pymelt_gui/
    // resolutions.json (or RESOLUTION_REGISTRY if no file yet). Edited locally;
    // "Save to disk" POSTs the whole dict back.
    resolutionPresets: {},            // { key: {n_gauss, FWHM:[...], intensity:[...], shift:[...]} }
    resolutionPresetsDirty: false,    // true while local edits haven't been saved
    showResolutionEditor: false,

    // --- Validation rules (phase 10) ---
    // Loaded once on init from /api/validation/rules. Mirrors the server-side
    // hard_validate_* checks so the user sees red borders + tooltips before
    // submit. The server re-validates on every submit as defense in depth.
    validationRules: { fields: {}, pairs: [] },

    // --- Tour + keyboard shortcuts (phase 11) ---
    // 3-step onboarding tour. Dismissed state persisted in localStorage
    // (`pymelt_tour_seen`), not the filesystem. Replayable from the ? menu.
    tour: {
      active: false,
      step: 0,
      rect: { top: 0, left: 0, width: 0, height: 0 },
      tipTop: 0, tipLeft: 0,
      steps: [
        { id: "tour-folder", side: "right",
          title: "Step 1 · Pick a folder",
          body: "Pick a folder to browse the data — the GUI will list every {sample}_{energy}.dat file. Type a path or click Browse… for the native picker." },
        { id: "tour-model", side: "right",
          title: "Step 2 · Tweak the parameters",
          body: "Each file has its own Data / Resolution / Background tabs (top) and per-sample parameters (bottom). Defaults from batch_params.py are pre-filled — first-time users can skip straight to Run." },
        { id: "tour-run", side: "bottom",
          title: "Step 3 · Hit Run (or just press R)",
          body: "Single file by default. For several files, check them on the left and enable Batch deconvolution. To vary parameters too, turn on Sweep mode in the MELT panel. Cached entries load instantly; Esc cancels a running job." },
        { id: "tour-plots", side: "bottom",
          title: "Step 4 · Choose a plot",
          body: "Pick a plot kind with these buttons — Raw spectrum, Lifetime distribution, Compare samples, and Fit diagnostics (Simulate mode shows Target vs simulated). Export ▾ saves PNG/PDF/CSV." },
      ],
    },
    shortcutsOpen: false,

    // --- Tabs (per-mode filtering via topTab/bottomTab keys) ---
    topTabs: [
      { key: "data",        label: "Data" },
      { key: "resolution",  label: "Resolution" },
      { key: "background",  label: "Background" },
      // { key: "source",   label: "Source" },  // TBD — apply_source_correction
    ],
    // Phase 1: mode-exclusive tabs/plots. simOnly → Simulate mode only,
    // expOnly → Deconvolute mode only, neither → both. Mirrors the two big
    // mode buttons in the header (Simulate ⇄ Deconvolute).
    bottomTabs: [
      { key: "simulation",  label: "Simulation", simOnly: true },
      { key: "melt",        label: "MELT", expOnly: true },
    ],
    plotKinds: [
      { key: "raw",            label: "Raw spectrum", expOnly: true },
      { key: "target_vs_sim",  label: "Target vs simulated", simOnly: true },
      { key: "distribution",   label: "Lifetime distribution", expOnly: true },
      { key: "decoupled",      label: "Compare samples", expOnly: true },
      { key: "fits",           label: "Fit diagnostics", expOnly: true },
    ],

    meltParams: [
      { key: "Ntau",            label: "Ntau",            mode: "scalar", placeholder: "250" },
      { key: "cutoff",          label: "cutoff",          mode: "scalar", placeholder: "1e-6" },
      { key: "entweight_start", label: "entweight_start", mode: "scalar", placeholder: "1e-4" },
      { key: "entweight_end",   label: "entweight_end",   mode: "scalar", placeholder: "1e-9" },
      { key: "cutoff_chi2",     label: "cutoff_chi2",     mode: "scalar", placeholder: "1.4" },
    ],
    // Phase 3: unified sweep/MELT catalog. `section` is the per-file sub-dict
    // the base value lives in (data / background / melt), so the panel can show
    // and edit the base value AND the sweep controls for every input in one
    // place — base params stay visible when sweep mode is on.
    sweepGroups: [
      { section: "data", label: "Data", params: [
        { key: "binning",        label: "binning" },
        { key: "left_of_max",    label: "left_of_max" },
        { key: "left_of_max_t0", label: "left_of_max_t0" },
        { key: "stop_data",      label: "stop_data" },
      ]},
      { section: "background", label: "Background", params: [
        { key: "start_bg", label: "start_bg" },
        { key: "stop_bg",  label: "stop_bg" },
      ]},
      { section: "melt", label: "MELT", params: [
        { key: "Ntau",            label: "Ntau" },
        { key: "cutoff",          label: "cutoff" },
        { key: "entweight_start", label: "entweight_start" },
        { key: "entweight_end",   label: "entweight_end" },
        { key: "cutoff_chi2",     label: "cutoff_chi2" },
      ]},
    ],
    // Phase 4: derived from the loaded folder by _rebuildEnergyFilter(); empty
    // until then (no hard-coded energy list).
    energies: [],

    // --- Simulator state ---
    sim: {
      globals: {
        // Truly global: same across all samples in a run.
        resolution_key: "RESOLUTION_10keV",
        output_dir: "Data/SimulatedSamples",
        energy_label: "10.00keV",
        // Tau grid used only for the target-LT visualization.
        tau_start: 50.0,
        tau_end: 6000.0,
        tau_n: 250,
      },
      // Each sample carries its own components + seed + data/bg/melt
      samples: [
        { name: "SAMPLE-A", seed: 1,
          components: [
            { mean: 125.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 380.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 1200.0, fwhm: 200.0, intensity: 0.70 },
          ],
          data: defaultSimData(),
          background: defaultSimBackground(),
          melt: defaultMelt(),
          style: defaultStyle(),
        },
        { name: "SAMPLE-B", seed: 2,
          components: [
            { mean: 125.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 380.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 1500.0, fwhm: 200.0, intensity: 0.70 },
          ],
          data: defaultSimData(),
          background: defaultSimBackground(),
          melt: defaultMelt(),
          style: defaultStyle(),
        },
        { name: "SAMPLE-C", seed: 3,
          components: [
            { mean: 125.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 380.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 2000.0, fwhm: 200.0, intensity: 0.70 },
          ],
          data: defaultSimData(),
          background: defaultSimBackground(),
          melt: defaultMelt(),
          style: defaultStyle(),
        },
        { name: "SAMPLE-D", seed: 4,
          components: [
            { mean: 125.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 380.0, fwhm: 5.0, intensity: 0.15 },
            { mean: 2500.0, fwhm: 200.0, intensity: 0.70 },
          ],
          data: defaultSimData(),
          background: defaultSimBackground(),
          melt: defaultMelt(),
          style: defaultStyle(),
        },
      ],
      selectedIdx: 0,
      results: [],
      selectedResult: null,
    },

    // --- Computed: which item is being edited (mode-aware) ---
    get selectedSample() {
      const i = this.sim.selectedIdx;
      if (i < 0 || i >= this.sim.samples.length) return null;
      return this.sim.samples[i];
    },
    get selectedFile() {
      const i = this.selectedFileIdx;
      if (i < 0 || i >= this.files.length) return null;
      return this.files[i];
    },
    // Unified per-sample target for the tabbed editor — falls through to
    // selectedSample in simulator mode, selectedFile in experimental mode.
    get selectedItem() {
      return this.dataSource === "simulator" ? this.selectedSample : this.selectedFile;
    },
    get selectedItemName() {
      const it = this.selectedItem;
      return it ? it.name : null;
    },
    get comparisonSelectedCount() {
      return this._energyFilteredFiles().filter(f => f.selectedForGroup).length;
    },
    get comparisonCompleteVariants() {
      return this.comparison.variants.filter(v => v.complete && !(v.ambiguous_samples || []).length);
    },
    get selectedComparisonVariant() {
      return this.comparisonCompleteVariants.find(v => v.id === this.comparison.variantId) || null;
    },
    get comparisonIncompleteVariantCount() {
      return this.comparison.variants.length - this.comparisonCompleteVariants.length;
    },

    // --- Status bar ---
    status: {
      kind: "idle",
      message: "Ready. Paste a folder path or click Browse.",
      detail: "",
      percent: 0,
    },

    // --- Toast ---
    toast: { show: false, message: "", actionLabel: "", _action: null },

    _setStatus(kind, message, detail = "") {
      this.status = { kind, message, detail, percent: 0 };
    },
    _showToast(message, actionLabel = "", actionFn = null) {
      this.toast = { show: true, message, actionLabel, _action: actionFn };
    },
    runToastAction() {
      const fn = this.toast._action;
      this.toast.show = false;
      if (fn) fn.call(this);
    },
    dismissToast() { this.toast.show = false; },

    // --- Init ---
    init() {
      // URL param hook so collaborators can share pre-set links
      // (?mode=simulator|experimental).
      const params = new URLSearchParams(window.location.search);
      const m = params.get("mode");
      if (m === "simulator" || m === "experimental") {
        this.dataSource = m;
        this.activeBottomTab = (m === "simulator") ? "simulation" : "melt";
      }
      this.$watch("dataSource", (next) => {
        if (next === "simulator") {
          this.activeBottomTab = "simulation";
          this.selectedFileIdx = -1;
          // Avoid leaving the active kind on a deconvolute-only plot (its button
          // is filtered out in Simulate mode).
          this.activePlotKind = this.sim.results.length > 0 ? "target_vs_sim" : "raw";
        } else {
          this.activeBottomTab = "melt";
          this.sim.selectedResult = null;
          this.activePlotKind = "raw";
        }
        clearPlot();
      });
      // Phase 4: strongly couple the simulator's energy label to the chosen
      // resolution preset so the output filename ({name}_{energy}) can't drift
      // from the IRF used to generate it.
      this.sim.globals.energy_label = this._energyLabelFromResolution(this.sim.globals.resolution_key);
      this.$watch("sim.globals.resolution_key", (key) => {
        this.sim.globals.energy_label = this._energyLabelFromResolution(key);
      });
      // Phase 8: load resolution presets from disk (or registry seed). Fire-
      // and-forget — the Resolution tab uses an empty dict until this returns.
      this.loadResolutionPresets();
      // Phase 10: load validation rules so fieldError() can flag bad values.
      this.loadValidationRules();
      // Phase 11: global key listener (R/S/Esc/?) + resize → re-layout tour.
      this._keyHandler = (e) => this._handleKey(e);
      window.addEventListener("keydown", this._keyHandler);
      this._resizeHandler = () => { if (this.tour.active) this._layoutTour(); };
      window.addEventListener("resize", this._resizeHandler);
      // First-launch tour: only auto-show on browsers that haven't dismissed
      // it yet. Settle one frame so the targets have a stable bbox.
      try {
        if (!localStorage.getItem("pymelt_tour_seen")) {
          setTimeout(() => this.startTour(), 250);
        }
      } catch (e) { /* localStorage unavailable — silently skip */ }
    },

    // === Experimental: folder picker + file selection =======================

    async onPickFolder() {
      try {
        this._setStatus("busy", "Opening folder picker…");
        const data = await fetchJSON("/api/files/browse", { method: "POST", body: "{}" });
        if (data.folder) {
          this.folderPath = data.folder;
          this._setStatus("idle", `Picked: ${data.folder}`);
          await this.loadFolder();
        } else {
          this._setStatus("idle", "Folder pick cancelled.");
        }
      } catch (e) {
        this._setStatus("error", `Browse failed: ${e.message}`);
      }
    },

    async loadFolder() {
      if (!this.folderPath || this.loading.files) return;
      this.loading.files = true;
      this._setStatus("busy", "Finding .dat files…");
      try {
        const data = await fetchJSON("/api/files", {
          method: "POST",
          body: JSON.stringify({ folder: this.folderPath }),
        });
        this.folderPath = data.folder;
        // Attach per-file data + background defaults so editing them in the
        // middle column only affects the selected file.
        this.files = (data.files || []).map(f => ({
          ...f,
          data: defaultData(),
          background: defaultBackground(),
          melt: defaultMelt(),
          style: defaultStyle(),  // phase 9 prep: populated by per-sample styling later
          selectedForGroup: false,
        }));
        this.selectedFileIdx = -1;
        this.comparisonHashes = [];
        this.comparison.variants = [];
        this.comparison.variantId = "";
        this.comparison.varyingParameters = [];
        this.comparison.scopeKey = "";
        // Phase 4: rebuild the energy filter from the energies actually present
        // in this folder (no hard-coded 4/10/12/16 list).
        this._rebuildEnergyFilter();
        clearPlot();
        const n = this.files.length;
        const nCached = this.files.filter(f => f.cached).length;
        this._setStatus("idle",
          n === 0 ? "No .dat files found in this folder."
                  : `Loaded ${n} sample(s) (${nCached} cached).`);
      } catch (e) {
        this._setStatus("error", `Load failed: ${e.message}`);
      } finally {
        this.loading.files = false;
      }
    },

    async selectFile(idx) {
      this.selectedFileIdx = idx;
      const f = this.files[idx];
      this.activePlotKind = "raw";
      this.activeTopTab = "data";
      this.loading.spectrum = true;
      this._setStatus("busy", `Loading spectrum for ${f.name}…`);
      try {
        const url = `/api/spectrum?folder=${encodeURIComponent(this.folderPath)}`
                  + `&file=${encodeURIComponent(f.name)}`;
        const spec = await fetchJSON(url);
        renderRawSpectrum(spec);
        this._setStatus("idle", `Showing ${f.name} (${spec.channels.length} channels).`);
      } catch (e) {
        this._setStatus("error", `Spectrum load failed: ${e.message}`);
      } finally {
        this.loading.spectrum = false;
      }
    },

    setGroupSelection(selected) {
      const eligible = new Set(this._energyFilteredFiles());
      for (const f of this.files) {
        if (eligible.has(f)) f.selectedForGroup = Boolean(selected);
      }
      this.onGroupSelectionChanged();
    },

    onGroupSelectionChanged() {
      this.comparisonHashes = [];
      this.comparison.variants = [];
      this.comparison.variantId = "";
      this.comparison.varyingParameters = [];
      this.comparison.scopeKey = "";
      if (this.activePlotKind === "decoupled") this.setPlotKind("decoupled");
    },

    // === Simulator: sample CRUD =============================================

    simAddSample() {
      const name = nextSampleName(this.sim.samples);
      const lastSeed = this.sim.samples.length > 0
        ? this.sim.samples[this.sim.samples.length - 1].seed
        : 0;
      // Clone the last sample's component shape; data/bg/melt seeded from defaults.
      const components = this.sim.samples.length > 0
        ? cloneDeep(this.sim.samples[this.sim.samples.length - 1].components)
        : cloneDeep(COMPONENT_TEMPLATES);
      this.sim.samples.push({
        name, seed: lastSeed + 1, components,
        data: defaultSimData(),
        background: defaultBackground(),
        melt: defaultMelt(),
      });
      this.sim.selectedIdx = this.sim.samples.length - 1;
    },
    simRemoveSample(idx) {
      this.sim.samples.splice(idx, 1);
      if (this.sim.selectedIdx >= this.sim.samples.length) {
        this.sim.selectedIdx = this.sim.samples.length - 1;
      }
    },
    simSelectSample(idx) {
      this.sim.selectedIdx = idx;
      this.activeBottomTab = "simulation";
    },
    simAddComponent() {
      if (!this.selectedSample) return;
      this.selectedSample.components.push({ mean: 1000, fwhm: 50, intensity: 0.10 });
    },
    simRemoveComponent(idx) {
      if (!this.selectedSample || this.selectedSample.components.length <= 1) return;
      this.selectedSample.components.splice(idx, 1);
    },
    simLongTauLabel(s) {
      if (!s || !s.components || s.components.length === 0) return "—";
      const last = s.components[s.components.length - 1];
      return `${parseFloat(last.mean).toFixed(0)} ps`;
    },

    _energyLabelFromResolution(key) {
      // "RESOLUTION_10keV" -> "10keV". The simulator filename energy must match
      // the resolution that generated the spectrum (phase 4 coupling).
      return String(key || "").replace(/^RESOLUTION_/, "") || "energy";
    },

    // === Simulator: run + save ===============================================

    _simPayload() {
      const g = this.sim.globals;
      return {
        common: {
          ...g,
          tau_start: parseNum(g.tau_start),
          tau_end: parseNum(g.tau_end),
          tau_n: parseInt10(g.tau_n),
          resolution_sweep: this._resolutionSweepPayload(),
        },
        samples: this.sim.samples.map(s => ({
          name: String(s.name),
          seed: parseInt10(s.seed),
          components: s.components.map(c => ({
            mean: parseNum(c.mean),
            fwhm: parseNum(c.fwhm),
            intensity: parseNum(c.intensity),
          })),
          data: {
            psperchannel: parseNum(s.data.psperchannel),
            data_end: parseInt10(s.data.data_end),
            counts: parseInt10(s.data.counts),
            sim_smoothness: parseInt10(s.data.sim_smoothness),
          },
          background: {
            const_background: parseNum(s.background.const_background),
          },
        })),
      };
    },

    async runSimulation() {
      if (this.loading.sim || this.sim.samples.length === 0) return;
      this.loading.sim = true;
      this._setStatus("busy", `Simulating ${this.sim.samples.length} sample(s)…`);
      try {
        const data = await fetchJSON("/api/simulate/run", {
          method: "POST",
          body: JSON.stringify(this._simPayload()),
        });
        this.sim.results = data.results || [];
        this.sim.selectedResult = null;
        clearPlot();
        this.activePlotKind = "target_vs_sim";
        this._setStatus("idle", `Simulated ${this.sim.results.length} sample(s). Click one to preview.`);
        if (this.sim.results.length > 0) this.selectSimResult(this.sim.results[0]);
      } catch (e) {
        this._setStatus("error", `Simulation failed: ${e.message}`);
      } finally {
        this.loading.sim = false;
      }
    },

    async saveSimulation() {
      if (this.loading.sim || this.sim.results.length === 0) return;
      this.loading.sim = true;
      this._setStatus("busy", "Writing .dat files…");
      try {
        const data = await fetchJSON("/api/simulate/save", {
          method: "POST",
          body: JSON.stringify(this._simPayload()),
        });
        const n = data.count;
        const dir = data.dir;
        this._setStatus("idle", `Wrote ${n} file(s) to ${dir}.`);
        this._showToast(
          `Wrote ${n} file${n === 1 ? "" : "s"} to ${dir}. Switch to batch?`,
          "Switch to batch",
          function () {
            this.dataSource = "experimental";
            this.folderPath = dir;
            this.loadFolder();
          },
        );
      } catch (e) {
        this._setStatus("error", `Save failed: ${e.message}`);
      } finally {
        this.loading.sim = false;
      }
    },

    selectSimResult(r) {
      this.sim.selectedResult = r;
      this.activePlotKind = "target_vs_sim";
      renderTargetVsSimulated(r);
      this._setStatus("idle", `Showing ${r.name} (long τ = ${r.long_tau.toFixed(0)} ps, seed ${r.seed}).`);
    },

    // === Plot kind switching ================================================

    async setPlotKind(key) {
      this.activePlotKind = key;
      if (key === "raw") {
        if (!this.selectedFile) {
          clearPlot();
          this._setStatus("idle", "Select a file on the left to preview its raw spectrum.");
          return;
        }
        const f = this.selectedFile;
        const url = `/api/spectrum?folder=${encodeURIComponent(this.folderPath)}`
                  + `&file=${encodeURIComponent(f.name)}`;
        try {
          const spec = await fetchJSON(url);
          renderRawSpectrum(spec);
        } catch (e) {
          this._setStatus("error", `Spectrum reload failed: ${e.message}`);
        }
        return;
      }
      if (key === "target_vs_sim") {
        if (!this.sim.selectedResult) {
          clearPlot();
          this._setStatus("idle", "Run the simulator and click a result to compare target vs simulated.");
          return;
        }
        renderTargetVsSimulated(this.sim.selectedResult);
        return;
      }
      // Single-entry kinds: a single run's result, or — after a sweep — its
      // first entry (lastResult is null when the last swept combo was cached).
      if (key === "distribution") {
        const hash = await this._resolveSingleHash();
        if (!hash) {
          clearPlot();
          this._setStatus("idle", "Run a deconvolution (or a sweep) first to see the lifetime distribution.");
          return;
        }
        try {
          const resp = await fetchJSON("/api/plot/distribution", {
            method: "POST",
            body: JSON.stringify({
              param_hash: hash,
              draw_fits: true,
              annotate_peaks: this.annotatePeaks,
              styles: this._stylesMap(),
            }),
          });
          renderPlotlyFigure(resp.figure);
          this.components = (resp.components || []).map(c => ({
            tau: c.tau_mean, sigma: c.sigma,
            intensity: c.intensity, fwhm: c.fwhm,
            error: null,
          }));
          // A MaxEnt-failed entry renders a blank curve — say so instead of
          // leaving the viewport looking silently empty.
          const ltY = ((resp.figure.data || [])[0] || {}).y || [];
          if (!ltY.some(v => Number.isFinite(v) && v > 0)) {
            this._setStatus("warn",
              "This run's MaxEnt did not converge — no lifetime distribution to display (the ⚠ MaxEnt chip flags such files).");
          }
        } catch (e) {
          this._setStatus("error", `Plot failed: ${e.message}`);
        }
        return;
      }
      if (key === "fits") {
        const hash = await this._resolveSingleHash();
        if (!hash) {
          clearPlot();
          this._setStatus("idle", "Run a deconvolution (or a sweep) first to see fit diagnostics.");
          return;
        }
        try {
          const resp = await fetchJSON("/api/plot/fits", {
            method: "POST",
            body: JSON.stringify({ param_hash: hash }),
          });
          renderPlotlyFigure(resp.figure);
        } catch (e) {
          this._setStatus("error", `Plot failed: ${e.message}`);
        }
        return;
      }
      // Compare the explicitly checked files at their current parameter
      // values.  Cache probes keep the overlay independent of whichever run
      // happened most recently.
      if (key === "decoupled") {
        const selected = this._comparisonFiles();
        this.comparisonHashes = [];
        if (selected.length < 2) {
          clearPlot();
          this._setStatus("idle", "Check at least two samples on the left to compare them.");
          return;
        }
        try {
          await this._loadComparisonVariants(selected);
          if (this.comparison.mode === "variant" && !this.selectedComparisonVariant) {
            clearPlot();
            this._setStatus("warn",
              "No parameter variant is cached for every checked sample. Choose Current form values or run a matching batch sweep.");
            return;
          }
          this._setStatus("busy", this.comparison.mode === "variant"
            ? `Loading ${this.selectedComparisonVariant.label}…`
            : "Finding cached results for the selected samples…");
          const resolved = await this._resolveComparisonHashes(selected);
          if (resolved.hashes.length < 2) {
            this.comparisonHashes = [];
            clearPlot();
            const missing = resolved.missing.length;
            this._setStatus("warn",
              `${resolved.hashes.length} selected sample${resolved.hashes.length === 1 ? " has" : "s have"} cached results; `
              + `${missing} still need${missing === 1 ? "s" : ""} deconvolution. Enable Batch deconvolution and click Run.`);
            return;
          }
          const resp = await fetchJSON("/api/plot/decoupled", {
            method: "POST",
            body: JSON.stringify({
              param_hashes: resolved.hashes,
              labels: resolved.labels,
              styles: this._stylesMap(),
            }),
          });
          renderPlotlyFigure(resp.figure);
          this.comparisonHashes = [...resolved.hashes];
          const skipped = resolved.missing.length;
          const failed = resolved.failed || [];
          this._setStatus(skipped || failed.length ? "warn" : "idle",
            `Comparing ${resolved.hashes.length} sample${resolved.hashes.length === 1 ? "" : "s"}`
            + (skipped ? ` (${skipped} selected sample${skipped === 1 ? " has" : "s have"} no cached result).` : ".")
            + (failed.length ? ` MaxEnt failed for: ${failed.join(", ")}.` : ""));
        } catch (e) {
          this._setStatus("error", `Plot failed: ${e.message}`);
        }
        return;
      }
      // Parameter effect genuinely needs a sweep (it colours by a swept axis).
      if (key === "paramsEffect") {
        const hashes = this._exportHashes();
        if (hashes.length === 0) {
          clearPlot();
          this._setStatus("idle", "Run a sweep first, then pick a sample + parameter in the options below.");
          return;
        }
        if (!this.paramsEffectChoice.sample || !this.paramsEffectChoice.parameter) {
          clearPlot();
          this._setStatus("idle", "Pick a sample and a swept parameter in the options below.");
          return;
        }
        try {
          const resp = await fetchJSON("/api/plot/params_effect", {
            method: "POST",
            body: JSON.stringify({
              param_hashes: hashes,
              sample: this.paramsEffectChoice.sample,
              parameter: this.paramsEffectChoice.parameter,
            }),
          });
          renderPlotlyFigure(resp.figure);
        } catch (e) {
          this._setStatus("error", `Plot failed: ${e.message}`);
        }
        return;
      }
      if (key === "vsProperty") {
        const hashes = this._exportHashes();
        const sampleProperty = this._parseVsPropertyMap();
        if (hashes.length === 0) {
          clearPlot();
          this._setStatus("idle", "Run a deconvolution or sweep first, then enter sample:value pairs below.");
          return;
        }
        if (Object.keys(sampleProperty).length === 0) {
          clearPlot();
          this._setStatus("idle", "Enter sample:value pairs in the options below to plot vs property.");
          return;
        }
        try {
          const resp = await fetchJSON("/api/plot/vs_property", {
            method: "POST",
            body: JSON.stringify({
              param_hashes: hashes,
              sample_property: sampleProperty,
              x_label: "Property",
              styles: this._stylesMap(),
            }),
          });
          renderPlotlyFigure(resp.figure);
        } catch (e) {
          this._setStatus("error", `Plot failed: ${e.message}`);
        }
        return;
      }
      clearPlot();
      this._setStatus("idle", `Unknown plot kind "${key}".`);
    },

    _parseVsPropertyMap() {
      // Parse "sample: value" lines into a {sample: number} map.
      const out = {};
      for (const line of String(this.vsPropertyMap || "").split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const m = trimmed.match(/^([^:=,\s]+)\s*[:=]\s*(.+)$/);
        if (!m) continue;
        const v = parseNum(m[2]);
        if (v == null) continue;
        out[m[1]] = v;
      }
      return out;
    },

    // === Validation (phase 10) ==============================================

    async loadValidationRules() {
      try {
        const data = await fetchJSON("/api/validation/rules");
        this.validationRules = {
          fields: data.fields || {},
          pairs: data.pairs || [],
        };
      } catch (e) {
        // Non-fatal: client-side validator silently no-ops; the server
        // still runs hard_validate_* on submit and will return 400 if
        // something's wrong.
        console.warn("[pymelt_gui] could not load validation rules:", e.message);
      }
    },

    fieldError(key, value) {
      // Returns a string error message, or null if the field is fine.
      // Lenient: empty/null values pass (user might be mid-typing); only
      // populated values get checked. The required-ness is enforced on submit.
      const rule = this.validationRules.fields[key];
      if (!rule) return null;
      if (value == null || value === "") return null;
      const num = parseNum(value);
      if (num == null) return `${key}: must be a number`;
      if (rule.dtype === "int") {
        if (!Number.isInteger(num)) return `${key}: must be an integer`;
      }
      if (rule.positive && num <= 0) return `${key}: must be > 0`;
      if (rule.non_negative && num < 0) return `${key}: must be >= 0`;
      // Soft bounds (yellow warn, not error)
      return null;
    },

    fieldWarning(key, value) {
      // Soft out-of-typical-range hint. Returns string or null.
      const rule = this.validationRules.fields[key];
      if (!rule || value == null || value === "") return null;
      const num = parseNum(value);
      if (num == null) return null;
      if (rule.min != null && num < rule.min) {
        return `${key}: below typical range (>= ${rule.min})`;
      }
      if (rule.max != null && num > rule.max) {
        return `${key}: above typical range (<= ${rule.max})`;
      }
      return null;
    },

    fieldStateClass(key, value) {
      // Class to apply to an input: red border on hard error, yellow on warn.
      if (this.fieldError(key, value)) return "border-err ring-1 ring-err";
      if (this.fieldWarning(key, value)) return "border-warn";
      return "border-slate-300";
    },

    fieldTooltip(key, value) {
      return this.fieldError(key, value) || this.fieldWarning(key, value) || "";
    },

    payloadErrors(file) {
      // Aggregated error list for a per-file payload (data/background/melt).
      // Used by the Run-disabled check and the toast preview.
      const errs = [];
      const flat = {};
      for (const sec of ["data", "background", "melt"]) {
        for (const [k, v] of Object.entries(file?.[sec] || {})) {
          const e = this.fieldError(k, v);
          if (e) errs.push(`${sec}.${e}`);
          flat[k] = v;
        }
      }
      // Pair rules across the flattened sections.
      for (const pair of this.validationRules.pairs) {
        const [a, b] = pair.keys;
        if (flat[a] == null || flat[a] === "" || flat[b] == null || flat[b] === "") continue;
        const av = parseNum(flat[a]);
        const bv = parseNum(flat[b]);
        if (av == null || bv == null) continue;
        if (pair.rule === "lt" && !(av < bv)) errs.push(pair.message);
      }
      return errs;
    },

    get selectedFileHasErrors() {
      // For the Run button disabled state on the single-shot path.
      const f = this.selectedFile;
      return f ? this.payloadErrors(f).length > 0 : false;
    },

    // === Tour + shortcuts (phase 11) ========================================

    _layoutTour() {
      // Position the spotlight rect over the current step's target element
      // and place the tooltip on the requested side, falling back to fit on-
      // screen if the preferred side overflows. Re-run on resize and on each
      // step change.
      const step = this.tour.steps[this.tour.step];
      if (!step) return;
      const el = document.getElementById(step.id);
      if (!el) return;
      const r = el.getBoundingClientRect();
      this.tour.rect = { top: r.top, left: r.left, width: r.width, height: r.height };
      const TIP_W = 288, GAP = 14;
      const TIP_H_ESTIMATE = 180;
      let top, left;
      if (step.side === "right") {
        top = r.top;
        left = r.right + GAP;
        if (left + TIP_W > window.innerWidth - 8) left = r.left - TIP_W - GAP;
        if (left < 8) left = Math.min(window.innerWidth - TIP_W - 8, r.left);
      } else { // bottom
        top = r.bottom + GAP;
        left = r.left;
        if (top + TIP_H_ESTIMATE > window.innerHeight - 8) top = r.top - TIP_H_ESTIMATE - GAP;
      }
      this.tour.tipTop = Math.max(8, top);
      this.tour.tipLeft = Math.max(8, Math.min(left, window.innerWidth - TIP_W - 8));
    },

    startTour() {
      this.tour.active = true;
      this.tour.step = 0;
      this.shortcutsOpen = false;
      this.$nextTick(() => this._layoutTour());
    },

    nextTour() {
      if (this.tour.step >= this.tour.steps.length - 1) {
        this.finishTour();
        return;
      }
      this.tour.step += 1;
      this.$nextTick(() => this._layoutTour());
    },

    prevTour() {
      if (this.tour.step > 0) {
        this.tour.step -= 1;
        this.$nextTick(() => this._layoutTour());
      }
    },

    skipTour() {
      this.tour.active = false;
      try { localStorage.setItem("pymelt_tour_seen", "1"); } catch (e) {}
    },

    finishTour() {
      this.tour.active = false;
      try { localStorage.setItem("pymelt_tour_seen", "1"); } catch (e) {}
    },

    _handleKey(e) {
      const tag = (e.target && e.target.tagName || "").toUpperCase();
      const isTyping = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT"
                       || (e.target && e.target.isContentEditable);

      // Tour takes priority: arrows/Enter advance, Esc dismisses.
      if (this.tour.active) {
        if (e.key === "Escape")       { this.skipTour(); e.preventDefault(); }
        else if (e.key === "ArrowRight" || e.key === "Enter") { this.nextTour(); e.preventDefault(); }
        else if (e.key === "ArrowLeft") { this.prevTour(); e.preventDefault(); }
        return;
      }

      // Esc closes the settings modal / cheatsheet, or cancels a running job;
      // allowed even while typing since users won't normally hit Esc in a form.
      if (e.key === "Escape") {
        if (this.settings.open) { this.settings.open = false; e.preventDefault(); return; }
        if (this.loading.run) { this.cancelBatch(); e.preventDefault(); return; }
        if (this.shortcutsOpen) { this.shortcutsOpen = false; e.preventDefault(); return; }
      }

      // R / ? — suppressed while user is typing (so binning="3" doesn't fire R).
      // Phase 1: R is the single Run shortcut for both modes (S folded in).
      if (isTyping) return;

      if (e.key === "r" || e.key === "R") {
        if (this.runDisabled) return;
        this.run();
        e.preventDefault();
      } else if (e.key === "?") {
        this.shortcutsOpen = !this.shortcutsOpen;
        e.preventDefault();
      }
    },

    // === Per-sample styling (phase 9) =======================================

    // Palette mirrors the matplotlib export dispatcher so the in-browser
    // swatches match the eventual PNG/PDF.
    stylePalette: ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                   "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"],
    linestyleOptions: ["solid", "dashed", "dotted", "dashdot"],
    stylingFor: -1,    // index in files[] / sim.samples[] of the chip whose popover is open
    stylingMode: null, // "files" | "sim"

    _sampleNameFromFile(name) {
      // Mirrors data_import.sample_from_filename for raw and prepared spectra.
      const basename = String(name || "").split(/[\\/]/).pop();
      const stem = basename.replace(/\.dat$/i, "");
      const energy = /(?:^|_)(\d+(?:\.\d+)?)kev(?=_|$)/i.exec(stem);
      if (!energy) return stem.split("_")[0];
      const sample = stem.slice(0, energy.index).replace(/^\d+_/, "");
      return sample || stem;
    },

    _stylesMap() {
      // Build {sample_name: {color, linestyle}} from the active mode. Only
      // entries with a non-null color or non-default linestyle are included
      // so the backend's _style_for() check is cheap.
      const out = {};
      const apply = (samp, style) => {
        if (!style) return;
        const norm = {};
        if (style.color) norm.color = style.color;
        if (style.linestyle && style.linestyle !== "solid") norm.linestyle = style.linestyle;
        if (Object.keys(norm).length) out[samp] = norm;
      };
      if (this.dataSource === "experimental") {
        for (const f of this.files) apply(this._sampleNameFromFile(f.name), f.style);
      } else {
        for (const s of this.sim.samples) apply(s.name, s.style);
      }
      return out;
    },

    openStyling(mode, idx) {
      this.stylingMode = mode;
      this.stylingFor = idx;
    },
    closeStyling() {
      this.stylingMode = null;
      this.stylingFor = -1;
    },
    _stylingTarget() {
      if (this.stylingFor < 0) return null;
      const list = this.stylingMode === "sim" ? this.sim.samples : this.files;
      return list[this.stylingFor] || null;
    },
    setStyleColor(color) {
      const t = this._stylingTarget();
      if (!t) return;
      if (!t.style) t.style = defaultStyle();
      t.style.color = color || null;  // null = auto
    },
    setStyleLinestyle(ls) {
      const t = this._stylingTarget();
      if (!t) return;
      if (!t.style) t.style = defaultStyle();
      t.style.linestyle = ls || "solid";
    },
    clearStyle() {
      const t = this._stylingTarget();
      if (!t) return;
      t.style = defaultStyle();
    },

    // === Resolution presets (phase 8) =======================================

    get resolutionPresetKeys() {
      return Object.keys(this.resolutionPresets).sort();
    },

    async loadResolutionPresets() {
      try {
        const data = await fetchJSON("/api/resolutions");
        this.resolutionPresets = data.presets || {};
        this.resolutionPresetsDirty = false;
      } catch (e) {
        this._setStatus("error", `Failed to load resolutions: ${e.message}`);
      }
    },

    async saveResolutionPresets() {
      try {
        const resp = await fetchJSON("/api/resolutions", {
          method: "POST",
          body: JSON.stringify({ presets: this.resolutionPresets }),
        });
        this.resolutionPresets = resp.presets || this.resolutionPresets;
        this.resolutionPresetsDirty = false;
        this._showToast("Saved resolutions.json");
      } catch (e) {
        this._setStatus("error", `Save failed: ${e.message}`);
      }
    },

    async resetResolutionPresets() {
      if (!confirm("Reset all presets to batch_params.RESOLUTION_REGISTRY defaults? This overwrites resolutions.json.")) {
        return;
      }
      try {
        const resp = await fetchJSON("/api/resolutions/reset", { method: "POST" });
        this.resolutionPresets = resp.presets || {};
        this.resolutionPresetsDirty = false;
        this._showToast("Reset to RESOLUTION_REGISTRY defaults");
      } catch (e) {
        this._setStatus("error", `Reset failed: ${e.message}`);
      }
    },

    addResolutionPreset() {
      // Find an unused key like "RESOLUTION_new", "RESOLUTION_new_2", …
      let i = 0;
      let key = "RESOLUTION_new";
      while (this.resolutionPresets[key]) {
        i++;
        key = `RESOLUTION_new_${i}`;
      }
      this.resolutionPresets[key] = {
        n_gauss: 1,
        FWHM: [200.0],
        intensity: [1.0],
        shift: [0.0],
      };
      this.resolutionPresetsDirty = true;
    },

    deleteResolutionPreset(key) {
      if (!(key in this.resolutionPresets)) return;
      if (Object.keys(this.resolutionPresets).length <= 1) {
        this._setStatus("error", "Can't delete the last preset.");
        return;
      }
      delete this.resolutionPresets[key];
      this.resolutionPresetsDirty = true;
    },

    renameResolutionPreset(oldKey, newKey) {
      newKey = (newKey || "").trim();
      if (!newKey || newKey === oldKey) return;
      if (this.resolutionPresets[newKey]) {
        this._setStatus("error", `Preset '${newKey}' already exists.`);
        return;
      }
      this.resolutionPresets[newKey] = this.resolutionPresets[oldKey];
      delete this.resolutionPresets[oldKey];
      // Patch any file/sample that referred to the old key so the UI stays
      // consistent until the user picks a new preset.
      for (const f of this.files) {
        if (f.resolution_key === oldKey) f.resolution_key = newKey;
      }
      if (this.sim?.globals?.resolution_key === oldKey) {
        this.sim.globals.resolution_key = newKey;
      }
      this.resolutionPresetsDirty = true;
    },

    setPresetNGauss(key, n) {
      const preset = this.resolutionPresets[key];
      if (!preset) return;
      const parsed = parseInt10(n);
      const target = parsed && parsed >= 1 ? parsed : 1;
      const grow = (arr, fill) => {
        const out = arr.slice(0, target);
        while (out.length < target) out.push(fill);
        return out;
      };
      preset.n_gauss = target;
      preset.FWHM = grow(preset.FWHM, 200.0);
      preset.intensity = grow(preset.intensity, 0.0);
      preset.shift = grow(preset.shift, 0.0);
      this.resolutionPresetsDirty = true;
    },

    // === Session save / load / reset (phase 8) ==============================

    _sessionSnapshot() {
      // Subset of state worth persisting: form/UI choices, not run results.
      return {
        version: 1,
        dataSource: this.dataSource,
        activeTopTab: this.activeTopTab,
        activeBottomTab: this.activeBottomTab,
        activePlotKind: this.activePlotKind,
        folderPath: this.folderPath,
        files: cloneDeep(this.files),
        selectedFileIdx: this.selectedFileIdx,
        annotatePeaks: this.annotatePeaks,
        comparison: {
          mode: this.comparison.mode,
          variantId: this.comparison.variantId,
        },
        batchMode: cloneDeep(this.batchMode),
        sweepMode: cloneDeep(this.sweepMode),
        sweepAxes: cloneDeep(this.sweepAxes),
        resolutionSweep: cloneDeep(this.resolutionSweep),
        paramsEffectChoice: cloneDeep(this.paramsEffectChoice),
        vsPropertyMap: this.vsPropertyMap,
        energies: cloneDeep(this.energies),
        sim: {
          globals: cloneDeep(this.sim.globals),
          samples: cloneDeep(this.sim.samples),
          selectedIdx: this.sim.selectedIdx,
        },
      };
    },

    saveSession() {
      const blob = JSON.stringify(this._sessionSnapshot(), null, 2);
      const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      triggerDownload(new Blob([blob], { type: "application/json" }),
                      `pymelt_session_${ts}.json`);
      this._setStatus("idle", "Session saved.");
    },

    async loadSession() {
      const input = document.createElement("input");
      input.type = "file";
      input.accept = "application/json,.json";
      input.onchange = async () => {
        const file = input.files && input.files[0];
        if (!file) return;
        try {
          const text = await file.text();
          const parsed = JSON.parse(text);
          // Server-side validate to drop unknown keys + type-check basics
          const valid = await fetchJSON("/api/config/validate", {
            method: "POST",
            body: JSON.stringify(parsed),
          });
          this._applySession(valid);
          this._setStatus("idle", `Loaded session from ${file.name}.`);
        } catch (e) {
          this._setStatus("error", `Load failed: ${e.message}`);
        }
      };
      input.click();
    },

    _applySession(s) {
      // Idempotent — only assign keys present in the validated blob, fall
      // through to current values otherwise. Files/samples get their style
      // slot back-filled so older saves stay compatible (phase 9 prep).
      const _bf = (item) => ({ style: defaultStyle(), selectedForGroup: false, ...item });
      if (s.dataSource) this.dataSource = s.dataSource;
      if (s.activeTopTab) this.activeTopTab = s.activeTopTab;
      if (s.activeBottomTab) this.activeBottomTab = s.activeBottomTab;
      if (s.activePlotKind) this.activePlotKind = s.activePlotKind;
      if (typeof s.folderPath === "string") this.folderPath = s.folderPath;
      if (Array.isArray(s.files)) this.files = s.files.map(_bf);
      if (typeof s.selectedFileIdx === "number") this.selectedFileIdx = s.selectedFileIdx;
      if (typeof s.annotatePeaks === "boolean") this.annotatePeaks = s.annotatePeaks;
      if (s.comparison) {
        if (s.comparison.mode === "current" || s.comparison.mode === "variant") {
          this.comparison.mode = s.comparison.mode;
        }
        if (typeof s.comparison.variantId === "string") {
          this.comparison.variantId = s.comparison.variantId;
        }
      }
      if (s.batchMode) this.batchMode = { ...this.batchMode, ...s.batchMode };
      if (s.sweepMode) this.sweepMode = { ...this.sweepMode, ...s.sweepMode };
      if (s.sweepAxes) this.sweepAxes = { ...this.sweepAxes, ...s.sweepAxes };
      if (s.resolutionSweep) this.resolutionSweep = { ...this.resolutionSweep, ...s.resolutionSweep };
      if (s.paramsEffectChoice) this.paramsEffectChoice = { ...this.paramsEffectChoice, ...s.paramsEffectChoice };
      if (typeof s.vsPropertyMap === "string") this.vsPropertyMap = s.vsPropertyMap;
      if (Array.isArray(s.energies)) this.energies = s.energies;
      if (s.sim) {
        if (s.sim.globals) this.sim.globals = { ...this.sim.globals, ...s.sim.globals };
        if (Array.isArray(s.sim.samples)) this.sim.samples = s.sim.samples.map(_bf);
        if (typeof s.sim.selectedIdx === "number") this.sim.selectedIdx = s.sim.selectedIdx;
      }
      // Stale run-result state — drop so the new session doesn't show
      // someone else's outputs.
      this.lastResult = null;
      this.lastSweep = null;
      this.comparisonHashes = [];
      this.comparison.variants = [];
      this.comparison.varyingParameters = [];
      this.comparison.scopeKey = "";
      this.components = [];
      clearPlot();
    },

    async resetSession() {
      if (!confirm("Reset the session to factory defaults? Current selections will be cleared.")) {
        return;
      }
      try {
        const defaults = await fetchJSON("/api/config/defaults");
        this._applySession(defaults);
        // Empty the files list (defaults has files: [])
        this.files = [];
        this.folderPath = "";
        this._setStatus("idle", "Session reset.");
      } catch (e) {
        this._setStatus("error", `Reset failed: ${e.message}`);
      }
    },

    // === Export (phase 7) ===================================================

    _exportHashes() {
      if (this.activePlotKind === "decoupled" && this.comparisonHashes.length) {
        return [...this.comparisonHashes];
      }
      // Prefer a sweep's worth of hashes; otherwise the last single-shot run.
      if (this.lastSweep && Array.isArray(this.lastSweep.param_hashes)
          && this.lastSweep.param_hashes.length) {
        return [...this.lastSweep.param_hashes];
      }
      if (this.lastResult && this.lastResult.param_hash) {
        return [this.lastResult.param_hash];
      }
      return [];
    },

    _exportAvailable() {
      return this._exportHashes().length > 0;
    },

    _primaryHash() {
      // Best single representative entry for the single-entry plot kinds
      // (distribution / fits): the last single run if present, otherwise the
      // first entry of the most recent sweep. Null when nothing has run yet.
      if (this.lastResult && this.lastResult.param_hash) return this.lastResult.param_hash;
      const hs = (this.lastSweep && this.lastSweep.param_hashes) || [];
      return hs.length ? hs[0] : null;
    },

    async _resolveSingleHash() {
      // Single-entry kinds prefer the file the user is actually looking at: if
      // the selected file's current params are already cached, show THAT entry
      // (so "click a cached sample → Distribution" just works, no re-run). Fall
      // back to the most recent run / sweep entry otherwise.
      if (this.dataSource === "experimental" && this.selectedFile) {
        try {
          const resp = await fetchJSON("/api/batch/check", {
            method: "POST",
            body: JSON.stringify(this._filePayload()),
          });
          if (resp && resp.cached && resp.param_hash) return resp.param_hash;
        } catch (e) {
          // bad params / network — fall through to the run-based hashes
        }
      }
      return this._primaryHash();
    },

    _comparisonFiles() {
      return this._energyFilteredFiles().filter(f => f.selectedForGroup);
    },

    _comparisonScopeKey(files = this._comparisonFiles()) {
      return files.map(file => String(file.name || "")).sort().join("\u0000");
    },

    async _loadComparisonVariants(files = this._comparisonFiles(), force = false) {
      const scopeKey = this._comparisonScopeKey(files);
      if (!force && this.comparison.scopeKey === scopeKey) return;

      const previousId = this.comparison.variantId;
      this.comparison.loading = true;
      try {
        const result = await fetchJSON("/api/plot/variants", {
          method: "POST",
          body: JSON.stringify({ files: files.map(file => file.name) }),
        });
        this.comparison.variants = result.variants || [];
        this.comparison.varyingParameters = result.varying_parameters || [];
        this.comparison.scopeKey = scopeKey;

        const complete = this.comparisonCompleteVariants;
        this.comparison.variantId = complete.some(v => v.id === previousId)
          ? previousId
          : (complete[0]?.id || "");
      } finally {
        this.comparison.loading = false;
      }
    },

    setComparisonMode(mode) {
      if (mode !== "current" && mode !== "variant") return;
      this.comparison.mode = mode;
      this.comparisonHashes = [];
      if (this.activePlotKind === "decoupled") this.setPlotKind("decoupled");
    },

    async _resolveComparisonHashes(files = this._comparisonFiles()) {
      if (this.comparison.mode === "variant") {
        const variant = this.selectedComparisonVariant;
        if (!variant) {
          return { hashes: [], labels: [], missing: files.map(file => file.name), failed: [] };
        }
        const matched = files.filter(file => variant.entries && variant.entries[file.name]);
        return {
          hashes: matched.map(file => variant.entries[file.name]),
          labels: matched.map(file => String(file.name || "").replace(/\.dat$/i, "")),
          missing: files.filter(file => !variant.entries || !variant.entries[file.name]).map(file => file.name),
          failed: variant.failed_samples || [],
        };
      }

      const checks = await Promise.all(files.map(async (file) => {
        try {
          const result = await fetchJSON("/api/batch/check", {
            method: "POST",
            body: JSON.stringify(this._filePayloadFor(file)),
          });
          if (result.cached) {
            file.cached = true;
            file.fingerprint_status = result.fingerprint_status || "unknown";
          }
          return result.cached && result.param_hash
            ? { file, hash: result.param_hash }
            : { file, hash: null };
        } catch (e) {
          return { file, hash: null };
        }
      }));
      const matched = checks.filter(item => item.hash);
      return {
        hashes: matched.map(item => item.hash),
        labels: matched.map(item => String(item.file.name || "").replace(/\.dat$/i, "")),
        missing: checks.filter(item => !item.hash).map(item => item.file.name),
        failed: [],
      };
    },

    _exportKind() {
      // Map the active plot kind to a matplotlib-export kind. Raw spectrum and
      // target-vs-sim are simulator/preview-only — fall back to distribution.
      const k = this.activePlotKind;
      if (k === "raw" || k === "target_vs_sim") return "distribution";
      return k;
    },

    _exportOptions(kind) {
      const styles = this._stylesMap();
      const base = Object.keys(styles).length ? { styles } : {};
      if (kind === "paramsEffect" || kind === "params_effect") {
        return {
          ...base,
          sample: this.paramsEffectChoice.sample,
          parameter: this.paramsEffectChoice.parameter,
        };
      }
      if (kind === "vsProperty" || kind === "vs_property") {
        return {
          ...base,
          sample_property: this._parseVsPropertyMap(),
          x_label: "Property",
        };
      }
      return base;
    },

    async exportCurrent(format) {
      const hashes = this._exportHashes();
      if (!hashes.length) {
        this._setStatus("error", "Nothing to export — run a sample first.");
        return;
      }
      const kind = this._exportKind();
      const options = this._exportOptions(kind);
      this.loading.export = true;
      this._setStatus("busy", `Exporting ${format.toUpperCase()}…`);
      try {
        let url, payload;
        if (format === "png" || format === "pdf") {
          url = `/api/export/${format}`;
          payload = { kind, param_hashes: hashes, options };
        } else if (format === "csv_distribution") {
          url = "/api/export/csv_distribution";
          payload = { param_hashes: hashes, use_maxent: true };
        } else if (format === "csv_components") {
          url = "/api/export/csv_components";
          payload = { param_hashes: hashes };
        } else if (format === "zip_npz") {
          url = "/api/export/zip_npz";
          payload = { param_hashes: hashes };
        } else {
          throw new Error(`Unknown format: ${format}`);
        }
        const resp = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
          throw new Error(err.error || `HTTP ${resp.status}`);
        }
        // Pull filename from Content-Disposition if present
        const cd = resp.headers.get("Content-Disposition") || "";
        const m = cd.match(/filename\s*=\s*"?([^";]+)"?/i);
        const filename = m ? m[1] : `pymelt_${format}.bin`;
        const blob = await resp.blob();
        triggerDownload(blob, filename);
        this._setStatus("idle", `Saved ${filename}.`);
        this._showToast(`Downloaded ${filename}`);
      } catch (e) {
        this._setStatus("error", `Export failed: ${e.message}`);
      } finally {
        this.loading.export = false;
      }
    },

    // === Batch run + cancel =================================================

    // --- Sweep helpers ----------------------------------------------------

    get sweepEnabledAxes() {
      // Scalar axes only count when Sweep mode is on. A resolution-only sweep
      // (Sweep mode off) routes through runSweep too, so this gate stops stale
      // per-axis enabled flags from leaking into that run.
      if (!this.sweepMode.enabled) return [];
      return Object.entries(this.sweepAxes)
        .filter(([_, a]) => a.enabled)
        .map(([k, _]) => k);
    },

    // --- Resolution sweep (phase 5) ----------------------------------------

    get resolutionSweepNGauss() {
      // n_gauss of the preset the sweep applies to: the selected file's preset
      // in Deconvolute, the global sim preset in Simulate. Drives the Gaussian
      // index dropdown. Server re-validates per file (presets may differ).
      const key = this.dataSource === "simulator"
        ? this.sim.globals.resolution_key
        : (this.selectedFile && this.selectedFile.resolution_key);
      const p = key && this.resolutionPresets[key];
      return p ? p.n_gauss : 1;
    },

    get resolutionSweepCount() {
      // # IRF variants the current settings produce (1 when disabled).
      if (!this.resolutionSweep.enabled) return 1;
      const rs = this.resolutionSweep;
      if (rs.mode === "range") {
        const n = parseInt10(rs.n);
        return n > 0 ? n : 0;
      }
      return String(rs.values || "").split(",").map(s => s.trim()).filter(Boolean).length;
    },

    get resolutionSweepHashKey() {
      const idx = parseInt10(this.resolutionSweep.index) || 0;
      return `res_${this.resolutionSweep.field}_${idx}`;
    },

    _resolutionSweepPayload() {
      const rs = this.resolutionSweep;
      if (!rs.enabled) return { enabled: false };
      return {
        enabled: true,
        field: rs.field,
        index: parseInt10(rs.index) || 0,
        mode: rs.mode,
        start: parseNum(rs.start),
        stop: parseNum(rs.stop),
        n: parseInt10(rs.n),
        values: String(rs.values || ""),
      };
    },

    get sweepTotalCombinations() {
      // Best-effort count: # files × ∏(axis sizes). Doesn't validate ranges;
      // server is authoritative.
      const files = this._sweepFiles();
      if (!files.length) return 0;
      let nCombo = 1;
      for (const k of this.sweepEnabledAxes) {
        const ax = this.sweepAxes[k];
        // "log" is a range variant (log-spaced); count it like "range" — same
        // mapping _sweepAxesPayload and the range inputs already use.
        if (ax.mode === "range" || ax.mode === "log") {
          const n = parseInt10(ax.n);
          nCombo *= n > 0 ? n : 0;
        } else if (ax.mode === "list") {
          const parts = String(ax.values || "").split(",").map(s => s.trim()).filter(Boolean);
          nCombo *= parts.length;
        }
        if (nCombo === 0) return 0;
      }
      // Phase 5: the resolution sweep multiplies in as an extra factor.
      return files.length * nCombo * this.resolutionSweepCount;
    },

    _energyKey(f) {
      // Energy filter key = leading integer of the parsed energy ("10.00keV" → "10").
      const numeric = String(f.energy || "").match(/\d+/);
      return numeric ? numeric[0] : "";
    },

    _rebuildEnergyFilter() {
      // Phase 4: derive the checkbox list from the energies actually present in
      // the loaded folder, preserving any prior enabled/disabled choices.
      const prev = Object.fromEntries(this.energies.map(e => [e.key, e.enabled]));
      const seen = new Map();   // key -> label
      for (const f of this.files) {
        const key = this._energyKey(f);
        if (key && !seen.has(key)) seen.set(key, `${key} keV`);
      }
      this.energies = [...seen.entries()]
        .sort((a, b) => Number(a[0]) - Number(b[0]))
        .map(([key, label]) => ({
          key, label,
          enabled: key in prev ? prev[key] : true,
        }));
    },

    get energyFilterSummary() {
      const total = this.energies.length;
      if (total === 0) return "no energies";
      const on = this.energies.filter(e => e.enabled).length;
      if (on === total) return "all energies";
      if (on === 0) return "none selected";
      return `${on} of ${total}`;
    },

    _energyFilteredFiles() {
      const okEnergies = new Set(
        this.energies.filter(e => e.enabled).map(e => e.key)
      );
      return this.files.filter(f => okEnergies.has(this._energyKey(f)));
    },

    _sweepFiles() {
      // A dedicated batch uses only explicitly checked files. Parameter-only
      // sweeps retain the established behaviour of using every file allowed by
      // the energy filter.
      const files = this._energyFilteredFiles();
      return this.batchMode.enabled
        ? files.filter(f => f.selectedForGroup)
        : files;
    },

    _sweepFilePayloads() {
      return this._sweepFiles().map(f => ({
        name: f.name,
        resolution_key: f.resolution_key,
        data: {
          left_of_max: parseInt10(f.data.left_of_max),
          left_of_max_t0: parseInt10(f.data.left_of_max_t0),
          stop_data: parseInt10(f.data.stop_data),
          binning: parseInt10(f.data.binning),
          psperchannel: parseNum(f.data.psperchannel),
        },
        background: {
          start_bg: parseInt10(f.background.start_bg),
          stop_bg: parseInt10(f.background.stop_bg),
        },
        melt: {
          Ntau: parseInt10(f.melt.Ntau),
          cutoff: parseNum(f.melt.cutoff),
          entweight_start: parseNum(f.melt.entweight_start),
          entweight_end: parseNum(f.melt.entweight_end),
          cutoff_chi2: parseNum(f.melt.cutoff_chi2),
        },
      }));
    },

    _sweepAxesPayload() {
      const out = {};
      if (!this.sweepMode.enabled) return out;  // resolution-only sweep: no scalar axes
      for (const [k, ax] of Object.entries(this.sweepAxes)) {
        if (!ax.enabled) continue;
        if (ax.mode === "range" || ax.mode === "log") {
          out[k] = { enabled: true, mode: "range",
                     start: parseNum(ax.start), stop: parseNum(ax.stop),
                     n: parseInt10(ax.n) };
        } else if (ax.mode === "list") {
          out[k] = { enabled: true, mode: "list", values: String(ax.values || "") };
        }
      }
      return out;
    },

    _attachSweepListeners(jobId) {
      if (!socket) return;
      const onProgress = (d) => {
        const msg = d.message || `${d.stage}…`;
        const detail = d.total ? `${d.current}/${d.total}` : "";
        this.status = { kind: "busy", message: msg, detail, percent: d.total ? Math.round((d.current / d.total) * 100) : 0 };
      };
      const onDone = (payload) => {
        // Phase 5: the resolution sweep's hash key (res_<field>_<g>) is a real
        // swept axis too — include it so it's selectable in params-effect.
        const sweptAxes = this.sweepEnabledAxes.concat(
          this.resolutionSweep.enabled ? [this.resolutionSweepHashKey] : []);
        this.lastSweep = {
          param_hashes: payload.param_hashes || [],
          cached_count: payload.cached_count || 0,
          ran_count: payload.ran_count || 0,
          errored_count: payload.errored_count || 0,
          total: payload.total || 0,
          elapsed: payload.elapsed || 0,
          axes_swept: sweptAxes,
        };
        // If the last combo was a fresh run, populate lastResult too so the
        // Lifetime distribution view shows that final entry.
        if (payload.last_result) {
          this.lastResult = payload.last_result;
          this._extractComponents(payload.last_result);
        }
        // Default the params-effect dropdowns to something sensible.
        if (!this.paramsEffectChoice.parameter && sweptAxes.length > 0) {
          this.paramsEffectChoice.parameter = sweptAxes[0];
        }
        const samples = this._sweepSampleNames();
        if (!this.paramsEffectChoice.sample && samples.length > 0) {
          this.paramsEffectChoice.sample = samples[0];
        }
        const operation = this.batchMode.enabled ? "Batch" : "Sweep";
        this._setStatus("idle",
          `${operation} done: ${payload.ran_count} ran, ${payload.cached_count} cached, ${payload.errored_count} errored (${payload.elapsed.toFixed(1)}s).`);
        // A multi-file batch naturally lands on the comparison; an ordinary
        // parameter sweep keeps the single-distribution view.
        this.comparison.scopeKey = "";  // cache contents may have changed
        this.setPlotKind(this.batchMode.enabled && this.comparisonSelectedCount >= 2
          ? "decoupled"
          : "distribution");
        this._detachJobListeners(jobId);
        this.loading.run = false;
        this.currentJobId = null;
      };
      const onError = (e) => {
        const operation = this.batchMode.enabled ? "Batch" : "Sweep";
        this._setStatus("error", `${operation} failed: ${e.message || "unknown error"}`);
        this._detachJobListeners(jobId);
        this.loading.run = false;
        this.currentJobId = null;
      };
      socket.on(`job:${jobId}:progress`, onProgress);
      socket.on(`job:${jobId}:done`, onDone);
      socket.on(`job:${jobId}:error`, onError);
      this._listenerCleanup = () => {
        socket.off(`job:${jobId}:progress`, onProgress);
        socket.off(`job:${jobId}:done`, onDone);
        socket.off(`job:${jobId}:error`, onError);
      };
    },

    _sweepSampleNames() {
      // Use the same sample labels as plot styling and the backend exports.
      const seen = new Set();
      const out = [];
      for (const f of this._sweepFiles()) {
        const base = this._sampleNameFromFile(f.name);
        if (!seen.has(base)) { seen.add(base); out.push(base); }
      }
      return out;
    },

    async runSweep() {
      if (this.loading.run) return;
      const files = this._sweepFilePayloads();
      if (files.length === 0) {
        this._setStatus("error", this.batchMode.enabled
          ? "No samples are selected for batch deconvolution. Check samples on the left."
          : "No files pass the energy filter — adjust the checkboxes.");
        return;
      }
      // Phase 10: validate every file passing the energy filter. A single bad
      // value would make the sweep error mid-flight; pre-flight catches it.
      const swept = this._sweepFiles();
      const issues = [];
      for (const f of swept) {
        const errs = this.payloadErrors(f);
        if (errs.length) issues.push(`${f.name}: ${errs.join("; ")}`);
      }
      if (issues.length) {
        this._setStatus("error", `Fix validation errors: ${issues[0]}${issues.length > 1 ? ` (+${issues.length - 1} more file${issues.length > 2 ? "s" : ""})` : ""}`);
        this._showToast(`Validation across ${issues.length} file(s): ${issues.join(" | ")}`);
        return;
      }
      this.loading.run = true;
      const operation = this.batchMode.enabled ? "batch" : "sweep";
      this._setStatus("busy", `Submitting ${operation} (${this.sweepTotalCombinations} combinations)…`, "preparing");
      // Same race fix as runBatch: listeners before POST, client-generated id.
      const jobId = this._newJobId();
      this.currentJobId = jobId;
      this._attachSweepListeners(jobId);
      try {
        const payload = {
          folder: this.folderPath,
          files,
          sweep: this._sweepAxesPayload(),
          resolution_sweep: this._resolutionSweepPayload(),
          client_job_id: jobId,
        };
        const resp = await fetchJSON("/api/batch/sweep", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        this.sweepPreflightLast = {
          total: resp.total, cached: resp.cached,
          pending: resp.pending, eta_seconds: resp.eta_seconds,
        };
        const etaTxt = resp.eta_seconds ? `~${Math.round(resp.eta_seconds / 60)} min` : "ETA unknown";
        this._setStatus("busy",
          `${resp.total} combos · ${resp.cached} cached · ${resp.pending} pending · ${etaTxt}`,
          "queued");
      } catch (e) {
        this._detachJobListeners(jobId);
        this.currentJobId = null;
        this._setStatus("error", `${operation[0].toUpperCase()}${operation.slice(1)} submit failed: ${e.message}`);
        this.loading.run = false;
      }
    },

    _filePayload() {
      const f = this.selectedFile;
      if (!f) throw new Error("No file selected.");
      return this._filePayloadFor(f);
    },

    _filePayloadFor(f) {
      return {
        folder: this.folderPath,
        file: {
          name: f.name,
          resolution_key: f.resolution_key,
          data: {
            left_of_max: parseInt10(f.data.left_of_max),
            left_of_max_t0: parseInt10(f.data.left_of_max_t0),
            stop_data: parseInt10(f.data.stop_data),
            binning: parseInt10(f.data.binning),
            psperchannel: parseNum(f.data.psperchannel),
          },
          background: {
            start_bg: parseInt10(f.background.start_bg),
            stop_bg: parseInt10(f.background.stop_bg),
          },
          melt: {
            Ntau: parseInt10(f.melt.Ntau),
            cutoff: parseNum(f.melt.cutoff),
            entweight_start: parseNum(f.melt.entweight_start),
            entweight_end: parseNum(f.melt.entweight_end),
            cutoff_chi2: parseNum(f.melt.cutoff_chi2),
          },
        },
      };
    },

    _attachJobListeners(jobId) {
      if (!socket) return;
      const onProgress = (d) => {
        const msg = d.message || `${d.stage}…`;
        // Keep the specimen (context) pinned in the right-hand detail slot so it
        // stays visible while raw pyMELT iteration lines stream through `msg`.
        this._setStatus("busy", msg, d.context || d.stage);
      };
      const onDone = (payload) => {
        // Phase 10: detect MaxEnt failure locally so the chip lights up
        // immediately without a folder reload. Mirrors _maxent_converged
        // in jobs/batch_job.py — finite + at least one positive value.
        const lt = payload.lt || [];
        const failed = !lt.some(v => Number.isFinite(v) && v > 0);
        this._setStatus(failed ? "warn" : "idle",
          failed
            ? `Run completed but MaxEnt did not produce a finite distribution — see the ⚠ MaxEnt chip in the file list.`
            : payload.cached
              ? `Loaded from cache (${payload.param_hash.slice(0, 8)}).`
              : `Run complete in ${payload.elapsed.toFixed(1)}s.`);
        this.lastResult = payload;
        this._extractComponents(payload);
        if (this.selectedFile) {
          this.selectedFile.cached = true;
          this.selectedFile.fingerprint_status = "match";
          this.selectedFile.maxent_failed = failed;
        }
        // Switch to the distribution plot — the call also re-fetches
        // skew-normal fits + components from the new builder.
        this.setPlotKind("distribution");
        this._detachJobListeners(jobId);
        this.loading.run = false;
        this.currentJobId = null;
      };
      const onError = (e) => {
        const m = (e && e.message) || "unknown error";
        // Cancellation is a user action, not a failure — show it neutrally.
        if (m === "cancelled") this._setStatus("idle", "Run cancelled.");
        else this._setStatus("error", `Run failed: ${m}`);
        this._detachJobListeners(jobId);
        this.loading.run = false;
        this.currentJobId = null;
      };
      socket.on(`job:${jobId}:progress`, onProgress);
      socket.on(`job:${jobId}:done`, onDone);
      socket.on(`job:${jobId}:error`, onError);
      this._listenerCleanup = () => {
        socket.off(`job:${jobId}:progress`, onProgress);
        socket.off(`job:${jobId}:done`, onDone);
        socket.off(`job:${jobId}:error`, onError);
      };
    },

    _detachJobListeners(jobId) {
      if (typeof this._listenerCleanup === "function") {
        this._listenerCleanup();
        this._listenerCleanup = null;
      }
    },

    _extractComponents(payload) {
      // Backend ships parallel arrays from pyMELT.compute_lifetime_components.
      const tms = payload.lt_taumeans || [];
      const ints = payload.lt_intensities || [];
      const errs = payload.lt_errors || [];
      const wds = payload.lt_widths || [];
      const out = [];
      for (let i = 0; i < tms.length; i++) {
        const tau = tms[i];
        if (tau == null || isNaN(tau)) continue;
        out.push({
          tau,
          sigma: wds[i] != null && !isNaN(wds[i]) ? wds[i] / 2 : null,
          intensity: ints[i] != null && !isNaN(ints[i]) ? ints[i] * 100 : null,
          fwhm: wds[i] != null && !isNaN(wds[i]) ? wds[i] : null,
          error: errs[i] != null && !isNaN(errs[i]) ? errs[i] : null,
        });
      }
      this.components = out;
    },

    async runBatch() {
      if (this.loading.run) return;
      if (this.dataSource === "simulator") {
        this._setStatus("error", "MELT runs require a real .dat file. Switch to Experimental mode.");
        return;
      }
      // Multi-file batch, scalar sweep, or resolution sweep dispatches to the
      // shared files × axes endpoint. With no axes it is simply one run per
      // selected file.
      if (this.batchMode.enabled || this.sweepMode.enabled || this.resolutionSweep.enabled) {
        return this.runSweep();
      }
      if (!this.selectedFile) {
        this._setStatus("error", "Pick a file first, or check samples and enable Batch deconvolution.");
        return;
      }
      // Phase 10: client-side pre-flight. The server re-validates so this is
      // belt+braces; still nice to surface errors without a round-trip.
      const inputErrs = this.payloadErrors(this.selectedFile);
      if (inputErrs.length) {
        this._setStatus("error", `Fix validation errors: ${inputErrs.join("; ")}`);
        this._showToast(`Validation: ${inputErrs.join("; ")}`);
        return;
      }
      this.loading.run = true;
      this._setStatus("busy", "Submitting job…", "preparing");
      // Phase 2: attach the SocketIO listeners BEFORE the POST, keyed on a
      // client-generated job_id. A cached/fast run can emit `done` within a
      // millisecond of submit — if we attached only after the POST resolved,
      // that event would be lost (Socket.IO doesn't replay) and the UI would
      // hang on "Running…". This is the root cause of "Run/interrupt broken".
      const jobId = this._newJobId();
      this.currentJobId = jobId;
      this._attachJobListeners(jobId);
      try {
        const body = JSON.stringify({ ...this._filePayload(), client_job_id: jobId });
        const resp = await fetchJSON("/api/batch/run", { method: "POST", body });
        const tag = resp.cached
          ? (resp.fingerprint_status === "mismatch"
              ? "cached (file changed — recomputing)"
              : "cached — loading")
          : "queued";
        this._setStatus("busy", `Job ${jobId.slice(0, 8)}… ${tag}.`, "queued");
      } catch (e) {
        this._detachJobListeners(jobId);
        this.currentJobId = null;
        this._setStatus("error", `Run failed: ${e.message}`);
        this.loading.run = false;
      }
    },

    _newJobId() {
      // 12 hex chars to mirror the server's uuid4().hex[:12] format.
      try {
        if (window.crypto && crypto.randomUUID) {
          return crypto.randomUUID().replace(/-/g, "").slice(0, 12);
        }
      } catch (e) { /* fall through */ }
      return (Date.now().toString(16) + Math.random().toString(16).slice(2)).slice(0, 12);
    },

    async cancelBatch() {
      if (!this.currentJobId) return;
      try {
        await fetchJSON("/api/batch/cancel", {
          method: "POST",
          body: JSON.stringify({ job_id: this.currentJobId }),
        });
        this._setStatus("busy", "Cancel sent — finishing current iteration…", "cancelling");
      } catch (e) {
        this._setStatus("error", `Cancel failed: ${e.message}`);
      }
    },

    // === Top action bar (phase 1: Simulate / Deconvolute split) =============

    // Two big mode buttons drive `dataSource`; the $watch in init() resets the
    // active tab / plot kind / selection so each mode shows only its own UI.
    setMode(mode) {
      if (mode !== "simulator" && mode !== "experimental") return;
      if (this.dataSource === mode) return;
      this.dataSource = mode;
    },

    // Single Run button that dispatches to the engine for the active mode:
    // simulator → runSimulation(), deconvolute → runBatch() (single or sweep).
    run() {
      return this.dataSource === "simulator" ? this.runSimulation() : this.runBatch();
    },
    get runBusy() {
      return this.dataSource === "simulator" ? this.loading.sim : this.loading.run;
    },
    get runDisabled() {
      if (this.dataSource === "simulator") {
        return this.loading.sim || this.sim.samples.length === 0;
      }
      if (this.batchMode.enabled) {
        return this.loading.run || this.comparisonSelectedCount === 0;
      }
      return this.loading.run || (!this.selectedFile && !this.sweepMode.enabled && !this.resolutionSweep.enabled);
    },
    get runLabel() {
      if (!this.runBusy) {
        if (this.dataSource === "experimental" && this.batchMode.enabled) {
          return `Run batch (${this.comparisonSelectedCount})`;
        }
        if (this.dataSource === "experimental" && (this.sweepMode.enabled || this.resolutionSweep.enabled)) {
          return "Run sweep";
        }
        return "Run";
      }
      return this.dataSource === "simulator" ? "Simulating…" : "Running…";
    },

    // --- Settings panel (phase 6) ---
    settings: { open: false, info: null, loading: false },

    async onSettings() {
      this.settings.open = true;
      if (this.settings.info) return;       // cached after first open
      this.settings.loading = true;
      try {
        this.settings.info = await fetchJSON("/api/settings/info");
      } catch (e) {
        this._setStatus("error", `Settings load failed: ${e.message}`);
      } finally {
        this.settings.loading = false;
      }
    },
    async openConfiguredFolder(which) {
      try {
        await fetchJSON("/api/settings/open_folder", {
          method: "POST",
          body: JSON.stringify({ which }),
        });
      } catch (e) {
        this._setStatus("error", `Could not open folder: ${e.message}`);
      }
    },
  }));
});
