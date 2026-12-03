# Web GUI

`src/pymelt_gui/` is a local, single-user browser interface to pyMELT. It runs
deconvolutions (one file, a batch of samples, or a parameter sweep), simulates
spectra, plots the results and exports them. It uses the same result cache as
`melt_batch.py` and the notebooks.

## Starting the GUI

From the repository root, with the `pyMELT` environment active:

```powershell
$env:PYTHONPATH = "src"        # Linux/macOS: export PYTHONPATH="src"
python -m pymelt_gui
```

The server binds to `127.0.0.1` on the first free port in 5000–5049 and opens
your browser. Stop it with Ctrl+C.

| Option | Effect |
|---|---|
| `--port N` | Use port `N` instead of searching 5000–5049. |
| `--no-browser` | Do not open the browser automatically. |

The **Browse…** folder picker uses `tkinter`. On Linux you may need to install
it (`sudo apt install python3-tk`); you can always type the path instead.

## Layout

The header holds the two mode buttons, **Simulate** and **Deconvolute**, plus
**Run**, **Cancel**, the shortcuts menu (**?**) and **Settings**. Below it, the
status bar shows progress and messages. The page has three columns:

| Column | Contents |
|---|---|
| Left | Deconvolute: folder, file list and energy filter. Simulate: list of simulated samples. |
| Middle | Parameters for the selected file or sample. Top tabs **Data**, **Resolution**, **Background**; bottom tab **MELT** (Deconvolute) or **Simulation** (Simulate). Drag the divider to resize. |
| Right | Plot buttons, the plot, the components table, and the **Session** and **Export** menus. |

A short tour runs on first launch; replay it from **?** → *Show tour again*.

| Key | Action |
|---|---|
| `R` | Run (simulate or deconvolute, depending on the mode) |
| `Esc` | Cancel the running job; close the tour or a popover |
| `?` | Show or hide the shortcuts list |

## Deconvoluting spectra

1. Type a folder path or click **Browse…**, then **Load folder**. The GUI lists
   every `.dat` file in the folder and its subfolders, skipping `batch_data/`
   subfolders. To analyse summed spectra from `MELT_preparer.py`, load the
   `batch_data` folder itself.
2. Use the **Energy filter** to limit the list to some energies.
3. Click a file to show its raw spectrum and load its parameters.
4. Adjust the parameters in the middle column. Defaults come from
   `src/batch/batch_params.py`, so you can usually go straight to **Run**.
   - **Data**: binning, ps/channel and the data window (`left_of_max`,
     `left_of_max_t0`, `stop_data`).
   - **Resolution**: the resolution-function preset (see
     [Resolution presets](#resolution-presets)).
   - **Background**: the channels used to estimate the background.
   - **MELT**: `Ntau`, `cutoff`, `entweight_start`, `entweight_end`,
     `cutoff_chi2`.
5. Press **Run**. When it finishes, the lifetime distribution and its fitted
   components are shown.

Numeric fields accept scientific notation (`1e-6`) and use `.` as the decimal
separator. Invalid values are flagged before anything is submitted.

### Several samples: batch deconvolution

1. Tick the checkbox next to each sample (or use **Select all** / **Clear**).
2. Turn on **Batch deconvolution**. The Run button becomes **Run batch (N)**.
3. Press it. Each checked sample is run with its own parameters. Afterwards
   the **Compare samples** plot opens if two or more samples were checked.

### Parameter and resolution sweeps

Turn on **Sweep mode** in the MELT tab, tick the parameters to vary and give
each either a range (start, stop, number of points) or a comma-separated list.
Logarithmic spacing is chosen automatically for parameters that are
logarithmic by nature, such as `cutoff`. Unticked parameters keep their base
values. The GUI shows how many runs the sweep will make before you start it.

To vary the instrument resolution, tick **Sweep resolution** in the Resolution
tab and choose the FWHM, intensity or shift of one Gaussian component.

Which files a sweep runs on:

- with **Batch deconvolution** on: only the checked samples;
- with it off: **every file that passes the energy filter**.

Parameter and resolution sweeps can be combined with each other and with a
batch.

## Plots

| Plot | Mode | What it shows |
|---|---|---|
| Raw spectrum | Deconvolute | The measured counts of the selected file. |
| Lifetime distribution | Deconvolute | The result for the current file and form values. *Annotate τ peaks* labels the components. |
| Compare samples | Deconvolute | One distribution per checked sample (needs at least two). |
| Fit diagnostics | Deconvolute | Data vs model, residuals, and χ² convergence. |
| Target vs simulated | Simulate | The lifetime distribution you defined and the simulated spectrum. |

**Compare samples** has a *Result* selector:

- **Current form values** (default) uses, for each checked sample, the cached
  result that matches the values shown in the form. Samples that have not been
  run with those values are listed so you can run them.
- **Shared sweep variant** lists the parameter sets that every checked sample
  has been run with. Variants that do not cover all checked samples, or that
  match more than one cached result, are greyed out rather than mixed.
  The chosen variant also drives the export.

Click the colour swatch next to a sample to change its line colour and style;
plots and exports use the same styles.

## Simulating spectra

Switch to **Simulate**.

1. Click **+ Add** in the left column to create a sample.
2. In the middle column, add lifetime components (mean τ, FWHM, intensity),
   set the seed, and adjust the Data and Background values (channel width,
   number of channels, total counts, constant background). The resolution
   preset is chosen in the Resolution tab.
3. The **Simulation** tab sets the τ grid used for the target-distribution
   preview.
4. Press **Run**, then check **Target vs simulated**.
5. **Save to disk** writes one file per sample, named
   `1_{name}_{energy}_seed{seed}.dat`, in the same format as
   `simulate_spectra.ipynb`. The deconvolution side reads these files directly.

A fixed seed gives an identical spectrum every time.

## Results, cache and exports

### Cache

Every deconvolution is stored in `AnalysisResults/` as `{hash}.npz`, indexed by
`manifest.json`, where the hash is computed from the full parameter set. This
is the same cache that `melt_batch.py` writes, so runs made from the command
line show up in the GUI and vice versa. Re-running an existing combination
loads it instantly.

The file list marks each file:

- **cached**: at least one result exists for this file.
- **⚠ stale**: the `.dat` file has changed since its result was saved. Running
  it again with the same parameters still loads the old result (see
  [Known limitations](#known-limitations)).
- **⚠ MaxEnt**: at least one cached run returned a non-finite distribution.
  Tighter `cutoff` or `entweight` values usually help.

The GUI keeps a few helper files in `AnalysisResults/.pymelt_gui/` (run-time
statistics for the ETA, file fingerprints, MaxEnt-failure flags). It never
modifies `manifest.json` entries or `.npz` files that already exist.
**Settings** shows the data, cache and plot folders and can open them.

### Export

**Export** downloads the current plot or its data through the browser:

| Item | Content |
|---|---|
| PNG (publication) | 300 dpi Matplotlib figure |
| PDF (vector) | The same figure as a vector PDF |
| CSV — distribution | τ grid plus one column per result |
| CSV — components | Fitted components (τ, σ, intensity, FWHM) per result |
| ZIP — raw .npz | The cached result files |

### Sessions

**Session → Save…** downloads the GUI state (mode, folder, per-file parameters
and styles, batch and sweep settings, simulated samples, selected plot) as a
JSON file. Results are not included; they stay in the cache.
**Load…** restores it; unknown or invalid fields are dropped. **Reset**
returns to the defaults.

### Resolution presets

When a folder is loaded, each file gets the preset matching the energy in its
name (`_10keV`, `_10.00keV`, …). You can change it per file in the Resolution
tab. **Manage presets** lets you edit, add (**+ New preset**) and delete
presets. **Save to disk** writes them to `src/pymelt_gui/resolutions.json`
(local to your machine, not tracked by git); **Reset to defaults** restores the
built-in presets from `batch_params.RESOLUTION_REGISTRY`.

## How it works

This section is for developers.

```
browser (one Alpine component)  ◄── Socket.IO ──►  Flask + Flask-SocketIO
        │  fetch /api/*                                │
        ▼                                              ▼
   index.html + app.js                       JobQueue (1 worker thread)
                                                       │
                                               pyMELT / pySimulate
```

- One Flask app (`app.py:create_app`) with Flask-SocketIO in
  `async_mode="threading"`.
- One background job queue (`jobs/queue.py:JobQueue`): a single worker thread,
  first in first out, one job at a time. This matches the single-user design
  and makes cancelling simple.
- Progress is sent over Socket.IO events named after the job id:
  `job:<id>:progress`, `job:<id>:done`, `job:<id>:error`.
- `src/pymelt_gui/__init__.py` puts `src/core` and `src/batch` on `sys.path`,
  so the GUI imports the algorithm modules directly.

### Backend modules

| Module | Role |
|---|---|
| `launcher.py`, `__main__.py` | Entry point: port selection, browser opening, `socketio.run`. |
| `app.py` | App factory; registers the blueprints and the shared `JobQueue`. |
| `config.py` | Fixed paths: `DATA_ROOT`, `CACHE_ROOT` (`AnalysisResults/`), `PLOT_ROOT`. |
| `sidecar.py` | Helper files in `AnalysisResults/.pymelt_gui/`: `runtime_stats.json`, `file_fingerprints.json`, `maxent_failures.json`. |
| `resolutions_store.py` | Loads and saves resolution presets (`resolutions.json`, falling back to `RESOLUTION_REGISTRY`). |
| `validation.py` | Field and field-pair validation rules, also served to the browser so both sides check the same thing. |

### Routes (`routes/`)

| Blueprint | Endpoints |
|---|---|
| `api_files` | `POST /api/files` (list a folder's `.dat` files with energy and cache status), `POST /api/files/browse` (native picker), `GET /api/spectrum`. |
| `api_batch` | `POST /api/batch/run`, `/sweep`, `/cancel`, `/check`; `GET /api/batch/eta`. Submits jobs to the queue. |
| `api_plot` | `POST /api/plot/distribution`, `/fits`, `/decoupled` (Compare samples), `/variants` (shared sweep variants), `/params_effect`, `/vs_property`. |
| `api_export` | `POST /api/export/png`, `/pdf`, `/csv_distribution`, `/csv_components`, `/zip_npz`. |
| `api_simulate` | `POST /api/simulate/run`, `/save`. |
| `api_config` | Defaults, session validation, resolution presets, validation rules, settings info, opening folders. |

### Jobs (`jobs/`)

| Module | Role |
|---|---|
| `queue.py` | `JobQueue`: `submit(fn, job_id=…)`, `cancel(id)`. The browser passes its own job id so it can listen for events before the job starts; a cached run can finish within a millisecond, and Socket.IO does not replay missed events. |
| `batch_job.py` | Job bodies. Cache hit: load the `.npz`. Cache miss: run `pyMELT` on `<folder>/<name_file>` and save through `BatchRunner`. |
| `progress.py` | `ProgressEmitter`: wraps `socketio.emit` with the job-id prefix (`tick`, `done`, `error`). |

### Adapters (`adapters/`)

| Module | Role |
|---|---|
| `melt_config.py` | `melt_config_from_payload()`: browser JSON → `MELTConfig`, parameter dict and folder. |
| `sweep.py` | Expands a sweep request into the list of combinations. Axis `mode` is `range` or `list`; log spacing follows the parameter's `scale` in `PARAM_DEFINITIONS`. |
| `resolution_sweep.py` | Builds one `ResolutionFunction` per value of the swept resolution field. |
| `comparison_variants.py` | Finds the cached parameter sets shared by all checked samples, for Compare samples. |
| `plotly_builders.py` | Builds the Plotly figure JSON for each plot. |

### Frontend

A single Alpine component, `pymeltApp`, in `static/js/app.js`, mounted in
`templates/index.html`. The panels are separate templates: `_data_panel.html`
(left), `_model_panel.html` (middle), `_plot_panel.html` (right) and
`_style_popover.html` (colour and line-style picker). Alpine, Tailwind, Plotly
and the Socket.IO client are vendored in `static/vendor/`; there is no build
step and no CDN.

`app.js` must load before `alpine.min.js`. Both are `defer` scripts, and Alpine
starts as soon as its own script has run, so the component has to be
registered first.

### Job round trip

1. The browser creates a job id and starts listening for `job:<id>:*`.
2. It sends `POST /api/batch/run` (or `/sweep`) with that id.
3. The worker runs `pyMELT`, emits progress ticks, then `done` with the result.
4. The browser renders the distribution.

Non-finite numbers must be removed before emitting. With
`async_mode="threading"`, events are serialised with the standard `json`
module, which writes bare `NaN` / `Infinity`. That is not valid JSON: the
browser's Socket.IO parser drops the whole packet, `done` never arrives, and
the UI stays on "Running…". `ProgressEmitter` replaces NaN and Inf with `null`
before sending. This matters because result arrays such as `lt_taumeans` and
`lt_errors` often contain NaN. The plot routes do the same for figure data.

Code comments that cite `GUI_plan.md §N` refer to the original design plan,
which is not part of the repository.

## Known limitations

- **Local, single user.** The server binds to `127.0.0.1`, runs one job at a
  time and uses Werkzeug's development server. Do not expose it on a network.
- **Changed data files are not recomputed.** Results are keyed by file name
  and parameters, not file contents. If a `.dat` file is edited, the GUI marks
  it stale but keeps loading the old result for the same parameters. To get a
  fresh result, save the changed data under a new file name.
- **No source correction.** `apply_source_correction()` in `src/core/melt.py`
  is not implemented yet, so the GUI has no Source tab.
- **Parameter-effect and property plots have no button.** The backend
  (`/api/plot/params_effect`, `/api/plot/vs_property`) and their option panels
  exist, but they are not in the plot bar. The notebook helpers
  `plot_params_effect_for_single_sample` and `plot_lifetime_vs_property` cover
  the same plots.
- **Example data at one energy.** The shipped simulated samples are all at
  10 keV, so energy filtering and per-energy presets cannot be tried out
  without your own data.
- **No browser tests.** The unit tests cover data discovery and the
  comparison-variant logic, not interaction in the browser.
