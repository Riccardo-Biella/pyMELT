# Architecture

pyMELT is a Python reimplementation of **MELTail** (Maximum Entropy Lifetime
Analysis) for **Positron Annihilation Lifetime Spectroscopy (PALS)**. It extracts
a continuous lifetime distribution from a measured spectrum by Maximum Entropy
deconvolution.

There is no build system — the algorithm is a collection of flat modules run
directly with Python. The GUI is a small Flask app layered on top.

## Layers

```
┌─────────────────────────────────────────────────────────────┐
│  src/pymelt_gui/   Flask + Alpine + Plotly web GUI            │
│                    (routes · jobs · adapters · templates)    │  ← see gui.md
├─────────────────────────────────────────────────────────────┤
│  src/batch/        BatchRunner: run / cache / load / plot     │
│                    melt_batch.py + analysis notebooks         │
├─────────────────────────────────────────────────────────────┤
│  src/core/         pyMELT algorithm + simulator + dataclasses │  ← see algorithm.md
└─────────────────────────────────────────────────────────────┘
```

Each layer depends only on the ones below it. The GUI imports `core` and `batch`
as flat modules (path injected in `src/pymelt_gui/__init__.py`); it never the
reverse.

## `src/core/` — algorithm

| Module | Contents |
|---|---|
| `melt.py` | `class pyMELT` — the MaxEnt deconvolution. See [algorithm.md](algorithm.md). |
| `data_classes.py` | Frozen/`kw_only` dataclasses: `MELTConfig`, `ResolutionFunction`, `SourceCorrection`, `PALSSimulation`, `PALSDataConfig`. |
| `pyPALSSimulate.py` | `class pySimulate` — standalone vectorised spectrum simulator (FFT convolution + Poisson noise). |
| `data_import.py` | `discover_data_files()` — read-only discovery of existing `.dat` files and their energy → resolution keys; `sample_from_filename()`, `energy_from_filename()`. |
| `MELT_preparer.py` | `sum_positron_files()` / `prepare_batch_data()` — optional step that sums raw `.dat` measurements into `batch_data/`. |

## `src/batch/` — batch + notebooks

| File | Role |
|---|---|
| `batch_params.py` | `RESOLUTION_REGISTRY`, `PARAM_DEFINITIONS` (sweep axes), default param dicts. |
| `batch_runner.py` | `class BatchRunner` — owns run/save/load + the manifest cache, plus plotting helpers. |
| `melt_batch.py` | CLI entry point: discover `.dat` files → build combinations → run loop. |
| `*.ipynb` | `pyMELT_batch_analysis` (demo sweep + every plotting helper), `simulate_spectra` (regenerates `Data/SimulatedSamples/`). |

`BatchRunner` keys every result by `sha256(canonical(param_dict))` and stores it
as `{hash}.npz` alongside a `manifest.json` index, so repeat runs are O(1) skips.

## `src/pymelt_gui/` — web GUI

A single-user Flask app that wraps `pyMELT` behind a browser UI. Long runs go to
a one-worker background queue; progress streams back over SocketIO. Detailed in
[gui.md](gui.md).

## Data flow (deconvolution)

```
existing .dat files ── data_import.discover_data_files (energy → resolution key)
   │  (optional: MELT_preparer.prepare_batch_data ─► batch_data/{sample}_{energy}.dat)
   └─ MELTConfig (data_classes) ──► pyMELT.load_data → runMELT
        └─ tau, f2, f_max_ent, lt_* components
             └─ BatchRunner.save ─► {hash}.npz + manifest.json
                  └─ notebooks / GUI plots
```

## Conventions & gotchas

- **MATLAB parity**: core methods mirror the original `m_*.m` files; the mapping
  is kept in docstrings and [algorithm.md](algorithm.md).
- **Two config systems**: `core/data_classes.py` (algorithm) and the GUI's
  payload schema are parallel but separate; the GUI converts between them in
  `adapters/melt_config.py`.
- **Tau grid**: `use_legacy_tgrid` toggles the original exponential grid vs. the
  cleaner `geomspace` grid (`generate_tgrid_start_stop`).
- **Off-limits data**: `AnalysisResults*/`, `Data/`, and `manifest.json` are
  treated as data, not code.
