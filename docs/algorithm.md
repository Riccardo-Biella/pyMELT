# The `pyMELT` algorithm

`class pyMELT` (`src/core/melt.py`) is the Maximum Entropy deconvolution. Given a
PALS spectrum and a description of the instrument resolution, it recovers a
continuous positron-lifetime distribution.

It is a close port of the MATLAB **MELTail** program; most methods correspond to
one `m_*.m` file, noted below and in the docstrings.

## Lifecycle

```python
from melt import pyMELT
from data_classes import MELTConfig

m = pyMELT(config, progress_callback=None, cancel_check=None)
m.load_data()          # or load_data(sim_params) to simulate instead of read a file
m.runMELT()            # runs the whole MaxEnt pipeline
m.tau, m.f2, m.f_max_ent   # results
```

`runMELT()` is the single entry point that chains the stages below. The GUI and
`BatchRunner` both call exactly this sequence.

### Constructor hooks (GUI/batch integration)

- `progress_callback(msg: str)` — called in place of `print()`, so the GUI can
  stream iteration lines to the browser. Defaults to `print`.
- `cancel_check() -> bool` — polled at the top of the iteration loops via
  `_check_cancel()`; returning `True` raises `MELTCancelled` to abort cleanly.

## Method map

Execution order top to bottom. "MATLAB" is the original file it mirrors.

| Method | MATLAB | Purpose |
|---|---|---|
| `__init__` | `m_input.m` | Parse `MELTConfig`, build the tau grid. |
| `load_data` | `m_data.m` | Read or simulate the spectrum, bin it, extract background, find the D / Ds / Dt0 windows. |
| `runMELT` | driver | Orchestrates `initialize_analysis_matrix → first_iter → run_iteration → calculate_residuals → iter_entropy → compute_lifetime_components`. |
| `initialize_analysis_matrix` | `m_mat.m` | Build the TC matrix, find the best `t0` shift, slice to the truncated `TCC`. |
| `generate_TC_matrix` | `m_tcmat.m` | Analytic convolution of exponential decays with the multi-Gaussian IRF (erf/erfc). |
| `apply_source_correction` | — | Source-contamination term. **Currently a stub.** |
| `first_iter` | `m_iter.m` (init) | Inverse-linear-filter a-priori solution `F`; SVD of `TCC` → `U, S, Vh`, rank `s`. |
| `run_iteration` | `m_iter.m` (loop) | MaxEnt iteration: maximise `Q`, track χ² convergence, early-stop. |
| `calculate_residuals` | `m_res.m` | Eigendecomposition, entropy, posterior probability, covariance errors. |
| `iter_entropy` | entropy loop | Ramp the entropy weight down (log steps), average `F` weighted by posterior probability. |
| `compute_lifetime_components` | — | Group the distribution into discrete components → `lt_taumeans / lt_intensities / lt_widths / lt_errors`. |
| `pySimulate` | `m_data.m` (sim path) | Generate a synthetic spectrum when `load_data` is given `sim_params`. |
| `generate_tgrid*` | grid setup | `generate_tgrid_legacy` (exponential) or `generate_tgrid_start_stop` (`geomspace`). |

Internal helpers: `_emit` (progress), `_check_cancel` (cancellation).

## The MaxEnt loop in one paragraph

`first_iter` builds an a-priori distribution `F` by inverse linear filtering and
takes the SVD of the truncated convolution matrix `TCC`, keeping the rank-`s`
singular space. `run_iteration` then repeatedly: reconstructs the model
`MOD = U·S·Vh·F`, eigendecomposes the entropy metric `K` and the curvature `J`,
takes a Newton-like step in singular space that maximises
`Q = a·entropy − χ²/2`, and updates `F = exp(V·UU)·INIMAP`. It stops when χ²
drops below `cutoff_chi2` and stabilises. `iter_entropy` wraps this in an outer
loop that lowers the entropy weight `a` and averages the per-weight solutions by
their posterior probability to produce the final `f2`.

### Numerical safety

Diverging runs can drive intermediate matrices to `NaN`/`Inf`. Feeding those to
LAPACK (`eigh`, `lstsq`, `svd`) prints `On entry to DLASCLS parameter number 4
had an illegal value` and can hang the solver. Both `run_iteration` and
`calculate_residuals` guard with `np.isfinite` checks: on a non-finite matrix
they set `warnflag = 1`, zero the outputs (`f2`, `f_max_ent`), and bail out so
the run finishes cleanly instead of hanging. `iter_entropy` rolls back the last
few entropy steps when `warnflag` is set.

## Outputs

After `runMELT()`:

| Attribute | Meaning |
|---|---|
| `tau` | Lifetime grid (ps). |
| `f2` | Entropy-averaged lifetime distribution (the main result). |
| `f_max_ent` | Maximum-entropy (single best-weight) solution. |
| `lt_taumeans` | Mean τ of each resolved component. |
| `lt_intensities` | Fractional intensity of each component. |
| `lt_widths` | FWHM of each component. |
| `lt_errors` | Error estimate per component (from the covariance matrix). |
| `D`, `MOD` | Measured spectrum and reconstructed model (diagnostics). |
| `chi2save`, `convsave` | Per-iteration χ² and convergence history (fit diagnostics). |
| `warnflag` | `1` if the run hit convergence problems. |

A run that fails to converge returns zeroed `f2`/`f_max_ent` rather than raising —
callers detect this by checking for any finite, positive value.

## `MELTConfig` (key fields)

Defined in `src/core/data_classes.py` (`@dataclass(kw_only=True)`).

| Field | Role |
|---|---|
| `name_file` | Input `.dat` filename (relative to the working dir). |
| `resolutionFunction` | `ResolutionFunction` (multi-Gaussian IRF: `n_gauss`, `FWHM`, `intensity`, `shift`). |
| `sourceCorrection` | Optional `SourceCorrection`. |
| `psperchannel`, `binning` | Time calibration and rebin factor. |
| `left_of_max`, `left_of_max_t0`, `stop_data` | Data window / peak alignment channels. |
| `start_bg`, `stop_bg` | Background-estimation channel window. |
| `cutoff` | Singular-value tolerance for the SVD rank. |
| `entweight_start`, `entweight_end` | Entropy-weight ramp bounds. |
| `cutoff_chi2` | Target χ² for convergence. |
| `enditer` | Max iterations per `run_iteration` call. |
| `Ntau`, `tau_start`, `tau_end` | Tau grid size and span (geomspace grid). |
| `ll_tau`, `const`, `increment` | Legacy exponential-grid parameters. |
| `b`, `chanshift` | Step-length seed and manual channel shift. |

## Simulator (`pySimulate`)

`src/core/pyPALSSimulate.py` is a standalone, vectorised spectrum generator used
both by `pyMELT.load_data(sim_params=...)` and the `simulate_spectra` notebook:

- `calculate_target_LT()` — build the target lifetime distribution from
  per-component mean/width/intensity arrays.
- `simulate_LT_counts()` — exponential decays for every tau sample in one
  broadcast matmul, FFT-convolve with the multi-Gaussian IRF, add Poisson noise.

Pass a `seed` for reproducible spectra.
