"""Simulator endpoints.

- POST /api/simulate/run   -> run pySimulate for each sample, return
                              tau_grid, target_lt, and decimated spectrum data
                              for browser-side preview
- POST /api/simulate/save  -> re-run with the same params (deterministic via
                              fixed seeds) and write .dat files in the format
                              prepare_batch_data expects (see simulate_spectra.ipynb)

Payload shape (per the phase-3 redesign):
    {
      "common":  { counts, background, sim_smoothness, psperchannel,
                   data_end, resolution_key, output_dir, energy_label,
                   tau_start, tau_end, tau_n },
      "samples": [ { name, seed,
                     components: [ { mean, fwhm, intensity }, ... ] },
                   ... ]
    }

Each sample carries its own component definition. There is no shared
"components" + per-row "long_tau" override anymore.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from pymelt_gui.validation import hard_validate_sim_payload

bp = Blueprint("api_simulate", __name__, url_prefix="/api/simulate")


def _validate_components(components: list[dict], idx: int) -> None:
    if not components:
        raise ValueError(f"sample {idx}: at least one component required")
    for i, c in enumerate(components):
        for key in ("mean", "fwhm", "intensity"):
            if key not in c:
                raise ValueError(f"sample {idx} component {i}: missing '{key}'")


def _run_one(common: dict, sample: dict, resolution_override: dict | None = None):
    """Build a single pySimulate result. Returns (sim, tau_grid).

    Per-sample fields (sample['data'], sample['background']) win over the
    common defaults; fall back to common when missing.

    Phase 5: `resolution_override` is an IRF dict from `irf_variants` used
    instead of the common resolution preset (resolution sweeping).
    """
    from pyPALSSimulate import PALSSimulationConfig, pySimulate  # type: ignore
    from data_classes import PALSDataConfig  # type: ignore
    from pymelt_gui.resolutions_store import get_resolution_function

    if resolution_override is not None:
        from pymelt_gui.adapters.resolution_sweep import irf_from_dict
        resolution = irf_from_dict(resolution_override)
    else:
        resolution_key = common.get("resolution_key", "RESOLUTION_10keV")
        try:
            resolution = get_resolution_function(resolution_key)
        except KeyError as exc:
            raise ValueError(str(exc))

    tau_grid = np.geomspace(
        float(common["tau_start"]),
        float(common["tau_end"]),
        int(common["tau_n"]),
    )

    components = sample["components"]
    means = np.array([float(c["mean"]) for c in components])
    fwhms = np.array([float(c["fwhm"]) for c in components])
    intensities = np.array([float(c["intensity"]) for c in components])

    sample_data = sample.get("data") or {}
    sample_bg = sample.get("background") or {}

    def _pick(d, key, fallback):
        v = d.get(key)
        return v if v is not None else fallback

    psperchannel    = float(_pick(sample_data, "psperchannel",    common.get("psperchannel", 3.0)))
    data_end        = int(  _pick(sample_data, "data_end",        common.get("data_end", 25800)))
    counts          = int(  _pick(sample_data, "counts",          common.get("counts", 25_000_000)))
    sim_smoothness  = int(  _pick(sample_data, "sim_smoothness",  common.get("sim_smoothness", 1000)))
    const_bg        = float(_pick(sample_bg,   "const_background",common.get("background", 6.0)))

    sim_cfg = PALSSimulationConfig(
        tau_grid=tau_grid,
        sim_smoothness=sim_smoothness,
        counts_in_spectrum=counts,
        const_background=const_bg,
        tau_mean_sim=means,
        tau_fwhm_sim=fwhms,
        Int_mean_sim=intensities,
        seed=int(sample["seed"]) if sample.get("seed") is not None else None,
    )
    data_cfg = PALSDataConfig(
        psperchannel=psperchannel,
        data_end=data_end,
    )
    return pySimulate(sim_cfg, data_cfg, resolution), tau_grid


def _resolution_variants(common: dict) -> list[tuple[str, dict | None]]:
    """Phase 5: expand the common resolution preset into swept IRF variants.

    Returns [(tag, irf_dict), ...] — or [("", None)] when the sweep is off so
    callers can always loop. The tag is underscore-free (it is appended to the
    sample *name*, and prepare_batch_data splits filenames on '_').
    """
    rs = common.get("resolution_sweep") or {}
    if not rs.get("enabled"):
        return [("", None)]

    from pymelt_gui.adapters.resolution_sweep import (
        irf_variants, resolve_values, validate)
    from pymelt_gui.resolutions_store import get_all

    key = str(common.get("resolution_key", "RESOLUTION_10keV"))
    presets = get_all()
    if key not in presets:
        raise ValueError(f"unknown resolution_key: {key}")
    field = str(rs.get("field", "FWHM"))
    try:
        index = int(rs.get("index", 0) or 0)
    except (TypeError, ValueError):
        raise ValueError("resolution sweep: index must be an integer")
    validate(field, index, presets[key], key)
    values = resolve_values(field, rs)
    return [
        (f"-{field}{index}-{v:g}", irf)
        for v, irf in irf_variants(presets[key], field, index, values)
    ]


def _decimate(arr: np.ndarray, target: int = 2000) -> np.ndarray:
    if len(arr) <= target:
        return arr
    step = max(1, len(arr) // target)
    return arr[::step]


def _parse_payload(payload: dict) -> tuple[dict, list[dict]]:
    """Validates and returns (common, samples)."""
    common = payload.get("common")
    samples = payload.get("samples")
    if not isinstance(common, dict):
        raise ValueError("'common' missing or not an object")
    if not isinstance(samples, list) or not samples:
        raise ValueError("'samples' is empty — add at least one sample")
    for i, s in enumerate(samples):
        if "name" not in s:
            raise ValueError(f"sample {i}: missing 'name'")
        _validate_components(s.get("components", []), i)
        # Phase 10: defense-in-depth field/pair validation. Mirrors the
        # client-side validator; bad input never reaches pySimulate.
        errs = hard_validate_sim_payload(s, common)
        if errs:
            raise ValueError(f"sample {i} ({s['name']}): " + "; ".join(errs))
    return common, samples


@bp.post("/run")
def run_simulation():
    payload = request.get_json(silent=True) or {}
    try:
        common, samples = _parse_payload(payload)
        variants = _resolution_variants(common)
    except (KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    results: list[dict[str, Any]] = []

    try:
        for sample in samples:
            for tag, irf in variants:
                sim, tau_grid = _run_one(common, sample, resolution_override=irf)
                n_ch = len(sim.spectrum)

                # Use the sample's own psperchannel for its time axis.
                sd = sample.get("data") or {}
                psperchannel = float(sd.get("psperchannel", common.get("psperchannel", 3.0)))

                channels = np.arange(n_ch)
                x_full = channels * psperchannel
                x_dec = _decimate(x_full).tolist()
                y_dec = _decimate(sim.spectrum).tolist()

                # Long-tau label = last component's mean — used by the UI for the
                # sample-list secondary label.
                long_tau = float(sample["components"][-1]["mean"])

                results.append({
                    "name": str(sample["name"]) + tag,
                    "seed": int(sample["seed"]) if sample.get("seed") is not None else None,
                    "long_tau": long_tau,
                    "total_counts": int(np.round(float(np.sum(sim.spectrum)))),
                    "peak_idx": int(np.argmax(sim.spectrum)),
                    "tau_grid": tau_grid.tolist(),
                    "target_lt": sim.normalized_target_distribution.tolist(),
                    "spectrum_x": x_dec,
                    "spectrum_y": y_dec,
                })
    except Exception as exc:
        return jsonify({"error": f"simulation failed: {exc}"}), 500

    return jsonify({"results": results})


@bp.post("/save")
def save_simulation():
    """Re-run and write .dat files in the simulate_spectra.ipynb format.

    Filename layout:   1_{name}_{energy_label}_seed{n}.dat
    Header (line 1):   stem of the filename above
    Body:              one integer count per channel
    """
    payload = request.get_json(silent=True) or {}
    try:
        common, samples = _parse_payload(payload)
        variants = _resolution_variants(common)
        output_dir_str = str(common.get("output_dir", "")).strip()
        if not output_dir_str:
            raise ValueError("output_dir is empty")
        energy_label = str(common.get("energy_label", "")).strip()
        if not energy_label:
            raise ValueError("energy_label is empty")
    except (KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    output_dir = Path(output_dir_str).expanduser()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return jsonify({"error": f"cannot create output dir: {exc}"}), 400

    written: list[str] = []
    try:
        for sample in samples:
            for tag, irf in variants:
                sim, _ = _run_one(common, sample, resolution_override=irf)
                counts = np.maximum(np.rint(sim.spectrum).astype(int), 0)

                seed = sample.get("seed")
                # The IRF tag lives inside the sample-name part (no underscores)
                # so prepare_batch_data still parses {n}_{sample}_{energy}_seed{s}.
                fname = f"1_{sample['name']}{tag}_{energy_label}_seed{seed}.dat"
                path = output_dir / fname
                with path.open("w", encoding="utf-8") as fh:
                    fh.write(path.stem + "\n")
                    for c in counts:
                        fh.write(f"{int(c)}\n")
                written.append(str(path))
    except Exception as exc:
        return jsonify({"error": f"save failed: {exc}"}), 500

    return jsonify({
        "written": written,
        "dir": str(output_dir.resolve()),
        "count": len(written),
    })
