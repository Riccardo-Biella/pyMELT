"""Sweep payload -> list of (MELTConfig, param_dict, folder_path) combos.

Cartesian product semantics match `batch_runner.create_combinations()`:
- Each axis declared in `sweep` is enumerated with the scale from
  `PARAM_DEFINITIONS` (log for cutoff, linear for binning, …).
- For each combo, the file's pinned MELT/data values are overridden by the
  swept values, then `melt_config_from_payload` builds the full MELTConfig.
- Outer loop is `files`; inner loop is the sweep Cartesian product. With no
  enabled sweep axes the product is `[()]` so the result is one combo per file
  (i.e. multi-file batch run with no axis sweep).

The shape of each `param_dict` matches phase 4's adapter so GUI sweep entries
collide with single-shot entries and with notebook sweeps that pin the same 7
axes (name_file + Ntau + cutoff + cutoff_chi2 + entweight_start + entweight_end
+ binning).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from batch_params import PARAM_DEFINITIONS  # type: ignore

from pymelt_gui.adapters.melt_config import (
    CANONICAL_HASH_KEYS,
    AdapterError,
    melt_config_from_payload,
)

# Routing table: which sub-dict a sweep axis name lives in inside file payload.
_MELT_KEYS = {"Ntau", "cutoff", "entweight_start", "entweight_end", "cutoff_chi2"}
_DATA_KEYS = {"binning", "stop_data", "left_of_max", "left_of_max_t0", "psperchannel"}
_BG_KEYS   = {"start_bg", "stop_bg"}


def _parse_list_values(raw: Any) -> list[float]:
    """Accepts a comma-separated string or a JSON array; returns a list of floats.

    Trims whitespace, swaps `,` for `.` only when it's clearly the decimal
    separator (single dot inside a token, no commas separating values).
    Mostly: split on commas, parse each token.
    """
    if isinstance(raw, (list, tuple)):
        return [float(str(v).strip().replace(",", ".")) for v in raw if str(v).strip()]
    if not isinstance(raw, str):
        raise AdapterError(f"sweep list values must be a comma-separated string or list, got {type(raw).__name__}")
    # Split on commas; for "1,5" (european decimal) the user should use "." but
    # we handle the simple case where it's clearly a list.
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    out = []
    for p in parts:
        # Normalize decimal-comma only inside a single value (no other commas).
        # In a comma-separated context, swapping , -> . is the right call:
        # the splitting already consumed the value separators.
        try:
            out.append(float(p))
        except ValueError:
            try:
                out.append(float(p.replace(",", ".")))
            except ValueError:
                raise AdapterError(f"sweep value '{p}' is not a number")
    return out


def _resolve_axis(key: str, axis_def: dict) -> list:
    """Resolve a single sweep axis to a list of typed values.

    Range mode uses the scale + dtype from PARAM_DEFINITIONS. List mode parses
    comma-separated values and applies the dtype.
    """
    if key in PARAM_DEFINITIONS:
        _, scale, dtype = PARAM_DEFINITIONS[key]
    else:
        scale, dtype = "linear", float

    mode = axis_def.get("mode", "range")
    if mode == "range":
        try:
            start = float(axis_def["start"])
            stop  = float(axis_def["stop"])
            n     = int(axis_def["n"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError(f"sweep axis {key}: range needs start/stop/n ({exc})")
        if n < 1:
            raise AdapterError(f"sweep axis {key}: n must be >= 1")
        if scale == "log":
            if start <= 0 or stop <= 0:
                raise AdapterError(f"sweep axis {key}: log-scale needs positive bounds")
            values = np.geomspace(start, stop, n)
        else:
            values = np.linspace(start, stop, n)
        return [dtype(v) for v in values]
    elif mode == "list":
        values = _parse_list_values(axis_def.get("values", ""))
        if not values:
            raise AdapterError(f"sweep axis {key}: list is empty")
        return [dtype(v) for v in values]
    else:
        raise AdapterError(f"sweep axis {key}: unknown mode '{mode}'")


def _apply_override(file_payload: dict, overrides: dict) -> dict:
    """Returns a deep-ish copy of file_payload with sweep overrides routed to
    the right sub-dict (data / melt / background)."""
    new_data = dict(file_payload.get("data") or {})
    new_melt = dict(file_payload.get("melt") or {})
    new_bg   = dict(file_payload.get("background") or {})
    for k, v in overrides.items():
        if k in _MELT_KEYS:
            new_melt[k] = v
        elif k in _DATA_KEYS:
            new_data[k] = v
        elif k in _BG_KEYS:
            new_bg[k] = v
        else:
            raise AdapterError(f"unknown sweep axis '{k}' (not in MELT/data/bg keys)")
    return {**file_payload, "data": new_data, "melt": new_melt, "background": new_bg}


def build_sweep_combinations(payload: dict) -> list[tuple]:
    """Returns a list of (MELTConfig, param_dict, folder_path) ready for the
    worker. Always returns at least one entry per file (with no axes).
    """
    folder = str(payload.get("folder") or "").strip()
    if not folder:
        raise AdapterError("payload: folder is empty")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise AdapterError("payload: 'files' must be a non-empty list")

    sweep_def = payload.get("sweep") or {}
    enabled = {k: v for k, v in sweep_def.items() if v.get("enabled")}

    axes: list[tuple[str, list]] = []
    for key, axis_def in enabled.items():
        axes.append((key, _resolve_axis(key, axis_def)))

    axis_keys = [a[0] for a in axes]
    axis_lists = [a[1] for a in axes]
    sweep_combos = list(itertools.product(*axis_lists)) if axes else [()]

    # Phase 3: any swept axis that isn't one of the canonical 7 hash keys
    # (e.g. stop_data, left_of_max, start_bg) must widen the cache namespace,
    # else every combo for that axis collides to the same .npz.
    extra_hash_keys = {k for k in axis_keys if k not in CANONICAL_HASH_KEYS}

    # Phase 5: resolution sweeping — one IRF variant per swept scalar value,
    # multiplied into the product (files × scalar-combos × IRF-variants). The
    # swept scalar is applied to *each file's own* base preset (different
    # energies use different IRFs), validated per file before anything runs.
    res_sweep = payload.get("resolution_sweep") or {}
    res_enabled = bool(res_sweep.get("enabled"))
    res_field, res_index, res_values, res_key_name = "", 0, [], ""
    presets: dict = {}
    if res_enabled:
        from pymelt_gui.adapters.resolution_sweep import (
            hash_key, irf_variants, resolve_values, validate)
        from pymelt_gui.resolutions_store import get_all
        presets = get_all()
        res_field = str(res_sweep.get("field", "FWHM"))
        try:
            res_index = int(res_sweep.get("index", 0) or 0)
        except (TypeError, ValueError):
            raise AdapterError("resolution sweep: index must be an integer")
        res_values = resolve_values(res_field, res_sweep)
        res_key_name = hash_key(res_field, res_index)

    combinations: list[tuple] = []
    for file_payload in files:
        if "name" not in file_payload:
            raise AdapterError("each file payload must carry 'name'")

        if res_enabled:
            fkey = str(file_payload.get("resolution_key", ""))
            if fkey not in presets:
                raise AdapterError(
                    f"{file_payload['name']}: unknown resolution_key '{fkey}'")
            validate(res_field, res_index, presets[fkey], fkey)
            variants = irf_variants(presets[fkey], res_field, res_index, res_values)
        else:
            variants = [(None, None)]

        for combo_values in sweep_combos:
            overrides = dict(zip(axis_keys, combo_values))
            mod_file = _apply_override(file_payload, overrides)
            sub_payload = {"folder": folder, "file": mod_file}
            for res_value, irf_dict in variants:
                cfg, param_dict, _ = melt_config_from_payload(
                    sub_payload,
                    extra_hash_keys=extra_hash_keys,
                    resolution_override=irf_dict,
                    resolution_hash=(
                        {res_key_name: res_value} if irf_dict is not None else None),
                )
                combinations.append((cfg, param_dict, folder))

    return combinations
