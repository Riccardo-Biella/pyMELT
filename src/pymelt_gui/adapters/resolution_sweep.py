"""Resolution sweeping (phase 5) — GUI-layer only.

A `ResolutionFunction` is just `{n_gauss, FWHM[], intensity[], shift[]}`
(src/core/data_classes.py) and is already constructed from preset dicts by
`resolutions_store`. "Sweeping" the IRF therefore needs no src/core or
src/batch change: clone the base preset dict, overwrite one scalar
(`dict[field][index]`), and build one IRF per value.

Cache-key rule (mirrors phase 3's "hash only what's swept"): the swept scalar
enters the param_dict as `res_<field>_<index>` (e.g. `res_FWHM_0 = 185.9`)
**only when the resolution sweep is enabled**, so ordinary runs keep the
canonical hash and reuse existing .npz. A scalar (not a blob) is stored so
`build_params_effect` can colour by it with no builder change.

Payload block (shared by /api/batch/sweep and /api/simulate/run|save):

    "resolution_sweep": { "enabled": true, "field": "FWHM", "index": 0,
                          "mode": "range"|"list",
                          "start": .., "stop": .., "n": ..,   # range
                          "values": "180, 190, 200" }          # list
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pymelt_gui.adapters.melt_config import AdapterError

FIELDS = ("FWHM", "intensity", "shift")


def hash_key(field: str, index: int) -> str:
    """The param_dict key carrying the swept scalar, e.g. 'res_FWHM_0'."""
    return f"res_{field}_{index}"


def validate(field: str, index: int, base_preset: dict, preset_key: str = "?") -> None:
    """Fail fast (before any pyMELT run) on a bad field / Gaussian index.

    Called once per file at submit time so a preset with fewer Gaussians than
    `index` rejects the whole sweep with a per-file message instead of
    erroring mid-sweep.
    """
    if field not in FIELDS:
        raise AdapterError(
            f"resolution sweep: field must be one of {'/'.join(FIELDS)}, got '{field}'")
    try:
        n = int(base_preset.get("n_gauss", 0))
    except (TypeError, ValueError):
        n = 0
    if not (0 <= int(index) < n):
        raise AdapterError(
            f"resolution sweep: gaussian index {index} out of range for "
            f"{preset_key} (n_gauss={n})")


def resolve_values(field: str, sweep_def: dict) -> list[float]:
    """Resolve the swept scalar values. Range is linear (FWHM/intensity/shift
    have no PARAM_DEFINITIONS entry; use list mode for custom spacing)."""
    mode = sweep_def.get("mode", "range")
    if mode == "range":
        try:
            start = float(sweep_def["start"])
            stop = float(sweep_def["stop"])
            n = int(sweep_def["n"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError(f"resolution sweep: range needs start/stop/n ({exc})")
        if n < 1:
            raise AdapterError("resolution sweep: n must be >= 1")
        values = [float(v) for v in np.linspace(start, stop, n)]
    elif mode == "list":
        # Lazy import avoids a module-level cycle (sweep.py imports this module).
        from pymelt_gui.adapters.sweep import _parse_list_values
        values = _parse_list_values(sweep_def.get("values", ""))
        if not values:
            raise AdapterError("resolution sweep: list is empty")
    else:
        raise AdapterError(f"resolution sweep: unknown mode '{mode}'")

    if field == "FWHM" and any(v <= 0 for v in values):
        raise AdapterError("resolution sweep: FWHM values must be > 0")
    if field == "intensity" and any(v < 0 for v in values):
        raise AdapterError("resolution sweep: intensity values must be >= 0")
    return values


def irf_variants(
    base_preset: dict, field: str, index: int, values: list[float],
) -> list[tuple[float, dict]]:
    """Clone `base_preset` once per value, overwriting `[field][index]`.

    Returns [(value, irf_dict), ...] — the dicts are plain
    {n_gauss, FWHM, intensity, shift} ready for ResolutionFunction(**...).
    """
    out: list[tuple[float, dict]] = []
    for v in values:
        d = {
            "n_gauss": int(base_preset["n_gauss"]),
            "FWHM": [float(x) for x in base_preset["FWHM"]],
            "intensity": [float(x) for x in base_preset["intensity"]],
            "shift": [float(x) for x in base_preset["shift"]],
        }
        d[field][int(index)] = float(v)
        out.append((float(v), d))
    return out


def irf_from_dict(d: dict) -> Any:
    """Construct the core ResolutionFunction from an irf dict."""
    from data_classes import ResolutionFunction  # type: ignore

    return ResolutionFunction(
        n_gauss=int(d["n_gauss"]),
        FWHM=d["FWHM"],
        intensity=d["intensity"],
        shift=d["shift"],
    )
