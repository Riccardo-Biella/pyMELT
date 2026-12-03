"""Resolution presets — GUI override layer over `batch_params.RESOLUTION_REGISTRY`.

`src/pymelt_gui/resolutions.json` is a writable repo file that, when present,
overrides the hard-coded `RESOLUTION_REGISTRY` from
[src/batch/batch_params.py](src/batch/batch_params.py). On first launch the file
is missing and the registry is the source of truth; after the first edit via
the GUI, the JSON wins.

Both the GUI and the run-time adapters (`adapters/melt_config.py`,
`routes/api_simulate.py`) go through `get_resolution_function(key)` so edits in
the UI take effect on the next run with no restart.

File shape:

  {
    "version": 1,
    "presets": {
      "RESOLUTION_10keV": {"n_gauss": 2, "FWHM": [...], "intensity": [...], "shift": [...]},
      ...
    }
  }

Written atomically (tmp + os.replace), same pattern as `sidecar.py`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from data_classes import ResolutionFunction  # type: ignore

_FILE_VERSION = 1
_RESOLUTIONS_FILE = Path(__file__).resolve().parent / "resolutions.json"


# --- internal helpers ------------------------------------------------------


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _seed_from_registry() -> dict:
    """Snapshot the in-code RESOLUTION_REGISTRY into the JSON shape.

    Imported lazily so the import side-effect of `batch_params.py` doesn't
    run unless seeding is actually needed.
    """
    from batch_params import RESOLUTION_REGISTRY  # type: ignore

    presets: dict[str, dict] = {}
    for key, rf in RESOLUTION_REGISTRY.items():
        presets[key] = _resolution_function_to_dict(rf)
    return {"version": _FILE_VERSION, "presets": presets}


def _resolution_function_to_dict(rf: ResolutionFunction) -> dict:
    return {
        "n_gauss": int(rf.n_gauss),
        "FWHM": [float(x) for x in rf.FWHM],
        "intensity": [float(x) for x in rf.intensity],
        "shift": [float(x) for x in rf.shift],
    }


def _validate_preset(payload: dict) -> dict:
    """Coerce + check one preset dict; raise ValueError on bad input."""
    if not isinstance(payload, dict):
        raise ValueError("preset must be an object")
    try:
        n = int(payload["n_gauss"])
        fwhm = [float(x) for x in payload["FWHM"]]
        intensity = [float(x) for x in payload["intensity"]]
        shift = [float(x) for x in payload["shift"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"preset shape invalid: {exc}")
    if n < 1:
        raise ValueError("n_gauss must be >= 1")
    if not (len(fwhm) == len(intensity) == len(shift) == n):
        raise ValueError(
            f"FWHM/intensity/shift lengths ({len(fwhm)}/{len(intensity)}/{len(shift)}) "
            f"must all equal n_gauss ({n})"
        )
    if any(v <= 0 for v in fwhm):
        raise ValueError("FWHM values must be positive")
    if any(v < 0 for v in intensity):
        raise ValueError("intensity values must be non-negative")
    return {
        "n_gauss": n,
        "FWHM": fwhm,
        "intensity": intensity,
        "shift": shift,
    }


# --- public API ------------------------------------------------------------


def get_all() -> dict:
    """Returns `{key: {n_gauss, FWHM, intensity, shift}}` for every known preset.

    Reads from `resolutions.json`; falls back to the registry snapshot if the
    file is missing or unreadable. Does NOT write the file as a side-effect —
    seeding to disk only happens on the first explicit save/reset.
    """
    if _RESOLUTIONS_FILE.is_file():
        try:
            with _RESOLUTIONS_FILE.open("r", encoding="utf-8") as fh:
                blob = json.load(fh)
            presets = blob.get("presets") if isinstance(blob, dict) else None
            if isinstance(presets, dict):
                return {k: _validate_preset(v) for k, v in presets.items()}
        except (json.JSONDecodeError, OSError, ValueError):
            pass
    return _seed_from_registry()["presets"]


def get_resolution_function(key: str) -> ResolutionFunction:
    """Returns the override or the registry default; raises KeyError if neither has it."""
    presets = get_all()
    if key in presets:
        p = presets[key]
        return ResolutionFunction(
            n_gauss=p["n_gauss"],
            FWHM=p["FWHM"],
            intensity=p["intensity"],
            shift=p["shift"],
        )
    # Fall back to the registry directly. Useful only if `get_all` somehow
    # filtered it out (shouldn't happen, but defensive).
    from batch_params import RESOLUTION_REGISTRY  # type: ignore

    if key in RESOLUTION_REGISTRY:
        return RESOLUTION_REGISTRY[key]
    raise KeyError(f"unknown resolution_key: {key}")


def replace_all(presets: dict) -> dict:
    """Validate + atomically replace the whole presets dict. Returns the saved blob."""
    if not isinstance(presets, dict) or not presets:
        raise ValueError("presets must be a non-empty object")
    validated = {str(k): _validate_preset(v) for k, v in presets.items()}
    blob = {"version": _FILE_VERSION, "presets": validated}
    _atomic_write_json(_RESOLUTIONS_FILE, blob)
    return blob


def reset_to_registry() -> dict:
    """Overwrite `resolutions.json` with the in-code RESOLUTION_REGISTRY snapshot."""
    blob = _seed_from_registry()
    _atomic_write_json(_RESOLUTIONS_FILE, blob)
    return blob
