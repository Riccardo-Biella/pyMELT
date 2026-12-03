"""Session config + resolution presets (phase 8).

Two responsibilities:

  Session save/load — save/load is mostly client-side (Alpine state → JSON
  blob in the browser, downloaded via the same `triggerDownload` helper as
  exports). The server only validates the blob shape on load:

    GET  /api/config/defaults     → factory-reset session JSON
    POST /api/config/validate     → echo back the (validated) blob, or 400

  Resolution presets — CRUD over `src/pymelt_gui/resolutions.json`. The file
  shape is `{version, presets: {key: {n_gauss, FWHM, intensity, shift}}}`.
  Adapters (`adapters/melt_config.py`, `routes/api_simulate.py`) read through
  `resolutions_store.get_resolution_function(key)` so edits here take effect
  on the next run with no restart:

    GET    /api/resolutions       → current presets dict
    POST   /api/resolutions       → replace ALL presets (atomic write)
    POST   /api/resolutions/reset → re-seed from batch_params.RESOLUTION_REGISTRY
"""

from __future__ import annotations

from typing import Any

from flask import Blueprint, jsonify, request

from pymelt_gui import resolutions_store
from pymelt_gui.validation import rules_payload

bp = Blueprint("api_config", __name__, url_prefix="/api")


# --- Session config --------------------------------------------------------

_SESSION_VERSION = 1

# Top-level keys we accept in a session blob. Everything else is dropped on
# validate so a malformed/extra field can't end up in the Alpine state.
_SESSION_KEYS = {
    "version",
    "dataSource",
    "activeTopTab",
    "activeBottomTab",
    "activePlotKind",
    "folderPath",
    "files",
    "selectedFileIdx",
    "annotatePeaks",
    "comparison",
    "batchMode",
    "sweepMode",
    "sweepAxes",
    "resolutionSweep",
    "paramsEffectChoice",
    "vsPropertyMap",
    "energies",
    "sim",
}


def _default_session() -> dict:
    """The 'factory reset' session blob. Matches the Alpine defaults in app.js."""
    return {
        "version": _SESSION_VERSION,
        "dataSource": "experimental",
        "activeTopTab": "data",
        "activeBottomTab": "melt",
        "activePlotKind": "raw",
        "folderPath": "",
        "files": [],
        "selectedFileIdx": -1,
        "annotatePeaks": False,
        "comparison": {"mode": "current", "variantId": ""},
        "batchMode": {"enabled": False},
        "sweepMode": {"enabled": False},
        "sweepAxes": {},
        "resolutionSweep": {
            "enabled": False, "field": "FWHM", "index": 0,
            "mode": "range", "start": "150", "stop": "250", "n": "3", "values": "",
        },
        "paramsEffectChoice": {"sample": "", "parameter": ""},
        "vsPropertyMap": "",
        "energies": [
            {"key": "4", "label": "4 keV", "enabled": True},
            {"key": "10", "label": "10 keV", "enabled": True},
            {"key": "12", "label": "12 keV", "enabled": True},
            {"key": "16", "label": "16 keV", "enabled": True},
        ],
        "sim": None,
    }


def _validate_session(blob: Any) -> dict:
    """Light validation — drops unknown keys, type-checks the ones we care about.

    The full Alpine schema is too organic to validate exhaustively; we just
    guard against the common failure modes (non-object root, missing version,
    wrong types on the top-level keys). Anything finer is the client's job.
    """
    if not isinstance(blob, dict):
        raise ValueError("session config must be a JSON object")
    out: dict[str, Any] = {"version": _SESSION_VERSION}
    for k, v in blob.items():
        if k not in _SESSION_KEYS:
            continue
        out[k] = v
    # Type sanity checks on the load-bearing fields. The frontend tolerates
    # missing keys (falls back to defaults), so we don't require everything.
    if "files" in out and not isinstance(out["files"], list):
        raise ValueError("'files' must be a list")
    if "energies" in out and not isinstance(out["energies"], list):
        raise ValueError("'energies' must be a list")
    if "comparison" in out and not isinstance(out["comparison"], dict):
        raise ValueError("'comparison' must be an object")
    if "batchMode" in out and not isinstance(out["batchMode"], dict):
        raise ValueError("'batchMode' must be an object")
    if "sweepMode" in out and not isinstance(out["sweepMode"], dict):
        raise ValueError("'sweepMode' must be an object")
    if "sweepAxes" in out and not isinstance(out["sweepAxes"], dict):
        raise ValueError("'sweepAxes' must be an object")
    return out


@bp.get("/config/defaults")
def config_defaults():
    return jsonify(_default_session())


@bp.post("/config/validate")
def config_validate():
    payload = request.get_json(silent=True)
    try:
        out = _validate_session(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(out)


# --- Resolution presets ----------------------------------------------------

@bp.get("/resolutions")
def resolutions_get():
    """Returns `{presets: {key: {n_gauss, FWHM, intensity, shift}}}`.

    Reads from `resolutions.json` if present, else falls back to the
    in-code `RESOLUTION_REGISTRY` snapshot.
    """
    try:
        presets = resolutions_store.get_all()
    except Exception as exc:
        return jsonify({"error": f"failed to read presets: {exc}"}), 500
    return jsonify({"presets": presets})


@bp.post("/resolutions")
def resolutions_replace():
    """Replace ALL presets atomically.

    Body: `{presets: {key: {n_gauss, FWHM, intensity, shift}, ...}}`.
    Validates each entry; on success writes `resolutions.json` and returns
    the saved blob. On any single bad entry, nothing is written.
    """
    payload = request.get_json(silent=True) or {}
    presets = payload.get("presets")
    if not isinstance(presets, dict):
        return jsonify({"error": "missing 'presets' object"}), 400
    try:
        blob = resolutions_store.replace_all(presets)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except OSError as exc:
        return jsonify({"error": f"write failed: {exc}"}), 500
    return jsonify(blob)


@bp.post("/resolutions/reset")
def resolutions_reset():
    """Re-seed `resolutions.json` from `batch_params.RESOLUTION_REGISTRY`."""
    try:
        blob = resolutions_store.reset_to_registry()
    except OSError as exc:
        return jsonify({"error": f"write failed: {exc}"}), 500
    return jsonify(blob)


# --- Validation rules (phase 10) ------------------------------------------

@bp.get("/validation/rules")
def validation_rules():
    """Returns `{fields: {...}, pairs: [...]}` — see pymelt_gui.validation."""
    return jsonify(rules_payload())


# --- Settings panel (phase 6) ---------------------------------------------

@bp.get("/settings/info")
def settings_info():
    """Folder paths + version for the Settings panel (read-only)."""
    import importlib.metadata as _meta

    from pymelt_gui.config import CACHE_ROOT, DATA_ROOT, PLOT_ROOT, REPO_ROOT

    try:
        version = _meta.version("pymelt-gui")
    except Exception:
        version = "dev"

    def _info(p):
        return {"path": str(p), "exists": p.exists()}

    return jsonify({
        "version": version,
        "repo_root": str(REPO_ROOT),
        "paths": {
            "data": _info(DATA_ROOT),
            "cache": _info(CACHE_ROOT),
            "plots": _info(PLOT_ROOT),
        },
    })


@bp.post("/settings/open_folder")
def settings_open_folder():
    """Open one of the known folders in the OS file browser (localhost only).

    Body: {"which": "data" | "cache" | "plots"}.
    """
    import os
    import subprocess
    import sys

    from pymelt_gui.config import CACHE_ROOT, DATA_ROOT, PLOT_ROOT

    which = str((request.get_json(silent=True) or {}).get("which", "")).strip()
    target = {"data": DATA_ROOT, "cache": CACHE_ROOT, "plots": PLOT_ROOT}.get(which)
    if target is None:
        return jsonify({"error": f"unknown folder '{which}'"}), 400
    if not target.exists():
        return jsonify({"error": f"folder does not exist: {target}"}), 404
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except Exception as exc:
        return jsonify({"error": f"could not open folder: {exc}"}), 500
    return jsonify({"ok": True, "opened": str(target)})
