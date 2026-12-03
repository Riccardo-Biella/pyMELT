"""Plot endpoints.

  POST /api/plot/distribution  -> Plotly figure + components table for one entry
  POST /api/plot/fits          -> 2×2 fit diagnostics Plotly figure for one entry
  POST /api/plot/decoupled     -> overlay lt curves from multiple cached entries
  POST /api/plot/variants      -> comparable cache variants for selected files

Each endpoint takes a JSON payload that names the cached entries to plot. The
hot path is a numpy load + a Plotly dict — no pyMELT runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from flask import Blueprint, jsonify, request

from pymelt_gui.adapters.plotly_builders import (
    build_decoupled_comparison,
    build_fit_diagnostics,
    build_lifetime_distribution,
    build_params_effect,
    build_vs_property,
)
from pymelt_gui.adapters.comparison_variants import discover_comparison_variants
from pymelt_gui.config import CACHE_ROOT
from pymelt_gui.sidecar import get_maxent_failures

bp = Blueprint("api_plot", __name__, url_prefix="/api/plot")


def _load_entry(param_hash: str) -> dict | None:
    path = CACHE_ROOT / f"{param_hash}.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    out: dict = {}
    for k in ("tau", "lt", "lt_maxEnt", "D", "MOD", "chi2save", "convsave",
              "lt_intensities", "lt_taumeans", "lt_errors", "lt_widths"):
        if k in data:
            out[k] = data[k]
    out["counts"] = int(data["counts"]) if "counts" in data else 0
    out["bg"] = float(data["bg"]) if "bg" in data else 0.0
    out["psperchannel"] = float(data["psperchannel"]) if "psperchannel" in data else 1.0
    if "params" in data:
        try:
            params = json.loads(str(data["params"]))
            out["params"] = params
            out["name"] = params.get("name_file", "")
        except (json.JSONDecodeError, TypeError):
            pass
    return out


def _load_manifest_entries() -> list[dict]:
    """Read valid manifest rows whose referenced cache files still exist."""
    path = CACHE_ROOT / "manifest.json"
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(raw, list):
        return []

    rows: list[dict] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        cache_file = row.get("file")
        if not isinstance(cache_file, str) or Path(cache_file).name != cache_file:
            continue
        if not (CACHE_ROOT / cache_file).is_file():
            continue
        rows.append(row)
    return rows


@bp.post("/distribution")
def plot_distribution():
    payload = request.get_json(silent=True) or {}
    param_hash = payload.get("param_hash")
    if not param_hash:
        return jsonify({"error": "missing 'param_hash'"}), 400
    entry = _load_entry(str(param_hash))
    if entry is None:
        return jsonify({"error": f"no cached entry for hash {param_hash}"}), 404
    title = payload.get("title") or entry.get("name") or "Lifetime distribution"
    fig, table = build_lifetime_distribution(
        entry,
        title=title,
        draw_fits=bool(payload.get("draw_fits", True)),
        annotate_peaks=bool(payload.get("annotate_peaks", False)),
        styles=payload.get("styles") or None,
    )
    return jsonify({"figure": fig, "components": table})


@bp.post("/fits")
def plot_fits_endpoint():
    payload = request.get_json(silent=True) or {}
    param_hash = payload.get("param_hash")
    if not param_hash:
        return jsonify({"error": "missing 'param_hash'"}), 400
    entry = _load_entry(str(param_hash))
    if entry is None:
        return jsonify({"error": f"no cached entry for hash {param_hash}"}), 404
    if "D" not in entry or "MOD" not in entry:
        return jsonify({"error": "cached entry has no D/MOD arrays (run pre-dates phase 4)"}), 400
    fig = build_fit_diagnostics(entry, title=entry.get("name") or "Fit diagnostics")
    return jsonify({"figure": fig})


@bp.post("/decoupled")
def plot_decoupled_endpoint():
    """Overlay lt curves from N cached entries.

    Payload: {"param_hashes": ["<sha>", "<sha>", ...], "labels": ["...", ...]}
    """
    payload = request.get_json(silent=True) or {}
    hashes = payload.get("param_hashes") or []
    if not isinstance(hashes, list) or not hashes:
        return jsonify({"error": "'param_hashes' must be a non-empty list"}), 400
    entries = []
    labels = []
    given_labels = payload.get("labels")
    for i, h in enumerate(hashes):
        e = _load_entry(str(h))
        if e is None:
            continue
        entries.append(e)
        if given_labels and i < len(given_labels):
            labels.append(str(given_labels[i]))
        else:
            labels.append(e.get("name") or str(h)[:8])
    if not entries:
        return jsonify({"error": "no cached entries matched"}), 404
    fig = build_decoupled_comparison(entries, labels=labels,
                                     title=payload.get("title") or None,
                                     styles=payload.get("styles") or None)
    return jsonify({"figure": fig})


@bp.post("/variants")
def plot_variants_endpoint():
    """Return scientifically comparable cache variants for selected files.

    Variant identity is derived from the complete cached parameter dictionary
    except ``name_file``. Only metadata is read; no MELT calculation runs.
    """
    payload = request.get_json(silent=True) or {}
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        return jsonify({"error": "'files' must be a non-empty list"}), 400
    names = [str(name) for name in files if str(name).strip()]
    if not names:
        return jsonify({"error": "'files' must contain at least one filename"}), 400

    result = discover_comparison_variants(
        _load_manifest_entries(),
        names,
        failed_hashes=get_maxent_failures(),
    )
    return jsonify(result)


@bp.post("/params_effect")
def plot_params_effect_endpoint():
    """Effect of a swept parameter on one sample's lifetime distribution.

    Payload: {
      "param_hashes": [...],          # cached entries from the sweep
      "sample":       "SAMPLE-A",     # sample to filter on (matches name_file prefix)
      "parameter":    "cutoff",       # swept parameter to colour by
      "title":        "...",          # optional
    }
    """
    payload = request.get_json(silent=True) or {}
    hashes = payload.get("param_hashes") or []
    sample = payload.get("sample")
    parameter = payload.get("parameter")
    if not isinstance(hashes, list) or not hashes:
        return jsonify({"error": "'param_hashes' must be a non-empty list"}), 400
    if not sample or not parameter:
        return jsonify({"error": "'sample' and 'parameter' are required"}), 400
    entries = []
    for h in hashes:
        e = _load_entry(str(h))
        if e is not None:
            entries.append(e)
    if not entries:
        return jsonify({"error": "no cached entries matched"}), 404
    fig = build_params_effect(entries, sample=str(sample),
                              parameter=str(parameter),
                              title=payload.get("title") or None)
    return jsonify({"figure": fig})


@bp.post("/vs_property")
def plot_vs_property_endpoint():
    """Per-component (tau, intensity) vs an external numeric property.

    Payload: {
      "param_hashes":    [...],
      "sample_property": {"SAMPLE-A": 1200, "SAMPLE-B": 1500, ...},
      "x_label":         "Thickness (nm)",
      "title":           "..." (optional)
    }
    """
    payload = request.get_json(silent=True) or {}
    hashes = payload.get("param_hashes") or []
    sample_property_raw = payload.get("sample_property") or {}
    x_label = str(payload.get("x_label") or "Property")
    if not isinstance(hashes, list) or not hashes:
        return jsonify({"error": "'param_hashes' must be a non-empty list"}), 400
    if not isinstance(sample_property_raw, dict) or not sample_property_raw:
        return jsonify({"error": "'sample_property' must be a non-empty dict {sample: value}"}), 400
    try:
        sample_property = {str(k): float(v) for k, v in sample_property_raw.items()}
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"sample_property values must be numeric: {exc}"}), 400
    entries = []
    for h in hashes:
        e = _load_entry(str(h))
        if e is not None:
            entries.append(e)
    if not entries:
        return jsonify({"error": "no cached entries matched"}), 404
    fig = build_vs_property(entries, sample_property=sample_property,
                            x_label=x_label, title=payload.get("title") or None,
                            styles=payload.get("styles") or None)
    return jsonify({"figure": fig})
