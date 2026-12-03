"""Export endpoints (phase 7).

  POST /api/export/png               -> matplotlib PNG of the requested plot kind
  POST /api/export/pdf               -> matplotlib PDF (vector) of the requested plot kind
  POST /api/export/csv_distribution  -> CSV with tau + per-sample lt/lt_maxEnt columns
  POST /api/export/csv_components    -> CSV of the skew-normal components table
  POST /api/export/zip_npz           -> ZIP of the cached .npz files for the requested hashes

PNG/PDF call the matplotlib helpers in `batch_runner.py` server-side. We patch
`plt.savefig` to redirect into in-memory PNG+PDF BytesIO buffers (so the helper's
hard-coded `plt.savefig(plot_dir + filename)` doesn't pollute disk), and patch
`plt.show()` and `plt.close()` to no-ops so multi-figure helpers (plot_fits)
don't lose figures mid-loop. Restored on exit.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from contextlib import contextmanager, redirect_stdout
from datetime import datetime

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from flask import Blueprint, jsonify, request, send_file

from batch_runner import (
    peak_recognize,
    plot_and_print_lifetime_components,
    plot_decoupled_results,
    plot_fits,
    plot_lifetime_vs_property,
    plot_params_effect_for_single_sample,
)
from data_import import sample_from_filename
from pymelt_gui.config import CACHE_ROOT
from pymelt_gui.routes.api_plot import _load_entry

bp = Blueprint("api_export", __name__, url_prefix="/api/export")


_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

# Linestyle name → matplotlib linestyle. None means "no override".
_MPL_LINESTYLE = {
    "solid": "-",
    "dashed": "--",
    "dotted": ":",
    "dashdot": "-.",
}


def _colors_for(samples: list[str], styles: dict | None) -> list[str]:
    """Per-sample colour: style override → palette fallback (positional)."""
    out: list[str] = []
    for i, s in enumerate(samples):
        override = (styles or {}).get(s, {}).get("color") if styles else None
        out.append(override or _PALETTE[i % len(_PALETTE)])
    return out


def _linestyles_for(samples: list[str], styles: dict | None) -> list[str]:
    """Per-sample matplotlib linestyle; defaults to solid '-'."""
    out: list[str] = []
    for s in samples:
        override = (styles or {}).get(s, {}).get("linestyle") if styles else None
        out.append(_MPL_LINESTYLE.get(str(override), "-"))
    return out


# --- Matplotlib output capture --------------------------------------------

@contextmanager
def _capture_mpl():
    """Patch plt.savefig/show/close so every helper savefig call is captured
    into a list of {png, pdf} byte payloads instead of touching disk."""
    captured: list[dict[str, bytes]] = []
    orig_savefig = plt.savefig
    orig_show = plt.show
    orig_close = plt.close

    def fake_savefig(*args, **kwargs):
        fig = plt.gcf()
        bbox = kwargs.get("bbox_inches", "tight")
        dpi = kwargs.get("dpi", 300)
        png_buf = io.BytesIO()
        pdf_buf = io.BytesIO()
        fig.savefig(png_buf, format="png", dpi=dpi, bbox_inches=bbox)
        fig.savefig(pdf_buf, format="pdf", bbox_inches=bbox)
        captured.append({"png": png_buf.getvalue(), "pdf": pdf_buf.getvalue()})

    plt.savefig = fake_savefig
    plt.show = lambda *a, **k: None
    plt.close = lambda *a, **k: None
    try:
        yield captured
    finally:
        plt.savefig = orig_savefig
        plt.show = orig_show
        plt.close = orig_close
        for n in list(plt.get_fignums()):
            orig_close(n)


# --- Entry helpers ---------------------------------------------------------

def _entries_for(hashes: list[str]) -> list[dict]:
    out = []
    for h in hashes:
        e = _load_entry(str(h))
        if e is not None:
            out.append(e)
    return out


def _sample_from_entry(e: dict) -> str:
    name = (e.get("params") or {}).get("name_file", "")
    return sample_from_filename(name)


def _samples_in(entries: list[dict]) -> list[str]:
    seen: list[str] = []
    for e in entries:
        s = _sample_from_entry(e)
        if s and s not in seen:
            seen.append(s)
    return seen


def _dedupe_one_per_sample(entries: list[dict]) -> list[dict]:
    """The single-fig matplotlib helpers raise on duplicate samples. After a
    sweep we may have N entries per sample; keep the first per sample."""
    seen: dict[str, dict] = {}
    for e in entries:
        s = _sample_from_entry(e)
        if s and s not in seen:
            seen[s] = e
    return list(seen.values())


def _build_figure(kind: str, entries: list[dict], options: dict) -> None:
    """Dispatch to the matplotlib helper for the requested plot kind."""
    styles = options.get("styles") if isinstance(options.get("styles"), dict) else None

    if kind in ("distribution", "lifetime_components"):
        entries = _dedupe_one_per_sample(entries)
        samples = _samples_in(entries)
        colors = _colors_for(samples, styles)
        plot_and_print_lifetime_components(
            target_samples=samples, custom_colors=colors,
            entries=entries, plot_dir=".",
            title=options.get("title") or "Lifetime distribution",
        )
    elif kind == "decoupled":
        entries = _dedupe_one_per_sample(entries)
        samples = _samples_in(entries)
        colors = _colors_for(samples, styles)
        linestyles = _linestyles_for(samples, styles)
        plot_decoupled_results(
            target_samples=samples, custom_colors=colors,
            custom_linestyles=linestyles,
            entries=entries, plot_dir=".",
            title=options.get("title") or None,
        )
    elif kind == "fits":
        entries = _dedupe_one_per_sample(entries)
        samples = _samples_in(entries)
        plot_fits(target_samples=samples, entries=entries, plot_dir=".")
    elif kind in ("paramsEffect", "params_effect"):
        sample = options.get("sample")
        parameter = options.get("parameter")
        if not sample or not parameter:
            raise ValueError("paramsEffect export requires 'sample' and 'parameter' in options")
        # Note: styles intentionally ignored — colors come from the swept
        # parameter value, not the sample.
        plot_params_effect_for_single_sample(
            target_sample=str(sample), target_parameter=str(parameter),
            entries=entries, plot_dir=".",
        )
    elif kind in ("vsProperty", "vs_property"):
        entries = _dedupe_one_per_sample(entries)
        sample_property = options.get("sample_property") or {}
        x_label = str(options.get("x_label") or "Property")
        if not isinstance(sample_property, dict) or not sample_property:
            raise ValueError("vsProperty export requires non-empty 'sample_property' dict")
        try:
            sample_property = {str(k): float(v) for k, v in sample_property.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sample_property values must be numeric: {exc}")
        target = [s for s in _samples_in(entries) if s in sample_property]
        if not target:
            raise ValueError("vsProperty: no overlap between sample_property keys and cached samples")
        colors = _colors_for(target, styles)
        custom_param = [sample_property[s] for s in target]
        plot_lifetime_vs_property(
            target_samples=target, custom_param=custom_param,
            custom_colors=colors, entries=entries,
            x_label=x_label, plot_dir=".",
            title=options.get("title") or None,
        )
    else:
        raise ValueError(f"Unsupported plot kind: {kind}")


# --- PNG / PDF endpoints ---------------------------------------------------

def _serve_image(fmt: str):
    payload = request.get_json(silent=True) or {}
    kind = payload.get("kind") or "distribution"
    hashes = payload.get("param_hashes") or []
    if not isinstance(hashes, list) or not hashes:
        return jsonify({"error": "'param_hashes' must be a non-empty list"}), 400
    entries = _entries_for(hashes)
    if not entries:
        return jsonify({"error": "no cached entries matched"}), 404
    options = payload.get("options") or {}

    try:
        with _capture_mpl() as buffers, redirect_stdout(io.StringIO()):
            _build_figure(str(kind), entries, options)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"plot failed: {exc}"}), 500

    if not buffers:
        return jsonify({"error": "plot produced no figures"}), 500

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if len(buffers) == 1:
        body = buffers[0][fmt]
        mime = "application/pdf" if fmt == "pdf" else "image/png"
        return send_file(io.BytesIO(body), mimetype=mime,
                         as_attachment=True,
                         download_name=f"pymelt_{kind}_{timestamp}.{fmt}")
    # Multi-figure case (plot_fits): zip per-figure outputs.
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, bufs in enumerate(buffers, start=1):
            zf.writestr(f"{kind}_{i}.{fmt}", bufs[fmt])
    zip_buf.seek(0)
    return send_file(zip_buf, mimetype="application/zip",
                     as_attachment=True,
                     download_name=f"pymelt_{kind}_{timestamp}.zip")


@bp.post("/png")
def export_png():
    return _serve_image("png")


@bp.post("/pdf")
def export_pdf():
    return _serve_image("pdf")


# --- CSV endpoints ---------------------------------------------------------

@bp.post("/csv_distribution")
def export_csv_distribution():
    """CSV with `tau_ps` + one column per cached entry.

    Payload: {param_hashes: [...], use_maxent: bool (default true)}
    """
    payload = request.get_json(silent=True) or {}
    hashes = payload.get("param_hashes") or []
    if not isinstance(hashes, list) or not hashes:
        return jsonify({"error": "'param_hashes' must be a non-empty list"}), 400
    use_maxent = bool(payload.get("use_maxent", True))

    entries = _entries_for(hashes)
    if not entries:
        return jsonify({"error": "no cached entries matched"}), 404

    tau = np.asarray(entries[0].get("tau", [])).flatten()
    if tau.size == 0:
        return jsonify({"error": "first entry has no tau grid"}), 400

    out = io.StringIO()
    writer = csv.writer(out)
    key = "lt_maxEnt" if use_maxent else "lt"

    # Discover which param keys vary across entries so we can disambiguate
    # otherwise-identical column headers (e.g. same name_file across a sweep).
    all_params = [(e.get("params") or {}) for e in entries]
    common_keys = set().union(*[set(p.keys()) for p in all_params]) if all_params else set()
    varying = sorted(k for k in common_keys
                     if k != "name_file"
                     and len({json.dumps(p.get(k), sort_keys=True) for p in all_params}) > 1)

    header = ["tau_ps"]
    columns: list[np.ndarray] = []
    for e in entries:
        arr = np.asarray(e.get(key)).flatten() if e.get(key) is not None else np.array([])
        if arr.size != tau.size:
            continue
        params = e.get("params") or {}
        name = params.get("name_file", "unknown")
        suffix = "".join(f"|{k}={params.get(k)}" for k in varying)
        header.append(f"{name}{suffix}::{key}")
        columns.append(arr)

    if not columns:
        return jsonify({"error": f"no entries have a {key} array matching tau"}), 400

    writer.writerow(header)
    for i, t in enumerate(tau):
        row = [f"{t:.6f}"]
        for c in columns:
            v = c[i]
            row.append("" if np.isnan(v) else f"{v:.6e}")
        writer.writerow(row)

    body = out.getvalue().encode("utf-8")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(io.BytesIO(body), mimetype="text/csv",
                     as_attachment=True,
                     download_name=f"pymelt_distribution_{timestamp}.csv")


@bp.post("/csv_components")
def export_csv_components():
    """CSV of the skew-normal components table (one row per (sample, component)).

    Payload: {param_hashes: [...]}
    """
    payload = request.get_json(silent=True) or {}
    hashes = payload.get("param_hashes") or []
    if not isinstance(hashes, list) or not hashes:
        return jsonify({"error": "'param_hashes' must be a non-empty list"}), 400

    entries = _entries_for(hashes)
    if not entries:
        return jsonify({"error": "no cached entries matched"}), 404

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "sample", "name_file", "component_idx",
        "tau_mean_ps", "sigma_ps", "intensity_pct",
        "skew_alpha", "fwhm_ps",
    ])

    n_rows = 0
    for e in entries:
        sample = _sample_from_entry(e)
        name_file = (e.get("params") or {}).get("name_file", "")
        tau = np.asarray(e.get("tau")).flatten() if e.get("tau") is not None else np.array([])
        lt = np.asarray(e.get("lt")).flatten() if e.get("lt") is not None else np.array([])
        if tau.size == 0 or lt.size == 0:
            continue
        try:
            fits, _ = peak_recognize(tau, lt)
        except Exception:
            fits = []
        for i, fit in enumerate(fits, start=1):
            writer.writerow([
                sample, name_file, i,
                f"{fit['tau_mean']:.4f}",
                f"{fit['sigma']:.4f}",
                f"{fit['intensity'] * 100.0:.4f}",
                f"{fit['skew']:.4f}",
                f"{fit['fwhm']:.4f}",
            ])
            n_rows += 1

    if n_rows == 0:
        return jsonify({"error": "no fittable components in the requested entries"}), 400

    body = out.getvalue().encode("utf-8")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(io.BytesIO(body), mimetype="text/csv",
                     as_attachment=True,
                     download_name=f"pymelt_components_{timestamp}.csv")


# --- ZIP raw .npz endpoint -------------------------------------------------

@bp.post("/zip_npz")
def export_zip_npz():
    """ZIP of raw `.npz` cache files for the requested param hashes.

    Payload: {param_hashes: [...]}
    """
    payload = request.get_json(silent=True) or {}
    hashes = payload.get("param_hashes") or []
    if not isinstance(hashes, list) or not hashes:
        return jsonify({"error": "'param_hashes' must be a non-empty list"}), 400

    zip_buf = io.BytesIO()
    written = 0
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for h in hashes:
            path = CACHE_ROOT / f"{str(h)}.npz"
            if not path.is_file():
                continue
            entry = _load_entry(str(h))
            friendly = _sample_from_entry(entry) if entry else ""
            arcname = f"{(friendly or 'entry')}_{str(h)[:12]}.npz"
            zf.write(path, arcname=arcname)
            written += 1

    if written == 0:
        return jsonify({"error": "no .npz files matched"}), 404

    zip_buf.seek(0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(zip_buf, mimetype="application/zip",
                     as_attachment=True,
                     download_name=f"pymelt_raw_{timestamp}.zip")
