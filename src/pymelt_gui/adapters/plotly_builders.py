"""Pure functions: cached .npz entries -> Plotly figure dicts.

Each builder takes the already-loaded result dict (the same shape the GUI ships
on `job:<id>:done`) plus a small options dict, and returns a Plotly figure JSON
shaped as `{"data": [...], "layout": {...}}`. The frontend calls Plotly.react
with the returned dict — no Plotly math in JS.

Builders intentionally mirror the matplotlib helpers in `batch_runner.py` so a
"Save publication PNG" button in a later phase can hand off to the same
notebook code with no algorithm divergence.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from batch_runner import peak_recognize  # type: ignore
from data_import import sample_from_filename


# --- helpers ----------------------------------------------------------------

_TAU_AXIS_RANGE_LOG10 = [np.log10(50), np.log10(6000)]


def _safe_list(arr) -> list:
    """Return a JSON-safe numeric list.

    Flask's JSON encoder historically emitted ``NaN``/``Infinity`` literals,
    which browsers reject as invalid JSON.  Plotly accepts ``null`` as a gap,
    so translate every non-finite value before a figure reaches ``jsonify``.
    """
    values = np.asarray(arr).flatten()
    out: list = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            out.append(value.item() if isinstance(value, np.generic) else value)
            continue
        out.append(number if np.isfinite(number) else None)
    return out


# Linestyle name → Plotly `line.dash` value. None means "leave default".
_PLOTLY_DASH = {
    "solid": "solid",
    "dashed": "dash",
    "dotted": "dot",
    "dashdot": "dashdot",
}


def _style_for(styles: dict | None, sample: str) -> dict:
    """Look up `{color, linestyle}` for a sample. Empty dict if no override."""
    if not styles or not isinstance(styles, dict):
        return {}
    raw = styles.get(sample) or {}
    out: dict = {}
    color = raw.get("color")
    if isinstance(color, str) and color:
        out["color"] = color
    linestyle = raw.get("linestyle")
    if linestyle and linestyle != "solid":
        dash = _PLOTLY_DASH.get(str(linestyle))
        if dash:
            out["dash"] = dash
    return out


# --- builders ---------------------------------------------------------------

def build_lifetime_distribution(entry: dict, *,
                                title: str | None = None,
                                draw_fits: bool = True,
                                annotate_peaks: bool = False,
                                styles: dict | None = None) -> tuple[dict, list[dict]]:
    """Lifetime distribution figure + components table.

    Mirrors `plot_and_print_lifetime_components` (single-sample variant).
    Returns (figure_dict, components_table).

    `styles` is the phase-9 per-sample override `{sample_name: {color, linestyle}}`.
    Applied only to the `lt` trace; the `lt_maxEnt` overlay and skew-normal fits
    keep their semantic colours so they remain visually distinguishable.
    """
    tau = np.asarray(entry["tau"]).flatten()
    lt = np.asarray(entry["lt"]).flatten()
    # Note: `entry.get("k", []) or []` is unsafe for numpy arrays — their
    # truth value is ambiguous. Coerce to ndarray first, check size separately.
    raw_maxent = entry.get("lt_maxEnt")
    lt_maxent = np.asarray(raw_maxent).flatten() if raw_maxent is not None else np.array([])

    style = _style_for(styles, _sample_name_from(entry))
    lt_line = {"width": 1.6, "color": "#2563eb"}
    if "color" in style: lt_line["color"] = style["color"]
    if "dash" in style: lt_line["dash"] = style["dash"]

    traces: list[dict] = []
    traces.append({
        "x": _safe_list(tau),
        "y": _safe_list(lt),
        "type": "scatter", "mode": "lines",
        "line": lt_line,
        "name": "lt",
        "hovertemplate": "τ = %{x:.0f} ps<br>p = %{y:.4f}<extra></extra>",
    })
    if lt_maxent.size == lt.size:
        traces.append({
            "x": _safe_list(tau),
            "y": _safe_list(lt_maxent),
            "type": "scatter", "mode": "lines",
            "line": {"width": 1.0, "color": "#0f766e", "dash": "dash"},
            "name": "lt_maxEnt",
            "hovertemplate": "τ = %{x:.0f} ps<br>p = %{y:.4f}<extra></extra>",
        })

    fits: list[dict] = []
    if draw_fits and np.any(np.isfinite(lt)) and float(np.max(lt)) > 0:
        fits, curves = peak_recognize(tau, lt)
        for i, (fit, curve) in enumerate(zip(fits, curves)):
            traces.append({
                "x": _safe_list(curve["tau_fine"]),
                "y": _safe_list(curve["y_fine"]),
                "type": "scatter", "mode": "lines",
                "line": {"width": 0.8, "color": "#dc2626", "dash": "dot"},
                "fill": "tozeroy",
                "fillcolor": "rgba(220,38,38,0.15)",
                "name": f"τ_{i+1} fit",
                "showlegend": False,
                "hoverinfo": "skip",
            })

    annotations: list[dict] = []
    if annotate_peaks and fits:
        y_max = float(np.nanmax(lt)) if np.any(np.isfinite(lt)) else 1.0
        for i, fit in enumerate(fits):
            annotations.append({
                "x": float(np.log10(fit["tau_mean"])),
                "y": y_max * (1.18 - (i % 2) * 0.06),
                "xref": "x", "yref": "y",
                "text": f"τ_{i+1} = {fit['tau_mean']/1000:.2f} ns",
                "showarrow": True, "arrowhead": 0, "arrowwidth": 1,
                "font": {"size": 10, "color": "#dc2626"},
                "ax": 0, "ay": -10,
            })

    y_max_total = float(np.nanmax(lt)) if np.any(np.isfinite(lt)) else 1.0
    layout = {
        "autosize": True,
        "margin": {"l": 60, "r": 20, "t": 30, "b": 40},
        "title": {"text": title or "Lifetime distribution", "font": {"size": 12}},
        "xaxis": {
            "title": "τ (ps)", "type": "log", "zeroline": False,
            "range": _TAU_AXIS_RANGE_LOG10,
        },
        "yaxis": {
            "title": "Intensity (normalized)", "zeroline": False,
            "range": [0, y_max_total * 1.30],
        },
        "legend": {"x": 1, "xanchor": "right", "y": 1},
        "annotations": annotations,
        "paper_bgcolor": "white", "plot_bgcolor": "white",
    }

    components_table: list[dict] = []
    for fit in fits:
        components_table.append({
            "tau_mean": fit["tau_mean"],
            "sigma": fit["sigma"],
            "intensity": fit["intensity"] * 100.0,
            "skew": fit["skew"],
            "fwhm": fit["fwhm"],
        })

    return {"data": traces, "layout": layout}, components_table


def build_fit_diagnostics(entry: dict, *, title: str | None = None) -> dict:
    """2×2 diagnostic figure: data vs fit, weighted residuals, chi², convergence.

    Mirrors `plot_fits` in batch_runner.py.
    """
    def _to_1d(key):
        v = entry.get(key)
        return np.asarray(v).flatten() if v is not None else np.array([])
    D = _to_1d("D")
    MOD = _to_1d("MOD")
    chi2 = _to_1d("chi2save")
    conv = _to_1d("convsave")
    psperchannel = float(entry.get("psperchannel", 1.0))

    n = min(len(D), len(MOD))
    D = D[:n]; MOD = MOD[:n]
    time_ps = np.arange(n) * psperchannel

    # Weighted residuals — same formula as plot_fits in batch_runner.  Some
    # failed/older runs contain NaN or Inf values; retain those positions as
    # Plotly gaps instead of letting them produce invalid JSON.
    safe_mod = np.maximum(MOD, 1e-10)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        resid = (D - MOD) * np.abs(D - MOD) / safe_mod
    resid[~np.isfinite(resid)] = np.nan

    traces = [
        # [0,0] data vs fit  (xaxis/yaxis)
        {"x": _safe_list(time_ps), "y": _safe_list(np.maximum(D, 1)),
         "type": "scattergl", "mode": "markers",
         "marker": {"size": 2, "color": "#94a3b8"}, "name": "data",
         "xaxis": "x", "yaxis": "y"},
        {"x": _safe_list(time_ps), "y": _safe_list(np.maximum(MOD, 1)),
         "type": "scattergl", "mode": "lines",
         "line": {"width": 1.2, "color": "#dc2626"}, "name": "fit",
         "xaxis": "x", "yaxis": "y"},
        # [0,1] weighted residuals  (x2/y2)
        {"x": _safe_list(time_ps), "y": _safe_list(resid),
         "type": "scattergl", "mode": "lines",
         "line": {"width": 0.8, "color": "#0f766e"}, "name": "weighted residuals",
         "showlegend": False, "xaxis": "x2", "yaxis": "y2"},
        # [1,0] chi² per iteration  (x3/y3)
        {"x": list(range(len(chi2))), "y": _safe_list(chi2),
         "type": "scatter", "mode": "lines",
         "line": {"width": 1.2, "color": "#2563eb"}, "name": "χ²",
         "showlegend": False, "xaxis": "x3", "yaxis": "y3"},
        # [1,1] convergence per iteration  (x4/y4)
        {"x": list(range(len(conv))), "y": _safe_list(conv),
         "type": "scatter", "mode": "lines",
         "line": {"width": 1.2, "color": "#7c3aed"}, "name": "convergence",
         "showlegend": False, "xaxis": "x4", "yaxis": "y4"},
    ]

    finite_chi2 = chi2[np.isfinite(chi2)]
    finite_conv = conv[np.isfinite(conv)]
    final_chi2 = float(finite_chi2[-1]) if len(finite_chi2) else None
    final_conv = float(finite_conv[-1]) if len(finite_conv) else None
    chi2_title = f"χ² (final {final_chi2:.3f})" if final_chi2 is not None else "χ²"
    conv_title = f"conv (final {final_conv:.2e})" if final_conv is not None else "convergence"

    layout = {
        "autosize": True,
        "margin": {"l": 60, "r": 20, "t": 50, "b": 40},
        "title": {"text": title or "Fit diagnostics", "font": {"size": 12}},
        "grid": {"rows": 2, "columns": 2, "pattern": "independent"},
        "xaxis":  {"title": "t (ps)", "domain": [0.00, 0.46], "anchor": "y"},
        "yaxis":  {"title": "counts", "type": "log", "domain": [0.56, 1.00], "anchor": "x"},
        "xaxis2": {"title": "t (ps)", "domain": [0.54, 1.00], "anchor": "y2"},
        "yaxis2": {"title": "residuals", "zeroline": True, "domain": [0.56, 1.00], "anchor": "x2"},
        "xaxis3": {"title": "iteration", "domain": [0.00, 0.46], "anchor": "y3"},
        "yaxis3": {"title": chi2_title, "type": "log",
                   "domain": [0.00, 0.44], "anchor": "x3"},
        "xaxis4": {"title": "iteration", "domain": [0.54, 1.00], "anchor": "y4"},
        "yaxis4": {"title": conv_title, "type": "log",
                   "domain": [0.00, 0.44], "anchor": "x4"},
        "paper_bgcolor": "white", "plot_bgcolor": "white",
    }
    return {"data": traces, "layout": layout}


def _sample_name_from(entry: dict) -> str:
    """Extract the sample label from an existing raw or prepared filename."""
    nf = (entry.get("params") or {}).get("name_file") or entry.get("name") or ""
    return sample_from_filename(nf)


def build_params_effect(
    entries: list[dict],
    *,
    sample: str,
    parameter: str,
    title: str | None = None,
) -> dict:
    """Lifetime distribution overlays grouped by `parameter` value, for one sample.

    Mirrors `plot_params_effect_for_single_sample`. Each unique value of the
    swept `parameter` gets its own colour; multiple cached entries sharing that
    value draw thin overlaid traces in the same colour (so the spread is
    visible without the curves "stealing" each other's legend slot).
    """
    palette = ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
               "#FFFF33", "#A65628", "#F781BF", "#999999"]

    # Filter to entries matching the sample
    matched = [e for e in entries if _sample_name_from(e) == sample]
    if not matched:
        return {"data": [], "layout": {
            "annotations": [{"text": f"No cached entries for sample '{sample}'.",
                             "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5,
                             "showarrow": False, "font": {"size": 14, "color": "#94a3b8"}}],
            "paper_bgcolor": "white", "plot_bgcolor": "white",
        }}

    by_value: dict = {}
    for e in matched:
        params = e.get("params") or {}
        if parameter not in params:
            continue
        by_value.setdefault(params[parameter], []).append(e)

    if not by_value:
        return {"data": [], "layout": {
            "annotations": [{"text": f"Sample '{sample}' has no cached entries with parameter '{parameter}'.",
                             "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5,
                             "showarrow": False, "font": {"size": 14, "color": "#94a3b8"}}],
            "paper_bgcolor": "white", "plot_bgcolor": "white",
        }}

    def _sort_key(v):
        try:
            return (0, float(v))
        except (TypeError, ValueError):
            return (1, str(v))

    sorted_values = sorted(by_value, key=_sort_key)

    traces = []
    y_max_total = 0.0
    for i, value in enumerate(sorted_values):
        color = palette[i % len(palette)]
        try:
            key = f"{float(value):.6g}"
        except (TypeError, ValueError):
            key = str(value)
        label = f"{parameter}={key}"
        for j, entry in enumerate(by_value[value]):
            tau = _safe_list(entry["tau"])
            lt_arr = np.asarray(entry["lt"]).flatten()
            if np.any(np.isfinite(lt_arr)):
                y_max_total = max(y_max_total, float(np.nanmax(lt_arr)))
            traces.append({
                "x": tau, "y": _safe_list(lt_arr),
                "type": "scatter", "mode": "lines",
                "line": {"width": 0.9, "color": color},
                "opacity": 0.55,
                "name": label, "showlegend": (j == 0),
                "legendgroup": label,
                "hovertemplate": "τ = %{x:.0f} ps<br>p = %{y:.4f}<extra></extra>",
            })

    layout = {
        "autosize": True,
        "margin": {"l": 60, "r": 20, "t": 40, "b": 40},
        "title": {"text": title or f"{sample} — effect of {parameter}", "font": {"size": 12}},
        "xaxis": {"title": "τ (ps)", "type": "log",
                  "range": _TAU_AXIS_RANGE_LOG10, "zeroline": False},
        "yaxis": {"title": "Intensity (normalized)",
                  "range": [0, y_max_total * 1.10] if y_max_total > 0 else None},
        "legend": {"x": 1, "xanchor": "right", "y": 1, "bgcolor": "rgba(255,255,255,0.7)"},
        "paper_bgcolor": "white", "plot_bgcolor": "white",
    }
    return {"data": traces, "layout": layout}


def build_vs_property(
    entries: list[dict],
    *,
    sample_property: dict[str, float],
    x_label: str = "Property",
    title: str | None = None,
    styles: dict | None = None,
) -> dict:
    """Per-component (τ_mean, intensity) vs a user-supplied numeric property.

    Mirrors `plot_lifetime_vs_property` — one row per component, two columns
    (τ_mean and intensity). `sample_property` maps sample name -> x-value;
    samples not present in the dict are skipped.
    """
    sample_data: dict = {}
    for e in entries:
        s = _sample_name_from(e)
        if s in sample_property and s not in sample_data:
            sample_data[s] = e

    if not sample_data:
        return {"data": [], "layout": {
            "annotations": [{"text": "No cached entries match the property mapping.",
                             "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5,
                             "showarrow": False, "font": {"size": 14, "color": "#94a3b8"}}],
            "paper_bgcolor": "white", "plot_bgcolor": "white",
        }}

    # Discover the maximum number of components across samples
    def _arr_or_empty(d, k):
        v = d.get(k)
        return np.asarray(v).flatten() if v is not None else np.array([])

    n_components = 0
    for s, entry in sample_data.items():
        tms = _arr_or_empty(entry, "lt_taumeans")
        valid = int(np.sum(~np.isnan(tms)))
        n_components = max(n_components, valid)
    if n_components == 0:
        return {"data": [], "layout": {
            "annotations": [{"text": "No valid lifetime components in cached entries.",
                             "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5,
                             "showarrow": False, "font": {"size": 14, "color": "#94a3b8"}}],
            "paper_bgcolor": "white", "plot_bgcolor": "white",
        }}

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
               "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

    traces = []
    # Subplot grid: n_components rows × 2 cols.
    # Plotly subplot indices: row i (1-based) × col j (1-based) → xaxis name
    # "x" for (1,1), "x2" for (1,2), "x3" for (2,1) etc.
    sorted_samples = sorted(sample_data.keys(), key=lambda s: sample_property[s])
    xs = [sample_property[s] for s in sorted_samples]

    for comp_idx in range(n_components):
        tau_y, tau_err = [], []
        int_y, int_err = [], []
        for s in sorted_samples:
            entry = sample_data[s]
            tms = _arr_or_empty(entry, "lt_taumeans")
            ints = _arr_or_empty(entry, "lt_intensities")
            errs = _arr_or_empty(entry, "lt_errors")
            wds = _arr_or_empty(entry, "lt_widths")
            if comp_idx >= len(tms) or np.isnan(tms[comp_idx]):
                tau_y.append(None); tau_err.append(None)
                int_y.append(None); int_err.append(None)
                continue
            tau_y.append(float(tms[comp_idx]))
            tau_err.append(float(wds[comp_idx] / 2.0) if comp_idx < len(wds) and not np.isnan(wds[comp_idx]) else None)
            int_y.append(float(ints[comp_idx]) * 100.0 if comp_idx < len(ints) and not np.isnan(ints[comp_idx]) else None)
            int_err.append(float(errs[comp_idx]) if comp_idx < len(errs) and not np.isnan(errs[comp_idx]) else None)
        ax_idx = 2 * comp_idx + 1  # subplot index for tau column (1, 3, 5, …)
        default_color = palette[comp_idx % len(palette)]
        # If any sample has a style override, switch marker.color to a per-
        # sample array so the panel colours match the user's choices; else
        # keep the per-component colour the builder has always used.
        per_sample_colors = [
            (_style_for(styles, s).get("color") or default_color)
            for s in sorted_samples
        ]
        marker_color = per_sample_colors if any(
            _style_for(styles, s).get("color") for s in sorted_samples
        ) else default_color
        tau_axis_x = "x" if ax_idx == 1 else f"x{ax_idx}"
        tau_axis_y = "y" if ax_idx == 1 else f"y{ax_idx}"
        int_axis_x = f"x{ax_idx + 1}"
        int_axis_y = f"y{ax_idx + 1}"
        traces.append({
            "x": xs, "y": tau_y,
            "type": "scatter", "mode": "markers",
            "error_y": {"type": "data", "array": tau_err, "visible": True, "color": default_color},
            "marker": {"size": 8, "color": marker_color, "symbol": "circle"},
            "name": f"τ_{comp_idx + 1}", "legendgroup": f"comp{comp_idx + 1}",
            "showlegend": False,
            "xaxis": tau_axis_x, "yaxis": tau_axis_y,
            "hovertemplate": "%{x}<br>τ = %{y:.1f} ps<extra></extra>",
        })
        traces.append({
            "x": xs, "y": int_y,
            "type": "scatter", "mode": "markers",
            "error_y": {"type": "data", "array": int_err, "visible": True, "color": default_color},
            "marker": {"size": 8, "color": marker_color, "symbol": "square"},
            "name": f"I_{comp_idx + 1}", "legendgroup": f"comp{comp_idx + 1}",
            "showlegend": False,
            "xaxis": int_axis_x, "yaxis": int_axis_y,
            "hovertemplate": "%{x}<br>I = %{y:.2f}%<extra></extra>",
        })

    # Build subplot layout
    layout = {
        "autosize": True,
        "margin": {"l": 70, "r": 20, "t": 40, "b": 40},
        "title": {"text": title or f"Lifetime components vs {x_label}", "font": {"size": 12}},
        "grid": {"rows": n_components, "columns": 2, "pattern": "independent",
                 "roworder": "top to bottom"},
        "paper_bgcolor": "white", "plot_bgcolor": "white",
    }
    # Per-axis titles
    for comp_idx in range(n_components):
        ax_idx = 2 * comp_idx + 1
        layout[f"xaxis{'' if ax_idx == 1 else ax_idx}"] = {
            "title": x_label, "anchor": f"y{'' if ax_idx == 1 else ax_idx}",
        }
        layout[f"yaxis{'' if ax_idx == 1 else ax_idx}"] = {
            "title": f"τ_{comp_idx + 1} (ps)", "anchor": f"x{'' if ax_idx == 1 else ax_idx}",
        }
        layout[f"xaxis{ax_idx + 1}"] = {
            "title": x_label, "anchor": f"y{ax_idx + 1}",
        }
        layout[f"yaxis{ax_idx + 1}"] = {
            "title": f"I_{comp_idx + 1} (%)", "anchor": f"x{ax_idx + 1}",
        }

    return {"data": traces, "layout": layout}


def build_decoupled_comparison(entries: list[dict], *,
                               labels: list[str] | None = None,
                               title: str | None = None,
                               styles: dict | None = None) -> dict:
    """Overlay lt curves from multiple cached entries (one line per sample).

    Mirrors `plot_decoupled_results` but without the per-peak τ annotations
    (annotation lane logic is matplotlib-specific).

    `styles` is the phase-9 per-sample override `{sample_name: {color, linestyle}}`;
    each entry's trace picks up its sample's override, falling back to the
    palette when absent.
    """
    palette = ["#FF7979", "#68FF79", "#828EFF", "#BB0000", "#720000",
               "#3A4DFF", "#00109E", "#049117", "#0f766e", "#dc2626"]
    if labels is None:
        labels = [str(e.get("name") or e.get("param_hash", "—")[:8]) for e in entries]

    traces = []
    y_max_total = 0.0
    for i, (entry, label) in enumerate(zip(entries, labels)):
        tau = _safe_list(entry["tau"])
        lt = _safe_list(entry["lt"])
        finite_lt = np.asarray(entry["lt"]).flatten()
        finite_lt = finite_lt[np.isfinite(finite_lt)]
        if finite_lt.size:
            y_max_total = max(y_max_total, float(np.max(finite_lt)))
        style = _style_for(styles, _sample_name_from(entry))
        line = {"width": 1.2, "color": palette[i % len(palette)]}
        if "color" in style: line["color"] = style["color"]
        if "dash" in style: line["dash"] = style["dash"]
        traces.append({
            "x": tau, "y": lt,
            "type": "scatter", "mode": "lines",
            "line": line,
            "name": label,
            "hovertemplate": "τ = %{x:.0f} ps<br>p = %{y:.4f}<extra></extra>",
        })

    layout = {
        "autosize": True,
        "margin": {"l": 60, "r": 20, "t": 40, "b": 40},
        "title": {"text": title or "Decoupled comparison", "font": {"size": 12}},
        "xaxis": {"title": "τ (ps)", "type": "log",
                  "range": _TAU_AXIS_RANGE_LOG10, "zeroline": False},
        "yaxis": {"title": "Intensity (normalized)",
                  "range": [0, max(y_max_total, 1e-12) * 1.10]},
        "legend": {"x": 1, "xanchor": "right", "y": 1, "bgcolor": "rgba(255,255,255,0.7)"},
        "paper_bgcolor": "white", "plot_bgcolor": "white",
    }
    return {"data": traces, "layout": layout}
