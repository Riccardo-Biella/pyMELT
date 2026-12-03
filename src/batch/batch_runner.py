"""
License
"""

import io
import os
import sys
import itertools
import contextlib
import traceback
import json
import hashlib
from pathlib import Path
from typing import List

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))

from data_classes import MELTConfig, PALSSimulation
from data_import import sample_from_filename
from melt import pyMELT
from batch_params import DATA_PARAMS, DEFAULT_SIMULATION_PARAMS, MELT_PARAMS, DEFAULT_PARAMS, PARAM_DEFINITIONS


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _build_config(data_params, sim_params, resolution, melt_params, default_params):
    """Assembles MELTConfig and PALSSimulation from parameter dicts."""
    config = MELTConfig(
        name_file=data_params['name_file'],
        stop_data=data_params['stop_data'],
        start_bg=data_params['start_bg'],
        stop_bg=data_params['stop_bg'],
        left_of_max=data_params['left_of_max'],
        left_of_max_t0=data_params['left_of_max_t0'],
        psperchannel=data_params['psperchannel'],
        binning=data_params['binning'],
        resolutionFunction=resolution,
        cutoff=melt_params['cutoff'],
        entweight_start=melt_params['entweight_start'],
        entweight_end=melt_params['entweight_end'],
        cutoff_chi2=melt_params['cutoff_chi2'],
        saveTcmat=False,
        log_results=False,
        Ntau=default_params['Ntau'],
        enditer=default_params['enditer'],
        const=default_params['const'],
        increment=default_params['increment'],
        ll_tau=default_params['ll_tau'],
        b=default_params['b'],
        chanshift=default_params['chanshift'],
        tau_start=default_params['tau_start'],
        tau_end=default_params['tau_end'],
    )
    simulation_parameters = PALSSimulation(
        sim_smoothness=sim_params['sim_smoothness'],
        counts_in_spectrum=sim_params['countsInSpectrum'],
        const_background=sim_params['const_background'],
        tau_mean_sim=sim_params['tau_mean_sim'],
        tau_stddev_sim=sim_params['tau_stddev_sim'],
        Int_mean_sim=sim_params['Int_mean_sim'],
    )
    return config, simulation_parameters


def _generate_base_lifetime(tau_grid: np.ndarray, sim_params: dict) -> np.ndarray:
    """Generates a synthetic lifetime distribution from Gaussian components."""
    means = sim_params['tau_mean_sim']
    stds  = sim_params['tau_stddev_sim']
    ints  = sim_params['Int_mean_sim']
    base_lt = np.zeros_like(tau_grid)
    for m, s, i in zip(means, stds, ints):
        component = (1.0 / (s * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((tau_grid - m) / s) ** 2)
        base_lt += component * i
    total = np.sum(base_lt)
    if total > 0:
        base_lt /= total
    return base_lt


# ---------------------------------------------------------------------------
# Public utility functions (pure, no shared state)
# ---------------------------------------------------------------------------

def _sample_from_filename(name_file: str) -> str:
    """Canonical sample-name extraction, shared by all plot functions."""
    return sample_from_filename(name_file)


def _select_entries_by_sample(target_samples, entries):
    """
    Given a caller-filtered list of result dicts, return {sample: entry} for
    each sample in target_samples.

    Raises ValueError if any target sample matches more than one entry — that
    means the caller's filter is under-specified (e.g. energy not fixed) and
    results would be ambiguous. Samples with zero matches are absent from the
    returned dict; callers should handle that case.
    """
    if entries is None:
        raise ValueError(
            "entries is required. Pass a pre-filtered list of result dicts "
            "(e.g. entries=filtered(all_results, **BASE_FILTER))."
        )
    groups = {s: [] for s in target_samples}
    for e in entries:
        s = _sample_from_filename(e['params'].get('name_file', ''))
        if s in groups:
            groups[s].append(e)
    ambiguous = {s: len(v) for s, v in groups.items() if len(v) > 1}
    if ambiguous:
        raise ValueError(
            f"Ambiguous filter: multiple entries per sample {ambiguous}. "
            "Narrow the filter (e.g. add an energy constraint) or pre-filter "
            "the results list passed in."
        )
    return {s: v[0] for s, v in groups.items() if v}


def _group_entries_by_sweep(target_sample, sweep_param, entries):
    """
    Return [(sweep_value, [entry, ...]), ...] for a single sample, ordered by
    sweep_param value. All entries sharing a sweep_param value are grouped
    together so callers can color by value without collapsing the other axes.
    """
    if entries is None:
        raise ValueError(
            "entries is required. Pass a pre-filtered list of result dicts."
        )
    matched = [
        e for e in entries
        if _sample_from_filename(e['params'].get('name_file', '')) == target_sample
    ]
    by_value = {}
    for e in matched:
        if sweep_param not in e['params']:
            continue
        v = e['params'][sweep_param]
        by_value.setdefault(v, []).append(e)

    def _sort_key(v):
        try:
            return (0, float(v))
        except (TypeError, ValueError):
            return (1, str(v))

    return sorted(by_value.items(), key=lambda kv: _sort_key(kv[0]))


def filter_target_samples(file_list: list, target_samples: list) -> list:
    """
    Returns only filenames whose sample name appears in target_samples.
    If target_samples is empty, the original list is returned unchanged.
    """
    if not target_samples:
        return file_list
    filtered = []
    for filename in file_list:
        if _sample_from_filename(filename) in target_samples:
            filtered.append(filename)
    return filtered


def create_combinations(params_to_sweep: list, extra_definitions: dict = None) -> list:
    """
    Generates a list of parameter dicts covering the Cartesian product of the
    requested sweep axes.

    Parameters
    ----------
    params_to_sweep : list[str]
        Names of parameters to vary. Each must exist in PARAM_DEFINITIONS or
        extra_definitions.
    extra_definitions : dict, optional
        Additional parameter definitions (same format as PARAM_DEFINITIONS) merged
        on top of the static defaults. Use this to pass runtime values such as the
        discovered name_file list:
            extra_definitions={'name_file': (name_file_list, 'categorical', str)}
    """
    definitions = {**PARAM_DEFINITIONS, **(extra_definitions or {})}

    sweep_axes = []
    for param in params_to_sweep:
        if param not in definitions:
            print(f"Error: Parameter '{param}' is not defined.")
            sys.exit(1)
        bounds, scale_type, dtype = definitions[param]
        if scale_type == 'log':
            axis = np.geomspace(bounds[0], bounds[1], int(bounds[2])).astype(dtype)
        elif scale_type == 'linear':
            axis = np.linspace(bounds[0], bounds[1], int(bounds[2])).astype(dtype)
        elif scale_type == 'categorical':
            axis = np.array(bounds, dtype=dtype)
        sweep_axes.append(axis)

    if not sweep_axes:
        return [{}]

    combinations = []
    for combo in itertools.product(*sweep_axes):
        param_dict = {k: definitions[k][2](v) for k, v in zip(params_to_sweep, combo)}
        combinations.append(param_dict)
    return combinations


def plot_decoupled_results(
    target_samples: List[str],
    custom_colors: List[str],
    custom_labels: List[str] = None,
    custom_linestyles: List[str] = None,
    entries: list = None,
    plot_dir: str = "Plots",
    title: str = None,
    annotation=None,
    annotate_all_tau=None,
    display_labels: List[str] = None,
    square: bool = False,
    legend_title : str = None,
):
    """
    Plots `lt` vs `tau` for every sample in *target_samples* that appears in
    *entries* (one curve per sample).

    target_samples, custom_colors, custom_labels, and custom_linestyles must
    have the same length.

    Parameters
    ----------
    entries : list of dict
        Pre-filtered list of result dicts (same shape as runner.load() returns).
        The caller (usually the notebook) is responsible for restricting
        *entries* to exactly one entry per sample; if any sample matches more
        than one entry, this function raises ValueError.
    plot_dir : str
        Directory where the output PNG is saved.
    title : str, optional
    annotation : bool, str, or list of str, optional
        Specimen(s) to label on the plot as τ_i = x.xx ns. Accepted forms:
          - ``True``: annotate every plotted specimen.
          - a single string: annotate that one specimen.
          - a list of strings: annotate each in order.
        Names may be either a *target sample* (matching ``target_samples``)
        or a *custom label* (matching ``custom_labels``). The first specimen
        in the resolved list gets its full peak set annotated; every
        subsequent specimen is annotated only at peaks whose τ falls in
        (0.8, 2.1) ns (i.e. the o-Ps region).
    display_labels : list of str, optional
        Legend text override. When given, the legend uses these strings while
        ``custom_labels`` remains the identifier used to resolve ``annotation``.
        Use this when you want a friendly legend (e.g. 'Air-side') but still
        want ``annotation`` to match the original sample identifier.
    square : bool, optional
        If True, render the figure with the same 5:4 aspect ratio as one
        subplot of ``plot_and_print_lifetime_components`` and place the
        legend inside the axes. Default False keeps the wide (10×4) layout
        with the legend on the right.
    """
    if custom_labels is None:
        custom_labels = target_samples
    if custom_linestyles is None:
        custom_linestyles = ['-'] * len(target_samples)
    if display_labels is None:
        display_labels = custom_labels
    if not (len(target_samples) == len(custom_colors) == len(custom_labels)
            == len(custom_linestyles) == len(display_labels)):
        raise ValueError(
            "target_samples, custom_colors, custom_labels, custom_linestyles, "
            "and display_labels must all have the same length."
        )

    if annotation is None or annotation is False:
        annotation_list = []
    elif annotation is True:
        annotation_list = list(target_samples)
    elif isinstance(annotation, str):
        annotation_list = [annotation]
    else:
        annotation_list = list(annotation)

    sample_to_entry = _select_entries_by_sample(target_samples, entries)
    sample_to_color = dict(zip(target_samples, custom_colors))
    label_to_sample = dict(zip(custom_labels, target_samples))
    display_to_sample = dict(zip(display_labels, target_samples))

    fig, ax = plt.subplots(figsize=(5, 4) if square else (10, 4))
    max_lt = 0
    plotted_samples = set()

    for sample, color, display, linestyle in zip(target_samples, custom_colors, display_labels, custom_linestyles):
        entry = sample_to_entry.get(sample)
        if entry is None:
            continue
        tau = entry['tau']
        lt = entry['lt']
        max_lt = max(max_lt, np.max(lt))
        ax.semilogx(tau, lt, color=color, label=display, linewidth=0.8, linestyle=linestyle)
        plotted_samples.add(sample)

    if not plotted_samples:
        print("No matching samples found to plot.")
        plt.close(fig)
        return

    annotation_targets = []
    for name in annotation_list:
        if name in sample_to_entry:
            sample = name
        elif name in label_to_sample:
            sample = label_to_sample[name]
        elif name in display_to_sample:
            sample = display_to_sample[name]
        else:
            print(f"[plot_decoupled_results] annotation '{name}' matches no sample or label; skipping.")
            continue
        entry = sample_to_entry.get(sample)
        if entry is None:
            continue
        annotation_targets.append((entry['tau'], entry['lt'], sample_to_color[sample]))

    ax.set_xlim(100, 5000)
    ylim_top = max_lt * (1.35 if annotation_targets else 1.05)
    ax.set_ylim(0, ylim_top)
    ax.set_ylabel('Intensity (Normalized)', fontsize=12)
    ax.set_xlabel('τ (ps)', fontsize=12)

    # Collect fits across all specimens first, then group annotations by their
    # τ index (τ_1, τ_2, …) so each group can be stacked vertically at one
    # x position. Avoids the per-peak overhead crowding when several
    # specimens share a tight cluster (e.g. o-Ps peaks at 2.42 / 2.49 / 2.50 ns).
    grouped_peaks = {}  # tau_idx -> list of dicts (specimen, color, tau, label)
    for j, (ann_tau, ann_lt, ann_color) in enumerate(annotation_targets):
        tau_range_ns = None if j == 0 else (0.8, 2.1)
        annot_color = 'k' if j == 0 and not annotate_all_tau else ann_color
        tau_range_ns = (0, np.inf) if annotate_all_tau else tau_range_ns
        fits = peak_recognize_for_plotting(
            ann_tau, ann_lt,
            ax=ax, color=annot_color,
            draw_fit=False, annotate=False,
        )
        for i, fit in enumerate(fits):
            tau_ns = fit['tau_mean'] / 1000.0
            in_range = (tau_range_ns is None
                        or tau_range_ns[0] <= tau_ns <= tau_range_ns[1])
            if not in_range:
                continue
            # Relabel the o-Ps doublet so the main peak (~2.4-2.5 ns) is τ_3
            # and the secondary smaller peak (~1.4-2.02 ns) is τ_3^{sp}.
            # Group by the resolved identity, not by raw peak index, so the
            # same logical peak across specimens lines up in one column.
            if 1.3 <= tau_ns <= 2.1:
                group_key = '3sp'
                label = rf"$\tau_{{3}}^{{sp}} = {tau_ns:.2f}$ ns"
            elif 2.1 < tau_ns <= 3.0:
                group_key = '3main'
                label = rf"$\tau_{{3}} = {tau_ns:.2f}$ ns"
            else:
                group_key = i
                label = rf"$\tau_{{{i + 1}}} = {tau_ns:.2f}$ ns"
            grouped_peaks.setdefault(group_key, []).append({
                'specimen': j,
                'color': annot_color,
                'tau': fit['tau_mean'],
                'label': label,
            })

    # Lay out each τ-index group as a vertical stack of labels at a single
    # x position, with strictly vertical indicator lines drawn at each peak.
    # Adjacent groups whose label columns would crowd each other are shifted
    # apart in log-τ (current group LEFT, next group RIGHT) so labels stay
    # clear of each other and of the peak verticals.
    log_xmin, log_xmax = np.log(100), np.log(5000)
    # Estimated label width in log-τ units. Square plots are ~half as wide,
    # so labels span twice as much log space and are more prone to overlap.
    label_log_width = 0.55 if square else 0.40
    crowd_threshold = label_log_width + 0.10  # trigger a horizontal shift slightly before labels actually touch
    crowd_shift = 0.25                         # log-τ units each group moves apart

    log_centers = {
        ti: float(np.mean(np.log([p['tau'] for p in grouped_peaks[ti]])))
        for ti in grouped_peaks
    }
    ordered = sorted(grouped_peaks, key=lambda ti: log_centers[ti])
    offsets = {ti: 0.0 for ti in ordered}
    for a, b in zip(ordered, ordered[1:]):
        if log_centers[b] - log_centers[a] < crowd_threshold:
            offsets[a] -= crowd_shift
            offsets[b] += crowd_shift

    prev_x_log = None
    prev_last_lane = -1
    for tau_idx in ordered:
        group = sorted(grouped_peaks[tau_idx], key=lambda p: p['specimen'])
        log_center = log_centers[tau_idx]
        log_text = log_center + offsets[tau_idx]
        x_text = float(np.exp(log_text))
        # In square mode the legend hugs the upper-left corner — push any
        # group whose centre falls in the left ~50% of the axis (which covers
        # the para-Ps τ_1 and τ_2 peaks) down four lanes to clear it.
        in_legend_zone = (log_center - log_xmin) / (log_xmax - log_xmin) < 0.50
        base_lane = 4 if (square and in_legend_zone) else 0
        # Fallback: if the horizontal shift wasn't enough (very narrow plot),
        # stack below the previous group's lowest label.
        if (prev_x_log is not None
                and abs(log_text - prev_x_log) < label_log_width):
            base_lane = max(base_lane, prev_last_lane + 1)

        # Vertical indicator line per peak: from y=0 up to the top of the
        # label stack. Same colour as the specimen so the link to the label
        # in the same row is unambiguous.
        y_top_line = max_lt * (1.30 - base_lane * 0.07)
        for p in group:
            ax.plot(
                [p['tau'], p['tau']], [0, y_top_line],
                color=p['color'], alpha=0.6, lw=1.0, zorder=4,
            )
        # Stacked text labels at the (possibly shifted) column x.
        for k, p in enumerate(group):
            lane = base_lane + k
            y_ann = max_lt * (1.30 - lane * 0.07)
            ax.text(
                x_text, y_ann, p['label'],
                fontsize=9, ha='center', va='top', color=p['color'],
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5),
                zorder=5,
            )
        prev_x_log = log_text
        prev_last_lane = base_lane + len(group) - 1
    if title is None:
        title = f'pyMELT batch results ({len(plotted_samples)} unique samples)'
    ax.set_title(title)
    if square:
        leg = ax.legend(loc='upper left', title=legend_title, fontsize=9)
    else:
        leg = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), title=legend_title)
    for handle in leg.legend_handles:
        handle.set_linewidth(2.0)

    plt.tight_layout()
    if not square:
        fig.subplots_adjust(right=0.8)
    os.makedirs(plot_dir, exist_ok=True)
    safe_title = title.replace('\n', '_').replace(' ', '_').replace('/', '_')
    plt.savefig(os.path.join(plot_dir, f"{safe_title}.png"), bbox_inches='tight', dpi=300)
    plt.show()


def plot_different_energies(
    target_samples: List[str],
    custom_labels: List[str] = None,
    energy_runners: list = None,
    energy_colors: dict = None,
    param_filter: dict = None,
    plot_dir: str = "Plots",
    title: str = None,
):
    """
    For each sample, overlay its lifetime distribution from each beam energy
    on a single subplot, producing a grid of per-sample energy comparisons.

    Parameters
    ----------
    target_samples : list of str
        Sample identifiers (e.g. 'SAMPLE-A').
    custom_labels : list of str, optional
        Display labels for each sample.
    energy_runners : list of (str, BatchRunner)
        Pairs of (energy_label, runner), e.g. [('4keV', runner_4keV), ...].
    energy_colors : dict, optional
        Maps energy label to colour, e.g. {'4keV': '#E41A1C', ...}.
        Falls back to a default palette if not provided.
    param_filter : dict, optional
        Passed to each runner.load() to select a specific parameter combination.
    plot_dir : str
    title : str, optional
    """
    if energy_runners is None or len(energy_runners) < 2:
        print("Need at least 2 (energy_label, runner) pairs.")
        return
    if custom_labels is None:
        custom_labels = target_samples
    if param_filter is None:
        param_filter = {}
    if energy_colors is None:
        _palette = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00']
        energy_colors = {label: _palette[i % len(_palette)] for i, (label, _) in enumerate(energy_runners)}

    # Load results per energy
    energy_data = {}
    for energy_label, runner in energy_runners:
        try:
            results = runner.load(param_filter)
        except FileNotFoundError:
            results = []
        sample_map = {}
        for entry in results:
            f = entry['params'].get('name_file', '')
            sample = _sample_from_filename(f)
            if sample in target_samples and sample not in sample_map:
                sample_map[sample] = entry
        energy_data[energy_label] = sample_map

    n = len(target_samples)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, (sample, label) in enumerate(zip(target_samples, custom_labels)):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        plotted = False

        for energy_label, _ in energy_runners:
            entry = energy_data[energy_label].get(sample)
            if entry is None:
                continue
            tau = entry['tau']
            lt = entry['lt']
            color = energy_colors.get(energy_label, '#333333')
            ax.semilogx(tau, lt, color=color, linewidth=1.0, label=energy_label)
            plotted = True

        if not plotted:
            ax.set_visible(False)
            continue

        ax.set_xlim(100, 5000)
        ax.set_xlabel('τ (ps)', fontsize=10)
        ax.set_ylabel('Intensity (Normalized)', fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.legend(fontsize=8)

    for idx in range(len(target_samples), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig_title = title or "Energy Comparison"
    fig.suptitle(fig_title, fontsize=13, y=1.01)
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    safe = fig_title.replace('\n', '_').replace(' ', '_').replace('/', '_')
    plt.savefig(os.path.join(plot_dir, f"{safe}.png"), bbox_inches='tight', dpi=300)
    plt.show()


def plot_params_effect_for_single_sample(
    target_sample: str,
    target_parameter: str,
    entries: list = None,
    plot_dir: str = "Plots",
    custom_label: str = None,
):
    """
    For a single sample, overlay every available `lt` curve, coloring each
    curve by its value of *target_parameter*. Curves sharing the same
    target_parameter value share a color (and one legend entry); every other
    swept axis contributes its own faint trace.

    Parameters
    ----------
    target_sample : str
    target_parameter : str
        Name of the swept parameter key in each entry's `params` dict.
    entries : list of dict
        Result dicts to consider (typically `all_results`). Filtering by
        sample happens internally.
    plot_dir : str
    custom_label : str, optional
        Display label for the sample (falls back to target_sample).
    """
    groups = _group_entries_by_sweep(target_sample, target_parameter, entries)
    if not groups:
        print(f"No results found for sample '{target_sample}' with parameter '{target_parameter}'.")
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    n = len(groups)
    cmap = plt.get_cmap('tab10') if n <= 10 else plt.get_cmap('viridis')

    max_lt = 0
    for i, (value, group) in enumerate(groups):
        color = cmap(i) if n <= 10 else cmap(i / max(1, n - 1))
        key = f"{value:.6g}" if isinstance(value, (float, np.float64, np.float32)) else str(value)
        label = f"{target_parameter}={key}"
        for j, entry in enumerate(group):
            tau = entry['tau']
            lt = entry['lt']
            max_lt = max(max_lt, np.max(lt))
            ax.semilogx(
                tau, lt, color=color,
                label=label if j == 0 else None,
                linewidth=0.8, alpha=0.35,
            )

    ax.set_xlim(100, 5000)
    ax.set_ylim(0, max_lt * 1.1)
    ax.set_ylabel('Intensity (Normalized)')
    ax.set_xlabel('τ (ps)', fontsize=12)
    ax.set_title(f'{custom_label or target_sample} — Effect of {target_parameter}')

    legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), title=target_parameter)
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)
        handle.set_linewidth(2.0)

    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    safe_param = target_parameter.replace('/', '_')
    plt.savefig(os.path.join(plot_dir, f"{target_sample}_{safe_param}_effect.png"), bbox_inches='tight', dpi=600)
    plt.show()



# ---------------------------------------------------------------------------
# Printing statistics for targeted samples with optional parameter filtering
# ---------------------------------------------------------------------------

def print_sample_statistics(target_samples, custom_labels=None, entries=None, title=None):
    """
    Prints total counts and background for each sample in *target_samples*,
    sorted by counts descending.

    Parameters
    ----------
    target_samples : list of str
    custom_labels : list of str, optional
        Display labels (falls back to target_samples).
    entries : list of dict
        Pre-filtered list of result dicts (one per sample).
    title : str, optional
        Printed above the table.
    """
    if custom_labels is None:
        custom_labels = target_samples
    label_map = dict(zip(target_samples, custom_labels))

    sample_to_entry = _select_entries_by_sample(target_samples, entries)
    if not sample_to_entry:
        print("No samples matched — entries list is empty or contains none of target_samples.")
        return

    stats_list = [
        {
            'name': label_map.get(sample, sample),
            'counts': entry.get('counts', 0),
            'bg': entry.get('bg', 0.0),
        }
        for sample, entry in sample_to_entry.items()
    ]
    stats_list.sort(key=lambda x: x['counts'], reverse=True)

    if title:
        print(title)
    print(f"{'Sample Name':<25} | {'Total Counts':<15} | {'Background':<15}")
    print("-" * 61)
    for item in stats_list:
        print(f"{item['name']:<25} | {int(item['counts']):<15,d} | {item['bg']:<15.4f}")


# ---------------------------------------------------------------------------
# Peak recognition via skew-normal fitting
# ---------------------------------------------------------------------------

def peak_recognize(
    tau,
    lt,
    *,
    min_prominence_frac=0.02,
    min_height_frac=0.01,
    max_peaks=None,
    detect_shoulders=True,
    shoulder_prominence_frac=0.1,
    shoulder_min_sep_logtau=0.1,
    shoulder_min_height_frac=0.11,
    n_fit_curve_points=400,
):
    """Pure-math peak recognition + skew-normal mixture fit.

    Math half of peak_recognize_for_plotting. No matplotlib usage; this is the
    function the GUI's plotly builder calls so the same per-peak (tau_mean,
    sigma, intensity, skew, fwhm) and fit-curve shape can be rendered as
    Plotly traces.

    Returns
    -------
    fits : list of dicts (same shape as peak_recognize_for_plotting's results)
        Each dict has keys: tau_mean, sigma, tau_low, tau_high, intensity,
        skew, fwhm.
    fit_curves : list of dicts, parallel to fits
        Each dict has keys: tau_fine, y_fine — sampled skew-normal PDF for
        the component, with tau_fine on the linear ps grid.

    fits is `[]` and fit_curves is `[]` when input is unusable.
    """
    from scipy.signal import find_peaks, savgol_filter
    from scipy.optimize import curve_fit
    from scipy.stats import skewnorm

    tau = np.asarray(tau, dtype=float).flatten()
    lt = np.asarray(lt, dtype=float).flatten()
    if tau.size < 5 or lt.size != tau.size:
        return [], []

    positive = tau > 0
    tau = tau[positive]
    lt = lt[positive]
    lt = np.clip(lt, 0.0, None)

    y_max = float(lt.max()) if lt.size else 0.0
    if y_max <= 0:
        return [], []

    x = np.log(tau)

    primary, _ = find_peaks(
        lt,
        height=min_height_frac * y_max,
        prominence=min_prominence_frac * y_max,
    )

    neg_d2 = None
    if len(x) >= 9:
        window = max(7, min(11, (len(x) // 25) | 1))
        if window % 2 == 0:
            window += 1
        if window >= len(x):
            window = len(x) - (1 - len(x) % 2)
        if window >= 5:
            dx = float(np.mean(np.diff(x)))
            try:
                d2 = savgol_filter(lt, window_length=window, polyorder=3,
                                   deriv=2, delta=dx)
                neg_d2 = -d2
            except Exception:
                neg_d2 = None

    shoulders = np.array([], dtype=int)
    if detect_shoulders and neg_d2 is not None:
        max_neg = float(np.max(neg_d2)) if neg_d2.size else 0.0
        if max_neg > 0:
            candidates, _ = find_peaks(
                neg_d2,
                prominence=shoulder_prominence_frac * max_neg,
                height=0.0,
            )
            keep = []
            for c in candidates:
                if lt[c] < shoulder_min_height_frac * y_max:
                    continue
                if primary.size and np.min(np.abs(x[c] - x[primary])) < shoulder_min_sep_logtau:
                    continue
                keep.append(c)
            shoulders = np.array(keep, dtype=int)

    peaks = np.sort(np.concatenate([primary, shoulders])).astype(int)
    if peaks.size == 0:
        return [], []

    if max_peaks is not None and peaks.size > max_peaks:
        order = np.argsort(lt[peaks])[::-1][:max_peaks]
        peaks = np.sort(peaks[order])

    n = len(peaks)
    x_min, x_max = float(x.min()), float(x.max())
    x_range = x_max - x_min

    def _component(x_, amp, loc, scale, a):
        return amp * skewnorm.pdf(x_, a, loc=loc, scale=scale)

    def _mixture(x_, *params):
        y = np.zeros_like(x_)
        for j in range(n):
            amp, loc, scale, a = params[4 * j:4 * j + 4]
            y = y + _component(x_, amp, loc, scale, a)
        return y

    p0, lower, upper = [], [], []
    peak_x = x[peaks]
    for j, p in enumerate(peaks):
        loc0 = float(peak_x[j])
        if n > 1:
            others = np.delete(peak_x, j)
            half_gap = 0.5 * float(np.min(np.abs(others - loc0)))
        else:
            half_gap = x_range
        loc_radius = max(half_gap, 0.05)
        loc_lo = max(x_min, loc0 - loc_radius)
        loc_hi = min(x_max, loc0 + loc_radius)
        scale_cap = max(min(half_gap, 0.25), 1e-2) if n > 1 else 0.25
        scale0 = max(min(x_range / 10.0, scale_cap), 1e-2)
        amp0 = float(max(lt[p], 1e-6) * scale0 * np.sqrt(2 * np.pi))
        p0 += [amp0, loc0, scale0, 0.0]
        lower += [0.0, loc_lo, 1e-3, -15.0]
        upper += [np.inf, loc_hi, max(scale_cap, 1e-3 * 2), 15.0]

    try:
        popt, _ = curve_fit(
            _mixture, x, lt,
            p0=p0,
            bounds=(lower, upper),
            maxfev=20000,
        )
    except Exception:
        popt = np.array(p0, dtype=float)

    comp_params = [popt[4 * j:4 * j + 4] for j in range(n)]
    amp_sum = float(sum(max(cp[0], 0.0) for cp in comp_params))

    fits = []
    fit_curves = []
    x_fine = np.linspace(x_min, x_max, n_fit_curve_points)
    tau_fine = np.exp(x_fine)
    for cp in comp_params:
        amp_f, loc_f, scale_f, a_f = cp

        delta = a_f / np.sqrt(1.0 + a_f * a_f)
        var_x = scale_f * scale_f * (1.0 - 2.0 * delta * delta / np.pi)
        std_x = float(np.sqrt(max(var_x, 0.0)))

        x_fine_comp = np.linspace(x_min, x_max, 2000)
        pdf_comp = skewnorm.pdf(x_fine_comp, a_f, loc=loc_f, scale=scale_f)
        mode_x = float(x_fine_comp[int(np.argmax(pdf_comp))])

        tau_mean = float(np.exp(mode_x))
        tau_low = float(np.exp(mode_x - std_x))
        tau_high = float(np.exp(mode_x + std_x))
        sigma_tau = 0.5 * (tau_high - tau_low)
        fwhm = float(np.exp(mode_x + 1.1774 * std_x) - np.exp(mode_x - 1.1774 * std_x))
        intensity = float(amp_f / amp_sum) if amp_sum > 0 else 0.0

        fits.append({
            'tau_mean': tau_mean,
            'sigma': sigma_tau,
            'tau_low': tau_low,
            'tau_high': tau_high,
            'intensity': intensity,
            'skew': float(a_f),
            'fwhm': fwhm,
        })
        y_fine = _component(x_fine, amp_f, loc_f, scale_f, a_f)
        fit_curves.append({'tau_fine': tau_fine, 'y_fine': y_fine})

    return fits, fit_curves


def _draw_peaks_on_ax(
    ax,
    fits,
    fit_curves,
    *,
    color='k',
    draw_fit=True,
    annotate=True,
    annotation_fontsize=9,
    annotate_tau_range_ns=None,
    y_ref,
    annotation_lane_offset=0,
    annotation_first_lane_extra=0,
):
    """Matplotlib half. Draws the skew-normal overlay and τ_i labels on `ax`."""
    annotated_count = 0
    for i, (fit, curve) in enumerate(zip(fits, fit_curves)):
        if draw_fit:
            ax.fill_between(curve['tau_fine'], 0, curve['y_fine'],
                            color=color, alpha=0.25, linewidth=0)
            ax.plot(curve['tau_fine'], curve['y_fine'],
                    color=color, linestyle=':', linewidth=1.0, alpha=0.9)

        if not annotate:
            continue
        tau_ns = fit['tau_mean'] / 1000.0
        in_range = (annotate_tau_range_ns is None
                    or annotate_tau_range_ns[0] <= tau_ns <= annotate_tau_range_ns[1])
        if not in_range:
            continue
        label = rf"$\tau_{{{i + 1}}} = {tau_ns:.2f}$ ns"
        extra = annotation_first_lane_extra if annotated_count <= 1 else 0
        lane = (annotated_count % 2) + annotation_lane_offset + extra
        if annotated_count == 1:
            lane = annotation_lane_offset + extra
        y_ann = y_ref * (1.30 - lane * 0.09)
        ax.annotate(
            label,
            xy=(fit['tau_mean'], 0),
            xytext=(fit['tau_mean'], y_ann),
            fontsize=annotation_fontsize,
            ha='center', va='top', color=color,
            arrowprops=dict(arrowstyle='-', color=color, alpha=0.6, lw=1.0),
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5),
            zorder=5,
        )
        annotated_count += 1


def peak_recognize_for_plotting(
    tau,
    lt,
    ax=None,
    color='k',
    min_prominence_frac=0.02,
    min_height_frac=0.01,
    max_peaks=None,
    detect_shoulders=True,
    shoulder_prominence_frac=0.1,
    shoulder_min_sep_logtau=0.1,
    shoulder_min_height_frac=0.11,
    annotate=True,
    draw_fit=True,
    annotation_fontsize=9,
    annotate_tau_range_ns=None,
    annotation_y_ref=None,
    annotation_lane_offset=0,
    annotation_first_lane_extra=0,
):
    """
    Detects peaks in a PALS lifetime distribution and fits a skew-normal
    (skewed Gaussian) to each one in log(τ) space — the natural domain for
    MELT distributions on a log-x plot.

    For each peak returns (and optionally annotates on *ax*):
        τ_mean  : mean of the fitted skew-normal, mapped back to ps
        σ       : half-width of the ±1σ interval, mapped back to ps
        I       : fractional intensity (sum of lt over the peak's basin)
        α       : skew shape parameter (0 = symmetric, >0 = right-skewed)

    Parameters
    ----------
    tau, lt : 1D array-like
        Lifetime grid (ps) and distribution values.
    ax : matplotlib.axes.Axes, optional
        If provided and *annotate* is True, draws the fit curve and
        "τ ± σ, I, α" labels on this axis.
    color : str
        Colour for fit curve and annotations.
    min_prominence_frac, min_height_frac : float
        Thresholds passed to scipy.signal.find_peaks, expressed as fractions
        of max(lt).
    max_peaks : int, optional
        Keep only the *max_peaks* most prominent peaks. None = keep all.
    detect_shoulders : bool
        If True, also locate shoulder components via peaks of the (smoothed)
        negative second derivative of lt in log(τ) — picks up bumps that
        aren't local maxima of lt itself.
    shoulder_prominence_frac : float
        Shoulder prominence threshold, as a fraction of max(-d²lt/dx²).
    shoulder_min_sep_logtau : float
        Minimum separation (in natural log-τ units) between a shoulder
        candidate and the nearest primary peak, to avoid duplicates.
    shoulder_min_height_frac : float
        Minimum lt value at a shoulder candidate, expressed as a fraction
        of max(lt). Stricter than min_height_frac (which applies to primary
        peaks) because shoulders on the low-intensity tails are almost
        always smoothing artefacts.
    annotate : bool
        Draw text labels on *ax*.
    draw_fit : bool
        Overlay the fitted skew-normal curves on *ax*.

    Returns
    -------
    list of dicts with keys:
        tau_mean, sigma, intensity, skew, fwhm, tau_low, tau_high
    """
    # Thin wrapper around peak_recognize (math) + _draw_peaks_on_ax (drawing).
    # Behavior is unchanged: same signature, same return shape, same axis
    # mutation when ax is given.
    fits, fit_curves = peak_recognize(
        tau, lt,
        min_prominence_frac=min_prominence_frac,
        min_height_frac=min_height_frac,
        max_peaks=max_peaks,
        detect_shoulders=detect_shoulders,
        shoulder_prominence_frac=shoulder_prominence_frac,
        shoulder_min_sep_logtau=shoulder_min_sep_logtau,
        shoulder_min_height_frac=shoulder_min_height_frac,
    )
    if not fits:
        return []

    if ax is not None and (draw_fit or annotate):
        # y_ref for annotation lane positioning: explicit override wins,
        # otherwise the max of the clipped lt (same as the previous code path).
        if annotation_y_ref is not None:
            y_ref = annotation_y_ref
        else:
            lt_arr = np.asarray(lt, dtype=float).flatten()
            lt_arr = np.clip(lt_arr[lt_arr > -np.inf], 0.0, None)
            y_ref = float(lt_arr.max()) if lt_arr.size else 1.0

        _draw_peaks_on_ax(
            ax, fits, fit_curves,
            color=color,
            draw_fit=draw_fit,
            annotate=annotate,
            annotation_fontsize=annotation_fontsize,
            annotate_tau_range_ns=annotate_tau_range_ns,
            y_ref=y_ref,
            annotation_lane_offset=annotation_lane_offset,
            annotation_first_lane_extra=annotation_first_lane_extra,
        )

    return fits


# ---------------------------------------------------------------------------
# Per-component lifetime plot + paper-ready table
# ---------------------------------------------------------------------------

def plot_and_print_lifetime_components(
    target_samples,
    custom_colors,
    custom_labels=None,
    entries=None,
    plot_dir="Plots",
    title=None,
):
    """
    For each sample in *target_samples*, plots its lifetime distribution (`lt`
    solid, `lt_maxEnt` dashed) with overlaid skew-normal fits and prints a
    formatted table of (τ_mean, σ, I%, α, FWHM) ready for a paper.

    Parameters
    ----------
    target_samples : list of str
    custom_colors : list of str
    custom_labels : list of str, optional
    entries : list of dict
        Pre-filtered list of result dicts. Must contain exactly one entry per
        sample in *target_samples*; ValueError is raised otherwise.
    plot_dir : str
    title : str, optional
    """
    if custom_labels is None:
        custom_labels = target_samples

    sample_data = _select_entries_by_sample(target_samples, entries)
    if not sample_data:
        print("No samples matched — entries list is empty or contains none of target_samples.")
        return

    # --- Plot ----------------------------------------------------------------
    n = len(target_samples)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    # Cache per-sample fit results so we can reuse them for the printed table
    fit_by_sample = {}

    for idx, (sample, color, label) in enumerate(zip(target_samples, custom_colors, custom_labels)):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        if sample not in sample_data:
            ax.set_visible(False)
            continue

        entry = sample_data[sample]
        tau      = entry['tau']
        lt       = entry['lt']
        lt_maxEnt = entry.get('lt_maxEnt')

        lt_maxEnt_arr = np.asarray(lt_maxEnt).flatten() if lt_maxEnt is not None else None
        candidates = [np.nanmax(lt)] if np.any(np.isfinite(lt)) else []
        if lt_maxEnt_arr is not None and np.any(np.isfinite(lt_maxEnt_arr)):
            candidates.append(np.nanmax(lt_maxEnt_arr))
        if not candidates:
            print(f"WARNING: sample '{sample}' has no finite values in lt/lt_maxEnt — "
                  f"skipping plot. params={entry.get('params', {})}")
            ax.set_visible(False)
            continue
        lt_maxEnt = lt_maxEnt_arr
        ax.semilogx(tau, lt, color=color, linewidth=1.0)
        if lt_maxEnt is not None:
            ax.semilogx(tau, lt_maxEnt, color=color, linewidth=0.8, linestyle='--')
        y_max = max(candidates)
        ax.set_xlim(100, 5000)
        ax.set_ylim(0, y_max * 1.35)
        ax.set_xlabel('τ (ps)', fontsize=10)
        ax.set_ylabel('Intensity (Normalized)', fontsize=10)
        ax.set_title(label, fontsize=11)

        fits = peak_recognize_for_plotting(tau, lt, ax=ax, color=color)
        fit_by_sample[sample] = fits

    # Hide unused axes
    for idx in range(len(target_samples), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig_title = title or "Lifetime Components"
    fig.suptitle(fig_title, fontsize=13, y=1.01)
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    safe = fig_title.replace('\n', '_').replace(' ', '_').replace('/', '_')
    plt.savefig(os.path.join(plot_dir, f"{safe}_components.png"), bbox_inches='tight', dpi=300)
    plt.show()

    # --- Print table (skew-normal fit values) --------------------------------
    sep = "-" * 92
    print(f"\n{'Sample':<20} | {'τ ± σ (ps)':>22} | {'I (%)':>10} | {'skew α':>9} | {'FWHM (ps)':>12}")
    print(sep)
    for sample, label in zip(target_samples, custom_labels):
        fits = fit_by_sample.get(sample)
        if not fits:
            continue
        for i, fit in enumerate(fits):
            sample_col = label if i == 0 else ""
            tau_str = f"{fit['tau_mean']:.2f} ± {fit['sigma']:.2f}"
            print(
                f"{sample_col:<20} | {tau_str:>22} | "
                f"{fit['intensity'] * 100:>10.3f} | {fit['skew']:>+9.4f} | {fit['fwhm']:>12.2f}"
            )
        print(sep)


# ---------------------------------------------------------------------------
# Fit diagnostics plot (data vs model, residuals, chi², convergence)
# ---------------------------------------------------------------------------

def plot_fits(
    target_samples,
    custom_labels=None,
    entries=None,
    plot_dir="Plots",
):
    """
    For each sample in *target_samples*, creates a 2×2 diagnostic figure:
      [0,0] Data vs Fit (semilogy)
      [0,1] Weighted residuals
      [1,0] Chi² per iteration (semilogy)
      [1,1] Convergence per iteration (semilogy)

    One PNG is saved per sample.

    Parameters
    ----------
    target_samples : list of str
    custom_labels : list of str, optional
    entries : list of dict
        Pre-filtered list of result dicts (one per sample).
    plot_dir : str
    """
    import matplotlib.pyplot as plt

    if custom_labels is None:
        custom_labels = target_samples

    sample_data = _select_entries_by_sample(target_samples, entries)
    label_map = dict(zip(target_samples, custom_labels))

    os.makedirs(plot_dir, exist_ok=True)

    for sample in target_samples:
        if sample not in sample_data:
            print(f"[plot_fits] No data found for '{sample}', skipping.")
            continue

        entry = sample_data[sample]
        label = label_map.get(sample, sample)

        D           = np.asarray(entry["D"]).flatten()
        MOD         = np.asarray(entry["MOD"]).flatten()
        chi2save    = np.asarray(entry["chi2save"]).flatten()
        convsave    = np.asarray(entry["convsave"]).flatten()
        psperchannel = entry["psperchannel"]

        time = np.arange(len(D)) * psperchannel
        resid = (D - MOD) * np.abs(D - MOD) / np.maximum(MOD, 1e-10)

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle(label, fontsize=12)

        # [0,0] Data vs Fit
        axes[0, 0].semilogy(time, D,   '.', markersize=2, label='data')
        axes[0, 0].semilogy(time, MOD,       linewidth=1,   label='fit')
        axes[0, 0].set_xlabel('t (ps)', fontsize=12)
        axes[0, 0].set_ylabel('counts', fontsize=12)
        axes[0, 0].legend(fontsize=9)

        # [0,1] Weighted residuals
        axes[0, 1].plot(time, resid, linewidth=0.8)
        axes[0, 1].axhline(0, color='black', linewidth=1)
        axes[0, 1].set_title('Weighted Residuals')
        axes[0, 1].set_xlabel('t (ps)', fontsize=12)
        axes[0, 1].set_ylabel('weighted residuals', fontsize=12)

        # [1,0] Chi² per iteration
        axes[1, 0].semilogy(chi2save, linewidth=1,
                            label=f"final={chi2save[-1]:.3f}" if not np.isnan(chi2save[-1]) else "")
        axes[1, 0].set_title('Chi² per iteration')
        axes[1, 0].set_xlabel('iteration', fontsize=12)
        axes[1, 0].set_ylabel('chi²', fontsize=12)
        axes[1, 0].legend(fontsize=9)

        # [1,1] Convergence per iteration
        axes[1, 1].semilogy(convsave, linewidth=1,
                            label=f"final={convsave[-1]:.2e}" if not np.isnan(convsave[-1]) else "")
        axes[1, 1].set_title('Convergence per iteration')
        axes[1, 1].set_xlabel('iteration', fontsize=12)
        axes[1, 1].set_ylabel('conv', fontsize=12)
        axes[1, 1].legend(fontsize=9)

        fig.tight_layout()

        safe = label.replace('\n', '_').replace(' ', '_').replace('/', '_')
        out_path = os.path.join(plot_dir, f"{safe}_fits.png")
        plt.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.show()
        plt.close(fig)
        print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Lifetime components vs. a user-supplied numerical property
# ---------------------------------------------------------------------------

def plot_lifetime_vs_property(
    target_samples,
    custom_param,
    custom_colors,
    custom_labels=None,
    entries=None,
    x_label="Property",
    plot_dir="Plots",
    title=None,
):
    """
    Plots each lifetime component's mean lifetime and intensity against a
    user-supplied numerical property (one value per sample).

    Creates a grid of 2 columns × n rows, where n = max number of lifetime
    components found across all samples:
      - Left column  (col 0): τ_mean vs property, error bars = ±FWHM/2
      - Right column (col 1): Intensity (%) vs property, error bars = ±σ_I (%)

    Parameters
    ----------
    target_samples : list of str
    custom_param : array-like, same length as target_samples
        Numerical property value for each sample (e.g. film thickness, energy).
    custom_colors : list of str
    custom_labels : list of str, optional
    entries : list of dict
        Pre-filtered list of result dicts (one per sample).
    x_label : str
        Label for the x-axis on all subplots.
    plot_dir : str
    title : str, optional
    """
    custom_param = np.asarray(custom_param, dtype=float)
    if len(custom_param) != len(target_samples):
        raise ValueError("custom_param must have the same length as target_samples.")
    if custom_labels is None:
        custom_labels = target_samples

    sample_data = _select_entries_by_sample(target_samples, entries)
    if not sample_data:
        print("No samples matched — entries list is empty or contains none of target_samples.")
        return

    # Find max number of components across matched samples
    n_components = 0
    for sample in target_samples:
        if sample in sample_data:
            tms = np.asarray(sample_data[sample]['lt_taumeans']).flatten()
            valid = np.sum(~np.isnan(tms))
            n_components = max(n_components, int(valid))

    if n_components == 0:
        print("No valid lifetime components found in the results.")
        return

    fig, axes = plt.subplots(n_components, 2, figsize=(10, 4 * n_components), squeeze=False)

    for comp_idx in range(n_components):
        ax_tau = axes[comp_idx][0]
        ax_int = axes[comp_idx][1]

        ax_tau.set_xlabel(x_label, fontsize=10)
        ax_tau.set_ylabel(f'τ_{comp_idx + 1} (ps)', fontsize=10)
        ax_tau.set_title(f'Component {comp_idx + 1} — Mean Lifetime', fontsize=11)

        ax_int.set_xlabel(x_label, fontsize=10)
        ax_int.set_ylabel(f'I_{comp_idx + 1} (%)', fontsize=10)
        ax_int.set_title(f'Component {comp_idx + 1} — Intensity', fontsize=11)

        for sample, color, label, xval in zip(target_samples, custom_colors, custom_labels, custom_param):
            if sample not in sample_data:
                continue
            entry = sample_data[sample]
            taumeans    = np.asarray(entry['lt_taumeans']).flatten()
            intensities = np.asarray(entry['lt_intensities']).flatten()
            errors      = np.asarray(entry['lt_errors']).flatten()
            widths      = np.asarray(entry['lt_widths']).flatten()

            if comp_idx >= len(taumeans) or np.isnan(taumeans[comp_idx]):
                continue

            tm = taumeans[comp_idx]
            it = intensities[comp_idx] * 100.0
            er = errors[comp_idx]
            wd = widths[comp_idx]

            tau_err = wd / 2.0 if not np.isnan(wd) else None
            int_err = er       if not np.isnan(er)  else None

            ax_tau.errorbar(
                xval, tm,
                yerr=tau_err,
                fmt='o', color=color, label=label,
                capsize=4, markersize=6, linewidth=1.2,
            )
            ax_int.errorbar(
                xval, it,
                yerr=int_err,
                fmt='s', color=color, label=label,
                capsize=4, markersize=6, linewidth=1.2,
            )

        # Add legend only on the first row
        if comp_idx == 0:
            ax_tau.legend(loc='best', fontsize=8)
            ax_int.legend(loc='best', fontsize=8)

    fig_title = title or f"Lifetime Components vs {x_label}"
    fig.suptitle(fig_title, fontsize=13)
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    safe = fig_title.replace('\n', '_').replace(' ', '_').replace('/', '_')
    plt.savefig(os.path.join(plot_dir, f"{safe}.png"), bbox_inches='tight', dpi=300)
    plt.show()


# ---------------------------------------------------------------------------
# BatchRunner — owns file_resolution_map and main_dir so run() needs no globals
# ---------------------------------------------------------------------------

class BatchRunner:
    """
    Runs pyMELT analyses for parameter sweeps and saves results to disk.

    Parameters
    ----------
    main_dir : str
        Directory containing the input files. Select batch_data explicitly
        when using outputs from the optional MELT_preparer script.
    file_resolution_map : dict
        Maps each filename (e.g. 'WB100_10keV.dat') to its ResolutionFunction.
    output_dir : str
        Directory where .npz result files are written.
    """

    def __init__(self, main_dir: str, file_resolution_map: dict, output_dir: str = "AnalysisResults"):
        self.main_dir = main_dir
        self.file_resolution_map = file_resolution_map
        self.output_dir = output_dir
        self._computed: set = self._load_computed_set()

    def _load_computed_set(self) -> set:
        """Loads the set of already-computed filenames from manifest.json (called once at init)."""
        manifest_path = os.path.join(self.output_dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            return set()
        with open(manifest_path, "r", encoding="utf-8") as fh:
            try:
                return {entry["file"] for entry in json.load(fh)}
            except (json.JSONDecodeError, KeyError):
                return set()

    def already_computed(self, param_dict: dict) -> bool:
        """Returns True if this exact parameter combination has already been saved."""
        canonical = json.dumps(param_dict, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest() + ".npz" in self._computed

    def run(self, param_dict: dict):
        """
        Runs pyMELT for a single parameter combination.

        Returns (tau_grid, lt_f2_norm, lt_max_ent_norm) on success, or None if
        the file has no mapped resolution function.
        """
        current_file = param_dict.get('name_file', DATA_PARAMS['name_file'])

        if current_file not in self.file_resolution_map:
            print(f"Error: Skipping run. No resolution function mapped for '{current_file}'.")
            return None

        resolution = self.file_resolution_map[current_file]
        config, sim_params = _build_config(
            DATA_PARAMS, DEFAULT_SIMULATION_PARAMS, resolution, MELT_PARAMS, DEFAULT_PARAMS
        )

        # Override defaults with whatever the sweep dict provides
        override_map = {
            'name_file':       (str,   lambda v: setattr(config, 'name_file',       v)),
            'Ntau':            (int,   lambda v: setattr(config, 'Ntau',            v)),
            'cutoff':          (float, lambda v: setattr(config, 'cutoff',          v)),
            'entweight_start': (float, lambda v: setattr(config, 'entweight_start', v)),
            'entweight_end':   (float, lambda v: setattr(config, 'entweight_end',   v)),
            'cutoff_chi2':     (float, lambda v: setattr(config, 'cutoff_chi2',     v)),
            'binning':         (int,   lambda v: setattr(config, 'binning',         v)),
            'stop_data':       (int,   lambda v: setattr(config, 'stop_data',       v)),
            'start_bg':       (int,   lambda v: setattr(config, 'stop_data'-300,       v)),
            'stop_bg':        (int,   lambda v: setattr(config, 'stop_data',        v)),
            'left_of_max':     (int,   lambda v: setattr(config, 'left_of_max',     v)),
            'left_of_max_t0':  (int,   lambda v: setattr(config, 'left_of_max_t0',  v)),
        }
        for key, (cast, setter) in override_map.items():
            if key in param_dict:
                setter(cast(param_dict[key]))

        if 'name_file' in param_dict:
            # Resolve the chosen file directly, without changing process cwd.
            # Cache parameters keep their original relative filename.
            config.name_file = str((Path(self.main_dir).expanduser() / config.name_file).resolve())

        with contextlib.redirect_stdout(io.StringIO()):
            print(f'Parameters used: {config}')
            py_melt = pyMELT(config)

            try:
                if 'name_file' in param_dict:
                    py_melt.load_data(None)
                else:
                    py_melt.load_data(sim_params)

                py_melt.runMELT()

                tau_grid        = py_melt.tau.flatten()
                f2_norm         = py_melt.f2.flatten();         f2_norm        /= np.sum(f2_norm)
                f_max_ent_norm  = py_melt.f_max_ent.flatten(); f_max_ent_norm /= np.sum(f_max_ent_norm)
                counts          = np.sum(py_melt.Ds) if hasattr(py_melt, 'Ds') else 0
                bg              = py_melt.bg if hasattr(py_melt, 'bg') else 0.0
                lt_intensities  = getattr(py_melt, 'lt_intensities', np.array([np.nan]))
                lt_taumeans     = getattr(py_melt, 'lt_taumeans',    np.array([np.nan]))
                lt_errors       = getattr(py_melt, 'lt_errors',      np.array([np.nan]))
                lt_widths       = getattr(py_melt, 'lt_widths',      np.array([np.nan]))
                D               = py_melt.D.flatten() if hasattr(py_melt, 'D') else np.array([np.nan])
                MOD             = py_melt.MOD.flatten() if hasattr(py_melt, 'MOD') else np.array([np.nan])
                chi2save        = np.array(py_melt.chi2save) if hasattr(py_melt, 'chi2save') else np.array([np.nan])
                convsave        = np.array(py_melt.convsave) if hasattr(py_melt, 'convsave') else np.array([np.nan])
                psperchannel    = float(py_melt.config.psperchannel) if hasattr(py_melt, 'config') else np.nan

                return (tau_grid, f2_norm, f_max_ent_norm, counts, bg,
                        lt_intensities, lt_taumeans, lt_errors, lt_widths,
                        D, MOD, chi2save, convsave, psperchannel)

            except Exception:
                traceback.print_exc()
                tau = py_melt.tau.flatten()
                _nan = np.array([np.nan])
                return (tau, np.zeros_like(tau), np.zeros_like(tau), 0, 0.0,
                        _nan, _nan, _nan, _nan,
                        _nan, _nan, _nan, _nan, np.nan)

    def save(self, param_dict: dict, result: tuple):
        """
        Saves (tau, lt, lt_maxEnt) and the parameter dict to a compressed .npz file.
        The filename is built from the sorted parameter dict entries.

        Additionally updates manifest.json in self.output_dir so that saved
        parameter combinations can be queried without opening any .npz files.
        """
        os.makedirs(self.output_dir, exist_ok=True)
        tau, lt, lt_max_ent, counts, bg, lt_intensities, lt_taumeans, lt_errors, lt_widths, \
            D, MOD, chi2save, convsave, psperchannel = result

        canonical = json.dumps(param_dict, sort_keys=True)
        basename = hashlib.sha256(canonical.encode()).hexdigest()
        filename = os.path.join(self.output_dir, basename + ".npz")
        np.savez_compressed(
            filename,
            tau=tau, lt=lt, lt_maxEnt=lt_max_ent, counts=counts, bg=bg,
            lt_intensities=lt_intensities, lt_taumeans=lt_taumeans,
            lt_errors=lt_errors, lt_widths=lt_widths,
            D=D, MOD=MOD, chi2save=chi2save, convsave=convsave,
            psperchannel=psperchannel,
            params=json.dumps(param_dict),
        )
        #print(f"Saved: {filename}")

        self._update_manifest(basename + ".npz", param_dict)
        self._computed.add(basename + ".npz")

    def _update_manifest(self, basename: str, param_dict: dict) -> None:
        """
        Upserts one entry in manifest.json located in self.output_dir.

        Each entry is a dict:
            {"file": "<basename>.npz", "params": {<param_dict>}}

        If an entry whose "file" matches *basename* already exists it is
        replaced; otherwise a new entry is appended.  The file is written
        atomically via a .tmp sibling to protect against mid-write crashes.
        """
        manifest_path = os.path.join(self.output_dir, "manifest.json")

        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as fh:
                try:
                    manifest = json.load(fh)
                except json.JSONDecodeError:
                    manifest = []
        else:
            manifest = []

        new_entry = {"file": basename, "params": param_dict}
        for i, entry in enumerate(manifest):
            if entry.get("file") == basename:
                manifest[i] = new_entry
                break
        else:
            manifest.append(new_entry)

        import time # Add this to the top of your file if not already there

        tmp_path = manifest_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
            
        # Retry loop to bypass temporary Windows file locks
        max_retries = 10
        for attempt in range(max_retries):
            try:
                os.replace(tmp_path, manifest_path)
                break  # Success, exit the loop
            except PermissionError:
                if attempt < max_retries - 1:
                    time.sleep(0.1)  # Wait 100ms before trying again
                else:
                    raise  # If it still fails after 10 tries, throw the error

    def load_one(self, param_dict: dict) -> tuple:
        """
        Loads a single previously-saved result by its exact parameter dict.

        Returns (tau, lt, lt_maxEnt) as ndarrays, or None if not found.
        """
        canonical = json.dumps(param_dict, sort_keys=True)
        basename = hashlib.sha256(canonical.encode()).hexdigest() + ".npz"
        npz_path = os.path.join(self.output_dir, basename)
        if not os.path.isfile(npz_path):
            return None
        data = np.load(npz_path)

        _nan = np.array([np.nan])
        counts         = data["counts"]         if "counts"         in data else 0
        bg             = data["bg"]             if "bg"             in data else 0.0
        lt_intensities = data["lt_intensities"] if "lt_intensities" in data else _nan
        lt_taumeans    = data["lt_taumeans"]    if "lt_taumeans"    in data else _nan
        lt_errors      = data["lt_errors"]      if "lt_errors"      in data else _nan
        lt_widths      = data["lt_widths"]      if "lt_widths"      in data else _nan
        return (data["tau"], data["lt"], data["lt_maxEnt"], counts, bg,
                lt_intensities, lt_taumeans, lt_errors, lt_widths)

    def load_one_full(self, param_dict: dict):
        """
        Loads a single previously-saved result by its exact parameter dict and
        returns a full dict with the same schema as entries from `load()`.

        Returns None if no saved result matches.
        """
        canonical = json.dumps(param_dict, sort_keys=True)
        basename = hashlib.sha256(canonical.encode()).hexdigest() + ".npz"
        npz_path = os.path.join(self.output_dir, basename)
        if not os.path.isfile(npz_path):
            return None
        data = np.load(npz_path)
        _nan = np.array([np.nan])
        return {
            "params":         json.loads(str(data["params"])),
            "tau":            data["tau"],
            "lt":             data["lt"],
            "lt_maxEnt":      data["lt_maxEnt"],
            "counts":         data["counts"]         if "counts"         in data else 0,
            "bg":             data["bg"]             if "bg"             in data else 0.0,
            "lt_intensities": data["lt_intensities"] if "lt_intensities" in data else _nan,
            "lt_taumeans":    data["lt_taumeans"]    if "lt_taumeans"    in data else _nan,
            "lt_errors":      data["lt_errors"]      if "lt_errors"      in data else _nan,
            "lt_widths":      data["lt_widths"]      if "lt_widths"      in data else _nan,
            "D":              data["D"]              if "D"              in data else _nan,
            "MOD":            data["MOD"]            if "MOD"            in data else _nan,
            "chi2save":       data["chi2save"]       if "chi2save"       in data else _nan,
            "convsave":       data["convsave"]       if "convsave"       in data else _nan,
            "psperchannel":   float(data["psperchannel"]) if "psperchannel" in data else np.nan,
        }

    def load(self, param_filter: dict) -> list:
        """
        Returns all saved results whose parameter dicts are a superset of
        *param_filter*.

        Uses manifest.json to identify matching files; only matching .npz
        files are opened.

        Parameters
        ----------
        param_filter : dict
            Partial parameter dict, e.g. ``{'Ntau': 300}`` or
            ``{'Ntau': 300, 'binning': 3}``.  Pass ``{}`` to load everything.

        Returns
        -------
        list of dict
            Each element: ``{'params': dict, 'tau': ndarray,
            'lt': ndarray, 'lt_maxEnt': ndarray}``.

        Raises
        ------
        FileNotFoundError
            If manifest.json does not exist in self.output_dir.
        """
        manifest_path = os.path.join(self.output_dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"No manifest found at '{manifest_path}'. "
                "Run save() at least once to create it."
            )

        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        results = []
        for entry in manifest:
            saved_params = entry["params"]
            if all(saved_params.get(k) == v for k, v in param_filter.items()):
                npz_path = os.path.join(self.output_dir, entry["file"])
                data = np.load(npz_path)
                _nan = np.array([np.nan])
                results.append({
                    "params":         json.loads(str(data["params"])),
                    "tau":            data["tau"],
                    "lt":             data["lt"],
                    "lt_maxEnt":      data["lt_maxEnt"],
                    "counts":         data["counts"]         if "counts"         in data else 0,
                    "bg":             data["bg"]             if "bg"             in data else 0.0,
                    "lt_intensities": data["lt_intensities"] if "lt_intensities" in data else _nan,
                    "lt_taumeans":    data["lt_taumeans"]    if "lt_taumeans"    in data else _nan,
                    "lt_errors":      data["lt_errors"]      if "lt_errors"      in data else _nan,
                    "lt_widths":      data["lt_widths"]      if "lt_widths"      in data else _nan,
                    "D":              data["D"]              if "D"              in data else _nan,
                    "MOD":            data["MOD"]            if "MOD"            in data else _nan,
                    "chi2save":       data["chi2save"]       if "chi2save"       in data else _nan,
                    "convsave":       data["convsave"]       if "convsave"       in data else _nan,
                    "psperchannel":   float(data["psperchannel"]) if "psperchannel" in data else np.nan,
                })

        return results
