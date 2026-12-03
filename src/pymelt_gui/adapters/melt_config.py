"""Form payload -> MELTConfig + cache param_dict.

The frontend sends one selected file's full state:

    {
        "folder":          "<absolute path>",
        "file": {
            "name":          "WB100_10keV.dat",
            "resolution_key":"RESOLUTION_10keV",
            "data":          { left_of_max, left_of_max_t0, stop_data, binning, psperchannel },
            "background":    { start_bg, stop_bg },
            "melt":          { Ntau, cutoff, entweight_start, entweight_end, cutoff_chi2 },
        }
    }

We split that into:

  - `MELTConfig`  consumed by pyMELT
  - `param_dict`  used by BatchRunner.already_computed / save for the cache hash.
                  Must match the shape of dicts produced by `create_combinations`
                  in batch_runner.py so notebook caches collide with GUI caches.
"""

from __future__ import annotations

from typing import Any

# These resolve via the sys.path injection in pymelt_gui/__init__.py
from batch_params import (  # type: ignore
    DATA_PARAMS,
    DEFAULT_PARAMS,
    MELT_PARAMS,
)
from data_classes import MELTConfig  # type: ignore

# Phase 8: resolutions go through the override layer so GUI edits take effect
# without a restart. `get_resolution_function` falls back to RESOLUTION_REGISTRY
# when the JSON file is absent.
from pymelt_gui.resolutions_store import get_resolution_function
# Phase 10: server-side validation as a defense-in-depth backstop for the
# client-side validator.
from pymelt_gui.validation import hard_validate_file


class AdapterError(ValueError):
    """Raised for bad form payloads. Routes catch and return 400."""


def _need(d: dict, key: str, where: str):
    if key not in d:
        raise AdapterError(f"{where}: missing '{key}'")
    return d[key]


# Phase 3: the canonical 7-key cache namespace (mirrors melt_batch.py's
# PARAMS_TO_STUDY). Single runs always hash exactly these so GUI runs keep
# colliding with notebook caches. Sweeping a *pinned* data/bg param (stop_data,
# left_of_max, …) would otherwise collide every combo to one hash, so the sweep
# adapter passes those axis names as `extra_hash_keys` to widen the namespace —
# but only for the keys actually being swept (decided in GUI_plan §7 phase 3).
CANONICAL_HASH_KEYS = (
    "name_file", "Ntau", "cutoff", "cutoff_chi2",
    "entweight_start", "entweight_end", "binning",
)


def melt_config_from_payload(
    payload: dict, *,
    extra_hash_keys: "set[str] | None" = None,
    resolution_override: "dict | None" = None,
    resolution_hash: "dict | None" = None,
) -> tuple[MELTConfig, dict, str]:
    """Returns (MELTConfig, param_dict, folder_path).

    `extra_hash_keys` widens the cache key with normally-pinned params that are
    being swept this run (e.g. {"stop_data", "start_bg"}). Omit it (single runs)
    to keep the canonical 7-key hash.

    Phase 5 (resolution sweeping): `resolution_override` is an IRF dict
    `{n_gauss, FWHM, intensity, shift}` used *instead of* the file's
    `resolution_key` preset; `resolution_hash` is a small `{res_<field>_<g>:
    value}` dict merged into the cache key so each IRF variant gets its own
    .npz. Both default to None → all existing callers are unchanged.
    """
    folder = str(_need(payload, "folder", "payload")).strip()
    if not folder:
        raise AdapterError("payload: folder is empty")

    f = _need(payload, "file", "payload")
    name = str(_need(f, "name", "file"))
    res_key = str(_need(f, "resolution_key", "file"))
    if resolution_override is not None:
        from data_classes import ResolutionFunction  # type: ignore
        resolution = ResolutionFunction(
            n_gauss=int(resolution_override["n_gauss"]),
            FWHM=resolution_override["FWHM"],
            intensity=resolution_override["intensity"],
            shift=resolution_override["shift"],
        )
    else:
        try:
            resolution = get_resolution_function(res_key)
        except KeyError as exc:
            raise AdapterError(str(exc))

    # Phase 10: hard validation (dtype + positivity + pair rules) before we
    # touch any pyMELT defaults. Surfaces a 400 with all errors joined.
    errs = hard_validate_file(f)
    if errs:
        raise AdapterError("; ".join(errs))

    data = f.get("data") or {}
    bg = f.get("background") or {}
    melt = f.get("melt") or {}

    def _pick(d, key, fallback):
        v = d.get(key, fallback)
        return v if v is not None else fallback

    left_of_max     = int(  _pick(data, "left_of_max",     DATA_PARAMS["left_of_max"]))
    left_of_max_t0  = int(  _pick(data, "left_of_max_t0",  DATA_PARAMS["left_of_max_t0"]))
    stop_data       = int(  _pick(data, "stop_data",       DATA_PARAMS["stop_data"]))
    binning         = int(  _pick(data, "binning",         DATA_PARAMS["binning"]))
    psperchannel    = float(_pick(data, "psperchannel",    DATA_PARAMS["psperchannel"]))

    start_bg = int(_pick(bg, "start_bg", DATA_PARAMS["start_bg"]))
    stop_bg  = int(_pick(bg, "stop_bg",  DATA_PARAMS["stop_bg"]))

    Ntau            = int(  _pick(melt, "Ntau",            DEFAULT_PARAMS["Ntau"]))
    cutoff          = float(_pick(melt, "cutoff",          MELT_PARAMS["cutoff"]))
    entweight_start = float(_pick(melt, "entweight_start", MELT_PARAMS["entweight_start"]))
    entweight_end   = float(_pick(melt, "entweight_end",   MELT_PARAMS["entweight_end"]))
    cutoff_chi2     = float(_pick(melt, "cutoff_chi2",     MELT_PARAMS["cutoff_chi2"]))

    config = MELTConfig(
        name_file=name,
        left_of_max=left_of_max,
        left_of_max_t0=left_of_max_t0,
        stop_data=stop_data,
        start_bg=start_bg,
        stop_bg=stop_bg,
        psperchannel=psperchannel,
        binning=binning,
        resolutionFunction=resolution,
        cutoff=cutoff,
        entweight_start=entweight_start,
        entweight_end=entweight_end,
        cutoff_chi2=cutoff_chi2,
        saveTcmat=False,
        log_results=False,
        Ntau=Ntau,
        enditer=DEFAULT_PARAMS["enditer"],
        const=DEFAULT_PARAMS["const"],
        increment=DEFAULT_PARAMS["increment"],
        ll_tau=DEFAULT_PARAMS["ll_tau"],
        b=DEFAULT_PARAMS["b"],
        chanshift=DEFAULT_PARAMS["chanshift"],
        tau_start=DEFAULT_PARAMS["tau_start"],
        tau_end=DEFAULT_PARAMS["tau_end"],
    )

    # The param_dict shape must mirror what melt_batch.py's PARAMS_TO_STUDY
    # produces for production sweeps — same 7 axes, same order via sort_keys —
    # so a GUI run shares the existing notebook cache. Pinned data params
    # (stop_data, left_of_max, left_of_max_t0, start_bg, stop_bg, psperchannel)
    # stay out of the hash; editing them in the UI does NOT invalidate the
    # cache (matches the notebook's convention — a separate "force recompute"
    # affordance lands in a later phase).
    param_dict: dict[str, Any] = {
        "name_file": name,
        "Ntau": Ntau,
        "cutoff": cutoff,
        "cutoff_chi2": cutoff_chi2,
        "entweight_start": entweight_start,
        "entweight_end": entweight_end,
        "binning": binning,
    }

    # Phase 3: widen the hash with swept-but-normally-pinned params so each
    # combo gets a distinct cache entry. Only keys in extra_hash_keys are added,
    # so an unswept run is byte-for-byte the canonical 7-key dict.
    if extra_hash_keys:
        resolvable = {
            "stop_data": stop_data,
            "left_of_max": left_of_max,
            "left_of_max_t0": left_of_max_t0,
            "psperchannel": psperchannel,
            "start_bg": start_bg,
            "stop_bg": stop_bg,
        }
        for key in sorted(extra_hash_keys):
            if key in param_dict:
                continue  # already canonical
            if key in resolvable:
                param_dict[key] = resolvable[key]
            else:
                raise AdapterError(f"cannot add unknown key '{key}' to cache hash")

    # Phase 5: resolution-sweep variants key their swept scalar into the hash
    # (e.g. res_FWHM_0 = 185.9) so each IRF variant caches separately.
    if resolution_hash:
        for key, value in resolution_hash.items():
            param_dict[str(key)] = float(value)

    return config, param_dict, folder
