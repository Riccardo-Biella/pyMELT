"""Discover comparable parameter variants in the batch cache manifest.

A comparison variant is the complete cache parameter dictionary with only
``name_file`` removed.  That makes the identity deliberately conservative:
two samples are comparable only when every hashed analysis/sweep value is the
same.  File-specific resolution presets are not part of the ordinary cache
namespace, while resolution *sweep* values are (``res_<field>_<index>``), so
the existing cache semantics remain the source of truth.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


_PARAMETER_ORDER = (
    "Ntau",
    "cutoff",
    "cutoff_chi2",
    "entweight_start",
    "entweight_end",
    "binning",
    "left_of_max",
    "left_of_max_t0",
    "stop_data",
    "psperchannel",
    "start_bg",
    "stop_bg",
)
_MISSING = object()


def _normalise(value: Any) -> Any:
    """Convert manifest values to stable, strict-JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): _normalise(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _signature(params: dict) -> str:
    return json.dumps(_normalise(params), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _parameter_sort_key(key: str) -> tuple[int, int | str]:
    try:
        return (0, _PARAMETER_ORDER.index(key))
    except ValueError:
        return (1, key)


def _format_value(value: Any) -> str:
    if value is _MISSING:
        return "default"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def discover_comparison_variants(
    manifest_entries: Iterable[dict],
    selected_files: Iterable[str],
    *,
    failed_hashes: set[str] | None = None,
) -> dict:
    """Return cache variants and coverage for ``selected_files``.

    Malformed manifest rows are ignored. Duplicate rows for the same hash are
    harmless; two *different* hashes for one sample/signature are reported as
    ambiguous and are never silently selected.
    """
    selected = list(dict.fromkeys(str(name) for name in selected_files if str(name)))
    selected_set = set(selected)
    failures = failed_hashes or set()

    groups: dict[str, dict] = {}
    for row in manifest_entries:
        if not isinstance(row, dict):
            continue
        params = row.get("params")
        cache_file = row.get("file")
        if not isinstance(params, dict) or not isinstance(cache_file, str):
            continue
        name = str(params.get("name_file") or "")
        if name not in selected_set:
            continue
        cache_hash = Path(cache_file).stem
        if not cache_hash:
            continue

        variant_params = {
            str(k): _normalise(v)
            for k, v in params.items()
            if str(k) != "name_file"
        }
        signature = _signature(variant_params)
        group = groups.setdefault(signature, {
            "params": variant_params,
            "hashes": {},
        })
        group["hashes"].setdefault(name, set()).add(cache_hash)

    parameter_keys = sorted(
        {key for group in groups.values() for key in group["params"]},
        key=_parameter_sort_key,
    )
    varying_parameters: list[str] = []
    for key in parameter_keys:
        values = {
            _signature({"value": group["params"].get(key, "__missing__")})
            for group in groups.values()
        }
        if len(values) > 1:
            varying_parameters.append(key)

    variants = []
    for signature, group in groups.items():
        params = group["params"]
        entries: dict[str, str] = {}
        ambiguous: list[str] = []
        for name in selected:
            hashes = sorted(group["hashes"].get(name, set()))
            if len(hashes) == 1:
                entries[name] = hashes[0]
            elif len(hashes) > 1:
                ambiguous.append(name)

        missing = [name for name in selected if name not in entries and name not in ambiguous]
        label_keys = varying_parameters or parameter_keys
        if label_keys:
            label = " · ".join(
                f"{key}={_format_value(params.get(key, _MISSING))}"
                for key in label_keys
            )
        else:
            label = "Cached settings"

        failed_samples = [
            name for name, cache_hash in entries.items()
            if cache_hash in failures
        ]
        variants.append({
            "id": hashlib.sha256(signature.encode("utf-8")).hexdigest(),
            "label": label,
            "params": params,
            "entries": entries,
            "coverage": len(entries),
            "total_samples": len(selected),
            "complete": len(entries) == len(selected) and not ambiguous,
            "missing_samples": missing,
            "ambiguous_samples": ambiguous,
            "failed_samples": failed_samples,
        })

    variants.sort(key=lambda item: (item["label"], item["id"]))
    return {
        "selected_files": selected,
        "varying_parameters": varying_parameters,
        "variants": variants,
    }

