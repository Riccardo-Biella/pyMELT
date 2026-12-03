"""Single-config pyMELT run as a background job.

Mirrors the relevant slice of `BatchRunner.run()` but with the GUI's
progress + cancel wiring. We deliberately do not extend BatchRunner here
(phase 6 is the approved touch point for that file); instead we instantiate
BatchRunner only for its cache-side methods (`already_computed`, `save`).

Result payload shape (what gets emitted on job:<id>:done):
    {
        "tau": [...],
        "lt":  [...],
        "lt_maxEnt": [...],
        "counts": int,
        "bg": float,
        "psperchannel": float,
        "lt_taumeans":  [...],
        "lt_intensities": [...],
        "lt_errors":    [...],
        "lt_widths":    [...],
        "param_hash":   "<sha256>",
        "cached":       bool,        # True when load skipped pyMELT entirely
        "elapsed":      float,       # seconds (0 when cached)
    }
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
import hashlib
import io
import json
import threading
import time
from pathlib import Path

import numpy as np

from pymelt_gui.config import CACHE_ROOT
from pymelt_gui.jobs.progress import ProgressEmitter
from pymelt_gui.sidecar import record_maxent_status, update_runtime_stats

# These imports come via the sys.path injection in pymelt_gui/__init__.py
from batch_runner import BatchRunner  # type: ignore
from data_classes import MELTConfig  # type: ignore
from melt import MELTCancelled, pyMELT  # type: ignore


def _param_hash(param_dict: dict) -> str:
    canonical = json.dumps(param_dict, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _specimen(param_dict: dict) -> str:
    """Human-friendly specimen name: drop the .dat suffix from name_file."""
    name = str(param_dict.get("name_file", "?"))
    return name[:-4] if name.lower().endswith(".dat") else name


def _fmt_val(v) -> str:
    """Compact value formatting for status labels (1e-06, 250, 1.4)."""
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e4):
            return f"{v:.3g}"
        return f"{v:g}"
    return str(v)


def _varying_keys(param_dicts: list[dict]) -> list[str]:
    """Phase 2: which param keys take more than one value across a sweep.

    These are the axes worth naming in the per-combo status line so the user
    can see *which* combination is running (e.g. binning=7), not just the
    specimen name repeated for every combo.
    """
    if not param_dicts:
        return []
    keys = [k for k in param_dicts[0] if k != "name_file"]
    return [k for k in keys if len({pd.get(k) for pd in param_dicts}) > 1]


def _combo_label(param_dict: dict, varying_keys: list[str]) -> str:
    """e.g. 'binning=7, cutoff=1e-06' — only the swept axes."""
    return ", ".join(f"{k}={_fmt_val(param_dict.get(k))}" for k in varying_keys)


def _result_from_npz(path: Path, param_hash: str) -> dict:
    data = np.load(path)
    _nan = np.array([np.nan])

    def _arr(key, fallback=_nan):
        return data[key].tolist() if key in data else fallback.tolist()

    return {
        "tau": _arr("tau"),
        "lt": _arr("lt"),
        "lt_maxEnt": _arr("lt_maxEnt"),
        "counts": int(data["counts"]) if "counts" in data else 0,
        "bg": float(data["bg"]) if "bg" in data else 0.0,
        "psperchannel": float(data["psperchannel"]) if "psperchannel" in data else float("nan"),
        "lt_taumeans": _arr("lt_taumeans"),
        "lt_intensities": _arr("lt_intensities"),
        "lt_errors": _arr("lt_errors"),
        "lt_widths": _arr("lt_widths"),
        "param_hash": param_hash,
        "cached": True,
        "elapsed": 0.0,
    }


def _maxent_converged(lt: np.ndarray) -> bool:
    """Phase 10: a run is 'converged' if the normalized lifetime distribution
    has any finite, positive value. All-NaN or all-zero output means the MaxEnt
    iteration didn't produce a usable distribution."""
    if lt is None or not isinstance(lt, np.ndarray) or lt.size == 0:
        return False
    finite = lt[np.isfinite(lt)]
    return bool(finite.size) and bool(np.any(finite > 0))


def _result_from_pymelt(py_melt: pyMELT, param_hash: str, elapsed: float) -> dict:
    _nan = np.array([np.nan])

    def _lst(arr):
        return np.asarray(arr).tolist()

    f2 = py_melt.f2.flatten()
    f_max = py_melt.f_max_ent.flatten()
    f2_sum = float(np.sum(f2))
    fme_sum = float(np.sum(f_max))
    f2_norm = (f2 / f2_sum) if f2_sum > 0 else np.zeros_like(f2)
    fme_norm = (f_max / fme_sum) if fme_sum > 0 else np.zeros_like(f_max)
    try:
        record_maxent_status(param_hash, _maxent_converged(f2_norm))
    except Exception:
        pass  # sidecar I/O must never break the run path

    return {
        "tau": _lst(py_melt.tau.flatten()),
        "lt": _lst(f2_norm),
        "lt_maxEnt": _lst(fme_norm),
        "counts": int(np.sum(py_melt.Ds)) if hasattr(py_melt, "Ds") else 0,
        "bg": float(py_melt.bg) if hasattr(py_melt, "bg") else 0.0,
        "psperchannel": float(py_melt.config.psperchannel),
        "lt_taumeans": _lst(getattr(py_melt, "lt_taumeans", _nan)),
        "lt_intensities": _lst(getattr(py_melt, "lt_intensities", _nan)),
        "lt_errors": _lst(getattr(py_melt, "lt_errors", _nan)),
        "lt_widths": _lst(getattr(py_melt, "lt_widths", _nan)),
        "param_hash": param_hash,
        "cached": False,
        "elapsed": elapsed,
    }


def _save_via_batch_runner(param_dict: dict, py_melt: pyMELT) -> None:
    """Hand the completed run to BatchRunner.save so manifest.json updates the same way notebook runs do."""
    runner = BatchRunner(
        main_dir=str(CACHE_ROOT.parent),  # unused for save()
        file_resolution_map={},           # unused for save()
        output_dir=str(CACHE_ROOT),
    )
    f2 = py_melt.f2.flatten()
    f_max = py_melt.f_max_ent.flatten()
    f2_sum = float(np.sum(f2))
    fme_sum = float(np.sum(f_max))
    f2_norm = (f2 / f2_sum) if f2_sum > 0 else np.zeros_like(f2)
    fme_norm = (f_max / fme_sum) if fme_sum > 0 else np.zeros_like(f_max)
    _nan = np.array([np.nan])
    result_tuple = (
        py_melt.tau.flatten(),
        f2_norm,
        fme_norm,
        int(np.sum(py_melt.Ds)) if hasattr(py_melt, "Ds") else 0,
        float(py_melt.bg) if hasattr(py_melt, "bg") else 0.0,
        getattr(py_melt, "lt_intensities", _nan),
        getattr(py_melt, "lt_taumeans", _nan),
        getattr(py_melt, "lt_errors", _nan),
        getattr(py_melt, "lt_widths", _nan),
        py_melt.D.flatten() if hasattr(py_melt, "D") else _nan,
        py_melt.MOD.flatten() if hasattr(py_melt, "MOD") else _nan,
        np.array(py_melt.chi2save) if hasattr(py_melt, "chi2save") else _nan,
        np.array(py_melt.convsave) if hasattr(py_melt, "convsave") else _nan,
        float(py_melt.config.psperchannel),
    )
    runner.save(param_dict, result_tuple)


def _run_pymelt_for_combo(
    progress: ProgressEmitter,
    cancel: threading.Event,
    melt_config: MELTConfig,
    folder_path: str,
) -> pyMELT | None:
    """Run pyMELT for one MELTConfig using an existing file under the folder.

    Returns the completed pyMELT instance, or None if cancelled or errored
    (the error is already emitted through progress).
    """
    try:
        folder = Path(folder_path).expanduser().resolve(strict=True)
        relative = Path(melt_config.name_file)
        if (relative.is_absolute() or relative.drive or ".." in relative.parts
                or relative.suffix.lower() != ".dat"):
            raise ValueError("invalid spectrum file name")
        spectrum = (folder / relative).resolve(strict=True)
        if not spectrum.is_relative_to(folder) or not spectrum.is_file():
            raise ValueError("spectrum must be a file inside the selected folder")
        # Keep relative names in cache keys while giving the algorithm a direct
        # path. Changing the process cwd would also affect other GUI requests.
        py_melt = pyMELT(
            replace(melt_config, name_file=str(spectrum)),
            progress_callback=progress,
            cancel_check=cancel.is_set,
        )
        py_melt.load_data(None)
        py_melt.runMELT()
    except MELTCancelled:
        return None
    except Exception as exc:  # surface to caller, caller decides whether to abort the sweep
        progress.tick(stage="error", message=f"pyMELT failed: {exc}")
        return None
    return py_melt


def run_single_melt(
    progress: ProgressEmitter,
    cancel: threading.Event,
    *,
    melt_config: MELTConfig,
    param_dict: dict,
    folder_path: str,
) -> None:
    """Job entry point. Runs pyMELT for a single config and emits the result.

    Cached path: if the param hash is already in manifest.json, load the .npz
    and emit `done` with cached=True. No pyMELT call.
    """
    param_hash = _param_hash(param_dict)
    cache_path = CACHE_ROOT / f"{param_hash}.npz"
    specimen = _specimen(param_dict)
    # Keep the specimen visible in the status bar even while raw pyMELT
    # iteration lines stream over progress.__call__.
    progress.context = specimen

    if cache_path.is_file():
        progress.tick(stage="loading", message=f"{specimen}: cached — loading from disk")
        try:
            payload = _result_from_npz(cache_path, param_hash)
            progress.done(payload)
        except Exception as exc:
            progress.error(f"cached load failed: {exc}")
        return

    progress.tick(stage="preparing", message=f"{specimen}: building MELT config")
    progress.tick(stage="loading", message=f"{specimen}: reading {melt_config.name_file}")
    started = time.perf_counter()
    py_melt = _run_pymelt_for_combo(progress, cancel, melt_config, folder_path)
    if py_melt is None:
        if cancel.is_set():
            progress.error("cancelled")
        else:
            progress.error("pyMELT did not complete (see log above)")
        return

    elapsed = time.perf_counter() - started
    progress.tick(stage="saving", message="writing cache")

    try:
        _save_via_batch_runner(param_dict, py_melt)
    except Exception as exc:
        progress.tick(stage="saving", message=f"save failed: {exc}")

    try:
        update_runtime_stats(elapsed)
    except Exception:
        pass

    progress.done(_result_from_pymelt(py_melt, param_hash, elapsed))


def run_sweep_melt(
    progress: ProgressEmitter,
    cancel: threading.Event,
    *,
    combinations: list[tuple],
) -> None:
    """Iterate the Cartesian sweep combinations.

    Per-combo behaviour:
      - cache hit: emit `cached_count++` and skip pyMELT.
      - cache miss: run pyMELT on `<folder>/<name_file>`, save via BatchRunner.
    Cancel takes effect between combinations and between pyMELT iterations
    (the per-pyMELT cancel_check is propagated by _run_pymelt_for_combo).

    On `done`, ships `{param_hashes, cached_count, ran_count, errored_count,
    sweep_axes}` so the frontend can wire up the multi-sample plot kinds.
    """
    total = len(combinations)
    if total == 0:
        progress.error("no combinations to run")
        return

    cached_hashes: list[str] = []
    ran_hashes: list[str] = []
    errored_hashes: list[str] = []
    last_result_payload: dict | None = None

    # Phase 2: name the swept axes so each combo's status line says which
    # combination is running, not just the specimen repeated N times.
    varying = _varying_keys([pd for (_, pd, _) in combinations])

    started = time.perf_counter()
    for i, (cfg, param_dict, folder_path) in enumerate(combinations, start=1):
        if cancel.is_set():
            progress.tick(stage="cancelled",
                          current=i - 1, total=total,
                          message=f"cancelled after {i - 1}/{total}")
            break

        h = _param_hash(param_dict)
        cache_path = CACHE_ROOT / f"{h}.npz"
        specimen = _specimen(param_dict)
        combo = _combo_label(param_dict, varying)
        label = f"{specimen} · {combo}" if combo else specimen
        progress.context = label

        if cache_path.is_file():
            cached_hashes.append(h)
            progress.tick(stage="running",
                          current=i, total=total,
                          message=f"[{i}/{total}] cached: {label}")
            last_result_payload = None
            continue

        progress.tick(stage="running",
                      current=i, total=total,
                      message=f"[{i}/{total}] running pyMELT: {label}")
        combo_started = time.perf_counter()
        py_melt = _run_pymelt_for_combo(progress, cancel, cfg, folder_path)
        if py_melt is None:
            if cancel.is_set():
                progress.tick(stage="cancelled",
                              current=i, total=total,
                              message=f"cancelled during {label}")
                break
            errored_hashes.append(h)
            continue

        combo_elapsed = time.perf_counter() - combo_started
        try:
            _save_via_batch_runner(param_dict, py_melt)
        except Exception as exc:
            progress.tick(stage="saving", current=i, total=total,
                          message=f"save failed: {exc}")
        try:
            update_runtime_stats(combo_elapsed)
        except Exception:
            pass
        ran_hashes.append(h)
        last_result_payload = _result_from_pymelt(py_melt, h, combo_elapsed)

    elapsed = time.perf_counter() - started
    progress.done({
        "kind": "sweep",
        "param_hashes": cached_hashes + ran_hashes,
        "cached_count": len(cached_hashes),
        "ran_count": len(ran_hashes),
        "errored_count": len(errored_hashes),
        "errored_hashes": errored_hashes,
        "total": total,
        "elapsed": elapsed,
        # Last single-run result (so the UI can show its distribution without
        # an extra fetch). None when the last combo was a cache hit.
        "last_result": last_result_payload,
    })
