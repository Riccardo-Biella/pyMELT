"""GUI-only sidecar files under <cache_root>/.pymelt_gui/.

Per GUI_plan.md §10: keeps manifest.json and existing .npz files untouched.
Two files live here:

  - runtime_stats.json     {total_runtime_seconds, run_count, last_updated}
                           Used for the pre-flight ETA ("N combos, ~X min").
                           ~100 bytes regardless of sweep size.

  - file_fingerprints.json {<name_file>: {mtime, size}}
                           Per-file (NOT per-hash), so the dict is bounded by
                           the number of distinct .dat files.

Both are written atomically via a .tmp sibling + os.replace.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from pymelt_gui.config import CACHE_ROOT, GUI_PRIVATE_DIR_NAME


def _private_dir() -> Path:
    p = CACHE_ROOT / GUI_PRIVATE_DIR_NAME
    p.mkdir(parents=True, exist_ok=True)
    return p


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _read_json(path: Path, default: dict) -> dict:
    if not path.is_file():
        return default
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return default


# --- runtime_stats.json ----------------------------------------------------

_RUNTIME_FILE = "runtime_stats.json"


def get_runtime_stats() -> dict:
    return _read_json(
        _private_dir() / _RUNTIME_FILE,
        {"total_runtime_seconds": 0.0, "run_count": 0, "last_updated": None},
    )


def update_runtime_stats(elapsed_seconds: float) -> None:
    """Append one successful run to the rolling aggregate."""
    stats = get_runtime_stats()
    stats["total_runtime_seconds"] = float(stats.get("total_runtime_seconds", 0.0)) + float(elapsed_seconds)
    stats["run_count"] = int(stats.get("run_count", 0)) + 1
    stats["last_updated"] = time.time()
    _atomic_write_json(_private_dir() / _RUNTIME_FILE, stats)


def estimate_eta_seconds(pending_count: int) -> float | None:
    """Returns (mean_run_seconds * pending_count) or None if no history yet."""
    stats = get_runtime_stats()
    n = int(stats.get("run_count", 0))
    if n <= 0 or pending_count <= 0:
        return None
    return (float(stats["total_runtime_seconds"]) / n) * pending_count


# --- file_fingerprints.json ------------------------------------------------

_FINGERPRINT_FILE = "file_fingerprints.json"


def _fingerprint_for(path: Path) -> dict | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return {"mtime": st.st_mtime, "size": st.st_size}


def get_file_fingerprints() -> dict:
    return _read_json(_private_dir() / _FINGERPRINT_FILE, {})


def record_file_fingerprint(name_file: str, path: Path) -> None:
    fp = _fingerprint_for(path)
    if fp is None:
        return
    fps = get_file_fingerprints()
    fps[name_file] = fp
    _atomic_write_json(_private_dir() / _FINGERPRINT_FILE, fps)


def file_fingerprint_status(name_file: str, path: Path) -> str:
    """Returns one of: 'match', 'mismatch', 'unknown'.

    Used to colour the cached badge:
      match    -> green (cache valid)
      mismatch -> yellow (file edited since cache was written)
      unknown  -> grey  (no fingerprint recorded yet — likely a notebook entry)
    """
    fp_now = _fingerprint_for(path)
    if fp_now is None:
        return "unknown"
    fps = get_file_fingerprints()
    recorded = fps.get(name_file)
    if recorded is None:
        return "unknown"
    if recorded.get("size") == fp_now["size"] and abs(recorded.get("mtime", 0) - fp_now["mtime"]) < 1.0:
        return "match"
    return "mismatch"


# --- maxent_failures.json --------------------------------------------------
# Phase 10: set of param hashes whose MaxEnt run produced a non-finite/zero
# distribution. Populated by `jobs/batch_job.py` after each pyMELT run; read
# by `routes/api_files.py` to colour a "MaxEnt did not converge" chip on the
# corresponding files in the left column.

_MAXENT_FAILURES_FILE = "maxent_failures.json"


def get_maxent_failures() -> set[str]:
    blob = _read_json(_private_dir() / _MAXENT_FAILURES_FILE, {"failed": []})
    failed = blob.get("failed") if isinstance(blob, dict) else None
    return set(failed) if isinstance(failed, list) else set()


def record_maxent_status(param_hash: str, converged: bool) -> None:
    """Track convergence by hash. Successful runs *remove* the hash from the
    failed set (in case the same combo was re-run after fixing the input)."""
    failures = get_maxent_failures()
    if converged:
        if param_hash in failures:
            failures.discard(param_hash)
        else:
            return  # nothing to write
    else:
        if param_hash in failures:
            return
        failures.add(param_hash)
    _atomic_write_json(
        _private_dir() / _MAXENT_FAILURES_FILE,
        {"failed": sorted(failures)},
    )
