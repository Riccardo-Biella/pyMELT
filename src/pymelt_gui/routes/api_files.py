"""File-system endpoints for the GUI.

- POST /api/files/browse    -> tkinter folder dialog, returns chosen path
- POST /api/files           -> {folder} -> discovers existing .dat files, returns
                                 [{name, energy, resolution_key, cached}]
- GET  /api/spectrum        -> ?folder=...&file=... -> {time, counts}

The cached badge is derived from the manifest in CACHE_ROOT: any entry
whose params.name_file matches the relative filename counts as "cached".
This matches the user's phase-2 design decision (looser check; the strict
fingerprint check lands later).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from flask import Blueprint, jsonify, request

from data_import import discover_data_files, energy_from_filename
from pymelt_gui.config import CACHE_ROOT, DATA_ROOT
from pymelt_gui.sidecar import (
    file_fingerprint_status,
    get_maxent_failures,
    record_file_fingerprint,
)

bp = Blueprint("api_files", __name__, url_prefix="/api")


# --- helpers ----------------------------------------------------------------

def _cached_name_files(cache_root: Path) -> set[str]:
    """Return the set of `params.name_file` values referenced by manifest.json."""
    manifest = cache_root / "manifest.json"
    if not manifest.is_file():
        return set()
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return set()
    out: set[str] = set()
    for entry in entries:
        params = entry.get("params") or {}
        nf = params.get("name_file")
        if isinstance(nf, str):
            out.add(nf)
    return out


def _file_to_hashes(cache_root: Path) -> dict[str, set[str]]:
    """Return `{name_file: {sha256_basename, ...}}` from manifest.json.

    Phase 10: needed to map a file to the cached `.npz` hashes whose MaxEnt
    runs failed so the chip can light up on folder load.
    """
    manifest = cache_root / "manifest.json"
    if not manifest.is_file():
        return {}
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[str, set[str]] = {}
    for entry in entries:
        params = entry.get("params") or {}
        nf = params.get("name_file")
        fn = entry.get("file") or ""
        sha = fn[:-4] if fn.endswith(".npz") else fn
        if isinstance(nf, str) and sha:
            out.setdefault(nf, set()).add(sha)
    return out


def _resolve_safe(folder: str) -> Path:
    """Resolve a user-supplied folder path. Raises ValueError on rejection."""
    if not isinstance(folder, str) or not folder.strip():
        raise ValueError("Empty folder path.")
    p = Path(folder).expanduser()
    try:
        p = p.resolve(strict=True)
    except (FileNotFoundError, OSError):
        raise ValueError(f"Folder does not exist: {folder}")
    if not p.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    return p


# --- POST /api/files/browse -------------------------------------------------

@bp.post("/files/browse")
def browse_folder():
    """Pop a native tkinter folder picker on the server (= the user's screen,
    because the server is localhost). Returns the chosen path or null on cancel.

    Imports tkinter lazily so unrelated endpoints never pay the import cost,
    and a missing Tk install only fails this endpoint.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        return jsonify({"error": f"tkinter unavailable: {exc}"}), 500

    initial = str(DATA_ROOT) if DATA_ROOT.exists() else os.getcwd()

    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(initialdir=initial, title="Pick a folder of .dat files")
        root.destroy()
    except Exception as exc:
        return jsonify({"error": f"folder dialog failed: {exc}"}), 500

    return jsonify({"folder": chosen or None})


# --- POST /api/files --------------------------------------------------------

@bp.post("/files")
def list_files():
    """List existing spectra under the selected folder, with cache state."""
    payload = request.get_json(silent=True) or {}
    folder_str = payload.get("folder", "")

    try:
        folder = _resolve_safe(folder_str)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        filenames, resolution_map = discover_data_files(folder)
    except Exception as exc:
        return jsonify({"error": f"file discovery failed: {exc}"}), 500

    cached = _cached_name_files(CACHE_ROOT)
    # Phase 10: cross-reference manifest hashes vs the failures sidecar so we
    # can light up a "MaxEnt did not converge" chip on the corresponding files.
    file_hashes = _file_to_hashes(CACHE_ROOT)
    failures = get_maxent_failures()
    files = []
    for name in sorted(filenames):
        dat_path = folder / name
        # Record (or refresh) the fingerprint so the cached badge can be coloured
        # match/mismatch later. Notebook-generated cache entries will still show
        # "unknown" status the first time but flip to "match" once the user
        # loads the folder via the GUI.
        if dat_path.is_file():
            try:
                record_file_fingerprint(name, dat_path)
            except OSError:
                pass
        maxent_failed = bool(file_hashes.get(name, set()) & failures)
        files.append({
            "name": name,
            "energy": energy_from_filename(name),
            "resolution_key": resolution_map.get(name, ""),
            "cached": name in cached,
            "fingerprint_status": file_fingerprint_status(name, dat_path) if name in cached else "n/a",
            "maxent_failed": maxent_failed,
        })

    return jsonify({"folder": str(folder), "files": files})


# --- GET /api/spectrum ------------------------------------------------------

@bp.get("/spectrum")
def get_spectrum():
    """Read an existing .dat file from {folder}/{file} and return
    its raw counts plus a time axis at 1 ps/channel for now (the real
    ps/channel comes from the Data tab once that's wired)."""
    folder_str = request.args.get("folder", "")
    file_str = request.args.get("file", "")

    relative = Path(file_str)
    if (not file_str or relative.is_absolute() or relative.drive
            or ".." in relative.parts or relative.suffix.lower() != ".dat"):
        return jsonify({"error": "invalid file name"}), 400

    try:
        folder = _resolve_safe(folder_str)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    spectrum = folder / relative
    try:
        spectrum = spectrum.resolve(strict=True)
    except (FileNotFoundError, OSError):
        return jsonify({"error": f"file not found: {spectrum}"}), 404

    # Relative names include subfolders; symlinks must remain inside the root.
    if not spectrum.is_relative_to(folder):
        return jsonify({"error": "path escapes folder"}), 400
    if not spectrum.is_file():
        return jsonify({"error": "not a file"}), 400

    counts: list[int] = []
    try:
        with spectrum.open("r", encoding="utf-8") as fh:
            _header = fh.readline()  # same one-line header as pyMELT.load_data
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    counts.append(int(s))
                except ValueError:
                    counts.append(0)
    except OSError as exc:
        return jsonify({"error": f"read failed: {exc}"}), 500

    psperchannel = 3.0  # default; phase 4 will use the Data tab value
    channels = list(range(len(counts)))
    time_ps = [c * psperchannel for c in channels]

    return jsonify({
        "file": file_str,
        "psperchannel": psperchannel,
        "channels": channels,
        "time": time_ps,
        "counts": counts,
    })
