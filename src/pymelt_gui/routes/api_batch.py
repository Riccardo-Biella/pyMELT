"""Batch endpoints.

  POST /api/batch/run     -> queue a single-config pyMELT run, return {job_id, cached}
  POST /api/batch/cancel  -> set the cancel flag on a job_id
  POST /api/batch/check   -> probe whether a config is already cached (no run)
  GET  /api/batch/eta     -> running-average ETA helper (used by §1 pre-flight)

The job_id round-trip: the frontend opens a SocketIO connection on page load,
calls POST /api/batch/run, then listens for `job:<id>:progress|done|error`.
"""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, current_app, jsonify, request

from pymelt_gui.adapters.melt_config import AdapterError, melt_config_from_payload
from pymelt_gui.adapters.sweep import build_sweep_combinations
from pymelt_gui.config import CACHE_ROOT
from pymelt_gui.jobs.batch_job import _param_hash, run_single_melt, run_sweep_melt
from pymelt_gui.sidecar import estimate_eta_seconds, file_fingerprint_status, get_runtime_stats

bp = Blueprint("api_batch", __name__, url_prefix="/api/batch")


def _job_queue():
    """Lazy access to the shared JobQueue stored on the Flask app."""
    queue = current_app.extensions.get("pymelt_job_queue")
    if queue is None:
        raise RuntimeError("JobQueue not initialised — check create_app() wiring")
    return queue


@bp.post("/run")
def run_batch():
    payload = request.get_json(silent=True) or {}
    try:
        melt_config, param_dict, folder_path = melt_config_from_payload(payload)
    except AdapterError as exc:
        return jsonify({"error": str(exc)}), 400
    except KeyError as exc:
        return jsonify({"error": f"missing key: {exc}"}), 400

    cache_path = CACHE_ROOT / f"{_param_hash(param_dict)}.npz"
    is_cached = cache_path.is_file()

    fp_status = "unknown"
    if is_cached:
        name = param_dict["name_file"]
        dat_path = Path(folder_path) / name
        fp_status = file_fingerprint_status(name, dat_path)

    job_id = _job_queue().submit(
        run_single_melt,
        job_id=payload.get("client_job_id"),
        melt_config=melt_config,
        param_dict=param_dict,
        folder_path=folder_path,
    )

    return jsonify({
        "job_id": job_id,
        "cached": is_cached,
        "fingerprint_status": fp_status,
        "param_hash": _param_hash(param_dict),
    })


@bp.post("/cancel")
def cancel_batch():
    payload = request.get_json(silent=True) or {}
    job_id = payload.get("job_id")
    if not job_id:
        return jsonify({"error": "missing 'job_id'"}), 400
    ok = _job_queue().cancel(str(job_id))
    return jsonify({"ok": bool(ok)})


@bp.post("/check")
def check_cached():
    """Probe whether a config is already cached. No run, no queue."""
    payload = request.get_json(silent=True) or {}
    try:
        _, param_dict, folder_path = melt_config_from_payload(payload)
    except AdapterError as exc:
        return jsonify({"error": str(exc)}), 400

    cache_path = CACHE_ROOT / f"{_param_hash(param_dict)}.npz"
    is_cached = cache_path.is_file()

    fp_status = "unknown"
    if is_cached:
        name = param_dict["name_file"]
        dat_path = Path(folder_path) / name
        fp_status = file_fingerprint_status(name, dat_path)

    return jsonify({
        "cached": is_cached,
        "fingerprint_status": fp_status,
        "param_hash": _param_hash(param_dict),
    })


@bp.get("/eta")
def eta_for():
    """Pre-flight ETA helper. Reads ?pending=N and returns the rolling-average estimate."""
    try:
        pending = int(request.args.get("pending", "1"))
    except (TypeError, ValueError):
        pending = 1
    eta = estimate_eta_seconds(pending)
    stats = get_runtime_stats()
    return jsonify({
        "pending": pending,
        "eta_seconds": eta,
        "run_count": stats.get("run_count", 0),
    })


@bp.post("/sweep")
def sweep_batch():
    """Multi-file × multi-axis sweep. Returns {job_id, total, cached, pending, eta_seconds}.

    Payload (see GUI_plan.md §15):
      {
        "folder": "<absolute path>",
        "files":  [ {name, resolution_key, data, background, melt}, ... ],
        "sweep":  { "<axis>": {"enabled": true, "mode": "range",
                                "start": x, "stop": y, "n": k},
                    "<axis>": {"enabled": true, "mode": "list",
                                "values": "1e-7, 1e-6, 1e-5"},
                    ... }
      }
    """
    payload = request.get_json(silent=True) or {}
    try:
        combinations = build_sweep_combinations(payload)
    except AdapterError as exc:
        return jsonify({"error": str(exc)}), 400
    except KeyError as exc:
        return jsonify({"error": f"missing key: {exc}"}), 400

    if not combinations:
        return jsonify({"error": "empty sweep — no files × axes combinations"}), 400

    # Pre-flight: partition into cached vs pending so the UI can show the
    # right ETA before pyMELT even starts.
    cached_count = 0
    for _, pd, _ in combinations:
        if (CACHE_ROOT / f"{_param_hash(pd)}.npz").is_file():
            cached_count += 1
    pending_count = len(combinations) - cached_count
    eta_seconds = estimate_eta_seconds(pending_count) if pending_count else 0.0

    job_id = _job_queue().submit(
        run_sweep_melt,
        job_id=payload.get("client_job_id"),
        combinations=combinations,
    )
    return jsonify({
        "job_id": job_id,
        "total": len(combinations),
        "cached": cached_count,
        "pending": pending_count,
        "eta_seconds": eta_seconds,
    })
