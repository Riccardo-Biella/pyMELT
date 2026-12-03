"""SocketIO progress emitter wrapped around a job_id.

Per GUI_plan.md §6: long-running jobs emit `job:<id>:progress`,
`job:<id>:done`, `job:<id>:error`. The frontend listens on these and
updates the status bar verbatim.
"""

from __future__ import annotations

import math
from typing import Any


def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None.

    async_mode="threading" serialises emits with the stdlib json module, which
    writes a bare `NaN`/`Infinity` token. That is invalid JSON, so the browser's
    socket.io parser throws in JSON.parse and *silently drops the whole packet*.
    For `done` payloads (whose lt_taumeans/lt_errors/lt_widths arrays routinely
    carry NaN) that means the frontend never receives `done` → the UI hangs on
    "Running…". Scrubbing to null keeps the packet valid; the frontend already
    treats null and NaN identically.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


class ProgressEmitter:
    """Thin wrapper around socketio.emit that prepends the job_id namespace.

    The emitter is also callable as `progress(msg)` so it can be passed
    directly to `pyMELT(progress_callback=...)`.
    """

    def __init__(self, socketio, job_id: str):
        self._socketio = socketio
        self.job_id = job_id
        # Phase 2: a persistent "what am I working on" label (specimen +
        # parameter combination). Set by the job before each pyMELT run so the
        # raw pyMELT iteration lines that stream over __call__ still carry the
        # specimen context in the status bar.
        self.context = ""

    # --- pyMELT-compatible string callback ---------------------------------

    def __call__(self, msg: str) -> None:
        """Forward a pyMELT print-replacement line to the browser."""
        self.tick(message=str(msg))

    # --- structured events -------------------------------------------------

    def tick(self, *, stage: str = "running", current: int = 0,
             total: int = 0, message: str = "") -> None:
        self._socketio.emit(
            f"job:{self.job_id}:progress",
            {"stage": stage, "current": current, "total": total,
             "message": message, "context": self.context},
        )

    def done(self, payload: dict[str, Any]) -> None:
        self._socketio.emit(f"job:{self.job_id}:done", _json_safe(payload))

    def error(self, message: str) -> None:
        self._socketio.emit(f"job:{self.job_id}:error", {"message": message})
