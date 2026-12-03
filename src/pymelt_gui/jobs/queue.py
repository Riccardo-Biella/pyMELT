"""Single-worker background job queue.

Per GUI_plan.md §2 design principle 6 ("single-user assumption") + §3
("threading + single queue.Queue worker"): one job at a time keeps cancel
trivial and matches the boomer-friendly mental model (one calculation
running, status bar shows what it is).

Two browser tabs share the same queue; second-tab Run waits behind the
first-tab job. That's a feature, not a bug, for this audience.
"""

from __future__ import annotations

import queue
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .progress import ProgressEmitter


@dataclass
class Job:
    """A unit of work to run on the background worker."""
    id: str
    fn: Callable[..., Any]
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    cancel: threading.Event = field(default_factory=threading.Event)


class JobQueue:
    """One worker thread, FIFO queue, per-job cancel flag."""

    def __init__(self, socketio):
        self._socketio = socketio
        self._queue: "queue.Queue[Job | None]" = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._current: Job | None = None
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    # --- public API --------------------------------------------------------

    def submit(self, fn: Callable[..., Any], *args, job_id: str | None = None, **kwargs) -> str:
        """Enqueue a callable. Returns the job_id used to emit SocketIO events.

        The fn signature is `fn(progress: ProgressEmitter, cancel: threading.Event,
        *args, **kwargs)`. The runtime injects `progress` and `cancel` so the
        job body can both emit and check for cancellation without caring about
        SocketIO.

        Phase 2: callers may pass a client-generated `job_id` so the browser can
        register its SocketIO listeners *before* the job starts emitting. Without
        this, a fast/cached job can emit `done` before the frontend attaches its
        handler (Socket.IO does not replay missed events) → UI stuck on
        "Running…". A provided id wins; otherwise we mint one.
        """
        job_id = str(job_id) if job_id else uuid.uuid4().hex[:12]
        job = Job(id=job_id, fn=fn, args=args, kwargs=kwargs)
        with self._lock:
            self._jobs[job_id] = job
        self._queue.put(job)
        return job_id

    def cancel(self, job_id: str) -> bool:
        """Set the cancel flag for a queued or running job. Returns False if unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return False
        job.cancel.set()
        return True

    def status(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            current = self._current
        if job is None:
            return None
        return {
            "id": job.id,
            "cancelled": job.cancel.is_set(),
            "is_current": current is not None and current.id == job.id,
        }

    # --- worker loop -------------------------------------------------------

    def _run_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return  # graceful shutdown (not used at runtime; daemon thread)
            with self._lock:
                self._current = job
            progress = ProgressEmitter(self._socketio, job.id)
            try:
                if job.cancel.is_set():
                    progress.error("cancelled before start")
                else:
                    job.fn(progress, job.cancel, *job.args, **job.kwargs)
            except Exception as exc:  # surface everything; the job_fn can also emit error itself
                progress.error(f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                with self._lock:
                    self._current = None
                # Keep cancelled/finished jobs in the dict briefly so a late
                # cancel() call returns True instead of None — but bound the
                # dict size to avoid leaks across long sessions.
                if len(self._jobs) > 64:
                    with self._lock:
                        # drop the oldest finished jobs (Python 3.7+ dicts are ordered)
                        for old_id in list(self._jobs)[:-32]:
                            if old_id != job.id:
                                self._jobs.pop(old_id, None)
