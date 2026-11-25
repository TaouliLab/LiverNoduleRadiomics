"""A small in-process job runner: one thread per job, with progress, a result or an error, and a cancel flag.

Heavy jobs (liver segmentation, processing) run one at a time; the others wait in the "queued" state.
"""
from __future__ import annotations

import contextlib
import logging
import re
import secrets
import threading
from dataclasses import dataclass, field

log = logging.getLogger(__name__)
PATH = re.compile(r"""(?:[A-Za-z]:|[\w.~-]+)?(?:[\\/][^\s\\/:'"]+){2,}""")


class Cancelled(Exception):
    """Raised inside a job, from its progress callback, once the job has been cancelled."""


def describe(error: BaseException) -> str:
    """The gist of an error for the user: its first and last lines, without filesystem paths."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()] or [type(error).__name__]
    text = lines[0] if len(lines) == 1 else f"{lines[0]} {lines[-1]}"
    return PATH.sub("[path]", text)[:300]


@dataclass
class Job:
    kind: str
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    state: str = "queued"               # queued, running, done, error or cancelled
    progress: float = 0.0
    message: str = ""
    error: str = ""
    result: object = None
    after: "Job | None" = field(default=None, repr=False)        # the job this one waits for
    finished: threading.Event = field(default_factory=threading.Event, repr=False)
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def report(self, fraction: float, message: str = "") -> None:
        """Progress callback for the work; it is also where a cancelled job stops."""
        if self._cancel.is_set():
            raise Cancelled()
        self.show(fraction, message)

    def show(self, fraction: float, message: str = "") -> None:
        """Progress from a thread that must not be interrupted, such as the reader of a subprocess."""
        self.progress, self.message = float(fraction), message

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def cancel_event(self) -> threading.Event:
        """For work that can stop a subprocess: set when the job is cancelled."""
        return self._cancel

    def snapshot(self) -> dict:
        shown = {"id": self.id, "kind": self.kind, "state": self.state, "progress": round(self.progress, 3),
                 "message": self.message, "error": self.error}
        if self.state == "queued" and self.after is not None and not self.after.finished.is_set():
            shown["waiting_for"] = {"kind": self.after.kind, "progress": round(self.after.progress, 3), "message": self.after.message}
        return shown


class Runner:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self._heavy = threading.Lock()

    def start(self, kind: str, work, heavy: bool = False, after: Job | None = None) -> Job:
        """Run `work(job)` in a new thread. A heavy job waits its turn, and any job waits for `after` to end."""
        job = Job(kind, after=after)
        self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job, work, heavy, after), daemon=True, name=f"job-{kind}").start()
        return job

    def _run(self, job: Job, work, heavy: bool, after: Job | None) -> None:
        try:
            if after is not None:
                after.finished.wait()
            with self._heavy if heavy else contextlib.nullcontext():
                job.report(0.0)                     # stops here when cancelled while queued
                job.state = "running"
                job.result = work(job)
                job.report(1.0, job.message)        # work that never reports is still cancellable
            job.state = "done"
        except Cancelled:
            job.state = "cancelled"
        except Exception as error:
            log.exception("%s job failed", job.kind)
            job.error, job.state = describe(error), "error"
        finally:
            job.finished.set()
