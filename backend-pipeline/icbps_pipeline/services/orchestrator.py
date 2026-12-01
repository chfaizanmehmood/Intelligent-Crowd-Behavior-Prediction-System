"""Order, skipping, force, failure handling and the one-run-per-video lock.

A "Stage" is just three functions, so tests can replace the heavy ones with fakes.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

CURRENT, MISSING, STALE = "current", "missing", "stale"


@dataclass(frozen=True)
class Stage:
    name: str
    state: Callable[[], str]         # CURRENT, MISSING or STALE
    run: Callable[[], object]        # calls the module's own service
    numbers: Callable[[], dict]      # key numbers read from the saved output


class AlreadyRunningError(Exception):
    code = "already_running"


class StageFailedError(Exception):
    """One stage failed. Earlier results stay saved; later stages were not run."""

    code = "stage_failed"

    def __init__(self, stage: str, cause: Exception, steps: list):
        self.stage, self.steps = stage, steps
        self.cause_code = getattr(cause, "code", "unexpected_error")
        known = hasattr(cause, "code")
        self.cause_message = str(cause) if known else f"{type(cause).__name__}: {cause}"
        super().__init__(f"Stage '{stage}' failed ({self.cause_code}): {self.cause_message}")


# One server process only: this set is not shared between several worker processes.
_running: set[str] = set()
_guard = threading.Lock()


@contextmanager
def video_lock(video_id: str):
    """Allow one pipeline run per video at a time; a second caller gets an error at once."""
    with _guard:
        if video_id in _running:
            raise AlreadyRunningError("This video is already being processed. Try again when "
                                      "the first run has finished.")
        _running.add(video_id)
    try:
        yield
    finally:
        with _guard:
            _running.discard(video_id)


def is_running(video_id: str) -> bool:
    with _guard:
        return video_id in _running


def run_stages(stages: list[Stage], force: bool = False) -> list[dict]:
    """Run the stages in order. A current result is skipped unless `force`, or unless an
    earlier stage was recomputed in this run (then everything after it is recomputed too)."""
    steps: list[dict] = []
    recomputed = False
    for position, stage in enumerate(stages):
        started = time.perf_counter()
        try:
            state = stage.state()
            if force:
                reason = "force=true"
            elif recomputed:
                reason = "an earlier stage was recomputed"
            elif state != CURRENT:
                reason = f"result was {state}"
            else:
                reason = None
            if reason is not None:
                stage.run()
                recomputed = True
            numbers = stage.numbers()
        except Exception as err:  # noqa: BLE001 - every failure must name its stage
            steps.append({"stage": stage.name, "status": "failed",
                          "seconds": round(time.perf_counter() - started, 3),
                          "error": getattr(err, "code", "unexpected_error"), "message": str(err)})
            steps += [{"stage": later.name, "status": "not_run"} for later in stages[position + 1:]]
            raise StageFailedError(stage.name, err, steps) from err
        steps.append({"stage": stage.name,
                      "status": "skipped_existing" if reason is None else "done",
                      "reason": reason or "saved result is current",
                      "seconds": round(time.perf_counter() - started, 3),
                      "keyNumbers": numbers})
    return steps
