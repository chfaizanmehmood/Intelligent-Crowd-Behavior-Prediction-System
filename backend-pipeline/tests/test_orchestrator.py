"""Order, skipping, force, failure and lock, with FAKE (mocked) stages."""
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from icbps_pipeline.api import create_pipeline_router
from icbps_pipeline.services.orchestrator import (CURRENT, MISSING, STALE, AlreadyRunningError,
                                                  Stage, StageFailedError, is_running, run_stages,
                                                  video_lock)
from icbps_pipeline.services.stages import STAGE_NAMES

VIDEO_ID = "a" * 32


class Fakes:
    """Five mocked stages that remember what was run, in which order."""

    def __init__(self, states=None, fail=None, error=None, gate=None):
        self.states = dict.fromkeys(STAGE_NAMES, MISSING) | (states or {})
        self.fail, self.error, self.gate, self.log = fail, error, gate, []

    def stages(self, *_):
        def make(name):
            def run():
                if self.gate and name == "m4_density":
                    self.gate["started"].set()
                    assert self.gate["release"].wait(10)
                if name == self.fail:
                    raise self.error or ValueError("boom")
                self.log.append(name)
                self.states[name] = CURRENT
            return Stage(name, lambda: self.states[name], run, lambda: {"stage": name})
        return [make(n) for n in STAGE_NAMES]


def statuses(steps):
    return [s["status"] for s in steps]


def test_stage_order():
    assert STAGE_NAMES == ("m3_detection", "m4_density", "m5_flow", "m6_behaviour", "m7_features")
    fakes = Fakes()
    steps = run_stages(fakes.stages())
    assert fakes.log == list(STAGE_NAMES) == [s["stage"] for s in steps]
    assert statuses(steps) == ["done"] * 5
    assert all(s["seconds"] >= 0 and s["keyNumbers"] for s in steps)


def test_current_results_are_skipped():
    fakes = Fakes(states=dict.fromkeys(STAGE_NAMES, CURRENT))
    assert statuses(run_stages(fakes.stages())) == ["skipped_existing"] * 5
    assert fakes.log == []


def test_force_recomputes_everything():
    fakes = Fakes(states=dict.fromkeys(STAGE_NAMES, CURRENT))
    assert statuses(run_stages(fakes.stages(), force=True)) == ["done"] * 5
    assert fakes.log == list(STAGE_NAMES)


@pytest.mark.parametrize("state", [MISSING, STALE])
def test_a_recomputed_stage_recomputes_everything_after_it(state):
    fakes = Fakes(states=dict.fromkeys(STAGE_NAMES, CURRENT) | {"m5_flow": state})
    steps = run_stages(fakes.stages())
    assert statuses(steps) == ["skipped_existing"] * 2 + ["done"] * 3
    assert fakes.log == ["m5_flow", "m6_behaviour", "m7_features"]
    assert steps[2]["reason"] == f"result was {state}"
    assert steps[3]["reason"] == "an earlier stage was recomputed"


def test_failure_stops_names_the_stage_and_keeps_earlier_results():
    fakes = Fakes(fail="m5_flow")
    with pytest.raises(StageFailedError) as info:
        run_stages(fakes.stages())
    assert info.value.stage == "m5_flow" and "m5_flow" in str(info.value)
    assert statuses(info.value.steps) == ["done", "done", "failed", "not_run", "not_run"]
    assert fakes.log == ["m3_detection", "m4_density"]
    assert fakes.states["m4_density"] == CURRENT
    # Fix the cause and run again: earlier stages are skipped, the rest run.
    fakes.fail, fakes.log = None, []
    assert statuses(run_stages(fakes.stages())) == ["skipped_existing"] * 2 + ["done"] * 3


def test_lock_allows_one_run_per_video_and_releases_after_errors():
    with video_lock(VIDEO_ID):
        assert is_running(VIDEO_ID)
        with pytest.raises(AlreadyRunningError):
            with video_lock(VIDEO_ID):
                pass
        with video_lock("b" * 32):  # another video is fine
            pass
        assert is_running(VIDEO_ID), "a refused second run must not release the first lock"
    assert not is_running(VIDEO_ID)
    with pytest.raises(RuntimeError):
        with video_lock(VIDEO_ID):
            raise RuntimeError()
    assert not is_running(VIDEO_ID)


def client_with(tmp_path, fakes):
    """An app with only the pipeline router, fake stages and one dummy stored video."""
    settings = Settings(storage_dir=tmp_path)
    folder = tmp_path / "videos" / VIDEO_ID
    folder.mkdir(parents=True)
    (folder / "original.mp4").write_bytes(b"not a real video")
    app = FastAPI()
    app.include_router(create_pipeline_router(settings, stage_factory=fakes.stages))
    return TestClient(app)


def test_second_parallel_request_gets_409(tmp_path):
    gate = {"started": threading.Event(), "release": threading.Event()}
    fakes = Fakes(gate=gate)
    client = client_with(tmp_path, fakes)
    first = {}
    thread = threading.Thread(
        target=lambda: first.update(r=client.post(f"/api/analyze-video/{VIDEO_ID}")))
    thread.start()
    try:
        assert gate["started"].wait(10)
        second = client.post(f"/api/analyze-video/{VIDEO_ID}")
        during = client.get(f"/api/results/{VIDEO_ID}")
    finally:
        gate["release"].set()
        thread.join(15)
    assert second.status_code == 409 and second.json()["detail"]["error"] == "already_running"
    assert during.json()["processing"] is True
    assert first["r"].status_code == 200
    assert fakes.log == list(STAGE_NAMES), "each stage ran exactly once"
    assert client.post(f"/api/analyze-video/{VIDEO_ID}").status_code == 200  # lock released


class Coded(Exception):
    code = "detector_unavailable"


@pytest.mark.parametrize("error, status, cause", [
    (ValueError("boom"), 500, "unexpected_error"), (Coded("no model"), 503, "detector_unavailable"),
])
def test_api_failure_body_names_the_stage(tmp_path, error, status, cause):
    client = client_with(tmp_path, Fakes(fail="m4_density", error=error))
    response = client.post(f"/api/analyze-video/{VIDEO_ID}")
    assert response.status_code == status
    detail = response.json()["detail"]
    assert (detail["error"], detail["failedStage"], detail["causeCode"]) == (
        "stage_failed", "m4_density", cause)
    assert detail["message"] and statuses(detail["stages"])[1] == "failed"


def test_force_query_parameter_is_passed_on(tmp_path):
    fakes = Fakes(states=dict.fromkeys(STAGE_NAMES, CURRENT))
    client = client_with(tmp_path, fakes)
    assert statuses(client.post(f"/api/analyze-video/{VIDEO_ID}").json()["stages"]) == ["skipped_existing"] * 5
    body = client.post(f"/api/analyze-video/{VIDEO_ID}?force=true").json()
    assert statuses(body["stages"]) == ["done"] * 5 and body["force"] is True
