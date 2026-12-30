"""Administrators delete videos and clear the activity log. The numbers are SYNTHETIC rows in a temporary SQLite database."""
from datetime import timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from icbps_pipeline import db as dbm
from icbps_pipeline import live_api

from tests.test_accounts_api import api, auth, factory  # noqa: F401
from tests.test_pipeline_api import client, detector, settings, video_id  # noqa: F401
from tests.test_risk_api import model_file  # noqa: F401

TABLES = (dbm.Video, dbm.CrowdMetric, dbm.Prediction, dbm.Alert, dbm.AlertResponse, dbm.BehaviourEvent, dbm.PhoneMessage)
OTHER = "f" * 32


@pytest.fixture(autouse=True)
def small_model(model_file, monkeypatch):
    """The trained model is not in Git, so these tests use a tiny random one (its output is not looked at)."""
    monkeypatch.setattr(live_api, "DEFAULT_MODEL", model_file)


def admin(api):
    return auth(api, "admin1", "admin-pass-1")


def fill(db, name):
    """One row about this video in every table that can have one."""
    db.add(dbm.Video(video_id=name, filename=name[:4] + ".mp4", status="analysed"))
    db.flush()
    db.add_all([dbm.CrowdMetric(video_id=name, time_s=0, people_count=1, mean_speed=0), dbm.Prediction(video_id=name, time_s=0, score_now=0, level_now="Safe"),
                dbm.Alert(video_id=name, time_s=0, kind="current", level="Warning", message="x"),
                dbm.AlertResponse(video_id=name, time_s=0, kind="current", action="checked", username="op1"),
                dbm.PhoneMessage(video_id=name, time_s=0, kind="current", username="op1"),
                dbm.BehaviourEvent(video_id=name, indicator="stop_and_go", start_s=0, end_s=1)])
    db.commit()


def left(factory, name):
    with factory() as db:
        return [db.scalar(select(func.count()).select_from(t).where(t.video_id == name)) for t in TABLES]


def folder(settings, name):
    return settings.storage_dir / "videos" / name


def test_deleting_removes_the_files_and_every_row_of_that_video_only(api, factory, settings, video_id):
    with factory() as db:
        fill(db, video_id); fill(db, OTHER)
        dbm.log_activity(db, "op1", "analyze-video", video_id)
    r = api.delete(f"/api/videos/{video_id}", headers=admin(api))
    assert r.status_code == 200, r.text
    assert left(factory, video_id) == [0] * 7 and left(factory, OTHER) == [1] * 7
    assert not folder(settings, video_id).exists() and list((settings.storage_dir / "videos").glob("*.deleted")) == []
    with factory() as db:
        log = [(e.username, e.action, e.detail) for e in db.scalars(select(dbm.ActivityLog)) if e.action != "login"]
    assert log == [("op1", "analyze-video", r.json()["filename"]), ("admin1", "delete-video", r.json()["filename"])]
    assert api.delete(f"/api/videos/{video_id}", headers=admin(api)).status_code == 404


def test_an_operator_can_delete_nothing(api, factory, settings, video_id):
    with factory() as db:
        fill(db, video_id)
    assert api.delete(f"/api/videos/{video_id}", headers=auth(api)).status_code == 403
    assert api.delete("/api/activity-log?older_than_days=0", headers=auth(api)).status_code == 403
    assert api.delete(f"/api/videos/{video_id}").status_code == 401
    assert left(factory, video_id) == [1] * 7 and folder(settings, video_id).exists()


def test_without_accounts_nobody_can_delete(client, settings, video_id):
    assert client.delete(f"/api/videos/{video_id}").status_code == 403 and folder(settings, video_id).exists()


def test_a_listed_video_whose_files_are_gone_can_be_removed(api, factory):
    with factory() as db:
        fill(db, OTHER)
    assert api.delete(f"/api/videos/{OTHER}", headers=admin(api)).status_code == 200
    assert left(factory, OTHER) == [0] * 7


@pytest.mark.parametrize("bad", ["..%2F..%2Fsecret", "zz", "e" * 32])
def test_unknown_or_strange_ids_delete_nothing(api, settings, video_id, bad):
    assert api.delete(f"/api/videos/{bad}", headers=admin(api)).status_code in (404, 405)
    assert folder(settings, video_id).exists()


def test_a_video_being_analysed_is_not_deleted(api, factory, settings, video_id, monkeypatch):
    class Slow(SimpleNamespace):
        def __init__(self, *args, **kwargs): super().__init__(status="running")
        def run(self): pass
    monkeypatch.setattr(live_api, "LiveAnalysis", Slow)
    monkeypatch.setattr(live_api, "sampled_steps", lambda path: 100)
    assert api.post(f"/api/live/{video_id}/start", headers=auth(api)).status_code == 200
    r = api.delete(f"/api/videos/{video_id}", headers=admin(api))
    assert r.status_code == 409 and r.json()["detail"]["error"] == "busy"
    assert folder(settings, video_id).exists() and left(factory, video_id)[0] == 1


def test_when_the_database_fails_the_files_come_back(api, factory, settings, video_id, monkeypatch):
    with factory() as db:
        fill(db, video_id)
    def broken(*args): raise SQLAlchemyError("synthetic failure")
    monkeypatch.setattr(dbm, "delete_video_rows", broken)
    with pytest.raises(SQLAlchemyError):
        api.delete(f"/api/videos/{video_id}", headers=admin(api))
    assert folder(settings, video_id).exists() and left(factory, video_id) == [1] * 7


def test_clearing_old_activity_keeps_the_rest_and_records_who_did_it(api, factory):
    headers = admin(api)
    with factory() as db:
        for days in (0, 10, 40, 100):
            db.add(dbm.ActivityLog(username="op1", action="upload-video", detail=f"{days} days", at=dbm.now() - timedelta(days=days)))
        db.commit()
    assert api.delete("/api/activity-log?older_than_days=30", headers=headers).json() == {"removed": 2}
    with factory() as db:
        assert {e.detail for e in db.scalars(select(dbm.ActivityLog)) if e.action == "upload-video"} == {"0 days", "10 days"}
    api.delete("/api/activity-log?older_than_days=0", headers=headers)
    with factory() as db:
        entries = [(e.username, e.action) for e in db.scalars(select(dbm.ActivityLog))]
    assert entries == [("admin1", "clear-log")]                       # even an empty log says who emptied it


@pytest.mark.parametrize("query", ["", "?older_than_days=-1", "?older_than_days=x"])
def test_clearing_needs_a_sensible_period(api, factory, query):
    headers = admin(api)
    assert api.delete("/api/activity-log" + query, headers=headers).status_code == 422
    with factory() as db:
        assert db.scalar(select(func.count(dbm.ActivityLog.id))) == 1
