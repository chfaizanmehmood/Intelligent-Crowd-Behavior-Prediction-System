"""Reports over time, recording details and alert responses.
All numbers here are SYNTHETIC rows written straight into a temporary SQLite database."""
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import func, select

from icbps_pipeline import db as dbm
from icbps_pipeline.reports_api import build_report

from tests.test_accounts_api import api, auth, factory  # noqa: F401
from tests.test_pipeline_api import client, detector, settings, video_id  # noqa: F401

PK = 300                                                       # Pakistan: UTC + 5 h, in minutes
NOW = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)       # a Sunday


def add(db, name, local, levels, people=10, camera="Gate A", sign=None):
    """One synthetic analysed video; `local` is Pakistan time, one level per analysis step (0.2 s)."""
    start = local.replace(tzinfo=timezone(timedelta(minutes=PK))).astimezone(timezone.utc) if local else None    # the API saves UTC too
    db.add(dbm.Video(video_id=name, filename=name + ".mp4", status="analysed", duration_s=len(levels) / 5, camera=camera, recorded_at=start))
    db.flush()
    for k, level in enumerate(levels):
        db.add(dbm.CrowdMetric(video_id=name, time_s=k / 5, people_count=people, mean_speed=0.0))
        db.add(dbm.Prediction(video_id=name, time_s=k / 5, score_now=0.0, level_now=level))
    if levels[-1] != "Safe":
        db.add(dbm.Alert(video_id=name, time_s=1.0, kind="current", level=levels[-1], message="x"))
        db.add(dbm.Alert(video_id=name, time_s=2.0, kind="cleared", level="Safe", message="x"))
    if sign:
        db.add(dbm.BehaviourEvent(video_id=name, indicator=sign, start_s=0.4, end_s=0.8))
    db.commit()


CALM, BAD = ["Safe"] * 10, ["Safe"] * 5 + ["Dangerous"] * 5


def test_an_hour_that_is_unsafe_on_most_days_is_reported_as_a_pattern(factory):
    with factory() as db:
        for day, levels in ((21, BAD), (22, BAD), (23, CALM), (24, BAD)):
            add(db, f"evening{day}", datetime(2026, 12, day, 17, 10), levels, people=30, sign="opposing_flow")
            add(db, f"morning{day}", datetime(2026, 12, day, 9, 0), CALM, people=4)
        r = build_report(db, 7, "", PK, NOW)
    assert [(p["weekday"], p["hour"], p["days"], p["unsafeDays"], p["mainSign"]) for p in r["patterns"]] == [(None, 17, 4, 3, "opposing_flow")]
    monday = next(s for s in r["slots"] if (s["weekday"], s["hour"]) == (0, 17))
    assert monday["unsafeShare"] == 0.5 and monday["peakPeople"] == 30 and monday["alerts"] == 1
    assert r["totals"]["videos"] == 8 and r["totals"]["alerts"] == 3 and r["totals"]["averagePeople"] == 17.0
    assert r["totals"]["dangerousMinutes"] == round(15 / 5 / 60, 2)


def test_two_days_are_not_enough_to_call_it_a_pattern(factory):
    with factory() as db:
        for day in (21, 22):
            add(db, f"d{day}", datetime(2026, 12, day, 17), BAD)
            add(db, f"again{day}", datetime(2026, 12, day, 17, 30), BAD)     # more clips of the same day do not add a day
        assert build_report(db, 7, "", PK, NOW)["patterns"] == []


def test_a_single_weekday_can_be_a_pattern_when_the_hour_in_general_is_calm(factory):
    with factory() as db:
        for week in range(3):
            for offset in range(5):                                        # Monday to Friday; only Fridays are bad
                add(db, f"w{week}d{offset}", datetime(2026, 12, 7, 17) + timedelta(days=7 * week + offset), BAD if offset == 4 else CALM)
        r = build_report(db, 30, "", PK, NOW)
    assert [(p["weekday"], p["hour"]) for p in r["patterns"]] == [(4, 17)]


def test_the_recording_time_decides_not_the_upload_time_and_hours_follow_the_time_zone(factory):
    with factory() as db:
        add(db, "old", datetime(2026, 11, 1, 17), BAD)                     # uploaded today, recorded long ago
        add(db, "unknown", None, BAD)
        add(db, "late", datetime(2026, 12, 25, 1, 59, 59), CALM)           # 1.8 s long, crosses 02:00 in Pakistan
        r = build_report(db, 7, "", PK, NOW)
        assert [v["videoId"] for v in r["videos"]] == ["late"] and [u["videoId"] for u in r["undated"]] == ["unknown"]
        assert [(s["weekday"], s["hour"]) for s in r["slots"]] == [(4, 1), (4, 2)]
        assert [(s["weekday"], s["hour"]) for s in build_report(db, 7, "", 0, NOW)["slots"]] == [(3, 20), (3, 21)]
        assert build_report(db, 0, "", PK, NOW)["totals"]["videos"] == 2   # 0 = no limit


def test_one_camera_can_be_chosen_and_an_empty_report_works(factory):
    with factory() as db:
        assert build_report(db, 7, "", PK, NOW)["totals"]["videos"] == 0
        add(db, "a", datetime(2026, 12, 24, 17), BAD, camera="Gate A")
        add(db, "b", datetime(2026, 12, 24, 17), CALM, camera="Food court")
        r = build_report(db, 7, "Food court", PK, NOW)
    assert r["cameras"] == ["Food court", "Gate A"] and r["totals"]["videos"] == 1 and r["totals"]["unsafeShare"] == 0


def test_details_are_saved_and_checked(api, video_id):
    h, url = auth(api), f"/api/videos/{video_id}/details"
    r = api.put(url, json={"camera": "  Main   gate ", "recordedAt": "2026-12-21T17:00:00+05:00"}, headers=h)
    assert r.json()["camera"] == "Main gate" and r.json()["recordedAt"] == "2026-12-21T12:00:00+00:00"
    assert api.get(url, headers=h).json() == r.json()
    assert api.put(url, json={"recordedAt": "2026-12-21T17:00:00"}, headers=h).status_code == 422       # no zone
    assert api.put(url, json={"recordedAt": "2999-01-01T00:00:00Z"}, headers=h).status_code == 422      # future
    assert api.put("/api/videos/none/details", json={}, headers=h).status_code == 404
    assert api.get("/api/report?days=-1", headers=h).status_code == 422
    assert api.get("/api/report").status_code == 401


def test_an_answer_to_an_alert_survives_a_new_analysis_and_can_be_changed(api, factory, video_id):
    h, url = auth(api), f"/api/alerts/{video_id}/respond"
    api.put(f"/api/videos/{video_id}/details", json={"recordedAt": "2026-12-21T17:00:00+05:00"}, headers=h)
    result = {"steps": [{"timeS": 4.2, "count": 7}], "behaviour": {"events": [{"indicator": "stop_and_go", "startS": 1.0, "endS": 2.0}]},
              "risk": {"levelNames": ["Safe", "Warning", "Dangerous"], "timeS": [4.2], "score": [[0.9]], "level": [[2]],
                       "alerts": [{"time_s": 4.2, "kind": "current", "level": 2, "horizon_s": 0, "message": "m"}]}}
    for _ in range(2):
        with factory() as db:
            dbm.save_analysis(db, video_id, "x.avi", result)
        r = api.post(url, json={"timeS": 4.2, "kind": "current", "action": "staff_sent"}, headers=h)
    assert api.post(url, json={"timeS": 4.201, "kind": "current", "action": "false_alarm"}, headers=h).status_code == 200
    kept = api.get(f"/api/alerts/{video_id}/responses", headers=h).json()["responses"]
    assert len(kept) == 1 and kept[0]["action"] == "false_alarm" and kept[0]["username"] == "op1"
    totals = api.get("/api/report?days=0", headers=h).json()["totals"]
    assert totals["alerts"] == 1 and totals["alertsAnswered"] == 1 and totals["mainSign"] == "stop_and_go"
    with factory() as db:
        assert db.scalar(select(func.count(dbm.BehaviourEvent.id))) == 1    # replaced, not doubled
    for bad in ({"action": "nonsense"}, {"kind": "cleared"}, {"timeS": -1}):
        assert api.post(url, json={"timeS": 4.2, "kind": "current", "action": "checked", **bad}, headers=h).status_code == 422
    assert "answer-alert" in [e["action"] for e in api.get("/api/my-activity", headers=h).json()["entries"]]
