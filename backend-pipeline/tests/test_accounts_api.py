"""Login, access control, activity log, settings and stored alerts.
The database is a temporary SQLite file (the real system uses PostgreSQL with the same code); videos are SYNTHETIC."""
import json
import time

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.main import create_app
from app.services.video_storage import find_video
from icbps_pipeline import db as dbm
from icbps_pipeline.auth import ALGORITHM, check_password, hash_password, make_token, read_token
from icbps_pipeline.risk_api import RISK_NAME, risk_dir

from tests.test_pipeline_api import client, detector, settings, video_id  # noqa: F401

SECRET = "test-secret-not-used-anywhere-else"


@pytest.fixture
def factory(tmp_path):
    f = dbm.make_session_factory(f"sqlite:///{tmp_path / 'test.db'}")
    with f() as db:
        db.add(dbm.User(username="admin1", role="admin", password_hash=hash_password("admin-pass-1")))
        db.add(dbm.User(username="op1", role="operator", password_hash=hash_password("operator-pass-1")))
        db.commit()
    return f


@pytest.fixture
def api(settings, detector, factory):
    return TestClient(create_app(settings, detector, accounts=(factory, SECRET)))


def login(api, user, password):
    return api.post("/api/login", json={"username": user, "password": password})


def auth(api, user="op1", password="operator-pass-1"):
    return {"Authorization": "Bearer " + login(api, user, password).json()["token"]}


def write_risk(settings, video_id, levels):
    """A risk.json as predict-risk would write it: 1 s apart, horizons now / +1 s / +3 s / +5 s."""
    path = risk_dir(find_video(video_id, settings)); path.mkdir(parents=True, exist_ok=True)
    risk = {"timeS": [float(i) for i in range(len(levels))], "level": levels, "horizonsS": [0.0, 1.0, 3.0, 5.0],
            "levelNames": ["Safe", "Warning", "Dangerous"]}
    (path / RISK_NAME).write_text(json.dumps(risk), encoding="utf-8")


def test_health_and_login_are_open_but_everything_else_needs_a_token(api, video_id):
    assert api.get("/api/health").status_code == 200
    for url in (f"/api/results/{video_id}", "/api/alerts", "/api/settings", "/api/me", f"/api/playback/{video_id}"):
        r = api.get(url)
        assert r.status_code == 401 and r.json()["detail"]["error"] == "not_logged_in", url
    assert api.post("/api/upload-video", files={"file": ("a.mp4", b"x")}).status_code == 401


def test_login_gives_a_token_and_wrong_password_is_refused_and_logged(api, factory):
    assert login(api, "op1", "wrong-password").status_code == 401
    assert login(api, "nobody", "operator-pass-1").status_code == 401
    ok = login(api, "op1", "operator-pass-1")
    assert ok.status_code == 200 and ok.json()["user"]["username"] == "op1" and ok.json()["user"]["role"] == "operator"
    assert "password" not in str(ok.json()["user"]).lower()
    me = api.get("/api/me", headers={"Authorization": "Bearer " + ok.json()["token"]}).json()
    assert me == ok.json()["user"]
    with factory() as db:
        rows = list(db.scalars(select(dbm.ActivityLog).where(dbm.ActivityLog.action == "login")))
    assert sorted(r.success for r in rows) == [False, False, True]


def test_forged_expired_and_wrong_secret_tokens_are_refused(api):
    forged = jwt.encode({"sub": "admin1", "role": "admin", "exp": int(time.time()) + 600}, "another-secret", algorithm=ALGORITHM)
    expired = make_token(SECRET, "op1", "operator", lifetime_s=-5)
    for token in (forged, expired, "garbage"):
        assert api.get("/api/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert read_token(SECRET, make_token(SECRET, "op1", "operator"))["role"] == "operator"


def test_token_in_the_query_is_accepted_for_image_tags(api):
    token = login(api, "op1", "operator-pass-1").json()["token"]
    assert api.get(f"/api/me?token={token}").status_code == 200


def test_passwords_are_stored_hashed(factory):
    with factory() as db:
        stored = db.scalar(select(dbm.User).where(dbm.User.username == "op1")).password_hash
    assert stored != "operator-pass-1" and check_password("operator-pass-1", stored) and not check_password("x", stored)


def test_only_an_admin_reaches_the_log_users_and_settings_changes(api):
    op, admin = auth(api), auth(api, "admin1", "admin-pass-1")
    assert api.get("/api/activity-log", headers=op).status_code == 403
    assert api.get("/api/users", headers=op).status_code == 403
    assert api.put("/api/settings", json={"cooldown_s": 5}, headers=op).status_code == 403
    assert api.get("/api/settings", headers=op).status_code == 200          # everyone may read the settings
    assert api.get("/api/activity-log", headers=admin).status_code == 200
    assert api.put("/api/settings", json={"cooldown_s": 5}, headers=admin).json()["settings"]["cooldown_s"] == 5


def test_settings_are_validated_and_saved(api):
    admin = auth(api, "admin1", "admin-pass-1")
    for bad in ({"warning_threshold": 0.7, "danger_threshold": 0.5}, {"nonsense": 1}, {"cooldown_s": -1},
                {"min_predicted_level": 3}, {"cooldown_s": "abc"}):
        r = api.put("/api/settings", json=bad, headers=admin)
        assert r.status_code == 422 and r.json()["detail"]["error"] == "bad_settings", bad
    api.put("/api/settings", json={"warning_threshold": 0.2, "danger_threshold": 0.5}, headers=admin)
    s = api.get("/api/settings", headers=admin).json()
    assert s["settings"]["warning_threshold"] == 0.2 and s["settings"]["danger_threshold"] == 0.5
    assert s["defaults"]["warning_threshold"] == 0.30


def test_creating_users(api):
    admin = auth(api, "admin1", "admin-pass-1")
    assert api.post("/api/users", json={"username": "new", "password": "short"}, headers=admin).status_code == 422
    assert api.post("/api/users", json={"username": "new", "password": "long-enough-1", "role": "boss"}, headers=admin).status_code == 422
    assert api.post("/api/users", json={"username": "op1", "password": "long-enough-1"}, headers=admin).status_code == 409
    assert api.post("/api/users", json={"username": "new", "password": "long-enough-1"}, headers=admin).status_code == 201
    assert login(api, "new", "long-enough-1").status_code == 200


def test_actions_are_written_to_the_activity_log(api, video_id):
    op, admin = auth(api), auth(api, "admin1", "admin-pass-1")
    api.get(f"/api/results/{video_id}", headers=op)      # reading is not logged
    api.post(f"/api/predict-risk/{video_id}", headers=op)  # fails (409): a failed action is not logged as done
    entries = api.get("/api/activity-log", headers=admin).json()["entries"]
    assert [e["action"] for e in entries] == ["login", "login"]
    write_risk(api.app.state.settings, video_id, [[0, 0, 0, 0]])
    api.post(f"/api/generate-alert/{video_id}", headers=op)
    entries = api.get("/api/activity-log", headers=admin).json()["entries"]
    assert entries[0]["action"] == "generate-alert" and entries[0]["username"] == "op1" and entries[0]["detail"] == "original.avi"  # the file name, not the id


def test_generate_alert_needs_the_risk_result_first(api, video_id):
    r = api.post(f"/api/generate-alert/{video_id}", headers=auth(api))
    assert r.status_code == 409 and r.json()["detail"]["error"] == "risk_missing"
    assert api.post("/api/generate-alert/" + "0" * 32, headers=auth(api)).status_code == 404


LEVELS = [[0, 0, 0, 0], [0, 0, 0, 0], [2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [2, 2, 2, 2], [2, 2, 2, 2]]


def test_alerts_are_stored_replaced_not_duplicated_and_follow_the_saved_cooldown(api, video_id, settings):
    op, admin = auth(api), auth(api, "admin1", "admin-pass-1")
    write_risk(settings, video_id, LEVELS)
    first = api.post(f"/api/generate-alert/{video_id}", headers=op).json()
    again = api.post(f"/api/generate-alert/{video_id}", headers=op).json()
    stored = api.get("/api/alerts", params={"video_id": video_id}, headers=op).json()["alerts"]
    assert first["alertCount"] == again["alertCount"] == len(stored)
    assert {a["level"] for a in stored} <= {"Safe", "Warning", "Dangerous"} and stored[0]["videoId"] == video_id
    with_cooldown = len(stored)
    api.put("/api/settings", json={"cooldown_s": 0}, headers=admin)
    api.post(f"/api/generate-alert/{video_id}", headers=op)
    no_cooldown = len(api.get("/api/alerts", params={"video_id": video_id}, headers=op).json()["alerts"])
    assert no_cooldown > with_cooldown           # the saved setting really changes what is generated
    assert api.get("/api/alerts", params={"video_id": "other"}, headers=op).json()["alerts"] == []
