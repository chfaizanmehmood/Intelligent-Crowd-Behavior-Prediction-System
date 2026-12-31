"""Sign-up with approval, profile, pictures, user management by an administrator, stored analyses.
Temporary SQLite database, SYNTHETIC video and pictures, throwaway passwords."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select, text

from app.main import create_app
from icbps_pipeline import db as dbm

from tests.test_accounts_api import SECRET, api, auth, factory, login  # noqa: F401
from tests.test_pipeline_api import client, detector, settings, video_id  # noqa: F401

NEW = {"username": "sara", "password": "sara-pass-123", "fullName": "Sara K"}


def admin_of(api):
    return auth(api, "admin1", "admin-pass-1")


def code(response):
    return response.json()["detail"]["error"]


def picture(w=600, h=300, ext=".png"):
    image = np.zeros((h, w, 3), np.uint8)
    image[:, w // 2 - h // 2:w // 2 + h // 2] = (0, 0, 255)      # the centred square is red, the sides are black
    return cv2.imencode(ext, image)[1].tobytes()


def test_sign_up_waits_for_approval_and_can_never_make_an_admin(api):
    r = api.post("/api/register", json={**NEW, "role": "admin", "active": True})
    assert r.status_code == 201 and r.json() == {"username": "sara", "pending": True}
    assert code(login(api, "sara", NEW["password"])) == "account_pending"
    assert code(login(api, "sara", "wrong-password")) == "bad_login"      # the state is not told to a guesser
    admin = admin_of(api)
    row = next(u for u in api.get("/api/users", headers=admin).json()["users"] if u["username"] == "sara")
    assert row["role"] == "operator" and row["pending"] and not row["active"]
    assert api.get("/api/overview", headers=admin).json()["pendingUsers"] == 1
    approved = api.patch("/api/users/sara", json={"active": True}, headers=admin).json()
    assert approved["active"] and not approved["pending"]
    assert login(api, "sara", NEW["password"]).status_code == 200
    assert "pendingUsers" not in api.get("/api/overview", headers=auth(api)).json()


@pytest.mark.parametrize("change,expected", [({"username": "a b"}, "bad_username"), ({"username": "xy"}, "bad_username"),
                                             ({"username": "a/../b"}, "bad_username"), ({"password": "short"}, "bad_password"),
                                             ({"password": "x" * 73}, "bad_password"), ({"fullName": "  "}, "bad_name"),
                                             ({"username": "OP1"}, "user_exists")])
def test_bad_sign_ups_are_refused(api, change, expected):
    r = api.post("/api/register", json={**NEW, **change})
    assert r.status_code in (409, 422) and code(r) == expected


def test_the_role_chosen_on_the_sign_in_page_must_match(api):
    body = {"username": "op1", "password": "operator-pass-1"}
    r = api.post("/api/login", json={**body, "role": "admin"})
    assert r.status_code == 403 and code(r) == "wrong_role"
    assert api.post("/api/login", json={**body, "role": "operator"}).status_code == 200
    # with a wrong password the answer must not reveal the role
    assert code(api.post("/api/login", json={**body, "password": "nope", "role": "admin"})) == "bad_login"


def test_disabled_removed_and_demoted_users_lose_access_at_once(api):
    admin, op = admin_of(api), auth(api)
    assert api.get("/api/me", headers=op).status_code == 200
    api.patch("/api/users/op1", json={"active": False}, headers=admin)
    assert api.get("/api/me", headers=op).status_code == 401                 # the same, still unexpired token
    assert code(login(api, "op1", "operator-pass-1")) == "account_disabled"
    api.patch("/api/users/op1", json={"active": True, "role": "admin"}, headers=admin)
    assert api.get("/api/users", headers=op).status_code == 200              # promoted
    api.patch("/api/users/op1", json={"role": "operator"}, headers=admin)
    assert api.get("/api/users", headers=op).status_code == 403              # demoted
    assert api.delete("/api/users/op1", headers=admin).status_code == 200
    assert api.get("/api/me", headers=op).status_code == 401
    assert api.delete("/api/users/op1", headers=admin).status_code == 404


def test_operators_cannot_manage_users_and_an_admin_cannot_lock_themselves_out(api):
    admin, op = admin_of(api), auth(api)
    assert api.patch("/api/users/op1", json={"role": "admin"}, headers=op).status_code == 403
    assert api.delete("/api/users/admin1", headers=op).status_code == 403
    for r in (api.patch("/api/users/admin1", json={"active": False}, headers=admin), api.delete("/api/users/admin1", headers=admin)):
        assert r.status_code == 409 and code(r) == "own_account"


def test_admin_can_reset_a_password(api):
    admin = admin_of(api)
    assert code(api.patch("/api/users/op1", json={"password": "short"}, headers=admin)) == "bad_password"
    api.patch("/api/users/op1", json={"password": "a-new-pass-99"}, headers=admin)
    assert login(api, "op1", "operator-pass-1").status_code == 401 and login(api, "op1", "a-new-pass-99").status_code == 200


def test_changing_my_own_name_and_password(api):
    op = auth(api)
    assert api.put("/api/me", json={"fullName": " Ali Raza "}, headers=op).json()["fullName"] == "Ali Raza"
    assert code(api.post("/api/me/password", json={"current": "wrong", "new": "next-pass-55"}, headers=op)) == "wrong_password"
    assert login(api, "op1", "operator-pass-1").status_code == 200           # nothing was changed
    assert api.post("/api/me/password", json={"current": "operator-pass-1", "new": "next-pass-55"}, headers=op).status_code == 200
    assert login(api, "op1", "operator-pass-1").status_code == 401 and login(api, "op1", "next-pass-55").status_code == 200


def test_profile_picture_is_cropped_and_can_be_seen_by_others(api):
    op, admin = auth(api), admin_of(api)
    assert api.get("/api/users/op1/photo", headers=op).status_code == 404
    r = api.put("/api/me/photo", files={"file": ("me.png", picture())}, headers=op)
    assert r.status_code == 200 and r.json()["hasPhoto"]
    shown = api.get("/api/users/op1/photo", headers=admin)
    image = cv2.imdecode(np.frombuffer(shown.content, np.uint8), cv2.IMREAD_COLOR)
    assert shown.headers["content-type"] == "image/jpeg" and image.shape == (256, 256, 3)
    assert image[:, :, 2].min() > 200                                        # only the red middle, no black sides
    for bad in (b"not a picture", b""):
        assert code(api.put("/api/me/photo", files={"file": ("x.jpg", bad)}, headers=op)) == "bad_photo"
    assert api.put("/api/me/photo", files={"file": ("x.jpg", b"0" * (5 * 1024 * 1024 + 1))}, headers=op).status_code == 413
    assert not api.delete("/api/me/photo", headers=op).json()["hasPhoto"]


def test_activity_of_one_user(api):
    admin, op = admin_of(api), auth(api)
    api.put("/api/me", json={"fullName": "Ali"}, headers=op)
    only = api.get("/api/activity-log", params={"username": "op1"}, headers=admin).json()["entries"]
    assert [e["action"] for e in only] == ["update-profile", "login"]
    mine = api.get("/api/my-activity", params={"username": "admin1"}, headers=op).json()["entries"]
    assert {e["username"] for e in mine} == {"op1"}                          # an operator cannot ask for another name
    api.patch("/api/users/op1", json={"password": "secret-value-1"}, headers=admin)
    log = api.get("/api/activity-log", headers=admin).json()["entries"]
    assert log[0]["action"] == "update-user" and log[0]["detail"] == "op1" and "secret-value-1" not in str(log)


def result(levels=(0, 1, 2)):
    return {"steps": [{"timeS": i * 0.2, "count": 3 + i, "speed": 0.1} for i in range(len(levels))],
            "risk": {"levelNames": ["Safe", "Warning", "Dangerous"], "timeS": [i * 0.2 for i in range(len(levels))],
                     "score": [[0.1 * i, 0, 0, 0] for i in range(len(levels))], "level": [[v, 0, 0, 0] for v in levels],
                     "alerts": [{"time_s": 0.4, "kind": "current", "level": 2, "horizon_s": None, "message": "m"},
                                {"time_s": 0.6, "kind": "cleared", "level": 0, "horizon_s": None, "message": "c"}]}}


def test_a_finished_analysis_is_stored_once_and_listed(api, factory):
    with factory() as db:
        dbm.ensure_video(db, "v1", "clip.mp4", "op1")
        assert dbm.save_analysis(db, "v1", "clip.mp4", result())
        assert dbm.save_analysis(db, "v1", "clip.mp4", result())             # again: replaced, not doubled
        assert not dbm.save_analysis(db, "v1", "clip.mp4", result(), only_if_missing=True)
        assert len(list(db.scalars(select(dbm.CrowdMetric)))) == 3
    op = auth(api)
    v = api.get("/api/videos", headers=op).json()["videos"][0]
    assert (v["filename"], v["uploadedBy"], v["maxPeople"], v["averagePeople"], v["highestLevel"], v["alertCount"]) == \
           ("clip.mp4", "op1", 5, 4.0, "Dangerous", 1)                       # the "cleared" message is not an alert
    o = api.get("/api/overview", headers=op).json()
    assert (o["videos"], o["alerts"], o["videosWithDanger"]) == (1, 1, 1)


def test_removing_a_user_keeps_the_videos_and_the_log(api, factory):
    auth(api)                                                                 # one log entry of op1
    with factory() as db:
        dbm.ensure_video(db, "v1", "clip.mp4", "op1")
        dbm.save_analysis(db, "v1", "clip.mp4", result())
    admin = admin_of(api)
    assert next(u for u in api.get("/api/users", headers=admin).json()["users"] if u["username"] == "op1")["videoCount"] == 1
    api.delete("/api/users/op1", headers=admin)
    assert api.get("/api/videos", headers=admin).json()["videos"][0]["uploadedBy"] is None
    assert api.get("/api/activity-log", params={"username": "op1"}, headers=admin).json()["entries"]


def test_an_older_database_gets_the_new_columns_and_keeps_its_users(tmp_path):
    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = create_engine(url)
    with engine.begin() as c:                                                 # the users table as it was before
        c.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY, username VARCHAR(50), full_name VARCHAR(100), "
                       "password_hash VARCHAR(100), role VARCHAR(10), active BOOLEAN, created_at DATETIME)"))
        c.execute(text("INSERT INTO users VALUES (1,'boss','Boss','x','admin',1,'2026-12-01 10:00:00')"))
    f = dbm.make_session_factory(url)
    assert {"photo", "pending"} <= {c["name"] for c in inspect(engine).get_columns("users")}
    with f() as db:
        boss = db.scalar(select(dbm.User))
        assert boss.username == "boss" and boss.active and not boss.pending and boss.photo is None
    dbm.make_session_factory(url)                                             # starting again changes nothing


def test_live_analysis_stores_its_numbers_for_the_user_who_started_it(api, settings, detector, factory, video_id):
    import time
    op = auth(api)
    r = api.post(f"/api/live/{video_id}/start", headers=op)
    if r.status_code == 503:
        pytest.skip("no trained model file on this computer")
    end = time.time() + 60
    while time.time() < end and api.get(f"/api/live/{video_id}", headers=op).json()["status"] not in ("done", "error"):
        time.sleep(0.2)
    v = api.get("/api/videos", headers=op).json()["videos"][0]
    assert v["videoId"] == video_id and v["uploadedBy"] == "op1" and v["status"] == "analysed" and v["maxPeople"] == 1


def test_the_browser_can_read_a_refusal(api):
    """Without this header the page would say "cannot reach the backend" instead of returning to the sign-in page."""
    origin = {"Origin": "http://localhost:5173"}
    r = api.get("/api/me", headers=origin)
    assert r.status_code == 401 and r.headers["access-control-allow-origin"] == origin["Origin"]
    assert "access-control-allow-origin" not in api.get("/api/me", headers={"Origin": "http://other-site.example"}).headers


def test_the_log_shows_file_names_instead_of_video_ids(api, factory):
    with factory() as db:
        dbm.ensure_video(db, "v1", "clip.mp4", "op1")
        dbm.log_activity(db, "op1", "analyze-video", "v1")
    assert api.get("/api/my-activity", headers=auth(api)).json()["entries"][1]["detail"] == "clip.mp4"
