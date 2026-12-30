"""Phone alerts. Nothing is sent to the internet here: the sending function is replaced. Alerts are SYNTHETIC rows."""
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from icbps_pipeline import db as dbm
from icbps_pipeline import phone_api
from icbps_pipeline.phone_api import AlertRef, create_phone_router

from tests.test_accounts_api import api, auth, factory  # noqa: F401
from tests.test_pipeline_api import client, detector, settings, video_id  # noqa: F401


@pytest.fixture
def outbox(monkeypatch):
    sent = []
    monkeypatch.setattr(phone_api, "post_to_ntfy", lambda *message: sent.append(message))
    return sent


def admin(api): return auth(api, "admin1", "admin-pass-1")


def raise_alerts(factory, video_id, camera="Gate 2"):
    with factory() as db:
        dbm.ensure_video(db, video_id, "clip.mp4").camera = camera
        for t, kind, level in ((5.0, "current", "Warning"), (12.4, "current", "Dangerous"), (9.0, "predicted", "Dangerous"), (20.0, "cleared", "Safe")):
            db.add(dbm.Alert(video_id=video_id, time_s=t, kind=kind, level=level, message="x"))
        db.commit()


def push(api, video_id, t=12.4, kind="current", headers=None):
    return api.post(f"/api/alerts/{video_id}/phone", json={"timeS": t, "kind": kind}, headers=headers or auth(api))


def code(r): return r.status_code, r.json()["detail"]["error"]


def test_an_operator_sends_a_dangerous_alert_once(api, factory, video_id, outbox):
    raise_alerts(factory, video_id); channel = api.post("/api/phone-alerts", headers=admin(api)).json()["channel"]
    r = push(api, video_id)
    assert r.status_code == 200 and [(m["timeS"], m["username"]) for m in r.json()["messages"]] == [(12.4, "op1")]
    assert len(outbox) == 1 and outbox[0][0] == channel and "Gate 2" in outbox[0][1] and "0:12" in outbox[0][2] and outbox[0][3] is True
    assert code(push(api, video_id)) == (409, "already_sent") and len(outbox) == 1
    with factory() as db:
        assert db.scalar(select(dbm.ActivityLog.username).where(dbm.ActivityLog.action == "phone-alert")) == "op1"


@pytest.mark.parametrize("t, kind", [(5.0, "current"), (9.0, "predicted"), (20.0, "cleared"), (13.0, "current")])
def test_only_a_real_dangerous_alert_can_be_sent(api, factory, video_id, outbox, t, kind):
    raise_alerts(factory, video_id); api.post("/api/phone-alerts", headers=admin(api))
    assert code(push(api, video_id, t, kind)) == (422, "not_dangerous") and not outbox


def test_the_message_holds_no_user_name_and_no_file_name(api, factory, video_id, outbox):
    raise_alerts(factory, video_id, camera=None); api.post("/api/phone-alerts", headers=admin(api)); push(api, video_id)
    text = " ".join(map(str, outbox[0][1:]))
    assert "op1" not in text and "clip" not in text and video_id not in text and "camera without a name" in text


def test_without_internet_the_operator_is_told_and_can_try_again(api, factory, video_id, monkeypatch):
    raise_alerts(factory, video_id); api.post("/api/phone-alerts", headers=admin(api)); h = auth(api)
    def offline(*message): raise OSError("no internet")
    monkeypatch.setattr(phone_api, "post_to_ntfy", offline)
    assert code(push(api, video_id, headers=h)) == (502, "not_sent")
    assert api.get(f"/api/alerts/{video_id}/phone", headers=h).json()["messages"] == []
    monkeypatch.setattr(phone_api, "post_to_ntfy", lambda *message: None)
    assert push(api, video_id, headers=h).status_code == 200


def test_off_by_default_and_only_administrators_change_it(api, factory, video_id, outbox):
    raise_alerts(factory, video_id); op, ad = auth(api), admin(api)
    assert api.get("/api/phone-alerts", headers=op).json() == {"enabled": False, "channel": None, "link": None}
    assert code(push(api, video_id, headers=op)) == (409, "phone_alerts_off")
    for call in (api.post("/api/phone-alerts", headers=op), api.delete("/api/phone-alerts", headers=op), api.post("/api/phone-alerts/test", headers=op)):
        assert code(call) == (403, "admin_only")
    first, second = (api.post("/api/phone-alerts", headers=ad).json()["channel"] for _ in range(2))
    assert first != second and len(second) == 26
    assert api.post("/api/phone-alerts/test", headers=ad).status_code == 200 and outbox[0][0] == second and outbox[0][3] is False
    api.delete("/api/phone-alerts", headers=ad)
    assert api.get("/api/phone-alerts", headers=ad).json()["enabled"] is False and code(push(api, video_id, headers=op)) == (409, "phone_alerts_off")


def test_operators_and_the_settings_page_never_see_the_channel_name(api, factory):
    channel = api.post("/api/phone-alerts", headers=admin(api)).json()["channel"]; op = auth(api)
    assert api.get("/api/phone-alerts", headers=op).json() == {"enabled": True, "channel": None, "link": None}
    assert channel not in api.get("/api/settings", headers=op).text
    assert channel not in api.get("/api/activity-log", headers=admin(api)).text


def test_an_alert_of_a_running_analysis_can_be_sent(settings, factory, video_id):
    """While a video is still being analysed its alerts are not in the database yet."""
    sent = []; job = SimpleNamespace(snapshot=lambda since: {"risk": {"alerts": [{"kind": "current", "time_s": 3.2, "level": 2}]}})
    router = create_phone_router(settings, factory, {video_id: job}, send=lambda *m: sent.append(m))
    with factory() as db:
        db.add(dbm.Setting(key=phone_api.CHANNEL_KEY, value=json.dumps("icbps-x"))); db.commit()
        route = next(r for r in router.routes if r.path == "/api/alerts/{video_id}/phone" and "POST" in r.methods)
        request = SimpleNamespace(state=SimpleNamespace(user={"sub": "op1", "role": "operator"}))
        assert len(route.endpoint(video_id, AlertRef(timeS=3.2, kind="current"), request, db)["messages"]) == 1
    assert len(sent) == 1


class FakeConnection:
    """Stands in for the internet. `broken_ipv4`: the first way of connecting fails."""
    made, status, broken_ipv4 = [], 200, False

    def __init__(self, host, timeout, source_address=None):
        self.host, self.timeout, self.source, self.sent = host, timeout, source_address, []; self.made.append(self)
    def connect(self):
        if self.broken_ipv4 and self.source: raise OSError("no IPv4")
    def request(self, *what): self.sent.append(what)
    def getresponse(self): return SimpleNamespace(status=self.status)
    def close(self): pass


@pytest.fixture
def internet(monkeypatch):
    kind = type("Fake", (FakeConnection,), {"made": []}); monkeypatch.setattr(phone_api.http.client, "HTTPSConnection", kind)
    return kind


def test_what_goes_to_ntfy_and_ipv4_is_used_first(internet):
    phone_api.post_to_ntfy("icbps-x", "T", "M", True)
    (c,) = internet.made; ((method, path, body, headers),) = c.sent
    assert (c.host, method, path) == ("ntfy.sh", "POST", "/") and c.source == ("0.0.0.0", 0) and c.timeout <= 10
    assert json.loads(body) == {"topic": "icbps-x", "title": "T", "message": "M", "priority": 5, "tags": ["rotating_light"]}


def test_a_network_with_ipv6_only_still_works_and_sends_once(internet):
    internet.broken_ipv4 = True; phone_api.post_to_ntfy("icbps-x", "T", "M", False)
    assert [len(c.sent) for c in internet.made] == [0, 1]


def test_a_refusal_by_the_service_is_an_error(internet):
    internet.status = 429
    with pytest.raises(OSError): phone_api.post_to_ntfy("icbps-x", "T", "M", True)
