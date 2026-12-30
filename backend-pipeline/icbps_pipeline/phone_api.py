"""Send a Dangerous alert to the phones of field staff, through the free ntfy service (US-16).

  GET    /api/phone-alerts                     is it on? administrators also see the channel name
  POST   /api/phone-alerts                     administrators: turn on, or make a new channel name
  DELETE /api/phone-alerts                     administrators: turn off
  POST   /api/phone-alerts/test                administrators: send a test message
  GET    /api/alerts/{video_id}/phone          what was already sent for this video
  POST   /api/alerts/{video_id}/phone          any user: send one alert (a person decides, nothing is sent by itself)

ntfy: the staff member opens the channel in the ntfy app; whatever is posted to the channel shows up on the phone.
A free channel has no password: whoever knows the name can read it (and post to it). So the name is long and random, and a message
holds only the camera name, the level and the time: no picture, no people's names, no user names.
Only alerts of level Dangerous that were really raised can be sent. "Expected soon" alerts cannot: early prediction is not reliable.
"""
from __future__ import annotations

import http.client
import json
import secrets
import threading

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from icbps_pipeline import db as dbm
from icbps_pipeline.accounts_api import fail
from icbps_pipeline.live_api import original_filename

HOST, TIMEOUT_S, CHANNEL_KEY = "ntfy.sh", 8, "phone_channel"
DANGEROUS = 2


class AlertRef(BaseModel):
    timeS: float
    kind: str


def post_to_ntfy(channel: str, title: str, message: str, urgent: bool) -> None:
    """Raises OSError when there is no internet or the service refuses."""
    body = {"topic": channel, "title": title, "message": message, "priority": 5 if urgent else 3, "tags": ["rotating_light" if urgent else "white_check_mark"]}
    connection = connect()
    try:
        connection.request("POST", "/", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
        answer = connection.getresponse()
        if answer.status != 200:
            raise OSError(f"ntfy answered {answer.status}")
    except http.client.HTTPException as err:
        raise OSError(str(err)) from err
    finally:
        connection.close()


def connect() -> http.client.HTTPSConnection:
    """IPv4 first. Many networks advertise IPv6 without it working; trying those addresses first cost 61 s here (31 Dec).
    A local IPv4 address makes Python skip the IPv6 ones at once. Only connecting is tried twice, so nothing is sent twice."""
    try:
        connection = http.client.HTTPSConnection(HOST, timeout=TIMEOUT_S, source_address=("0.0.0.0", 0)); connection.connect()
    except OSError:
        connection = http.client.HTTPSConnection(HOST, timeout=TIMEOUT_S); connection.connect()
    return connection


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def create_phone_router(settings: Settings, session_factory, live_jobs: dict | None = None, send=None) -> APIRouter:
    """live_jobs: analyses that are still running (their alerts are not in the database yet). send: replaced in tests."""
    router, guard = APIRouter(prefix="/api", tags=["Phone alerts"]), threading.Lock()

    def get_db():
        with session_factory() as db:
            yield db

    def channel_of(db: Session) -> str | None:
        row = db.get(dbm.Setting, CHANNEL_KEY)
        return json.loads(row.value) if row else None

    def state(db: Session, request: Request) -> dict:
        channel = channel_of(db)
        show = channel if request.state.user["role"] == "admin" else None
        return {"enabled": channel is not None, "channel": show, "link": f"https://{HOST}/{show}" if show else None}

    def deliver(channel: str, title: str, message: str, urgent: bool) -> None:
        try:
            (send or post_to_ntfy)(channel, title, message, urgent)
        except OSError:
            raise fail(502, "not_sent", "the message was NOT sent: check the internet connection, or phone the staff")

    def alert_level(db: Session, video_id: str, ref: AlertRef) -> int | None:
        """Level of the alert that was really raised at this moment (None = there is none)."""
        job = (live_jobs or {}).get(video_id)
        if job is not None:
            risk = job.snapshot(10 ** 9)["risk"]
            for a in (risk or {}).get("alerts", []):
                if a["kind"] == ref.kind and abs(a["time_s"] - ref.timeS) < 0.06:
                    return int(a["level"])
        row = db.scalar(select(dbm.Alert).where(dbm.Alert.video_id == video_id, dbm.Alert.kind == ref.kind,
                                                dbm.Alert.time_s.between(ref.timeS - 0.06, ref.timeS + 0.06)))
        return ["Safe", "Warning", "Dangerous"].index(row.level) if row else None

    def sent(db: Session, video_id: str) -> dict:
        rows = db.scalars(select(dbm.PhoneMessage).where(dbm.PhoneMessage.video_id == video_id).order_by(dbm.PhoneMessage.at))
        return {"enabled": channel_of(db) is not None,
                "messages": [{"timeS": r.time_s, "kind": r.kind, "username": r.username, "at": r.at.isoformat()} for r in rows]}

    def path_or_404(video_id: str):
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise fail(404, "video_not_found", str(err))

    @router.get("/phone-alerts")
    def read(request: Request, db: Session = Depends(get_db)) -> dict:
        return state(db, request)

    @router.post("/phone-alerts")
    def turn_on(request: Request, db: Session = Depends(get_db)) -> dict:
        value = json.dumps("icbps-" + secrets.token_hex(10))
        row = db.get(dbm.Setting, CHANNEL_KEY)
        if row is None:
            db.add(dbm.Setting(key=CHANNEL_KEY, value=value))
        else:
            row.value = value
        db.commit()
        return state(db, request)

    @router.delete("/phone-alerts")
    def turn_off(request: Request, db: Session = Depends(get_db)) -> dict:
        row = db.get(dbm.Setting, CHANNEL_KEY)
        if row is not None:
            db.delete(row)
            db.commit()
        return state(db, request)

    def channel_or_409(db: Session) -> str:
        channel = channel_of(db)
        if channel is None:
            raise fail(409, "phone_alerts_off", "phone alerts are turned off; an administrator can turn them on in System settings")
        return channel

    @router.post("/phone-alerts/test")
    def test_message(db: Session = Depends(get_db)) -> dict:
        deliver(channel_or_409(db), "ICBPS test message", "This phone receives crowd alerts. This is only a test.", False)
        return {"sent": True}

    @router.get("/alerts/{video_id}/phone")
    def read_sent(video_id: str, db: Session = Depends(get_db)) -> dict:
        path_or_404(video_id)
        return sent(db, video_id)

    @router.post("/alerts/{video_id}/phone")
    def send_alert(video_id: str, body: AlertRef, request: Request, db: Session = Depends(get_db)) -> dict:
        path = path_or_404(video_id)
        channel = channel_or_409(db)
        if body.kind != "current" or alert_level(db, video_id, body) != DANGEROUS:
            raise fail(422, "not_dangerous", "only an alert of level Dangerous can be sent to phones")
        with guard:                                       # two quick clicks must not send two messages
            t = round(body.timeS, 1)
            if db.scalar(select(dbm.PhoneMessage.id).where(dbm.PhoneMessage.video_id == video_id, dbm.PhoneMessage.kind == body.kind,
                                                           dbm.PhoneMessage.time_s.between(t - 0.06, t + 0.06))):
                raise fail(409, "already_sent", "this alert was already sent to the phones")
            video = dbm.ensure_video(db, video_id, original_filename(path))
            place = video.camera or "camera without a name"
            deliver(channel, f"DANGEROUS crowd movement: {place}",
                    f"Place: {place}. Seen at {clock(body.timeS)} in the video. Please go and check, and report back to the control room.", True)
            db.add(dbm.PhoneMessage(video_id=video_id, time_s=t, kind=body.kind, username=request.state.user["sub"]))
            db.commit()
        return sent(db, video_id)

    return router
