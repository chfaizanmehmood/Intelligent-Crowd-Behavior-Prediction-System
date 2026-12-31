"""Reports over a longer time, where and when a video was recorded, and what staff did about an alert (US-14).

  GET  /api/report?days=7&camera=&tz_minutes=300   when does the crowd leave Safe, per weekday and hour
  PUT  /api/videos/{video_id}/details              camera name and the real recording time of a video
  GET  /api/alerts/{video_id}/responses            what was done about the alerts of this video
  POST /api/alerts/{video_id}/respond              record what was done (one answer per alert, can be changed)

A report uses the time the video was RECORDED, never the time it was uploaded: a clip from Monday 17:00 uploaded on
Friday belongs to Monday 17:00. Videos without a recording time are counted as `undated` and left out.

An hour is only called a repeating pattern when footage of at least MIN_DAYS different days exists for it and the level
left Safe on at least half of them. These limits are operational definitions chosen by us, not learned values.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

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
from m8_convlstm.data import FPS

MIN_DAYS = 3
ACTIONS = ("checked", "staff_sent", "entry_held", "exits_opened", "announcement", "emergency", "false_alarm")


class Details(BaseModel):
    camera: str = ""
    recordedAt: datetime | None = None


class Response(BaseModel):
    timeS: float
    kind: str
    action: str


def utc(value: datetime) -> datetime:
    """SQLite gives times back without a zone; everything is stored as UTC."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def build_report(db: Session, days: int = 7, camera: str = "", tz_minutes: int = 0, now: datetime | None = None) -> dict:
    now, zone = now or dbm.now(), timezone(timedelta(minutes=tz_minutes))
    everything = list(db.scalars(select(dbm.Video).where(dbm.Video.status == "analysed")))
    wanted = [v for v in everything if not camera or v.camera == camera]
    dated = [v for v in wanted if v.recorded_at is not None]
    since = now - timedelta(days=days) if days else None
    videos = sorted((v for v in dated if since is None or since <= utc(v.recorded_at) <= now), key=lambda v: utc(v.recorded_at))
    ids = [v.video_id for v in videos]

    def rows(*columns, table):
        found = defaultdict(list)
        for video_id, *values in db.execute(select(table.video_id, *columns).where(table.video_id.in_(ids))):
            found[video_id].append(values)
        return found

    metrics = rows(dbm.CrowdMetric.time_s, dbm.CrowdMetric.people_count, table=dbm.CrowdMetric)
    levels = rows(dbm.Prediction.time_s, dbm.Prediction.level_now, table=dbm.Prediction)
    alerts = rows(dbm.Alert.time_s, dbm.Alert.kind, table=dbm.Alert)
    signs = rows(dbm.BehaviourEvent.start_s, dbm.BehaviourEvent.indicator, table=dbm.BehaviourEvent)
    answers = rows(dbm.AlertResponse.time_s, dbm.AlertResponse.kind, table=dbm.AlertResponse)

    slots: dict = defaultdict(lambda: {"steps": 0, "people": 0, "peak": 0, "Safe": 0, "Warning": 0, "Dangerous": 0, "alerts": 0,
                                       "dates": set(), "unsafe": set(), "signs": Counter()})
    listed, answered, raised = [], 0, 0
    for v in videos:
        start = utc(v.recorded_at)

        def slot(t: float):
            at = (start + timedelta(seconds=t)).astimezone(zone)
            return slots[(at.weekday(), at.hour)], at.date()

        for t, people in metrics[v.video_id]:
            s, date = slot(t)
            s["steps"] += 1; s["people"] += people; s["peak"] = max(s["peak"], people); s["dates"].add(date)
        for t, level in levels[v.video_id]:
            s, date = slot(t)
            s[level] += 1
            if level != "Safe":
                s["unsafe"].add(date)
        for t, sign in signs[v.video_id]:
            slot(t)[0]["signs"][sign] += 1
        done = {(round(t, 1), kind) for t, kind in answers[v.video_id]}
        real = [(t, kind) for t, kind in alerts[v.video_id] if kind != "cleared"]
        for t, _ in real:
            slot(t)[0]["alerts"] += 1
        raised += len(real); answered += sum((round(t, 1), kind) in done for t, kind in real)
        seen = {level for _, level in levels[v.video_id]}
        counts = [p for _, p in metrics[v.video_id]]
        listed.append({"videoId": v.video_id, "filename": v.filename, "camera": v.camera or "", "recordedAt": start.isoformat(),
                       "durationS": v.duration_s, "maxPeople": max(counts, default=0), "alertCount": len(real),
                       "highestLevel": next((n for n in ("Dangerous", "Warning", "Safe") if n in seen), None)})

    def merged(keys) -> dict:
        parts = [slots[k] for k in keys]
        total = {k: sum(p[k] for p in parts) for k in ("steps", "people", "Safe", "Warning", "Dangerous", "alerts")}
        judged = total["Safe"] + total["Warning"] + total["Dangerous"]
        signs_all = sum((p["signs"] for p in parts), Counter())
        return {"minutes": round(total["steps"] / FPS / 60, 2), "averagePeople": round(total["people"] / total["steps"], 1) if total["steps"] else 0.0,
                "peakPeople": max((p["peak"] for p in parts), default=0),
                "unsafeShare": round((total["Warning"] + total["Dangerous"]) / judged, 4) if judged else 0.0,
                "dangerousMinutes": round(total["Dangerous"] / FPS / 60, 2), "alerts": total["alerts"],
                "days": len(set().union(*(p["dates"] for p in parts))), "unsafeDays": len(set().union(*(p["unsafe"] for p in parts))),
                "mainSign": signs_all.most_common(1)[0][0] if signs_all else None}

    keys = sorted(k for k in slots if slots[k]["steps"])
    hours = sorted({h for _, h in keys})
    repeats = lambda s: s["days"] >= MIN_DAYS and s["unsafeDays"] * 2 >= s["days"]
    patterns = [{"weekday": None, "hour": h, **s} for h in hours if repeats(s := merged([k for k in keys if k[1] == h]))]
    general = {p["hour"] for p in patterns}
    patterns += [{"weekday": k[0], "hour": k[1], **s} for k in keys if k[1] not in general and repeats(s := merged([k]))]
    patterns.sort(key=lambda p: (-p["unsafeDays"] / p["days"], -p["unsafeShare"]))
    return {"days": days, "camera": camera, "cameras": sorted({v.camera for v in everything if v.camera}), "minDays": MIN_DAYS,
            "undated": [{"videoId": v.video_id, "filename": v.filename} for v in wanted if v.recorded_at is None],
            "outsidePeriod": len(dated) - len(videos),
            "totals": {"videos": len(videos), **merged(keys), "alerts": raised, "alertsAnswered": answered},
            "slots": [{"weekday": wd, "hour": h, **merged([(wd, h)])} for wd, h in keys], "patterns": patterns, "videos": listed[::-1]}


def create_reports_router(settings: Settings, session_factory) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["Reports"])

    def get_db():
        with session_factory() as db:
            yield db

    def path_or_404(video_id: str):
        try:
            return find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise fail(404, "video_not_found", str(err))

    @router.get("/report")
    def report(days: int = 7, camera: str = "", tz_minutes: int = 0, db: Session = Depends(get_db)) -> dict:
        if not 0 <= days <= 3650 or not -840 <= tz_minutes <= 840:
            raise fail(422, "bad_period", "days must be 0 to 3650 and tz_minutes -840 to 840")
        return build_report(db, days, camera, tz_minutes)

    @router.get("/videos/{video_id}/details")
    def read_details(video_id: str, db: Session = Depends(get_db)) -> dict:
        path_or_404(video_id)
        v = db.get(dbm.Video, video_id)
        return {"videoId": video_id, "camera": (v and v.camera) or "", "recordedAt": utc(v.recorded_at).isoformat() if v and v.recorded_at else None}

    @router.put("/videos/{video_id}/details")
    def save_details(video_id: str, body: Details, request: Request, db: Session = Depends(get_db)) -> dict:
        path = path_or_404(video_id)
        if body.recordedAt is not None:
            if body.recordedAt.tzinfo is None:
                raise fail(422, "bad_time", "the recording time needs a time zone")
            if utc(body.recordedAt) > dbm.now() + timedelta(minutes=5):
                raise fail(422, "bad_time", "the recording time cannot be in the future")
        v = dbm.ensure_video(db, video_id, original_filename(path), request.state.user["sub"])
        v.camera = " ".join(body.camera.split())[:80] or None
        v.recorded_at = utc(body.recordedAt) if body.recordedAt else None
        db.commit()
        return read_details(video_id, db)

    def answers(db: Session, video_id: str) -> dict:
        return {"responses": [{"timeS": r.time_s, "kind": r.kind, "action": r.action, "username": r.username, "at": utc(r.at).isoformat()}
                              for r in db.scalars(select(dbm.AlertResponse).where(dbm.AlertResponse.video_id == video_id))]}

    @router.get("/alerts/{video_id}/responses")
    def responses(video_id: str, db: Session = Depends(get_db)) -> dict:
        path_or_404(video_id)
        return answers(db, video_id)

    @router.post("/alerts/{video_id}/respond")
    def respond(video_id: str, body: Response, request: Request, db: Session = Depends(get_db)) -> dict:
        """Kept apart from the alerts table: alerts are written again when a video is analysed again, answers must survive."""
        path = path_or_404(video_id)
        if body.action not in ACTIONS or body.kind not in ("current", "predicted") or not 0 <= body.timeS < 1e6:
            raise fail(422, "bad_response", "unknown action or alert")
        dbm.ensure_video(db, video_id, original_filename(path))
        t = round(body.timeS, 1)
        row = db.scalar(select(dbm.AlertResponse).where(dbm.AlertResponse.video_id == video_id, dbm.AlertResponse.kind == body.kind,
                                                        dbm.AlertResponse.time_s.between(t - 0.05, t + 0.05)))
        if row is None:
            row = dbm.AlertResponse(video_id=video_id, time_s=t, kind=body.kind)
            db.add(row)
        row.action, row.username, row.at = body.action, request.state.user["sub"], dbm.now()
        db.commit()
        return answers(db, video_id)

    return router
