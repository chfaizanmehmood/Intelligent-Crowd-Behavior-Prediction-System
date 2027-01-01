"""Database layer (SDS tables) with SQLAlchemy.

The SDS lists seven tables: User (with the Operator and Admin roles), Video, CrowdMetrics, Prediction, Alert and
ActivityLog. The code works with PostgreSQL (the real system) and with SQLite (used only by the automated tests,
so they need no database server). Which one is used is decided only by the connection URL.

Notes that match the rest of the project:
  * density in CrowdMetrics is in image space (people per grid cell), not people per m2 (no camera calibration);
  * Prediction.level is Safe / Warning / Dangerous (the code's three levels), not Low / Medium / High.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text, create_engine,
                        delete, func, inspect, select, text, update)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

ROLES = ("operator", "admin")

# Adjustable system settings (SDS "System Setting": alert thresholds and related behaviour) and their defaults.
DEFAULT_SETTINGS = {
    "warning_threshold": 0.30,   # risk score at which the level becomes Warning
    "danger_threshold": 0.60,    # risk score at which the level becomes Dangerous
    "cooldown_s": 10.0,          # the same kind of alert is not repeated within this many seconds
    "min_predicted_level": 2,    # predicted alerts only for this level or higher (1 = Warning, 2 = Dangerous)
}


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    full_name: Mapped[str] = mapped_column(String(100), default="")
    password_hash: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(10))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    pending: Mapped[bool | None] = mapped_column(Boolean, default=False, nullable=True)  # signed up, waits for an admin
    photo: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)              # small square JPEG
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Video(Base):
    __tablename__ = "videos"
    video_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(20), default="uploaded")
    camera: Mapped[str | None] = mapped_column(String(80), nullable=True)                       # "Main gate"
    recorded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)  # start of the recording


class CrowdMetric(Base):
    __tablename__ = "crowd_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"), index=True)
    time_s: Mapped[float] = mapped_column(Float)
    people_count: Mapped[int] = mapped_column(Integer)
    mean_speed: Mapped[float] = mapped_column(Float)         # mean optical-flow speed, image units


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"), index=True)
    time_s: Mapped[float] = mapped_column(Float)
    score_now: Mapped[float] = mapped_column(Float)
    level_now: Mapped[str] = mapped_column(String(10))       # Safe | Warning | Dangerous


class BehaviourForecast(Base):
    """Latest completed behaviour forecast, kept separate from current panic scores."""
    __tablename__ = "behaviour_forecasts"
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id", ondelete="CASCADE"), primary_key=True)
    payload: Mapped[str] = mapped_column(Text)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"), index=True)
    time_s: Mapped[float] = mapped_column(Float)
    kind: Mapped[str] = mapped_column(String(10))            # current | predicted | cleared
    level: Mapped[str] = mapped_column(String(10))
    horizon_s: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AlertResponse(Base):
    """What a person did about one alert. Found by video, kind and time, because alerts are written again on a new analysis."""
    __tablename__ = "alert_responses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"), index=True)
    time_s: Mapped[float] = mapped_column(Float)
    kind: Mapped[str] = mapped_column(String(10))
    action: Mapped[str] = mapped_column(String(20))
    username: Mapped[str] = mapped_column(String(50))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class PhoneMessage(Base):
    """One alert that a person sent to the phones of field staff."""
    __tablename__ = "phone_messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"), index=True)
    time_s: Mapped[float] = mapped_column(Float)
    kind: Mapped[str] = mapped_column(String(10))
    username: Mapped[str] = mapped_column(String(50))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class BehaviourEvent(Base):
    """One event found by the behaviour rules (M6)."""
    __tablename__ = "behaviour_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"), index=True)
    indicator: Mapped[str] = mapped_column(String(40))
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)


class ActivityLog(Base):
    __tablename__ = "activity_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    username: Mapped[str] = mapped_column(String(50), default="")
    action: Mapped[str] = mapped_column(String(40))
    detail: Mapped[str] = mapped_column(Text, default="")
    success: Mapped[bool] = mapped_column(Boolean, default=True)


class Setting(Base):
    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[str] = mapped_column(Text)                 # JSON text


def _env_value(name: str) -> str | None:
    value = os.environ.get(name)
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not value and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith(name + "="):
                value = line.split("=", 1)[1].strip()
    return value


def jwt_secret() -> str:
    secret = _env_value("ICBPS_JWT_SECRET")
    if not secret:
        raise RuntimeError("ICBPS_JWT_SECRET is not set. Run scripts/setup_database.py once.")
    return secret


def database_url() -> str:
    """ICBPS_DATABASE_URL from the environment or from backend-pipeline/.env (never committed)."""
    url = _env_value("ICBPS_DATABASE_URL")
    if not url:
        raise RuntimeError("ICBPS_DATABASE_URL is not set. Run scripts/setup_database.py once.")
    return url


def add_missing_columns(engine) -> list[str]:
    """create_all() never changes an existing table, so NULLABLE columns added later are created here.

    This keeps the accounts and results already stored in PostgreSQL. Returns the columns it added.
    """
    added, inspector = [], inspect(engine)
    for table in Base.metadata.sorted_tables:
        existing = {c["name"] for c in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name not in existing and column.nullable:
                kind = column.type.compile(engine.dialect)
                with engine.begin() as connection:
                    connection.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {kind}"))
                added.append(f"{table.name}.{column.name}")
    return added


def make_session_factory(url: str) -> sessionmaker:
    engine = create_engine(url, future=True, pool_pre_ping=True)
    Base.metadata.create_all(engine)
    add_missing_columns(engine)
    return sessionmaker(engine, expire_on_commit=False)


def get_settings(db: Session) -> dict:
    stored = {row.key: json.loads(row.value) for row in db.scalars(select(Setting)) if row.key in DEFAULT_SETTINGS}
    return {**DEFAULT_SETTINGS, **stored}


def validate_settings(values: dict) -> dict:
    """Only known keys, sensible ranges. Raises ValueError with a readable message."""
    unknown = set(values) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    merged = {**DEFAULT_SETTINGS, **values}
    try:
        warn, danger = float(merged["warning_threshold"]), float(merged["danger_threshold"])
        cooldown, minimum = float(merged["cooldown_s"]), int(merged["min_predicted_level"])
    except (TypeError, ValueError):
        raise ValueError("settings must be numbers")
    if not 0.0 < warn < danger <= 1.0:
        raise ValueError("need 0 < warning_threshold < danger_threshold <= 1")
    if cooldown < 0 or cooldown > 3600:
        raise ValueError("cooldown_s must be between 0 and 3600")
    if minimum not in (1, 2):
        raise ValueError("min_predicted_level must be 1 or 2")
    cleaned = {"warning_threshold": warn, "danger_threshold": danger, "cooldown_s": cooldown, "min_predicted_level": minimum}
    return {k: cleaned[k] for k in values}


def save_settings(db: Session, values: dict) -> dict:
    clean = validate_settings(values)
    for key, value in clean.items():
        row = db.get(Setting, key)
        if row is None:
            db.add(Setting(key=key, value=json.dumps(value)))
        else:
            row.value = json.dumps(value)
    db.commit()
    return get_settings(db)


def log_activity(db: Session, username: str, action: str, detail: str = "", success: bool = True) -> None:
    db.add(ActivityLog(username=username, action=action, detail=detail[:500], success=success))
    db.commit()


def ensure_video(db: Session, video_id: str, filename: str, username: str | None = None) -> Video:
    """The video's row; created on first use. Remembers who started the first analysis."""
    row = db.get(Video, video_id)
    if row is None:
        row = Video(video_id=video_id, filename=filename)
        db.add(row)
    if username and row.uploaded_by is None:
        row.uploaded_by = db.scalar(select(User.id).where(User.username == username))
    db.commit()
    return row


def save_analysis(db: Session, video_id: str, filename: str, result: dict, only_if_missing: bool = False) -> bool:
    """Store a finished live analysis: CrowdMetrics, Prediction and Alert rows (replaces an earlier run)."""
    video = ensure_video(db, video_id, filename)
    forecast = result.get("forecast")
    existing = db.get(BehaviourForecast, video_id)
    if forecast and forecast.get("rows") and not forecast.get("error"):
        if existing is None:
            db.add(BehaviourForecast(video_id=video_id, payload=json.dumps(forecast, allow_nan=False)))
        elif not only_if_missing:
            existing.payload = json.dumps(forecast, allow_nan=False)
    elif existing is not None and not only_if_missing:
        db.delete(existing)
    if only_if_missing and db.scalar(select(func.count(CrowdMetric.id)).where(CrowdMetric.video_id == video_id)):
        db.commit()
        return False
    for table in (CrowdMetric, Prediction, Alert, BehaviourEvent):
        db.execute(delete(table).where(table.video_id == video_id))
    steps, risk = result["steps"], result.get("risk")
    db.add_all(CrowdMetric(video_id=video_id, time_s=s["timeS"], people_count=s["count"], mean_speed=s.get("speed", 0.0))
               for s in steps)
    if risk:
        names = risk["levelNames"]
        db.add_all(Prediction(video_id=video_id, time_s=t, score_now=s[0], level_now=names[lv[0]])
                   for t, s, lv in zip(risk["timeS"], risk["score"], risk["level"]))
        db.add_all(Alert(video_id=video_id, time_s=a["time_s"], kind=a["kind"], level=names[a["level"]],
                         horizon_s=a["horizon_s"], message=a["message"]) for a in risk["alerts"])
    db.add_all(BehaviourEvent(video_id=video_id, indicator=e["indicator"], start_s=e["startS"], end_s=e["endS"])
               for e in (result.get("behaviour") or {}).get("events", []))
    video.duration_s = steps[-1]["timeS"] if steps else 0.0
    video.status = "analysed"
    db.commit()
    return True


def delete_video_rows(db: Session, video_id: str, filename: str) -> None:
    """Remove a video and everything stored about it (the caller commits). The activity log keeps its lines; they get
    the file name in place of the id, which would mean nothing once the video is gone."""
    for table in (CrowdMetric, Prediction, Alert, AlertResponse, PhoneMessage, BehaviourEvent, BehaviourForecast):
        db.execute(delete(table).where(table.video_id == video_id))
    db.execute(delete(Video).where(Video.video_id == video_id))
    db.execute(update(ActivityLog).where(ActivityLog.detail == video_id).values(detail=filename[:500]))


def clear_activity(db: Session, older_than_days: int, username: str) -> int:
    """Remove activity entries older than this many days (0 = all). The clearing itself is always recorded, so it is
    never possible to empty the log without a trace of who did it."""
    query = delete(ActivityLog)
    if older_than_days:
        query = query.where(ActivityLog.at < now() - timedelta(days=older_than_days))
    removed = db.execute(query).rowcount
    period = f"older than {older_than_days} days" if older_than_days else "everything"
    db.add(ActivityLog(username=username, action="clear-log", detail=f"{removed} entries removed ({period})"))
    db.commit()
    return removed


def list_videos(db: Session, limit: int = 50) -> list[dict]:
    """Newest first, with the numbers shown on the dashboard."""
    people = dict(db.execute(select(CrowdMetric.video_id, func.max(CrowdMetric.people_count)).group_by(CrowdMetric.video_id)).all())
    average = dict(db.execute(select(CrowdMetric.video_id, func.avg(CrowdMetric.people_count)).group_by(CrowdMetric.video_id)).all())
    alerts = dict(db.execute(select(Alert.video_id, func.count(Alert.id)).where(Alert.kind != "cleared").group_by(Alert.video_id)).all())
    levels: dict[str, set] = {}
    for video_id, level in db.execute(select(Prediction.video_id, Prediction.level_now).distinct()):
        levels.setdefault(video_id, set()).add(level)
    users = dict(db.execute(select(User.id, User.username)).all())
    out = []
    for v in db.scalars(select(Video).order_by(Video.uploaded_at.desc()).limit(limit)):
        seen = levels.get(v.video_id, set())
        out.append({"videoId": v.video_id, "filename": v.filename, "uploadedAt": v.uploaded_at.isoformat(),
                    "uploadedBy": users.get(v.uploaded_by), "durationS": v.duration_s, "status": v.status,
                    "maxPeople": people.get(v.video_id), "averagePeople": round(float(average[v.video_id]), 1) if v.video_id in average else None,
                    "highestLevel": next((n for n in ("Dangerous", "Warning", "Safe") if n in seen), None),
                    "alertCount": alerts.get(v.video_id, 0)})
    return out
