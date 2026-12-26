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
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select)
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
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Video(Base):
    __tablename__ = "videos"
    video_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(20), default="uploaded")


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


def make_session_factory(url: str) -> sessionmaker:
    engine = create_engine(url, future=True, pool_pre_ping=True)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def get_settings(db: Session) -> dict:
    stored = {row.key: json.loads(row.value) for row in db.scalars(select(Setting))}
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
