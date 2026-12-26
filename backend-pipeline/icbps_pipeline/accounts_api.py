"""Login, access control, alerts, activity log and settings (SDS: login, generate-alert, alerts, activity-log).

  POST /api/login                     username + password -> token
  GET  /api/me                        who am I
  GET  /api/alerts                    stored alerts (optionally one video)
  POST /api/generate-alert/{video_id} take the alerts of the risk result, apply the saved settings, store them
  GET  /api/activity-log              admin only
  GET/PUT /api/settings               read: any user; change: admin only
  GET/POST /api/users                 admin only

Access control is a middleware, so the existing endpoints (upload, analyse, predict, playback) are protected
without being edited: every /api request except health, login and the API docs needs a valid token. The page
image tag cannot send headers, so a token in the ?token= query is accepted too.
Successful actions (upload, analyse, predict, alerts, settings) are written to the activity log.
"""
from __future__ import annotations

import json
import re

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from icbps_pipeline import db as dbm
from icbps_pipeline.auth import check_password, hash_password, make_token, read_token
from icbps_pipeline.risk_api import RISK_NAME, risk_dir
from m10_alerts.alerts import AlertConfig, generate_alerts

PUBLIC = {"/api/health", "/api/login"}
ADMIN_ONLY = [("GET", re.compile(r"^/api/activity-log")), ("GET", re.compile(r"^/api/users")),
              ("POST", re.compile(r"^/api/users")), ("PUT", re.compile(r"^/api/settings"))]
# (method, path pattern, action name) recorded in the activity log when the request succeeds
LOGGED = [("POST", re.compile(r"^/api/upload-video$"), "upload-video"),
          ("POST", re.compile(r"^/api/live/([^/]+)/start$"), "analyze-video"),
          ("POST", re.compile(r"^/api/analyze-video/([^/]+)$"), "analyze-video"),
          ("POST", re.compile(r"^/api/predict-risk/([^/]+)$"), "predict-risk"),
          ("POST", re.compile(r"^/api/generate-alert/([^/]+)$"), "generate-alert"),
          ("PUT", re.compile(r"^/api/settings$"), "change-settings"),
          ("POST", re.compile(r"^/api/users$"), "create-user")]


class LoginBody(BaseModel):
    username: str
    password: str


class NewUser(BaseModel):
    username: str
    password: str
    role: str = "operator"
    fullName: str = ""


def install_access_control(app: FastAPI, session_factory, secret: str) -> None:
    """Add the token check and the activity logging to every /api request."""

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path, method = request.url.path, request.method
        if method == "OPTIONS" or not path.startswith("/api") or path in PUBLIC:
            return await call_next(request)
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else request.query_params.get("token", "")
        claims = read_token(secret, token) if token else None
        if claims is None:
            return JSONResponse({"detail": {"error": "not_logged_in", "message": "log in first"}}, status_code=401)
        if claims["role"] != "admin" and any(m == method and rx.match(path) for m, rx in ADMIN_ONLY):
            return JSONResponse({"detail": {"error": "admin_only", "message": "this needs an administrator"}}, status_code=403)
        request.state.user = claims
        response = await call_next(request)
        if response.status_code < 400:
            for m, rx, action in LOGGED:
                found = rx.match(path)
                if m == method and found:
                    detail = found.group(1) if found.groups() else ""
                    with session_factory() as db:
                        dbm.log_activity(db, claims["sub"], action, detail)
                    break
        return response


def create_accounts_router(settings: Settings, session_factory, secret: str) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["Accounts and alerts"])

    def get_db():
        with session_factory() as db:
            yield db

    @router.post("/login")
    def login(body: LoginBody, db: Session = Depends(get_db)) -> dict:
        user = db.scalar(select(dbm.User).where(dbm.User.username == body.username))
        if user is None or not user.active or not check_password(body.password, user.password_hash):
            dbm.log_activity(db, body.username[:50], "login", "wrong username or password", success=False)
            raise HTTPException(401, detail={"error": "bad_login", "message": "wrong username or password"})
        dbm.log_activity(db, user.username, "login")
        return {"token": make_token(secret, user.username, user.role),
                "user": {"username": user.username, "fullName": user.full_name, "role": user.role}}

    @router.get("/me")
    def me(request: Request) -> dict:
        return {"username": request.state.user["sub"], "role": request.state.user["role"]}

    @router.get("/settings")
    def read_settings(db: Session = Depends(get_db)) -> dict:
        return {"settings": dbm.get_settings(db), "defaults": dbm.DEFAULT_SETTINGS}

    @router.put("/settings")
    def change_settings(values: dict, db: Session = Depends(get_db)) -> dict:
        try:
            return {"settings": dbm.save_settings(db, values), "defaults": dbm.DEFAULT_SETTINGS}
        except ValueError as err:
            raise HTTPException(422, detail={"error": "bad_settings", "message": str(err)})

    @router.get("/activity-log")
    def activity_log(limit: int = 200, db: Session = Depends(get_db)) -> dict:
        rows = db.scalars(select(dbm.ActivityLog).order_by(dbm.ActivityLog.id.desc()).limit(min(max(limit, 1), 1000)))
        return {"entries": [{"id": r.id, "at": r.at.isoformat(), "username": r.username, "action": r.action,
                             "detail": r.detail, "success": r.success} for r in rows]}

    @router.get("/users")
    def users(db: Session = Depends(get_db)) -> dict:
        return {"users": [{"username": u.username, "fullName": u.full_name, "role": u.role, "active": u.active}
                          for u in db.scalars(select(dbm.User).order_by(dbm.User.id))]}

    @router.post("/users", status_code=201)
    def create_user(body: NewUser, db: Session = Depends(get_db)) -> dict:
        if body.role not in dbm.ROLES:
            raise HTTPException(422, detail={"error": "bad_role", "message": "role must be operator or admin"})
        if len(body.password) < 8 or not body.username.strip():
            raise HTTPException(422, detail={"error": "bad_user", "message": "username needed, password at least 8 characters"})
        if db.scalar(select(dbm.User).where(dbm.User.username == body.username)):
            raise HTTPException(409, detail={"error": "user_exists", "message": "that username is taken"})
        db.add(dbm.User(username=body.username.strip(), full_name=body.fullName, role=body.role,
                        password_hash=hash_password(body.password)))
        db.commit()
        return {"username": body.username.strip(), "role": body.role}

    @router.post("/generate-alert/{video_id}")
    def generate_alert(video_id: str, db: Session = Depends(get_db)) -> dict:
        try:
            video_path = find_video(video_id, settings)
        except VideoUnreadableError as err:
            raise HTTPException(404, detail={"error": "video_not_found", "message": str(err)})
        file = risk_dir(video_path) / RISK_NAME
        if not file.exists():
            raise HTTPException(409, detail={"error": "risk_missing", "message": "run POST /api/predict-risk/{video_id} first"})
        risk = json.loads(file.read_text(encoding="utf-8"))
        current = dbm.get_settings(db)
        config = AlertConfig(cooldown_s=current["cooldown_s"], min_predicted_level=int(current["min_predicted_level"]))
        alerts = generate_alerts(risk["timeS"], risk["level"], risk["horizonsS"], config)
        # The video row is created on first use; alerts of an earlier run are replaced, not duplicated.
        if db.get(dbm.Video, video_id) is None:
            db.add(dbm.Video(video_id=video_id, filename=video_path.name))
        for old in db.scalars(select(dbm.Alert).where(dbm.Alert.video_id == video_id)):
            db.delete(old)
        for a in alerts:
            db.add(dbm.Alert(video_id=video_id, time_s=a["time_s"], kind=a["kind"], level=risk["levelNames"][a["level"]],
                             horizon_s=a["horizon_s"], message=a["message"]))
        db.commit()
        return {"videoId": video_id, "alertCount": len(alerts), "settingsUsed": {
            "cooldown_s": config.cooldown_s, "min_predicted_level": config.min_predicted_level}}

    @router.get("/alerts")
    def list_alerts(video_id: str | None = None, db: Session = Depends(get_db)) -> dict:
        query = select(dbm.Alert).order_by(dbm.Alert.created_at.desc(), dbm.Alert.time_s)
        if video_id:
            query = query.where(dbm.Alert.video_id == video_id)
        return {"alerts": [{"id": a.id, "videoId": a.video_id, "timeS": a.time_s, "kind": a.kind, "level": a.level,
                            "horizonS": a.horizon_s, "message": a.message, "createdAt": a.created_at.isoformat()}
                           for a in db.scalars(query.limit(500))]}

    return router
