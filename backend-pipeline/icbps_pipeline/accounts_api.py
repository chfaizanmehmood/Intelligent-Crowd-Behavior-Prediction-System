"""Login, access control, alerts, activity log and settings (SDS: login, generate-alert, alerts, activity-log).

  POST /api/login                     username + password -> token
  POST /api/register                  ask for an operator account; an administrator must approve it
  GET/PUT /api/me                     my profile; change my name
  POST /api/me/password               change my password (needs the current one)
  PUT/DELETE /api/me/photo            my profile picture
  GET  /api/my-activity               my own entries of the activity log
  GET  /api/videos                    analysed videos with their main numbers
  GET  /api/overview                  totals for the dashboard
  GET  /api/alerts                    stored alerts (optionally one video)
  POST /api/generate-alert/{video_id} take the alerts of the risk result, apply the saved settings, store them
  GET  /api/activity-log              admin only
  DELETE /api/activity-log?older_than_days=30   admin only: clear old entries (0 = all); the clearing is recorded
  GET/PUT /api/settings               read: any user; change: admin only
  GET/POST /api/users                 admin only: list, create
  PATCH/DELETE /api/users/{username}  admin only: approve, enable or disable, change role, reset password, remove

Access control is a middleware, so the existing endpoints (upload, analyse, predict, playback) are protected
without being edited: every /api request except health, login, register and the API docs needs a valid token. The account is
looked up on every request, so a disabled or removed user is locked out at once, not when the token expires. The page
image tag cannot send headers, so a token in the ?token= query is accepted too.
Successful actions (upload, analyse, predict, alerts, settings) are written to the activity log.
"""
from __future__ import annotations

import json
import re

import cv2
import numpy as np

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.config import Settings
from app.services.video_storage import find_video
from app.services.video_validation import VideoUnreadableError
from icbps_pipeline import db as dbm
from icbps_pipeline.auth import check_password, hash_password, make_token, read_token
from icbps_pipeline.risk_api import RISK_NAME, risk_dir
from m10_alerts.alerts import AlertConfig, generate_alerts

PUBLIC = {"/api/health", "/api/login", "/api/register"}
# every /api/users call is for administrators, except reading a profile picture
ADMIN_ONLY = [("GET", re.compile(r"^/api/activity-log")), ("PUT", re.compile(r"^/api/settings")),
              ("GET", re.compile(r"^/api/users/?$")), ("POST", re.compile(r"^/api/users")),
              ("PUT", re.compile(r"^/api/users")), ("POST", re.compile(r"^/api/phone-alerts")), ("PATCH", re.compile(r"^/api/users")),
              ("DELETE", re.compile(r"^/api/(users|videos|activity-log|phone-alerts)"))]
USERNAME = re.compile(r"^[A-Za-z0-9._-]{3,30}$")
MAX_PHOTO_BYTES, PHOTO_SIDE = 5 * 1024 * 1024, 256
# (method, path pattern, action name) recorded in the activity log when the request succeeds
LOGGED = [("POST", re.compile(r"^/api/upload-video$"), "upload-video"),
          ("POST", re.compile(r"^/api/live/([^/]+)/start$"), "analyze-video"),
          ("POST", re.compile(r"^/api/analyze-video/([^/]+)$"), "analyze-video"),
          ("POST", re.compile(r"^/api/predict-risk/([^/]+)$"), "predict-risk"),
          ("POST", re.compile(r"^/api/generate-alert/([^/]+)$"), "generate-alert"),
          ("POST", re.compile(r"^/api/alerts/([^/]+)/respond$"), "answer-alert"),
          ("POST", re.compile(r"^/api/alerts/([^/]+)/phone$"), "phone-alert"),
          ("POST", re.compile(r"^/api/phone-alerts"), "phone-setup"),
          ("DELETE", re.compile(r"^/api/phone-alerts"), "phone-setup"),
          ("PUT", re.compile(r"^/api/videos/([^/]+)/details$"), "video-details"),
          ("PUT", re.compile(r"^/api/settings$"), "change-settings"),
          ("POST", re.compile(r"^/api/users$"), "create-user"),
          ("PATCH", re.compile(r"^/api/users/([^/]+)$"), "update-user"),
          ("DELETE", re.compile(r"^/api/users/([^/]+)$"), "remove-user"),
          ("PUT", re.compile(r"^/api/me$"), "update-profile"),
          ("PUT", re.compile(r"^/api/me/photo$"), "update-profile"),
          ("POST", re.compile(r"^/api/me/password$"), "change-password")]


class LoginBody(BaseModel):
    username: str
    password: str
    role: str | None = None      # the choice on the sign-in page (admin / operator), checked when given


class Registration(BaseModel):
    username: str
    password: str
    fullName: str


class Profile(BaseModel):
    fullName: str


class PasswordChange(BaseModel):
    current: str
    new: str


class UserChange(BaseModel):
    active: bool | None = None
    role: str | None = None
    password: str | None = None


class NewUser(BaseModel):
    username: str
    password: str
    role: str = "operator"
    fullName: str = ""


def fail(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": code, "message": message})


def check_new_password(password: str) -> None:
    if not 8 <= len(password.encode("utf-8")) <= 72:          # 72 bytes is the limit of bcrypt
        raise fail(422, "bad_password", "the password must have 8 to 72 characters")


def check_new_username(db: Session, username: str) -> str:
    username = username.strip()
    if not USERNAME.match(username):
        raise fail(422, "bad_username", "username: 3 to 30 letters, digits, dots, dashes or underscores")
    if db.scalar(select(dbm.User).where(func.lower(dbm.User.username) == username.lower())):
        raise fail(409, "user_exists", "that username is taken")
    return username


def square_photo(data: bytes) -> bytes:
    """Any picture -> a centred 256 x 256 JPEG. Re-encoding also drops location data hidden in phone photos."""
    if len(data) > MAX_PHOTO_BYTES:
        raise fail(413, "photo_too_large", "the picture must be smaller than 5 MB")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise fail(422, "bad_photo", "that file is not a readable picture (use JPG or PNG)")
    h, w = image.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    crop = cv2.resize(image[top:top + side, left:left + side], (PHOTO_SIDE, PHOTO_SIDE), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def profile_of(user: dbm.User) -> dict:
    return {"username": user.username, "fullName": user.full_name, "role": user.role, "active": user.active,
            "pending": bool(user.pending), "hasPhoto": user.photo is not None, "createdAt": user.created_at.isoformat()}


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
        with session_factory() as db:
            row = db.execute(select(dbm.User.role, dbm.User.active).where(dbm.User.username == claims["sub"])).first()
        if row is None or not row.active:
            return JSONResponse({"detail": {"error": "not_logged_in", "message": "this account is not active"}}, status_code=401)
        claims["role"] = row.role                                # the role stored now, not the one when the token was made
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

    def me_row(request: Request, db: Session) -> dbm.User:
        return db.scalar(select(dbm.User).where(dbm.User.username == request.state.user["sub"]))

    def user_or_404(db: Session, username: str) -> dbm.User:
        user = db.scalar(select(dbm.User).where(dbm.User.username == username))
        if user is None:
            raise fail(404, "user_not_found", "no such user")
        return user

    @router.post("/login")
    def login(body: LoginBody, db: Session = Depends(get_db)) -> dict:
        user = db.scalar(select(dbm.User).where(dbm.User.username == body.username))
        if user is None or not check_password(body.password, user.password_hash):
            dbm.log_activity(db, body.username[:50], "login", "wrong username or password", success=False)
            raise fail(401, "bad_login", "wrong username or password")
        if not user.active:                                       # only told to someone who knows the password
            reason = "waiting for approval by an administrator" if user.pending else "disabled by an administrator"
            dbm.log_activity(db, user.username, "login", f"account {reason}", success=False)
            raise fail(403, "account_pending" if user.pending else "account_disabled", f"this account is {reason}")
        if body.role is not None and body.role != user.role:
            dbm.log_activity(db, user.username, "login", f"tried to sign in as {body.role[:10]}", success=False)
            raise fail(403, "wrong_role", f"this is an {user.role} account; choose {user.role.title()} above")
        dbm.log_activity(db, user.username, "login")
        return {"token": make_token(secret, user.username, user.role), "user": profile_of(user)}

    @router.post("/register", status_code=201)
    def register(body: Registration, db: Session = Depends(get_db)) -> dict:
        """Always an OPERATOR account that cannot sign in until an administrator approves it."""
        username = check_new_username(db, body.username)
        check_new_password(body.password)
        if not body.fullName.strip():
            raise fail(422, "bad_name", "please enter your name")
        db.add(dbm.User(username=username, full_name=body.fullName.strip()[:100], role="operator", active=False,
                        pending=True, password_hash=hash_password(body.password)))
        db.commit()
        dbm.log_activity(db, username, "register", "waiting for approval")
        return {"username": username, "pending": True}

    @router.get("/me")
    def me(request: Request, db: Session = Depends(get_db)) -> dict:
        return profile_of(me_row(request, db))

    @router.put("/me")
    def change_profile(body: Profile, request: Request, db: Session = Depends(get_db)) -> dict:
        if not body.fullName.strip():
            raise fail(422, "bad_name", "please enter your name")
        user = me_row(request, db)
        user.full_name = body.fullName.strip()[:100]
        db.commit()
        return profile_of(user)

    @router.post("/me/password")
    def change_password(body: PasswordChange, request: Request, db: Session = Depends(get_db)) -> dict:
        user = me_row(request, db)
        if not check_password(body.current, user.password_hash):
            raise fail(403, "wrong_password", "the current password is not correct")
        check_new_password(body.new)
        user.password_hash = hash_password(body.new)
        db.commit()
        return {"changed": True}

    @router.put("/me/photo")
    def change_photo(file: UploadFile, request: Request, db: Session = Depends(get_db)) -> dict:
        user = me_row(request, db)
        user.photo = square_photo(file.file.read(MAX_PHOTO_BYTES + 1))
        db.commit()
        return profile_of(user)

    @router.delete("/me/photo")
    def remove_photo(request: Request, db: Session = Depends(get_db)) -> dict:
        user = me_row(request, db)
        user.photo = None
        db.commit()
        return profile_of(user)

    @router.get("/users/{username}/photo")
    def photo(username: str, db: Session = Depends(get_db)) -> Response:
        user = user_or_404(db, username)
        if user.photo is None:
            raise fail(404, "no_photo", "no profile picture")
        return Response(user.photo, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @router.get("/videos")
    def videos(limit: int = 50, db: Session = Depends(get_db)) -> dict:
        return {"videos": dbm.list_videos(db, min(max(limit, 1), 200))}

    @router.get("/overview")
    def overview(request: Request, db: Session = Depends(get_db)) -> dict:
        count = lambda query: int(db.scalar(query) or 0)
        out = {"videos": count(select(func.count(dbm.Video.video_id)).where(dbm.Video.status == "analysed")),
               "alerts": count(select(func.count(dbm.Alert.id)).where(dbm.Alert.kind != "cleared")),
               "videosWithDanger": count(select(func.count(func.distinct(dbm.Prediction.video_id))).where(dbm.Prediction.level_now == "Dangerous")),
               "analysedSeconds": float(db.scalar(select(func.sum(dbm.Video.duration_s))) or 0)}
        if request.state.user["role"] == "admin":
            out["pendingUsers"] = count(select(func.count(dbm.User.id)).where(dbm.User.pending.is_(True)))
        return out

    @router.get("/settings")
    def read_settings(db: Session = Depends(get_db)) -> dict:
        return {"settings": dbm.get_settings(db), "defaults": dbm.DEFAULT_SETTINGS}

    @router.put("/settings")
    def change_settings(values: dict, db: Session = Depends(get_db)) -> dict:
        try:
            return {"settings": dbm.save_settings(db, values), "defaults": dbm.DEFAULT_SETTINGS}
        except ValueError as err:
            raise HTTPException(422, detail={"error": "bad_settings", "message": str(err)})

    def entries(db: Session, limit: int, username: str | None = None) -> list[dict]:
        query = select(dbm.ActivityLog).order_by(dbm.ActivityLog.id.desc()).limit(min(max(limit, 1), 1000))
        if username:
            query = query.where(dbm.ActivityLog.username == username)
        rows = list(db.scalars(query))
        names = dict(db.execute(select(dbm.Video.video_id, dbm.Video.filename)
                                .where(dbm.Video.video_id.in_({r.detail for r in rows}))).all())
        return [{"id": r.id, "at": r.at.isoformat(), "username": r.username, "action": r.action,
                 "detail": names.get(r.detail, r.detail), "success": r.success} for r in rows]   # file name, not the id

    @router.get("/activity-log")
    def activity_log(limit: int = 200, username: str | None = None, db: Session = Depends(get_db)) -> dict:
        return {"entries": entries(db, limit, username)}

    @router.delete("/activity-log")
    def clear_activity_log(request: Request, older_than_days: int, db: Session = Depends(get_db)) -> dict:
        if not 0 <= older_than_days <= 3650:
            raise fail(422, "bad_period", "older_than_days must be 0 to 3650")
        return {"removed": dbm.clear_activity(db, older_than_days, request.state.user["sub"])}

    @router.get("/my-activity")
    def my_activity(request: Request, limit: int = 20, db: Session = Depends(get_db)) -> dict:
        return {"entries": entries(db, limit, request.state.user["sub"])}

    @router.get("/users")
    def users(db: Session = Depends(get_db)) -> dict:
        ok = dbm.ActivityLog.success.is_(True)
        last = dict(db.execute(select(dbm.ActivityLog.username, func.max(dbm.ActivityLog.at))
                               .where(dbm.ActivityLog.action == "login", ok).group_by(dbm.ActivityLog.username)).all())
        actions = dict(db.execute(select(dbm.ActivityLog.username, func.count(dbm.ActivityLog.id)).where(ok)
                                  .group_by(dbm.ActivityLog.username)).all())
        videos_by = dict(db.execute(select(dbm.Video.uploaded_by, func.count(dbm.Video.video_id)).group_by(dbm.Video.uploaded_by)).all())
        return {"users": [{**profile_of(u), "lastSignIn": last[u.username].isoformat() if u.username in last else None,
                           "actionCount": actions.get(u.username, 0), "videoCount": videos_by.get(u.id, 0)}
                          for u in db.scalars(select(dbm.User).order_by(dbm.User.id))]}

    @router.post("/users", status_code=201)
    def create_user(body: NewUser, db: Session = Depends(get_db)) -> dict:
        if body.role not in dbm.ROLES:
            raise fail(422, "bad_role", "role must be operator or admin")
        username = check_new_username(db, body.username)
        check_new_password(body.password)
        user = dbm.User(username=username, full_name=body.fullName.strip()[:100], role=body.role,
                        password_hash=hash_password(body.password))
        db.add(user)
        db.commit()
        return profile_of(user)

    @router.patch("/users/{username}")
    def change_user(username: str, body: UserChange, request: Request, db: Session = Depends(get_db)) -> dict:
        user = user_or_404(db, username)
        if user.username == request.state.user["sub"]:            # so there is always at least one administrator
            raise fail(409, "own_account", "you cannot change your own access here; use your profile")
        if body.role is not None:
            if body.role not in dbm.ROLES:
                raise fail(422, "bad_role", "role must be operator or admin")
            user.role = body.role
        if body.password is not None:
            check_new_password(body.password)
            user.password_hash = hash_password(body.password)
        if body.active is not None:
            user.active = body.active
            user.pending = False                                  # approving or rejecting both end the waiting
        db.commit()
        return profile_of(user)

    @router.delete("/users/{username}")
    def remove_user(username: str, request: Request, db: Session = Depends(get_db)) -> dict:
        """Removes the account. The videos stay (without an uploader) and so do the activity log entries."""
        user = user_or_404(db, username)
        if user.username == request.state.user["sub"]:
            raise fail(409, "own_account", "you cannot remove your own account")
        db.execute(update(dbm.Video).where(dbm.Video.uploaded_by == user.id).values(uploaded_by=None))
        db.delete(user)
        db.commit()
        return {"removed": username}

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
