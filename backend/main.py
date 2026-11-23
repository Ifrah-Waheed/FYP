import logging
import re
import time
from base64 import b64decode
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from .auth import Account, Admin, Db, Member, issue, password_hash, token_hash, valid_password
from .config import (CNN_CHECKPOINT, CNN_MIN_SCORE, DINO_CHECKPOINT, DINO_MIN_SCORE, COOKIE, DATA, DEMO, DEV_RESET, FRONTEND_ORIGIN, MAX_BYTES,
                     MAX_PIXELS, MIN_EDGE, ROOT, SECURE_COOKIE, SESSION_SECONDS)
from .db import Feedback, Screening, Setting, Token, User, initialize
from .reports import create_pdf
from .screening import GUIDANCE, InferenceService, InvalidImage, UnavailableInference, decode, prediction, quality_check, sample_prediction

logger = logging.getLogger(__name__)
IMAGES = DATA / "images"
inference: InferenceService = UnavailableInference()
dino_inference: InferenceService | None = None
MISSING_QUALITY = {"status": "not_checked", "issues": [], "method": "Image quality check pending.", "width": None, "height": None}
LIMITATIONS = "University screening prototype. Quality checks are heuristic. Grade 0 only refers to diabetic retinopathy."


@asynccontextmanager
async def lifespan(_):
    global inference, dino_inference
    initialize()
    IMAGES.mkdir(parents=True, exist_ok=True)
    if CNN_CHECKPOINT:
        from .cnn import CNNInference
        inference = CNNInference(Path(CNN_CHECKPOINT), CNN_MIN_SCORE)
    try:
        if DINO_CHECKPOINT:
            try:
                from .dinov2 import DinoInference
                dino_inference = DinoInference(Path(DINO_CHECKPOINT), DINO_MIN_SCORE)
            except Exception as exc:
                logger.warning("DINOv2 startup failed (%s); CNN remains available.", type(exc).__name__)
        yield
    finally:
        inference = UnavailableInference()
        dino_inference = None


app = FastAPI(title="RetinaCare", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    errors = [{"loc": error["loc"], "msg": error["msg"]} for error in exc.errors()]
    return JSONResponse({"detail": errors}, status_code=422)


@app.middleware("http")
async def protect_api(request: Request, call_next):
    request_origin = request.headers.get("origin")
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            request_origin is not None and request_origin != FRONTEND_ORIGIN
        ):
            return JSONResponse({"detail": "Cross-site writes are blocked."}, status_code=403)
    length = request.headers.get("content-length")
    if request.url.path == "/api/screenings" and request.method == "POST":
        if length is None or not length.isdecimal():
            return JSONResponse({"detail": "A request length is required."}, status_code=411)
        if int(length) > MAX_BYTES + 65_536:
            return JSONResponse({"detail": "The uploaded image is too large."}, status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


class Email(BaseModel):
    email: str = Field(max_length=254)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, email):
        email = email.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            raise ValueError("Enter a valid email address.")
        return email


class Credentials(Email):
    password: str = Field(min_length=12, max_length=128)


class Profile(BaseModel):
    name: str = Field(min_length=1, max_length=80)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, name):
        if name is None:
            return None
        name = name.strip()
        if not name or any(ord(char) < 32 for char in name):
            raise ValueError("Enter a valid display name.")
        return name


class Registration(Credentials, Profile):
    pass


class Reset(BaseModel):
    token: str = Field(min_length=20, max_length=128)
    password: str = Field(min_length=12, max_length=128)


class AccountEdit(Profile):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    active: bool
    role: Literal["user", "admin"] | None = None


class FeedbackInput(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class SystemSettings(BaseModel):
    uploads_enabled: bool


def public_account(user):
    return {"id": user.id, "name": user.name, "email": user.email, "role": user.role,
            "active": user.active, "created_at": user.created_at}


def set_session(db, user, response):
    token = issue(db, user, "session", SESSION_SECONDS)
    db.commit()
    response.set_cookie(COOKIE, token, httponly=True, secure=SECURE_COOKIE, samesite="strict",
                        max_age=SESSION_SECONDS, path="/api")


@app.post("/api/auth/register", status_code=201)
def register(body: Registration, response: Response, db: Db):
    user = User(email=body.email, name=body.name, password=password_hash(body.password))
    try:
        db.add(user)
        db.flush()
        set_session(db, user, response)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "This email is already registered.") from exc
    return public_account(user)


@app.post("/api/auth/login")
def login(body: Credentials, response: Response, request: Request, db: Db):
    user = db.scalar(select(User).where(User.email == body.email))
    encoded = user.password if user else "0" * 32 + ":" + "0" * 64
    if not valid_password(body.password, encoded) or not user or not user.active:
        raise HTTPException(401, "The email or password is incorrect, or the account is inactive.")
    raw = request.cookies.get(COOKIE)
    if raw:
        db.execute(delete(Token).where(Token.digest == token_hash(raw), Token.kind == "session"))
    set_session(db, user, response)
    return public_account(user)


@app.post("/api/auth/logout", status_code=204)
def logout(response: Response, request: Request, db: Db):
    raw = request.cookies.get(COOKIE)
    if raw:
        db.execute(delete(Token).where(Token.digest == token_hash(raw), Token.kind == "session"))
        db.commit()
    response.delete_cookie(COOKIE, path="/api")


@app.post("/api/auth/forgot")
def forgot(body: Email, db: Db):
    if not DEV_RESET:
        return {"message": "Password reset delivery is unavailable on this server."}
    user = db.scalar(select(User).where(User.email == body.email, User.role == "user", User.active.is_(True)))
    if not user:
        return {"message": "No development reset link is available for this account."}
    db.execute(delete(Token).where(Token.user_id == user.id, Token.kind == "reset"))
    raw = issue(db, user, "reset", 900)
    db.commit()
    return {"message": "Development-only reset link. No email was sent.", "token": raw}


@app.post("/api/auth/reset", status_code=204)
def reset(body: Reset, db: Db):
    digest = token_hash(body.token)
    token = db.get(Token, digest)
    if not DEV_RESET or not token or token.kind != "reset" or token.expires <= time.time():
        raise HTTPException(400, "The reset link is invalid or expired.")
    user = db.get(User, token.user_id)
    if not user or not user.active or user.role != "user":
        raise HTTPException(400, "The reset link is invalid or expired.")
    hashed = password_hash(body.password)
    consumed = db.execute(delete(Token).where(Token.digest == digest, Token.expires > int(time.time())))
    if consumed.rowcount != 1:
        db.rollback()
        raise HTTPException(400, "The reset link is invalid or expired.")
    user.password = hashed
    db.execute(delete(Token).where(Token.user_id == user.id))
    db.commit()


@app.get("/api/me")
def me(user: Account):
    return public_account(user)


@app.patch("/api/me")
def update_profile(body: Profile, user: Account, db: Db):
    user.name = body.name
    db.commit()
    return public_account(user)


def uploads_enabled(db):
    setting = db.get(Setting, "uploads")
    return setting.value["enabled"] if setting else True


@app.get("/api/config")
def configuration(db: Db):
    return {"demo": DEMO, "dev_reset": DEV_RESET, "uploads_enabled": uploads_enabled(db),
            "max_bytes": MAX_BYTES, "min_edge": MIN_EDGE, "max_pixels": MAX_PIXELS}


def serialize(run):
    public_prediction = {key: value for key, value in run.prediction.items() if key != "_gradcam"}
    if run.prediction.get("_gradcam"):
        base = f"/api/screenings/{run.id}/gradcam/"
        public_prediction["heatmap"] = {"image_url": base + "heatmap", "overlay_url": base + "overlay"}
    return {
        "id": run.id, "created_at": run.created_at, "eye": run.eye,
        "image_url": f"/api/screenings/{run.id}/image" if run.image_name or run.demo else None,
        "demo": run.demo, "processing_status": run.processing_status,
        "quality": run.quality, "prediction": public_prediction, "error": run.error,
        "limitations": ("This fixed sample is unrelated to uploaded images. " if run.demo else "") + LIMITATIONS,
        "guidance": GUIDANCE,
    }


def owned(db, user, screening_id):
    run = db.scalar(select(Screening).where(Screening.id == screening_id, Screening.user_id == user.id))
    if not run:
        raise HTTPException(404, "Screening record not found.")
    return run


def process(run, image, db):
    try:
        run.quality = quality_check(image)
        if run.quality["status"] == "unsuitable":
            run.processing_status = "rejected"
            run.prediction = prediction("not_assessed", "Image quality was unsuitable. No disease assessment was performed.")
        else:
            run.prediction = inference.run(image)
            state = run.prediction["dr"]["state"]
            run.processing_status = {"unavailable": "model_unavailable", "uncertain": "uncertain"}.get(state, "completed")
        run.error = None
    except Exception as exc:
        logger.warning("Screening processing failed (%s)", type(exc).__name__)
        run.processing_status = "failed"
        run.prediction = prediction("not_assessed", "Processing failed. You can retry this image.")
        run.error = "Processing failed. Please retry."
    if dino_inference and run.quality["status"] in {"suitable", "needs_attention"}:
        try:
            dino = dino_inference.run(image)
        except Exception as exc:
            logger.warning("DINOv2 inference failed (%s)", type(exc).__name__)
            dino = prediction("failed", "DINOv2 processing failed.")
        run.prediction = {**run.prediction, "dinov2": dino}
    db.commit()


def create_screening(db, user, raw, eye):
    if not uploads_enabled(db):
        raise HTTPException(503, "Image uploads are temporarily paused.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "The uploaded image is too large.")
    try:
        image, media = decode(raw)
    except InvalidImage as exc:
        raise HTTPException(422, str(exc)) from exc
    identifier = uuid4().hex
    filename = identifier + "." + media.split("/")[-1]
    destination = IMAGES / filename
    run = Screening(id=identifier, user_id=user.id, eye=eye, image_name=filename, media_type=media,
                    processing_status="processing", quality=MISSING_QUALITY,
                    prediction=prediction("not_assessed", "Awaiting processing."))
    try:
        destination.write_bytes(raw)
        db.add(run)
        process(run, image, db)
    except Exception:
        db.rollback()
        destination.unlink(missing_ok=True)
        raise
    return serialize(run)


@app.post("/api/screenings", status_code=201)
async def upload(user: Member, db: Db, file: Annotated[UploadFile, File()],
                 eye: Annotated[Literal["left", "right"], Form()], consent: Annotated[bool, Form()]):
    if not consent:
        raise HTTPException(422, "Permission to process this image is required.")
    raw = await file.read(MAX_BYTES + 1)
    await file.close()
    return await run_in_threadpool(create_screening, db, user, raw, eye)


@app.post("/api/screenings/demo", status_code=201)
def demo_case(user: Member, db: Db):
    if not DEMO:
        raise HTTPException(404, "Demo mode is disabled.")
    identifier = f"demo-{user.id}-01"
    run = db.get(Screening, identifier)
    if not run:
        run = Screening(id=identifier, user_id=user.id, eye="right", demo=True, processing_status="completed",
                        quality={"status": "suitable", "issues": [], "method": "Fixed sample quality outcome.",
                                 "width": None, "height": None}, prediction=sample_prediction())
        db.add(run)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            run = owned(db, user, identifier)
    return serialize(run)


@app.get("/api/screenings")
def screening_history(user: Member, db: Db):
    return [serialize(run) for run in db.scalars(
        select(Screening).where(Screening.user_id == user.id).order_by(Screening.created_at.desc(), Screening.id.desc())
    )]


@app.get("/api/screenings/{screening_id}")
def screening_detail(screening_id: str, user: Member, db: Db):
    return serialize(owned(db, user, screening_id))


@app.post("/api/screenings/{screening_id}/retry")
def retry(screening_id: str, user: Member, db: Db):
    run = owned(db, user, screening_id)
    if run.processing_status != "failed" or not run.image_name:
        raise HTTPException(409, "Only failed image processing can be retried.")
    try:
        image, _ = decode((IMAGES / run.image_name).read_bytes())
    except (OSError, InvalidImage) as exc:
        raise HTTPException(409, "The original image is unavailable. Upload the image again.") from exc
    process(run, image, db)
    return serialize(run)


@app.get("/api/screenings/{screening_id}/image")
def original_image(screening_id: str, user: Member, db: Db):
    run = owned(db, user, screening_id)
    path = ROOT / "public" / "fundus.png" if run.demo else IMAGES / (run.image_name or "")
    if not path.is_file():
        raise HTTPException(404, "Image not available.")
    return FileResponse(path, media_type="image/png" if run.demo else run.media_type)


@app.get("/api/screenings/{screening_id}/gradcam/{kind}")
def screening_gradcam(screening_id: str, kind: Literal["heatmap", "overlay"], user: Member, db: Db):
    run = owned(db, user, screening_id)
    artifact = run.prediction.get("_gradcam", {}).get(kind)
    if not artifact:
        raise HTTPException(404, "Explanation unavailable.")
    return Response(b64decode(artifact), media_type="image/png")


@app.get("/api/screenings/{screening_id}/report")
def pdf_report(screening_id: str, user: Member, db: Db, model: Literal["cnn", "dinov2"] = "cnn"):
    run = owned(db, user, screening_id)
    heatmap = run.prediction.get("_gradcam", {}).get("heatmap")
    result = serialize(run)
    if model == "dinov2":
        if not run.prediction.get("dinov2"):
            raise HTTPException(404, "DINOv2 result unavailable for this screening.")
        result["prediction"] = run.prediction["dinov2"]
        state = result["prediction"]["dr"]["state"]
        result["processing_status"] = {"assessed": "completed", "unavailable": "model_unavailable"}.get(state, state)
        heatmap = None
    model_label = {"cnn": "CNN", "dinov2": "DINOv2 ViT-S/14 + linear classifier"}[model] if not run.demo else None
    filename_suffix = "-dinov2" if model == "dinov2" else ""
    return Response(create_pdf(result, b64decode(heatmap) if heatmap else None, model_label), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="retinacare-{screening_id}{filename_suffix}.pdf"'})


@app.post("/api/feedback", status_code=201)
def submit_feedback(body: FeedbackInput, user: Member, db: Db):
    message = body.message.strip()
    if not message:
        raise HTTPException(422, "Enter a feedback message.")
    db.add(Feedback(user_id=user.id, message=message))
    db.commit()
    return {"message": "Feedback submitted."}


@app.get("/api/admin/users")
def list_users(_: Admin, db: Db):
    return [public_account(user) for user in db.scalars(select(User).order_by(User.id.desc()))]


@app.patch("/api/admin/users/{user_id}")
def account_status(user_id: int, body: AccountEdit, admin: Admin, db: Db):
    editor_id = admin.id
    if user_id == editor_id:
        raise HTTPException(403, "You cannot change your own account from this panel.")
    # Serialize role changes and recheck the editor after taking the SQLite write lock.
    db.rollback()
    db.execute(text("BEGIN IMMEDIATE"))
    editor = db.get(User, editor_id)
    if not editor or not editor.active or editor.role != "admin":
        raise HTTPException(403, "Administrator access is required.")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "Account not found.")
    role = body.role or user.role
    revoke = user.role != role or user.active != body.active
    user.name, user.active, user.role = body.name or user.name, body.active, role
    if revoke:
        db.execute(delete(Token).where(Token.user_id == user_id))
    db.commit()
    return public_account(user)


@app.get("/api/admin/users/{user_id}")
def admin_user(user_id: int, _: Admin, db: Db):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "Account not found.")
    return public_account(user)


def operation(run):
    return {"id": run.id, "created_at": run.created_at, "processing_status": run.processing_status,
            "quality_status": run.quality["status"], "demo": run.demo, "error": run.error}


@app.get("/api/admin/screenings")
def admin_screenings(_: Admin, db: Db):
    return [operation(run) for run in db.scalars(select(Screening).order_by(Screening.created_at.desc()))]


@app.get("/api/admin/screenings/{screening_id}")
def admin_screening(screening_id: str, _: Admin, db: Db):
    run = db.get(Screening, screening_id)
    if not run:
        raise HTTPException(404, "Screening record not found.")
    return operation(run)


@app.get("/api/admin/feedback")
def list_feedback(_: Admin, db: Db):
    return [{"id": row.id, "message": row.message, "reviewed": row.reviewed, "created_at": row.created_at}
            for row in db.scalars(select(Feedback).order_by(Feedback.id.desc()))]


@app.patch("/api/admin/feedback/{feedback_id}", status_code=204)
def review_feedback(feedback_id: int, _: Admin, db: Db):
    row = db.get(Feedback, feedback_id)
    if not row:
        raise HTTPException(404, "Feedback not found.")
    row.reviewed = True
    db.commit()


@app.get("/api/admin/models")
def model_comparison(_: Admin):
    return [{"name": name, "task": "DR grading", "dataset": None, "split": None, "sensitivity": None,
             "specificity": None, "auc": None, "kappa": None, "inference_ms": None, "status": "Not evaluated"}
            for name in ("ResNet", "EfficientNet")]


@app.put("/api/admin/settings")
def update_settings(body: SystemSettings, _: Admin, db: Db):
    db.merge(Setting(key="uploads", value={"enabled": body.uploads_enabled}))
    db.commit()
    return configuration(db)
