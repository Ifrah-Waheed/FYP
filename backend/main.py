import logging
import re
import time
from base64 import b64decode, b64encode
from io import BytesIO
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from .auth import Account, Admin, Db, Member, is_technical_admin, issue, password_hash, token_hash, valid_password
from .config import (ADMIN_EMAIL, CNN_CHECKPOINT, CNN_MIN_SCORE, DINO_CHECKPOINT, DINO_MIN_SCORE, COOKIE, DATA, DEMO, DEV_RESET, FRONTEND_ORIGIN, MAX_BYTES,
                     LOW_RESOLUTION_WARN_SIDE_PX, MAX_PIXELS, MIN_IMAGE_SIDE_PX, ROOT, SECURE_COOKIE, SESSION_SECONDS)
from .db import AuditEvent, Feedback, Screening, Setting, Token, User, initialize
from .evaluation import recorded_evaluation
from .reports import create_pdf
from .screening import GUIDANCE, InferenceService, InvalidImage, UnavailableInference, decode, prediction, sample_prediction
from .image_quality import file_failure
from .enhancement import assess_with_enhancement
from .config import EFFICIENTNET_CHECKPOINT, EFFICIENTNET_MIN_SCORE
from .config import REPAIR_PREVIEW_EDGE, REPAIR_PREVIEW_JPEG_QUALITY, USE_ENHANCED_FOR_INFERENCE

logger = logging.getLogger(__name__)
IMAGES = DATA / "images"
inference: InferenceService = UnavailableInference()
dino_inference: InferenceService | None = None
efficientnet_inference: InferenceService | None = None
ReportModel = Literal["cnn", "dinov2", "efficientnet_b1"]
MODEL_NAMES = {"cnn": "CNN", "dinov2": "DINOv2 ViT-S/14 + linear classifier", "efficientnet_b1": "EfficientNet-B1"}
MISSING_QUALITY = {"status": "not_checked", "issues": [], "method": "Image quality check pending.", "width": None, "height": None}
LIMITATIONS = "University screening prototype. Quality checks are heuristic. Grade 0 only refers to diabetic retinopathy."


@asynccontextmanager
async def lifespan(_):
    global inference, dino_inference, efficientnet_inference
    initialize()
    IMAGES.mkdir(parents=True, exist_ok=True)
    if CNN_CHECKPOINT:
        from .cnn import CNNInference
        inference = CNNInference(Path(CNN_CHECKPOINT), CNN_MIN_SCORE)
    try:
        if EFFICIENTNET_CHECKPOINT:
            try:
                from .efficientnet import EfficientNetInference
                efficientnet_inference = EfficientNetInference(Path(EFFICIENTNET_CHECKPOINT), EFFICIENTNET_MIN_SCORE)
            except Exception as exc:
                logger.warning("EfficientNet-B1 startup failed (%s).", type(exc).__name__)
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
        efficientnet_inference = None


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
    if request.url.path in {"/api/screenings", "/api/screenings/quality"} and request.method == "POST":
        if length is None or not length.isdecimal():
            return JSONResponse({"detail": "A request length is required."}, status_code=411)
        if int(length) > MAX_BYTES + 65_536:
            if request.url.path.endswith("/quality"):
                return JSONResponse(file_failure("The uploaded image is too large."),
                                    headers={"Cache-Control": "no-store"})
            detail = "The uploaded image is too large."
            return JSONResponse({"detail": detail, "quality": file_failure(detail)}, status_code=413,
                                headers={"Cache-Control": "no-store"})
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


class Login(Credentials):
    role: Literal["user", "admin"] | None = None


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
    if body.email == ADMIN_EMAIL:
        raise HTTPException(409, "This email is already registered.")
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
def login(body: Login, response: Response, request: Request, db: Db):
    user = db.scalar(select(User).where(User.email == body.email))
    encoded = user.password if user else "0" * 32 + ":" + "0" * 64
    if (not valid_password(body.password, encoded) or not user or not user.active
            or (body.role is not None and user.role != body.role)
            or (user.role == "admin" and not is_technical_admin(user))):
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
            "max_bytes": MAX_BYTES, "min_edge": MIN_IMAGE_SIDE_PX,
            "low_resolution_warn_edge": LOW_RESOLUTION_WARN_SIDE_PX, "max_pixels": MAX_PIXELS}


def serialize(run, route="/api/screenings"):
    base = f"{route}/{run.id}/gradcam/"
    public_prediction = public_model_prediction(run.prediction, base)
    for model in ("dinov2", "efficientnet_b1"):
        if run.prediction.get(model):
            public_prediction[model] = public_model_prediction(run.prediction[model], base, f"?model={model}")
    quality = {key: value for key, value in run.quality.items() if key != "_enhanced_jpeg"}
    if run.quality.get("_enhanced_jpeg"):
        quality["enhanced_image_url"] = f"{route}/{run.id}/enhanced-image"
    return {
        "id": run.id, "created_at": run.created_at, "eye": run.eye,
        "image_url": f"{route}/{run.id}/image" if run.image_name or run.demo else None,
        "demo": run.demo, "processing_status": run.processing_status,
        "quality": quality, "prediction": public_prediction, "error": run.error,
        "limitations": ("This fixed sample is unrelated to uploaded images. " if run.demo else "") + LIMITATIONS,
        "guidance": GUIDANCE,
    }


def public_model_prediction(result, base, suffix=""):
    public = {key: value for key, value in result.items() if key != "_gradcam"}
    if result.get("_gradcam"):
        public["heatmap"] = {"image_url": base + "heatmap" + suffix, "overlay_url": base + "overlay" + suffix}
    return public


def owned(db, user, screening_id):
    run = db.scalar(select(Screening).where(Screening.id == screening_id, Screening.user_id == user.id))
    if not run:
        raise HTTPException(404, "Screening record not found.")
    return run


def enhanced_jpeg(image):
    """Encode a bounded comparison preview from the enhancement attempt."""
    preview = image.copy()
    preview.thumbnail((REPAIR_PREVIEW_EDGE, REPAIR_PREVIEW_EDGE), Image.Resampling.BICUBIC)
    stream = BytesIO()
    preview.save(stream, format="JPEG", quality=REPAIR_PREVIEW_JPEG_QUALITY)
    return b64encode(stream.getvalue()).decode("ascii")


def process(run, image, db):
    started = perf_counter()
    quality = None
    model_image = image
    try:
        decision = assess_with_enhancement(image)
        quality = run.quality = decision.report
        if decision.enhanced is not None:
            quality["_enhanced_jpeg"] = enhanced_jpeg(decision.enhanced)
        if run.quality["status"] == "unsuitable":
            run.processing_status = "rejected"
            run.prediction = prediction("not_assessed", run.quality["issues"][0] + " No disease assessment was performed.")
        else:
            if USE_ENHANCED_FOR_INFERENCE and decision.enhanced is not None:
                model_image = decision.enhanced
            quality["inference_input"] = "enhanced" if model_image is not image else "original"
            run.prediction = inference.run(model_image)
            if isinstance(getattr(inference, "version", None), str):
                run.prediction["model_version"] = inference.version
            state = run.prediction["dr"]["state"]
            run.processing_status = {"unavailable": "model_unavailable", "uncertain": "uncertain"}.get(state, "completed")
        run.error = None
    except Exception as exc:
        logger.warning("Screening processing failed (%s)", type(exc).__name__)
        run.processing_status = "failed"
        run.prediction = prediction("not_assessed", "Processing failed. You can retry this image.")
        run.error = "Processing failed. Please retry."
    if quality and quality.get("inference_input"):
        for key, service in (("dinov2", dino_inference), ("efficientnet_b1", efficientnet_inference)):
            if service is None:
                continue
            try:
                result = service.run(model_image)
            except Exception as exc:
                logger.warning("%s inference failed (%s)", MODEL_NAMES[key], type(exc).__name__)
                result = prediction("failed", f"{MODEL_NAMES[key]} processing failed.")
            if isinstance(getattr(service, "version", None), str):
                result["model_version"] = service.version
            run.prediction = {**run.prediction, key: result}
    if quality:
        quality["processing_duration_ms"] = round((perf_counter() - started) * 1000, 1)
    db.commit()


def decode_upload(db, raw):
    if not uploads_enabled(db):
        raise HTTPException(503, "Image uploads are temporarily paused.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "The uploaded image is too large.")
    return decode(raw)


def create_screening(db, user, raw, eye):
    try:
        image, media = decode_upload(db, raw)
    except InvalidImage as exc:
        return JSONResponse({"detail": str(exc), "quality": file_failure(str(exc), exc.size)}, status_code=422)
    except HTTPException as exc:
        if exc.status_code not in {413, 422}:
            raise
        return JSONResponse({"detail": exc.detail, "quality": file_failure(exc.detail)}, status_code=exc.status_code)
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


def preview_quality(db, raw):
    try:
        image, _ = decode_upload(db, raw)
    except InvalidImage as exc:
        return file_failure(str(exc), exc.size)
    except HTTPException as exc:
        if exc.status_code not in {413, 422}:
            raise
        return file_failure(exc.detail)
    try:
        decision = assess_with_enhancement(image)
        if decision.enhanced is not None:
            decision.report["enhanced_image_url"] = "data:image/jpeg;base64," + enhanced_jpeg(decision.enhanced)
        return decision.report
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        logger.exception("Could not measure fundus image quality.")
        raise HTTPException(500, "The server could not measure this image's quality. Retry the check.") from exc


@app.post("/api/screenings/quality")
async def quality_preview(_: Member, db: Db, file: Annotated[UploadFile, File()]):
    try:
        raw = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    return await run_in_threadpool(preview_quality, db, raw)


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
        image, _ = decode((IMAGES / run.image_name).read_bytes(), allow_saved_webp=True)
    except (OSError, InvalidImage) as exc:
        raise HTTPException(409, "The original image is unavailable. Upload the image again.") from exc
    process(run, image, db)
    return serialize(run)


@app.get("/api/screenings/{screening_id}/image")
def original_image(screening_id: str, user: Member, db: Db):
    return image_response(owned(db, user, screening_id))


def enhanced_image_response(run):
    artifact = run.quality.get("_enhanced_jpeg")
    if not artifact:
        raise HTTPException(404, "Enhanced image unavailable.")
    return Response(b64decode(artifact), media_type="image/jpeg")


@app.get("/api/screenings/{screening_id}/enhanced-image")
def screening_enhanced_image(screening_id: str, user: Member, db: Db):
    return enhanced_image_response(owned(db, user, screening_id))


def image_response(run):
    path = ROOT / "public" / "fundus.png" if run.demo else IMAGES / (run.image_name or "")
    if not path.is_file():
        raise HTTPException(404, "Image not available.")
    return FileResponse(path, media_type="image/png" if run.demo else run.media_type)


@app.get("/api/screenings/{screening_id}/gradcam/{kind}")
def screening_gradcam(screening_id: str, kind: Literal["heatmap", "overlay"], user: Member, db: Db, model: ReportModel = "cnn"):
    return gradcam_response(owned(db, user, screening_id), kind, model)


def gradcam_response(run, kind, model):
    result = run.prediction if model == "cnn" else run.prediction.get(model, {})
    artifact = result.get("_gradcam", {}).get(kind)
    if not artifact:
        raise HTTPException(404, "Explanation unavailable.")
    return Response(b64decode(artifact), media_type="image/png")


@app.get("/api/screenings/{screening_id}/report")
def pdf_report(screening_id: str, user: Member, db: Db, model: ReportModel = "cnn"):
    return report_response(owned(db, user, screening_id), model)


def report_response(run, model):
    selected = run.prediction if model == "cnn" else run.prediction.get(model)
    if not selected:
        raise HTTPException(404, f"{MODEL_NAMES[model]} result unavailable for this screening.")
    heatmap = selected.get("_gradcam", {}).get("heatmap")
    result = serialize(run)
    if model != "cnn":
        result["prediction"] = result["prediction"][model]
        state = result["prediction"]["dr"]["state"]
        result["processing_status"] = {"assessed": "completed", "unavailable": "model_unavailable"}.get(state, state)
    model_label = MODEL_NAMES[model] if not run.demo else None
    filename_suffix = "-" + model.replace("_", "-") if model != "cnn" else ""
    return Response(create_pdf(result, b64decode(heatmap) if heatmap else None, model_label), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="retinacare-{run.id}{filename_suffix}.pdf"'})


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
    # Serialize account updates and recheck the editor after taking the SQLite write lock.
    db.rollback()
    db.execute(text("BEGIN IMMEDIATE"))
    editor = db.get(User, editor_id)
    if not editor or not editor.active or not is_technical_admin(editor):
        raise HTTPException(403, "Administrator access is required.")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "Account not found.")
    if body.role is not None and body.role != user.role:
        raise HTTPException(409, "RetinaCare supports one technical administrator. Account roles are fixed.")
    revoke = user.active != body.active
    user.name, user.active = body.name or user.name, body.active
    if revoke:
        db.execute(delete(Token).where(Token.user_id == user_id))
    db.add(AuditEvent(actor_id=editor_id, action="Account updated", target=f"Account #{user_id}"))
    db.commit()
    return public_account(user)


@app.get("/api/admin/users/{user_id}")
def admin_user(user_id: int, _: Admin, db: Db):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "Account not found.")
    return public_account(user)


def operation(run):
    flags = []
    if run.quality["status"] in {"needs_attention", "unsuitable"}:
        flags.append("Image quality")
    if run.processing_status in {"failed", "uncertain"}:
        flags.append("CNN " + run.processing_status)
    dino_state = run.prediction.get("dinov2", {}).get("dr", {}).get("state")
    if dino_state in {"failed", "uncertain"}:
        flags.append("DINOv2 " + dino_state)
    return {"id": run.id, "created_at": run.created_at, "processing_status": run.processing_status,
            "quality_status": run.quality["status"], "demo": run.demo, "error": run.error, "flags": flags}


@app.get("/api/admin/screenings")
def admin_screenings(_: Admin, db: Db):
    return [operation(run) for run in db.scalars(select(Screening).order_by(Screening.created_at.desc()))]


@app.get("/api/admin/screenings/{screening_id}")
def admin_screening(screening_id: str, _: Admin, db: Db):
    run = find_screening(db, screening_id)
    owner = db.get(User, run.user_id)
    return {**operation(run), **serialize(run, "/api/admin/screenings"),
            "owner": {"id": owner.id, "name": owner.name, "email": owner.email}}


def find_screening(db, screening_id):
    run = db.get(Screening, screening_id)
    if not run:
        raise HTTPException(404, "Screening record not found.")
    return run


@app.get("/api/admin/screenings/{screening_id}/image")
def admin_screening_image(screening_id: str, _: Admin, db: Db):
    return image_response(find_screening(db, screening_id))


@app.get("/api/admin/screenings/{screening_id}/enhanced-image")
def admin_screening_enhanced_image(screening_id: str, _: Admin, db: Db):
    return enhanced_image_response(find_screening(db, screening_id))


@app.get("/api/admin/screenings/{screening_id}/gradcam/{kind}")
def admin_screening_gradcam(screening_id: str, kind: Literal["heatmap", "overlay"], _: Admin, db: Db, model: ReportModel = "cnn"):
    return gradcam_response(find_screening(db, screening_id), kind, model)


@app.get("/api/admin/screenings/{screening_id}/report")
def admin_screening_report(screening_id: str, _: Admin, db: Db, model: ReportModel = "cnn"):
    return report_response(find_screening(db, screening_id), model)


@app.get("/api/admin/feedback")
def list_feedback(_: Admin, db: Db):
    return [{"id": row.id, "message": row.message, "reviewed": row.reviewed, "created_at": row.created_at}
            for row in db.scalars(select(Feedback).order_by(Feedback.id.desc()))]


@app.patch("/api/admin/feedback/{feedback_id}", status_code=204)
def review_feedback(feedback_id: int, admin: Admin, db: Db):
    row = db.get(Feedback, feedback_id)
    if not row:
        raise HTTPException(404, "Feedback not found.")
    row.reviewed = True
    db.add(AuditEvent(actor_id=admin.id, action="Feedback reviewed", target=f"Feedback #{feedback_id}"))
    db.commit()


@app.get("/api/admin/models")
def model_comparison(_: Admin):
    models = (("dr-cnn.json", "RetinaCare CNN"), ("dr-dinov2.json", "DINOv2 ViT-S/14"),
              ("dr-efficientnet-b1.json", "EfficientNet-B1"))
    return [recorded_evaluation(DATA / filename, name) or {
        "name": name, "task": "DR grading", "dataset": None, "split": None, "sensitivity": None,
        "specificity": None, "auc": None, "kappa": None, "inference_ms": None, "status": "Not evaluated",
    } for filename, name in models]


@app.get("/api/admin/audit")
def audit_log(_: Admin, db: Db):
    rows = db.scalars(select(AuditEvent).order_by(AuditEvent.id.desc()).limit(200))
    return [{"id": row.id, "actor_id": row.actor_id, "action": row.action,
             "target": row.target, "created_at": row.created_at} for row in rows]


@app.put("/api/admin/settings")
def update_settings(body: SystemSettings, admin: Admin, db: Db):
    db.merge(Setting(key="uploads", value={"enabled": body.uploads_enabled}))
    action = "Uploads enabled" if body.uploads_enabled else "Uploads paused"
    db.add(AuditEvent(actor_id=admin.id, action=action, target="Upload settings"))
    db.commit()
    return configuration(db)
