import hashlib
import hmac
import secrets
import time
from typing import Annotated
from fastapi import Depends, HTTPException, Request
from sqlalchemy import delete
from sqlalchemy.orm import Session
from .config import ADMIN_EMAIL, COOKIE
from .db import Token, User, database

Db = Annotated[Session, Depends(database)]
ITERATIONS = 600_000


def password_hash(password: str):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS)
    return ":".join((salt, digest.hex()))


def valid_password(password: str, stored: str):
    salt, expected = stored.split(":")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS)
    return hmac.compare_digest(digest.hex(), expected)


def token_hash(raw: str):
    return hashlib.sha256(raw.encode()).hexdigest()


def issue(db: Session, user: User, kind: str, lifetime: int):
    raw = secrets.token_urlsafe(32)
    timestamp = int(time.time())
    db.execute(delete(Token).where(Token.expires <= timestamp))
    db.add(Token(digest=token_hash(raw), user_id=user.id, kind=kind, expires=timestamp + lifetime))
    return raw


def is_technical_admin(user: User):
    return user.role == "admin" and (not ADMIN_EMAIL or user.email == ADMIN_EMAIL)


def current_user(request: Request, db: Db):
    raw = request.cookies.get(COOKIE)
    token = db.get(Token, token_hash(raw)) if raw else None
    if not token or token.kind != "session" or token.expires <= time.time():
        raise HTTPException(401, "Please sign in.")
    user = db.get(User, token.user_id)
    if not user or not user.active or (user.role == "admin" and not is_technical_admin(user)):
        raise HTTPException(401, "Please sign in.")
    return user


Account = Annotated[User, Depends(current_user)]


def regular_user(user: Account):
    if user.role != "user":
        raise HTTPException(403, "A user account is required.")
    return user


def technical_admin(user: Account):
    if not is_technical_admin(user):
        raise HTTPException(403, "Administrator access is required.")
    return user


Member = Annotated[User, Depends(regular_user)]
Admin = Annotated[User, Depends(technical_admin)]
