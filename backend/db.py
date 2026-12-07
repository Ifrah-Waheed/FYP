from datetime import datetime, timezone
from sqlalchemy import JSON, Boolean, ForeignKey, Index, String, Text, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.schema import CreateIndex
from .config import DATA

DATA.mkdir(parents=True, exist_ok=True)
engine = create_engine(
    f"sqlite:///{(DATA / 'retinacare.sqlite3').as_posix()}",
    connect_args={"check_same_thread": False},
)
Session = sessionmaker(engine, expire_on_commit=False)


@event.listens_for(engine, "connect")
def foreign_keys(connection, _):
    connection.execute("PRAGMA foreign_keys=ON")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    name: Mapped[str] = mapped_column(String(80))
    password: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(default="user")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[str] = mapped_column(default=now)


single_admin = Index("uq_users_single_admin", User.role, unique=True, sqlite_where=User.role == "admin")


class Token(Base):
    __tablename__ = "tokens"
    digest: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    kind: Mapped[str]
    expires: Mapped[int]


class Screening(Base):
    __tablename__ = "screenings"
    id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    created_at: Mapped[str] = mapped_column(default=now)
    eye: Mapped[str]
    image_name: Mapped[str | None]
    media_type: Mapped[str | None]
    demo: Mapped[bool] = mapped_column(default=False)
    processing_status: Mapped[str]
    quality: Mapped[dict] = mapped_column(JSON)
    prediction: Mapped[dict] = mapped_column(JSON)
    error: Mapped[str | None]


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    message: Mapped[str] = mapped_column(Text)
    reviewed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[str] = mapped_column(default=now)


class Setting(Base):
    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    actor_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    action: Mapped[str]
    target: Mapped[str]
    created_at: Mapped[str] = mapped_column(default=now)


def initialize():
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(CreateIndex(single_admin, if_not_exists=True))


def database():
    with Session() as db:
        yield db
