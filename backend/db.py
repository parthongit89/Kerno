import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

logger = logging.getLogger("kerno.db")


class Base(DeclarativeBase):
    pass


class RegisteredModelRow(Base):
    __tablename__ = "registered_models"

    model_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    task: Mapped[str] = mapped_column(String(32), nullable=False)
    joblib_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    spec_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class PredictionLogRow(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


def _normalize_db_url(url: str) -> str:
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def create_db_engine(database_url: str | None) -> Engine | None:
    if not database_url:
        return None
    normalized = _normalize_db_url(database_url)
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if not normalized.startswith("sqlite"):
        kwargs.update({"pool_size": 5, "max_overflow": 10})
    return create_engine(normalized, **kwargs)


def init_db(engine: Engine | None) -> None:
    if engine is None:
        return
    Base.metadata.create_all(bind=engine)


def check_db_health(engine: Engine | None) -> str:
    if engine is None:
        return "disabled"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return "connected"
    except Exception:
        logger.exception("Database health check failed")
        return "error"


def upsert_registered_model(
    engine: Engine | None,
    *,
    model_id: str,
    name: str,
    version: str,
    task: str,
    joblib_sha256: str,
    spec_json: str,
) -> None:
    if engine is None:
        return
    try:
        with Session(engine) as session:
            existing = session.scalar(select(RegisteredModelRow).where(RegisteredModelRow.model_id == model_id))
            now = datetime.now(timezone.utc)
            if existing:
                existing.name = name
                existing.version = version
                existing.task = task
                existing.joblib_sha256 = joblib_sha256
                existing.spec_json = spec_json
                existing.updated_at = now
            else:
                session.add(
                    RegisteredModelRow(
                        model_id=model_id,
                        name=name,
                        version=version,
                        task=task,
                        joblib_sha256=joblib_sha256,
                        spec_json=spec_json,
                        updated_at=now,
                    )
                )
            session.commit()
    except Exception:
        logger.exception("Failed to upsert model metadata for %s", model_id)


def record_prediction_log(
    engine: Engine | None,
    *,
    model_id: str,
    status_code: int,
    error_code: str | None = None,
    latency_ms: float | None = None,
) -> None:
    if engine is None:
        return
    try:
        with Session(engine) as session:
            session.add(
                PredictionLogRow(
                    model_id=model_id,
                    status_code=status_code,
                    error_code=error_code,
                    latency_ms=latency_ms,
                )
            )
            session.commit()
    except Exception:
        logger.exception("Failed to record prediction log for %s", model_id)
