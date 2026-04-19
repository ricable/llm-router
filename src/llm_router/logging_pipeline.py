"""
Request Logging Pipeline.

Persists every routed request as a RequestLog row in a SQLite (or any
SQLAlchemy-compatible) database.  The accumulated rows are consumed by
the Phase 4 LearnedRouter.fit() call to train the success predictor.

Tracked fields (from PRD):
  Request metadata  – task_type, prompt_length, modality
  Model performance – selected_model, latency_ms, output_length, token_usage
  Outcome metrics   – validator_valid, user_rating, tool success/failure
  Cascading history – cascaded flag, cascade_reason
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    String,
    create_engine,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .models import (
    DifficultyLevel,
    ModelTier,
    Modality,
    RequestLog,
    RoutingPhase,
    TaskType,
)

logger = logging.getLogger(__name__)

_DEFAULT_DB_URL = os.environ.get("ROUTER_LOG_DB", "sqlite:///./router_logs.db")


# ── ORM model ─────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class RequestLogRow(Base):
    __tablename__ = "request_logs"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    request_id     = Column(String, unique=True, index=True)
    timestamp      = Column(Float, nullable=False)

    # Request metadata
    task_type      = Column(String, nullable=False)
    prompt_length  = Column(Integer, nullable=False)
    modality       = Column(String, nullable=False)
    difficulty     = Column(String, nullable=False)
    failure_risk   = Column(Float, nullable=False)

    # Routing outcome
    selected_model     = Column(String, nullable=False)
    phase_used         = Column(String, nullable=False)
    routing_confidence = Column(Float, nullable=False)

    # Performance
    latency_ms     = Column(Float, nullable=False)
    output_length  = Column(Integer, nullable=False, default=0)
    input_tokens   = Column(Integer, nullable=False, default=0)
    output_tokens  = Column(Integer, nullable=False, default=0)

    # Quality signals
    validator_valid = Column(Boolean, nullable=True)
    cascaded        = Column(Boolean, nullable=False, default=False)
    cascade_reason  = Column(String, nullable=True)
    user_rating     = Column(Integer, nullable=True)


# ── Repository ────────────────────────────────────────────────────────────────

class LoggingPipeline:
    """
    Thread-safe logging pipeline backed by SQLAlchemy.

    Usage:
        pipeline = LoggingPipeline()
        pipeline.record(request_log)          # async-safe write
        logs = pipeline.fetch_recent(n=1000)  # read for Phase 4 training
    """

    def __init__(self, db_url: str = _DEFAULT_DB_URL) -> None:
        self._engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False} if "sqlite" in db_url else {},
            echo=False,
        )
        Base.metadata.create_all(self._engine)
        self._Session = sessionmaker(bind=self._engine, expire_on_commit=False)
        logger.info("LoggingPipeline initialised (db=%s).", db_url)

    # ── Write ─────────────────────────────────────────────────────────────────

    def record(self, log: RequestLog) -> None:
        """Persist a RequestLog.  Silently ignores duplicate request_ids."""
        row = RequestLogRow(
            request_id=log.request_id,
            timestamp=log.timestamp,
            task_type=log.task_type.value,
            prompt_length=log.prompt_length,
            modality=log.modality.value,
            difficulty=log.difficulty.value,
            failure_risk=log.failure_risk,
            selected_model=log.selected_model.value,
            phase_used=log.phase_used.value,
            routing_confidence=log.routing_confidence,
            latency_ms=log.latency_ms,
            output_length=log.output_length,
            input_tokens=log.input_tokens,
            output_tokens=log.output_tokens,
            validator_valid=log.validator_valid,
            cascaded=log.cascaded,
            cascade_reason=log.cascade_reason,
            user_rating=log.user_rating,
        )
        try:
            with self._Session() as session:
                session.add(row)
                session.commit()
        except Exception as exc:
            logger.warning("Failed to persist request log %s: %s", log.request_id, exc)

    def update_rating(self, request_id: str, rating: int) -> bool:
        """Update the user rating for a previously logged request (1–5)."""
        with self._Session() as session:
            row = session.query(RequestLogRow).filter_by(request_id=request_id).first()
            if row is None:
                return False
            row.user_rating = max(1, min(5, rating))
            session.commit()
            return True

    # ── Read ──────────────────────────────────────────────────────────────────

    def fetch_recent(self, n: int = 5_000) -> list[RequestLog]:
        """Return the *n* most recent complete logs (with validator outcome)."""
        with self._Session() as session:
            rows = (
                session.query(RequestLogRow)
                .filter(RequestLogRow.validator_valid.isnot(None))
                .order_by(RequestLogRow.timestamp.desc())
                .limit(n)
                .all()
            )
        return [self._row_to_model(r) for r in rows]

    def count(self) -> int:
        """Return the total number of persisted logs."""
        with self._Session() as session:
            return session.query(RequestLogRow).count()

    # ── Stats ─────────────────────────────────────────────────────────────────

    def model_stats(self) -> list[dict]:
        """
        Return per-model aggregate statistics (success rate, avg latency, etc.)
        useful for dashboards and threshold recalibration.
        """
        sql = text("""
            SELECT
                selected_model,
                COUNT(*)                        AS total_requests,
                AVG(CASE WHEN validator_valid THEN 1.0 ELSE 0.0 END) AS success_rate,
                AVG(latency_ms)                 AS avg_latency_ms,
                AVG(CASE WHEN cascaded THEN 1 ELSE 0 END)            AS cascade_rate,
                SUM(input_tokens + output_tokens)                    AS total_tokens
            FROM request_logs
            WHERE validator_valid IS NOT NULL
            GROUP BY selected_model
            ORDER BY total_requests DESC
        """)
        with self._engine.connect() as conn:
            result = conn.execute(sql)
            return [dict(row._mapping) for row in result]

    # ── Conversion ────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_model(row: RequestLogRow) -> RequestLog:
        return RequestLog(
            request_id=row.request_id,
            timestamp=row.timestamp,
            task_type=TaskType(row.task_type),
            prompt_length=row.prompt_length,
            modality=Modality(row.modality),
            difficulty=DifficultyLevel(row.difficulty),
            failure_risk=row.failure_risk,
            selected_model=ModelTier(row.selected_model),
            phase_used=RoutingPhase(row.phase_used),
            routing_confidence=row.routing_confidence,
            latency_ms=row.latency_ms,
            output_length=row.output_length,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            validator_valid=row.validator_valid,
            cascaded=row.cascaded,
            cascade_reason=row.cascade_reason,
            user_rating=row.user_rating,
        )
