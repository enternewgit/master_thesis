"""Experiment sessions (PostgreSQL, see docs/db/design.md).

A session is one experiment run. Create it before streaming EEG, pass its id in
the first /eeg_emotion/ws message, and end it afterwards. Only one session can be
running at a time (MRT2 keeps a single global generation state).
"""
from typing import Literal, Optional

import asyncpg
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import expdb
from .route_eeg_emotion import _ensure_model

router = APIRouter()


class SessionCreate(BaseModel):
    participant_code: Optional[str] = Field(None, description="Pseudonym, e.g. P01. Created if new.")
    participant_attributes: Optional[dict] = Field(None, description="Free-form attributes merged into the participant")
    is_test: bool = False
    condition: Optional[str] = None
    generation_mode: Literal["live", "feedback"] = "live"
    music_model: str = "mrt2_small"
    seed: Optional[int] = None
    init_target_v: Optional[float] = Field(None, ge=0.0, le=1.0)
    init_target_a: Optional[float] = Field(None, ge=0.0, le=1.0)
    init_alpha: Optional[float] = Field(None, ge=0.0, le=1.0)
    config: dict = Field(default_factory=dict)
    client_t0_ms: Optional[float] = Field(None, description="Browser performance.now() at session start")
    muse_t0_ms: Optional[float] = Field(None, description="muse-js timestamp at session start (else: first EEG sample)")
    memo: Optional[str] = None


class SessionEnd(BaseModel):
    status: Literal["completed", "aborted"] = "completed"
    memo: Optional[str] = None


class EventIn(BaseModel):
    offset_ms: float
    type: str
    payload: dict = Field(default_factory=dict)


async def _require_db():
    if await expdb.pool() is None:
        raise HTTPException(status_code=503, detail="experiment DB is disabled (DATABASE_URL not set)")


@router.post("")
async def create_session(body: SessionCreate):
    await _require_db()
    model = _ensure_model()
    model_id = await expdb.register_emotion_model(model)
    participant_id = None
    if body.participant_code:
        participant_id = await expdb.upsert_participant(body.participant_code, body.participant_attributes)
    fields = {
        "participant_id": participant_id, "is_test": body.is_test, "condition": body.condition,
        "generation_mode": body.generation_mode, "music_model": body.music_model,
        "online_model_id": model_id, "seed": body.seed,
        "init_target_v": body.init_target_v, "init_target_a": body.init_target_a, "init_alpha": body.init_alpha,
        "config": body.config, "client_t0_ms": body.client_t0_ms, "muse_t0_ms": body.muse_t0_ms, "memo": body.memo,
    }
    try:
        row = await expdb.create_session(fields)
    except asyncpg.UniqueViolationError:
        running = await expdb.running_session()
        raise HTTPException(status_code=409, detail={
            "message": "another session is still running; end it first",
            "running_session_id": str(running["id"]) if running else None,
        })
    await expdb.insert_event(row["id"], 0.0, "start", {"participant_code": body.participant_code})
    return expdb.jsonable(row)


@router.get("")
async def list_sessions(limit: int = 50):
    await _require_db()
    return expdb.jsonable(await expdb.list_sessions(limit))


@router.get("/running")
async def get_running():
    await _require_db()
    row = await expdb.running_session()
    return expdb.jsonable(row) if row else None


@router.get("/{session_id}")
async def get_session(session_id: str):
    await _require_db()
    row = await expdb.get_session(session_id)
    if not row:
        raise HTTPException(status_code=404, detail="session not found")
    return expdb.jsonable(row)


@router.post("/{session_id}/end")
async def end_session(session_id: str, body: SessionEnd):
    await _require_db()
    row = await expdb.end_session(session_id, body.status, body.memo)
    if not row:
        raise HTTPException(status_code=404, detail="no running session with this id")
    elapsed_ms = (row["ended_at"] - row["started_at"]).total_seconds() * 1000.0
    await expdb.insert_event(row["id"], elapsed_ms, "stop", {"status": body.status})
    return expdb.jsonable(row)


@router.post("/{session_id}/events")
async def add_event(session_id: str, body: EventIn):
    await _require_db()
    if not await expdb.get_session(session_id):
        raise HTTPException(status_code=404, detail="session not found")
    await expdb.insert_event(session_id, body.offset_ms, body.type, body.payload)
    return {"ok": True}
