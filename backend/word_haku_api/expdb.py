"""Experiment database (PostgreSQL) access. Schema: db/init/001_schema.sql, design: docs/db/design.md.

Separate from database.py / databasev2.py (the older MongoDB code). Enabled when
DATABASE_URL is set; without it every helper is a no-op so the system still runs.
Realtime paths should write through `spawn()` so a slow or failing DB never delays
or breaks EEG inference.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

try:
    import asyncpg
except ImportError:  # dependency missing: behave as if the DB were disabled
    asyncpg = None

_pool = None
_pool_lock = asyncio.Lock()
JST = timezone(timedelta(hours=9))


def enabled() -> bool:
    return bool(os.getenv("DATABASE_URL")) and asyncpg is not None


async def _init_conn(conn):
    for typ in ("json", "jsonb"):
        await conn.set_type_codec(typ, encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


async def pool():
    """Shared connection pool, created on first use. None when the DB is disabled."""
    global _pool
    if not enabled():
        return None
    if _pool is None:
        async with _pool_lock:
            if _pool is None:
                _pool = await asyncpg.create_pool(os.environ["DATABASE_URL"], min_size=1, max_size=5,
                                                  init=_init_conn)
                print("[expdb] connected")
    return _pool


async def close():
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def spawn(coro, what: str):
    """Run a DB write in the background; log failures instead of raising."""
    async def runner():
        try:
            await coro
        except Exception as e:
            print(f"[expdb] {what} failed: {e}")
    return asyncio.create_task(runner())


# ------------------------------------------------------------------ emotion models
def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe_emotion_model(model) -> dict:
    """Identity of the loaded EmotionModel: per-file hashes + preprocess config, combined into one hash."""
    paths = [getattr(model, a, None) for a in ("valence_path", "arousal_path")]
    if getattr(model, "use_stats", False):
        paths += [getattr(model, a, None) for a in ("valence_stats_path", "arousal_stats_path")]
    files = {os.path.basename(p): _sha256_file(p) for p in paths if p and os.path.exists(p)}
    cfg = model.preprocess.to_dict()
    combined = hashlib.sha256(json.dumps({"files": files, "preprocess": cfg}, sort_keys=True).encode()).hexdigest()
    model_dir = os.path.dirname(paths[0]) if paths and paths[0] else ""
    meta_path = os.path.join(model_dir, "training_meta.json")
    meta = None
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    return {
        "weights_sha256": combined,
        "name": cfg.get("name", "unknown"),
        "architecture": (meta or {}).get("model", "Mamba_Bi"),
        "files": files,
        "preprocess": cfg,
        "metrics": {k: v for k, v in (meta or {}).get("labels", {}).items()} or None,
        "code_version": (meta or {}).get("git_commit"),
    }


async def register_emotion_model(model) -> Optional[int]:
    """Insert the loaded model into emotion_models (once per distinct hash) and cache its id on the model."""
    if getattr(model, "db_id", None) is not None:
        return model.db_id
    p = await pool()
    if p is None:
        return None
    d = describe_emotion_model(model)
    async with p.acquire() as c:
        row = await c.fetchrow(
            """INSERT INTO emotion_models (weights_sha256, name, architecture, files, preprocess, metrics, code_version)
               VALUES ($1, $2, $3, $4, $5, $6, $7)
               ON CONFLICT (weights_sha256) DO UPDATE SET weights_sha256 = EXCLUDED.weights_sha256
               RETURNING id""",
            d["weights_sha256"], d["name"], d["architecture"], d["files"], d["preprocess"], d["metrics"],
            d["code_version"])
    model.db_id = row["id"]
    print(f"[expdb] emotion model '{d['name']}' -> emotion_models.id={model.db_id}")
    return model.db_id


# ------------------------------------------------------------------ participants / sessions
async def upsert_participant(code: str, attributes: Optional[dict] = None, memo: Optional[str] = None) -> int:
    p = await pool()
    async with p.acquire() as c:
        row = await c.fetchrow(
            """INSERT INTO participants (code, attributes, memo) VALUES ($1, COALESCE($2, '{}'::jsonb), $3)
               ON CONFLICT (code) DO UPDATE
                 SET attributes = CASE WHEN $2::jsonb IS NULL THEN participants.attributes
                                       ELSE participants.attributes || $2::jsonb END,
                     memo = COALESCE($3, participants.memo)
               RETURNING id""", code, attributes, memo)
    return row["id"]


async def create_session(fields: dict) -> dict:
    cols = list(fields)
    p = await pool()
    async with p.acquire() as c:
        row = await c.fetchrow(
            f"INSERT INTO sessions ({', '.join(cols)}) VALUES ({', '.join(f'${i + 1}' for i in range(len(cols)))}) "
            "RETURNING *", *fields.values())
    return dict(row)


async def get_session(session_id) -> Optional[dict]:
    p = await pool()
    async with p.acquire() as c:
        row = await c.fetchrow("SELECT * FROM sessions WHERE id = $1", session_id)
    return dict(row) if row else None


async def running_session() -> Optional[dict]:
    p = await pool()
    async with p.acquire() as c:
        row = await c.fetchrow("SELECT * FROM sessions WHERE status = 'running'")
    return dict(row) if row else None


async def end_session(session_id, status: str, memo: Optional[str] = None) -> Optional[dict]:
    p = await pool()
    async with p.acquire() as c:
        row = await c.fetchrow(
            """UPDATE sessions SET status = $2, ended_at = now(), memo = COALESCE($3, memo)
               WHERE id = $1 AND status = 'running' RETURNING *""", session_id, status, memo)
    return dict(row) if row else None


async def list_sessions(limit: int = 50) -> list:
    p = await pool()
    async with p.acquire() as c:
        rows = await c.fetch(
            """SELECT s.id, s.status, s.is_test, s.condition, s.generation_mode, s.started_at, s.ended_at,
                      pt.code AS participant_code, s.online_model_id
               FROM sessions s LEFT JOIN participants pt ON pt.id = s.participant_id
               ORDER BY s.started_at DESC LIMIT $1""", limit)
    return [dict(r) for r in rows]


async def set_session_muse_t0(session_id, muse_t0_ms: float):
    """Fix the session's muse-js time origin from the first EEG sample, if the client did not send one."""
    p = await pool()
    async with p.acquire() as c:
        await c.execute("UPDATE sessions SET muse_t0_ms = $2 WHERE id = $1 AND muse_t0_ms IS NULL",
                        session_id, muse_t0_ms)


async def insert_event(session_id, offset_ms: float, type_: str, payload: Optional[dict] = None):
    p = await pool()
    async with p.acquire() as c:
        await c.execute("INSERT INTO events (session_id, offset_ms, type, payload) VALUES ($1, $2, $3, COALESCE($4, '{}'::jsonb))",
                        session_id, offset_ms, type_, payload)


# ------------------------------------------------------------------ EEG
async def insert_recording(recording_id: str, session_id, path: str, fs: int, channels: list):
    p = await pool()
    async with p.acquire() as c:
        await c.execute(
            """INSERT INTO eeg_recordings (recording_id, session_id, path, fs, channels)
               VALUES ($1, $2, $3, $4, $5) ON CONFLICT (recording_id) DO NOTHING""",
            recording_id, session_id, path, fs, channels)


async def finish_recording(recording_id: str, n_samples: int, n_gaps: int,
                           first_ts: Optional[float], last_ts: Optional[float]):
    p = await pool()
    async with p.acquire() as c:
        await c.execute(
            """UPDATE eeg_recordings SET n_samples = $2, n_gaps = $3, first_muse_ts = $4, last_muse_ts = $5,
                      ended_at = now() WHERE recording_id = $1""",
            recording_id, n_samples, n_gaps, first_ts, last_ts)


async def insert_va(session_id, model_id: int, kind: str, offset_ms: float, valence: float, arousal: float,
                    n_windows: int, recording_id: Optional[str], window_end_sample: Optional[int],
                    valence_smoothed: Optional[float] = None, arousal_smoothed: Optional[float] = None):
    p = await pool()
    async with p.acquire() as c:
        await c.execute(
            """INSERT INTO va_estimates (session_id, model_id, kind, offset_ms, valence, arousal, n_windows,
                                         recording_id, window_end_sample, valence_smoothed, arousal_smoothed)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
               ON CONFLICT (session_id, model_id, kind, offset_ms) DO NOTHING""",
            session_id, model_id, kind, offset_ms, valence, arousal, n_windows, recording_id, window_end_sample,
            valence_smoothed, arousal_smoothed)


def jsonable(row: Any) -> Any:
    """Make asyncpg rows/values JSON-serializable for API responses."""
    if isinstance(row, dict):
        return {k: jsonable(v) for k, v in row.items()}
    if isinstance(row, list):
        return [jsonable(v) for v in row]
    if isinstance(row, datetime) and row.tzinfo is not None:
        return row.astimezone(JST).isoformat()
    if hasattr(row, "isoformat"):
        return row.isoformat()
    if row.__class__.__name__ == "UUID":
        return str(row)
    return row
