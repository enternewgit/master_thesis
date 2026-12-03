from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
import numpy as np
from decouple import config
import os

from ..music_ai.loader import load_emotion_model, get_model
from ..music_ai.infer import predict_batch_from_eeg
from ..music_ai.eeg_preprocess import get_preprocess_config, prepare_windows
from ..music_ai.eeg_stream import EEGStream, open_recorder
from .. import expdb

router = APIRouter()


class EEGPredictBody(BaseModel):
    # `samples` should be a 2D list (channels x time) or a shape your model expects
    samples: list


@router.on_event("startup")
async def startup_load_model():
    # Load valence and arousal model paths from environment or defaults
    valence_path = config('EMO_VALENCE_PATH', default=os.path.join(os.path.dirname(__file__), '..', '..', '..', 'valence.pth'))
    arousal_path = config('EMO_AROUSAL_PATH', default=os.path.join(os.path.dirname(__file__), '..', '..', '..', 'arousal.pth'))
    try:
        # register under name 'emotion'
        load_emotion_model('emotion', valence_path=valence_path, arousal_path=arousal_path)
    except Exception:
        # loader will raise if torch is missing or NotImplementedError
        pass


def _ensure_model():
    """Return the registered emotion model, lazy-loading it if startup did not."""
    if get_model('emotion') is None:
        valence_path = config('EMO_VALENCE_PATH', default=os.path.join(os.path.dirname(__file__), '..', '..', '..', 'valence.pth'))
        arousal_path = config('EMO_AROUSAL_PATH', default=os.path.join(os.path.dirname(__file__), '..', '..', '..', 'arousal.pth'))
        try:
            load_emotion_model('emotion', valence_path=valence_path, arousal_path=arousal_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load emotion model: {e}")
    model = get_model('emotion')
    if model is None:
        raise RuntimeError("Model 'emotion' not loaded")
    return model


def _mean_prediction(windows: np.ndarray) -> dict:
    results = predict_batch_from_eeg('emotion', windows)
    return {
        "valence": float(np.mean([r["valence"] for r in results])),
        "arousal": float(np.mean([r["arousal"] for r in results])),
        "n_windows": len(results),
    }


def _predict_from_samples(raw_samples: list) -> dict:
    """Validate, preprocess, and run EEGMamba prediction on a raw Muse chunk.

    `raw_samples` is a 2D (channels x time) array at the raw Muse rate and
    channel order (TP9, AF7, AF8, TP10), or 3D (batch x channels x time) as a
    list of such chunks. Each chunk is converted by music_ai.eeg_preprocess
    into model windows (channel reorder, resample, windowing, normalization as
    the weights were trained); the returned valence/arousal are the mean
    window probabilities. Raises HTTPException (400) for client-caused errors,
    or RuntimeError if the model itself isn't available.
    """
    arr = np.array(raw_samples, dtype=float)
    _ensure_model()

    if arr.size == 0:
        raise HTTPException(status_code=400, detail="'samples' is empty")
    if not np.isfinite(arr).all():
        raise HTTPException(status_code=400, detail="'samples' contains non-finite values (NaN or Inf)")
    if arr.ndim == 2:
        chunks = [arr]
    elif arr.ndim == 3:
        chunks = list(arr)
    else:
        raise HTTPException(status_code=400, detail="'samples' must be a 2D (channels x time) or 3D (batch x channels x time) numeric array")

    cfg = get_preprocess_config()
    try:
        windows = np.concatenate([prepare_windows(c, cfg) for c in chunks], axis=0)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"{e} (need >= {cfg.min_input_samples} samples per channel at {cfg.input_fs}Hz, channels {list(cfg.input_channels)})",
        )

    return _mean_prediction(windows)


@router.post("/predict")
async def predict_emotion(body: EEGPredictBody):
    try:
        return _predict_from_samples(body.samples)
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
async def emotion_status():
    """Return load status and basic info about the registered emotion model."""
    try:
        model = get_model('emotion')
        if model is None:
            return {"loaded": False}

        valence_ok = getattr(model, 'model_v', None) is not None
        arousal_ok = getattr(model, 'model_a', None) is not None

        info = {
            "loaded": True,
            "valence_loaded": bool(valence_ok),
            "arousal_loaded": bool(arousal_ok),
            "params": getattr(model, 'params', None),
            # Clients size their raw chunks from this (min_input_samples, input_fs, input_channels).
            "preprocess": get_preprocess_config().to_dict(),
        }
        return info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.websocket("/ws")
async def eeg_emotion_ws(websocket: WebSocket):
    """Continuous valence/arousal prediction over WebSocket.

    Streaming protocol (RealtimeEmotion.tsx): each message is
    {"samples": [[...] x 4 channels], "timestamps": [...]} carrying every new
    raw Muse sample exactly once, with its muse-js timestamp (ms). The
    connection's EEGStream buffers them, records them raw to $EEG_RECORD_DIR,
    (with "session_id" in the first message, also into the experiment DB:
    eeg_recordings + one online va_estimates row per estimate),
    detects lost packets from timestamp jumps, and builds model windows from its
    own buffer (filter context + lag, see eeg_stream.py). Replies are either
    {"ready": false, ...warm-up status} or {"ready": true, valence, arousal,
    n_windows, ...status}; every reply carries "recording_id".

    Legacy protocol: a message without "timestamps" is treated as a
    self-contained chunk, exactly like POST /predict.
    """
    await websocket.accept()
    stream = None
    db_session = None      # sessions row when the client attached a session_id
    model_id = None
    try:
        while True:
            try:
                data = await websocket.receive_json()
                if "timestamps" in data:
                    if stream is None:
                        model = _ensure_model()
                        cfg = get_preprocess_config()
                        if data.get("session_id") and await expdb.pool() is not None:
                            db_session = await expdb.get_session(data["session_id"])
                            if db_session is None or db_session["status"] != "running":
                                raise HTTPException(status_code=400, detail=f"session {data['session_id']} is not running")
                            model_id = await expdb.register_emotion_model(model)
                        recorder = open_recorder(cfg, {
                            "model_files": [getattr(model, "valence_path", None), getattr(model, "arousal_path", None)],
                            "client": data.get("client"),
                            "session_id": str(db_session["id"]) if db_session else None,
                        })
                        stream = EEGStream(cfg, recorder)
                        if db_session and recorder:
                            await expdb.insert_recording(recorder.recording_id, db_session["id"],
                                                         f"eeg/{recorder.recording_id}", cfg.input_fs, list(cfg.input_channels))
                        print(f"[eeg_stream] opened stream (recording={recorder.recording_id if recorder else 'off'}, "
                              f"session={db_session['id'] if db_session else 'none'}, warm-up {stream.need / cfg.input_fs:.1f}s)")
                    try:
                        stream.push(data.get("samples", []), data["timestamps"])
                    except ValueError as e:
                        raise HTTPException(status_code=400, detail=str(e))
                    if db_session is not None and db_session["muse_t0_ms"] is None and stream.first_ts is not None:
                        # No explicit origin from the client: the session's time starts at its first EEG sample.
                        db_session["muse_t0_ms"] = stream.first_ts
                        expdb.spawn(expdb.set_session_muse_t0(db_session["id"], stream.first_ts), "set muse_t0")
                    windows = stream.windows()
                    result = stream.status()
                    if windows is not None:
                        result.update(_mean_prediction(windows))
                        if db_session is not None:
                            offset_ms = stream.window_end_ts - db_session["muse_t0_ms"]
                            result["offset_ms"] = round(offset_ms, 1)
                            expdb.spawn(expdb.insert_va(
                                db_session["id"], model_id, "online", offset_ms, result["valence"], result["arousal"],
                                result["n_windows"], stream.recorder.recording_id if stream.recorder else None,
                                stream.window_end_sample), "insert va_estimate")
                    if db_session is not None:
                        result["session_id"] = str(db_session["id"])
                else:
                    result = _predict_from_samples(data.get("samples", []))
            except WebSocketDisconnect:
                raise
            except HTTPException as e:
                await websocket.send_json({"error": str(e.detail)})
                continue
            except Exception as e:
                await websocket.send_json({"error": str(e)})
                continue
            try:
                await websocket.send_json(result)
            except WebSocketDisconnect:
                raise
            except Exception:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        if stream is not None:
            print(f"[eeg_stream] closed stream: {stream.status()}")
            if db_session is not None and stream.recorder is not None:
                try:
                    await expdb.finish_recording(stream.recorder.recording_id, stream.total, len(stream.gaps),
                                                 stream.first_ts, stream.last_ts)
                except Exception as e:
                    print(f"[expdb] finish recording failed: {e}")
            stream.close()
