"""Azerbaijani voice assistant: mic -> STT (speakwrite-azerbaijani) -> Luna LLM (streaming) -> TTS (excited style, streamed by sentence).

Run:  python -m app.server     (then open http://localhost:8000)
"""
import asyncio
import json
import os
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .llm import ONLY_AZ, SYSTEM_PROMPT, stream_chat
from .textnorm import SentenceChunker, normalize_for_tts

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CFG = {
    "base_url": os.environ.get("LUNA_BASE_URL", "https://api.openai.com/v1"),
    "model": os.environ.get("LUNA_MODEL", "gpt-6-luna"),
    "api_key_in_env": bool(os.environ.get("LUNA_API_KEY")),
    "style": os.environ.get("TTS_STYLE", "excited"),
    "min_confidence": float(os.environ.get("STT_MIN_CONFIDENCE", "0.40")),
}
THREADS = int(os.environ.get("CPU_THREADS", "0")) or None

ENGINES = {}


def load_engines():
    from .stt_engine import STTEngine
    from .tts_engine import TTSEngine

    print("Loading TTS (Matcha + Vocos)...", flush=True)
    ENGINES["tts"] = TTSEngine(device=os.environ.get("TTS_DEVICE", "auto"), threads=THREADS)
    print(f"  TTS ready in {ENGINES['tts'].load_seconds:.1f}s on {ENGINES['tts'].dev}", flush=True)
    print("Loading STT (LocalDoc/speakwrite-azerbaijani; first run downloads ~1.3 GB)...", flush=True)
    ENGINES["stt"] = STTEngine(threads=THREADS)
    print(f"  STT ready in {ENGINES['stt'].load_seconds:.1f}s", flush=True)


@asynccontextmanager
async def lifespan(app):
    if not ENGINES:
        await asyncio.to_thread(load_engines)
    print("\n>>> Open http://localhost:%s\n" % os.environ.get("PORT", "8000"), flush=True)
    yield


app = FastAPI(lifespan=lifespan)
STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
async def config():
    tts = ENGINES.get("tts")
    return JSONResponse({**CFG, "styles": list(tts.styles) if tts else []})


def ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def audio_frame(header: dict, wav: np.ndarray) -> bytes:
    """Binary message: 4-byte header length, JSON header, then int16 PCM."""
    h = json.dumps(header).encode()
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes()
    return struct.pack("<I", len(h)) + h + pcm


async def run_turn(ws: WebSocket, req: dict, pcm: bytes):
    stt, tts = ENGINES["stt"], ENGINES["tts"]
    t_req = time.perf_counter()
    style = req.get("style") or CFG["style"]
    tts_opts = {
        "length_scale": float(req.get("length_scale") or 1.0),
        "n_timesteps": int(req.get("n_timesteps") or 10),
    }

    # ---------- STT ----------
    t0 = time.perf_counter()
    s = await asyncio.to_thread(stt.transcribe, pcm, 16000)
    stt_ms = ms(t0)
    await ws.send_json({"type": "stt", "ms": stt_ms, **s})
    if s["no_speech"] or not s["text"]:
        await ws.send_json({"type": "done", "total_ms": ms(t_req), "answer": "", "skipped": "no speech"})
        return

    # ---------- TTS worker: speaks each piece as soon as it is ready ----------
    queue: asyncio.Queue = asyncio.Queue()
    tts_stats = {"total_ms": 0.0, "audio_s": 0.0, "first_audio_ms": None, "chunks": 0}

    async def tts_worker():
        idx = 0
        while True:
            piece = await queue.get()
            if piece is None:
                return
            text = normalize_for_tts(piece)
            if not text:
                continue
            t = time.perf_counter()
            wav = await asyncio.to_thread(tts.synthesize, text, style, **tts_opts)
            dt = ms(t)
            tts_stats["total_ms"] += dt
            tts_stats["audio_s"] += len(wav) / 22050
            tts_stats["chunks"] += 1
            if tts_stats["first_audio_ms"] is None:
                tts_stats["first_audio_ms"] = ms(t_req)
            await ws.send_bytes(audio_frame({
                "type": "tts", "idx": idx, "text": text, "ms": dt, "sr": 22050,
                "audio_s": round(len(wav) / 22050, 2), "since_request_ms": ms(t_req),
            }, wav))
            idx += 1

    worker = asyncio.create_task(tts_worker())
    answer = ""
    llm_info = {}
    try:
        if s["confidence"] < float(req.get("min_confidence", CFG["min_confidence"])):
            # Recognizer is unsure: almost always a non-Azerbaijani language. Answer without calling the LLM.
            answer = ONLY_AZ
            llm_info = {"skipped": f"low STT confidence ({s['confidence']:.2f})"}
            await ws.send_json({"type": "llm_delta", "text": answer})
            await queue.put(answer)
        else:
            api_key = req.get("api_key") or os.environ.get("LUNA_API_KEY", "")
            if not api_key:
                raise RuntimeError("No Luna API key: enter it in Settings or put LUNA_API_KEY in .env")
            history = [m for m in (req.get("history") or []) if m.get("role") in ("user", "assistant")][-12:]
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": s["text"]}]
            chunker = SentenceChunker()
            t_llm = time.perf_counter()
            first = None
            first_chunk = None

            async def note_first_chunk():
                # Debugger only: when the first sentence (first TTS piece) of Luna's answer was complete.
                nonlocal first_chunk
                if first_chunk is None:
                    first_chunk = ms(t_llm)
                    await ws.send_json({"type": "llm_first_chunk", "ms": first_chunk})
            async for delta in stream_chat(
                req.get("base_url") or CFG["base_url"], api_key, req.get("model") or CFG["model"], messages,
                reasoning_effort=req.get("reasoning_effort") or None, max_tokens=req.get("max_tokens") or None,
            ):
                if first is None:
                    first = ms(t_llm)
                    await ws.send_json({"type": "llm_first_token", "ms": first})
                answer += delta
                await ws.send_json({"type": "llm_delta", "text": delta})
                for piece in chunker.feed(delta):
                    await queue.put(piece)
                    await note_first_chunk()
            for piece in chunker.flush():
                await queue.put(piece)
                await note_first_chunk()
            llm_info = {"first_token_ms": first, "total_ms": ms(t_llm)}
        await ws.send_json({"type": "llm_done", **llm_info})
    finally:
        await queue.put(None)
        await worker

    await ws.send_json({
        "type": "done", "answer": answer, "total_ms": ms(t_req), "stt_ms": stt_ms,
        "tts_total_ms": round(tts_stats["total_ms"], 1), "tts_audio_s": round(tts_stats["audio_s"], 2),
        "tts_chunks": tts_stats["chunks"], "first_audio_ms": tts_stats["first_audio_ms"],
    })


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    req = None
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                req = json.loads(msg["text"])  # request settings; the audio follows as one binary message
            elif msg.get("bytes") is not None:
                try:
                    await run_turn(ws, req or {}, msg["bytes"])
                except WebSocketDisconnect:
                    raise
                except Exception as e:  # report to the page, keep the socket open
                    await ws.send_json({"type": "error", "message": str(e)})
                req = None
    except WebSocketDisconnect:
        pass


def main():
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
