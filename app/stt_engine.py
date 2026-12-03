"""Azerbaijani speech recognition: LocalDoc/speakwrite-azerbaijani through the balbal library.

The first start downloads about 1.3 GB from Hugging Face (the fast ONNX graph + KenLM); later starts use the cache.
Model license: CC BY-NC 4.0 (non-commercial). Credit: "speakwrite-azerbaijani by LocalDoc",
https://huggingface.co/LocalDoc/speakwrite-azerbaijani
"""
import threading
import time

import numpy as np

STT_REPO = "LocalDoc/speakwrite-azerbaijani"


class STTEngine:
    def __init__(self, repo=STT_REPO, threads=None):
        import balbal

        t0 = time.perf_counter()
        kwargs = {"threads": threads} if threads else {}
        self.model = balbal.Model(repo, **kwargs)
        self.lock = threading.Lock()  # one balbal Model must not be used by two threads at once
        self.load_seconds = time.perf_counter() - t0

    def transcribe(self, pcm16: bytes, sample_rate=16000):
        """Raw little-endian int16 mono PCM -> dict(text, confidence, no_speech, audio_seconds)."""
        wave = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        with self.lock:
            # itn=False: keep numbers as words (balbal's number conversion is built for Turkish)
            r = self.model.transcribe(wave, sample_rate, itn=False)
        words = r.get("words") or []
        conf = float(np.mean([w.get("confidence", 1.0) for w in words])) if words else 0.0
        return {
            "text": (r.get("text") or "").strip(),
            "confidence": conf,
            "no_speech": bool(r.get("no_speech")) or not words,
            "audio_seconds": len(wave) / sample_rate,
        }
