# Azərbaycan səs köməkçisi (Azerbaijani voice assistant)

Press the button, speak, press it again. Your speech is turned into text, sent to Luna, and the answer is read aloud
in the **Həyəcanlı (excited)** voice. The voice starts as soon as Luna's first sentence arrives: it doesn't wait for
the whole answer.

```
mic ──► STT: LocalDoc/speakwrite-azerbaijani ──► Luna (streaming) ──► sentence splitter ──► TTS (Matcha + Vocos, excited) ──► speaker
                                                 tokens ───────────►  each finished sentence is synthesized and played
                                                                      while Luna keeps writing the next one
```

## Quick start

Needs **Python 3.11 or 3.12** (the STT library `balbal` doesn't support 3.13 yet). Linux or macOS: `./run.sh`.
Windows: double-click `run.bat`.

The first run creates `.venv`, installs PyTorch and everything else, and downloads the STT model (~1.3 GB from Hugging Face,
once). Then open **http://localhost:8000**, open *Settings*, paste your **Luna API key**, and press **Danışmağa başla**.

Manual install, if you prefer:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu     # or .../whl/cu128 for an NVIDIA GPU
pip install -r requirements.txt
cp .env.example .env
python -m app.server
```

## Luna settings

The key, base URL and model can be set in the page (saved only in your browser) or in `.env`
(`LUNA_API_KEY`, `LUNA_BASE_URL`, `LUNA_MODEL`). Any OpenAI-compatible `/chat/completions` endpoint works.
The defaults are `https://api.openai.com/v1` and `gpt-6-luna`. **Change them if your Luna key is for a different
provider or model name** (for example OpenRouter: `https://openrouter.ai/api/v1` and `openai/gpt-6-luna`).

If Luna is slow to start talking, set *Reasoning effort* to `minimal` or `low`: the debugger's *LLM first token* shows the difference.

## Language rules

| You speak | Answer |
|---|---|
| Azerbaijani | Azerbaijani |
| Turkish | Azerbaijani (never Turkish) |
| Anything else | "Mən yalnız Azərbaycan dilində danışıram." |

Two layers enforce this:

1. **STT confidence gate.** The recognizer only knows Azerbaijani, so English or Russian speech comes out as low-confidence nonsense.
   If the average word confidence is below *Min STT confidence* (default 0.40), the app answers the fixed sentence right away,
   without calling Luna. The debugger shows the confidence of every request, so you can tune the threshold. Set it to 0 to turn the gate off.
2. **System prompt** (`app/llm.py`). It tells Luna to answer only in Azerbaijani, to answer Turkish in Azerbaijani,
   and to reply with the fixed sentence for any other language or garbled text.

Turkish is close enough to Azerbaijani that it passes the confidence gate and reaches Luna, which answers in Azerbaijani.

## Debugger (right panel)

| Metric | Meaning |
|---|---|
| STT time / RTF / confidence | speech recognition time on the server, speed relative to audio length, average word confidence |
| LLM first token / total | time until Luna's first token, and until its last |
| TTS first chunk synth | time to synthesize the first sentence: the main part of the speech delay |
| TTS total synth / audio produced / RTF | time spent on all sentences, seconds of speech produced, speed ratio |
| Time to first sound | from your second button press until audio starts: the latency you actually hear |
| Server total | from receiving the audio until the last sentence was synthesized |

The table lists every TTS chunk: its text, synthesis time, length, and when it was ready. The log below it is timestamped.

## Latency notes

- Sentences are split as Luna streams (`app/textnorm.py`). If the first sentence is long, it is cut at a comma so the voice can start earlier.
- TTS runs in parallel with Luna's generation, and audio chunks are queued back to back in the browser with no gaps.
- Before synthesis, numbers are turned into Azerbaijani words (`25` → `iyirmi beş`, `%` → `faiz`, `AZN` → `manat`) and markdown is
  stripped, because the TTS model doesn't speak digits.
- Press the button while it is speaking to stop the voice.
- An NVIDIA GPU is picked up automatically (`TTS_DEVICE=auto`) and makes TTS much faster.

## Files

```
app/server.py        FastAPI server, WebSocket pipeline, timings
app/stt_engine.py    speakwrite-azerbaijani via balbal
app/tts_engine.py    Matcha-TTS + Vocos (from az-tts-emotion)
app/llm.py           Luna streaming client + system prompt with the language rules
app/textnorm.py      number words, cleanup, streaming sentence splitter
app/static/index.html  the page: recording, playback, debugger
tts_model/           your az-tts-emotion package (model code + weights)
```

## Licenses

- STT: [speakwrite-azerbaijani by LocalDoc](https://huggingface.co/LocalDoc/speakwrite-azerbaijani), CC BY-NC 4.0, non-commercial only.
  For commercial use, contact LocalDoc.
- Matcha-TTS code: MIT (see `tts_model/matcha/LICENSE_Matcha-TTS`).
