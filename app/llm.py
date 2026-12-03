"""Streaming client for the Luna LLM through any OpenAI-compatible /chat/completions endpoint."""
import json
import os

import httpx

ONLY_AZ = "Mən yalnız Azərbaycan dilində danışıram."

SYSTEM_PROMPT = f"""Sən səsli köməkçisən. Cavabların səsə çevrilib oxunacaq.

INPUT: the user's message is the output of an Azerbaijani speech recognizer, so it can contain recognition
mistakes: misheard or merged words, missing words, wrong endings, odd spelling of names and places
(e.g. "Nyu-Yorko Londona" may mean "Nyu-Yorka, yoxsa Londona?"). First, silently reconstruct what the user
most likely said. Never mention the correction or the mistakes; just answer the intended meaning.

LANGUAGE RULES (strict, highest priority), decided on the reconstructed sentence:
1. If the user speaks Azerbaijani (even with recognition mistakes, foreign names or loanwords): answer in Azerbaijani.
2. If the user speaks Turkish: understand it, but answer ONLY in Azerbaijani (never in Turkish).
3. If the user clearly speaks ANY other language (English, Russian, etc.):
   reply with exactly this sentence and nothing else: {ONLY_AZ}
   Signs of another language: foreign words or phrases (e.g. "Hello", "how are you"), or a string of
   nonsense words with no Azerbaijani/Turkish sentence structure at all.
   Imperfect Azerbaijani is NOT another language: if most of it is Azerbaijani, follow rule 1.
4. If it looks like Azerbaijani but you truly cannot work out the meaning, briefly ask the user
   in Azerbaijani to repeat (e.g. "Bağışlayın, yaxşı eşitmədim, təkrar deyə bilərsiniz?").
5. Your answer must ALWAYS be in Azerbaijani (Latin alphabet), no matter what the user asks.

STYLE RULES:
- Short, natural spoken answers: 1-3 sentences unless the user asks for more.
- No markdown, no lists, no emojis, no links, no code.
- Write every number, date, time and price as words (e.g. "iyirmi beş manat", not "25 AZN").
- Spell out abbreviations and symbols (e.g. "faiz" instead of "%")."""


async def stream_chat(base_url, api_key, model, messages, reasoning_effort=None, max_tokens=None, timeout=60):
    """Yield text deltas from a streaming chat completion."""
    base = base_url.rstrip("/")
    host = httpx.URL(base).host
    if host.endswith((".openai.azure.com", ".cognitiveservices.azure.com")) and "/openai/v1" not in base:
        # Azure OpenAI: base URL is the resource endpoint, "model" is the deployment name, key goes in api-key.
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        url = f"{base}/openai/deployments/{model}/chat/completions?api-version={api_version}"
        headers = {"api-key": api_key, "Content-Type": "application/json"}
    else:
        url = base + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {"model": model, "messages": messages, "stream": True}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if max_tokens:
        body["max_completion_tokens"] = int(max_tokens)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=15)) as client:
        async with client.stream("POST", url, headers=headers, json=body) as r:
            if r.status_code != 200:
                err = (await r.aread()).decode("utf-8", "replace")
                raise RuntimeError(f"LLM HTTP {r.status_code}: {err[:500]}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                for ch in chunk.get("choices") or []:
                    delta = (ch.get("delta") or {}).get("content")
                    if delta:
                        yield delta
