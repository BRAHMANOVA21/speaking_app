"""Text preparation for the TTS: Azerbaijani number words, markdown cleanup, and incremental sentence splitting."""
import re

_ONES = ["", "bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz"]
_TENS = ["", "on", "iyirmi", "otuz", "qırx", "əlli", "altmış", "yetmiş", "səksən", "doxsan"]
_SCALES = [(10**12, "trilyon"), (10**9, "milyard"), (10**6, "milyon"), (1000, "min")]


def _below_1000(n):
    parts = []
    h, rest = divmod(n, 100)
    if h:
        parts += ([] if h == 1 else [_ONES[h]]) + ["yüz"]
    t, o = divmod(rest, 10)
    if t:
        parts.append(_TENS[t])
    if o:
        parts.append(_ONES[o])
    return parts


def number_to_words(n: int) -> str:
    if n == 0:
        return "sıfır"
    words = []
    for value, name in _SCALES:
        q, n = divmod(n, value)
        if q:
            words += ([] if (q == 1 and value == 1000) else _below_1000(q) if q < 1000 else [number_to_words(q)]) + [name]
    words += _below_1000(n)
    return " ".join(words)


def _num(m):
    s = m.group(0).replace(" ", "")
    try:
        return number_to_words(int(s))
    except ValueError:
        return s


def normalize_for_tts(text: str) -> str:
    t = text
    t = re.sub(r"```.*?```", " ", t, flags=re.S)           # code blocks
    t = re.sub(r"[*_#`>|~]+", " ", t)                       # markdown symbols
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)          # [link](url) -> link
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)           # bullet points
    t = re.sub(r"\bAZN\b|₼", " manat", t)
    t = re.sub(r"\bUSD\b|\$", " dollar", t)
    t = re.sub(r"\bEUR\b|€", " avro", t)
    t = re.sub(r"(\d+)\s*%", lambda m: m.group(1) + " faiz", t)
    t = re.sub(r"(\d+)[.,](\d+)", lambda m: m.group(1) + " tam " + m.group(2), t)  # 3.5 -> üç tam beş
    t = re.sub(r"\d+", _num, t)
    t = t.replace("&", " və ").replace("+", " üstəgəl ").replace("=", " bərabərdir ")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


_SENT_END = re.compile(r'[.!?…]+["»”\')]*\s+|\n+')
_SOFT_BREAK = re.compile(r"[,;:—–]\s+")


class SentenceChunker:
    """Collects streamed LLM tokens and yields speakable pieces as soon as they are complete.

    A piece ends at a sentence end (. ! ? …) or a newline. If no sentence end shows up, a long buffer is cut at a comma
    so the TTS can start early. The very first piece uses a lower threshold to get the first audio out sooner."""

    def __init__(self, first_soft_len=40, soft_len=140, hard_len=260):
        self.buf = ""
        self.count = 0
        self.first_soft_len, self.soft_len, self.hard_len = first_soft_len, soft_len, hard_len

    def _emit(self, piece):
        piece = piece.strip()
        if piece and re.search(r"\w", piece):
            self.count += 1
            return [piece]
        return []

    def feed(self, delta: str):
        self.buf += delta
        out = []
        while True:
            m = _SENT_END.search(self.buf)
            if m and len(self.buf[:m.end()].strip()) >= 2:
                out += self._emit(self.buf[:m.end()])
                self.buf = self.buf[m.end():]
                continue
            limit = self.first_soft_len if self.count == 0 else self.soft_len
            if len(self.buf) >= limit:
                cuts = list(_SOFT_BREAK.finditer(self.buf))
                cuts = [c for c in cuts if c.start() >= 15]
                if cuts:
                    c = cuts[-1]
                    out += self._emit(self.buf[:c.end()])
                    self.buf = self.buf[c.end():]
                    continue
                if len(self.buf) >= self.hard_len:  # no punctuation at all: cut at the last space
                    sp = self.buf.rfind(" ")
                    if sp > 0:
                        out += self._emit(self.buf[:sp])
                        self.buf = self.buf[sp:]
                        continue
            break
        return out

    def flush(self):
        rest, self.buf = self.buf, ""
        return self._emit(rest)
