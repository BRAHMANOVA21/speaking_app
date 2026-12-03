"""Azerbaijani emotional TTS (Matcha-TTS + Vocos), loaded once and reused.

Model code and weights live in ../tts_model (the az-tts-emotion package).
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
from torch import nn

TTS_DIR = Path(os.environ.get("TTS_DIR", Path(__file__).resolve().parent.parent / "tts_model"))
if str(TTS_DIR) not in sys.path:
    sys.path.insert(0, str(TTS_DIR))

from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402

SR = 22050


# ---- Vocos vocoder (copied from the package's inference notebook) ----
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, intermediate_dim, layer_scale_init_value):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x):
        r = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        return r + (self.gamma * x).transpose(1, 2)


class VocosBackbone(nn.Module):
    def __init__(self, input_channels, dim, intermediate_dim, num_layers):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList([ConvNeXtBlock(dim, intermediate_dim, 1 / num_layers) for _ in range(num_layers)])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = self.norm(self.embed(x).transpose(1, 2)).transpose(1, 2)
        for b in self.convnext:
            x = b(x)
        return self.final_layer_norm(x.transpose(1, 2))


class ISTFT(nn.Module):
    def __init__(self, n_fft, hop_length, win_length):
        super().__init__()
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, win_length
        self.register_buffer("window", torch.hann_window(win_length))

    def forward(self, spec):
        pad = (self.win_length - self.hop_length) // 2
        B, N, T = spec.shape
        ifft = torch.fft.irfft(spec, self.n_fft, dim=1, norm="backward") * self.window[None, :, None]
        size = (T - 1) * self.hop_length + self.win_length
        y = nn.functional.fold(ifft, output_size=(1, size), kernel_size=(1, self.win_length),
                               stride=(1, self.hop_length))[:, 0, 0, pad:-pad]
        env = self.window.square().expand(1, T, -1).transpose(1, 2)
        env = nn.functional.fold(env, output_size=(1, size), kernel_size=(1, self.win_length),
                                 stride=(1, self.hop_length)).squeeze()[pad:-pad]
        return y / env


class ISTFTHead(nn.Module):
    def __init__(self, dim, n_fft, hop_length):
        super().__init__()
        self.out = nn.Linear(dim, n_fft + 2)
        self.istft = ISTFT(n_fft, hop_length, n_fft)

    def forward(self, x):
        mag, p = self.out(x).transpose(1, 2).chunk(2, dim=1)
        mag = torch.clip(torch.exp(mag), max=1e2)
        return self.istft(mag * (torch.cos(p) + 1j * torch.sin(p)))


class Vocos(nn.Module):
    def __init__(self, n_mels=80, dim=512, intermediate_dim=1536, num_layers=8, n_fft=1024, hop_length=256):
        super().__init__()
        self.backbone = VocosBackbone(n_mels, dim, intermediate_dim, num_layers)
        self.head = ISTFTHead(dim, n_fft, hop_length)

    def forward(self, mel):
        return self.head(self.backbone(mel)).clamp(-1, 1)


class TTSEngine:
    def __init__(self, device="auto", threads=None):
        if threads:
            torch.set_num_threads(int(threads))
        self.dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        md = TTS_DIR / "models"
        t0 = time.perf_counter()
        self.model = MatchaTTS.load_from_checkpoint(str(md / "matcha_az_emotion.ckpt"), map_location=self.dev).eval()
        ck = torch.load(md / "vocos_az.pt", map_location="cpu", weights_only=False)
        voc = Vocos(**ck["config"])
        voc.load_state_dict(ck["generator"])
        self.vocoder = voc.to(self.dev).eval()
        self.styles = json.loads((md / "styles.json").read_text(encoding="utf-8"))
        self.lock = threading.Lock()
        self.load_seconds = time.perf_counter() - t0
        self.synthesize("Salam.", "neutral")  # warm-up: the first call is always slow

    @torch.inference_mode()
    def synthesize(self, text, style="excited", length_scale=1.0, temperature=0.667, n_timesteps=10, seed=None):
        """Text -> float32 numpy waveform at 22,050 Hz."""
        with self.lock:
            if seed is not None:
                torch.manual_seed(seed)
            seq = text_to_sequence(text, ["azerbaijani_cleaners"])[0]
            if not seq:
                return np.zeros(0, dtype=np.float32)
            x = torch.tensor(intersperse(seq, 0), dtype=torch.long, device=self.dev)[None]
            out = self.model.synthesise(
                x, torch.tensor([x.shape[-1]], device=self.dev), n_timesteps=n_timesteps, temperature=temperature,
                spks=torch.tensor([self.styles.get(style, 2)], device=self.dev), length_scale=length_scale)
            return self.vocoder(out["mel"])[0].float().cpu().numpy()
