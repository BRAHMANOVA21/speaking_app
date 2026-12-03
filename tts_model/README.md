# Azerbaijani emotional TTS

Text-to-speech for Azerbaijani with 8 speaking styles, one female voice.
Two models: **Matcha-TTS** (text + style → mel spectrogram) and **Vocos** (mel → audio, 22,050 Hz).
Runs on CPU or GPU.

## Contents

```
inference.ipynb          notebook: install, load, synthesize
requirements.txt         Python dependencies (PyTorch is installed separately)
models/
  matcha_az_emotion.ckpt acoustic model (Matcha-TTS, 20.8 M parameters)
  vocos_az.pt            vocoder (Vocos, 13.5 M parameters)
  styles.json            style name → id
matcha/                  Matcha-TTS source code needed to load the model (MIT license, see matcha/LICENSE_Matcha-TTS)
```

## Requirements

- Python 3.10 or newer (tested with 3.10)
- Linux or Windows; GPU optional
- Models take 140 MB on disk

## Installation

```bash
# 1. PyTorch: pick one
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu     # CPU
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU

# 2. Everything else
pip install -r requirements.txt
```

The notebook's install cell does both steps automatically. It skips PyTorch if it is already installed.

## Usage

Open `inference.ipynb` with the working directory set to this folder and run all cells.
Audio is played in the notebook and saved to `out/` as WAV files.

After the cells have run, synthesize your own text:

```python
say("Salam, sizə necə kömək edə bilərəm?", "softly")             # plays and saves a WAV, returns a numpy array
wav = tts("Sifarişiniz sabah çatdırılacaq.", "neutral")         # numpy array only, 22,050 Hz, float32
```

### Styles

| id | style | id | style |
|---|---|---|---|
| 0 | neutral | 4 | slowly |
| 1 | softly | 5 | tired |
| 2 | excited | 6 | angry |
| 3 | playful | 7 | whispering |

### Parameters

| parameter | default | effect |
|---|---|---|
| `length_scale` | 1.0 | speech speed: >1 slower, <1 faster |
| `temperature` | 0.667 | amount of variation in the voice; lower is flatter |
| `n_timesteps` | 10 | decoder steps; more steps are slower |
| `seed` | 0 | fixed seed gives the same audio for the same text; `None` gives a new variant each time |

Example: `say("Təşəkkür edirik!", "excited", length_scale=0.9, seed=None)`.

Settings in the first cell: `MODEL_DIR`, `DEVICE` (`"auto"`, `"cpu"`, `"cuda"`), `TEXTS`, `STYLES`, `OUT_DIR`.

## Writing input text

The model reads letters as written, so prepare text before synthesis:

- Use the Azerbaijani Latin alphabet. Upper case is fine (İ → i, I → ı are handled).
- **Write numbers, prices, dates and times as words.** Digits and other unknown characters are replaced by spaces and are not spoken.
  `72 saat` → `yetmiş iki saat`, `15.11` → `on beş noyabr`, `29,90 AZN` → `iyirmi doqquz manat doxsan qəpik`.
- Expand abbreviations and symbols: `%` → `faiz`, `və s.` → `və sairə`.
- Replace list numbering with words (`əvvəlcə…, sonra…`).
- Punctuation controls pauses and intonation: commas and full stops give pauses, `?` gives question intonation.
- Long texts: split into sentences and synthesize them one by one for best results.

## Speed

Real-time factor (synthesis time / audio length) with default settings: about 0.05–0.15 on a modern desktop CPU, much lower on a GPU.
The first call is slower because of warm-up.

## Using without the notebook

The notebook's model-loading cell (`Vocos` class, `MatchaTTS.load_from_checkpoint`) and the `tts()` function can be copied into a Python module as they are.
Keep the `matcha/` folder on `sys.path` and set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` before loading the checkpoint.
