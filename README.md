# speech-to-text

A fully self-contained OpenAI Whisper HTTP API service with a browser-based web UI. Everything — the Python environment, model weights, caches, and temp files — lives inside this folder. Other projects can call it over HTTP on localhost, or you can use the web UI directly in your browser.

---

## Requirements

Install these system-wide before anything else:

| Tool | Install | Purpose |
|------|---------|---------|
| [`uv`](https://docs.astral.sh/uv/getting-started/installation/) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | Python environment & package manager |
| [`ffmpeg`](https://ffmpeg.org/download.html) | `sudo apt install ffmpeg` / `brew install ffmpeg` | Audio decoding for all file formats |

GPU (optional but recommended):
- NVIDIA GPU with CUDA drivers installed → used automatically, no extra config
- AMD / Apple Silicon / CPU → works, just slower

Verify:
```bash
uv --version
ffmpeg -version
nvidia-smi    # optional — confirms GPU is visible
```

---

## Installation

```bash
git clone <repo-url> speech-to-text
cd speech-to-text
uv sync
```

`uv sync` creates `.venv/` and installs all Python dependencies including the correct PyTorch build (CUDA-enabled on Linux, CPU on macOS/Windows) — no manual pip or conda commands needed.

The Whisper model weights are **not** included in the repo. They download automatically on first run into `./models/`.

---

## What's inside

```
speech-to-text/
├── config.json             ← all user-facing settings (edit this)
├── run.py                  ← starts API server + Web UI together
├── run_server.py           ← starts API server only
├── run_webui.py            ← starts Web UI only (API must be running)
├── app/
│   ├── config.py           ← loads config.json + env var overrides
│   ├── whisper_service.py  ← GPU detection, model loading, inference
│   └── api.py              ← FastAPI HTTP routes
├── webui/
│   └── app.py              ← Gradio browser UI
├── models/                 ← Whisper model weights download here
├── temp/                   ← temporary files per request (auto-deleted)
├── .venv/                  ← isolated Python 3.11 managed by uv
├── pyproject.toml          ← Python dependencies
└── uv.lock                 ← reproducible install lockfile
```

No files go to `~/.cache` or anywhere outside this folder.

---

## Quick start

### All-in-one (recommended)

Starts both the API server and the browser UI together:

```bash
cd speech-to-text
uv run run.py
```

The browser opens automatically to `http://127.0.0.1:8766` (Web UI). The API runs at `http://127.0.0.1:8765`.

On first run, Whisper downloads the model (several GB) into `./models/`. Subsequent starts load from disk in a few seconds.

### API server only

Use this when you only need the HTTP API (no browser, headless, or another app will call it):

```bash
uv run run_server.py
uv run run_server.py --model turbo --port 9000 --log-level DEBUG
WHISPER_MODEL=medium uv run run_server.py
```

### Web UI only

Use this when the API is already running and you just need to (re)start the browser UI:

```bash
uv run run_webui.py
uv run run_webui.py --port 8080 --api-url http://192.168.1.10:8765
WEBUI_PORT=8080 uv run run_webui.py
```

`--api-url` lets you point the UI at a remote API running on another machine.

### Common flags

| Flag | Applies to | Description |
|------|-----------|-------------|
| `--model MODEL` | `run.py`, `run_server.py` | Whisper model to load (e.g. `turbo`, `medium`) |
| `--port PORT` | `run.py`, `run_server.py` | API port (default: 8765) |
| `--host HOST` | `run.py`, `run_server.py` | API bind host (default: 0.0.0.0) |
| `--webui-port PORT` | `run.py` | Gradio UI port (default: 8766) |
| `--port PORT` | `run_webui.py` | Gradio UI port (default: 8766) |
| `--api-url URL` | `run_webui.py` | URL of the API server |
| `--no-browser` | `run.py`, `run_webui.py` | Skip opening the browser |
| `--log-level LEVEL` | all | `DEBUG`, `INFO`, `WARNING` |

The server prints:
```
2026-05-17 14:32:01 | INFO  | [startup] Loading Whisper model — this may take a moment on first run
2026-05-17 14:32:01 | INFO  | [startup] Device: CUDA (NVIDIA RTX 4090) | VRAM: 24 GB
2026-05-17 14:32:03 | INFO  | [startup] Model ready: large-v3 | Loaded in 2.1s
2026-05-17 14:32:03 | INFO  | [startup] API ready at http://127.0.0.1:8765
2026-05-17 14:32:03 | INFO  | [startup] Launching Web UI on http://127.0.0.1:8766
```

---

## Configuration

All settings live in **`config.json`**. Edit it and restart the server. You never need to touch Python source files.

```jsonc
{
  // ─── Server ────────────────────────────────────────────────────────────────
  "server": {
    "host": "0.0.0.0",    // "127.0.0.1" to restrict to localhost only
    "port": 8765
  },

  // ─── Whisper engine ────────────────────────────────────────────────────────
  "whisper": {
    "model": "large-v3",  // which model to load (see table below)
    "device": "auto",     // "auto" | "cuda" | "cpu"
    "fp16": "auto",       // "auto" | "true" | "false"
    "download_root": "models"  // relative to this folder; can be absolute path
  },

  // ─── Transcription defaults ─────────────────────────────────────────────────
  // Every key here is the fallback when a request doesn't supply that parameter.
  // Any value can still be overridden per-request via the API.
  "transcription_defaults": {

    // ── Core ────────────────────────────────────────────────────────────────
    "language": null,          // null = auto-detect; or "en", "ja", "ar", "fr", …
    "task": "transcribe",      // "transcribe" | "translate" (translate → always English)

    // ── Quality / search ────────────────────────────────────────────────────
    "temperature": 0,          // 0 = greedy (deterministic). Higher = more creative.
    "beam_size": 5,            // beam search width; null disables beam search
    "best_of": 5,              // candidates when temperature > 0
    "patience": null,          // beam search patience factor (default 1.0)
    "length_penalty": null,    // token length penalty; null = simple normalization

    // ── Context / prompting ──────────────────────────────────────────────────
    "condition_on_previous_text": true,  // feed prior output as context
    "initial_prompt": null,    // text to prime the model's style / vocabulary
    "prefix": null,            // text to prefix the output of the current window

    // ── Word-level timestamps ────────────────────────────────────────────────
    "word_timestamps": false,  // true = include per-word start/end/probability
    "prepend_punctuations": "\"''"¿([{-",        // merge these with the NEXT word
    "append_punctuations":  "\"'.。,，!！?？:：")]}、",  // merge these with the PREVIOUS word

    // ── Timestamp control ────────────────────────────────────────────────────
    "max_initial_timestamp": 1.0,  // cap on the first predicted timestamp (seconds)
    "without_timestamps": false,   // decode without timestamp tokens (faster, no times)
    "clip_timestamps": "0",        // process only part of audio; e.g. "30,60" → 30s–60s

    // ── Silence / hallucination filtering ────────────────────────────────────
    "no_speech_threshold": 0.6,           // above this → segment treated as silence
    "hallucination_silence_threshold": null,  // skip silent gaps > N seconds (needs word_timestamps)
    "logprob_threshold": -1.0,            // retry segments below this avg log-probability
    "compression_ratio_threshold": 2.4,   // retry segments with too-high gzip ratio (repetition)

    // ── Token suppression ────────────────────────────────────────────────────
    "suppress_tokens": "-1",   // comma-separated token IDs; "-1" = suppress most specials
    "suppress_blank": true,    // suppress blank outputs at start of sampling

    // ── Output length ────────────────────────────────────────────────────────
    "sample_len": null         // max tokens per segment; null = model default
  },

  // ─── Logging ───────────────────────────────────────────────────────────────
  "logging": {
    "level": "INFO"    // "DEBUG" | "INFO" | "WARNING"
  }
}
```

### How defaults work

Every key in `transcription_defaults` is the value used when a request **does not supply that field**. If a request **does** supply it, the request value wins — always.

```
config.json default  →  used when caller omits the field
caller's value       →  used when caller sends it explicitly (overrides config)
```

Change a value in `config.json`, restart the server, and every future request uses the new default automatically. You never have to touch code.

### Preset profiles

`config.json` includes a `_recommended_presets` section with ready-made groups of values for common scenarios. To activate a preset, copy its values into `transcription_defaults` and restart.

| Preset | When to use |
|--------|-------------|
| `fastest` | Real-time processing, bulk jobs, speed > accuracy |
| `highest_accuracy` | Final production transcripts, no time pressure |
| `word_level` | Subtitle tools, karaoke, lip-sync — needs per-word times |
| `noisy_audio` | Phone recordings, field audio, background noise |
| `long_form` | Podcasts, lectures, meetings (1 hour+), prevents looping |

Example — activating `word_level` profile:
```json
"transcription_defaults": {
  "word_timestamps": true,
  "hallucination_silence_threshold": 2.0,
  "condition_on_previous_text": true,
  "temperature": 0
}
```

### Available models

| Model | Size | Relative speed | Notes |
|-------|------|----------------|-------|
| `tiny` | 75 MB | ~32× | Lowest accuracy |
| `base` | 145 MB | ~16× | |
| `small` | 483 MB | ~6× | Good balance |
| `medium` | 1.5 GB | ~2× | |
| `large-v2` | 3.1 GB | 1× | |
| `large-v3` | 3.1 GB | 1× | **Most accurate** (default) |
| `turbo` | 809 MB | ~8× | Near large-v3 accuracy, much faster |

### Environment variable overrides

| Env var | Overrides |
|---------|-----------|
| `WHISPER_MODEL` | `whisper.model` |
| `WHISPER_HOST` | `server.host` |
| `WHISPER_PORT` | `server.port` |
| `WHISPER_DEVICE` | `whisper.device` |
| `WHISPER_FP16` | `whisper.fp16` |
| `WHISPER_DOWNLOAD_ROOT` | `whisper.download_root` |
| `LOG_LEVEL` | `logging.level` |

### CLI flags

```bash
uv run run.py --model turbo --port 9000 --host 127.0.0.1 --log-level DEBUG
```

### Priority order

```
CLI flags  >  Environment variables  >  config.json  >  built-in defaults
```

---

## API reference

Base URL: `http://localhost:8765`

---

### `GET /health`

Returns server status, loaded model, and GPU information.

```json
{
  "status": "ok",
  "model": "large-v3",
  "device": "cuda",
  "fp16": true,
  "gpu": "NVIDIA RTX 4090",
  "vram": "24.0 GB"
}
```

---

### `GET /models`

Lists model weight files downloaded into `./models/`.

```json
{
  "models_dir": "/…/speech-to-text/models",
  "downloaded": ["large-v3.pt"]
}
```

---

### `POST /transcribe`

Transcribes audio or video to text. Accepts any format `ffmpeg` can decode: mp3, wav, mp4, mkv, ogg, flac, m4a, webm, …

**Request** — multipart form data (all fields except `file` are optional):

#### Core

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | file | **required** | Audio or video file |
| `language` | string | `null` (auto) | Source language code: `en`, `ja`, `ar`, `fr`, `zh`, … Full list: [Whisper languages](https://github.com/openai/whisper/blob/main/whisper/tokenizer.py) |
| `task` | string | `transcribe` | `transcribe` (keep language) or `translate` (force English output) |
| `output_format` | string | `json` | `json`, `text`, `srt`, `vtt`, `tsv` |
| `fp16` | bool | auto | Force fp16 on/off. Default: on for CUDA, off for CPU |

#### Quality / search

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `temperature` | float | `0` | Sampling temperature. `0` = greedy (deterministic). Higher values produce more varied output. If transcription fails, Whisper retries with higher temperatures automatically. |
| `beam_size` | int | `5` | Beam search width. Higher = more accurate, slower. Set to `null` or `1` to disable beam search. |
| `best_of` | int | `5` | Number of candidates when `temperature > 0`. |
| `patience` | float | `null` (1.0) | Beam search patience factor. Higher = considers more candidates at the cost of speed. |
| `length_penalty` | float | `null` | Token length penalty for beam search. `null` = simple length normalization. |

#### Context / prompting

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `condition_on_previous_text` | bool | `true` | Feed prior segment output as context for the next segment. Improves coherence. Disable if you notice the model looping. |
| `initial_prompt` | string | `null` | Text to prime the model's style or vocabulary. Acts as prior context. Useful for domain-specific terms, custom spelling, or punctuation style. |
| `prefix` | string | `null` | Text to prefix the output of the current window. Unlike `initial_prompt`, this text appears in the output. |

#### Word-level timestamps

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `word_timestamps` | bool | `false` | **Enable per-word start time, end time, and probability.** See the Word-level transcription section below. |
| `prepend_punctuations` | string | `"'…` etc. | Punctuation chars merged with the **next** word. Only relevant when `word_timestamps=true`. |
| `append_punctuations` | string | `"'.…` etc. | Punctuation chars merged with the **previous** word. Only relevant when `word_timestamps=true`. |

#### Timestamp control

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `max_initial_timestamp` | float | `1.0` | Cap on the first predicted timestamp (seconds). Prevents the model from predicting a large initial offset. |
| `without_timestamps` | bool | `false` | Decode without timestamp tokens. Faster, but segments have no time information. |
| `clip_timestamps` | string | `"0"` | **Process only part of the audio.** Comma-separated start,end pairs in seconds. `"30,60"` → process 30s–60s only. `"0,30,90,120"` → two clips: 0–30s and 90–120s. `"0"` = from start to end. |

#### Silence / hallucination filtering

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `no_speech_threshold` | float | `0.6` | If the model's no-speech probability exceeds this, the segment is skipped as silence. |
| `hallucination_silence_threshold` | float | `null` | When a possible hallucination is detected, skip silent gaps longer than this (seconds). **Requires `word_timestamps=true`.** |
| `logprob_threshold` | float | `-1.0` | Retry segments whose average log-probability falls below this. Lower values are more lenient. |
| `compression_ratio_threshold` | float | `2.4` | Retry segments whose gzip compression ratio exceeds this. High ratio = repetitive output (likely hallucination). |

#### Token suppression

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `suppress_tokens` | string | `"-1"` | Comma-separated token IDs to suppress during sampling. `"-1"` suppresses most special characters except common punctuation. |
| `suppress_blank` | bool | `true` | Suppress blank outputs at the start of sampling. |

#### Output length

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `sample_len` | int | `null` | Maximum number of tokens to decode per segment. `null` = model default (context length ÷ 2). |

---

**Response (json):**
```json
{
  "text": "Hello, this is a test recording.",
  "language": "en",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 2.4,
      "text": " Hello, this is a test recording.",
      "tokens": [50364, 2425, 11, 341, 307, 257, 1500, 6613, 13],
      "avg_logprob": -0.21,
      "compression_ratio": 1.23,
      "no_speech_prob": 0.01,
      "words": [
        {"word": " Hello,", "start": 0.00, "end": 0.48, "probability": 0.98},
        {"word": " this",   "start": 0.48, "end": 0.72, "probability": 0.99}
      ]
    }
  ],
  "words": [
    {"word": " Hello,", "start": 0.00, "end": 0.48, "probability": 0.98},
    {"word": " this",   "start": 0.48, "end": 0.72, "probability": 0.99}
  ],
  "model": "large-v3",
  "device": "cuda"
}
```

`words` is a flat list of all words across all segments. It is empty unless `word_timestamps=true`.

**Response (text):** plain string

**Response (srt):**
```
1
00:00:00,000 --> 00:00:02,400
Hello, this is a test recording.

```

**Response (vtt):**
```
WEBVTT

00:00:00.000 --> 00:00:02.400
Hello, this is a test recording.

```

**Response (tsv):**
```
start	end	text
0	2400	Hello, this is a test recording.
```

---

### `POST /translate`

Shortcut for `task=translate`. Always outputs English regardless of source language. Accepts the same fields as `/transcribe` (except `task` is fixed). Response adds `source_language` and `target_language` fields.

---

### `POST /detect-language`

Detects the spoken language. Uses only the first 30 seconds of audio.

**Request:** multipart `file` field only.

**Response:**
```json
{
  "language": "ja",
  "confidence": 0.9823,
  "all": {
    "ja": 0.9823,
    "zh": 0.0091,
    "ko": 0.0042
  }
}
```

`all` is sorted by confidence, highest first.

---

## Word-level transcription

**Yes — supported.** Add `word_timestamps=true` to any `/transcribe` or `/translate` request.

Each word in the response has:
- `word` — the word string (may include punctuation, per `prepend/append_punctuations`)
- `start` — start time in seconds
- `end` — end time in seconds
- `probability` — model confidence (0–1)

```bash
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "word_timestamps=true"
```

Response excerpt:
```json
{
  "words": [
    {"word": " Hello,", "start": 0.00, "end": 0.48, "probability": 0.98},
    {"word": " my",     "start": 0.48, "end": 0.60, "probability": 0.97},
    {"word": " name",   "start": 0.60, "end": 0.84, "probability": 0.99},
    {"word": " is",     "start": 0.84, "end": 0.96, "probability": 0.99},
    {"word": " Alice.", "start": 0.96, "end": 1.40, "probability": 0.95}
  ]
}
```

Word timestamps are also embedded inside each `segment` object under a `words` key.

To remove hallucinations during silences, combine with `hallucination_silence_threshold`:
```bash
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "word_timestamps=true" \
  -F "hallucination_silence_threshold=2.0"
```

---

## Example curl commands

```bash
# Health check
curl http://localhost:8765/health

# List downloaded models
curl http://localhost:8765/models

# Basic transcription (JSON)
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3"

# Transcribe to SRT subtitles
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "output_format=srt"

# Word-level timestamps
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "word_timestamps=true"

# Force language (skip auto-detection, faster)
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "language=en"

# Transcribe only seconds 30–90 of a long file
curl -X POST http://localhost:8765/transcribe \
  -F "file=@podcast.mp3" \
  -F "clip_timestamps=30,90"

# Prime model with domain vocabulary
curl -X POST http://localhost:8765/transcribe \
  -F "file=@medical.mp3" \
  -F "initial_prompt=The following is a medical consultation transcript."

# Translate Japanese audio to English
curl -X POST http://localhost:8765/translate \
  -F "file=@japanese.mp3"

# Detect language only
curl -X POST http://localhost:8765/detect-language \
  -F "file=@audio.mp3"

# Transcribe video (ffmpeg extracts audio)
curl -X POST http://localhost:8765/transcribe \
  -F "file=@video.mp4" \
  -F "output_format=vtt"

# High-quality mode (slower but more accurate)
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "beam_size=10" \
  -F "patience=2.0" \
  -F "temperature=0"

# Reduce repetition hallucinations
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "compression_ratio_threshold=1.8" \
  -F "logprob_threshold=-0.5"

# Word timestamps + hallucination filtering
curl -X POST http://localhost:8765/transcribe \
  -F "file=@audio.mp3" \
  -F "word_timestamps=true" \
  -F "hallucination_silence_threshold=2.0"
```

---

## Logging

```
YYYY-MM-DD HH:MM:SS | LEVEL | message
```

| Tag | When | Example |
|-----|------|---------|
| `[startup]` | Server boots | `Device: CUDA (RTX 4090) \| VRAM: 24 GB` |
| `[startup]` | Model loads | `Model ready: large-v3 \| Loaded in 2.1s` |
| `[request]` | Request received | `task=transcribe \| file=audio.mp3 \| size=4.2 MB \| lang=auto` |
| `[result]` | Inference done | `lang=en \| duration=45.3s \| inference=12.8s \| RTF=0.28` |
| `[cleanup]` | Temp file deleted | `Temp file deleted: abc123.mp3` |
| `[result] WARN` | RTF > 1.0 | `RTF=3.42 > 1.0 — inference slower than real-time` |
| `[startup] WARN` | No GPU | `No GPU detected — running on CPU` |

**RTF (Real-Time Factor)** = inference time ÷ audio duration.
- RTF < 1.0 → GPU is working correctly
- RTF > 1.0 → CPU mode or very long file

Set `"level": "DEBUG"` in `config.json` to see raw Whisper segment output.

---

## GPU notes

- PyTorch with CUDA support is already installed in `.venv/`.
- GPU is used automatically if an NVIDIA driver is present.
- `fp16` (half precision) is on by default on CUDA — halves VRAM, doubles speed.
- Force CPU: set `"device": "cpu"` in `config.json`.
- Multi-GPU: set `CUDA_VISIBLE_DEVICES=1` before running to select a specific GPU.

---

## Using from other projects

```python
import requests

# Transcribe
resp = requests.post(
    "http://localhost:8765/transcribe",
    files={"file": open("audio.mp3", "rb")},
    data={"output_format": "srt", "language": "en"},
)
print(resp.text)

# Word-level timestamps
resp = requests.post(
    "http://localhost:8765/transcribe",
    files={"file": open("audio.mp3", "rb")},
    data={"word_timestamps": "true"},
)
for word in resp.json()["words"]:
    print(f"{word['start']:.2f}s  {word['word']}")
```

Async with `httpx`:
```python
import httpx

async with httpx.AsyncClient() as client:
    resp = await client.post(
        "http://localhost:8765/transcribe",
        files={"file": ("audio.mp3", open("audio.mp3", "rb"))},
        data={"word_timestamps": "true"},
    )
    data = resp.json()
```

---

## Running two instances (different models)

```bash
# Terminal 1 — large-v3 on port 8765 (default)
uv run run_server.py

# Terminal 2 — fast turbo model on port 9000
WHISPER_MODEL=turbo WHISPER_PORT=9000 uv run run_server.py
```

Or with the all-in-one script:
```bash
# Terminal 1
uv run run.py

# Terminal 2
WHISPER_MODEL=turbo WHISPER_PORT=9000 WEBUI_PORT=9001 uv run run.py
```

---

## Credits

| Project | Role |
|---------|------|
| [OpenAI Whisper](https://github.com/openai/whisper) | Speech recognition model — the core engine powering all transcription and translation |
| [FastAPI](https://fastapi.tiangolo.com/) | HTTP API framework |
| [Gradio](https://www.gradio.app/) | Browser-based web UI |
| [PyTorch](https://pytorch.org/) | Deep learning runtime, GPU/CUDA support |
| [uv](https://docs.astral.sh/uv/) | Fast Python package and environment manager |
| [uvicorn](https://www.uvicorn.org/) | ASGI server for FastAPI |
| [ffmpeg](https://ffmpeg.org/) | Audio and video decoding |

Whisper models are released by OpenAI under the [MIT License](https://github.com/openai/whisper/blob/main/LICENSE).
