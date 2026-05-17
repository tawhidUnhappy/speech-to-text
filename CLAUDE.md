# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running

Three entry points — all use `uv run`, never system `python` or `pip`:

| Script | What it starts |
|--------|---------------|
| `uv run run.py` | API server + Gradio Web UI (opens browser) |
| `uv run run_server.py` | API server only (headless) |
| `uv run run_webui.py` | Gradio Web UI only (API must already be running) |

```bash
uv run run.py                                              # both, browser opens to :8766
uv run run.py --no-browser                                 # both, skip browser
uv run run_server.py --model turbo --port 9000             # API only
uv run run_webui.py --api-url http://192.168.1.10:8765     # UI against remote API
WHISPER_MODEL=medium WHISPER_PORT=8766 uv run run_server.py
```

The isolated env is `.venv/` (Python 3.11, managed by `uv`).

## Architecture

Single FastAPI process. Flow: `run.py` → resolves config → calls `whisper_service.load_model()` → starts uvicorn serving `app.api:app`.

```
run.py                  all-in-one: loads model → uvicorn (daemon thread) → polls /health → Gradio launch
run_server.py           API only: loads model → uvicorn (blocking)
run_webui.py            UI only: Gradio launch against a pre-running API
app/config.py           single source of truth for all resolved settings (HOST, PORT, MODELS_DIR, DEFAULTS, …)
app/whisper_service.py  module-level globals (_model, _device, _fp16); load_model() sets them once at startup
app/api.py              FastAPI routes; all form-param defaults pulled from _D = DEFAULTS (config.json)
webui/app.py            Gradio Blocks UI; create_ui(api_url) → 4 tabs hitting the API via requests
config.json             user-editable; keys starting with "_" are inline comments, stripped by config.py
```

**Config priority (highest → lowest):** CLI flags → env vars → `config.json` → built-in defaults.

`run.py` converts CLI flags into env vars before importing `app.config`, so config.py only needs to check env vars.

## Config system

`app/config.py` exports typed constants read from `config.json` then overridden by env vars:

| Constant | Source keys | Env var |
|----------|-------------|---------|
| `HOST` | `server.host` | `WHISPER_HOST` |
| `PORT` | `server.port` | `WHISPER_PORT` |
| `DEFAULT_MODEL` | `whisper.model` | `WHISPER_MODEL` |
| `DEVICE` | `whisper.device` | `WHISPER_DEVICE` |
| `FP16_MODE` | `whisper.fp16` | `WHISPER_FP16` |
| `MODELS_DIR` | `whisper.download_root` | `WHISPER_DOWNLOAD_ROOT` |
| `LOG_LEVEL` | `logging.level` | `LOG_LEVEL` |
| `DEFAULTS` | `transcription_defaults.*` | — |

`DEFAULTS` is the entire `transcription_defaults` dict (keys with `_` prefix stripped). In `api.py`, every Form parameter default is `_D.get("key", fallback)` where `_D = DEFAULTS`. Change a key in `config.json`, restart — that key's API default changes for all callers automatically. Callers can still override per-request.

`config.json` also contains `_recommended_presets` (inactive reference presets — copy values into `transcription_defaults` to apply them): `fastest`, `highest_accuracy`, `word_level`, `noisy_audio`, `long_form`.

## Isolation contract

Everything stays inside this folder — enforced in code, not just convention:
- **Model weights** → `./models/` passed as `download_root` to `whisper.load_model()`; never `~/.cache/whisper`
- **Temp files** → `./temp/` (uuid-named, deleted in `finally` after every request)
- **Python env** → `.venv/` created by `uv`

`MODELS_DIR` and `TEMP_DIR` are created with `mkdir(parents=True, exist_ok=True)` at import time in `config.py`.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | `{status, model, device, fp16, gpu, vram}` |
| `GET` | `/models` | Lists `.pt` files in `MODELS_DIR` |
| `POST` | `/transcribe` | Full transcription, all params |
| `POST` | `/translate` | Same as transcribe but `task` fixed to `"translate"` |
| `POST` | `/detect-language` | Returns `{language, confidence, all: {lang: prob}}` sorted by confidence |

All file-upload endpoints: multipart form, `file` field required. Uploaded file is saved to `./temp/<uuid><ext>`, processed, then deleted.

**`/transcribe` and `/translate` parameter groups** (all optional, default from `config.json`):
- **core**: `language`, `task`, `output_format` (`json|text|srt|vtt|tsv`), `fp16`
- **quality/search**: `temperature`, `beam_size`, `best_of`, `patience`, `length_penalty`
- **context**: `condition_on_previous_text`, `initial_prompt`, `prefix`
- **word timestamps**: `word_timestamps`, `prepend_punctuations`, `append_punctuations`
- **timestamp control**: `max_initial_timestamp`, `without_timestamps`, `clip_timestamps`
- **filtering**: `no_speech_threshold`, `hallucination_silence_threshold`, `logprob_threshold`, `compression_ratio_threshold`
- **token suppression**: `suppress_tokens`, `suppress_blank`
- **output length**: `sample_len`

JSON response shape: `{text, language, segments[], words[], model, device}`. `words` is a flat list across all segments; non-empty only when `word_timestamps=true`. Each word: `{word, start, end, probability}`.

Plain-text formats (`srt`, `vtt`, `tsv`, `text`) return `PlainTextResponse` directly from `format_output()`.

## whisper_service internals

Module-level globals set once by `load_model()`:
- `_model` — the loaded `whisper.Whisper` instance
- `_device` — `"cuda"` or `"cpu"` (resolved from `DEVICE` config + `torch.cuda.is_available()`)
- `_fp16` — bool; `FP16_MODE="auto"` → True iff `_device=="cuda"`; `"true"`/`"false"` force it

`transcribe()` resolves `use_fp16 = _fp16 if fp16 is None else fp16` — the per-request `fp16` field overrides the session default.

`detect_language()` pads/trims to the first 30 s before probing — Whisper's language detection only uses that window.

`format_output()` converts the raw Whisper result dict to the requested format. SRT/VTT use `HH:MM:SS,mmm` / `HH:MM:SS.mmm`. TSV uses milliseconds for start/end.

## Logging format

```
YYYY-MM-DD HH:MM:SS | LEVEL | [tag] message
```

Tags: `[startup]` (boot/model load), `[request]` (incoming call with file size + lang), `[result]` (lang + duration + inference time + RTF), `[cleanup]` (temp file deleted). RTF > 1.0 → WARNING (inference slower than real-time).

## Adding a new transcription parameter

Three files, always together:
1. `app/whisper_service.py` — add param to `transcribe()` signature and pass it to `model.transcribe()`
2. `app/api.py` — add `Form()` field to **both** `/transcribe` and `/translate` with `_D.get("key", default)` as the Python default
3. `config.json` — add the key under `transcription_defaults` with the recommended value
