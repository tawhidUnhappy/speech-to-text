import logging
import uuid
from pathlib import Path
from typing import Annotated, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse

from app import whisper_service
from app.config import DEFAULTS, MODELS_DIR, TEMP_DIR

_D = DEFAULTS  # shorthand — all defaults come from config.json

# Punctuation fallbacks — pulled from whisper_service so they stay in sync
_PREPEND = whisper_service._PREPEND_PUNCT
_APPEND  = whisper_service._APPEND_PUNCT

logger = logging.getLogger("api")

app = FastAPI(title="Whisper Speech-to-Text API", version="1.0.0")


@app.get("/")
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    info = whisper_service.get_info()
    return {"status": "ok", **info}


@app.get("/models")
def list_models():
    files = sorted(MODELS_DIR.glob("*.pt"))
    return {"models_dir": str(MODELS_DIR), "downloaded": [f.name for f in files]}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    # ── core ──────────────────────────────────────────────────────────────────
    language: Annotated[Optional[str], Form(description="Source language code (en, ja, ar…). Omit for auto-detect.")] = _D.get("language"),
    task: Annotated[str, Form(description="'transcribe' keeps the source language. 'translate' forces English output.")] = _D.get("task", "transcribe"),
    output_format: Annotated[str, Form(description="Response format: json | text | srt | vtt | tsv")] = "json",
    fp16: Annotated[Optional[bool], Form(description="Force fp16 on/off. Omit to use the auto setting from config.")] = None,
    # ── quality / search ──────────────────────────────────────────────────────
    temperature: Annotated[float, Form(description="0 = greedy (deterministic, recommended). Higher = more creative output.")] = _D.get("temperature", 0),
    beam_size: Annotated[Optional[int], Form(description="Beam search width. Higher = more accurate, slower. Set to 1 to disable.")] = _D.get("beam_size", 5),
    best_of: Annotated[Optional[int], Form(description="Candidates considered when temperature > 0.")] = _D.get("best_of", 5),
    patience: Annotated[Optional[float], Form(description="Beam search patience factor. Higher explores more at the cost of speed.")] = _D.get("patience"),
    length_penalty: Annotated[Optional[float], Form(description="Token length penalty for beam search. Omit for simple length normalization.")] = _D.get("length_penalty"),
    # ── context / prompting ───────────────────────────────────────────────────
    condition_on_previous_text: Annotated[bool, Form(description="Feed prior segment output as context. Improves coherence; disable if the model loops.")] = _D.get("condition_on_previous_text", True),
    initial_prompt: Annotated[Optional[str], Form(description="Text to prime style/vocabulary. Acts as prior context; does NOT appear in output.")] = _D.get("initial_prompt"),
    prefix: Annotated[Optional[str], Form(description="Text to prefix the current window's output. Unlike initial_prompt, this DOES appear in the output.")] = _D.get("prefix"),
    # ── word-level timestamps ─────────────────────────────────────────────────
    word_timestamps: Annotated[bool, Form(description="Include per-word start time, end time, and probability in the response.")] = _D.get("word_timestamps", False),
    prepend_punctuations: Annotated[str, Form(description="Punctuation chars merged with the NEXT word when word_timestamps=true.")] = _D.get("prepend_punctuations", _PREPEND),
    append_punctuations: Annotated[str, Form(description="Punctuation chars merged with the PREVIOUS word when word_timestamps=true.")] = _D.get("append_punctuations", _APPEND),
    # ── timestamp control ─────────────────────────────────────────────────────
    max_initial_timestamp: Annotated[float, Form(description="Cap on the first predicted timestamp (seconds). Prevents wrong large initial offsets.")] = _D.get("max_initial_timestamp", 1.0),
    without_timestamps: Annotated[bool, Form(description="Decode without timestamp tokens. Faster, but segments will have no time information.")] = _D.get("without_timestamps", False),
    clip_timestamps: Annotated[str, Form(description="Process only a slice of the audio. Comma-separated start,end pairs in seconds. '30,60' = only 30-60s. '0' = full file.")] = _D.get("clip_timestamps", "0"),
    # ── silence / hallucination filtering ─────────────────────────────────────
    no_speech_threshold: Annotated[float, Form(description="Segments where no-speech probability exceeds this are skipped as silence.")] = _D.get("no_speech_threshold", 0.6),
    hallucination_silence_threshold: Annotated[Optional[float], Form(description="Skip silent gaps longer than this (seconds) near suspected hallucinations. Requires word_timestamps=true.")] = _D.get("hallucination_silence_threshold"),
    logprob_threshold: Annotated[float, Form(description="Segments with avg log-probability below this are retried at higher temperature.")] = _D.get("logprob_threshold", -1.0),
    compression_ratio_threshold: Annotated[float, Form(description="Segments with gzip compression ratio above this are retried (high ratio = repetitive/looping output).")] = _D.get("compression_ratio_threshold", 2.4),
    # ── token suppression ─────────────────────────────────────────────────────
    suppress_tokens: Annotated[str, Form(description="Comma-separated token IDs to suppress. '-1' suppresses most special chars except common punctuation.")] = _D.get("suppress_tokens", "-1"),
    suppress_blank: Annotated[bool, Form(description="Suppress blank outputs at the start of each segment.")] = _D.get("suppress_blank", True),
    # ── output length ─────────────────────────────────────────────────────────
    sample_len: Annotated[Optional[int], Form(description="Max tokens to decode per segment. Omit to use the model default (context length / 2).")] = _D.get("sample_len"),
):
    audio_path = await _save_upload(file)
    try:
        result = whisper_service.transcribe(
            audio_path,
            language=language or None,
            task=task,
            fp16=fp16,
            temperature=temperature,
            beam_size=beam_size,
            best_of=best_of,
            patience=patience,
            length_penalty=length_penalty,
            condition_on_previous_text=condition_on_previous_text,
            initial_prompt=initial_prompt,
            prefix=prefix,
            word_timestamps=word_timestamps,
            prepend_punctuations=prepend_punctuations,
            append_punctuations=append_punctuations,
            max_initial_timestamp=max_initial_timestamp,
            without_timestamps=without_timestamps,
            clip_timestamps=clip_timestamps,
            no_speech_threshold=no_speech_threshold,
            hallucination_silence_threshold=hallucination_silence_threshold,
            logprob_threshold=logprob_threshold,
            compression_ratio_threshold=compression_ratio_threshold,
            suppress_tokens=suppress_tokens,
            suppress_blank=suppress_blank,
            sample_len=sample_len,
        )

        formatted = whisper_service.format_output(result, output_format, word_timestamps=word_timestamps)
        if output_format in ("srt", "vtt", "tsv", "text"):
            return PlainTextResponse(content=formatted)

        info = whisper_service.get_info()
        return JSONResponse({
            "text": result["text"].strip(),
            "language": result["language"],
            "segments": result.get("segments", []),
            "words": _extract_words(result) if word_timestamps else [],
            "model": info["model"],
            "device": info["device"],
        })
    finally:
        _cleanup(audio_path)


@app.post("/translate")
async def translate(
    file: UploadFile = File(...),
    # ── core ──────────────────────────────────────────────────────────────────
    language: Annotated[Optional[str], Form(description="Source language (auto-detected if omitted)")] = _D.get("language"),
    output_format: Annotated[str, Form(description="json | text | srt | vtt | tsv")] = "json",
    fp16: Annotated[Optional[bool], Form(description="Force fp16 on/off. Omit to use auto.")] = None,
    # ── quality / search ──────────────────────────────────────────────────────
    temperature: Annotated[float, Form()] = _D.get("temperature", 0),
    beam_size: Annotated[Optional[int], Form()] = _D.get("beam_size", 5),
    best_of: Annotated[Optional[int], Form()] = _D.get("best_of", 5),
    patience: Annotated[Optional[float], Form()] = _D.get("patience"),
    length_penalty: Annotated[Optional[float], Form()] = _D.get("length_penalty"),
    # ── context / prompting ───────────────────────────────────────────────────
    condition_on_previous_text: Annotated[bool, Form()] = _D.get("condition_on_previous_text", True),
    initial_prompt: Annotated[Optional[str], Form()] = _D.get("initial_prompt"),
    prefix: Annotated[Optional[str], Form()] = _D.get("prefix"),
    # ── word-level timestamps ─────────────────────────────────────────────────
    word_timestamps: Annotated[bool, Form(description="Include per-word timestamps.")] = _D.get("word_timestamps", False),
    prepend_punctuations: Annotated[str, Form()] = _D.get("prepend_punctuations", _PREPEND),
    append_punctuations: Annotated[str, Form()] = _D.get("append_punctuations", _APPEND),
    # ── timestamp control ─────────────────────────────────────────────────────
    clip_timestamps: Annotated[str, Form(description="Process only part of audio, e.g. '30,60'")] = _D.get("clip_timestamps", "0"),
    without_timestamps: Annotated[bool, Form()] = _D.get("without_timestamps", False),
    # ── filtering ─────────────────────────────────────────────────────────────
    no_speech_threshold: Annotated[float, Form()] = _D.get("no_speech_threshold", 0.6),
    hallucination_silence_threshold: Annotated[Optional[float], Form()] = _D.get("hallucination_silence_threshold"),
    logprob_threshold: Annotated[float, Form()] = _D.get("logprob_threshold", -1.0),
    compression_ratio_threshold: Annotated[float, Form()] = _D.get("compression_ratio_threshold", 2.4),
    # ── token suppression ─────────────────────────────────────────────────────
    suppress_tokens: Annotated[str, Form()] = _D.get("suppress_tokens", "-1"),
    suppress_blank: Annotated[bool, Form()] = _D.get("suppress_blank", True),
    # ── output length ─────────────────────────────────────────────────────────
    sample_len: Annotated[Optional[int], Form()] = _D.get("sample_len"),
):
    audio_path = await _save_upload(file)
    try:
        result = whisper_service.transcribe(
            audio_path,
            language=language or None,
            task="translate",
            fp16=fp16,
            temperature=temperature,
            beam_size=beam_size,
            best_of=best_of,
            patience=patience,
            length_penalty=length_penalty,
            condition_on_previous_text=condition_on_previous_text,
            initial_prompt=initial_prompt,
            prefix=prefix,
            word_timestamps=word_timestamps,
            prepend_punctuations=prepend_punctuations,
            append_punctuations=append_punctuations,
            clip_timestamps=clip_timestamps,
            without_timestamps=without_timestamps,
            no_speech_threshold=no_speech_threshold,
            hallucination_silence_threshold=hallucination_silence_threshold,
            logprob_threshold=logprob_threshold,
            compression_ratio_threshold=compression_ratio_threshold,
            suppress_tokens=suppress_tokens,
            suppress_blank=suppress_blank,
            sample_len=sample_len,
        )

        formatted = whisper_service.format_output(result, output_format, word_timestamps=word_timestamps)
        if output_format in ("srt", "vtt", "tsv", "text"):
            return PlainTextResponse(content=formatted)

        info = whisper_service.get_info()
        return JSONResponse({
            "text": result["text"].strip(),
            "source_language": result["language"],
            "target_language": "en",
            "segments": result.get("segments", []),
            "words": _extract_words(result) if word_timestamps else [],
            "model": info["model"],
            "device": info["device"],
        })
    finally:
        _cleanup(audio_path)


@app.post("/detect-language")
async def detect_language(file: UploadFile = File(...)):
    audio_path = await _save_upload(file)
    try:
        return whisper_service.detect_language(audio_path)
    finally:
        _cleanup(audio_path)


async def _save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "audio").suffix or ".wav"
    dest = TEMP_DIR / f"{uuid.uuid4()}{suffix}"
    content = await file.read()
    dest.write_bytes(content)
    return dest


def _cleanup(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        logger.info(f"[cleanup] Temp file deleted: {path.name}")
    except Exception as e:
        logger.warning(f"[cleanup] Could not delete {path}: {e}")


def _extract_words(result: dict) -> list:
    words = []
    for seg in result.get("segments", []):
        words.extend(seg.get("words", []))
    return words
