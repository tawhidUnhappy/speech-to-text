import logging
import time
from pathlib import Path
from typing import Any

import torch
import whisper

from app.config import DEFAULT_MODEL, DEVICE, FP16_MODE, MODELS_DIR

logger = logging.getLogger("whisper_service")

_model: whisper.Whisper | None = None
_loaded_model_name: str = ""
_device: str = ""
_fp16: bool = False

_PREPEND_PUNCT = "\"'‘¿([{-"
_APPEND_PUNCT  = "\"'.。,，!！?？:：”’)]}、"


def _detect_device() -> tuple[str, str, str]:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return "cuda", gpu_name, f"{vram_gb:.1f} GB"
    return "cpu", "", ""


def load_model(model_name: str = DEFAULT_MODEL) -> None:
    global _model, _loaded_model_name, _device, _fp16

    auto_device, gpu_name, vram = _detect_device()
    _device = auto_device if DEVICE == "auto" else DEVICE
    _fp16 = (_device == "cuda") if FP16_MODE == "auto" else FP16_MODE.lower() == "true"

    if _device == "cuda":
        logger.info(f"[startup] Device: CUDA ({gpu_name}) | VRAM: {vram}")
    else:
        logger.warning("[startup] No GPU detected — running on CPU (expect slower inference)")

    logger.info(f"[startup] Loading model: {model_name} | fp16: {'ON' if _fp16 else 'OFF'} | dir: {MODELS_DIR}")
    t0 = time.time()
    _model = whisper.load_model(model_name, device=_device, download_root=str(MODELS_DIR))
    _loaded_model_name = model_name
    logger.info(f"[startup] Model ready: {model_name} | Loaded in {time.time() - t0:.1f}s")


def get_model() -> whisper.Whisper:
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _model


def get_info() -> dict[str, Any]:
    return {
        "model":  _loaded_model_name,
        "device": _device,
        "fp16":   _fp16,
        "gpu":    torch.cuda.get_device_name(0) if _device == "cuda" else None,
        "vram":   f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB" if _device == "cuda" else None,
    }


def transcribe(
    audio_path: Path,
    language: str | None = None,
    task: str = "transcribe",
    fp16: bool | None = None,
    temperature: float | list[float] = 0,
    best_of: int | None = 5,
    beam_size: int | None = 5,
    patience: float | None = None,
    length_penalty: float | None = None,
    condition_on_previous_text: bool = True,
    initial_prompt: str | None = None,
    prefix: str | None = None,
    word_timestamps: bool = False,
    prepend_punctuations: str = _PREPEND_PUNCT,
    append_punctuations: str = _APPEND_PUNCT,
    max_initial_timestamp: float = 1.0,
    without_timestamps: bool = False,
    logprob_threshold: float = -1.0,
    no_speech_threshold: float = 0.6,
    compression_ratio_threshold: float = 2.4,
    hallucination_silence_threshold: float | None = None,
    suppress_tokens: str = "-1",
    suppress_blank: bool = True,
    sample_len: int | None = None,
    clip_timestamps: str = "0",
) -> dict[str, Any]:
    model = get_model()
    use_fp16 = _fp16 if fp16 is None else fp16

    size_mb = audio_path.stat().st_size / 1024**2
    clip_info = f" | clip={clip_timestamps}" if clip_timestamps != "0" else ""
    logger.info(f"[request] task={task} | file={audio_path.name} | size={size_mb:.1f} MB | lang={language or 'auto'}{clip_info}")

    t0 = time.time()
    result = model.transcribe(
        str(audio_path),
        language=language,
        task=task,
        fp16=use_fp16,
        temperature=temperature,
        best_of=best_of,
        beam_size=beam_size,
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
        logprob_threshold=logprob_threshold,
        no_speech_threshold=no_speech_threshold,
        compression_ratio_threshold=compression_ratio_threshold,
        hallucination_silence_threshold=hallucination_silence_threshold,
        suppress_tokens=suppress_tokens,
        suppress_blank=suppress_blank,
        sample_len=sample_len,
        clip_timestamps=clip_timestamps,
    )
    elapsed = time.time() - t0

    duration = result.get("segments", [{}])[-1].get("end", 0) if result.get("segments") else 0
    rtf = elapsed / duration if duration > 0 else 0
    logger.info(f"[result] lang={result['language']} | duration={duration:.1f}s | inference={elapsed:.1f}s | RTF={rtf:.2f}")
    if rtf > 1.0:
        logger.warning(f"[result] RTF={rtf:.2f} > 1.0 — inference slower than real-time")

    return result


def detect_language(audio_path: Path) -> dict[str, Any]:
    model = get_model()
    logger.info(f"[request] detect-language | file={audio_path.name}")
    audio = whisper.pad_or_trim(whisper.load_audio(str(audio_path)))
    mel = whisper.log_mel_spectrogram(audio).to(model.device)
    _, probs = model.detect_language(mel)
    top_lang = max(probs, key=probs.get)
    confidence = probs[top_lang]
    logger.info(f"[result] detected={top_lang} | confidence={confidence:.3f}")
    return {
        "language":   top_lang,
        "confidence": round(confidence, 4),
        "all": {k: round(v, 4) for k, v in sorted(probs.items(), key=lambda x: -x[1])},
    }


def format_output(result: dict[str, Any], output_format: str, word_timestamps: bool = False) -> str | dict:
    segments = result.get("segments", [])
    if output_format == "text":
        return result["text"].strip()
    if output_format == "json":
        return result
    if output_format == "srt":
        return _to_srt(segments, word_timestamps)
    if output_format == "vtt":
        return _to_vtt(segments, word_timestamps)
    if output_format == "tsv":
        return _to_tsv(segments, word_timestamps)
    return result


def _fmt_srt(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt(seconds: float) -> str:
    return _fmt_srt(seconds).replace(",", ".")


def _build_entries(segments: list, word_level: bool) -> list[tuple[float, float, str]]:
    if word_level:
        return [
            (w["start"], w["end"], w["word"].strip())
            for seg in segments
            for w in seg.get("words", [])
            if w.get("word", "").strip()
        ]
    return [
        (seg["start"], seg["end"], seg["text"].strip())
        for seg in segments
        if seg.get("text", "").strip()
    ]


def _to_srt(segments: list, word_level: bool = False) -> str:
    lines = []
    for i, (start, end, text) in enumerate(_build_entries(segments, word_level), 1):
        lines += [str(i), f"{_fmt_srt(start)} --> {_fmt_srt(end)}", text, ""]
    return "\n".join(lines)


def _to_vtt(segments: list, word_level: bool = False) -> str:
    lines = ["WEBVTT", ""]
    for start, end, text in _build_entries(segments, word_level):
        lines += [f"{_fmt_vtt(start)} --> {_fmt_vtt(end)}", text, ""]
    return "\n".join(lines)


def _to_tsv(segments: list, word_level: bool = False) -> str:
    lines = ["start\tend\ttext"]
    for start, end, text in _build_entries(segments, word_level):
        lines.append(f"{int(start * 1000)}\t{int(end * 1000)}\t{text}")
    return "\n".join(lines)
