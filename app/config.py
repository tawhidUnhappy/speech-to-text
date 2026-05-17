import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load config.json — all values can be overridden by env vars or CLI args
_cfg_path = BASE_DIR / "config.json"
_cfg: dict = {}
if _cfg_path.exists():
    with open(_cfg_path) as f:
        _cfg = json.load(f)

def _get(keys: list[str], env_var: str, default):
    """Read from config.json first, then override with env var if set."""
    val = _cfg
    for k in keys:
        val = val.get(k, {}) if isinstance(val, dict) else {}
    val = val if val != {} else default
    env = os.environ.get(env_var)
    return env if env is not None else val


# Server
HOST: str = _get(["server", "host"], "WHISPER_HOST", "0.0.0.0")
PORT: int = int(_get(["server", "port"], "WHISPER_PORT", 8765))

# Whisper
DEFAULT_MODEL: str = _get(["whisper", "model"], "WHISPER_MODEL", "large-v3")
DEVICE: str = _get(["whisper", "device"], "WHISPER_DEVICE", "auto")   # "auto", "cuda", "cpu"
FP16_MODE: str = _get(["whisper", "fp16"], "WHISPER_FP16", "auto")   # "auto", "true", "false"
_raw_root = _get(["whisper", "download_root"], "WHISPER_DOWNLOAD_ROOT", "models")
MODELS_DIR: Path = BASE_DIR / _raw_root if not Path(_raw_root).is_absolute() else Path(_raw_root)

# Transcription defaults (used when request doesn't supply a value).
# Keys starting with "_" are comments/metadata in the JSON — strip them out.
DEFAULTS: dict = {
    k: v
    for k, v in _cfg.get("transcription_defaults", {}).items()
    if not k.startswith("_")
}

# Web UI
WEBUI_PORT: int = int(_get(["webui", "port"], "WEBUI_PORT", 8766))
WEBUI_API_URL: str = _get(["webui", "api_url"], "WEBUI_API_URL", "http://127.0.0.1:8765")

# Logging
LOG_LEVEL: str = _get(["logging", "level"], "LOG_LEVEL", "INFO").upper()

# Runtime dirs
TEMP_DIR: Path = BASE_DIR / "temp"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
