#!/usr/bin/env python3
"""
Start only the Whisper API server.

Usage:
    uv run run_server.py
    uv run run_server.py --model large-v3 --port 8765
    WHISPER_MODEL=medium uv run run_server.py
"""

import argparse
import logging
import os


def setup_logging(level: str) -> None:
    fmt = "%(asctime)s | %(levelname)-5s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(level=getattr(logging, level, logging.INFO), format=fmt, datefmt=datefmt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper Speech-to-Text API server")
    parser.add_argument("--model",     default=None, help="Whisper model (e.g. large-v3, medium, small)")
    parser.add_argument("--host",      default=None, help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port",      type=int, default=None, help="Bind port (default: 8765)")
    parser.add_argument("--log-level", default=None, help="LOG_LEVEL override (DEBUG, INFO, WARNING)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.model:
        os.environ["WHISPER_MODEL"] = args.model
    if args.host:
        os.environ["WHISPER_HOST"] = args.host
    if args.port:
        os.environ["WHISPER_PORT"] = str(args.port)
    if args.log_level:
        os.environ["LOG_LEVEL"] = args.log_level.upper()

    from app.config import DEFAULT_MODEL, HOST, LOG_LEVEL, PORT

    setup_logging(LOG_LEVEL)
    logger = logging.getLogger("run_server")

    logger.info("[startup] Loading Whisper model — this may take a moment on first run")
    from app import whisper_service
    whisper_service.load_model(DEFAULT_MODEL)

    logger.info(f"[startup] API ready at http://{HOST}:{PORT}")
    logger.info("[startup] Endpoints: GET /health  GET /models  POST /transcribe  POST /translate  POST /detect-language")

    import uvicorn
    uvicorn.run("app.api:app", host=HOST, port=PORT, log_level=LOG_LEVEL.lower())


if __name__ == "__main__":
    main()
