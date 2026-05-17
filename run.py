#!/usr/bin/env python3
"""
Usage:
    uv run run.py
    uv run run.py --model large-v3 --port 8765
    WHISPER_MODEL=medium uv run run.py

Environment variables:
    WHISPER_MODEL   Model to load (default: large-v3)
    WHISPER_HOST    Bind host (default: 0.0.0.0)
    WHISPER_PORT    Bind port (default: 8765)
    WEBUI_PORT      Gradio UI port (default: 8766)
    LOG_LEVEL       Logging verbosity (default: INFO)
"""

import argparse
import logging
import os
import threading
import time

import requests


def setup_logging(level: str) -> None:
    fmt = "%(asctime)s | %(levelname)-5s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(level=getattr(logging, level, logging.INFO), format=fmt, datefmt=datefmt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper Speech-to-Text API + Web UI")
    parser.add_argument("--model",       default=None, help="Whisper model (e.g. large-v3, medium, small)")
    parser.add_argument("--host",        default=None, help="API bind host (default: 0.0.0.0)")
    parser.add_argument("--port",        type=int, default=None, help="API bind port (default: 8765)")
    parser.add_argument("--webui-port",  type=int, default=None, help="Gradio UI port (default: 8766)")
    parser.add_argument("--log-level",   default=None, help="LOG_LEVEL override (DEBUG, INFO, WARNING)")
    parser.add_argument("--no-browser",  action="store_true", help="Do not open the browser automatically")
    return parser.parse_args()


def _start_uvicorn(host: str, port: int, log_level: str) -> None:
    import uvicorn
    uvicorn.run("app.api:app", host=host, port=port, log_level=log_level.lower())


def _wait_for_api(url: str, timeout: int = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> None:
    args = parse_args()

    if args.model:
        os.environ["WHISPER_MODEL"] = args.model
    if args.host:
        os.environ["WHISPER_HOST"] = args.host
    if args.port:
        os.environ["WHISPER_PORT"] = str(args.port)
    if args.webui_port:
        os.environ["WEBUI_PORT"] = str(args.webui_port)
    if args.log_level:
        os.environ["LOG_LEVEL"] = args.log_level.upper()

    from app.config import DEFAULT_MODEL, HOST, LOG_LEVEL, PORT, WEBUI_API_URL, WEBUI_PORT

    setup_logging(LOG_LEVEL)
    logger = logging.getLogger("run")

    logger.info("[startup] Loading Whisper model — this may take a moment on first run")
    from app import whisper_service
    whisper_service.load_model(DEFAULT_MODEL)

    logger.info(f"[startup] Starting API server on http://{HOST}:{PORT}")
    api_thread = threading.Thread(
        target=_start_uvicorn,
        args=(HOST, PORT, LOG_LEVEL),
        daemon=True,
    )
    api_thread.start()

    health_url = f"http://127.0.0.1:{PORT}/health"
    logger.info("[startup] Waiting for API to become ready …")
    if not _wait_for_api(health_url):
        logger.error("[startup] API did not start within 30 s — aborting")
        raise SystemExit(1)
    logger.info(f"[startup] API ready at {WEBUI_API_URL}")

    from webui.app import create_ui
    demo = create_ui(WEBUI_API_URL)

    logger.info(f"[startup] Launching Web UI on http://127.0.0.1:{WEBUI_PORT}")
    demo.launch(
        server_port=WEBUI_PORT,
        inbrowser=not args.no_browser,
        theme="soft",
    )


if __name__ == "__main__":
    main()
