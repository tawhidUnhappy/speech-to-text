#!/usr/bin/env python3
"""
Start only the Gradio web UI. The API server must already be running.

Usage:
    uv run run_webui.py
    uv run run_webui.py --port 8766 --api-url http://127.0.0.1:8765
    WEBUI_PORT=8080 uv run run_webui.py
"""

import argparse
import logging
import os


def setup_logging(level: str) -> None:
    fmt = "%(asctime)s | %(levelname)-5s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(level=getattr(logging, level, logging.INFO), format=fmt, datefmt=datefmt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper Web UI")
    parser.add_argument("--port",       type=int, default=None, help="Web UI port (default: 8766)")
    parser.add_argument("--api-url",    default=None, help="API base URL (default: http://127.0.0.1:8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    parser.add_argument("--log-level",  default=None, help="LOG_LEVEL override (DEBUG, INFO, WARNING)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.port:
        os.environ["WEBUI_PORT"] = str(args.port)
    if args.api_url:
        os.environ["WEBUI_API_URL"] = args.api_url
    if args.log_level:
        os.environ["LOG_LEVEL"] = args.log_level.upper()

    from app.config import LOG_LEVEL, WEBUI_API_URL, WEBUI_PORT

    setup_logging(LOG_LEVEL)
    logger = logging.getLogger("run_webui")

    logger.info(f"[startup] Connecting to API at {WEBUI_API_URL}")
    logger.info(f"[startup] Launching Web UI on http://127.0.0.1:{WEBUI_PORT}")

    from webui.app import create_ui
    demo = create_ui(WEBUI_API_URL)
    demo.launch(
        server_port=WEBUI_PORT,
        inbrowser=not args.no_browser,
        theme="soft",
    )


if __name__ == "__main__":
    main()
