"""
Content Pipeline Web Application (Flask + Gunicorn)
---------------------------------------------------
Accepts a topic or URL and orchestrates a multi-step AI pipeline to output a
structured content package:
  - 1 Markdown Blog Post
  - 5 Tweets (<= 280 characters each)
  - 1 LinkedIn Post
  - 1 Facebook Post

Exposes both a web UI (GET /) and a JSON REST API (POST /api/generate, GET /healthz).
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from pipeline import (
    PipelineError,
    PipelineValidationError,
    load_api_key,
    run_content_pipeline,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_FILE = BASE_DIR / "logs" / "app.log"

# Load .env before reading configuration values
env_file = BASE_DIR / ".env"
if env_file.is_file():
    load_dotenv(env_file, override=False)


def configure_logging(
    level: str | None = None,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """
    Configure structured console + rotating file logging under logs/app.log.

    Safe to call multiple times without duplicating handlers.
    """
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    raw_log_path = log_file or os.getenv("LOG_FILE", "").strip() or DEFAULT_LOG_FILE
    log_path = Path(raw_log_path)
    if not log_path.is_absolute():
        log_path = BASE_DIR / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger("content_pipeline")
    root_logger.setLevel(numeric_level)
    root_logger.propagate = False

    for existing in list(root_logger.handlers):
        root_logger.removeHandler(existing)
        existing.close()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=1_048_576,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    return root_logger


app_logger = configure_logging()
logger = logging.getLogger("content_pipeline.app")

app = Flask(__name__)


def _is_api_key_configured() -> bool:
    """Return True if GEMINI_API_KEY is present."""
    key = load_api_key()
    return bool(key)


@app.get("/")
def index() -> str:
    """Render the interactive Content Pipeline web dashboard."""
    return render_template(
        "index.html",
        api_configured=_is_api_key_configured(),
    )


@app.get("/healthz")
def healthz():
    """Health check endpoint for monitoring and deployment probes."""
    return jsonify(
        {
            "status": "ok",
            "service": "content-pipeline",
            "api_configured": _is_api_key_configured(),
        }
    )


@app.post("/api/generate")
def api_generate():
    """
    Generate a full content package from a topic or URL.

    Request JSON:
      {
        "input": "Topic or https://...",
        "audience": "Optional target audience",
        "tone": "Optional writing tone"
      }
    """
    started_at = time.perf_counter()
    payload: Any = request.get_json(silent=True)

    if not isinstance(payload, dict):
        logger.warning("Rejected /api/generate request with invalid or missing JSON body")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Request body must be valid JSON containing an 'input' field.",
                }
            ),
            400,
        )

    raw_input = payload.get("input")
    if raw_input is None:
        raw_input = payload.get("topic") or payload.get("url") or ""

    audience = str(payload.get("audience") or "Professionals and curious readers")
    tone = str(payload.get("tone") or "clear, insightful, and practical")

    try:
        package = run_content_pipeline(
            raw_input,
            audience=audience,
            tone=tone,
        )
    except PipelineValidationError as exc:
        logger.warning("Validation error on /api/generate: %s", exc)
        return jsonify({"success": False, "error": exc.user_message}), exc.status_code
    except PipelineError as exc:
        logger.error("Pipeline error on /api/generate: %s", exc)
        return jsonify({"success": False, "error": exc.user_message}), exc.status_code
    except Exception:
        logger.exception("Unexpected unhandled error in /api/generate")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "An unexpected server error occurred. Check logs/app.log for details.",
                }
            ),
            500,
        )

    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    logger.info(
        "Generated content package in %dms (input_type=%s, models=%s)",
        elapsed_ms,
        package.input_type,
        package.models_used,
    )

    return jsonify(
        {
            "success": True,
            "elapsed_ms": elapsed_ms,
            "package": package.to_dict(),
        }
    )


@app.errorhandler(HTTPException)
def handle_http_exception(exc: HTTPException):
    """Return structured JSON for HTTP errors on API routes."""
    if request.path.startswith("/api/"):
        return (
            jsonify(
                {
                    "success": False,
                    "error": exc.description or "HTTP request error.",
                }
            ),
            exc.code or 500,
        )
    return exc


@app.errorhandler(Exception)
def handle_unexpected_exception(exc: Exception):
    """Catch-all handler preventing raw tracebacks from leaking to clients."""
    logger.exception("Unhandled Flask exception: %s", exc)
    if request.path.startswith("/api/"):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Internal server error. Check logs/app.log for details.",
                }
            ),
            500,
        )
    return "Internal server error. Please check logs/app.log.", 500


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.getenv("PORT", "5000").strip()
    try:
        port = int(raw_port)
        if not (1 <= port <= 65535):
            raise ValueError("Port out of range")
    except ValueError:
        logger.warning("Invalid PORT=%r; defaulting to 5000", raw_port)
        port = 5000

    debug_mode = os.getenv("FLASK_DEBUG", "false").strip().lower() in {"1", "true", "yes"}
    logger.info("Starting Content Pipeline server on http://%s:%d", host, port)
    app.run(host=host, port=port, debug=debug_mode)
