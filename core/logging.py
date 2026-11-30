"""Centralized logging with automatic RTSP/URL credential redaction."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from utils.privacy import redact_text_credentials


class CredentialRedactionFilter(logging.Filter):
    """Sanitize any credentials embedded in URLs before writing log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text_credentials(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_text_credentials(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_text_credentials(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
        return True


def setup_logging(
    level: str = "INFO",
    log_dir: str | Path | None = None,
    log_filename: str = "behavior_detection.log",
    log_to_file: bool = True,
) -> logging.Logger:
    """Configure root logging with console and optional file output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear previously attached handlers created by setup_logging to avoid duplicates
    for existing in list(root_logger.handlers):
        if getattr(existing, "_behavior_detection_handler", False):
            root_logger.removeHandler(existing)
            existing.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    redaction_filter = CredentialRedactionFilter()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redaction_filter)
    console_handler._behavior_detection_handler = True  # type: ignore[attr-defined]
    root_logger.addHandler(console_handler)

    if log_to_file and log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / log_filename, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redaction_filter)
        file_handler._behavior_detection_handler = True  # type: ignore[attr-defined]
        root_logger.addHandler(file_handler)

    return logging.getLogger("behavior_detection")


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with credential redaction applied."""
    logger = logging.getLogger(name)
    if not any(isinstance(f, CredentialRedactionFilter) for f in logger.filters):
        logger.addFilter(CredentialRedactionFilter())
    return logger
