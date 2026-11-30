"""CLI launcher for the simple local Training Progress Dashboard."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import load_config
from services.training_dashboard import create_training_dashboard_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch a simple local web UI to monitor model training progress."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rtx3070.yaml",
        help="Optional YAML config to read default logs_dir and checkpoints_dir.",
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default=None,
        help="Override logs directory containing training_status.json and training_metrics.json.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default=None,
        help="Override checkpoints directory.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Bind port (default: 8080).",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Automatically open the dashboard in your default browser.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config) if Path(args.config).exists() else None

    logs_dir = args.logs_dir or (cfg.paths.logs_dir if cfg else "outputs/logs")
    checkpoints_dir = args.checkpoints_dir or (cfg.paths.checkpoints_dir if cfg else "checkpoints")
    log_filename = cfg.logging.log_filename if cfg else "behavior_detection.log"

    app = create_training_dashboard_app(
        logs_dir=logs_dir,
        checkpoints_dir=checkpoints_dir,
        log_filename=log_filename,
    )

    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print("AI Behavior Detection - Training Progress Dashboard")
    print("=" * 64)
    print(f"URL             : {url}")
    print(f"Logs Dir        : {Path(logs_dir).resolve()}")
    print(f"Checkpoints Dir : {Path(checkpoints_dir).resolve()}")
    print("Press Ctrl+C to stop.")
    print("=" * 64)

    if args.open_browser:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
