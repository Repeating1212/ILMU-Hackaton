"""Mode-aware Uvicorn server launcher enforcing loopback binding in local_offline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.core.runtime_mode import build_runtime_policy, validate_bind_host


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HR Document Classifier server.")
    parser.add_argument(
        "--mode",
        choices=("local_offline", "demo_sandbox"),
        default=os.getenv("APP_MODE", "local_offline"),
        help="Runtime execution mode.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind host (defaults to 127.0.0.1 in local_offline, 0.0.0.0 in demo_sandbox).",
    )
    parser.add_argument("--port", type=int, default=8000, help="Server listen port.")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload.")
    args = parser.parse_args()

    policy = build_runtime_policy(args.mode)
    bind_host = args.host if args.host is not None else policy.default_bind_host
    validate_bind_host(bind_host, policy.mode)

    os.environ["APP_MODE"] = policy.mode

    import uvicorn

    uvicorn.run(
        "app.main:app",
        app_dir=str(SRC_DIR),
        host=bind_host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
