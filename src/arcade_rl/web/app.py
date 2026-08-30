"""Serve the ArcadeRL Studio API and dashboard in one local process."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ..api.app import AppSettings, create_app


def create_web_app(
    *,
    registry: Any | None = None,
    job_manager: Any | None = None,
    playback_service: Any | None = None,
    settings: AppSettings | None = None,
) -> Any:
    """Build the local-only API plus the bundled static dashboard."""

    try:
        from fastapi import FastAPI
        from fastapi.responses import FileResponse, RedirectResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("FastAPI is required to serve the ArcadeRL dashboard") from exc

    static_dir = Path(__file__).with_name("static")
    app = create_app(
        registry=registry,
        job_manager=job_manager,
        playback_service=playback_service,
        settings=settings or AppSettings(static_dir=static_dir),
    )
    if not isinstance(app, FastAPI):
        raise RuntimeError("API factory did not return a FastAPI application")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def dashboard_index() -> Any:
        return FileResponse(static_dir / "index.html", media_type="text/html")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard_alias() -> Any:
        return RedirectResponse(url="/", status_code=307)

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the local ArcadeRL Studio dashboard")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        choices=("127.0.0.1", "0.0.0.0"),
        help="bind address; 0.0.0.0 is intended only for loopback-mapped containers",
    )
    parser.add_argument("--port", default=8000, type=int, help="local TCP port")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("uvicorn is required to serve the ArcadeRL dashboard") from exc
    # Keep this explicit in the entry point so a caller cannot accidentally
    # expose the unauthenticated local control plane on all interfaces.
    settings = AppSettings(
        host=args.host,
        port=args.port,
        artifact_root=Path.cwd(),
        static_dir=Path(__file__).with_name("static"),
    )
    uvicorn.run(
        create_web_app(settings=settings),
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


__all__ = ["build_parser", "create_web_app", "main"]
