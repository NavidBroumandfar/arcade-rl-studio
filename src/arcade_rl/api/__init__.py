"""Local HTTP API for ArcadeRL Studio.

The API deliberately depends on small injected registry and job-manager seams.
The concrete SQLite registry and subprocess runner can evolve independently of
the transport layer and are never exposed as arbitrary shell execution.
"""

from .app import create_app

__all__ = ["create_app"]
