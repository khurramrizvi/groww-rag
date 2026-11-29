"""Vercel entry point: exposes the FastAPI app as a single Python function.

vercel.json rewrites every path here; FastAPI still sees the original path.
If the app fails to import, a minimal app reports the error (type and message only)
instead of Vercel's generic FUNCTION_INVOCATION_FAILED.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `app` and `rag` importable

try:
    from app.main import app  # noqa: F401
except Exception as exc:  # pragma: no cover - deployment diagnostics only
    import traceback

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    traceback.print_exc()  # full detail goes to Vercel's function logs
    _error = f"{type(exc).__name__}: {exc}"
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    def startup_failed(path: str):
        return JSONResponse({"status": "startup_failed", "error": _error}, status_code=503)
