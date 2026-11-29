"""Vercel entry point: exposes the FastAPI app as a single Python function.

vercel.json rewrites every path here; FastAPI still sees the original path.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `app` and `rag` importable

from app.main import app  # noqa: E402,F401
