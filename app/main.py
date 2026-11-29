"""FastAPI app: JSON API + the chat page.

    uvicorn app.main:app --reload --port 8000
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.config import settings
from rag.embedder import warm_up
from rag.phase3_embedding import INDEX_INFO, get_collection
from rag.pipeline import MAX_QUESTION_CHARS, answer_logged

STATIC = Path(__file__).parent / "static"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


log = logging.getLogger("mf_faq")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load (on Vercel: download) the model and open the index before the first request.
    # A failure here is logged, not fatal: requests retry the load and /api/health reports it.
    try:
        warm_up()
        get_collection()
    except Exception:
        log.exception("warm-up failed")
    yield


app = FastAPI(title="HDFC MF Facts", lifespan=lifespan)


class Context(BaseModel):
    scheme: str | None = Field(default=None, max_length=80)
    field: str | None = Field(default=None, max_length=40)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    context: Context | None = None  # fund + fact of the previous answer, for follow-ups


@app.post("/api/ask")
async def ask(body: Ask):
    if not body.question.strip():
        raise HTTPException(422, "Type a question first.")
    context = body.context.model_dump() if body.context else None
    resp = await run_in_threadpool(answer_logged, body.question, context)
    return resp.to_dict()


@app.get("/api/health")
def health():
    info = json.loads(INDEX_INFO.read_text()) if INDEX_INFO.exists() else {}
    out = {"status": "ok" if info else "no_index", "model": settings.groq_model,
           "index_built": info.get("built_at"), "groq_key_set": bool(settings.groq_api_key)}
    try:
        warm_up()
        out["chunks"] = get_collection().count()
    except Exception as exc:  # report the failure instead of a bare 500
        log.exception("health check failed")
        out.update(status="error", error=f"{type(exc).__name__}: {exc}")
    return out


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
