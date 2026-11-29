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


@asynccontextmanager
async def lifespan(_: FastAPI):
    warm_up()  # load (on Vercel: download) the model and open the index before the first request
    get_collection()
    yield


app = FastAPI(title="HDFC MF Facts", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


@app.post("/api/ask")
async def ask(body: Ask):
    if not body.question.strip():
        raise HTTPException(422, "Type a question first.")
    resp = await run_in_threadpool(answer_logged, body.question)
    return resp.to_dict()


@app.get("/api/health")
def health():
    info = json.loads(INDEX_INFO.read_text()) if INDEX_INFO.exists() else {}
    return {"status": "ok" if info else "no_index", "chunks": get_collection().count(),
            "model": settings.groq_model, "index_built": info.get("built_at")}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
