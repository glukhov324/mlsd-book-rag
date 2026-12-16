from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .service import RequestError, SearchResult, get_service, start
from .ui import build_ui


class QueryIn(BaseModel):
    question: str
    selected_text: str


class PassageOut(BaseModel):
    chunk_id: str
    chapter_id: str
    char_start: int
    char_end: int
    text: str


class AskOut(BaseModel):
    query: str
    chapter_id: str
    sel_start: int
    sel_end: int
    selected_text: str
    passages: list[PassageOut]
    answer: str


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    service = start()
    print(
        f"{service.book_title}: коллекция {service.settings.collection}, "
        f"точек {service.points}",
        flush=True,
    )
    try:
        yield
    finally:
        _POOL.shutdown(wait=False, cancel_futures=True)
        service.close()


_POOL = ThreadPoolExecutor(max_workers=32, thread_name_prefix="ask")
app = FastAPI(title="Поиск по выделению", lifespan=_lifespan)


@app.get("/health")
def health() -> dict[str, str | int]:
    service = get_service()
    return {
        "status": "ok",
        "book": service.book_title,
        "collection": service.settings.collection,
        "points": service.points,
    }


@app.post("/ask", response_model=AskOut)
async def ask(body: QueryIn) -> AskOut:
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            _POOL,
            get_service().answer,
            body.question,
            body.selected_text,
        )
    except RequestError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _ask_out(result)


def _ask_out(result: SearchResult) -> AskOut:
    return AskOut(
        query=result.query,
        chapter_id=result.chapter_id,
        sel_start=result.sel_start,
        sel_end=result.sel_end,
        selected_text=result.selected_text,
        passages=[
            PassageOut(
                chunk_id=piece.chunk_id,
                chapter_id=piece.chapter_id,
                char_start=piece.char_start,
                char_end=piece.char_end,
                text=piece.text,
            )
            for piece in result.passages
        ],
        answer=result.answer or "",
    )


app = gr.mount_gradio_app(app, build_ui(), path="/ui")
