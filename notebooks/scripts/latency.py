from __future__ import annotations

import json
import os
import time
import urllib.error
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from .anti_spoiler import (
    BOOKS,
    BRANCH_K,
    CANDIDATE_POOL,
    EMBEDDING,
    RRF_WEIGHTS,
    _finish,
    _slice,
    _text,
)
from .chunking import Chapter, load_epub_chapters
from .generation import ANSWER_SYSTEM, ANSWER_TEMPERATURE, _normalize, _user_message
from .openrouter import StatusError, iter_chat_lines
from .retrieval import (
    API_DENSE_MODELS,
    TOP_K,
    ApiReranker,
    RerankSpec,
    Retrieved,
    collection_name,
    open_embedder,
    qdrant_client,
    search,
)
from .rewrite import rewrite_query

MODEL = "deepseek/deepseek-v4.1-flash-1017"
RERANKER = "voyageai/rerank-3-lite"
MAX_TOKENS = 1024


def _notebooks_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def evaluate() -> list[dict[str, Any]]:
    """ttft_ms и e2e_ms DeepSeek на 100 вопросах, поиск с обрезкой по sel_end."""
    return _run(rewrite=True)


def evaluate_without_rewrite() -> list[dict[str, Any]]:
    """ttft_ms и e2e_ms без рерайта: один поиск, реранк до 10, обрезка по sel_end."""
    return _run(rewrite=False)


def _run(*, rewrite: bool) -> list[dict[str, Any]]:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    spec = next(item for item in API_DENSE_MODELS if item.name == EMBEDDING)
    embedder = open_embedder(spec)
    reranker = ApiReranker(RerankSpec(RERANKER, api=True))
    client = qdrant_client()
    notebooks_dir = _notebooks_dir()
    path = _cache_path(notebooks_dir, rewrite=rewrite)
    stored = _load(path, _header(rewrite=rewrite))
    samples: list[dict[str, Any]] = []
    chapters_by_book = {
        book: load_epub_chapters(notebooks_dir / epub_name)
        for book, (epub_name, _golden_name) in BOOKS.items()
    }
    try:
        pending = _pending(notebooks_dir)
        total = len(pending)
        for index, item in enumerate(pending, start=1):
            key = item["key"]
            cached = stored["questions"].get(key)
            if isinstance(cached, dict) and _has_times(cached):
                ttft_ms = int(cached["ttft_ms"])
                e2e_ms = int(cached["e2e_ms"])
                origin = "кэш"
            else:
                ttft_ms, e2e_ms = _measure(
                    embedder,
                    reranker,
                    client,
                    chapters_by_book[str(item["book"])],
                    item,
                    rewrite=rewrite,
                )
                stored["questions"][key] = {"ttft_ms": ttft_ms, "e2e_ms": e2e_ms}
                _save(path, stored)
                origin = "замер"
            samples.append({"book": item["book"], "ttft_ms": ttft_ms, "e2e_ms": e2e_ms})
            print(
                f"{index}/{total} {item['book']}: {origin}, "
                f"ttft {ttft_ms} мс, e2e {e2e_ms} мс",
                flush=True,
            )
    finally:
        embedder.close()
        reranker.close()
    return _summary(samples)


def _pending(notebooks_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for book, (_epub_name, golden_name) in BOOKS.items():
        records = pd.read_excel(notebooks_dir / golden_name).to_dict(orient="records")
        for record in records:
            question = str(record["question"])
            rows.append(
                {
                    "key": f"{book}\n{_normalize(question)}",
                    "book": book,
                    "record": record,
                    "question": question,
                    "selected": _text(record["selected_text"]),
                }
            )
    return rows


def _cache_path(notebooks_dir: Path, *, rewrite: bool) -> Path:
    name = "latency_deepseek.json" if rewrite else "latency_deepseek_norewrite.json"
    return notebooks_dir / "golden_set" / name


def _measure(
    embedder: Any,
    reranker: ApiReranker,
    client: Any,
    chapters: Sequence[Chapter],
    item: Mapping[str, Any],
    *,
    rewrite: bool,
) -> tuple[int, int]:
    last_error: Exception | None = None
    for _ in range(2):
        started = time.perf_counter()
        try:
            question = str(item["question"])
            selected = str(item["selected"])
            collection = collection_name(str(item["book"]), EMBEDDING)
            if not rewrite:
                pieces = _question_only(
                    embedder,
                    reranker,
                    client,
                    chapters,
                    item["record"],
                    question,
                    collection,
                )
                user = _user_message(
                    question,
                    selected,
                    [piece.text for piece in pieces],
                )
                ttft_ms, e2e_ms = _stream(user, started)
                return ttft_ms, e2e_ms
            question_sparse = embedder.embed_sparse_query(question)
            with ThreadPoolExecutor(max_workers=1) as pool:
                question_job = pool.submit(
                    _original_branch,
                    embedder,
                    reranker,
                    client,
                    chapters,
                    question,
                    question_sparse,
                    collection,
                )
                phrase = rewrite_query(question, selected)
                rewrite_hits, rewrite_top = _rewrite_branch(
                    embedder,
                    reranker,
                    client,
                    chapters,
                    phrase,
                    collection,
                )
                original_hits, original_top = question_job.result()
            pieces, _hits = _finish(
                chapters,
                item["record"],
                original_hits,
                rewrite_hits,
                original_top,
                rewrite_top,
            )
            user = _user_message(
                question,
                selected,
                [piece.text for piece in pieces],
            )
            ttft_ms, e2e_ms = _stream(user, started)
            return ttft_ms, e2e_ms
        except (urllib.error.URLError, TimeoutError, ValueError, _HttpError) as exc:
            last_error = exc
            if isinstance(exc, _HttpError) and exc.code not in {
                None,
                429,
                500,
                502,
                503,
                504,
            }:
                raise
            time.sleep(1)
    raise RuntimeError(f"{MODEL} не ответил: {item['question'][:80]}") from last_error


def _question_only(
    embedder: Any,
    reranker: ApiReranker,
    client: Any,
    chapters: Sequence[Chapter],
    record: Mapping[str, Any],
    question: str,
    collection: str,
) -> list[Any]:
    """Один поиск вопроса: 20 кандидатов, реранк оставляет 10, затем обрезка."""
    sparse_vector = embedder.embed_sparse_query(question)
    vector = embedder.embed_queries([question])[0]
    hits, top = _ranked(
        embedder,
        reranker,
        client,
        chapters,
        question,
        vector,
        sparse_vector,
        collection,
        rerank_limit=TOP_K,
    )
    pieces, _kept = _finish(
        chapters,
        record,
        hits,
        [],
        top,
        [],
        per_branch=TOP_K,
    )
    return pieces


def _original_branch(
    embedder: Any,
    reranker: ApiReranker,
    client: Any,
    chapters: Sequence[Chapter],
    question: str,
    sparse_vector: Any,
    collection: str,
) -> tuple[list[Retrieved], list[str]]:
    """Эмбеддинг, поиск и реранк вопроса. BM25 уже посчитан на вызывающем потоке."""
    vector = embedder.embed_queries([question])[0]
    return _ranked(
        embedder,
        reranker,
        client,
        chapters,
        question,
        vector,
        sparse_vector,
        collection,
    )


def _rewrite_branch(
    embedder: Any,
    reranker: ApiReranker,
    client: Any,
    chapters: Sequence[Chapter],
    phrase: str,
    collection: str,
) -> tuple[list[Retrieved], list[str]]:
    vector = embedder.embed_queries([phrase])[0]
    sparse_vector = embedder.embed_sparse_query(phrase)
    return _ranked(
        embedder,
        reranker,
        client,
        chapters,
        phrase,
        vector,
        sparse_vector,
        collection,
    )


def _ranked(
    embedder: Any,
    reranker: ApiReranker,
    client: Any,
    chapters: Sequence[Chapter],
    query: str,
    vector: Sequence[float],
    sparse_vector: Any,
    collection: str,
    rerank_limit: int = BRANCH_K,
) -> tuple[list[Retrieved], list[str]]:
    hits = search(
        client,
        embedder,
        collection,
        query,
        limit=CANDIDATE_POOL,
        weights=RRF_WEIGHTS,
        dense_vector=vector,
        sparse_vector=sparse_vector,
    )
    texts = {
        hit.chunk_id: _slice(chapters, hit.chapter_id, hit.char_start, hit.char_end)
        for hit in hits
    }
    top = reranker.rerank_many(
        [query],
        [[hit.chunk_id for hit in hits]],
        texts,
        limit=rerank_limit,
    )[0]
    return hits, top


def _stream(user: str, started: float) -> tuple[int, int]:
    body = {
        "model": MODEL,
        "temperature": ANSWER_TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": "none",
        "stream": True,
        "messages": [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": user},
        ],
    }
    first: float | None = None
    parts: list[str] = []
    done = False
    try:
        for line in iter_chat_lines(body, timeout=180):
            if done:
                continue
            data = _event_data(line)
            if data is None:
                continue
            if data == "[DONE]":
                done = True
                continue
            payload = json.loads(data)
            _raise_if_error(payload)
            piece = _delta_content(payload)
            if not piece:
                continue
            if first is None:
                first = time.perf_counter()
            parts.append(piece)
    except StatusError as exc:
        raise _HttpError(exc.code, exc.detail) from exc
    finished = time.perf_counter()
    if first is None or not "".join(parts).strip():
        raise ValueError("в стриме нет токена ответа")
    return _ms(first - started), _ms(finished - started)


def _event_data(raw: bytes | str) -> str | None:
    if isinstance(raw, bytes):
        line = raw.decode("utf-8", errors="replace")
    else:
        line = raw
    line = line.strip()
    if not line.startswith("data:"):
        return None
    return line[len("data:") :].strip()


def _raise_if_error(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise ValueError("в стриме не объект")
    error = payload.get("error")
    if error is None:
        return
    if isinstance(error, dict):
        code = error.get("code")
        message = str(error.get("message") or "ошибка стрима")
        parsed = code if isinstance(code, int) and not isinstance(code, bool) else None
        raise _HttpError(parsed, message[:300])
    raise _HttpError(None, str(error)[:300])


def _delta_content(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if not isinstance(content, str):
        return ""
    return content


def _ms(seconds: float) -> int:
    return int(round(seconds * 1000))


def _summary(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(samples)
    return [
        {
            "n": int(len(frame)),
            "ttft_p50_ms": _percentile(frame["ttft_ms"], 0.50),
            "ttft_p95_ms": _percentile(frame["ttft_ms"], 0.95),
            "ttft_mean_ms": _mean(frame["ttft_ms"]),
            "e2e_p50_ms": _percentile(frame["e2e_ms"], 0.50),
            "e2e_p95_ms": _percentile(frame["e2e_ms"], 0.95),
            "e2e_mean_ms": _mean(frame["e2e_ms"]),
        }
    ]


def _percentile(values: pd.Series, q: float) -> int:
    ordered = sorted(int(value) for value in values)
    if not ordered:
        return 0
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return int(round(ordered[low] * (1 - weight) + ordered[high] * weight))


def _mean(values: pd.Series) -> int:
    if len(values) == 0:
        return 0
    return int(round(float(values.mean())))


def _has_times(payload: Mapping[str, Any]) -> bool:
    return isinstance(payload.get("ttft_ms"), int) and isinstance(
        payload.get("e2e_ms"), int
    )


def _header(*, rewrite: bool) -> dict[str, Any]:
    header = {
        "model": MODEL,
        "answer_system": ANSWER_SYSTEM,
        "temperature": ANSWER_TEMPERATURE,
        "embedding": EMBEDDING,
        "reranker": RERANKER,
        "searches": "parallel" if rewrite else "single",
        "reranks": "parallel" if rewrite else "single",
        "embeddings": "keepalive",
        "rewrite": "live" if rewrite else "off",
        "chat": "keepalive",
    }
    if rewrite:
        header["rewrite_model"] = os.environ["QUERY_REWRITE_LLM"]
        header["overlap"] = "question-with-rewrite"
    return header


def _load(path: Path, header: Mapping[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return {**header, "questions": {}}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"кэш задержки не объект: {path}")
    for key, value in header.items():
        if loaded.get(key) != value:
            print("Кэш задержки собран другим конфигом, старые замеры сброшены.")
            return {**header, "questions": {}}
    questions = loaded.get("questions")
    if not isinstance(questions, dict):
        raise ValueError(f"в кэше задержки нет questions: {path}")
    loaded["questions"] = questions
    return loaded


def _save(path: Path, stored: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(stored, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


class _HttpError(RuntimeError):
    def __init__(self, code: int | None, detail: str) -> None:
        self.code = code
        super().__init__(f"OpenRouter {code}: {detail}" if code else detail)
