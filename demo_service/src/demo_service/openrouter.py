from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from typing import Any

import httpx

_DEFAULT_BASE = "https://openrouter.ai/api/v1"


class StatusError(RuntimeError):
    def __init__(self, code: int, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"OpenRouter {code}: {detail}")


def embed(model: str, texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []
    try:
        return _embed_once(model, texts)
    except StatusError as exc:
        if exc.code == 400 and len(texts) > 1:
            middle = len(texts) // 2
            return embed(model, texts[:middle]) + embed(model, texts[middle:])
        raise


def rerank_indexes(
    model: str,
    query: str,
    documents: Sequence[str],
    top_n: int,
) -> list[int]:
    if not documents or top_n <= 0:
        return []
    payload = post_json(
        "/rerank",
        {
            "model": model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n,
        },
    )
    return _parse_rerank_indexes(payload, len(documents), top_n)


def chat(model: str, system: str, user: str) -> str:
    payload = post_json(
        "/chat/completions",
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 1024,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    )
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("OpenRouter: в ответе нет choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("OpenRouter: в ответе модели нет content")
    return content.strip()


def post_json(
    path: str,
    body: dict[str, Any],
    *,
    timeout: float = 120,
) -> dict[str, Any]:
    url = _endpoint(path)
    key = os.environ["OPENROUTER_API_KEY"]
    delay = 1.0
    last: Exception | None = None
    for _ in range(5):
        try:
            response = _http_client().post(
                url,
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=timeout,
            )
            if response.status_code >= 400:
                detail = response.text[:300]
                error = StatusError(response.status_code, detail)
                if response.status_code not in {429, 500, 502, 503, 504}:
                    raise error
                last = error
                retry_after = response.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else delay)
                delay = min(delay * 2, 30)
                continue
            loaded = response.json()
            if not isinstance(loaded, dict):
                raise RuntimeError("OpenRouter вернул не объект")
            return loaded
        except StatusError:
            raise
        except httpx.HTTPError as exc:
            last = exc
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError(f"OpenRouter не ответил: {path}") from last


_http: httpx.Client | None = None
_http_lock = threading.Lock()


def _embed_once(model: str, texts: Sequence[str]) -> list[list[float]]:
    payload = post_json(
        "/embeddings",
        {
            "model": model,
            "input": list(texts),
            "encoding_format": "float",
        },
    )
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise RuntimeError(f"{model}: в ответе нет data")
    rows = sorted(rows, key=lambda row: int(row["index"]))
    vectors = [list(row["embedding"]) for row in rows]
    if len(vectors) != len(texts):
        raise RuntimeError(f"{model}: эмбеддингов {len(vectors)} вместо {len(texts)}")
    return vectors


def _parse_rerank_indexes(
    payload: dict[str, Any], document_count: int, top_n: int
) -> list[int]:
    rows = payload.get("results")
    if rows is None:
        rows = payload.get("data")
    if not isinstance(rows, list):
        raise RuntimeError("OpenRouter: в ответе rerank нет results")
    scored: list[tuple[int, float | None, int]] = []
    for fallback, row in enumerate(rows):
        if not isinstance(row, dict) or "index" not in row:
            raise RuntimeError("OpenRouter: в ответе rerank нет index")
        index = int(row["index"])
        if index < 0 or index >= document_count:
            continue
        raw_score = row.get("relevance_score", row.get("score"))
        score = None if raw_score is None else float(raw_score)
        scored.append((index, score, fallback))
    if any(score is not None for _, score, _ in scored):
        scored.sort(key=lambda item: (item[1] is not None, item[1]), reverse=True)
    chosen: list[int] = []
    seen: set[int] = set()
    for index, _, _ in scored:
        if index in seen:
            continue
        seen.add(index)
        chosen.append(index)
        if len(chosen) >= top_n:
            break
    return chosen


def _http_client() -> httpx.Client:
    global _http
    if _http is not None:
        return _http
    with _http_lock:
        if _http is None:
            _http = httpx.Client(
                timeout=120,
                limits=httpx.Limits(max_keepalive_connections=32, max_connections=64),
            )
        return _http


def _endpoint(path: str) -> str:
    root = os.environ.get("OPENROUTER_BASE_URL", _DEFAULT_BASE).rstrip("/")
    if root.endswith("/v1"):
        return root + path
    return root + "/v1" + path
