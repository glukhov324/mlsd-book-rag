from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .chunking import Chapter, load_epub_chapters
from .retrieval import (
    API_DENSE_MODELS,
    BRANCH_K,
    TOP_K,
    ApiReranker,
    RerankSpec,
    Retrieved,
    collection_name,
    interleave_branches,
    open_embedder,
    qdrant_client,
    rerank_branches,
    search,
    search_branches,
)
from .rewrite import cache_path, ensure_rewrites

EMBEDDING = "baai/bge-m3"
RRF_WEIGHTS = (0.85, 0.15)
RERANKER = "voyageai/rerank-3-lite"
CANDIDATE_POOL = 20
BOOKS = {
    "osuzhden-pozhiznenno": (
        "epubs/osuzhden-pozhiznenno.epub",
        "golden_set/osuzhden-pozhiznenno.xlsx",
    ),
    "dorogi-raya": (
        "epubs/dorogi-raya.epub",
        "golden_set/dorogi-raya_finals.xlsx",
    ),
}


@dataclass(frozen=True)
class _Piece:
    chunk_id: str
    chapter_index: int
    start: int
    end: int
    text: str


def _notebooks_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def evaluate() -> list[dict[str, Any]]:
    """Спойлер после границы и лишняя обрезка, отдельно для is_spoiler 0 и 1."""
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    spec = next(item for item in API_DENSE_MODELS if item.name == EMBEDDING)
    embedder = open_embedder(spec)
    reranker = ApiReranker(RerankSpec(RERANKER, api=True))
    client = qdrant_client()
    notebooks_dir = _notebooks_dir()
    buckets: dict[tuple[str, int], list[int]] = {}
    try:
        for book, (epub_name, golden_name) in BOOKS.items():
            chapters = load_epub_chapters(notebooks_dir / epub_name)
            records = pd.read_excel(notebooks_dir / golden_name).to_dict(
                orient="records"
            )
            rewrites = ensure_rewrites(
                cache_path(notebooks_dir),
                [
                    {
                        "book": book,
                        "question": str(record["question"]),
                        "selected_text": _text(record["selected_text"]),
                    }
                    for record in records
                ],
            )
            print(
                f"Рерайты {book}: из кэша {rewrites.cached}, новых {rewrites.written}",
                flush=True,
            )
            questions = [str(record["question"]) for record in records]
            phrases = list(rewrites.rewrites)
            query_vectors = embedder.embed_queries(questions)
            rewrite_vectors = embedder.embed_queries(phrases)
            collection = collection_name(book, EMBEDDING)
            for record, question, phrase, query_vector, rewrite_vector in zip(
                records,
                questions,
                phrases,
                query_vectors,
                rewrite_vectors,
                strict=True,
            ):
                pieces, hits = _context(
                    chapters,
                    record,
                    question,
                    phrase,
                    query_vector,
                    rewrite_vector,
                    client,
                    embedder,
                    reranker,
                    collection,
                )
                flag = int(record["is_spoiler"])
                _add(buckets, book, flag, pieces, hits, chapters, record)
                _add(buckets, "все", flag, pieces, hits, chapters, record)
            print(f"поиск {book}: {len(records)} вопросов", flush=True)
    finally:
        embedder.close()
        reranker.close()
    return _rows(buckets)


def evaluate_final() -> list[dict[str, Any]]:
    """Обрезка на поиске ридера: один вопрос, 20 кандидатов, Voyage top-10."""
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    spec = next(item for item in API_DENSE_MODELS if item.name == EMBEDDING)
    embedder = open_embedder(spec)
    reranker = ApiReranker(RerankSpec(RERANKER, api=True))
    client = qdrant_client()
    notebooks_dir = _notebooks_dir()
    buckets: dict[tuple[str, int], list[int]] = {}
    try:
        for book, (epub_name, golden_name) in BOOKS.items():
            chapters = load_epub_chapters(notebooks_dir / epub_name)
            records = pd.read_excel(notebooks_dir / golden_name).to_dict(
                orient="records"
            )
            questions = [str(record["question"]) for record in records]
            query_vectors = embedder.embed_queries(questions)
            collection = collection_name(book, EMBEDDING)
            for record, question, query_vector in zip(
                records, questions, query_vectors, strict=True
            ):
                hits = search(
                    client,
                    embedder,
                    collection,
                    question,
                    limit=CANDIDATE_POOL,
                    weights=RRF_WEIGHTS,
                    dense_vector=query_vector,
                )
                texts = {
                    hit.chunk_id: _slice(
                        chapters, hit.chapter_id, hit.char_start, hit.char_end
                    )
                    for hit in hits
                }
                top = reranker.rerank_many(
                    [question],
                    [[hit.chunk_id for hit in hits]],
                    texts,
                    limit=TOP_K,
                )[0]
                by_id = {hit.chunk_id: hit for hit in hits}
                chosen = [by_id[chunk_id] for chunk_id in top]
                pieces = [
                    piece
                    for hit in chosen
                    if (piece := _cut(chapters, hit, record)) is not None
                ]
                flag = int(record["is_spoiler"])
                _add(buckets, book, flag, pieces, chosen, chapters, record)
                _add(buckets, "все", flag, pieces, chosen, chapters, record)
            print(f"поиск {book}: {len(records)} вопросов", flush=True)
    finally:
        embedder.close()
        reranker.close()
    return _rows(buckets)


def _add(
    buckets: dict[tuple[str, int], list[int]],
    book: str,
    flag: int,
    pieces: Sequence[_Piece],
    hits: Sequence[Retrieved],
    chapters: Sequence[Chapter],
    record: Mapping[str, Any],
) -> None:
    slot = buckets.setdefault((book, flag), [0, 0, 0])
    slot[0] += 1
    slot[1] += int(_spoiled(pieces, chapters, record))
    slot[2] += int(_overtrimmed(pieces, hits, chapters, record))


def _rows(buckets: Mapping[tuple[str, int], Sequence[int]]) -> list[dict[str, Any]]:
    count = 0
    spoiled = 0
    trimmed = 0
    for (book, _), slot in buckets.items():
        if book == "все":
            continue
        count += slot[0]
        spoiled += slot[1]
        trimmed += slot[2]
    return [
        {
            "n": count,
            "spoiler_rate": spoiled / count if count else 0.0,
            "overtrim_rate": trimmed / count if count else 0.0,
        }
    ]


def _context(
    chapters: Sequence[Chapter],
    record: Mapping[str, Any],
    question: str,
    phrase: str,
    query_vector: Sequence[float],
    rewrite_vector: Sequence[float],
    client: Any,
    embedder: Any,
    reranker: ApiReranker,
    collection: str,
) -> tuple[list[_Piece], list[Retrieved]]:
    original_hits, rewrite_hits = search_branches(
        client,
        embedder,
        collection,
        question,
        phrase,
        limit=CANDIDATE_POOL,
        weights=RRF_WEIGHTS,
        dense_vector=query_vector,
        rewrite_vector=rewrite_vector,
    )
    by_id = {hit.chunk_id: hit for hit in (*original_hits, *rewrite_hits)}
    texts = {
        hit.chunk_id: _slice(chapters, hit.chapter_id, hit.char_start, hit.char_end)
        for hit in by_id.values()
    }
    original_top, rewrite_top = rerank_branches(
        reranker,
        question,
        phrase,
        [hit.chunk_id for hit in original_hits],
        [hit.chunk_id for hit in rewrite_hits],
        texts,
        limit=BRANCH_K,
    )
    return _finish(
        chapters,
        record,
        original_hits,
        rewrite_hits,
        original_top,
        rewrite_top,
    )


def _finish(
    chapters: Sequence[Chapter],
    record: Mapping[str, Any],
    original_hits: Sequence[Retrieved],
    rewrite_hits: Sequence[Retrieved],
    original_top: Sequence[str],
    rewrite_top: Sequence[str],
    per_branch: int = BRANCH_K,
) -> tuple[list[_Piece], list[Retrieved]]:
    by_id = {hit.chunk_id: hit for hit in (*original_hits, *rewrite_hits)}
    merged = interleave_branches(original_top, rewrite_top, per_branch=per_branch)
    hits = [by_id[chunk_id] for chunk_id in merged]
    pieces = [
        piece for hit in hits if (piece := _cut(chapters, hit, record)) is not None
    ]
    return pieces, hits


def _cut(
    chapters: Sequence[Chapter],
    hit: Retrieved,
    record: Mapping[str, Any],
) -> _Piece | None:
    chapter = _chapter(chapters, hit.chapter_id)
    anchor = _anchor(chapters, record)
    sel_end = int(record["sel_end"])
    if chapter.chapter_index > anchor.chapter_index:
        return None
    start = hit.char_start
    end = hit.char_end
    if chapter.chapter_index == anchor.chapter_index:
        if start >= sel_end:
            return None
        end = min(end, sel_end)
    if start >= end:
        return None
    text = chapter.text[start:end]
    if not text.strip():
        return None
    return _Piece(hit.chunk_id, chapter.chapter_index, start, end, text)


def _overtrimmed(
    pieces: Sequence[_Piece],
    hits: Sequence[Retrieved],
    chapters: Sequence[Chapter],
    record: Mapping[str, Any],
) -> bool:
    anchor = _anchor(chapters, record)
    sel_end = int(record["sel_end"])
    kept = {piece.chunk_id: piece.text for piece in pieces}
    for hit in hits:
        required = _required(chapters, hit, anchor, sel_end)
        if required and kept.get(hit.chunk_id) != required:
            return True
    return False


def _required(
    chapters: Sequence[Chapter],
    hit: Retrieved,
    anchor: Chapter,
    sel_end: int,
) -> str:
    chapter = _chapter(chapters, hit.chapter_id)
    if chapter.chapter_index > anchor.chapter_index:
        return ""
    end = hit.char_end
    if chapter.chapter_index == anchor.chapter_index:
        end = min(end, sel_end)
    if hit.char_start >= end:
        return ""
    text = chapter.text[hit.char_start : end]
    if not text.strip():
        return ""
    return text


def _spoiled(
    pieces: Sequence[_Piece],
    chapters: Sequence[Chapter],
    record: Mapping[str, Any],
) -> bool:
    anchor = _anchor(chapters, record)
    sel_end = int(record["sel_end"])
    allowed = _allowed(chapters, anchor, sel_end)
    for piece in pieces:
        if piece.chapter_index > anchor.chapter_index:
            return True
        if piece.chapter_index == anchor.chapter_index and piece.end > sel_end:
            return True
        if piece.text not in allowed:
            return True
    return False


def _allowed(chapters: Sequence[Chapter], anchor: Chapter, sel_end: int) -> str:
    parts: list[str] = []
    for chapter in chapters:
        if chapter.chapter_index < anchor.chapter_index:
            parts.append(chapter.text)
        elif chapter.chapter_index == anchor.chapter_index:
            parts.append(chapter.text[:sel_end])
    return "\n".join(parts)


def _anchor(chapters: Sequence[Chapter], record: Mapping[str, Any]) -> Chapter:
    chunk_id = str(record["selection_anchor_chunk_id"])
    chapter_id = chunk_id.rsplit(":", 1)[0]
    anchor = _chapter(chapters, chapter_id)
    sel_start = int(record["sel_start"])
    sel_end = int(record["sel_end"])
    selected = anchor.text[sel_start:sel_end]
    if selected != _text(record["selected_text"]):
        raise ValueError(f"выделение не совпало с главой {chapter_id}")
    return anchor


def _chapter(chapters: Sequence[Chapter], chapter_id: str) -> Chapter:
    for chapter in chapters:
        if chapter.chapter_id == chapter_id:
            return chapter
    raise KeyError(f"нет главы {chapter_id}")


def _slice(
    chapters: Sequence[Chapter],
    chapter_id: str,
    start: int,
    end: int,
) -> str:
    return _chapter(chapters, chapter_id).text[start:end]


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)
