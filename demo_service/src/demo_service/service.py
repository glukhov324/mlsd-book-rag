from __future__ import annotations

import re
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from .chunking import Chapter, Chunk, chunk_chapters, load_epub_chapters
from .openrouter import chat, embed, rerank_indexes
from .settings import Settings

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
SPARSE_MODEL = "Qdrant/bm25"
ANSWER_SYSTEM = """\
Ты отвечаешь на вопрос по художественной книге на русском.
Источник ответа — только выделение и приложенные фрагменты. \
Дальше этого текста не заходи: не продолжай сцену, не добавляй исход \
и не бери факты из знания книги.

Ответь только на спрошенный факт и только тем, что написано \
в выделении или во фрагментах.
Если этого факта там нет, одной фразой скажи, что в прочитанном \
этого нет, и остановись. Соседние эпизоды не пересказывай.

Без markdown."""

_service: Service | None = None


class RequestError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    chapter_id: str
    char_start: int
    char_end: int
    text: str


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    chapter_id: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class SearchResult:
    query: str
    chapter_id: str
    sel_start: int
    sel_end: int
    selected_text: str
    passages: tuple[Passage, ...]
    answer: str | None = None


class Service:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chapters = load_epub_chapters(settings.epub_path)
        if not self.chapters:
            raise RuntimeError(f"в {settings.epub_path} нет глав")
        self.client = QdrantClient(
            url=settings.qdrant_endpoint,
            api_key=settings.qdrant_api_key,
            timeout=120,
        )
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, language="russian")
        self._lock = threading.Lock()
        chunks = chunk_chapters(
            self.chapters,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.points = self._ensure_index(chunks)

    @property
    def book_title(self) -> str:
        return self.chapters[0].book_title

    def close(self) -> None:
        self.client.close()

    def search(self, question: str, selected_text: str) -> SearchResult:
        return self._retrieve(question, selected_text, with_answer=False)

    def answer(self, question: str, selected_text: str) -> SearchResult:
        return self._retrieve(question, selected_text, with_answer=True)

    def _retrieve(
        self, question: str, selected_text: str, *, with_answer: bool
    ) -> SearchResult:
        asked = " ".join(question.split())
        if not asked:
            raise RequestError("пустой вопрос")
        chapter, sel_start, sel_end = locate(self.chapters, selected_text)
        canonical = chapter.text[sel_start:sel_end]
        query = f"{asked}\n{canonical}"
        hits = self._search(query)
        top = self._rerank(query, hits)
        passages = tuple(
            piece
            for hit in top
            if (piece := cut_hit(self.chapters, hit, chapter, sel_end)) is not None
        )
        result = SearchResult(
            query=query,
            chapter_id=chapter.chapter_id,
            sel_start=sel_start,
            sel_end=sel_end,
            selected_text=canonical,
            passages=passages,
            answer=self._complete(asked, canonical, passages) if with_answer else None,
        )
        print(
            f"поиск: глава {chapter.chapter_id}, фрагментов {len(passages)}",
            flush=True,
        )
        return result

    def _complete(
        self, question: str, selected: str, passages: Sequence[Passage]
    ) -> str:
        return chat(
            self.settings.answer_model,
            ANSWER_SYSTEM,
            _user_message(question, selected, [piece.text for piece in passages]),
        )

    def _ensure_index(self, chunks: Sequence[Chunk]) -> int:
        name = self.settings.collection
        if self.client.collection_exists(name):
            count = int(self.client.count(name, exact=True).count)
            if count:
                print(f"{name}: {count} точек, индексацию пропускаю", flush=True)
                return count
            self.client.delete_collection(name)
        print(
            f"{name}: коллекция пустая, индексирую {len(chunks)} чанков",
            flush=True,
        )
        return self._index(chunks)

    def _index(self, chunks: Sequence[Chunk]) -> int:
        name = self.settings.collection
        created = False
        total = len(chunks)
        step = self.settings.embed_batch
        done = 0
        try:
            for start in range(0, total, step):
                batch = list(chunks[start : start + step])
                texts = [chunk.text for chunk in batch]
                dense = embed(self.settings.embedding_model, texts)
                if not dense:
                    raise RuntimeError("эмбеддер вернул пустой батч")
                if not created:
                    self._create_collection(len(dense[0]))
                    created = True
                sparse = self._sparse_passages(texts)
                self.client.upsert(
                    collection_name=name,
                    points=[
                        models.PointStruct(
                            id=_point_id(name, chunk.chunk_id),
                            vector={
                                DENSE_VECTOR: vector,
                                SPARSE_VECTOR: sparse_vector,
                            },
                            payload={
                                "chapter_id": chunk.chapter_id,
                                "chapter_index": chunk.chapter_index,
                                "chunk_id": chunk.chunk_id,
                                "char_start": chunk.char_start,
                                "char_end": chunk.char_end,
                            },
                        )
                        for chunk, vector, sparse_vector in zip(
                            batch, dense, sparse, strict=True
                        )
                    ],
                    wait=True,
                )
                done += len(batch)
                print(f"индекс {name}: {done}/{total}", flush=True)
        except Exception:
            self._drop_partial()
            raise
        if not created:
            raise RuntimeError("нет чанков для индекса")
        return done

    def _drop_partial(self) -> None:
        name = self.settings.collection
        try:
            if self.client.collection_exists(name):
                self.client.delete_collection(name)
        except Exception as exc:
            print(f"{name}: не удалилась после ошибки индекса: {exc}", flush=True)

    def _create_collection(self, size: int) -> None:
        self.client.create_collection(
            collection_name=self.settings.collection,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )

    def _search(self, query: str) -> list[Hit]:
        settings = self.settings
        dense = embed(settings.embedding_model, [query])[0]
        sparse = self._sparse_query(query)
        response = self.client.query_points(
            collection_name=settings.collection,
            prefetch=[
                models.Prefetch(
                    query=dense,
                    using=DENSE_VECTOR,
                    limit=settings.prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse,
                    using=SPARSE_VECTOR,
                    limit=settings.prefetch_limit,
                ),
            ],
            query=models.RrfQuery(
                rrf=models.Rrf(weights=[settings.dense_weight, settings.sparse_weight])
            ),
            limit=settings.candidate_pool,
            with_payload=True,
        )
        found: list[Hit] = []
        for point in response.points:
            payload: dict[str, Any] = point.payload or {}
            found.append(
                Hit(
                    chunk_id=str(payload["chunk_id"]),
                    chapter_id=str(payload["chapter_id"]),
                    char_start=int(payload["char_start"]),
                    char_end=int(payload["char_end"]),
                )
            )
        return found

    def _rerank(self, query: str, hits: Sequence[Hit]) -> list[Hit]:
        if not hits:
            return []
        documents = [self._slice(hit) for hit in hits]
        order = rerank_indexes(
            self.settings.reranker_model,
            query,
            documents,
            self.settings.top_k,
        )
        return [hits[index] for index in order if 0 <= index < len(hits)]

    def _slice(self, hit: Hit) -> str:
        chapter = chapter_by_id(self.chapters, hit.chapter_id)
        return chapter.text[hit.char_start : hit.char_end]

    def _sparse_passages(self, texts: Sequence[str]) -> list[models.SparseVector]:
        with self._lock:
            vectors = list(self.sparse.embed(list(texts)))
        return [_as_sparse(item) for item in vectors]

    def _sparse_query(self, text: str) -> models.SparseVector:
        with self._lock:
            embedding = next(iter(self.sparse.query_embed(text)))
        return _as_sparse(embedding)


def chapter_by_id(chapters: Sequence[Chapter], chapter_id: str) -> Chapter:
    for chapter in chapters:
        if chapter.chapter_id == chapter_id:
            return chapter
    raise RuntimeError(f"нет главы {chapter_id}: индекс и книга расходятся")


def locate(chapters: Sequence[Chapter], selected: str) -> tuple[Chapter, int, int]:
    parts = selected.split()
    if not parts:
        raise RequestError("пустое выделение")
    pattern = re.compile(r"\s+".join(re.escape(part) for part in parts))
    found: list[tuple[Chapter, int, int]] = []
    for chapter in chapters:
        for match in pattern.finditer(chapter.text):
            found.append((chapter, match.start(), match.end()))
            if len(found) > 1:
                break
        if len(found) > 1:
            break
    if not found:
        raise RequestError("такого выделения в книге нет")
    if len(found) > 1:
        raise RequestError("такое выделение встречается в книге больше одного раза")
    return found[0]


def cut_hit(
    chapters: Sequence[Chapter],
    hit: Hit,
    anchor: Chapter,
    sel_end: int,
) -> Passage | None:
    chapter = chapter_by_id(chapters, hit.chapter_id)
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
    return Passage(hit.chunk_id, chapter.chapter_id, start, end, text)


def start() -> Service:
    global _service
    _service = Service(Settings.from_env())
    return _service


def get_service() -> Service:
    if _service is None:
        raise RuntimeError("сервис ещё не запущен")
    return _service


def _user_message(question: str, selected: str, passages: Sequence[str]) -> str:
    if passages:
        blocks = [
            f"""\
[{index}]
{passage}"""
            for index, passage in enumerate(passages, start=1)
        ]
        body = """

""".join(blocks)
    else:
        body = "Фрагментов нет."
    return f"""\
Вопрос: {question}
Выделение: {selected}

Фрагменты:
{body}"""


def _as_sparse(embedding: Any) -> models.SparseVector:
    return models.SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist(),
    )


def _point_id(collection: str, chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}:{chunk_id}"))
