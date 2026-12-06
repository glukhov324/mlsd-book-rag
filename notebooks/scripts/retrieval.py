from __future__ import annotations

import ast
import os
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import torch
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm import tqdm

from .chunking import Chunk
from .openrouter import embed as embed_texts
from .openrouter import rerank_indexes

SPARSE_MODEL = "Qdrant/bm25"
SPARSE_LANGUAGE = "russian"
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
TOP_K = 10
BRANCH_K = 5
PREFETCH_LIMIT = 40
DENSE_RRF_WEIGHT = 0.7
SPARSE_RRF_WEIGHT = 0.3


@dataclass(frozen=True)
class DenseSpec:
    name: str
    query_prompt_name: str | None = None
    max_seq_length: int | None = None
    batch_size: int = 16
    half: bool = False
    api: bool = False
    query_prefix: str = ""
    passage_prefix: str = ""
    max_chars: int | None = None


QWEN_QUERY_PREFIX = """\
Instruct: Given a web search query, retrieve relevant passages \
that answer the query
Query:"""

DENSE_MODELS = (
    DenseSpec("cointegrated/rubert-tiny2", max_seq_length=2048),
    DenseSpec("BAAI/bge-m3"),
    DenseSpec(
        "Qwen/Qwen3-Embedding-4B",
        query_prompt_name="query",
        max_seq_length=8192,
        batch_size=4,
        half=True,
    ),
)

API_EMBED_BATCH = 32

API_DENSE_MODELS = (
    DenseSpec("baai/bge-m3", api=True, batch_size=API_EMBED_BATCH),
    DenseSpec(
        "qwen/qwen3-embedding-4b",
        api=True,
        query_prefix=QWEN_QUERY_PREFIX,
        batch_size=API_EMBED_BATCH,
    ),
    DenseSpec(
        "intfloat/multilingual-e5-large",
        api=True,
        query_prefix="query: ",
        passage_prefix="passage: ",
        max_chars=1000,
        batch_size=API_EMBED_BATCH,
    ),
)

EVAL_EMBEDDERS = API_DENSE_MODELS


def qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=os.environ["QDRANT_ENDPOINT"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=120,
    )


class HybridEmbedder:
    """Один dense-кандидат и общий словарный BM25."""

    def __init__(self, spec: DenseSpec) -> None:
        self.spec = spec
        load_kwargs: dict[str, Any] = {}
        if spec.half:
            load_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
            load_kwargs["tokenizer_kwargs"] = {"padding_side": "left"}
        self.dense = SentenceTransformer(spec.name, **load_kwargs)
        if spec.max_seq_length is not None:
            self.dense.max_seq_length = spec.max_seq_length
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, language=SPARSE_LANGUAGE)
        size = self.dense.get_embedding_dimension()
        if size is None:
            raise RuntimeError(f"{spec.name} не сообщил размер вектора")
        self.dense_size = size

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.dense.encode(
            list(texts),
            batch_size=self.spec.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        kwargs: dict[str, Any] = {}
        if self.spec.query_prompt_name:
            kwargs["prompt_name"] = self.spec.query_prompt_name
        vectors = self.dense.encode(
            list(texts),
            batch_size=self.spec.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            **kwargs,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def close(self) -> None:
        del self.dense
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def embed_sparse_passages(self, texts: Sequence[str]) -> list[models.SparseVector]:
        return [_as_sparse(item) for item in self.sparse.embed(list(texts))]

    def embed_sparse_query(self, text: str) -> models.SparseVector:
        return _as_sparse(next(iter(self.sparse.query_embed(text))))


class ApiEmbedder:
    """Dense через OpenRouter, BM25 локально."""

    def __init__(self, spec: DenseSpec) -> None:
        if not spec.api:
            raise ValueError(f"{spec.name} не API-эмбеддер")
        self.spec = spec
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, language=SPARSE_LANGUAGE)
        self.dense_size: int | None = None

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        prepared = [self._prepare(text, self.spec.passage_prefix) for text in texts]
        return self._embed(prepared)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        prepared = [self._prepare(text, self.spec.query_prefix) for text in texts]
        return self._embed(prepared)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_sparse_passages(self, texts: Sequence[str]) -> list[models.SparseVector]:
        return [_as_sparse(item) for item in self.sparse.embed(list(texts))]

    def embed_sparse_query(self, text: str) -> models.SparseVector:
        return _as_sparse(next(iter(self.sparse.query_embed(text))))

    def close(self) -> None:
        del self.sparse

    def _prepare(self, text: str, prefix: str) -> str:
        body = text if self.spec.max_chars is None else text[: self.spec.max_chars]
        return f"{prefix}{body}"

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        step = self.spec.batch_size
        for start in range(0, len(texts), step):
            vectors.extend(embed_texts(self.spec.name, texts[start : start + step]))
        if not vectors:
            return vectors
        size = len(vectors[0])
        if self.dense_size is None:
            self.dense_size = size
        if any(len(vector) != self.dense_size for vector in vectors):
            raise RuntimeError(f"{self.spec.name}: разная длина векторов")
        return vectors


def open_embedder(spec: DenseSpec) -> HybridEmbedder | ApiEmbedder:
    if spec.api:
        return ApiEmbedder(spec)
    return HybridEmbedder(spec)


def _as_sparse(embedding: Any) -> models.SparseVector:
    return models.SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist(),
    )


class SparseQuerier:
    """BM25-запрос без загрузки dense-модели."""

    def __init__(self) -> None:
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, language=SPARSE_LANGUAGE)

    def embed_sparse_query(self, text: str) -> models.SparseVector:
        return _as_sparse(next(iter(self.sparse.query_embed(text))))


def index_chunks(
    client: QdrantClient,
    embedder: HybridEmbedder | ApiEmbedder,
    collection: str,
    chunks: Sequence[Chunk],
) -> None:
    if client.collection_exists(collection):
        client.delete_collection(collection)
    created = False
    batch_size = embedder.spec.batch_size
    for start in tqdm(
        range(0, len(chunks), batch_size),
        desc=collection,
        leave=False,
    ):
        batch = chunks[start : start + batch_size]
        texts = [chunk.text for chunk in batch]
        dense = embedder.embed_passages(texts)
        if not created:
            _create_collection(client, collection, len(dense[0]))
            created = True
        sparse = embedder.embed_sparse_passages(texts)
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=_point_id(collection, chunk.chunk_id),
                    vector={DENSE_VECTOR: vector, SPARSE_VECTOR: sparse_vector},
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
    if not created:
        raise ValueError(f"{collection}: нет чанков для индекса")


def _create_collection(client: QdrantClient, collection: str, size: int) -> None:
    client.create_collection(
        collection_name=collection,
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


@dataclass(frozen=True)
class Retrieved:
    chunk_id: str
    chapter_id: str
    char_start: int
    char_end: int


def search(
    client: QdrantClient,
    embedder: HybridEmbedder | ApiEmbedder | SparseQuerier,
    collection: str,
    question: str,
    *,
    limit: int = TOP_K,
    weights: tuple[float, float] = (DENSE_RRF_WEIGHT, SPARSE_RRF_WEIGHT),
    dense_vector: Sequence[float] | None = None,
    sparse_vector: models.SparseVector | None = None,
) -> list[Retrieved]:
    dense_weight, sparse_weight = weights
    prefetches: list[models.Prefetch] = []
    rrf_weights: list[float] = []
    if dense_weight > 0:
        if dense_vector is None:
            if not hasattr(embedder, "embed_query"):
                raise TypeError("dense-вес требует эмбеддер")
            dense = embedder.embed_query(question)
        else:
            dense = list(dense_vector)
        prefetches.append(
            models.Prefetch(query=dense, using=DENSE_VECTOR, limit=PREFETCH_LIMIT)
        )
        rrf_weights.append(dense_weight)
    if sparse_weight > 0:
        if sparse_vector is None:
            sparse = embedder.embed_sparse_query(question)
        else:
            sparse = sparse_vector
        prefetches.append(
            models.Prefetch(query=sparse, using=SPARSE_VECTOR, limit=PREFETCH_LIMIT)
        )
        rrf_weights.append(sparse_weight)
    if not prefetches:
        raise ValueError("оба веса RRF равны нулю")
    response = client.query_points(
        collection_name=collection,
        prefetch=prefetches,
        query=models.RrfQuery(rrf=models.Rrf(weights=rrf_weights)),
        limit=limit,
        with_payload=True,
    )
    found: list[Retrieved] = []
    for point in response.points:
        payload = point.payload or {}
        found.append(
            Retrieved(
                chunk_id=str(payload["chunk_id"]),
                chapter_id=str(payload["chapter_id"]),
                char_start=int(payload["char_start"]),
                char_end=int(payload["char_end"]),
            )
        )
    return found


def search_branches(
    client: QdrantClient,
    embedder: HybridEmbedder | ApiEmbedder | SparseQuerier,
    collection: str,
    question: str,
    phrase: str,
    *,
    limit: int,
    weights: tuple[float, float],
    dense_vector: Sequence[float],
    rewrite_vector: Sequence[float],
) -> tuple[list[Retrieved], list[Retrieved]]:
    """Два гибридных поиска одним заходом: запросы в Qdrant идут параллельно."""
    original_sparse = embedder.embed_sparse_query(question)
    rewrite_sparse = embedder.embed_sparse_query(phrase)
    with ThreadPoolExecutor(max_workers=2) as pool:
        original = pool.submit(
            search,
            client,
            embedder,
            collection,
            question,
            limit=limit,
            weights=weights,
            dense_vector=dense_vector,
            sparse_vector=original_sparse,
        )
        rewritten = pool.submit(
            search,
            client,
            embedder,
            collection,
            phrase,
            limit=limit,
            weights=weights,
            dense_vector=rewrite_vector,
            sparse_vector=rewrite_sparse,
        )
        return original.result(), rewritten.result()


def rerank_branches(
    reranker: ApiReranker,
    question: str,
    phrase: str,
    original_ids: Sequence[str],
    rewrite_ids: Sequence[str],
    texts: Mapping[str, str],
    *,
    limit: int,
) -> tuple[list[str], list[str]]:
    """Два реранка одним заходом: запросы уходят параллельно."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        original = pool.submit(
            reranker.rerank_many,
            [question],
            [list(original_ids)],
            texts,
            limit=limit,
        )
        rewritten = pool.submit(
            reranker.rerank_many,
            [phrase],
            [list(rewrite_ids)],
            texts,
            limit=limit,
        )
        return original.result()[0], rewritten.result()[0]


def retrieve(
    client: QdrantClient,
    embedder: HybridEmbedder | ApiEmbedder | SparseQuerier,
    collection: str,
    question: str,
    *,
    limit: int = TOP_K,
    weights: tuple[float, float] = (DENSE_RRF_WEIGHT, SPARSE_RRF_WEIGHT),
) -> list[str]:
    return [
        hit.chunk_id
        for hit in search(
            client,
            embedder,
            collection,
            question,
            limit=limit,
            weights=weights,
        )
    ]


def interleave_branches(
    original: Sequence[str],
    rewritten: Sequence[str],
    *,
    per_branch: int = BRANCH_K,
) -> list[str]:
    """Чередование веток: 1-й исходного, 1-й рерайта, 2-й исходного, 2-й рерайта."""
    merged: list[str] = []
    seen: set[str] = set()
    for rank in range(per_branch):
        for branch in (original, rewritten):
            if rank >= len(branch):
                continue
            chunk_id = branch[rank]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            merged.append(chunk_id)
    return merged


@dataclass(frozen=True)
class QueryResult:
    question: str
    gold: tuple[str, ...]
    retrieved: tuple[str, ...]
    hit: float
    recall: float
    mrr: float


@dataclass(frozen=True)
class RetrievalSummary:
    n: int
    hit_at_10: float
    recall_at_10: float
    mrr_at_10: float


def evaluate_rows(
    client: QdrantClient,
    embedder: HybridEmbedder | ApiEmbedder | SparseQuerier,
    collection: str,
    chunks: Sequence[Chunk],
    rows: Sequence[Mapping[str, Any]],
    *,
    weights: tuple[float, float] = (DENSE_RRF_WEIGHT, SPARSE_RRF_WEIGHT),
) -> list[QueryResult]:
    known = {chunk.chunk_id for chunk in chunks}
    results: list[QueryResult] = []
    for row in rows:
        gold = tuple(parse_chunk_ids(row["chunk_ids"]))
        missing = [chunk_id for chunk_id in gold if chunk_id not in known]
        if missing:
            raise ValueError(f"{collection}: gold chunk_id нет в индексе: {missing}")
        retrieved = retrieve(
            client,
            embedder,
            collection,
            str(row["question"]),
            weights=weights,
        )
        results.append(_score(str(row["question"]), gold, retrieved))
    return results


def summarize(results: Sequence[QueryResult]) -> RetrievalSummary:
    n = len(results)
    if n == 0:
        raise ValueError("нет строк для метрик")
    return RetrievalSummary(
        n=n,
        hit_at_10=sum(item.hit for item in results) / n,
        recall_at_10=sum(item.recall for item in results) / n,
        mrr_at_10=sum(item.mrr for item in results) / n,
    )


def parse_chunk_ids(value: Any) -> list[str]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _score(question: str, gold: tuple[str, ...], retrieved: list[str]) -> QueryResult:
    top = retrieved[:TOP_K]
    gold_set = set(gold)
    ranks = [
        index for index, chunk_id in enumerate(top, start=1) if chunk_id in gold_set
    ]
    return QueryResult(
        question=question,
        gold=gold,
        retrieved=tuple(top),
        hit=1.0 if ranks else 0.0,
        recall=len(set(top) & gold_set) / len(gold_set),
        mrr=(1.0 / ranks[0]) if ranks else 0.0,
    )


def collection_name(book_key: str, model_name: str) -> str:
    slug = model_name.split("/")[-1].lower()
    return f"{book_key}--{slug}"


def _point_id(collection: str, chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}:{chunk_id}"))


@dataclass(frozen=True)
class RerankSpec:
    name: str
    max_length: int | None = None
    batch_size: int = 16
    half: bool = False
    trust_remote_code: bool = False
    api: bool = False


RERANKERS = (
    RerankSpec("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", batch_size=32),
    RerankSpec(
        "jinaai/jina-reranker-v2-base-multilingual",
        max_length=1024,
        batch_size=8,
        half=True,
        trust_remote_code=True,
    ),
    RerankSpec(
        "BAAI/bge-reranker-v2-m3",
        max_length=1024,
        batch_size=8,
        half=True,
    ),
)

API_RERANKERS = (
    RerankSpec("voyageai/rerank-3-lite", api=True),
    RerankSpec("mongodb/rerank-3-lite", api=True),
    RerankSpec("cohere/rerank-5-pro", api=True),
)


def _allow_jina_reranker_import() -> None:
    """Jina v2 импортирует функцию, которую новые transformers уже убрали."""
    import transformers.models.xlm_roberta.modeling_xlm_roberta as modeling

    if hasattr(modeling, "create_position_ids_from_input_ids"):
        return

    def create_position_ids_from_input_ids(
        input_ids: torch.Tensor,
        padding_idx: int,
        past_key_values_length: int = 0,
    ) -> torch.Tensor:
        mask = input_ids.ne(padding_idx).int()
        incremental = torch.cumsum(mask, dim=1).type_as(mask)
        incremental = (incremental + past_key_values_length) * mask
        return incremental.long() + padding_idx

    modeling.create_position_ids_from_input_ids = create_position_ids_from_input_ids


class TextReranker:
    """Cross-encoder поверх уже найденного пула кандидатов."""

    def __init__(self, spec: RerankSpec) -> None:
        self.spec = spec
        if "jina-reranker" in spec.name:
            _allow_jina_reranker_import()
        load_kwargs: dict[str, Any] = {}
        if spec.half:
            load_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        if spec.trust_remote_code:
            load_kwargs["trust_remote_code"] = True
        if spec.max_length is not None:
            load_kwargs["max_length"] = spec.max_length
        self.model = CrossEncoder(spec.name, **load_kwargs)

    def rerank_many(
        self,
        questions: Sequence[str],
        candidate_ids: Sequence[Sequence[str]],
        texts: Mapping[str, str],
        *,
        limit: int = TOP_K,
    ) -> list[list[str]]:
        pairs: list[tuple[str, str]] = []
        spans: list[tuple[int, int]] = []
        for question, chunk_ids in zip(questions, candidate_ids, strict=True):
            start = len(pairs)
            pairs.extend((question, texts[chunk_id]) for chunk_id in chunk_ids)
            spans.append((start, len(pairs)))
        if not pairs:
            return [[] for _ in questions]
        scores = self.model.predict(
            pairs,
            batch_size=self.spec.batch_size,
            show_progress_bar=False,
        )
        ranked: list[list[str]] = []
        for (start, end), chunk_ids in zip(spans, candidate_ids, strict=True):
            order = sorted(
                range(end - start),
                key=lambda index: float(scores[start + index]),
                reverse=True,
            )
            ranked.append([chunk_ids[index] for index in order[:limit]])
        return ranked

    def close(self) -> None:
        del self.model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


class ApiReranker:
    """Реранкер OpenRouter: один запрос и список документов."""

    def __init__(self, spec: RerankSpec) -> None:
        if not spec.api:
            raise ValueError(f"{spec.name} не API-реранкер")
        self.spec = spec

    def rerank_many(
        self,
        questions: Sequence[str],
        candidate_ids: Sequence[Sequence[str]],
        texts: Mapping[str, str],
        *,
        limit: int = TOP_K,
    ) -> list[list[str]]:
        ranked: list[list[str]] = []
        for question, chunk_ids in zip(questions, candidate_ids, strict=True):
            if not chunk_ids:
                ranked.append([])
                continue
            documents = [texts[chunk_id] for chunk_id in chunk_ids]
            order = rerank_indexes(self.spec.name, question, documents, limit)
            ranked.append([chunk_ids[index] for index in order])
        return ranked

    def close(self) -> None:
        return None
