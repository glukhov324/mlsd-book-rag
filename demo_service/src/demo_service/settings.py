from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_REQUIRED = ("QDRANT_ENDPOINT", "QDRANT_API_KEY", "OPENROUTER_API_KEY")


@dataclass(frozen=True)
class Settings:
    qdrant_endpoint: str
    qdrant_api_key: str
    collection: str
    epub_path: Path
    embedding_model: str
    reranker_model: str
    answer_model: str
    dense_weight: float = 0.85
    sparse_weight: float = 0.15
    candidate_pool: int = 20
    top_k: int = 10
    prefetch_limit: int = 40
    chunk_size: int = 1500
    chunk_overlap: int = 300
    embed_batch: int = 32

    @classmethod
    def from_env(cls) -> Settings:
        _load_env()
        missing = [name for name in _REQUIRED if not os.environ.get(name)]
        if missing:
            raise SystemExit(f"нет переменных: {', '.join(missing)}")
        epub_path = _epub_path()
        if not epub_path.is_file():
            raise SystemExit(f"нет файла книги: {epub_path}")
        return cls(
            qdrant_endpoint=os.environ["QDRANT_ENDPOINT"],
            qdrant_api_key=os.environ["QDRANT_API_KEY"],
            collection=os.environ.get("QDRANT_COLLECTION", "demo-osuzhden-pozhiznenno"),
            epub_path=epub_path,
            embedding_model=os.environ.get("EMBEDDING_MODEL", "baai/bge-m3"),
            reranker_model=os.environ.get("RERANKER_MODEL", "voyageai/rerank-3-lite"),
            answer_model=os.environ.get(
                "ANSWER_MODEL", "deepseek/deepseek-v4.1-flash-1017"
            ),
        )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_env() -> None:
    root = _repo_root()
    load_dotenv(root / ".env")
    load_dotenv(root / "demo_service" / ".env")


def _epub_path() -> Path:
    configured = os.environ.get("EPUB_PATH")
    if configured:
        return Path(configured)
    bundled = Path("/app/book.epub")
    if bundled.is_file():
        return bundled
    return _repo_root() / "notebooks" / "epubs" / "osuzhden-pozhiznenno.epub"
