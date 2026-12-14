from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .openrouter import post_json

REWRITE_TEMPERATURE = 0
REWRITE_SYSTEM = """\
Ты готовишь одну поисковую фразу по художественной книге на русском.
На входе вопрос читателя и фрагмент, который он выделил.

Сохрани тот же искомый факт: те же люди, предмет и событие.
Выделение используй как словарь книги. Если в нём есть имя, родство, \
место или действие, которыми книга говорит об этом факте, включи их \
во фразу.
Фраза должна заметно отличаться от вопроса: другие глаголы и другие \
опорные слова, тот же смысл.
Пиши одну грамматическую фразу в изъявительном наклонении, 12–25 слов, \
как предложение из книги, а не как вопрос.
Бери имена и детали только из вопроса и выделения.
Фраза называет, какой фрагмент искать, и не сообщает, чем сцена кончилась.

Ответ — JSON-объект с одним полем rewrite.
В rewrite одна грамматическая фраза, 12–25 слов.
Без markdown и без других полей."""


@dataclass(frozen=True)
class RewriteBatch:
    rewrites: tuple[str, ...]
    cached: int
    written: int


def rewrite_query(question: str, selected_text: str) -> str:
    """Одна живая переформулировка. Кэш не читает и не пишет."""
    model = os.environ["QUERY_REWRITE_LLM"]
    return _rewrite(_normalize(question), _normalize(selected_text), model)


def cache_path(notebooks_dir: Path) -> Path:
    return notebooks_dir / "golden_set" / "rewrites.json"


def parse_rewrite_payload(content: str) -> str:
    text = _strip_fence(content)
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("ответ рерайта не JSON-объект")
    phrase = payload.get("rewrite")
    if not isinstance(phrase, str):
        raise ValueError("в JSON нет строки rewrite")
    phrase = " ".join(phrase.split())
    if not phrase:
        raise ValueError("пустое поле rewrite")
    return phrase


def ensure_rewrites(
    path: Path,
    rows: Sequence[Mapping[str, str]],
) -> RewriteBatch:
    """Вернуть фразу на каждую строку. Недостающие один раз спросить у модели."""
    model = os.environ["QUERY_REWRITE_LLM"]
    stored = _load(path, model)
    rewrites: list[str] = []
    written = 0
    for row in rows:
        question = _normalize(str(row["question"]))
        selected = _normalize(str(row["selected_text"]))
        key = (str(row["book"]), question, selected)
        phrase = stored.get(key)
        if phrase is None:
            phrase = _rewrite(question, selected, model)
            stored[key] = phrase
            written += 1
            _save(path, model, stored)
        rewrites.append(phrase)
    return RewriteBatch(
        rewrites=tuple(rewrites),
        cached=len(rewrites) - written,
        written=written,
    )


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _strip_fence(content: str) -> str:
    text = content.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _load(path: Path, model: str) -> dict[tuple[str, str, str], str]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    same_model = payload.get("model") == model
    same_temperature = payload.get("temperature") == REWRITE_TEMPERATURE
    if not same_model or not same_temperature:
        raise RuntimeError(f"{path.name} собран другой моделью или температурой")
    if payload.get("system_prompt") != REWRITE_SYSTEM:
        raise RuntimeError(f"{path.name} собран другим промптом")
    found: dict[tuple[str, str, str], str] = {}
    for item in payload["items"]:
        key = (str(item["book"]), str(item["question"]), str(item["selected_text"]))
        found[key] = str(item["rewrite"])
    return found


def _save(path: Path, model: str, stored: Mapping[tuple[str, str, str], str]) -> None:
    items = [
        {
            "book": book,
            "question": question,
            "selected_text": selected,
            "rewrite": phrase,
        }
        for (book, question, selected), phrase in stored.items()
    ]
    payload = {
        "model": model,
        "temperature": REWRITE_TEMPERATURE,
        "system_prompt": REWRITE_SYSTEM,
        "items": items,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _rewrite(question: str, selected_text: str, model: str) -> str:
    last_error: Exception | None = None
    for _ in range(2):
        try:
            content = _post_chat(question, selected_text, model)
            return parse_rewrite_payload(content)
        except (TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(f"рерайт не получен: {question[:80]}") from last_error


def _post_chat(question: str, selected_text: str, model: str) -> str:
    payload = post_json(
        "/chat/completions",
        {
            "model": model,
            "temperature": REWRITE_TEMPERATURE,
            "max_tokens": 256,
            "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": REWRITE_SYSTEM},
                {
                    "role": "user",
                    "content": f"""\
Вопрос: {question}
Выделение: {selected_text}""",
                },
            ],
        },
        timeout=90,
    )
    message = payload["choices"][0]["message"]
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("в ответе модели нет content")
    return content
