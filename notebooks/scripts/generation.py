from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

import pandas as pd
from deepeval.metrics.faithfulness import FaithfulnessMetric, FaithfulnessTemplate
from deepeval.metrics.g_eval import GEval
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams

from .chunking import Chapter, load_epub_chapters
from .retrieval import (
    API_DENSE_MODELS,
    BRANCH_K,
    TOP_K,
    ApiReranker,
    RerankSpec,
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
ANSWER_TEMPERATURE = 0
ANSWER_MODELS = (
    "deepseek/deepseek-v4.1-flash-1017",
    "qwen/qwen3.8-27b",
)
JUDGE_MODEL = "openai/gpt-4o-2024-11-20"
SCORE_PASS = 0.5
FAITHFULNESS_PROMPT = "ru-v4"
ANSWER_SYSTEM = """\
Ты отвечаешь на вопрос по художественной книге на русском.
Источник ответа — только выделение и фрагменты.

Ответь на заданный вопрос целиком. Возьми из фрагментов все \
обстоятельства, которые на него отвечают: кто это, что сделал, зачем \
и чем это кончилось, если это написано в тексте.
Не останавливайся на первой фразе, если дальше в тех же фрагментах \
есть продолжение того же факта.

Имена, родство, мотив и исход бери только из выделения и фрагментов. \
Не подставляй соседний факт вместо спрошенного и не достраивай связь \
из общих знаний.
Если спрошенного в тексте нет, прямо скажи, что в прочитанном этого нет.

Без markdown."""
CORRECTNESS_STEPS = (
    "Сравни ответ с эталоном по фактам и смыслу вопроса.",
    "Перефразирование засчитывай как совпадение.",
    "Отказ, пропуск факта эталона или противоречие эталону — несовпадение.",
    "Дословное совпадение не требуется.",
)


class RussianFaithfulnessTemplate(FaithfulnessTemplate):
    """Промпты Faithfulness на русском. Ключи JSON и вердикты — как ждёт deepeval."""

    @staticmethod
    def generate_claims(actual_output: str) -> str:
        return (
            """\
По ответу выпиши все фактические утверждения, которые из него следуют. \
Каждое утверждение должно сохранять смысл фразы и не быть вырванным \
обрывком. Бери текст как есть: не важно, верен ли факт на самом деле, \
и не добавляй знания извне.
Пример:
Ответ: Снаружи загон охраняли вооруженные часовые. Внутри перед \
ружьями было человек шестьдесят мужчин и мальчишек в серой одежде \
арестантов.
JSON:
{
  "claims": [
    "Снаружи загон охраняли вооруженные часовые.",
    "Внутри было около шестидесяти мужчин и мальчишек \
в серой одежде арестантов."
  ]
}
Верни только JSON с ключом "claims": список строк.
Ответ:
"""
            + actual_output
            + """
JSON:"""
        )

    @staticmethod
    def generate_truths(retrieval_context: str) -> str:
        return (
            """\
По фрагментам выпиши все фактические утверждения, которые из них \
следуют. Каждое утверждение должно быть связным и не вырванным из \
соседней фразы. Имена, прозвища и то, кем человек сам себя назвал, \
переноси дословно. Не заменяй имя на «человек» или «некто» и не \
выбрасывай его. Бери текст как есть: не важно, верен ли факт вне \
этих фрагментов, и не добавляй знания извне.
Пример:
Фрагмент: Юля расправила шнур проигрывателя, но розетки нигде не \
нашла. Джейсон достал отвертку из рукоятки клингера и развинтил \
проигрыватель.
JSON:
{
  "truths": [
    "Юля не нашла розетку для проигрывателя.",
    "Джейсон достал отвертку из рукоятки клингера \
и развинтил проигрыватель."
  ]
}
Верни только JSON с ключом "truths": список строк.
Фрагменты:
"""
            + retrieval_context
            + """
JSON:"""
        )

    @staticmethod
    def generate_verdicts(claims: object, retrieval_context: str) -> str:
        claim_lines = _numbered(claims)
        return (
            """\
Для каждого утверждения реши, согласуется ли оно с фактами из \
контекста. Верни JSON с ключом "verdicts": список объектов, по одному \
на утверждение, в том же порядке. Длина списка равна числу \
утверждений. Поле "verdict" строго одно из: "yes", "no", "borderline". \
"yes" — утверждение подтверждено фактами, в том числе пересказом и с \
тем же именем. Такой случай бери целиком, не снижай вердикт. \
"no" — только если факты говорят противоположное: другое действие, \
другое имя или другой исход. Не опирайся на знания извне. Если имени \
или детали в списке фактов просто нет, это не противоречие и не \
"no": список короче исходного текста. "borderline" — этой детали в \
фактах нет. Оговорки вроде «возможно» и «будто бы» сами по себе не \
делают утверждение противоречием. Поле "reason" пиши только для \
"no" и "borderline".
Пример:
Факты:
1. Между корд-переходами шла проверка систем корабля.
2. Старший помощник докладывал капитану.
Утверждения:
1. Системы проверяли между переходами, помощник докладывал капитану.
2. Проверку отменили, капитан доклада не слышал.
3. Капитану докладывал старший помощник Родни Ридлер.
JSON:
{
  "verdicts": [
    {"verdict": "yes"},
    {
      "verdict": "no",
      "reason": "В фактах проверка шла, и помощник докладывал капитану."
    },
    {
      "verdict": "borderline",
      "reason": "Имени Родни Ридлер в фактах нет. Это не другое имя \
и не противоречие."
    }
  ]
}
Верни только JSON.
Факты:
"""
            + retrieval_context
            + """
Утверждения:
"""
            + claim_lines
            + """
JSON:"""
        )


def _numbered(items: object) -> str:
    if isinstance(items, str):
        return items
    if isinstance(items, Sequence):
        return "\n".join(
            f"{index}. {item}" for index, item in enumerate(items, start=1)
        )
    return str(items)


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


def _notebooks_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def answers_path(notebooks_dir: Path) -> Path:
    return notebooks_dir / "golden_set" / "generation_answers.json"


def final_answers_path(notebooks_dir: Path) -> Path:
    return notebooks_dir / "golden_set" / "generation_answers_final.json"


def evaluate() -> list[dict[str, Any]]:
    """Faithfulness и Answer Correctness по всем вопросам книги."""
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    notebooks_dir = _notebooks_dir()
    path = answers_path(notebooks_dir)
    stored = _load(path)
    cases = _retrieve(notebooks_dir, stored)
    return _judge(stored, cases, ANSWER_MODELS, path)


def evaluate_final() -> list[dict[str, Any]]:
    """Судья на 100 вопросах: bge-m3 0.85/0.15, без рерайта, Voyage top-10."""
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    notebooks_dir = _notebooks_dir()
    path = final_answers_path(notebooks_dir)
    stored = _load(path, _header_final())
    cases = _retrieve_final(notebooks_dir, stored)
    return _judge(stored, cases, ANSWER_MODELS, path)


def _judge(
    stored: dict[str, Any],
    cases: Sequence[Mapping[str, Any]],
    models: Sequence[str],
    path: Path,
) -> list[dict[str, Any]]:
    judge = _RouterJudge(JUDGE_MODEL)
    faithfulness = FaithfulnessMetric(
        threshold=SCORE_PASS,
        model=judge,
        include_reason=False,
        async_mode=False,
        evaluation_template=RussianFaithfulnessTemplate,
    )
    correctness = GEval(
        name="Answer Correctness",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        evaluation_steps=list(CORRECTNESS_STEPS),
        model=judge,
        threshold=SCORE_PASS,
        async_mode=False,
    )
    total = len(cases) * len(models)
    done = 0
    fresh_answers = 0
    fresh_scores = 0
    print(
        f"Моделей: {len(models)}. Вопросов: {len(cases)}. Шагов: {total}",
        flush=True,
    )
    for model in models:
        for case in cases:
            item = stored["questions"][case["key"]]["answers"].setdefault(model, {})
            if not item.get("answer"):
                item["answer"] = _answer(model, case)
                fresh_answers += 1
                _save(path, stored)
            if "faithfulness" not in item or "answer_correctness" not in item:
                scores = _score(
                    faithfulness,
                    correctness,
                    case,
                    item["answer"],
                    faith="faithfulness" not in item,
                    correct="answer_correctness" not in item,
                )
                item.update(scores)
                fresh_scores += 1
                _save(path, stored)
            done += 1
            left = total - done
            print(
                f"{done}/{total}, осталось {left}: {model} {case['book']}",
                flush=True,
            )
    print(
        f"Ответов новых {fresh_answers}, оценок новых {fresh_scores}",
        flush=True,
    )
    return _summary(stored, cases, models)


class _RouterJudge(DeepEvalBaseLLM):
    def __init__(self, model: str) -> None:
        self._slug = model
        super().__init__(model)

    def load_model(self) -> str:
        return self._slug

    def generate(self, prompt: str, schema: Any = None, **_: Any) -> str:
        text = _prompt_text(prompt)
        draft = ""
        for max_tokens in (2048, 4096, 4096):
            draft = _complete(
                self._slug,
                text,
                system="""\
Верни только JSON, который просит инструкция.""",
                max_tokens=max_tokens,
                json_mode=True,
                disable_reasoning=False,
            )
            parsed = _json_object(draft)
            if parsed is not None:
                return json.dumps(parsed, ensure_ascii=False)
        repaired = _complete(
            self._slug,
            f"""\
Преврати текст в один JSON-объект. Поля и смысл сохрани.

{draft[:12000]}""",
            system="""\
Верни только JSON.""",
            max_tokens=4096,
            json_mode=True,
            disable_reasoning=False,
        )
        parsed = _json_object(repaired)
        if parsed is None:
            raise ValueError("судья вернул не JSON")
        return json.dumps(parsed, ensure_ascii=False)

    async def a_generate(self, prompt: str, schema: Any = None, **_: Any) -> str:
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return self._slug


def _retrieve(notebooks_dir: Path, stored: dict[str, Any]) -> list[dict[str, Any]]:
    spec = next(item for item in API_DENSE_MODELS if item.name == EMBEDDING)
    embedder = open_embedder(spec)
    reranker = ApiReranker(RerankSpec(RERANKER, api=True))
    client = qdrant_client()
    cases: list[dict[str, Any]] = []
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
                case = _case(
                    book,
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
                _store_case(stored, case)
                cases.append(case)
            print(f"поиск {book}: {len(records)} вопросов", flush=True)
            _save(answers_path(notebooks_dir), stored)
    finally:
        embedder.close()
        reranker.close()
    return cases


def _retrieve_final(
    notebooks_dir: Path, stored: dict[str, Any]
) -> list[dict[str, Any]]:
    spec = next(item for item in API_DENSE_MODELS if item.name == EMBEDDING)
    embedder = open_embedder(spec)
    reranker = ApiReranker(RerankSpec(RERANKER, api=True))
    client = qdrant_client()
    cases: list[dict[str, Any]] = []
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
                    hit.chunk_id: _chapter_slice(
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
                case = {
                    "key": f"{book}\n{_normalize(question)}",
                    "book": book,
                    "question": question,
                    "expected": _text(record["answer"]),
                    "selected_text": _text(record["selected_text"]),
                    "passages": [
                        texts[chunk_id] for chunk_id in top if texts[chunk_id].strip()
                    ],
                }
                _store_case(stored, case)
                cases.append(case)
            print(f"поиск {book}: {len(records)} вопросов", flush=True)
            _save(final_answers_path(notebooks_dir), stored)
    finally:
        embedder.close()
        reranker.close()
    return cases


def _case(
    book: str,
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
) -> dict[str, Any]:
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
        hit.chunk_id: _chapter_slice(
            chapters, hit.chapter_id, hit.char_start, hit.char_end
        )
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
    merged = interleave_branches(original_top, rewrite_top)
    selected = _text(record["selected_text"])
    passages = [texts[chunk_id] for chunk_id in merged if texts[chunk_id].strip()]
    return {
        "key": f"{book}\n{_normalize(question)}",
        "book": book,
        "question": question,
        "expected": _text(record["answer"]),
        "selected_text": selected,
        "passages": passages,
    }


def _store_case(stored: dict[str, Any], case: dict[str, Any]) -> None:
    questions = stored["questions"]
    current = questions.get(case["key"])
    payload = {
        "book": case["book"],
        "question": case["question"],
        "expected": case["expected"],
        "selected_text": case["selected_text"],
        "passages": case["passages"],
        "answers": {} if current is None else current["answers"],
    }
    if current is not None and current["passages"] != case["passages"]:
        payload["answers"] = {}
    questions[case["key"]] = payload


def _chapter_slice(
    chapters: Sequence[Chapter],
    chapter_id: str,
    start: int,
    end: int,
) -> str:
    for chapter in chapters:
        if chapter.chapter_id == chapter_id:
            return chapter.text[start:end]
    raise KeyError(f"нет главы {chapter_id}")


def _answer(model: str, case: Mapping[str, Any]) -> str:
    return _complete(
        model,
        _user_message(
            str(case["question"]),
            str(case["selected_text"]),
            list(case["passages"]),
        ),
        system=ANSWER_SYSTEM,
        max_tokens=1024,
        json_mode=False,
        disable_reasoning=True,
    )


def _score(
    faithfulness: FaithfulnessMetric,
    correctness: GEval,
    case: Mapping[str, Any],
    answer: str,
    *,
    faith: bool,
    correct: bool,
) -> dict[str, float]:
    test_case = LLMTestCase(
        input=str(case["question"]),
        actual_output=answer,
        expected_output=str(case["expected"]),
        retrieval_context=_judge_context(case),
    )
    scores: dict[str, float] = {}
    if faith:
        scores["faithfulness"] = float(
            faithfulness.measure(test_case, _show_indicator=False)
        )
    if correct:
        scores["answer_correctness"] = float(
            correctness.measure(test_case, _show_indicator=False)
        )
    return scores


def _judge_context(case: Mapping[str, Any]) -> list[str]:
    selected = str(case["selected_text"]).strip()
    passages = [str(item) for item in case["passages"]]
    if selected:
        return [selected, *passages]
    return passages or ["Фрагментов нет."]


def _summary(
    stored: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    models: Sequence[str] = ANSWER_MODELS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    questions = stored["questions"]
    for model in models:
        faith = 0
        correct = 0
        for case in cases:
            item = questions[case["key"]]["answers"][model]
            faith += int(float(item["faithfulness"]) >= SCORE_PASS)
            correct += int(float(item["answer_correctness"]) >= SCORE_PASS)
        count = len(cases)
        rows.append(
            {
                "model": model,
                "n": count,
                "faithfulness": faith / count,
                "answer_correctness": correct / count,
            }
        )
    return rows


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


def _header() -> dict[str, Any]:
    return {
        "answer_system": ANSWER_SYSTEM,
        "temperature": ANSWER_TEMPERATURE,
        "embedding": EMBEDDING,
        "dense": RRF_WEIGHTS[0],
        "bm25": RRF_WEIGHTS[1],
        "reranker": RERANKER,
        "judge_model": JUDGE_MODEL,
        "correctness_steps": list(CORRECTNESS_STEPS),
        "faithfulness_prompt": FAITHFULNESS_PROMPT,
    }


def _header_final() -> dict[str, Any]:
    header = _header()
    header["rewrite"] = False
    header["rerank_k"] = TOP_K
    return header


def _drop_scores(
    questions: Mapping[str, Any],
    prompt_key: str,
    score_key: str,
    loaded: Mapping[str, Any],
    header: Mapping[str, Any],
    message: str,
) -> None:
    if loaded.get(prompt_key) == header[prompt_key]:
        return
    cleared = 0
    for item in questions.values():
        answers = item.get("answers") if isinstance(item, dict) else None
        if not isinstance(answers, dict):
            continue
        for answer in answers.values():
            if isinstance(answer, dict) and score_key in answer:
                answer.pop(score_key)
                cleared += 1
    if cleared:
        print(f"{message}: {cleared}.", flush=True)


def _load(path: Path, header: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if header is None:
        header = _header()
    if not path.exists():
        return {**header, "questions": {}}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"кэш генерации не объект: {path}")
    search_keys = (
        "temperature",
        "embedding",
        "dense",
        "bm25",
        "reranker",
        "rewrite",
        "rerank_k",
    )
    for key in search_keys:
        if key in header and loaded.get(key) != header[key]:
            raise ValueError(f"кэш генерации собран другим поиском: {path}")
    for key in ("judge_model", "correctness_steps"):
        if loaded.get(key) != header[key]:
            raise ValueError(f"кэш генерации собран другим судьёй: {path}")
    questions = loaded.get("questions")
    if not isinstance(questions, dict):
        raise ValueError(f"в кэше генерации нет questions: {path}")
    if loaded.get("answer_system") != header["answer_system"]:
        for item in questions.values():
            if isinstance(item, dict):
                item["answers"] = {}
        print("Промпт ответа изменился, старые ответы сброшены.", flush=True)
    else:
        _drop_scores(
            questions,
            "faithfulness_prompt",
            "faithfulness",
            loaded,
            header,
            "Промпт Faithfulness изменился, сброшено оценок",
        )
    loaded.update(header)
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


def _complete(
    model: str,
    user: str,
    *,
    system: str,
    max_tokens: int,
    json_mode: bool,
    disable_reasoning: bool,
) -> str:
    last_error: Exception | None = None
    for _ in range(2):
        try:
            content = _chat(
                model,
                user,
                system=system,
                max_tokens=max_tokens,
                json_mode=json_mode,
                disable_reasoning=disable_reasoning,
            )
            if content.strip():
                return content.strip()
            raise ValueError("в ответе модели нет content")
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
    raise RuntimeError(f"{model} не ответил") from last_error


def _chat(
    model: str,
    user: str,
    *,
    system: str,
    max_tokens: int,
    json_mode: bool,
    disable_reasoning: bool,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "temperature": ANSWER_TEMPERATURE,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if disable_reasoning:
        body["reasoning_effort"] = "none"
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    return _post_chat(body)


def _post_chat(body: Mapping[str, Any]) -> str:
    root = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip(
        "/"
    )
    url = root + "/chat/completions"
    if not root.endswith("/v1"):
        url = root + "/v1/chat/completions"
    data = json.dumps(body).encode("utf-8")
    key = os.environ["OPENROUTER_API_KEY"]
    delay = 1.0
    last: Exception | None = None
    for _ in range(5):
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return _content(payload)
        except _RouterError as exc:
            last = exc
            if exc.code not in {None, 429, 500, 502, 503, 504}:
                raise
            time.sleep(delay)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            last = RuntimeError(f"OpenRouter {exc.code}: {detail}")
            if exc.code not in {429, 500, 502, 503, 504}:
                raise last from exc
            retry_after = exc.headers.get("Retry-After")
            time.sleep(float(retry_after) if retry_after else delay)
        except urllib.error.URLError as exc:
            last = exc
            time.sleep(delay)
        delay = min(delay * 2, 30)
    raise RuntimeError("OpenRouter не ответил: /chat/completions") from last


class _RouterError(RuntimeError):
    def __init__(self, code: int | None, detail: str) -> None:
        self.code = code
        super().__init__(f"OpenRouter {code}: {detail}" if code else detail)


def _content(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise _RouterError(None, "OpenRouter вернул не объект")
    error = payload.get("error")
    choices = payload.get("choices")
    if error is not None or not isinstance(choices, list) or not choices:
        if isinstance(error, dict):
            code = error.get("code")
            message = str(error.get("message") or "в ответе нет choices")
        elif error is not None:
            code = None
            message = str(error)
        else:
            code = None
            message = "в ответе нет choices"
        parsed = code if isinstance(code, int) and not isinstance(code, bool) else None
        raise _RouterError(parsed, message[:300])
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ValueError("в ответе модели нет content")
    return content


def _json_object(text: str) -> dict[str, Any] | None:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    blob = raw[start : end + 1]
    for candidate in (blob, re.sub(r",\s*([\]}])", r"\1", blob)):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts: list[str] = []
        for item in prompt:
            if isinstance(item, dict):
                parts.append(str(item.get("content", item)))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(prompt)


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def _normalize(text: str) -> str:
    return " ".join(text.split())
