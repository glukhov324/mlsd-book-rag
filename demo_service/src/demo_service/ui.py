from __future__ import annotations

import gradio as gr

from .service import RequestError, get_service


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Вопрос по выделению") as demo:
        gr.Markdown(
            "Одна книга. В поиск уходят вопрос и выделенный фрагмент "
            "одной строкой. После поиска фрагменты обрезаются по концу выделения."
        )
        with gr.Row():
            with gr.Column():
                question = gr.Textbox(label="Вопрос", lines=2)
                selected = gr.Textbox(label="Выделенный текст", lines=12)
                button = gr.Button("Спросить")
            with gr.Column():
                meta = gr.Textbox(label="Привязка")
                answer = gr.Textbox(label="Ответ", lines=8)
                passages = gr.Textbox(label="Фрагменты после обрезки", lines=16)
        button.click(
            _ask,
            inputs=[question, selected],
            outputs=[meta, answer, passages],
        )
    return demo


def _ask(question: str | None, selected: str | None) -> tuple[str, str, str]:
    try:
        result = get_service().answer(question or "", selected or "")
    except RequestError as exc:
        raise gr.Error(exc.message) from exc
    meta = (
        f"глава {result.chapter_id}, символы {result.sel_start}–{result.sel_end}, "
        f"фрагментов {len(result.passages)}"
    )
    body = "\n\n".join(
        f"[{index}] {piece.chunk_id}\n{piece.text}"
        for index, piece in enumerate(result.passages, start=1)
    )
    return meta, result.answer or "", body
