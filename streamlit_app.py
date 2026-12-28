"""Интерфейс AcademicCheck: загрузка документов и запуск ComplianceAgent.

Запуск: ``streamlit run streamlit_app.py``. Вызов общего оркестратора (оба агента) будет
подключён после интеграции с ContentAgent; пока доступна проверка нормативного соответствия.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from agents.compliance_agent.graph import run_compliance
from agents.llm import LLMError, load_llm_config
from parsers.loader import UnsupportedFormatError, load_document
from parsers.pdf_parser import ScannedPdfError
from schemas import AgentResult, AuditContext, Document

CACHE_DIR = Path("results") / "cache"
STATUS_LABELS = {
    "satisfied": "✅ соответствует",
    "violated": "❌ нарушено",
    "unknown": "❓ неизвестно",
    "not_applicable": "➖ не применимо",
}
RUN_STATUS_LABELS = {"completed": "завершена", "partial": "частичный результат", "failed": "ошибка"}
STOP_REASON_LABELS = {
    "completed": "проверка завершена",
    "max_steps": "исчерпан лимит шагов",
    "deadline": "истекло время",
    "report_missing": "не загружен отчёт",
    "guideline_missing": "не загружены методические указания",
    "no_requirements_extracted": "в методичке не найдено проверяемых требований",
    "extraction_failed": "ошибка извлечения требований",
}


def save_upload(uploaded, directory: Path) -> Path:
    path = directory / Path(uploaded.name).name
    path.write_bytes(uploaded.getvalue())
    return path


def _doc_index(documents: list[Document]) -> dict[str, Document]:
    return {d.doc_id: d for d in documents}


def render_result(result: AgentResult, documents: list[Document]) -> None:
    index = _doc_index(documents)
    cols = st.columns(4)
    cols[0].metric("Статус", RUN_STATUS_LABELS.get(result.status, result.status))
    cols[1].metric("Время, с", f"{result.duration_s:.2f}")
    cols[2].metric("Вызовов", len(result.trace))
    cols[3].metric("Остановка", STOP_REASON_LABELS.get(result.stop_reason or "", result.stop_reason or "—"))

    if not result.findings:
        st.warning("Замечаний нет: " + STOP_REASON_LABELS.get(result.stop_reason or "", "проверка не выполнена"))

    counts: dict[str, int] = {}
    for finding in result.findings:
        counts[finding.status] = counts.get(finding.status, 0) + 1
    if counts:
        st.write(" · ".join(f"{STATUS_LABELS[k]}: {v}" for k, v in counts.items()))

    requirements = {r.requirement_id: r for r in result.requirements}
    st.subheader("Замечания")
    order = {"violated": 0, "unknown": 1, "satisfied": 2, "not_applicable": 3}
    for finding in sorted(result.findings, key=lambda f: order[f.status]):
        requirement = requirements.get(finding.requirement_id)
        title = requirement.text if requirement else finding.requirement_id
        with st.expander(f"{STATUS_LABELS[finding.status]} — {title}", expanded=finding.status == "violated"):
            st.write(finding.explanation)
            if finding.expected is not None or finding.actual is not None:
                st.write(f"**Требуется:** {finding.expected}  \n**Фактически:** {finding.actual}")
            if finding.suggestion:
                st.write(f"**Что сделать:** {finding.suggestion}")
            if requirement:
                ref = requirement.source_ref
                st.caption(f"Источник правила: {ref.doc_id} / {ref.block_id}" + (f" — «{ref.quote}»" if ref.quote else ""))
            for ref in finding.evidence_refs:
                doc = index.get(ref.doc_id)
                block = next((b for b in doc.blocks if b.block_id == ref.block_id), None) if doc else None
                where = f"{ref.doc_id} / {ref.block_id}" + (f" (стр. {block.page})" if block and block.page else "")
                st.code(f"{where}\n{(block.text if block else ref.quote or '')[:300]}", language=None)

    with st.expander("Реестр требований"):
        st.dataframe(
            [
                {
                    "ID": r.requirement_id,
                    "Требование": r.text,
                    "Применимо": {True: "да", False: "нет", None: "?"}[r.applicable],
                    "Источник": f"{r.source_ref.doc_id}/{r.source_ref.block_id}",
                }
                for r in result.requirements
            ],
            use_container_width=True,
        )
    with st.expander("История вызовов"):
        st.dataframe(
            [
                {"Инструмент": e.tool_name, "Статус": e.status, "Время, с": round(e.duration_s, 4), "Детали": e.detail or ""}
                for e in result.trace
            ],
            use_container_width=True,
        )


def main() -> None:
    st.set_page_config(page_title="AcademicCheck", layout="wide")
    st.title("AcademicCheck")
    st.caption("ComplianceAgent: проверка структуры и оформления отчёта по методическим указаниям")

    try:
        llm_ready = load_llm_config() is not None
    except LLMError as exc:
        llm_ready = False
        st.error(str(exc))
    st.info(
        "LLM подключена (извлечение требований через модель)."
        if llm_ready
        else "LLM не настроена (нет API.json / .env): требования извлекаются правилами (regex). "
        "Образец настроек — API.example.json."
    )

    left, right = st.columns(2)
    report_file = left.file_uploader("Отчёт (DOCX)", type=["docx"])
    guideline_file = right.file_uploader("Методические указания (DOCX или текстовый PDF)", type=["docx", "pdf"])
    template_file = right.file_uploader("Шаблон документа (необязательно)", type=["docx", "pdf"])

    priority_choice = "не задан"
    if template_file is not None:
        priority_choice = st.radio(
            "Приоритет источников при конфликте требований",
            ["не задан", "методичка выше шаблона", "шаблон выше методички"],
            horizontal=True,
        )
    priority = {
        "методичка выше шаблона": ["guideline", "template"],
        "шаблон выше методички": ["template", "guideline"],
    }.get(priority_choice)

    max_steps = st.slider("Лимит шагов агента", min_value=4, max_value=12, value=8)
    use_llm = st.checkbox("Использовать LLM, если настроена", value=True)

    if not st.button("Проверить", type="primary"):
        return
    if report_file is None or guideline_file is None:
        st.warning("Загрузите отчёт и методические указания.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        try:
            documents = [
                load_document(save_upload(report_file, directory), "report", "report"),
                load_document(save_upload(guideline_file, directory), "guideline", "guideline"),
            ]
            if template_file is not None:
                documents.append(load_document(save_upload(template_file, directory), "guideline", "template"))
        except (UnsupportedFormatError, ScannedPdfError, FileNotFoundError) as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # повреждённый файл и т. п.
            st.error(f"Не удалось прочитать документ: {type(exc).__name__}: {exc}")
            return

    context = AuditContext(documents=documents, max_steps=max_steps)
    with st.spinner("Агент проверяет отчёт…"):
        result = run_compliance(context, use_llm=use_llm, priority=priority, cache_dir=CACHE_DIR)
    render_result(result, documents)


main()
