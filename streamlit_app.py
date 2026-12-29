"""AcademicCheck: совместная проверка содержания и оформления в Streamlit."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from orchestration.graph import run_audit
from evaluation.multi_agent.cases import demo_case
from parsers.loader import UnsupportedFormatError, load_document
from parsers.pdf_parser import ScannedPdfError
from schemas import AgentResult, AuditContext, Document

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


def save_upload(uploaded, directory: Path, role: str) -> Path:
    folder = directory / role
    folder.mkdir(exist_ok=True)
    path = folder / Path(uploaded.name).name
    path.write_bytes(uploaded.getvalue())
    return path


def _doc_index(documents: list[Document]) -> dict[str, Document]:
    return {d.doc_id: d for d in documents}


def render_result(result: AgentResult, documents: list[Document]) -> None:
    index = _doc_index(documents)
    cols = st.columns(3)
    cols[0].metric("Статус", RUN_STATUS_LABELS.get(result.status, result.status))
    cols[1].metric("Время, с", f"{result.duration_s:.2f}")
    cols[2].metric("Вызовов", len(result.trace))
    if result.stop_reason:
        st.caption("Причина остановки: " + STOP_REASON_LABELS.get(result.stop_reason, result.stop_reason))

    if not result.findings:
        st.warning("Нет результатов проверки: " + STOP_REASON_LABELS.get(result.stop_reason or "", result.stop_reason or "проверка не выполнена"))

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
    st.caption("Проверка студенческих отчётов: содержательное и нормативное соответствие")

    mode = st.radio("Источник документов", ["Демонстрационный пример", "Свои документы"], horizontal=True)
    inputs = []
    priority = None
    if mode == "Свои документы":
        left, right = st.columns(2)
        report = left.file_uploader("Отчёт (DOCX)", type=["docx"])
        assignment = left.file_uploader("Индивидуальное задание", type=["docx", "pdf", "txt"])
        comments = left.file_uploader("Замечания руководителя (необязательно)", type=["docx", "pdf", "txt"])
        guideline = right.file_uploader("Методические указания", type=["docx", "pdf", "txt"])
        template = right.file_uploader("Шаблон с текстом требований (необязательно)", type=["docx", "pdf", "txt"])
        inputs = [(report, "report", "report"), (assignment, "assignment", "assignment"),
                  (guideline, "guideline", "guideline"), (comments, "comments", "comments"),
                  (template, "guideline", "template")]
        if template is not None:
            selection = st.radio("Приоритет при конфликте источников",
                                 ["не задан", "методичка выше шаблона", "шаблон выше методички"])
            priority = {"методичка выше шаблона": ["guideline", "template"],
                        "шаблон выше методички": ["template", "guideline"]}.get(selection)
    else:
        st.info("Синтетический отчёт НИР, индивидуальное задание и методичка. "
                "В отчёте намеренно заложены ошибки содержания и оформления.")
        with st.expander("Посмотреть документы демо"):
            preview = demo_case().content_case.context
            for doc in preview.documents:
                st.markdown(f"**{doc.name}**")
                st.text("\n".join(b.text for b in doc.blocks if b.text))

    max_steps = st.slider("Лимит шагов на каждого агента", min_value=4, max_value=12, value=8)
    use_llm = st.checkbox("Использовать LLM в ComplianceAgent", value=True,
                          help="Если снять флажок, оформление проверяется по извлечённым regex-правилам. "
                               "ContentAgent всегда использует модель.")
    st.caption("Для ContentAgent нужен настроенный .env. Текст может отправляться внешнему LLM-провайдеру; "
               "используйте обезличенные документы.")

    if st.button("Проверить", type="primary"):
        st.session_state.pop("audit", None)
        if mode == "Свои документы":
            if any(file is None for file, _, _ in inputs[:3]):
                st.warning("Загрузите отчёт, индивидуальное задание и методические указания.")
                return
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    documents = [load_document(save_upload(file, Path(tmp), doc_id), role, doc_id)
                                 for file, role, doc_id in inputs if file is not None]
                except (UnsupportedFormatError, ScannedPdfError, FileNotFoundError) as exc:
                    st.error(str(exc))
                    return
                except Exception as exc:
                    st.error(f"Не удалось прочитать документ: {type(exc).__name__}: {exc}")
                    return
            context = AuditContext(documents=documents, max_steps=max_steps)
        else:
            context = demo_case(max_steps).content_case.context
        with st.spinner("ContentAgent и ComplianceAgent последовательно проверяют отчёт…"):
            result = run_audit(context, use_compliance_llm=use_llm, priority=priority)
        st.session_state["audit"] = (result, context.documents, mode)

    if "audit" not in st.session_state:
        return
    result, documents, previous_mode = st.session_state["audit"]
    if previous_mode != mode:
        return
    st.divider()
    st.subheader("Результат проверки")
    cols = st.columns(4)
    cols[0].metric("Статус", RUN_STATUS_LABELS[result.status])
    cols[1].metric("Общее время", f"{result.duration_s:.2f} с")
    cols[2].metric("Нарушения", sum(f.status == "violated" for f in result.findings))
    cols[3].metric("Не подтверждено", sum(f.status == "unknown" for f in result.findings))
    content_tab, compliance_tab = st.tabs(["ContentAgent — содержание", "ComplianceAgent — оформление"])
    with content_tab:
        if result.content is not None:
            render_result(result.content, documents)
    with compliance_tab:
        if result.compliance is not None:
            render_result(result.compliance, documents)
    st.download_button("Скачать результаты JSON", result.model_dump_json(indent=2),
                       "academic_check_result.json", mime="application/json")


main()
