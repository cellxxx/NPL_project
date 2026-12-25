import unittest

from schemas import AuditContext, Block, Document, EvidenceRef, Finding, Requirement


class ContractTest(unittest.TestCase):
    def test_document_and_finding_round_trip(self):
        doc = Document(
            doc_id="assignment",
            role="assignment",
            name="assignment.docx",
            blocks=[Block(block_id="p1", text="Выполнить сравнительный анализ")],
        )
        context = AuditContext(documents=[doc])
        ref = EvidenceRef(doc_id="assignment", block_id="p1")
        requirement = Requirement(
            requirement_id="content-001",
            text="Выполнить сравнительный анализ",
            category="content",
            source_ref=ref,
        )
        finding = Finding(
            requirement_id=requirement.requirement_id,
            agent="content",
            status="unknown",
            explanation="Отчёт ещё не загружен.",
        )
        self.assertEqual(AuditContext.model_validate_json(context.model_dump_json()), context)
        self.assertEqual(finding.requirement_id, requirement.requirement_id)
        self.assertEqual(finding.status, "unknown")

    def test_default_lists_are_independent(self):
        left = AuditContext()
        right = AuditContext()
        left.documents.append(Document(doc_id="1", role="report", name="report.docx"))
        self.assertEqual(right.documents, [])


if __name__ == "__main__":
    unittest.main()
