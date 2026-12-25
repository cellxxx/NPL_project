from schemas import AgentResult, AuditContext


def run_compliance(context: AuditContext) -> AgentResult:
    raise NotImplementedError("ComplianceAgent: implement the LangGraph agent loop")
