from schemas import AuditContext, AuditResult


def run_audit(context: AuditContext) -> AuditResult:
    raise NotImplementedError("Integrate both agents and aggregate their results")
