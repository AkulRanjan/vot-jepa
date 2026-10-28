# services/decision/policy.py  (thresholds come from config, never hard-coded)
from services.decision.provider import Action, Decision


def route(d: Decision, cfg) -> Action:
    if d.action == "ignore":
        return "ignore"
    if d.needs_system2:
        return "delegate"
    # Tools whose contract sets x-requires-confirmation (payments, deletions, messages) are
    # never auto-acted, whatever the confidence: gates.yaml requires 100% of them confirmed.
    if d.tool_confidence >= cfg.act_threshold and d.tool not in cfg.confirm_required_tools:
        return "act"
    if d.tool_confidence >= cfg.confirm_threshold:
        return "confirm"
    return "clarify"
