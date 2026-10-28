# services/decision/providers/jev.py  (stub, off by default)
class JevDecisionProvider:
    name = "jev"

    def __init__(self, model: str = "jev-1.13.0"):   # pinned; never "jev-latest"
        # Install typesafe-sdk and confirm its import path and call signature
        # against the pinned SDK version's docs before writing this file.
        self.model = model

    async def decide(self, req, timeout_ms):
        raise NotImplementedError("Implement in the Jev phase after reading the pinned SDK docs")
