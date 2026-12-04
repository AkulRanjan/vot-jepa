# decision

- Run: `uvicorn --factory services.decision.app:create_app --port 8010`. `POST /decide` (DecisionRequest -> Decision).
- Contract: `contracts/decision.schema.json`, kept in sync with `provider.py` by `tests/test_contracts.py`.
- Every provider runs inside `with_timeout_fallback`: on timeout, error or an invalid decision it answers `clarify`.
- Default provider is `open` (CLAUDE.md hard rule) and the only one built. Jev was dropped: it needs a vendor key
  (docs/decisions/0005). Shadow mode is not built yet.
- Thresholds (act, confirm, ignore, delegate), timeouts, prompts and the calibration temperature live in
  `config.yaml`. The confirm-required tools
  come from `contracts/tools/*.json` (`x-requires-confirmation`), never from config.
- Tests: `tests/test_decision.py`, `tests/test_decision_service.py`.
