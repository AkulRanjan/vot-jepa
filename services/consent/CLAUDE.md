# consent

- Run: `uvicorn --factory services.consent.app:create_app --port 8030`. Data in `$VA_VAR_DIR` (default `var/`).
- API: `POST /consents`, `GET /consents/{id}`, `GET /users/{id}/consent` (gateway session check),
  `POST /consents/{id}/revoke`, `POST /users/{id}/deletion`, `GET /deletion-ledger`.
- `userdata.py` holds the only Phase 1 user-data stores (turn audio, events). Every write goes through
  `may_persist_audio` / `may_keep_text`; deletion clears both and writes the ledger the monthly retrain reads.
- Legal values (release states, TTL) are in `config.yaml` and owned by counsel. Never invent the TTL.
- Never compute or store speaker embeddings or voiceprints.
- Tests: `tests/test_consent.py`.
