# gateway

Pipecat 1.14.0 pipeline, one per call. Read the installed pipecat source before using any class; 1.x renamed a lot
(PipelineWorker/WorkerRunner, VAD inside LLMUserAggregatorParams, default stop strategy = Smart Turn v3).

- Run: `python -m services.gateway.bot -t webrtc` (port 7860) or `-t twilio`. The call language comes from
  `language` in the /start body or a TwiML `<Parameter>`. Replay: `python -m services.gateway.replay clip.wav
  [yes.wav] --language es-US`.
- Calls: ASR ws :8000/v1/realtime, Talker :8001/v1, decision :8010, TTS :8020 (fallback :8021), consent :8030.
- Contracts: `contracts/events.schema.json` (via `Session.emit`/`emit_soon`), `decision.schema.json`, `tools/*.json`.
- Turn logic lives in `processors.py`: TurnRouter (decision in parallel with the Talker; audio saved after the
  push), DecisionGate, `tool_handler` (allow-list + schema; runs a call only on act, or on the next turn after an
  explicit yes). Don't bypass it. Rules and their reasons: docs/decisions/0002 and 0003.
- Never put user text in logs: `quiet_logs()` runs every call at INFO; Pipecat logs transcripts at DEBUG.
- Never await disk or events on the turn's path: use `session.emit_soon` / `session.background`.
- A bare `FrameProcessor()` forwards nothing; use pipecat's `IdentityFilter` for a passthrough.
- Tests: `tests/test_gateway.py`, `test_call_handling.py`, `test_tts_client.py`, `test_tts_and_pipeline.py`;
  real models: `make test-integration`.
