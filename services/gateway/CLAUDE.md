# gateway

Pipecat 1.14.0 pipeline, one per call. Read the installed pipecat source before using any class; 1.x renamed a lot
(PipelineWorker/WorkerRunner, VAD inside LLMUserAggregatorParams, default stop strategy = Smart Turn v3).

- Run: `python -m services.gateway.bot -t webrtc` (port 7860) or `-t twilio`. Replay a WAV: `python -m services.gateway.replay clip.wav`.
- Calls: ASR ws :8000/v1/realtime, Talker :8001/v1, decision :8010, TTS :8020, consent :8030 (`config.yaml`).
- Contracts: `contracts/events.schema.json` (via `Session.emit`), `decision.schema.json`, `tools/*.json`.
- Turn logic lives in `processors.py`: TurnRouter (decision starts in parallel with the Talker), DecisionGate,
  `tool_handler` (runs a call only on act, or after an explicit confirmation turn). Don't bypass it.
- A bare `FrameProcessor()` forwards nothing; use pipecat's `IdentityFilter` for a passthrough.
- Tests: `tests/test_gateway.py`, `tests/test_tts_and_pipeline.py`; real models: `make test-integration`.
