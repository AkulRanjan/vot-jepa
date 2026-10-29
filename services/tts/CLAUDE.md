# tts

- Two servers, same API, separate images (their torch/transformers/gradio pins conflict):
  - Chatterbox (primary): `uvicorn --factory services.tts.server:create_app --port 8020` (`requirements-tts.txt`).
  - VoxCPM2 (fallback voice): `uvicorn --factory services.tts.server:create_fallback_app --port 8021`
    (`requirements-tts-fallback.txt`). The gateway switches a call to it when Chatterbox fails.
- `POST /tts {text, language}` returns a mono 16-bit WAV for one sentence; the gateway checks the header and
  resamples to 16 kHz.
- Weights are downloaded by the full commit in `config.yaml` (`from_pretrained` would pull `main`).
- Voices: one approved voice per language, a contracted actor's clip or the built-in voice (VoxCPM2 has none: a
  fixed-seed synthetic anchor clip stands in). There is no way to send reference audio through the API, and there
  must never be one: no cloning of user voices.
- Tests: `tests/test_tts_and_pipeline.py` (server wrappers with a stand-in synthesizer).
