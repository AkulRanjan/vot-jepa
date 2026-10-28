# tts

- Run (GPU box, `pip install -r requirements-tts.txt`): `uvicorn --factory services.tts.server:create_app --port 8020`.
- `POST /tts {text, language}` returns a 24 kHz mono WAV for one sentence; the gateway resamples to 16 kHz.
- Weights are downloaded by the commit in `config.yaml` (Chatterbox's `from_pretrained` would pull `main`).
- Voices: one approved voice per language, a contracted actor's clip or the built-in voice. There is no way to send
  reference audio through the API, and there must never be one: no cloning of user voices.
- Tests: `tests/test_tts_and_pipeline.py` (server wrapper with a stand-in synthesizer).
