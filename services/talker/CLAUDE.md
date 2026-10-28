# talker

- Voxtral Mini 3B on vLLM (`infra/docker-compose.yml`, port 8001, `--tool-call-parser mistral`). `client.py` builds
  the Pipecat `OpenAILLMService` for it and turns `contracts/tools/*.json` into tool schemas (x- keys stripped).
- The gateway sends the current turn as `input_audio` (WAV, 16 kHz) and earlier turns as their transcripts.
- Model, temperature and system prompt are in `config.yaml`; changing the prompt means rerunning `make eval-golden`.
- Phase 4 fine-tunes live in `training/talker/`, not here.
