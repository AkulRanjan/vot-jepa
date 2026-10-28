# deps.lock.md

Every repo, model, checkpoint and dataset, pinned to an exact version or commit, with its license.
Licenses are human-owned: `verified_by` stays empty until a human has checked the license at its source.
Nothing marked unverified touches production or training data. See docs/playbook.md "Repos, models and datasets".
"License" below is what the package metadata or model card states, as read by Claude; it is not a verification.

| item | version/commit | license | verified_by |
| --- | --- | --- | --- |
| pytest (dev) | 9.1.1 | MIT (package metadata) | |
| jsonschema | 4.26.0 | MIT (package metadata) | |
| PyYAML | 6.0.3 | MIT (package metadata) | |
| ruff (dev) | 0.17.2 | MIT (package metadata) | |
| mypy (dev) | 2.4.0 | MIT (package metadata) | |
| types-PyYAML (dev) | 6.0.12.20260906 | Apache-2.0 (package metadata) | |
| types-jsonschema (dev) | 4.26.0.20261006 | Apache-2.0 (package metadata) | |
| pipecat-ai[websocket,runner,webrtc] | 1.14.0 | BSD-2-Clause (package metadata) | |
| Silero VAD ONNX (bundled in pipecat-ai 1.14.0: audio/vad/data/silero_vad.onnx) | as bundled | verify | |
| Smart Turn v3.2 CPU ONNX (bundled in pipecat-ai 1.14.0: audio/turn/smart_turn/data) | v3.2 as bundled | BSD 2-clause per playbook; verify | |
| fastapi | 0.162.0 | MIT (package metadata) | |
| uvicorn | 0.54.0 | BSD-3-Clause (package metadata) | |
| httpx | 0.28.1 | BSD-3-Clause (package metadata) | |
| aiohttp | 3.14.5 | Apache-2.0 AND MIT (package metadata) | |
| websockets | 17.3 | BSD-3-Clause (package metadata) | |
| openai (Python SDK, client for vLLM) | 3.37.0 | Apache-2.0 (package metadata) | |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 (package metadata) | |
| loguru | 0.7.3 | MIT (package classifier) | |
| aiortc (via pipecat webrtc extra) | 1.15.0 | BSD-3-Clause (package metadata) | |
| onnxruntime (via pipecat) | 1.31.0 | MIT (package metadata) | |
| vLLM (Docker image vllm/vllm-openai) | v0.31.0 (amd64 sha256:a4a4c0437bf7...) | Apache-2.0 (PyPI metadata) | |
| python base image | 3.13-slim | PSF | |
| mistralai/Voxtral-Mini-4B-Realtime-2602 (streaming ASR) | 2769294da956 | Apache-2.0 (model card tag) | |
| mistralai/Voxtral-Mini-3B-2507 (Talker; Phase 1 decision LLM) | 3060fe34b35b | Apache-2.0 (model card tag) | |
| ResembleAI/chatterbox (TTS weights, multilingual files) | 5bb1f6ee58e5 | MIT (model card tag) | |
| chatterbox-tts (TTS server, GPU box) | 0.1.7 | MIT (package metadata) | |
| torch, transformers, huggingface_hub (pulled by chatterbox-tts 0.1.7: torch==2.6.0, transformers==5.2.0) | as pinned by chatterbox-tts; record resolved versions after first GPU install | verify | |
| openbmb/VoxCPM2 (fallback TTS, not wired yet) | 32279effe8c1 | Apache-2.0 (model card tag) | |
