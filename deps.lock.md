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
| vLLM (Docker image vllm/vllm-openai) | v0.31.0@sha256:c1c9f6fd5c109ba7f0546a59f5b2f15fb87f64c77782e90a27b648b42a8e67c3 (index; amd64 sha256:a4a4c0437bf7240089da5f08aa370c4aee17ae5290f7a3b468825ee26c4c3a6b) | Apache-2.0 (PyPI metadata) | |
| python base image | 3.13.15-slim@sha256:7c61056e61ac89e852de05f3dc6fa51a6dd2181797bceed46aa725dd7cb2cd3b (matches the dev venv, Python 3.13.15) | PSF | |
| mistralai/Voxtral-Mini-4B-Realtime-2602 (streaming ASR) | 2769294da9567371363522aac9bbcfdd19447add | Apache-2.0 (model card tag) | |
| mistralai/Voxtral-Mini-3B-2507 (Talker; Phase 1 decision LLM) | 3060fe34b35ba5d44202ce9ff3c097642914f8f3 | Apache-2.0 (model card tag) | |
| ResembleAI/chatterbox (TTS weights, multilingual files) | 5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18 | MIT (model card tag) | |
| chatterbox-tts (TTS server, GPU box) | 0.1.7 | MIT (package metadata) | |
| torch, transformers, huggingface_hub (pulled by chatterbox-tts 0.1.7) | torch 2.6.0, transformers 5.2.0, huggingface_hub 1.33.0 (infra/constraints/tts.txt) | verify | |
| openbmb/VoxCPM2 (fallback TTS voice server, port 8021) | 32279effe8c19989596f05d353d1447f51d9e915 | Apache-2.0 (model card tag) | |
| voxcpm (fallback TTS server, GPU box) | 2.0.3 | Apache-2.0 (package metadata) | |
| torch, transformers, huggingface_hub (pulled by voxcpm 2.0.3) | torch 2.15.0, transformers 5.21.0, huggingface_hub 2.3.0 (infra/constraints/tts-fallback.txt) | verify | |
| huggingface_hub (TTS servers download weights by commit) | 1.33.0 (tts), 2.3.0 (tts-fallback) | Apache-2.0 (package classifier) | |
| uv (dev tool: compiles the hashed locks) | 0.11.6 | MIT OR Apache-2.0 (package metadata) | |
| Every transitive Python package | hashed locks: infra/constraints/{app,tts,tts-fallback}.txt | per package in infra/constraints/licenses.md (generated from PyPI metadata; flagged rows need a human) | |

The images install only these hashed locks (`pip install --require-hashes --no-deps`), so what runs is what is listed.
Regenerate after any requirements change: `uv pip compile <requirements> --python-platform x86_64-manylinux_2_28
--python-version 3.13 --generate-hashes -o infra/constraints/<image>.txt` (app: add `-c` with the dev venv's
`pip freeze` so the image matches what the tests ran), then `python infra/constraints/licenses.py`.

## System 2 (Phase 2)

| item | version/commit | license | verified_by |
| --- | --- | --- | --- |
| redis (redis-py, the bus client) | 8.1.0 | MIT (package metadata) | |
| anthropic (Python SDK, hosted System 2 brain) | 2.3.0 | Apache-2.0 (package classifier) | |
| fakeredis (dev: bus unit tests) | 2.40.0 | BSD-3-Clause (package metadata) | |
| sortedcontainers (dev: pulled by fakeredis) | 2.4.0 | Apache-2.0 (package classifier) | |
| Valkey (Docker image valkey/valkey, the bus) | 8.1.11-alpine@sha256:2602ace2be6569bc2bbb06f873776516ab9089821525be34f4305c67eb9db02a | BSD-3-Clause (project license) | |
| Docker CLI (static binary copied into the app image from docker:cli) | 29.8.1-cli@sha256:018edbc908e08fcc9dbf029c812c34251e9b4719e6f71ca0e5eae2a987d014ca | Apache-2.0 (project license) | |
| Anthropic API, model claude-opus-5-5 (hosted brain, default) | model id pinned in services/agent/config.yaml | Anthropic commercial terms; verify data retention before real user tasks | |
| dots-studio/dots3-note-prev (benchmark brain, not deployed) | 1e1e7b0cd37a3a48a6c8d7fa55d5f9d14377006b | Apache-2.0 (model card tag) | |
| NousResearch/Hermes-4-14B (benchmark brain, not deployed) | d6ce765c8b83f847357b98254be079afa0c6ca76 | Apache-2.0 (model card tag; the playbook says verify) | |
| NousResearch/hermes-agent (read for patterns, not vendored, not installed) | 9fc982ecd0a4b83d0e5fa2a863c7106235aa7d59 | MIT (LICENSE file) | |
| Wikipedia API (lookup tool) | MediaWiki action API, live | Text CC BY-SA 4.0: results keep the source URL; follow Wikimedia's API and robot policies | |
