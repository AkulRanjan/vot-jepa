# Runbook: bring up the GPU box and run the Phase 1 gate

Who: a human on the dev box. Claude Code wrote the code; nothing below has run on GPUs yet, so expect a round of
fixes. Paste failures back into a Claude Code session on the box.

Gate (playbook, Phase 1): a live call works in English and Spanish; the golden eval runs end to end; p50 and p95
latency per stage are recorded; counsel has reviewed the consent flow.

## 1. Machine
- Linux x86_64, two NVIDIA GPUs, a recent NVIDIA driver, the NVIDIA Container Toolkit, and Docker Compose v2.
- GPU 0: the Talker (Voxtral Mini 3B; it also answers the decision service). GPU 1: streaming ASR (Voxtral Realtime
  4B, `--gpu-memory-utilization 0.55`), Chatterbox and VoxCPM2. 24 GB per card is an estimate, not a measurement.
  If a TTS server runs out of memory, lower the ASR's `--gpu-memory-utilization` in `infra/docker-compose.yml`.
- Python 3.13 on the host for the tests (the images use 3.13.15).

## 2. Configure
```sh
cp .env.example .env
sed -i "s/^VA_LEDGER_KEY=.*/VA_LEDGER_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')/" .env
python3.13 -m venv .venv
.venv/bin/pip install --require-hashes --no-deps -r infra/constraints/app.txt   # exactly what the images run
.venv/bin/pip install -r requirements-dev.txt
git config core.hooksPath .githooks
```

## 3. Start
```sh
make up        # first start downloads the model weights (roughly 25-30 GB, an estimate) into hf-cache
```
Wait until each service is ready, then check:
```sh
curl -s localhost:8010/health                                    # decision
curl -s -o /dev/null -w '%{http_code}\n' localhost:8030/users/nobody/consent   # consent: 404 = up
curl -s -X POST localhost:8020/tts -H 'content-type: application/json' \
     -d '{"text": "Hello, this is a test.", "language": "en-US"}' -o en.wav    # Chatterbox
curl -s -X POST localhost:8021/tts -H 'content-type: application/json' \
     -d '{"text": "Hola, esto es una prueba.", "language": "es-US"}' -o es.wav  # VoxCPM2 fallback
```
Listen to both WAVs: wrong voice, noise or silence means a TTS fix before anything else.

## 4. Tests with real models
```sh
make test
make test-integration     # 4 tests: send_message waits for confirmation; runs after "yes"; not after "no";
                          # a Spanish call speaks Spanish. Never skipped: a down server fails them.
```
The run prints per-stage latency. In Claude Code, the `latency-profiler` subagent runs it and reports p50 and p95.

## 5. Set the measured values
In `services/gateway/config.yaml`: `asr_ttfs_p99_secs` (from the latency report, or pipecat-ai/stt-benchmark),
`asr_done_timeout_secs`, `tts_timeout_secs`. In `services/talker/config.yaml`: `stall_secs`. Re-run step 4.

## 6. Live calls (gate: English and Spanish)
- Browser: open `http://<box>:7860/client/`. The test client sends no call settings, so for Spanish restart the
  gateway with `VA_DEFAULT_LANGUAGE=es-US`.
- Phone (Twilio): point the number's voice webhook at TwiML that streams to the gateway, and pass the language:
  ```xml
  <Response><Connect><Stream url="wss://<public-host>/ws">
    <Parameter name="language" value="es-US"/>
  </Stream></Connect></Response>
  ```
  The gateway needs a public HTTPS/WSS address for Twilio (e.g. a tunnel); run it with `-t twilio`.
- Try, in each language:
  - a request that sends a message (it must read it back and wait for a "yes");
  - a "no";
  - a cough or TV noise during the confirmation;
  - talking over the recording notice (you are muted until it ends);
  - asking for something that needs research (it should hand off; System 2 is Phase 2).

## 7. Golden set and eval
- Record real people (phones, cars, speakerphone, noise, US regional accents, Indian-English, Latino-English,
  Spanglish), 500 to 1,000 utterances per launch language, split by speaker.
- Include two-turn items for every confirm-required tool: the request, then a follow-up clip ("yes", "no", noise).
- Write `data/golden/manifest.jsonl` (format at the top of `evals/golden_eval.py`). Claude Code cannot write
  there; that is deliberate.
- `make eval-golden`, read the report in `evals/reports/`, then copy the first accepted one to
  `evals/reports/production.json` (the baseline later runs are gated against).

## 8. People, not code
- Counsel: review the consent flow and copy, set `raw_audio_ttl_days` in `services/consent/config.yaml`, and
  confirm the release states (IL, TX, WA) and that keeping audio needs both `record` and `train_audio`.
- Licenses: check every row of `deps.lock.md` and the 19 flagged rows in `infra/constraints/licenses.md` (pykakasi
  is GPL-3.0+ and comes in with chatterbox-tts), then fill in `verified_by`.
- Gates: confirm or change the numbers in `evals/gates.yaml`.
- A native speaker reviews the confirmation words per language (`confirm_words` in the gateway config).
