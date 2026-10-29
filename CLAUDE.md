# voice-agent: rules for Claude Code

## What this is
Turn-based dual-system voice agent. System 1 (gateway, listen heads, decision, Talker, TTS)
answers in under 1 s. System 2 (services/agent) does background work. Full design:
docs/playbook.md. Decisions: docs/decisions/ (read before proposing alternatives).

## Hard rules
- Never edit data/golden/, data/raw/, evals/gates.yaml or deps.lock.md licenses.
- Never mock model outputs in integration tests or report results you did not run.
- Never add a dependency without adding it to deps.lock.md with version and license.
- Never call a library API you have not confirmed in the installed source or pinned docs.
- Audio inside services is 16 kHz mono (Pipecat frames are int16 PCM; our model code uses float32, see
  docs/decisions/0002). Assert sample rate at every boundary.
- Splits are by hashed speaker/user ID. Never split per clip.
- No raw audio or unredacted text in logs or events.
- Thresholds and hyperparameters live in config files, not code.
- The decision service default provider is "open". Do not change it.

## How to work
- Start in plan mode. List files you will touch and how you will test them.
- Small PRs, one service at a time. Run `make test` before saying done.
- If something is ambiguous, stop and ask. Do not guess model IDs, class names or licenses.
- After a decision, write an ADR in docs/decisions/.
- Long GPU jobs: write the script and a dry-run mode; a human launches the real run.

## Commands
- make test | make lint | make eval-golden | make eval-system2 | make test-integration | make up (docker compose)
- Runbooks for the human-run gates: docs/runbooks/phase1-gate.md, phase2-gate.md
