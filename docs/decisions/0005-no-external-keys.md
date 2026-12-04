# 0005: No external API keys

Date: 2026-12-05 · Status: accepted (the System 2 brain change is pending the Phase 2 gate run on the GPU box)

The owner wants the whole project to run with no external API keys or accounts: on a local box, or on a hosted
notebook like Kaggle. Two parts needed one:
- **Jev** (TypeSafe, closed): a disabled stub behind the decision socket (playbook "Optional: Jev plug-in", Phase 6).
- **Anthropic Claude**: System 2's default brain (ADR 0004, decision 2), through `ANTHROPIC_API_KEY`.

## Decisions
1. **Jev is dropped.** The stub (`services/decision/providers/jev.py`), its config block and its pin test are gone.
   `open` stays the default and the only provider. The `DecisionProvider` protocol and `shadow_provider` stay, so
   an open candidate model can still run in shadow mode before promotion (playbook, model promotion path). This
   supersedes the playbook's Jev rows, the Jev plug-in section and Phase 6.
2. **System 2's brain is Voxtral-Mini-3B on the Talker's vLLM server** (`voxtral-mini-3b` in
   `services/agent/config.yaml`), through the existing `OpenAICompatBrain`. That server already runs with
   `--enable-auto-tool-choice --tool-call-parser mistral` for the Talker. So this needs no new model, dependency or
   GPU, and it runs wherever System 1 runs. This is the same reuse as decisions in ADR 0002. `AnthropicBrain` and
   the `anthropic` package are removed. This supersedes ADR 0004 decision 2 and the playbook's "hosted API fallback".
   - **Scope.** Sharing the Talker's server is for single-box profiles: the dev box, a notebook, a laptop.
   - **Staging and production keep the playbook's rule** that the real-time GPU pool is never starved. They serve
     the brain on the System 2 pool: the same weights on their own vLLM server, a change to the entry's `base_url`.
3. **Hermes stays optional.** `hermes-4-14b` (Apache-2.0 open weights, no key) and `dots3-note` remain
   `openai_compat` entries, to serve on hardware that can hold them and pick with `--brain`. No code change is needed
   to use them later. hermes-agent (MIT) was only read for patterns (ADR 0004); its credits stay.
4. **What is left in `.env`** needs no account. `VA_LEDGER_KEY` is a secret the operator generates. `HF_TOKEN` is
   optional, for rate-limited downloads of the public pinned models.

## Consequences
- **Privacy improves.** ADR 0004 decision 7 sent the whole task text, unredacted, to a hosted vendor. The brain
  now runs on our own server. Lookups still send the search queries the brain writes to Wikipedia.
- **Talker latency risk (single-box profiles).** The agent's loops (`agent.workers`, 4; up to `max_tokens` each)
  share the Talker's vLLM batch. Two budgets can slip while background tasks run:
  - the decision service's `provider_timeout_ms` (220), on the same server. A timeout answers `clarify`;
  - the Talker's `stall_secs`, which triggers the retry line.
  The Phase 2 runbook measures both under System 2 load. If they slip, lower `agent.workers` or give the brain its
  own vLLM server.
- **Quality risk.** A 3B audio-chat model on multi-step tool use is unproven. `make eval-system2` measures success
  per task type. If it falls short, serve Hermes-4-14B where the hardware allows.
- **Assistant turns now carry their tool calls or their text, never both or neither.** Text said beside calls is
  dropped from the history, and an empty turn is sent as "(no reply)". Mistral's message validator may refuse
  either shape. That is not confirmed: mistral_common is not installed on the laptop. The guard is safe either way.
- **The brain samples at `temperature` 0.2** (`openai_compat` in the agent config), the Talker's setting for the
  same model.
- **Hermes and dots3-note need tool calling on in their vLLM servers** (`--enable-auto-tool-choice` with that
  model's `--tool-call-parser`; check the parser name in vLLM 0.31.0's docs), as the Talker's server has.

## Dependencies
The `anthropic` SDK and the Anthropic API are gone from `deps.lock.md` (removed with the owner's approval),
`requirements.txt`, `infra/constraints/app.txt` and the regenerated `infra/constraints/licenses.md`. Every package
`anthropic` depended on is still required by openai, pipecat-ai or fastapi. The Voxtral-3B row now names its
System 2 role.

## Not decided here
Running on Kaggle or the 6 GB laptop is a separate plan. Known blockers:
- no Docker in Kaggle notebooks (compose, the Valkey image, the `run_python` sandbox);
- no bf16 on T4 GPUs;
- a live call needs a public URL;
- Voxtral-3B does not fit 6 GB unquantized.

## Revisit when
The Phase 2 gate runs with Voxtral as the brain, or the latency profile shows System 2 load moving the Talker's
p95.
