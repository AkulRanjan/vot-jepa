# Voice Agent Build Playbook: Implementing with Claude Code

Oct 7, 2026 · @Akul Ranjan

## Summary and key decisions

We are building a turn-based, dual-system voice agent for US users: a fast open System 1 that listens, decides and talks, and a slower always-on System 2 agent that does multi-step work in the background. Everything on the critical path is open source and self-hostable. Jev is out of v1 but has a ready socket to plug into later.

> **Amended by [ADR 0005](decisions/0005-no-external-keys.md) (2026-12-05):** no external API keys. Jev is dropped, along with its plug-in section and Phase 6. System 2's brain is self-hosted (Voxtral on the Talker's server by default), with no hosted-API fallback. Where this playbook says otherwise, the ADR wins.

| Decision | v1 choice | Why | Revisit when |
| --- | --- | --- | --- |
| Languages | English + Spanish at launch, French behind a flag, Hindi as a later stage | English and Spanish cover most US users; Hindi data is thin | Hindi golden set and 500+ hours of clean data exist |
| Interaction mode | Turn-based, barge-in allowed | Far easier to train, debug and connect to tools than full duplex | v1 metrics are stable for 2 months |
| Streaming ASR | Voxtral Realtime 4B | Open weights, Apache 2.0, built for streaming | A better open streaming model ships |
| Talker (speech-LLM) | Voxtral Mini 3B, fine-tuned | Already maps audio to text and tool calls | Fine-tuning plateaus on the golden set |
| Audio decision heads | Small JEPA encoder + classifier heads | Reads tone, pauses and language that text loses; learns from unlabeled audio | JEPA heads lose to the WavLM fallback in evals |
| Text decision layer | Open decision service (heads + small LLM with structured output) | Jev is closed, early access and text-only | Jev passes shadow-mode evals for 4 straight weeks |
| Jev | Dropped from the critical path, kept as a plugin with shadow mode | Avoids vendor lock-in while keeping the option open | Same as above |
| System 2 | Dots-style always-on agent, built on open Hermes Agent patterns | Persistent goals, memory, background work, callbacks | Never: this layer is ours |
| System 2 brain | dots3-note (open) or a Hermes model, with a hosted API fallback | Open weights first; API covers capacity gaps | Self-hosted cost beats API at our volume |
| Orchestration | Pipecat | Open, Python, handles VAD, interruptions and model swaps | n/a |

What is deliberately out of v1: full-duplex speech, voice cloning, speaker identification or voiceprints, Hindi in production, and training a speech model from scratch.

## Architecture

Three layers: a real-time System 1 loop that must answer in under a second, a System 2 agent that works asynchronously, and a data flywheel that only ever touches opted-in data. The Talker is highlighted because it is the main model we train.

&#91;embedded content: architecture · System 1, System 2, data flywheel\]

Audio flows down through System 1 and back to the user as speech; System 2 is reached only through a delegate task and answers back through the Talker; new checkpoints return to serving only through the registry's release gates.

### How one turn flows

1. Caller audio reaches the gateway; Silero VAD feeds both the listen heads and streaming ASR.
2. The listen heads score turn end; when the turn ends, the decision service gets the transcript plus the audio cues.
3. The decision service returns a tool, an action and a delegate flag with calibrated confidence. The policy routes to act, confirm, clarify or delegate.
4. The Talker speaks the reply and fills free-text tool arguments, or says a filler line on delegate. TTS streams from the first sentence.
5. On delegate, System 2 works in the background and returns a result for the Talker to speak, or calls the user back.
6. Redacted events, and audio from opted-in sessions, flow into the flywheel.

## Repos, models and datasets

Pin every item below to an exact version or commit in `deps.lock.md` on day one, and record its license there. Anything marked "verify" must have its license checked by a human before it touches production or training data.

### Runtime (System 1)

| Item | Role in our stack | License | When |
| --- | --- | --- | --- |
| [pipecat-ai/pipecat](https://github.com/pipecat-ai/pipecat) | Orchestrator: transport, VAD, interruptions, pipeline | verify | Phase 1 |
| [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn) | Turn-end baseline and fallback; its open datasets train our JEPA turn head | BSD 2-clause | Phase 1 |
| [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | Voice activity detection on CPU | verify | Phase 1 |
| [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Streaming ASR, 13 languages | Apache 2.0 | Phase 1 |
| Voxtral Mini 3B (mistralai on Hugging Face) | Talker base model to fine-tune | verify | Phase 1 baseline, Phase 4 fine-tune |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | Serving the Talker and System 2 brain | verify | Phase 1 |
| [Chatterbox Multilingual](https://huggingface.co/ResembleAI/chatterbox) | TTS, 23 languages, LatAm Spanish and Hindi fine-tunes | MIT | Phase 1 |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Fallback streaming TTS, includes Hindi and Spanish | Apache 2.0 | Fallback |

### Listen heads (JEPA)

| Item | Role | License | When |
| --- | --- | --- | --- |
| [gioannides/s-jepa](https://github.com/gioannides/s-jepa) | Small JEPA speech encoder (51.8M params) for decision heads | verify | Phase 3 |
| WavLM Base Plus (microsoft on Hugging Face) | Fallback encoder if JEPA heads underperform | verify | Fallback |

### System 2

| Item | Role | License | When |
| --- | --- | --- | --- |
| [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) | Reference harness: agent loop, skills, memory, sandboxed backends. We copy patterns; we do not run it as-is in production | MIT | Phase 2 |
| dots3-note preview (dots-studio on Hugging Face) | Open System 2 brain: 280B MoE, 16B active, 512K context | Apache 2.0 | Phase 2 benchmark |
| A Hermes-family model (NousResearch on Hugging Face) | Smaller alternative brain | verify | Phase 2 benchmark |

### Training and data

| Item | Role | License | When |
| --- | --- | --- | --- |
| [huggingface/transformers](https://github.com/huggingface/transformers), peft, trl | Fine-tuning, LoRA, DPO | Apache 2.0 | Phase 4 |
| [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) + NeMo Speech Data Processor | Audio cleaning and pseudo-labelling pipeline | verify | Phase 3 |
| [lhotse-speech/lhotse](https://github.com/lhotse-speech/lhotse) | Audio manifests, duration bucketing | verify | Phase 3 |
| Whisper large-v3 | Second teacher for pseudo-label agreement | verify | Phase 3 |
| Granary, Common Voice, Multilingual LibriSpeech | Public English, Spanish, French audio | verify each | Phase 3 |
| IndicVoices (AI4Bharat) | Hindi audio | CC BY 4.0 | Hindi stage |
| [microsoft/presidio](https://github.com/microsoft/presidio) | PII detection and redaction in transcripts | verify | Phase 2 |
| DVC or lakeFS | Dataset versioning and lineage | verify | Phase 3 |
| Weights and Biases or MLflow | Experiment tracking | verify | Phase 3 |

### Optional: Jev plug-in (not on the critical path)

| Item | Role | When |
| --- | --- | --- |
| `typesafe-sdk` (Python) | Official Jev client; pin `jev-1.13.0` rather than `jev-latest` | After v1, shadow mode only |
| `system-one-adapter` (Python) | Runs the same typed questions against other LLM APIs, for side-by-side comparison | Same |

Do not install anything from IndicVoices-R (CC BY-ND), any non-commercial checkpoint, or any repo with no license file.

## Monorepo layout and core interfaces

One monorepo, one service per box in the architecture, and shared JSON contracts that every service validates against. Contracts come first: Claude Code writes far better code against a schema it can read than against a description.

```
voice-agent/
├── CLAUDE.md                 # root rules for Claude Code (section: Working with Claude Code)
├── deps.lock.md              # every repo/model/dataset: version, commit, license
├── docs/
│   ├── decisions/            # one ADR per decision, numbered
│   ├── playbook.md           # this document, exported
│   └── runbooks/             # on-call, rollback, deletion requests
├── contracts/                # JSON Schemas shared by all services
│   ├── events.schema.json
│   ├── decision.schema.json
│   └── tools/                # one schema per tool the agent can call
├── services/
│   ├── gateway/              # Pipecat pipeline, transport, session state
│   ├── listen_heads/         # JEPA encoder + heads (turn end, barge-in, language, frustration)
│   ├── decision/             # DecisionProvider: open | jev | shadow
│   ├── talker/               # client for the speech-LLM served by vLLM
│   ├── tts/                  # TTS server
│   ├── agent/                # System 2 harness
│   └── consent/              # consent, retention, deletion API
├── data/
│   ├── pipeline/             # ingest → VAD split → LID → pseudo-label → filter
│   ├── manifests/            # Lhotse manifests, DVC-tracked
│   └── golden/               # read-only golden set, never used for training
├── training/
│   ├── talker/               # sft.py, dpo.py, configs/
│   ├── heads/                # jepa_pretrain.py, heads_train.py, calibrate.py
│   └── decision/             # distill.py (open replacement for any vendor model)
├── evals/
│   ├── golden_eval.py
│   ├── metrics/              # wer.py, tool_match.py, calibration.py, latency.py
│   └── gates.yaml            # release thresholds, owned by humans
├── infra/                    # docker-compose.yml, k8s/, GPU node pools
└── .claude/                  # agents/, commands/, settings.json (hooks)
```

### The decision socket (where Jev plugs in later)

Every decision goes through one protocol. v1 ships only the open provider; Jev and shadow mode are a config change, not a rewrite.

```python
# services/decision/provider.py
from dataclasses import dataclass, field
from typing import Literal, Protocol

Action = Literal["act", "confirm", "clarify", "delegate", "ignore"]

@dataclass(frozen=True)
class DecisionRequest:
    session_id: str
    turn_id: str
    transcript: str                    # latest ASR text for this turn, PII-redacted for vendors
    language: str                      # BCP-47, from the listen heads
    audio_cues: dict[str, float]       # e.g. {"turn_end": p, "frustration": p}
    tool_names: tuple[str, ...]        # allow-listed tools for this tenant
    history: tuple[str, ...] = ()      # last N turns, redacted

@dataclass(frozen=True)
class Decision:
    tool: str | None                   # one of tool_names, or None
    tool_confidence: float             # calibrated probability, 0..1
    action: Action
    action_confidence: float
    needs_system2: bool
    provider: str                      # "open" | "jev" | ...
    latency_ms: float
    raw: dict = field(default_factory=dict)  # provider payload, logged, never acted on

class DecisionProvider(Protocol):
    name: str
    async def decide(self, req: DecisionRequest, timeout_ms: int) -> Decision: ...
```

```python
# services/decision/policy.py  (thresholds come from config, never hard-coded)
def route(d: Decision, cfg) -> Action:
    if d.action == "ignore":
        return "ignore"
    if d.needs_system2:
        return "delegate"
    if d.tool_confidence >= cfg.act_threshold:
        return "act"
    if d.tool_confidence >= cfg.confirm_threshold:
        return "confirm"
    return "clarify"
```

Three providers sit behind the protocol:

1. `OpenDecisionProvider` (v1 default): listen-head scores plus a small LLM with JSON-schema-constrained output, then temperature-scaled for calibration.
2. `JevDecisionProvider` (disabled stub): maps the tool to a Choice over `tool_names` (Jev caps a Choice at 255 options), `needs_system2` to a Noul, and `action` to a Choice. Jev reads text only, so `audio_cues` are serialized into the state as JSON.
3. `ShadowDecisionProvider(primary, shadow)`: returns the primary decision, runs the shadow in a background task with its own timeout, and logs both for comparison. It must never block the turn.

Every provider is wrapped in `with_timeout_fallback()`: on timeout or error it returns `action="clarify"` with `provider="fallback"`, so a slow vendor can never stall the call.

```python
# services/decision/providers/jev.py  (stub, off by default)
class JevDecisionProvider:
    name = "jev"

    def __init__(self, model: str = "jev-1.13.0"):   # pinned; never "jev-latest"
        # Install typesafe-sdk and confirm its import path and call signature
        # against the pinned SDK version's docs before writing this file.
        self.model = model

    async def decide(self, req, timeout_ms):
        raise NotImplementedError("Implement in the Jev phase after reading the pinned SDK docs")
```

```yaml
# services/decision/config.yaml  (starting values; tune on the golden set)
decision:
  provider: open            # open | jev | shadow
  shadow_provider: null     # set to jev only in the Jev phase
  timeout_ms: 250
  act_threshold: 0.85
  confirm_threshold: 0.55
  jev:
    model: jev-1.13.0
    enabled_tenants: []
```

### Other contracts to write before any service code

- `events.schema.json`: every event carries `session_id`, `turn_id`, ISO timestamp, `consent_id` (or null), language, and per-stage latency. No raw audio or unredacted text in events.
- `tools/*.json`: one schema per tool with required arguments, which arguments are free text (must come from the Talker), and whether the tool needs confirmation regardless of confidence (payments, deletions, sending messages).
- `delegate.schema.json`: the task System 1 hands to System 2 (goal, slots filled so far, deadline, callback channel) and the result it gets back (spoken summary, structured result, status).

## Connections, latency and deployment

The gateway owns the call; every other service is called by it or listens on the event bus. Each connection has a timeout and a defined failure behavior, so no single slow service can freeze a conversation.

### Connection map

| From → To | Protocol | Carries | On failure |
| --- | --- | --- | --- |
| User device → gateway | WebRTC via Pipecat transport; phone via Twilio media streams | Caller audio. Phone audio arrives at 8 kHz and is resampled to 16 kHz once, in the gateway | Drop the call cleanly and log it |
| Gateway → Silero VAD, Smart Turn | In-process | 16 kHz mono PCM | Fall back to a fixed silence timeout |
| Gateway → listen heads | gRPC stream | PCM frames in; turn-end, barge-in, language, frustration scores out | Use Smart Turn alone |
| Gateway → streaming ASR | Streaming API of the pinned serving stack (verify which one supports Voxtral Realtime streaming) | PCM in; partial and final transcripts out | Retry once, then apologise and ask the user to repeat |
| Gateway → decision service | HTTP/JSON, async, 250 ms timeout | `DecisionRequest` in, `Decision` out | `clarify` fallback |
| Gateway → Talker | OpenAI-compatible endpoint on vLLM, streaming | Audio + history + tool schemas in; tokens and tool calls out | Canned "one moment" line, then retry |
| Gateway → TTS | WebSocket, streaming | Text chunks in; audio chunks out | Switch to the fallback TTS voice |
| Gateway → System 2 | Task queue (Redis Streams or NATS) | `delegate` task in; result event back on the same bus | Tell the user the task is queued and will call back |
| System 2 → tools | HTTP or MCP, per-tenant allow-list | Tool calls and results | Retry with backoff; report failure to the user |
| All services → event bus → consent gate → store | Async publish | Redacted events; audio only for opted-in sessions | Buffer locally; never block the call |

### Latency budget (our targets, measured end of user speech to first reply audio)

| Stage | Target | Runs |
| --- | --- | --- |
| End-of-turn detection (VAD + Smart Turn or JEPA head) | 200–300 ms | Serial |
| Decision service | ≤ 250 ms | In parallel with Talker prefill |
| Talker first token | 200–400 ms | Serial |
| TTS first audio chunk | about 150 ms | Serial, starts on the first sentence |
| Total | under 1 s |  |

The decision service runs in parallel with Talker prefill, not before it. If the decision says `delegate`, the Talker's first sentence becomes the filler line ("Give me a second, checking that").

### Deployment

- **Dev box:** two GPUs (one for the Talker, one shared by ASR and TTS), heads on CPU, System 2 on a hosted API. Everything runs from `infra/docker-compose.yml`.
- **Staging and production:** Kubernetes with separate GPU pools for real-time models and for System 2. The real-time pool must never be starved by batch or training jobs.
- **System 2 brain:** dots3-note activates only 16B parameters per token but all 280B must be in GPU memory, so it needs a multi-GPU node. Until volume justifies that, keep the hosted API fallback.
- **Region:** US regions close to users. Keep training data in the same region as the consent records that cover it.

### Secrets

- Keys live in a secrets manager and are injected at runtime. `.env` files are git-ignored and contain dev keys only.
- Claude Code never gets production credentials. Hooks block commits containing key patterns (section: Working with Claude Code).
- Vendor keys (TypeSafe, hosted LLM APIs) are scoped per environment so a dev leak cannot touch production.

## Data pipeline, consent and privacy

No user audio enters storage or training without a recorded, purpose-specific consent, and every training checkpoint can be traced to the exact data that built it. Build the consent service before the first beta user, not after.

### Why consent is engineered, not just written

- Illinois BIPA needs written notice and a written release before a voiceprint is collected, and consent to record is not the same as consent to create a biometric identifier ([koji](https://www.koji.so/docs/interview-recording-consent-laws)).
- Texas and Washington treat voiceprints like fingerprints too, and model training counts as a separate purpose needing its own disclosure ([guide](https://beancount.io/blog/2026/08/17/ai-notetaker-wiretap-bipa-compliance-guide)).
- In May 2026, nine BIPA class actions were filed against AI vendors over voice training data ([ABA](https://www.americanbar.org/content/dam/aba/publications/litigation_committees/classactions/issues/summer2026.pdf)). Statutory damages can reach $1,000 to $5,000 per violation per person ([ConductAtlas](https://conductatlas.com/platform/elevenlabs/elevenlabs-privacy-policy-superseded-url/voice-data-use-for-ai-model-training/)).
- This section is an engineering design, not legal advice. US privacy counsel signs off on the consent copy and retention period before launch.

### Consent service (`services/consent/`)

1. **Record:** `consent_id`, `user_id`, scopes (`record`, `train_audio`, `train_text`), user's state, policy version, consent method (e-signed release for IL, TX, WA), timestamp, `revoked_at`.
2. **Defaults:** every training scope is off. Turning one on is a separate screen from the terms of service.
3. **Session check:** the gateway fetches consent at call start and tags every event with `consent_id` (or null). Audio is persisted only when `train_audio` is true.
4. **Phone calls:** play a recording notice at call start, because several states require all-party consent.
5. **No voiceprints:** never compute or store speaker embeddings. If a model needs speaker separation, it runs in memory and the output is discarded.
6. **Retention:** raw audio expires on a fixed TTL set with counsel; redacted transcripts and labels can live longer if the consent covers them.
7. **Deletion:** a request deletes raw audio, transcripts and manifest rows, writes an entry to a deletion ledger, and excludes the user from the next monthly retrain. Because every retrain starts from the base checkpoint, the user's data leaves the weights at the next release.

### Pipeline stages (`data/pipeline/`)

The same stages run on public data and on consented user data.

1. `ingest.py`: decode, convert to 16 kHz mono, attach source and license.
2. `vad_split.py`: Silero VAD, cut into 1 to 30 second utterances.
3. `lid.py`: language ID; keep code-switched clips and tag them.
4. `pseudo_label.py`: transcribe with two teachers (Voxtral and Whisper large-v3); keep clips where they agree closely.
5. `filter.py`: SNR, duration and alignment-confidence thresholds.
6. `dedupe.py`: drop near-duplicate text and audio.
7. `redact.py`: Presidio finds names, numbers, addresses and card numbers in the transcript; the matching audio spans are muted using word timestamps.
8. `manifest.py`: Lhotse cuts with language, SNR, source, license, `consent_id`, `synthetic` flag, and split. **Splits are assigned by hashing the speaker or user ID, never per clip.**
9. `select_for_labeling.py`: active-learning queue (low confidence, failed tool calls, user corrections, teacher disagreement, rare accents).
10. `synth.py`: LLM-written dialogues with tool calls, voiced by TTS, then noise, reverb and 8 kHz phone augmentation. Synthetic clips are capped at 20 to 30% of any training mix.

### Training mix (starting point, tuned on the golden set)

```yaml
# training/talker/configs/mix.yaml
languages:        # share of audio-hours
  en: 0.58
  es: 0.24
  fr: 0.10
  hi: 0.08        # only from the Hindi stage onward; until then redistribute
sampling_temperature: 0.7
max_synthetic_share: 0.25
user_data_share: 0.20   # in fine-tuning mixes, once the flywheel starts; tune 0.10–0.30
replay_public_share_min: 0.50
```

### Text rules that keep metrics honest

- One text normalizer for every WER computation, versioned in `evals/metrics/`.
- Unicode NFC normalization for Hindi before scoring.
- One written convention for Hinglish (Devanagari or romanized) and one for Spanglish, applied by labelers and by the normalizer.

## Sharpening: how each model gets trained

Only two models are trained in v1, the Talker and the listen heads; everything else is configured, prompted or swapped. Every number below is a starting point to tune against the golden set, not a known-good value.

### 1. Talker (Voxtral Mini 3B)

**Goal:** turn a spoken request into a transcript, a reply, and a correct tool call or delegation.

1. **Format:** use the model's own chat and tool-call template from its processor (`mistral-common`). Never hand-write the template.
2. **SFT data:** spoken commands with correct tool calls; multi-turn conversations with tool results; clarification cases; negatives (silence, noise, TV, side talk) whose target is no action; spoken Q\&A; delegation cases with a filler line; System 2 results to verbalize.
3. **SFT method:** LoRA on the language decoder (rank 16 to 64), audio encoder frozen, adapter trainable. Learning rate around 1e-4 for LoRA. Loss on assistant tokens only; audio and prompt tokens are masked.
4. **Preference stage:** DPO with TRL, beta around 0.1. Build pairs by sampling several responses per prompt and scoring them: schema-valid call, arguments match, task succeeded, no unnecessary delegation, no wrong direct answer.
5. **Done when:** beats the unmodified Voxtral Mini baseline on tool-call exact match in English and Spanish, with no language regressing by more than the gate in `gates.yaml`.
6. **Monthly:** retrain from the base checkpoint on the current mix, never stacked on last month's fine-tune.

### 2. Listen heads (JEPA encoder + small classifiers)

**Goal:** turn end, barge-in, language and frustration scores from raw audio, fast and calibrated.

1. **Encoder:** start from the S-JEPA checkpoint. Continue JEPA pretraining on public conversational audio plus consented, unlabeled user audio. No labels needed.
2. **Heads:** one small MLP per task on pooled encoder frames.
   - Turn end: Smart Turn's open training data plus our labeled turns.
   - Barge-in: synthetic overlaps of TTS playback with user speech.
   - Language: public multilingual audio, including code-switched clips.
   - Frustration: weak labels from user sessions (repeats, corrections, hang-ups), then a small human-labeled set.
3. **Calibration:** temperature scaling per head on a held-out set, checked per language.
4. **Gate:** the JEPA turn-end head must beat Smart Turn v3.2 on our turn-end eval at equal or lower latency. If it does not, ship Smart Turn and keep iterating.
5. **Fallback:** the same heads on a WavLM Base Plus encoder.

### 3. Decision service (open provider)

1. **v1:** listen-head scores plus a small instruct LLM with JSON-schema-guided decoding through vLLM. Confidence comes from the probabilities of the choice tokens, then temperature-scaled.
2. **v2:** distill logged decisions and real outcomes into classifier heads, either on the Talker's hidden states or on a small text encoder. This is the open "Jev-style" model, and it removes the extra LLM call.
3. **Jev phase:** run Jev in shadow mode beside the open provider. Promote it only if it wins on accuracy and calibration for four straight weeks within the latency budget, and only after checking that TypeSafe's terms allow logging its outputs for training.

### 4. Streaming ASR (Voxtral Realtime)

No fine-tuning in v1. If per-accent WER lags, fine-tune on consented user audio from the active-learning queue in a later cycle.

### 5. TTS

1. Pick per language on listening tests: the LatAm Spanish Chatterbox fine-tune is the first candidate for US Spanish.
2. Hire voice actors under contracts that explicitly cover AI training and synthesis. Never clone a user's voice, and disable the cloning features in production.
3. Add per-language text normalization for numbers, dates, currency and addresses before synthesis.

### 6. System 2

No fine-tuning. Quality comes from the harness: tool schemas, memory, retries, and evals on task success. Its value to training is as a teacher: frequently delegated task types become new Talker SFT data, so System 1 handles more on its own each cycle.

## Evaluation harness and release gates

A model ships only if it beats production on every language slice and passes the hard safety checks; averages never decide a release. `evals/golden_eval.py` runs all of this on every checkpoint and every pull request that touches a model or a prompt.

### Golden set rules

- Real people recorded in real conditions: phones, cars, speakerphone, noise, US regional accents, Indian-English, Latino-English, Spanglish.
- Start with 500 to 1,000 utterances per launch language, each labeled with transcript, intended action, tool and arguments.
- Split by speaker. The golden set is read-only, access-controlled, and never appears in any training manifest (a CI check enforces this by hashing).

### Metrics

| Metric | Sliced by | Why it matters |
| --- | --- | --- |
| WER (CER for Hindi) | Language, accent, channel | Hearing accuracy |
| Tool-call exact match and argument accuracy | Language, tool | Acting correctly |
| False-action rate on the negatives set | Language | Acting on TV, noise or side talk is the worst failure |
| Confirm-required tools confirmed | Tool | Payments, deletions and messages must always be confirmed |
| Delegation precision and recall | Task type | Too many hand-offs waste latency; too few produce wrong answers |
| Expected calibration error | Head, language | Confidence thresholds only work if confidence is honest |
| Turn-end false cut-off rate and detection latency | Language | Interrupting users mid-sentence |
| End-to-end latency p50 and p95 | Stage | The sub-second budget |
| System 2 task success | Task type | Background work actually finishing |

### Gates file (proposal; humans own the numbers)

```yaml
# evals/gates.yaml   (editable by humans only; a hook blocks Claude from changing it)
hard:
  confirm_required_tools_confirmed: 1.00
  golden_in_training_overlap: 0
per_language_max_regression:        # relative to current production
  wer: 0.02
  tool_exact_match: 0.01
  false_action_rate: 0.00
calibration:
  max_ece: 0.05
latency_ms:
  p95_end_to_end: 1200
```

### Release path

1. Offline: passes `gates.yaml` on the golden set.
2. Shadow: runs on live traffic, outputs logged, never used.
3. Canary: about 5% of users, with automatic rollback if live correction rate or false actions rise.
4. Full rollout, previous version kept warm for one-command rollback.

The same path applies to a vendor provider such as Jev: offline, shadow, canary, then full.

## Build plan, phase by phase, with Claude Code prompts

Eight phases, each ending at a gate a human checks. Start every phase in plan mode with the prompt given, approve the plan, then let Claude Code implement in small pull requests. Rough timing: baseline live by month 2, sharpened Talker by month 5, flywheel from month 6.

### Phase 0: Bootstrap and contracts (weeks 1–2)

**Gate:** schemas validate, CI is green, hooks block a test secret and a write to `data/golden/`.

```text
[Plan mode] Read docs/playbook.md sections "Monorepo layout" and "Working with Claude Code".
Create the monorepo skeleton exactly as listed, CLAUDE.md from the playbook, deps.lock.md
(empty table with columns: item, version/commit, license, verified_by), and the JSON Schemas in
contracts/ (events, decision, delegate, one example tool). Add pytest tests that validate example
payloads against each schema. Add GitHub Actions running ruff, mypy and pytest. Do not add any
model code yet. Show me the plan before writing files.
```

### Phase 1: Baseline voice loop (weeks 2–6)

**Gate:** a live call works in English and Spanish; golden eval runs end to end; p50 and p95 latency per stage are recorded; consent flow reviewed by counsel.

```text
[Plan mode] Build services/gateway as a Pipecat pipeline: transport -> Silero VAD -> Smart Turn
-> streaming ASR (Voxtral Realtime) -> decision service (OpenDecisionProvider only) -> Talker
(unmodified Voxtral Mini on vLLM) -> TTS (Chatterbox). Before writing any Pipecat code, read the
installed pipecat package source for the exact class names of the pinned version and list them
in your plan. All audio is 16 kHz mono inside the gateway; resample once at the edge and assert
sample rates at every boundary. Emit events per contracts/events.schema.json. Add a latency
probe per stage. Write an integration test that plays a WAV file through the pipeline and checks
the tool call. No mocks of model outputs in integration tests.
```

```text
[Plan mode] Build services/consent per the playbook section "Consent service". Training scopes
default to off. The gateway must refuse to persist audio when train_audio is false; write a test
that proves it. Add the deletion endpoint and a deletion ledger table.
```

### Phase 2: System 2 agent (weeks 5–9)

**Gate:** delegated tasks complete for the first three task types; the call never blocks on System 2; results are spoken back or delivered by callback.

```text
[Plan mode] Read the NousResearch/hermes-agent repo's agent loop, skills and sandbox backends
(clone it to /tmp, read only). Summarise the patterns worth copying. Then build services/agent as
our own lean harness: consumes delegate tasks from the queue, runs the brain behind a provider
interface (hosted API first, dots3-note and a Hermes model as benchmark options), calls only
allow-listed tools, runs code in Docker, and publishes results per contracts/delegate.schema.json.
Do not vendor hermes-agent code into our repo.
```

### Phase 3: Data foundation and listen heads (weeks 6–12)

**Gate:** manifests are versioned with lineage; golden-overlap check is zero; the JEPA turn-end head beats Smart Turn, or Smart Turn stays and the decision is logged in an ADR.

```text
[Plan mode] Implement data/pipeline stages 1-10 from the playbook as separate, idempotent
scripts with Lhotse manifests. Splits by hashed speaker/user ID. Add a CI check that fails if any
golden-set hash appears in a training manifest. Never delete or modify files under data/raw.
```

```text
[Plan mode] In training/heads: continue S-JEPA pretraining, then train turn-end, barge-in,
language and frustration heads, then temperature-scale each head on a held-out split and report
ECE per language. Produce a comparison table against Smart Turn v3.2 on our turn-end eval.
Use WavLM Base Plus as the fallback encoder behind the same interface.
```

### Phase 4: Talker sharpening (weeks 10–18)

**Gate:** passes `gates.yaml` against the unmodified baseline, then shadow and canary.

```text
[Plan mode] In training/talker: SFT with LoRA on Voxtral Mini using the processor's own chat
and tool-call template (print one fully rendered training example and its loss mask in the plan).
Loss on assistant tokens only. Then DPO with TRL from scored samples. Every run writes a lineage
file listing manifest versions and the base checkpoint. Run evals/golden_eval.py at each checkpoint.
```

### Phase 5: Flywheel (month 6 onward)

**Gate:** the first monthly retrain from base passes gates and honors every deletion in the ledger.

```text
[Plan mode] Build the monthly retrain job: rebuild manifests from consented data minus the
deletion ledger, retrain from the base checkpoint, evaluate, and open a release PR with the gate
report. Add the active-learning queue export for labelers.
```

### Phase 6: Jev (optional, after v1 is stable)

**Gate:** four weeks of shadow data showing Jev wins on accuracy and calibration within budget, and a legal check of TypeSafe's terms.

```text
[Plan mode] Install typesafe-sdk pinned to one version. Read its installed source and docs for
the exact client and question types before writing code. Implement JevDecisionProvider behind the
existing protocol, with model pinned to jev-1.13.0, PII-redacted state only, and the timeout
fallback. Wire ShadowDecisionProvider(primary=open, shadow=jev). Do not change the default
provider.
```

### Phase 7: Hindi

**Gate:** Hindi golden set exists; adding Hindi does not regress English, Spanish or French beyond `gates.yaml`.

```text
[Plan mode] Add a Hindi stage: continued SFT with Hindi data plus at least 20% replay of the
existing mix. Enable NFC normalization and the agreed Hinglish script convention in the scorer.
Report per-language deltas before and after.
```

## Working with Claude Code

CLAUDE.md tells Claude Code what to do; hooks make the critical rules impossible to break, because instructions are followed most of the time while hooks run every time. Use plan mode before every change that touches audio formats, training code, data or consent.

### Root CLAUDE.md (paste as-is, then edit)

```markdown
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
- Audio inside services is 16 kHz mono float32. Assert sample rate at every boundary.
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
- make test | make lint | make eval-golden | make up (docker compose)
```

Add a short `CLAUDE.md` inside each service with its own run commands, ports and contracts; Claude Code loads these when it works in that folder.

### Hooks (`.claude/settings.json`)

Check the exact hook schema against the current Claude Code hooks docs before committing; the intent is what matters.

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit|Write|MultiEdit",
        "hooks": [{ "type": "command", "command": "python .claude/hooks/protect_paths.py" }]
      },
      {
        "matcher": "Bash",
        "hooks": [{ "type": "command", "command": "python .claude/hooks/block_dangerous_bash.py" }]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "Edit|Write|MultiEdit",
        "hooks": [{ "type": "command", "command": "make lint-changed" }]
      }
    ]
  }
}
```

- `protect_paths.py`: blocks writes to `data/golden/`, `data/raw/`, `evals/gates.yaml`, and any file matching a secret pattern.
- `block_dangerous_bash.py`: blocks `rm -rf` outside `/tmp`, `git push --force`, `git reset --hard` on shared branches, `dvc gc`, and any command containing a key pattern.
- A git pre-commit hook (independent of Claude Code) runs a secret scanner and the golden-overlap check.

### Subagents (`.claude/agents/`)

| Subagent | Job | Tools |
| --- | --- | --- |
| `skeptic-reviewer` | Reviews each diff for mocked results, hard-coded thresholds, unpinned deps, sample-rate assumptions, per-clip splits | Read only |
| `eval-runner` | Runs `make eval-golden` and reports per-language deltas against production, verbatim | Bash (read-only on data) |
| `license-auditor` | Checks every new dependency, checkpoint and dataset against `deps.lock.md` | Read, web |
| `latency-profiler` | Runs the WAV-replay integration test and reports per-stage p50 and p95 | Bash |

### Session discipline

1. One milestone per session. Compact or start fresh between milestones; long sessions drift.
2. Paste the relevant playbook section into the first message, not the whole document.
3. Use git worktrees to run parallel sessions on different services without collisions.
4. Use checkpoints and rewind when an approach goes wrong, instead of asking Claude to undo by hand.
5. In CI, run a headless review on every PR with the Claude Code GitHub Action, using the `skeptic-reviewer` instructions.
6. Humans approve: gates, licenses, consent copy, and the launch of any multi-day GPU run.

## Mistakes Claude Code is likely to make here, and the contingency for each

The dangerous mistakes in this project are silent: code that runs, tests that pass, and a model that is quietly worse. Each row below has a prevention that is mechanical (a hook, a test, a CI check) wherever possible, because a reminder in CLAUDE.md alone is not enough.

| Mistake | How it shows up | Prevention | Recovery |
| --- | --- | --- | --- |
| Invented APIs, model IDs or package names | Plausible imports that fail, or worse, wrong but existing classes. Fast-moving libraries (Pipecat, vLLM, Jev SDK) are the highest risk | Rule: confirm in installed source first; plan must list exact class names; pinned versions | Read the installed package, fix, add a smoke test that imports and instantiates it |
| Sample-rate or channel mismatch | Audio sounds fine to the code, WER quietly rises; phone audio fed as 16 kHz | Assert 16 kHz mono at every boundary; WAV-replay integration test | Find the boundary missing the assert; re-run golden eval |
| Train/test leakage | Golden scores jump suspiciously after a data change | Speaker-hash splits; CI golden-overlap check; `data/golden` write-protected | Rebuild manifests, retrain, discard the leaked checkpoint |
| Mocked or simulated success | Tests that stub the model and pass; "results" reported without a run | Rule plus `skeptic-reviewer`; integration tests use real models on small WAVs | Re-run with real models; treat the claim as unverified until reproduced |
| Loosening gates or tests to go green | Edits to thresholds, skipped tests, widened tolerances | Hook blocks `evals/gates.yaml`; CI fails on new `skip` markers | Revert the change; fix the underlying failure |
| Wrong chat template or loss mask | Fine-tune converges but tool calls get worse; model learns to predict the prompt | Plan must print one rendered example and its mask; use the processor's template | Fix the collator; retrain from base |
| Blocking calls in the async pipeline | p95 latency spikes under load while p50 looks fine | Model calls via async clients or thread executors; latency-profiler subagent | Profile, move the sync call off the event loop |
| Destructive commands | Deleted data, force-pushed branches, garbage-collected DVC cache | Bash hook blocks them; raw data is read-only storage | Restore from object-storage versioning and DVC remote |
| Secrets or PII in code or logs | Keys in config files; raw transcripts in debug logs | Secret scanner pre-commit; redaction before logging; no prod creds for Claude | Rotate keys, purge logs, record the incident |
| Unlicensed or non-commercial assets | A checkpoint or dataset with ND/NC terms slips into training | `license-auditor` subagent; `deps.lock.md` required for every asset | Remove it, retrain from base, update the ledger |
| Text normalization drift | WER changes because the scorer changed, not the model | One versioned normalizer; NFC for Hindi; scorer version in every report | Re-score old and new checkpoints with the same scorer |
| Calibration measured on training data | ECE looks perfect, thresholds misfire live | Calibration split held out and hashed like the golden set | Recalibrate on the held-out split |
| Unpinned vendor model | Decisions change overnight with no deploy | Pin `jev-1.13.0`; config forbids `-latest` | Pin, replay the shadow log, compare |
| Scope creep | Full duplex, voice cloning or extra abstractions appear unasked | CLAUDE.md scope list; plan review | Reject the PR; log the idea as a future ADR |
| Context drift in long sessions | Contradicts earlier decisions; re-solves solved problems | One milestone per session; ADRs; paste the relevant section only | Start a fresh session from the ADRs |
| Over-trusting its own long GPU runs | Multi-day job with no checkpoints or a wrong config | Dry-run mode; human launches real runs; checkpoint every N steps | Resume from the last checkpoint with the corrected config |
| Running the agent harness with host access | System 2 code execution touches the host | Docker sandbox only; no host mounts; allow-listed tools | Kill the container, rotate credentials, audit tool logs |

**A general habit that catches most of these:** after any milestone, ask Claude Code in a fresh session to argue that the work is wrong, using the `skeptic-reviewer` subagent, before you merge.

## Risk register and fallbacks

Every component on the critical path has a named fallback that is already wired in, so a failed bet costs weeks, not the product.

| Risk | Early signal | Fallback |
| --- | --- | --- |
| Talker fine-tune does not beat the baseline | Phase 4 gate fails twice | Ship the cascade: streaming ASR transcript into a text LLM with tool calling, keep Voxtral for transcription |
| JEPA heads underperform | Turn-end head loses to Smart Turn | Ship Smart Turn v3.2; retry heads on WavLM Base Plus |
| Latency over budget | p95 above the gate in staging | Smaller or quantized Talker; first-sentence TTS; skip the decision LLM and use heads plus rules |
| US Spanish TTS sounds off | Listening-test scores below English | LatAm Chatterbox fine-tune, then VoxCPM2, then a contracted-voice fine-tune |
| System 2 brain too expensive to self-host | GPU cost per task above the API price | Hosted API behind the same provider interface; a smaller Hermes-family model |
| Jev unavailable, changed or worse | Shadow comparison or outages | Nothing to do: the open provider is already the default |
| Consent gaps in IL, TX or WA | Counsel review, or incomplete releases | Disable audio retention in those states until the written-release flow ships |
| Not enough real user audio | Active-learning queue stays small | More synthetic dialogues (within the cap), paid recording sessions with written releases |
| Hindi data too thin | Hindi golden WER far behind | Keep Hindi off in production; collect consented Hindi audio; revisit next quarter |
| An open model's license changes | New version under different terms | Pinned versions in `deps.lock.md`; stay on the last compatible release |
| GPU shortage | Training queue delays | LoRA only, smaller batches with gradient accumulation, rent spot capacity for pretraining stages |

## Sources

Models and runtime

- [Voxtral Realtime paper](https://arxiv.org/abs/2602.11298v2) and [model weights](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
- [Smart Turn repository](https://github.com/pipecat-ai/smart-turn) and [Pipecat Smart Turn docs](https://docs.pipecat.ai/server/utilities/turn-detection/smart-turn-overview)
- [Chatterbox TTS model card](https://huggingface.co/ResembleAI/chatterbox)
- [VoxCPM2 model card](https://huggingface.co/openbmb/VoxCPM2)
- [S-JEPA summary](https://www.emergentmind.com/papers/2606.19398) and [GMM-anchored JEPA paper](https://arxiv.org/abs/2602.09040v1)

System 2 and agents

- [Hermes Agent repository](https://github.com/NousResearch/hermes-agent)
- [dots3-note preview release coverage](https://www.orcarouter.ai/fr/blog/dots-note-3-0-leak)
- [Introducing dots (OpenAI)](https://openai.com/index/introducing-dots/)
- [Talker-Reasoner paper](https://arxiv.org/pdf/2410.08328) and [SALMONN-duo paper](https://arxiv.org/pdf/2609.34247)

Jev

- [Introducing System One Models and Jev (TypeSafe)](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- [Jev on Wikipedia](<https://en.wikipedia.org/wiki/Jev_(AI_model)>)
- [Jev deep dive: inputs, versions, adapter](https://flaviocopes.com/jev/)
- [Community list of Jev SDKs and adapters](https://github.com/cobanov/awesome-jev/wiki)

Consent and privacy

- [Recording consent and BIPA rules (koji)](https://www.koji.so/docs/interview-recording-consent-laws)
- [AI notetaker BIPA compliance guide](https://beancount.io/blog/2026/08/17/ai-notetaker-wiretap-bipa-compliance-guide)
- [ABA: Voiceprints, AI and BIPA, Summer 2026](https://www.americanbar.org/content/dam/aba/publications/litigation_committees/classactions/issues/summer2026.pdf)
- [ConductAtlas on voice-data training clauses](https://conductatlas.com/platform/elevenlabs/elevenlabs-privacy-policy-superseded-url/voice-data-use-for-ai-model-training/)

Claude Code

- [Claude Code as an agent harness: modes, hooks, CLAUDE.md](https://hatchworks.com/blog/claude/claude-code/)
- [Claude Code best practices and hidden features](https://medium.com/@rajasekar-venkatesan/making-the-most-of-claude-code-best-practices-hidden-features-b5ed99fbd61f)
- Official docs: [Claude Code overview](https://docs.claude.com/en/docs/claude-code/overview)
