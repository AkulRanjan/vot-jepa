# 0002: Phase 1 baseline loop, and where it departs from the playbook

Date: 2026-10-24 · Status: accepted (pending the Phase 1 gate on the GPU box)

Built against pinned versions whose source was read: pipecat-ai 1.14.0, vLLM 0.31.0, chatterbox-tts 0.1.7.

## Decisions
1. **Streaming ASR client is ours** (`services/gateway/stt.py`). Pipecat's `MistralSTTService` uses the mistralai SDK,
   which speaks `/v1/audio/transcriptions/realtime` and `transcription.text.delta`; vLLM serves `/v1/realtime` with
   `transcription.delta`/`done`. vLLM runs one generation per commit and clears its queue afterwards, so the client
   holds a pre-roll while idle and all audio while a generation is finishing.
2. **Decision LLM = the Talker's server and model** in Phase 1. The playbook names no small LLM, and the dev box has no
   third GPU. Two constrained-choice questions run in parallel (tool; respond/delegate/ignore). Confidence is the
   probability of the chosen tokens: vLLM applies the grammar mask before computing logprobs, so it is over the
   allowed choices. Revisit when a dedicated small model is pinned, or with v2 distilled heads.
3. **TTS is HTTP, one request per sentence**, not a WebSocket: Pipecat's own self-hosted TTS clients (Piper, XTTS) use
   this pattern, and Chatterbox `generate()` returns a whole sentence anyway. First audio = first sentence synthesized.
4. **Audio format**: Pipecat frames are 16 kHz mono **int16** PCM. float32 applies to our model code (heads, training).
   The gateway asserts 16 kHz mono at transport input and TTS output; Twilio's serializer does the one 8 to 16 kHz resample.
5. **Confirmation**: `route()` never auto-acts a tool whose contract sets `x-requires-confirmation`. The call runs only
   when the Talker repeats the exact same call on the very next turn, after asking the user to confirm (0003 adds:
   and that turn's transcript is an explicit yes).
6. **No auth yet**: client-supplied user ids are ignored unless `trust_client_user_id` (dev only), so every Phase 1
   call is anonymous and persists nothing. Consent lookups fail closed.
7. **Events** go through the consent gate into local SQLite (`var/events.sqlite`) in place of the bus. No transcript
   text in events until Presidio redaction exists (Phase 2).
8. **Recording notice** plays on every call, not only phone calls: simpler, and never wrong.

## Not wired in Phase 1 (connection-map failure behaviors and others)
Superseded in part by 0003, which wired the fallback TTS voice, the Talker's "one moment" line and retry, the fixed
silence timeout behind Smart Turn, per-call language selection and the review fixes. Still not wired: per-language
TTS text normalization, the language head, audio cues (empty until the listen heads), and System 2 (Phase 2).
ASR down: the gateway apologises and asks the user to repeat, and reconnects in the background.

## Revisit when
The Phase 1 gate runs on the GPU box: measured latency per stage may move the decision LLM off the Talker's GPU.
