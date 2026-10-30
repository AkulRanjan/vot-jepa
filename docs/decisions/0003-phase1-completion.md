# 0003: Phase 1 completion and the skeptic review

Date: 2026-10-29 · Status: accepted (pending the Phase 1 gate on the GPU box)

A `skeptic-reviewer` pass over commit 1d138e9 found 19 confirmed problems. Each is fixed below, or listed under
"Open" with the reason. Library behaviour was confirmed in the pinned sources (pipecat 1.14.0, vLLM 0.31.0,
voxcpm 2.0.3).

## Decisions
1. **Per-call language.** The caller picks the language at call start: `language` in the WebRTC `/start` body, or a
   TwiML `<Stream><Parameter name="language">`. It is matched on the primary subtag against `gateway.languages`
   (en-US, es-US; French is behind that list). The Talker is told the call's language, and TTS, lines and events
   follow it. The golden eval replays each clip in its manifest language and refuses one that is not enabled.
   The language head (Phase 3) replaces caller choice later.
2. **Confirmation needs an explicit yes.** A confirm-required call runs on the next turn only if the Talker repeats it
   exactly *and* that turn's transcript contains an accept phrase with no reject phrase (`gateway.confirm_words`,
   per language). This is deterministic on purpose: Pipecat re-runs the LLM after an empty, interrupted turn, so a
   cough during "Send it?" could otherwise send the message. A miss only makes the Talker ask again. A constrained
   yes/no question in the decision service would be the model-based upgrade.
3. **Tool calls are checked** against the allow-list and their JSON Schema contract before anything is executed or
   queued for confirmation (`unknown_tool`, `invalid_arguments`).
4. **ignore and delegate need their own confidence** (`ignore_threshold`, `delegate_threshold` in
   `services/decision/config.yaml`). Below it, the turn is routed on the tool decision, so an unsure "ignore"
   gets an answer instead of silence. This extends the playbook's `route()`, which used neither confidence.
5. **Recording starts after the notice.** The user is muted until the bot's first speech (the recording notice)
   finishes (`MuteUntilFirstBotCompleteUserMuteStrategy`), and audio is kept only after it has played.
6. **Consent is re-read before every kept turn**, so a revocation or deletion request during a call stops
   recording at the next turn. Deletion now revokes first, then deletes. Keeping audio needs `record` and
   `train_audio` (counsel to confirm). The ledger stores an HMAC of the user id (key: `VA_LEDGER_KEY`); the service
   refuses to start without it, because a plain hash of a phone number or email is reversible.
7. **Nothing on the turn's critical path writes to disk.** Events on the path are written in the background, and
   the audio save runs after the context frame has gone on to the Talker. ONNX model loads (Silero, Smart Turn) and
   store setup run in threads, so a new call never stalls live ones.
8. **ASR failures recover.** A vLLM `error` (sent instead of `transcription.done` when a generation fails) or no
   `done` within `asr_done_timeout_secs` resets the client, apologises if speech was lost, drops the socket and
   reconnects. Sockets are closed at call end (they leaked before). Final transcripts are `finalized=True`, so Smart
   Turn ends the turn when the transcript arrives instead of waiting out the STT p99 budget (that wait alone was
   1.0 s per turn). All sends go through one lock, so the event order matches the state machine.
9. **Talker failure behaviour.** No first chunk within `talker.stall_secs`, or a connection or 5xx/429 error, means
   the gateway says "one moment" and retries once; if the retry fails it apologises. A 4xx is not retried. Checked:
   Pipecat's "permanent error, service unusable" verdict only matters to its ServiceSwitcher, so it does not mute
   the Talker for the rest of the call.
10. **Fallback TTS voice: VoxCPM2** (its own server on :8021 and its own image). A sentence that fails on Chatterbox
    before any audio, including a timeout (`tts_timeout_secs`), is retried on the fallback, and the call stays on it.
    VoxCPM2 has no built-in voice. Until a contracted voice exists, the server synthesises one anchor clip per
    language at start (fixed seed) and uses it as the reference, so the voice does not change between sentences.
    The client checks the WAV header (mono, 16-bit PCM). Pipecat only reads the rate, so the boundary guard could
    never catch a stereo or float reply. If both voices fail repeatedly, the call ends instead of going silent.
11. **Logs carry no user text.** Pipecat logs transcripts, LLM contexts and TTS sentences at DEBUG, and its runner
    turns DEBUG on. Every call reconfigures loguru to `gateway.log_level` (INFO) with `PIPECAT_LOG_LLM_CONTEXT=off`.
    The two Pipecat lines at WARNING that end in user text are redacted, and our own errors carry no server bodies,
    URLs or user ids.
12. **Latency is measured honestly.** Speech end is the VAD stop time minus `stop_secs`. The decision stage is the
    gateway's round trip, HTTP included. The gate fails if any clip that should get a reply has no measured turn.
13. **Golden metrics.** `confirm_required_tools_confirmed` is scored on clips where the tool was called. It fails if
    the tool ran before the user was asked, or ran after a follow-up that is not a yes. Two-turn items
    (`followup` in the manifest) are what exercise it. ECE leaves out fallback decisions, which are reported as
    `decision_fallback_rate`.
14. **Pinning.** Images are pinned by digest and models by full 40-character commits. Each image installs only its
    hashed lock (`infra/constraints/*.txt`, compiled with uv for linux x86_64). The app lock equals the dev venv's
    versions, plus uvloop. The TTS servers get separate images, because chatterbox-tts 0.1.7 pins gradio 6.8.0,
    which needs starlette<1.0, so the old `requirements-tts.txt` (`-r requirements.txt`) could not have installed.
    Every locked package's declared license is in `infra/constraints/licenses.md`; 19 are flagged for a human
    (pykakasi GPL-3.0+ via chatterbox-tts, LGPL num2words and soxr, NVIDIA CUDA libraries, and three with no
    license metadata).

## Amended after the second review (2026-10-29)
- The recording notice is spoken by the gateway's speech queue (services/gateway/system2.py) and counts as heard
  only once its audio has gone out in full (ADR 0004, fourth review). It is an uninterruptible frame. Pipecat releases the user mute on any error before the bot
  speaks (an ASR connect error at call start, say), so the mute alone could not guarantee the notice is heard.
- Logs: loguru runs with `diagnose=False, backtrace=False`, so an exception never prints local variables (which
  can hold transcripts).
- Spanish "si" is no longer an accept word: it also means "if".
- Golden gate: confirm-required execution must land on the turn right after the question. A language that has
  confirm-required clips but scored none fails, instead of skipping the hard gate.
- TTS: sentences failing at the same time switch to the fallback voice once (the index could run past the end).

## Open
- **A deletion that races an in-flight save.** A turn's save that read the consent just before a deletion may still
  write one file after the deletion has run. Closing that needs a lock shared by the consent service and the
  gateway, or a ledger sweep in the monthly retrain (Phase 5 already excludes ledger consent ids).
- **The recording notice plays on WebRTC calls too**, and the user is muted for its length. This is simpler, and
  never wrong.
- **`asr_ttfs_p99_secs` and every timeout are unmeasured placeholders** until the GPU box run. Replay real calls and
  set them from the latency report.
- **The confirmation lexicon** needs a review per language by a native speaker before beta.

## Revisit when
The Phase 1 gate runs: latency, the decision LLM's share of the Talker GPU, and GPU 1's memory with two TTS voices
next to the ASR.
