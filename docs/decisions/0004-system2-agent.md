# 0004: System 2 agent (Phase 2)

Date: 2026-10-29 · Status: accepted (pending the Phase 2 gate run with a real brain) · Amended the same day after
a second skeptic review (see "Second review") · **Decision 2 superseded by ADR 0005** (2026-12-05): no hosted
brain, no API key. The default brain is Voxtral on the Talker's vLLM server, so the hosted-vendor privacy notes in
decisions 7 and "Open" no longer apply.

Phase 2 gate (playbook): delegated tasks complete for the first three task types; the call never blocks on
System 2; results are spoken back or delivered by callback.

## What we took from hermes-agent
NousResearch/hermes-agent was read at commit 9fc982ec (MIT), in a scratch folder. None of its code is in this repo
or installed. Patterns worth copying, and where they live here:
- **Skills as markdown with a name and description**, with only that index in the system prompt; the body is loaded
  on demand (progressive disclosure). In `services/agent/skills/*.md` and `choose_skill`.
- **The prompt prefix is sacred**: never change the tool list or the system prompt mid-task. Our tool list is fixed
  per task, and per-skill allow-lists are enforced when a call is executed.
- **One dispatch boundary with bounded tool output and errors**, so a runaway result or a stack trace never floods
  the context (`tool_result_max_chars`).
- **An iteration budget with a one-shot "finish now" note** on the newest tool result near the end
  (`budget_warning_step`).
- **Hardened Docker for code**: capabilities dropped, no-new-privileges, PID/memory/CPU limits, a size-limited
  tmpfs. We go further, since our runs need nothing more: no network, a read-only root, an unprivileged user, no
  mounts, one throwaway container per run.
- **Background completions surface as a new turn, never mid-turn.** Hermes drains a completion queue while idle;
  our gateway speaks a result only when neither the user nor the bot is talking and no reply is in flight.
- **Redact what leaves the process.** Hermes scrubs child output before it persists; we keep task text out of logs
  and delete it from the queue once handled (see Privacy).

Not copied: the plugin system, multi-platform messaging, memory providers, the code kernel/RPC, long-lived
containers, approval UIs. They are capabilities we do not need for the gate, or that conflict with "no host
access".

## Decisions
1. **Bus: Valkey streams.** The playbook allows Redis Streams or NATS. Valkey speaks the Redis protocol under
   BSD-3; Redis itself is RSAL/SSPL/AGPL since 7.4. Tasks go on one stream with a consumer group, and are acked
   and deleted when done. A task held by a dead worker for longer than the longest deadline is reclaimed. Results
   go to a per-call stream, at least once (a re-run publishes again, harmlessly). Exactly-once to the caller:
   - one deliverer claims a task (`delivered:` = its owner): the gateway, by speaking it, or the callback path;
   - a result counts as spoken (`spoken:`) only once the bot has finished saying it;
   - the callback is queued at most once (`called_back:`), and a gateway that claimed a result and could not
     finish saying it hands it over;
   - the gateway marks a call not live *before* draining, and the agent checks liveness *after* publishing;
   - results left for a live call sit in a sorted set that every worker sweeps, so a dead gateway or a restarted
     worker cannot strand one.
   `tests/test_agent_bus.py` races publish, hang-up and sweep in random order and checks exactly one callback.
   Valkey keeps no persistence (no AOF, no snapshots): nothing of the user's text reaches its disk. A Valkey
   restart loses queued tasks, and the gateway's own deadline then tells the caller it failed.
2. **Brain: the hosted Anthropic API by default** (`claude-opus-5-5`), behind a `Brain` protocol with a
   provider-neutral transcript. The benchmark options are OpenAI-compatible servers (vLLM): `dots3-note-prev`
   (288B MoE, needs a multi-GPU node) and `Hermes-4-14B`, each pinned by commit. Compare them with
   `python -m evals.system2_eval --brain <name>`.
3. **The first three task types: compute, lookup, draft.** They need no extra accounts, and each exercises a
   different capability: sandboxed code, retrieval and long-form writing. All three are common voice requests
   that a sub-second reply does badly (exact arithmetic, facts the Talker may not know, text longer than a spoken
   reply). Acting in the world (sending, booking, buying) stays a System 1 tool that needs confirmation; System 2
   can only report.
4. **Lookups use Wikipedia's API only**: no general web search (that needs a search API key) and no arbitrary URL
   fetching, so there is no SSRF path to internal services (consent, decision, Valkey). Wikimedia's robot policy
   requires a User-Agent with the operator's contact; until the owner sets it, the API answers 403 and lookups
   fail with a message saying so.
5. **Results are spoken as written by System 2**, one `TTSSpeakFrame` per sentence, appended to the context so the
   Talker knows what was said. The Talker does not re-generate them; Talker verbalization of System 2 results is
   Phase 4 SFT data (playbook, "System 2 results to verbalize"). A result is spoken only after `quiet_secs` with
   nobody talking and no reply in flight. An interruption puts it back in the queue. If the TTS never starts it,
   it gets one more try, then waits for the callback.
6. **Failure behaviour.**
   - Queue unreachable: "I can't look into that right now." This departs from the playbook ("tell the user the
     task is queued and will call back"): when the queue is down, nothing is queued, so saying it is would be
     false. If the write lands late anyway, its result is not spoken.
   - No result after `slow_notice_secs`: one line saying it will come back, in the call or after hang-up (the
     playbook's behaviour).
   - Past the agent's deadline, or brain API errors after the SDK's retries: a failure line in the call's
     language. The gateway keeps its own deadline (`deadline_secs` + `deadline_grace_secs`), so a lost task or a
     dead worker still ends in a spoken failure.
   - Tool errors, including invalid arguments (checked against each tool's schema) and crashes, go back to the
     brain as tool results: one bad call costs a step, not the task. Web tools retry with backoff.
   - A worker crash: after `reclaim_idle_secs`, which is longer than any deadline, the task is reclaimed and
     reported as failed. The worker itself survives bus errors, backs off and reconnects, and compose restarts
     it if it exits.
   - run_python: the time limit holds inside the container (`timeout -s KILL`), and the container is killed by
     name on every way out of a run, cancellation included. The image is pulled once at worker start, and runs
     use `--pull never`.
7. **Privacy (dev only, open for beta).**
   - The task text is the user's words, and it goes to the hosted brain unredacted, because the tasks need names
     and details. Before real users: a zero-retention agreement with the vendor or a self-hosted brain, plus
     Presidio redaction where a task allows it.
   - Task text is deleted from the queue once handled. Results streams expire after an hour, the callbacks stream
     is trimmed to `callbacks_ttl_secs`, and Valkey writes nothing to disk. Agent logs carry task ids, not text.
   - A consent deletion does not reach Valkey; those limits bound how long anything stays there.
8. **The agent container mounts the host's Docker socket** to start sandboxes: dev box only. Whoever controls the
   agent container controls the host's Docker. Staging and production run sandboxes on an isolated pool (gVisor
   or Kata) behind the same `Sandbox` protocol.

## Open
- Callback delivery: `delegate:callbacks` is filled but nothing consumes it yet (Twilio outbound calls, push).
- Dots-style persistent goals and memory are not built; each task stands alone. A follow-up like "and in euros?"
  reaches System 2 without the earlier turn.
- Gate thresholds for System 2 task success belong in `evals/gates.yaml`, which humans own. The eval reports
  rates by task type; this phase's minimum gate is that every type completes at least once. Proposal for humans:
  `system2: {min_success_rate_per_type: 0.8, min_right_skill_rate: 0.9}`.
- The Docker socket in the agent container is enforced nowhere: it is a dev-box compose file. The production
  deployment must not copy it (decision 8).
- The Wikipedia User-Agent contact, the vendor data terms and Presidio before beta.

## Second review (same day)
The skeptic review of ed78725 found these, all fixed with tests:
- Reproduced against real Valkey: the worker died on an idle queue (redis-py's 5 s socket timeout against a 5 s
  blocking read). A result could be lost if publishing failed halfway (the `done:` key was set before the write).
  Sandbox containers outlived a cancelled run.
- The bridge spoke results before the reply to what the user had just said, and lost results interrupted
  mid-speech or claimed just before hang-up.
- The gateway had no deadline of its own. Tool arguments were not validated. Retention claims did not hold.
- Test gaps: an interleaving test for the hang-up race; integration tests that read the shared task stream.

## Third review (same day)
A third pass, over the fixes, found these; all fixed with tests:
- **Partly-spoken results.** A two-sentence result was marked spoken after its first sentence, because Pipecat
  sends BotStopped after each sentence. The bridge now counts every sentence.
- **Own lines credited to results.** The bridge's own lines could be credited as a result's audio. All its speech
  now goes through one queue, one utterance at a time. Speech passing through on its way to the TTS (the Talker's)
  keeps the bridge waiting until the bot has said it.
- **Callbacks after "failed".** A task the caller heard fail could still be called back. Abandoned tasks are now
  settled (marked as if spoken).
- **Publish failures.** A failed publish dropped a finished result. The worker now retries while holding it.
- **Bridge checks while Valkey is down.** The gateway deadline and the "still working" line did not run while
  Valkey was unreachable. Both checks now run before any bus call.
- **Sandbox image.** It was pulled only at worker start; `run()` now ensures it, and a failed pull raises.
- **finish in a mixed reply.** `finish` mixed with other calls was accepted unseen. It must now come alone.
- **Retention.** Callbacks were trimmed approximately, which never trims a small stream. Trimming is now exact,
  with an expiry.
- **Data before index.** Multi-key writes now run in transactions.
- **Shutdown and timing.**
  - Worker shutdown now cancels its tasks.
  - The gateway flushes before closing the bus.
  - Spoken marks land before the call stops being live.
  - `speak_timeout_secs` now exceeds both TTS voices' timeouts.
- **Consent snapshot.** Whether a turn may be recorded is now decided when the user starts speaking: speech that
  began during the notice is never kept.

## Fourth review (same day)
- **Per-sentence counting was still wrong.** Bot-speaking frames mark runs of audio, not requests. A slow TTS
  splits one sentence into two runs, and a Talker reply's late audio could be credited to a result.
- **Delivery now follows played markers instead.** The bridge pushes a PlayedMarker after each of its utterances,
  and after the filler and each Talker reply. Pipecat's TTS keeps the marker behind the audio queued before it,
  and the output transport releases it only after writing that audio, so the PlaybackProbe after the transport
  sees it once the audio has gone out.
  - A result is delivered when its marker is back, audio was heard and the TTS reported no error. A sentence the
    TTS cut short now reports an error.
  - BotSpeakingFrame (every 0.2 s while audio plays) keeps a long sentence from timing out.
- **The recording notice goes through the same path.** Nothing is recorded until it has been played in full,
  and a turn whose pre-roll reaches back into it is not kept.
- **Smaller fixes.**
  - After hang-up, audio still flushing out no longer marks anything spoken, and abandoned tasks are re-settled
    before liveness is cleared.
  - The bridge's loop is cancelled in `cleanup()`.
  - The deadline grace exceeds the publish retry window.
  - The awaiting set is written data first, in one transaction.
  - Docker calls are killed on cancellation and have timeouts.

Accepted edge: liveness is a TTL key. If the gateway cannot reach Valkey for longer than `live_ttl_secs` while the
worker can, the sweep may call back a result the gateway is still saying, so the caller gets it twice (spoken and
by callback). Duplicates are preferred to losses here.

## Revisit when
The Phase 2 gate runs with a real key, or a benchmark brain is served. Compare success, steps and latency per
type in `evals/reports/system2-*.json`.
