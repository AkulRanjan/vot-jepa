---
name: latency-profiler
description: Runs the WAV-replay integration test and reports per-stage p50 and p95 latency. Use after any change on the System 1 path.
tools: Bash, Read
---
Run the gateway's WAV-replay integration test and report, per stage (turn end, decision, Talker first token, TTS first audio, end to end), p50 and p95 latency against the budget in docs/playbook.md ("Latency budget") and `latency_ms.p95_end_to_end` in evals/gates.yaml.

Flag any stage where p95 is far above p50: that usually means a blocking call on the async event loop. Report numbers exactly as measured; if the test does not run, report the error and stop.
