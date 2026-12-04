# Runbook: the Phase 2 gate (System 2)

Gate (playbook): delegated tasks complete for the first three task types (compute, lookup, draft); the call never
blocks on System 2; results are spoken back or delivered by callback.

No API keys are involved (ADR 0005). System 2's brain is Voxtral on the Talker's vLLM server
(`agent.brain` in `services/agent/config.yaml`), so this runs where the Talker runs, with Docker.

## 1. One setting only the owner can give
- In `services/agent/config.yaml`, `agent.web.user_agent`: replace `operator contact not set` with a URL or an email
  where Wikimedia can reach you. Their robot policy requires it, and without it lookups get 403.

## 2. Start the bus and the worker
On the dev box, `make up` starts Valkey, the Talker and the agent with everything else. Elsewhere, with the brain's
vLLM server already reachable at its `base_url`:
```sh
docker run -d --rm --name va-valkey -p 127.0.0.1:6390:6379 \
  valkey/valkey:8.1.11-alpine@sha256:2602ace2be6569bc2bbb06f873776516ab9089821525be34f4305c67eb9db02a
docker pull python:3.13.15-slim@sha256:7c61056e61ac89e852de05f3dc6fa51a6dd2181797bceed46aa725dd7cb2cd3b
export VA_BUS_URL=redis://127.0.0.1:6390/0     # 6390: this laptop's 6379 belongs to another project's Redis
```

## 3. Run the gate
```sh
python -m pytest tests/integration/test_system2.py -m integration -s   # sandbox, Wikipedia, Valkey, real brain
make eval-system2                                                       # success per task type -> evals/reports/
```
`every_type_completed_at_least_once: true` in the eval output is the minimum gate. Read the success rate
too: one success out of three tasks per type passes the minimum. The report also has the right-skill rate, steps
and seconds per type and language. Put the thresholds you want in the human-owned gates file (ADR 0004 has a
proposal).

## 4. In a live call (dev box)
Ask, in English and in Spanish:
- a calculation ("what's the monthly payment on a 300,000 dollar mortgage at 6 percent for 30 years");
- a fact ("who wrote One Hundred Years of Solitude");
- a draft ("write an email to my landlord saying the sink is leaking").

Each should get the filler line at once, the answer a few seconds later (never over you), and the call should
stay usable meanwhile. Hang up before an answer arrives: it lands in the `delegate:callbacks` stream
(`valkey-cli XRANGE delegate:callbacks - +`). Nothing sends callbacks yet (ADR 0004).

## 5. Benchmark brains (optional)
Serve `dots-studio/dots3-note-prev` (multi-GPU node) or `NousResearch/Hermes-4-14B` with vLLM at the URLs in
`services/agent/config.yaml`, then `make eval-system2 BRAIN=hermes-4-14b`.
