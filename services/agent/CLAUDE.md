# agent (System 2)

- Run: `python -m services.agent.worker`. Needs Valkey (`agent.bus.url`, or `VA_BUS_URL`), Docker (for
  `run_python`) and the Talker's vLLM server (the brain). No API keys. Design and reasons: docs/decisions/0004,
  0005.
- In: `DelegateTask` from the `delegate:tasks` stream. Out: `DelegateResult` on `delegate:results:<session>`, or
  `delegate:callbacks` once the call has ended (contracts/delegate.schema.json). Delivery rules: `bus.py`.
- `loop.py` is the agent loop: `choose_skill` first, then only that skill's tools, then `finish`. The tool list
  never changes within a task. Skills are `skills/*.md` (frontmatter: name, description, tools).
- Tools (`tools.py`) are allow-listed in `config.yaml`. `run_python` runs in a throwaway, network-less, read-only
  container (`sandbox.py`); never add a mount, a network or `--privileged`. Lookups are Wikipedia-only: no
  arbitrary URL fetching.
- Brains (`brains.py`): self-hosted only, on vLLM's OpenAI-compatible API. Voxtral on the Talker's server by
  default; dots3-note and Hermes are optional `config.yaml` entries for bigger hardware. Never a hosted API that
  needs a key (ADR 0005). Model ids and revisions are pinned; never "-latest".
- Never log task goals, tool output or results: they are user text. Log task ids and statuses.
- Tests: `tests/test_agent_loop.py`, `test_agent_tools.py`, `test_agent_bus.py`, `test_system2_eval.py`; real:
  `tests/integration/test_system2.py`; task success by type: `make eval-system2`.
