PY ?= python

.PHONY: test lint test-integration eval-golden eval-system2 up

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m mypy services tests evals .claude/hooks .githooks infra/constraints

# Needs the model servers (make up on the GPU box). Fails, never skips, when they are down.
test-integration:
	$(PY) -m pytest -m integration -s

eval-golden:
	$(PY) -m evals.golden_eval

# System 2 task success by type (real brain, Docker, Wikipedia). BRAIN=dots3-note etc. for a benchmark brain.
eval-system2:
	$(PY) -m evals.system2_eval $(if $(BRAIN),--brain $(BRAIN))

up:
	docker compose --env-file .env -f infra/docker-compose.yml up
