# 0001: CI runs locally, not on GitHub

Date: 2026-10-24 · Status: accepted · Amended 2026-10-28 (local git)

## Context
Phase 0 of the playbook asks for GitHub Actions (ruff, mypy, pytest), a git pre-commit secret scanner,
and a headless Claude Code review on every PR. The owner asked for everything to run locally, with no GitHub setup for now.

## Decision
`make lint` and `make test` are the CI: run both before every merge. The Claude Code hooks in
`.claude/settings.json` still block protected-path writes, dangerous commands and key patterns.
The PostToolUse lint hook is `python .claude/hooks/lint_changed.py` (lints the edited file) instead of
`make lint-changed`, because it needs no git and no make.

Amendment (2026-10-28): the project is now a local git repo with no remote. `.githooks/pre-commit` (installed with
`git config core.hooksPath .githooks`) blocks staged files containing a key pattern and any commit while a golden
clip's hash appears in `data/manifests/`. It shares its patterns with the Claude Code hooks.

## Revisit when
The repo moves to GitHub: add a workflow running `make lint test` and the pre-commit checks, plus the headless
`skeptic-reviewer` review.
