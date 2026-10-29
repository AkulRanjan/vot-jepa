# Our Python services. Every image installs only its hashed lock (infra/constraints/, listed in deps.lock.md):
# no resolver runs at build time, so what runs is what was locked. Base = the dev venv's Python (3.13.15).
FROM python:3.13.15-slim@sha256:7c61056e61ac89e852de05f3dc6fa51a6dd2181797bceed46aa725dd7cb2cd3b AS base
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1

FROM base AS app
COPY infra/constraints/app.txt /tmp/lock.txt
RUN pip install --require-hashes --no-deps -r /tmp/lock.txt
COPY contracts contracts
COPY services services
COPY evals evals

# The TTS servers get their own images: chatterbox-tts and voxcpm pin torch, transformers and gradio differently
# from each other and from the app (gradio 6.8.0 needs starlette<1.0).
FROM base AS tts
COPY infra/constraints/tts.txt /tmp/lock.txt
RUN pip install --require-hashes --no-deps -r /tmp/lock.txt
COPY services services

FROM base AS tts-fallback
COPY infra/constraints/tts-fallback.txt /tmp/lock.txt
RUN pip install --require-hashes --no-deps -r /tmp/lock.txt
COPY services services
