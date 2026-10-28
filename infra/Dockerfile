# One image for our Python services; the TTS target adds Chatterbox (torch, CUDA).
FROM python:3.13-slim AS app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY contracts contracts
COPY services services
COPY evals evals

FROM app AS tts
COPY requirements-tts.txt .
RUN pip install --no-cache-dir -r requirements-tts.txt
