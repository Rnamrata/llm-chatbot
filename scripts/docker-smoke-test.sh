#!/usr/bin/env bash
# Starts the llm-chatbot image and checks it answers, then stops it.
#
#   scripts/docker-smoke-test.sh [image]        (default: llm-chatbot:local)
#
# No Ollama is needed: /health still answers (reporting Ollama as unreachable), and /stats and
# /sources read the empty vector store inside the container.
set -euo pipefail

IMAGE="${1:-llm-chatbot:local}"
NAME="llm-smoke-$$"
PORT="${SMOKE_PORT:-5191}"
BASE="http://127.0.0.1:${PORT}"

fail() {
  echo "FAIL: $*" >&2
  docker logs "$NAME" 2>&1 | tail -30 >&2 || true
  exit 1
}
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker run -d --name "$NAME" -p "${PORT}:5001" "$IMAGE" >/dev/null

echo "Waiting for Flask to answer..."
for i in $(seq 1 60); do
  curl -fsS "$BASE/health" >/dev/null 2>&1 && break
  [ "$i" = "60" ] && fail "/health did not answer within 60 s"
  sleep 1
done

curl -fsS "$BASE/health" | grep -q '"service":"RAG System"' || fail "/health did not describe the service"
echo "  /health answers"

curl -fsS "$BASE/stats" | grep -q '"total_chunks":0' || fail "/stats did not read the empty vector store"
curl -fsS "$BASE/sources" | grep -q '"sources":\[\]' || fail "/sources did not list an empty library"
echo "  /stats and /sources read the vector store"

docker exec "$NAME" python -c "import torch; assert not torch.cuda.is_available(); print('  torch', torch.__version__)" \
  || fail "PyTorch is missing or not the CPU build"
docker exec "$NAME" ffmpeg -version >/dev/null || fail "ffmpeg is missing"
echo "  ffmpeg is installed"

echo "OK: the image works."
