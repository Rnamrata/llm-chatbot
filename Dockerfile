# llm-chatbot (Flask) in a container. Ollama and the review service stay on the host:
# compose.yaml in chatbot-frontend points at them through host.docker.internal.
FROM python:3.12-slim

# ffmpeg turns YouTube audio into what Whisper reads
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# PyTorch (for Whisper) from PyPI brings NVIDIA's CUDA libraries, several GB a container
# without an NVIDIA GPU can't use. The CPU-only build is installed first, so pip keeps it.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1 \
    FLASK_HOST=0.0.0.0 \
    FLASK_PORT=5001

EXPOSE 5001
CMD ["python", "main.py"]
