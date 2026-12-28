# The current defender as a small web service: onnxruntime and numpy, no PyTorch. See service/app.py for what it answers.
#
#   docker build -f service/Dockerfile -t truegain-defender .        from the root of the repository
#   docker run --rm -p 7860:7860 -e ALLOWED_ORIGINS=https://example.org truegain-defender
#
# The port is 7860, or $PORT where a host sets one. It also fits a Hugging Face Docker Space: put this file at the root of
# the Space, everything it copies at the same places, and "sdk: docker" at the top of the Space's README.md. In December
# 2026 Hugging Face only lets paid accounts create Docker Spaces. The page itself needs no service, because the model also
# runs in the browser.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir --disable-pip-version-check -r service/requirements.txt

COPY truegain/__init__.py truegain/__init__.py
COPY truegain/ship/__init__.py truegain/ship/pieces.py truegain/ship/scorer.py truegain/ship/
COPY service/app.py service/app.py
COPY web/public/models web/public/models

USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "-c", "import os, urllib.request as u; u.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '7860')}/health\", timeout=4)"]
CMD ["sh", "-c", "exec uvicorn --factory service.app:create --host 0.0.0.0 --port ${PORT:-7860} --no-access-log --limit-concurrency 32"]
