# The typed-sentence server of the browser page (scripts/text_targets_server.py) as a container.
#
# Build from the repository root, with scripts/ as the context (only the server file is copied):
#
#   docker build --platform linux/amd64 -f cpp/wasm/text-server/Dockerfile -t pronunciada-targets scripts
#   docker run --rm -p 8080:8080 -e PRONUNCIADA_ALLOWED_ORIGINS=https://example.org pronunciada-targets
#
# GET /health -> 200; POST /v1/targets {"text", "lang"} -> the target. Not built yet (no Docker on the
# machine where it was written).
FROM --platform=linux/amd64 python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8080 \
    PRONUNCIADA_ALLOWED_ORIGINS="http://localhost:*,http://127.0.0.1:*"

# The package with its Chinese and Japanese text front-ends, from PyPI, and nothing else. Sudachi
# (pulled in by pyopenjtalk-plus) is never loaded by the package (tests/test_ja_no_sudachi.py), so
# it is removed; the import check below fails the build if that ever stops being true.
RUN pip install "pronunciada[zh,ja]==1.1.6" \
 && pip uninstall -y sudachipy sudachidict-core \
 && python -c "import sys, pronunciada.core as c; c.phones_for('今日は良い天気です。', 'ja'); c.phones_for('今天天气很好。', 'zh'); assert 'sudachipy' not in sys.modules"

RUN useradd --create-home --uid 10001 app
WORKDIR /home/app
COPY text_targets_server.py .
USER app

EXPOSE 8080
# the Japanese and Chinese front-ends are loaded before the first request (--warm ja,zh)
CMD ["python", "text_targets_server.py", "--warm", "ja,zh"]
