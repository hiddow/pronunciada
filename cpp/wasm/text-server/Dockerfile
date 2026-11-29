# The typed-sentence server of the browser page (scripts/text_targets_server.py) as an AWS Lambda
# container image. The same plain HTTP server runs unchanged in Lambda and locally: in Lambda the
# AWS Lambda Web Adapter (an extension, awslabs/aws-lambda-web-adapter, pinned to 1.1.0 as its
# README documents it) turns each invocation into an HTTP request to the server on $PORT.
#
# Build from the repository root, with scripts/ as the context (only the server file is copied).
# Lambda takes only a single-platform image, so build without the provenance and SBOM attachments:
#
#   docker build --platform linux/amd64 --provenance=false --sbom=false \
#       -f cpp/wasm/text-server/Dockerfile -t pronunciada-targets scripts
#
# Locally (outside Lambda the adapter does nothing and the server answers directly):
#
#   docker run --rm --platform linux/amd64 -p 8080:8080 -e PRONUNCIADA_HOST=0.0.0.0 \
#       -e PRONUNCIADA_CORS_BY_PROXY=0 pronunciada-targets
#   curl localhost:8080/health
#
# In Lambda: CORS is set on the function URL (PRONUNCIADA_CORS_BY_PROXY=1 below: the server sends no
# CORS headers).
#
# Built and tested (linux/amd64 under emulation, read-only root file system with /tmp writable):
# 197 MB compressed, about 410 MB of memory in use, ready 6.5 s after start under emulation and
# about 3 s on a cold start in Lambda with 1,024 MB.
FROM python:3.12-slim

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 /lambda-adapter /opt/extensions/lambda-adapter

# Lambda's file system is read-only outside /tmp: everything written at run time goes there
# (jieba's dictionary cache, through the temp folder); HOME and caches point there too.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TMPDIR=/tmp \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    PORT=8080 \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    PRONUNCIADA_CORS_BY_PROXY=1

# The package with its Chinese and Japanese text front-ends, from PyPI, and nothing else. Sudachi
# (pulled in by pyopenjtalk-plus) is never loaded by the package (tests/test_ja_no_sudachi.py), so it
# is removed; the check below fails the build if that stops being true. It also loads both
# front-ends once at build time (the Japanese dictionary ships inside pyopenjtalk-plus; nothing is
# downloaded at run time).
RUN pip install "pronunciada[zh,ja]==1.1.6" \
 && pip uninstall -y sudachipy sudachidict-core \
 && python -c "import sys, pronunciada.core as c; c.phones_for('今日は良い天気です。', 'ja'); c.phones_for('今天天气很好。', 'zh'); assert 'sudachipy' not in sys.modules" \
 && rm -rf /tmp/*
# byte-compiled once here: the read-only file system cannot take .pyc files at run time
RUN python -m compileall -q /usr/local/lib/python3.12/site-packages > /dev/null; true

WORKDIR /var/task
COPY text_targets_server.py ./
RUN chmod 0644 text_targets_server.py

EXPOSE 8080
# loads the Japanese and Chinese front-ends before it listens, so the readiness check (and with it
# the first request) waits for them instead of the first visitor
CMD ["python", "text_targets_server.py", "--warm", "ja,zh"]
