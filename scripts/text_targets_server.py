"""A small server that turns a typed sentence into the expected sounds the on-device scorer reads.

    python scripts/text_targets_server.py [--port 8080] [--host 127.0.0.1]

Routes:
    GET  /health       200 {"ok": true, "version": ...}
    POST /v1/targets   body {"text": "...", "lang": "en"}; 200 with the target: the JSON of
                       pronunciada.core.phones_for(text, lang), each word with the two marks the
                       C++ core reads from the target ("uncertain", "oov"; see docs/CPP_PORT.md)

Only the text comes here; the recording never leaves the device. The text is not logged: the
access log has the method, the route, the status and the time, nothing of the body.

Environment:
    PRONUNCIADA_CORS_BY_PROXY    "1": something in front (a Lambda function URL with its CORS settings)
                                 answers for CORS; the server then sends no CORS headers and checks no
                                 origin. Otherwise the server does CORS itself:
    PRONUNCIADA_ALLOWED_ORIGINS  comma-separated origins allowed to call it from a browser; a trailing ":*"
                                 allows any port, "*" any origin. Default "*" (local use).
    PORT                         the port (default 8080)
    PRONUNCIADA_HOST             the address (default 127.0.0.1; 0.0.0.0 to reach it from outside a container)

Every file the text front-ends write at run time goes to the system temp folder (jieba's dictionary
cache), which is /tmp on Linux: the only writable place on Lambda.

Standard library and pronunciada (with the zh and ja extras) only. handle() is the whole service
(method, path, headers, body -> status, headers, body), so another runtime (a serverless handler,
a hosted app) can call it without the HTTP server below.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

_T0 = time.perf_counter()
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__ in (None, "") and (Path(__file__).resolve().parents[1] / "pronunciada").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout

MAX_CHARS = 200
MAX_BODY = 4096
LANGS = ("en", "de", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh")
DEFAULT_ORIGINS = "*"
_LOCK = threading.Lock()  # the text front-ends are not known to be safe from several threads


def device_target(text: str, lang: str) -> dict:
    """phones_for(text, lang) with the word marks the device reads (as scripts/cpp_parity.py adds them)."""
    from pronunciada import uncertain_word as UW
    from pronunciada import word_lang as WL
    from pronunciada.core import phones_for, reference_from_target

    with _LOCK:
        target = phones_for(text, lang)
        ref = reference_from_target(target, lang)
        for w, u, o in zip(target["words"], UW.flags(ref), WL.oov_words(ref)):
            w["uncertain"] = bool(u)
            w["oov"] = bool(o)
    return target


def allowed_origin(origin: str | None, allowed: str | None = None) -> str | None:
    if not origin:
        return None
    for pat in (allowed if allowed is not None else os.environ.get("PRONUNCIADA_ALLOWED_ORIGINS", DEFAULT_ORIGINS)
                ).split(","):
        pat = pat.strip()
        if not pat:
            continue
        if pat == "*" or pat == origin:
            return origin
        if pat.endswith(":*"):
            base = pat[:-2]
            rest = origin[len(base):]
            if origin.startswith(base) and (rest == "" or (rest.startswith(":") and rest[1:].isdigit())):
                return origin
    return None


def _json(status: int, obj: dict, extra: dict | None = None) -> tuple[int, dict, bytes]:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"}
    headers.update(extra or {})
    return status, headers, body


def handle(method: str, path: str, headers: dict, body: bytes) -> tuple[int, dict, bytes]:
    """The service. headers: request headers with lower-case names. Returns (status, headers, body)."""
    by_proxy = os.environ.get("PRONUNCIADA_CORS_BY_PROXY", "") == "1"
    origin = None if by_proxy else allowed_origin(headers.get("origin"))
    cors = {} if by_proxy else {"Vary": "Origin"}
    if origin:
        cors.update({"Access-Control-Allow-Origin": origin, "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
                     "Access-Control-Allow-Headers": "Content-Type", "Access-Control-Max-Age": "600"})
    path = path.split("?", 1)[0]
    if method == "OPTIONS":
        return (204 if origin or by_proxy else 403), cors, b""
    if headers.get("origin") and not origin and not by_proxy:
        return _json(403, {"error": "this origin may not use the server"}, cors)
    if path == "/health" and method == "GET":
        import pronunciada

        return _json(200, {"ok": True, "version": pronunciada.__version__}, cors)
    if path != "/v1/targets":
        return _json(404, {"error": "not found"}, cors)
    if method != "POST":
        return _json(405, {"error": "use POST"}, {**cors, "Allow": "POST, OPTIONS"})
    if len(body) > MAX_BODY:
        return _json(413, {"error": "the request is too large"}, cors)
    try:
        req = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return _json(400, {"error": "the body must be JSON: {\"text\": ..., \"lang\": ...}"}, cors)
    if not isinstance(req, dict):
        return _json(400, {"error": "the body must be a JSON object"}, cors)
    text, lang = req.get("text"), req.get("lang")
    if lang not in LANGS:
        return _json(400, {"error": "unknown language; one of " + ", ".join(LANGS)}, cors)
    if not isinstance(text, str) or not text.strip():
        return _json(400, {"error": "the text is empty"}, cors)
    if len(text) > MAX_CHARS:
        return _json(400, {"error": f"the text is longer than {MAX_CHARS} characters"}, cors)
    try:
        target = device_target(text, lang)
    except ImportError:
        return _json(503, {"error": "this language's text front-end is not installed on the server"}, cors)
    except ValueError as e:
        msg = str(e)
        if "no scorable sounds" in msg:
            msg = "no sounds to score in this text"
        elif "empty" in msg:
            msg = "the text is empty"
        else:
            msg = "this text cannot be read aloud as written"
        return _json(422, {"error": msg}, cors)
    if not target.get("words"):
        return _json(422, {"error": "no words to score in this text"}, cors)
    return _json(200, target, cors)


def warm(langs=("ja", "zh")) -> dict:
    """Load the slow text front-ends before the first request; returns the time per language (ms)."""
    sample = {"ja": "今日は良い天気です。", "zh": "今天天气很好。", "en": "Good morning.", "de": "Guten Morgen.",
              "es": "Buenos días.", "fr": "Bonjour.", "it": "Buongiorno.", "ko": "안녕하세요.", "pt": "Bom dia.",
              "ru": "Доброе утро."}
    out = {}
    for lang in langs:
        t = time.perf_counter()
        try:
            device_target(sample[lang], lang)
        except ImportError:
            pass
        out[lang] = round((time.perf_counter() - t) * 1e3)
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "pronunciada-targets"
    sys_version = ""

    def _do(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(n, MAX_BODY + 1)) if n > 0 else b""
        status, headers, out = handle(self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = do_OPTIONS = _do

    def log_message(self, fmt: str, *args) -> None:
        # the route and the status only: never the text
        sys.stderr.write(f"{self.log_date_time_string()} {self.command} {self.path.split('?', 1)[0]} "
                         f"{args[1] if len(args) > 1 else ''}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default=os.environ.get("PRONUNCIADA_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    ap.add_argument("--warm", default="ja,zh", help="languages whose text front-end is loaded at start-up")
    a = ap.parse_args()
    times = warm(tuple(x for x in a.warm.split(",") if x))
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"http://{a.host}:{a.port}/v1/targets ready {time.perf_counter() - _T0:.2f} s after start "
          f"(warm-up ms: {times})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
