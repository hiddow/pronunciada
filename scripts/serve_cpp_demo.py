"""Serve the local browser page of the C++ core with the two headers that make it cross-origin isolated.

    python scripts/serve_cpp_demo.py [--dir cpp/build-wasm-simd/install/bin/wasm] [--port 6008] [--no-isolation]
                                     [--results DIR]

Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp make the page
cross-origin isolated, which the threaded build needs (SharedArrayBuffer). --no-isolation serves without
them, to check that the page falls back to the single-thread build. --results DIR lets selftest.html save
its log there (PUT /results/<name>.log). Listens on 127.0.0.1 unless --host says otherwise.
"""
from __future__ import annotations

import argparse
import functools
import http.server
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Handler(http.server.SimpleHTTPRequestHandler):
    isolate = True
    results: Path | None = None
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".wasm": "application/wasm", ".mjs": "text/javascript", ".js": "text/javascript"}

    def end_headers(self) -> None:
        if self.isolate:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_PUT(self) -> None:
        name = self.path.rsplit("/", 1)[-1]
        if (self.results is None or not self.path.startswith("/results/") or not name.endswith(".log")
                or "/" in name or name.startswith(".")):
            self.send_error(405)
            return
        n = int(self.headers.get("Content-Length") or 0)
        (self.results / name).write_bytes(self.rfile.read(min(n, 64 << 20)))
        self.send_response(204)
        self.end_headers()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=ROOT / "cpp/build-wasm-simd/install/bin/wasm")
    ap.add_argument("--port", type=int, default=6008)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from another device on the network")
    ap.add_argument("--no-isolation", action="store_true")
    ap.add_argument("--results", type=Path, help="folder where selftest.html may save its log")
    a = ap.parse_args()
    Handler.isolate = not a.no_isolation
    if a.results:
        a.results.mkdir(parents=True, exist_ok=True)
        Handler.results = a.results
    srv = http.server.ThreadingHTTPServer((a.host, a.port), functools.partial(Handler, directory=str(a.dir)))
    print(f"http://{a.host}:{a.port}/  ({'cross-origin isolated' if Handler.isolate else 'no isolation headers'})",
          flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
