# Deploying the browser demo

The demo is a static page that scores recordings on the visitor's device (`cpp/wasm/`), plus an
optional small server that turns a typed sentence into its expected sounds
(`scripts/text_targets_server.py`). Recordings never leave the device; only typed text goes to
the server.

## 1. Build the page

```bash
./cpp/build-wasm-simd.sh
```

```bash
python scripts/make_cpp_demo.py
```

The page is then in `cpp/build-wasm-simd/install/bin/wasm/`.

## 2. What goes to the static host

| file | size | notes |
|---|---|---|
| `index.html`, `app.js`, `pronunciada.js` | small | the page |
| `pronunciada-wasm-main.js`, `pronunciada-wasm-main.wasm` | 0.1 MB, 13.1 MB | the scorer |
| `ort/` (`ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs`, `ort-wasm-simd-threaded.wasm`, `README.txt`) | 14.9 MB | onnxruntime-web (MIT), used only when the page is cross-origin isolated |
| `models/pronunciada-<lang>.bin` | 3.1 to 9.0 MB each | the ten language files |
| `sentences.json`, `samples/` | 0.1 MB, 3.6 MB | the ready-made sentences and the "measure this device" recordings |
| `_headers` | small | the two headers below, for hosts that read this file |

Leave out `models/model.onnx` when the host limits file size (Cloudflare static assets: 25 MiB per
file), and always leave out `tests/` (the WebAssembly check, about 185 MB), `selftest.html` and
`selftest.js`.

## 3. The model

The speech model (`model.onnx`, 52.3 MB) is too large for hosts with a per-file limit. Put it in
object storage or on a model hub and set `MODEL_URL` at the top of `app.js` to its address. The
page fetches it with a CORS request and no credentials, so the place it comes from must send
`Access-Control-Allow-Origin` (for the page's origin, or `*`). Under the isolation headers a
download without CORS is blocked. The file is the scoring copy of the model
(`model.q4.scoring.onnx`, the one `make_cpp_demo.py` copies), not the plain `model.q4.onnx`.

## 4. The two headers

The threaded build needs the page to be cross-origin isolated. Every path of the page must be
served with:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

`cpp/wasm/_headers` sets them on hosts that read a `_headers` file (Cloudflare, Netlify). Without
them the page still works, on one thread. Under them, nothing from another site may be embedded
without CORS or `Cross-Origin-Resource-Policy: cross-origin` (images, scripts, iframes, video
players).

## 5. The text server (optional)

Without it, leave `TARGETS_URL` in `app.js` empty: the typing box is hidden and the page needs no
server. With it, set `TARGETS_URL` to the server's `/v1/targets` address.

The server: `GET /health` returns 200; `POST /v1/targets` with `{"text": "...", "lang": "en"}`
returns the target. Texts over 200 characters are refused. The text is not logged.
`cpp/wasm/text-server/Dockerfile` builds it as an AWS Lambda container image (the command is in its
header; Lambda needs a single-platform image, so `--provenance=false --sbom=false`).

| setting | meaning |
|---|---|
| `PORT` | the port (8080) |
| `PRONUNCIADA_HOST` | the listen address (127.0.0.1; 0.0.0.0 to reach it from outside a container) |
| `PRONUNCIADA_CORS_BY_PROXY=1` | something in front does CORS (a Lambda function URL); the server sends no CORS headers. Set in the image |
| `PRONUNCIADA_ALLOWED_ORIGINS` | when the server does CORS itself: allowed origins, comma-separated, `:*` for any port, default `*` |
| `AWS_LWA_READINESS_CHECK_PATH=/health` | set in the image: Lambda sends no request before the server is ready |

On a Lambda function URL, the CORS settings must allow the page's origin (exactly as the browser
sends it, for example `https://demo.example.org`), the method `POST` and the header
`Content-Type`; otherwise the browser blocks the answer and the page says the server could not be
reached. Memory: the server uses about 410 MB; 1,024 MB gave a cold start of about 3 s.
