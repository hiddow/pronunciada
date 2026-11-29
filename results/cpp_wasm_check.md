# WebAssembly check of the C++ core (29 November 2026)

A private technical check, not a demo. Question: does the browser build run the 52 MB model at
all, does it give the native numbers, and what does it cost.

**Verdict: it runs, and it matches.** English and Mandarin (with tones) give the same numbers in
the browser as the native C++ tool, which in turn matches the Python package
(`results/cpp_parity_en.md`, `results/cpp_parity_zh.md`).

## What was built

`cpp/build-wasm-simd.sh` with Emscripten 4.0.23: the C++ core, kaldi-native-fbank and the static
WebAssembly build of ONNX Runtime 1.28.2 that sherpa-onnx pins (SIMD, one thread), linked into one
module. The model file is `model.q4.scoring.onnx` (4- and 8-bit weights, float arithmetic, with
the two extra outputs the tone model reads); it loads and runs without any change. The npm package
`onnxruntime-web` was not tested: this is the route sherpa-onnx's own browser builds use.

## Same numbers as native

`cpp/wasm/selftest.js` scores recordings and compares every probability and timestamp with the
native tool's result for the same file (20 FLEURS train clips per language, 3.5 minutes each).

| | clips | values compared | largest difference | over 1e-4 | text mismatches |
|---|---|---|---|---|---|
| English | 20 | 12,963 | 4.8e-7 | 0 | 0 |
| Mandarin with tones | 20 | 13,706 | 8.9e-7 | 0 | 0 |

The same figures came out under Node 26 and in a browser (Chromium 156, the Claude desktop app's
built-in browser, on the Apple M-series laptop). Safari, Firefox and phones were not tested.

## Download size

| file | bytes | with gzip |
|---|---|---|
| `pronunciada-wasm-main.wasm` (code, ONNX Runtime included) | 12.8 MB | 3.5 MB |
| `pronunciada-wasm-main.data` (model 52.3 MB, English 3.2 MB, Mandarin 3.2 MB, a sample) | 59.2 MB | 49.2 MB |
| JavaScript | 0.1 MB | |

A page for one language downloads about 51 MB with gzip: the model does not compress much.

## Load time

The page was served from the laptop itself, so the download took no time and says nothing about a
real connection. After the download: 0.05 s until the module is ready and 0.42 s to create a scorer
(ONNX Runtime reading the model). On a 50 Mbit/s connection the first visit would be dominated by
about 9 seconds of download; later visits come from the browser's cache.

## Time per sentence (one thread)

| | per recording, median | 90th percentile | worst | faster than real time | of which the speech model |
|---|---|---|---|---|---|
| English, browser | 674 ms | 760 ms | 1,083 ms | 16 x | 658 ms |
| Mandarin with tones, browser | 651 ms | 911 ms | 1,283 ms | 15 x | 580 ms |
| English, Node | 660 ms | 767 ms | 1,100 ms | 17 x | 644 ms |
| Mandarin with tones, Node | 651 ms | 902 ms | 1,288 ms | 15 x | 592 ms |

The recordings are 10.6 seconds long on average. Native C++ on the same laptop needs about 300 ms
at one thread, so WebAssembly costs a factor of about 2.2. The build has no threads; a threaded
build needs a page served with cross-origin isolation headers and was not tried.

## Memory

With a small starting size the WebAssembly memory grew to 275 MB while scoring (the default build
reserves 512 MB at start). The packed files (59 MB) are held outside that.

## Not checked

- a real phone browser (memory limits and speed there are the open question);
- Safari and Firefox;
- threads;
- microphone recording on the demo page `index.html` (the check used files).

## To repeat

```bash
source ~/.cache/pronunciada/cpp-tools/emsdk/emsdk_env.sh
```

```bash
cpp/build-wasm-simd.sh
```

```bash
python scripts/cpp_wasm_selftest_data.py --dest cpp/build-wasm-simd/install/bin/wasm
```

```bash
cd cpp/build-wasm-simd/install/bin/wasm && node selftest.js
```

In a browser: serve that folder (`python3 -m http.server 6008`) and open `selftest.html`.
