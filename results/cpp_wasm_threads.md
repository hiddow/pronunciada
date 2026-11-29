# Browser: single-thread and threaded builds (29 November 2026, night)

Same 20 FLEURS train clips per language (200 clips, 36 minutes of speech), the same page served
locally by `scripts/serve_cpp_demo.py` with the two cross-origin isolation headers, in the Claude
desktop app's browser (Chromium 156) on this laptop (Apple M-series, 12 threads). Each clip is
compared with the native C++ tool's result for the same file (every probability, score and
timestamp; tolerance 1e-4). One warm-up clip per language, not counted. Check page:
`cpp/wasm/selftest.html?threads=N` (0 = the single-thread build).

- **single-thread build**: the module runs the speech model with the static ONNX Runtime 1.28.2
  inside it.
- **threaded build**: the same module prepares the input and finishes the scoring; the speech model
  runs in onnxruntime-web 1.31.1 with 1, 2 or 4 threads (`docs/CPP_PORT.md`, section 8).

## Time per clip (median over 20 clips, ms; clips are 8 to 15 s long)

| language | single-thread build | threaded, 1 thread | threaded, 2 threads | threaded, 4 threads |
|---|---|---|---|---|
| English | 724 | 727 | 433 (rerun; first run 1,490, see below) | 279 |
| German | 697 | 681 | 427 | 295 |
| Spanish | 691 | 678 | 422 | 293 |
| French | 661 | 638 | 379 | 242 |
| Italian | 688 | 677 | 409 | 273 |
| Japanese | 747 | 727 | 439 | 287 |
| Korean | 849 | 831 | 515 | 360 |
| Portuguese | 877 | 854 | 550 | 361 |
| Russian | 719 | 696 | 451 | 310 |
| Mandarin | 698 | 663 | 409 | 291 |

The speech model is about 85 to 90 % of the time with one thread and about 65 % with four; the rest
(alignment and the score models, 50 to 130 ms) stays on one thread. Four threads make a clip 2.4
times faster than one. The first English run at 2 threads was slow in every stage, including the
ones that do not use threads (alignment 25 ms instead of 9), so the machine was busy; the rerun of
the same 20 clips gave 433 ms. Under Node the same English clips took 736, 734, 427 and 284 ms.

## Memory

| | single-thread build | threaded, 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| the module's own memory (browser) | 266 MB for one language, 382 MB after all ten in one page | 128 MB | 128 MB | 128 MB |
| the whole process under Node, English | 560 MB | 675 MB | 778 MB | 796 MB |

In the threaded build the model sits in onnxruntime-web's memory instead of the module's, and each
thread has its own working memory; the browser here does not report onnxruntime-web's part, so the
Node figure (which also counts Node itself) is the comparison. The threaded build uses about
115 to 235 MB more.

## Download

| file | size | gzip | brotli | which build |
|---|---|---|---|---|
| `pronunciada-wasm-main.wasm` + `.js` | 13.2 MB | 3.6 MB | 2.3 MB | both |
| `ort/ort-wasm-simd-threaded.wasm` + two `.mjs` | 14.9 MB | 3.8 MB | 2.4 MB | threaded only |
| `models/model.onnx` | 52.3 MB | about 49 MB | | both |
| one language file | 3.1 to 9.0 MB | | | both |

## Agreement with the native tool

| | single-thread build | threaded, 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| values over 1e-4, of about 175,000 | 3 | 3 | 40 | 7 |
| largest difference | 1.3e-3 | 1.3e-3 | 0.17 | 0.017 |

- Single-thread build and 1 thread: the same three clips, the same values to every digit (one
  sound's 0-2 score each in English, German and French). The German and French ones are the clips
  that differed natively before the adapter fix; the native tool on Apple systems now sums the
  adapter's matrix product through Accelerate, as NumPy does, and the WebAssembly module keeps the
  portable order.
- 2 and 4 threads: onnxruntime-web's output changes with the thread count. On one 11-second clip
  the log-probabilities at 1, 2 and 4 threads differ from each other by up to 3e-5 and only about
  35 % of them are identical. That is enough to move a calibration branch on a few clips:
  Portuguese at 2 threads (35 values, the largest a syllable's stress probability, 0.17) and
  Russian at 4 threads (5 values, the largest a sound's strict probability, 0.017); French at 2
  threads has 3 values over instead of 1. Whether a given thread count repeats its numbers exactly
  was not checked beyond one case (English at 2 threads gave the same largest difference twice).

For scale: the Python package itself moves by up to 0.18 on some clips when a recording is made
one part in a million louder (`results/cpp_parity_*.md`, "Python against itself").

Raw logs: `~/.cache/pronunciada/cpp/wasm-measure/` (not in the repository).
