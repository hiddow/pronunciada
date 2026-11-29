# Measuring the C++ core on a real phone

What the measurement is, what it needs, and the numbers of a laptop to compare with.

## What is measured

The command-line tool has a benchmark mode. It loads the model once, scores every recording of a
list once to warm up, then scores them again and prints one JSON line:

```bash
pronunciada-score --model model.q4.onnx --bundle pronunciada-en.bin --list clips.tsv --benchmark --repeat 2 --num-threads 4
```

- `load_ms`: time to load the model and the language file;
- `clip_ms`: time to score one recording (median, 90th percentile, worst);
- `median_ms`: where the time goes (features and speech model, alignment, scoring);
- `times_real_time`: seconds of audio scored per second;
- `peak_memory_mb`: the most memory the process held.

It is run at 1, 2 and 4 threads on the 60 English and the 60 Mandarin clips of the parity check
(FLEURS train, about 10 seconds each), so the phone's numbers can be set next to the ones below.

## Laptop numbers (Apple M-series, 29 November 2026)

The laptop was running other jobs at the time, so read these as rough.

| | threads | load | per recording, median | 90th percentile | worst | faster than real time | peak memory |
|---|---|---|---|---|---|---|---|
| English | 1 | 0.4 s | 303 ms | 473 ms | 764 ms | 32 x | 426 MB |
| English | 2 | 0.5 s | 254 ms | 500 ms | 809 ms | 35 x | 427 MB |
| English | 4 | 0.5 s | 168 ms | 256 ms | 495 ms | 57 x | 426 MB |
| Mandarin with tones | 1 | 0.4 s | 382 ms | 611 ms | 863 ms | 26 x | 437 MB |
| Mandarin with tones | 2 | 0.5 s | 267 ms | 408 ms | 550 ms | 39 x | 436 MB |
| Mandarin with tones | 4 | 0.4 s | 168 ms | 286 ms | 410 ms | 59 x | 435 MB |

Almost all of the time is the speech model. In a second run on a quieter laptop, back to back with
the Python package on the same English clips: C++ 106 ms per recording at 4 threads (96 ms of it
the model), Python 136 ms (106 ms the model). After the model, C++ needs about 9 ms where Python
needs about 30. Mandarin adds about 45 ms for tones, most of it the pitch tracker's correlation,
which is summed directly today and can be made several times faster.

Peak memory is higher than the 52 MB file suggests because ONNX Runtime expands the 4-bit weights
to ordinary numbers when it loads the model.

## An Android phone (about an hour once the tools are there)

No app is needed: Android runs command-line programs from a computer over USB.

Needs:

1. the phone, a USB cable, and "USB debugging" switched on (Settings, About phone, tap "Build
   number" seven times, then Developer options, USB debugging);
2. Android's command-line tools on the computer: `platform-tools` (15 MB) and the NDK (the compiler
   for Android; about 1 GB to download and 2 to 3 GB unpacked);
3. ONNX Runtime for Android, the build sherpa-onnx pins (`onnxruntime-android-1.28.2.zip` from
   csukuangfj/onnxruntime-libs, 34 MB).

Steps:

```bash
cmake -S cpp -B build-android -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DONNXRUNTIME_DIR=<unpacked ONNX Runtime> -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build-android -j 8
```

```bash
adb push build-android/pronunciada/csrc/pronunciada-score libonnxruntime.so model.q4.onnx pronunciada-en.bin clips/ /data/local/tmp/pron/
```

```bash
adb shell "cd /data/local/tmp/pron && LD_LIBRARY_PATH=. ./pronunciada-score --model model.q4.onnx --bundle pronunciada-en.bin --list clips.tsv --benchmark --repeat 2 --num-threads 4"
```

The clips are the WAV files and target files the parity script writes
(`~/.cache/pronunciada/cpp/parity/en/`), with a list file whose paths are relative.

## An iPhone (about half a day)

An iPhone does not run command-line programs, so the measurement needs a one-screen app that calls
the same benchmark through the C API and shows the JSON line.

Needs:

1. Xcode with its licence accepted (`sudo xcodebuild -license accept`);
2. an Apple ID signed in to Xcode (a free one is enough; the app then runs for 7 days);
3. the phone connected, "Developer Mode" switched on (Settings, Privacy & Security), and the
   computer trusted;
4. ONNX Runtime for iOS, the build sherpa-onnx pins
   (`onnxruntime-ios-static-xcframework-1.28.2.xcframework.zip` from the same place).

Work: a CMake build of `cpp/` for iOS, the benchmark moved from the command-line tool into a
function the app can call, a SwiftUI screen with one button, and the model, the language file and
the clips added to the app as resources.

## First: the browser page (no app, no cable)

The local page (`cpp/wasm/index.html`, assembled by `scripts/make_cpp_demo.py`) has a
"Measure this device" button: it scores the chosen language's sample recording five times after a
warm-up and shows the median time per sentence, the page's memory, the device memory the browser
reports (Safari reports none), whether the speech model ran on several threads, and the browser.
To open it on a phone from a computer, both must be on the same Wi-Fi and the computer serves the
folder:

```bash
python3 scripts/serve_cpp_demo.py --host 0.0.0.0
```

Then open `http://<the computer's address>:6008/` on the phone. Two catches over the local
network: Safari only allows the microphone on `https://` pages or `localhost`, and browsers treat a
plain-http address on the network as not secure, so the page is not cross-origin isolated there and
runs single-threaded. The measurement button works either way; recording on the phone and the
threaded build need the page on an `https://` address.

What the browser number means: WebAssembly is slower than a native app (on the laptop above 2.2
times with one thread; with four threads the browser took 242 to 361 ms per clip,
`results/cpp_wasm_threads.md`). It is the number a learner gets from the web page.
