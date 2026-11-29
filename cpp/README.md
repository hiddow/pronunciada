# Pronunciada C++ core

The scoring core of Pronunciada in C++17, laid out like
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): ONNX Runtime and kaldi-native-fbank are the
only dependencies. Design, scope and what is not ported yet: [docs/CPP_PORT.md](../docs/CPP_PORT.md).
Parity with the Python package: [results/cpp_parity_en.md](../results/cpp_parity_en.md),
[results/cpp_parity_zh.md](../results/cpp_parity_zh.md).

## Build

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

CMake downloads kaldi-native-fbank and, on Apple silicon, the ONNX Runtime build that sherpa-onnx
pins. On other platforms unpack an ONNX Runtime release (1.23 or newer) and pass
`-DONNXRUNTIME_DIR=<folder with include/ and lib/>`.

## Files it needs

```bash
python scripts/export_sherpa_onnx.py --out models          # model.q4.onnx (52 MB)
python scripts/export_cpp_bundle.py --lang en --out models  # pronunciada-en.bin (3 MB)
```

The expected sounds of a prompt are made by the Python package and stored as JSON:

```bash
python -c "import json; from pronunciada.core import phones_for; print(json.dumps(phones_for('Good morning', 'en')))" > target.json
```

## Score a recording

```bash
build/pronunciada/csrc/pronunciada-score --model models/model.q4.onnx --bundle models/pronunciada-en.bin --wav clip.wav --target target.json
```

The WAV file must be 16 kHz mono (16-bit PCM or 32-bit float). The result is a JSON object: the
sentence probability, and per word and per sound a probability with start and end times.

## From another language

`pronunciada/c-api/c-api.h` is the C API (create a scorer, score samples against a target, free the
result). `python-api-examples/score.py` calls it through ctypes.

## Mandarin tones

```bash
python scripts/export_sherpa_onnx.py --out models --scoring   # also writes model.q4.scoring.onnx
python scripts/export_cpp_bundle.py --lang zh --out models
```

Give the tool `models/model.q4.scoring.onnx` and `models/pronunciada-zh.bin`. The result then has
a tone probability and a character score per syllable and a tone factor per word. `--tones 0`
switches them off.

## Timing

```bash
build/pronunciada/csrc/pronunciada-score --model models/model.q4.onnx --bundle models/pronunciada-en.bin --list clips.tsv --benchmark --num-threads 4
```

`clips.tsv` has one recording per line: `wav<TAB>target<TAB>out`. Numbers and how to run this on a
phone: [docs/CPP_PHONE_MEASUREMENT.md](../docs/CPP_PHONE_MEASUREMENT.md).

## In the browser

`build-wasm-simd.sh` builds the WebAssembly version, a plain demo page and a self-test (`wasm/`).
It needs the Emscripten SDK (4.0.23); `wasm/assets/README.md` lists the files it packs. What the
check found: [results/cpp_wasm_check.md](../results/cpp_wasm_check.md).

## Check against Python

```bash
python scripts/cpp_parity.py --lang en --clips 60
python scripts/cpp_parity.py --lang zh --clips 60 --tone
```
