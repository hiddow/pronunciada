# Files the WebAssembly demo is built with

Put these here before building (they are packed into `pronunciada-wasm-main.data`; none of them is
kept in git):

| file | what | made by |
|---|---|---|
| `model.onnx` | the speech model, 52 MB | `python scripts/export_sherpa_onnx.py --out DIR`, then copy `DIR/model.q4.onnx` here as `model.onnx` |
| `pronunciada-en.bin` | the English data file, 3 MB | `python scripts/export_cpp_bundle.py --lang en --out cpp/wasm/assets` |
| `sample.wav` | a 16 kHz mono recording for the "use the sample" button | any clip |
| `sample.target.json` | its expected sounds | `phones_for(text, "en")` of the Python package, as JSON |

A second language is a second `pronunciada-<lang>.bin`. Mandarin tones also need the scoring copy of
the model (`model.q4.scoring.onnx`) in place of `model.onnx`.
