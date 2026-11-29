# Files the browser page reads

The WebAssembly module carries no model: the page fetches these files itself, keeps them in the
browser's cache and loads a language's file only when that language is picked. They are copied
next to the page by `scripts/make_cpp_demo.py` (none of them is kept in git).

| file | what |
|---|---|
| `models/model.onnx` | the speech model with the internal layers the scorer reads (`model.q4.scoring.onnx`, 52 MB) |
| `models/pronunciada-<lang>.bin` | one language's scoring data (3 to 9 MB) |
| `samples/<lang>.wav`, `samples/<lang>.target.json` | one recording per language for "measure this device" |
| `sentences.json` | the sentences shown on the page with their expected sounds |
| `tests/` | the WebAssembly check (`selftest.html`) |
