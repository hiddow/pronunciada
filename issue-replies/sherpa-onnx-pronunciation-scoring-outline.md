# Outline: pronunciation scoring in sherpa-onnx

Status: a draft for Bill. Nothing here has been posted. It is the later, larger contribution; the
small first step is `sherpa-onnx-zipformer-ctc-subsampling-pr.md` in this folder.

The order below is: (1) the proposal issue to open once the timestamp fix is merged, as text ready
to edit; (2) the pull requests it would lead to; (3) what must be true before each is opened.

---

## 1. The proposal issue (draft text)

**Title:** Proposal: pronunciation scoring (which sounds and words of a known prompt were said right)

**Body:**

I would like to contribute a pronunciation scorer to sherpa-onnx and want to ask first whether
you would take it, and in what shape.

**What it does.** The learner reads a prompt whose expected sounds are known. The scorer returns,
with timestamps, a probability that each sound was right, a probability for each word, one for the
sentence, and for a sound that was wrong, what was heard instead. For Mandarin it also scores the
tone of each syllable and gives one score per character. It runs offline on a CPU.

**How it works.** A CTC phone recogniser (ZIPA small, a Zipformer CTC model that already loads in
sherpa-onnx as `--zipformer-ctc-model`) gives frame posteriors over 127 IPA symbols. A lattice is
built from the expected sounds and their accepted variants. A forward-backward pass gives, for each
sound, how much better "any speech" explains the audio than the expected sound and how much the
audio needs the sound to be there; a best path gives the time span. Small gradient-boosted trees
turn that evidence into calibrated probabilities for sounds, words and the sentence. Mandarin
tones come from a pitch tracker and a 0.7 MB sequence model.

**Size.** The model is 52 MB (4- and 8-bit weights, float arithmetic; it needs ONNX Runtime 1.23
or newer). One data file per language is about 3 MB. The code is about 6,000 lines of C++17,
headers included, with no dependency beyond ONNX Runtime and kaldi-native-fbank.

**Speed.** On an Apple M-series laptop a 10-second recording is scored in about 0.1 to 0.17 s
at 4 threads and 0.3 s at one; almost all of it is the speech model, and everything after the
model takes about 9 ms. Peak memory is about 430 MB. Phone numbers will follow.

**Where it is today.** The scorer is the open-source Python package
[Pronunciada](https://github.com/moglearn/pronunciada) (Apache-2.0, on PyPI). I have ported its
core to C++ in sherpa-onnx's style (config structs with `Validate()` and `ToString()`, an
implementation class behind a pointer, hyphenated file names, a C API, loading from memory
buffers). The C++ agrees with the Python package on 60 English recordings to 3e-7 in every
probability, and on 60 Mandarin recordings to 7e-5.

**What I would not bring.** The text front-end. The expected sounds are an input (a small JSON
object made when the lesson is written), so no dictionary and no G2P code would come with it.

**Questions.**

1. Would you take this as a new feature next to the forced aligner
   (`sherpa-onnx/csrc/pronunciation-scorer.{h,cc}`, a `sherpa-onnx-offline-pronunciation-scorer`
   binary), or would you rather it stay a separate project that uses sherpa-onnx?
2. The scorer needs the frame posteriors of the CTC model, which `OfflineRecognizer` does not
   expose. I can call the model class directly, as the port does, or build on the work that
   exposes CTC log-probabilities, whichever you prefer.
3. For Mandarin tones the model file declares two internal layers as extra outputs. Is a second
   model file acceptable, or should the extra outputs live in the one file (they cost nothing when
   they are not asked for)?
4. Where should the model and the per-language data files be hosted: your `asr-models` release,
   or ours with a download script?
5. Would you want the pull requests in the order below?

*(Attach: the parity table, a 20-second screen recording of the browser demo, the C API header.)*

---

## 2. The pull requests, in order

Each one builds and is useful alone. All of them only add files, except where noted.

| # | Pull request | Size | Contents |
|---|---|---|---|
| 0 | Timestamp fix (separate draft) | 12 lines | `offline-zipformer-ctc-model.cc` reads `subsampling_factor` from the metadata |
| 1 | Core, English | about 4,500 lines | `pronunciation-{scorer,scorer-impl,bundle,acoustic-model,adapter,lattice,aligner,features,calibrator,target}.{h,cc}`, `pronunciation-math.h`, the binary `sherpa-onnx-offline-pronunciation-scorer.cc`, GoogleTest files, an entry in `csrc/CMakeLists.txt` |
| 2 | C API and a Python example | about 400 lines | `c-api.h` / `c-api.cc` additions, `python-api-examples/offline-pronunciation-scoring.py`, pybind11 bindings |
| 3 | WebAssembly demo | about 500 lines | `wasm/pronunciation/` (CMake, a JS wrapper, `index.html`), `build-wasm-simd-pronunciation.sh` |
| 4 | Mandarin tones | about 1,000 lines | `pronunciation-{pitch,tone}.{h,cc}`, the tone factor and the per-character score in the scorer |
| 5 | Mobile bindings | per language | Kotlin (with the symlink in `android/SherpaOnnxAar`), Swift, then the others |
| 6 | More languages | data only | bundles for the other eight languages; German, Japanese and Korean first need three small word rules ported |

What changes when the code moves from `cpp/` here to sherpa-onnx:

- namespace `pronunciada` becomes `sherpa_onnx`; header guards become `SHERPA_ONNX_CSRC_..._H_`;
  the copyright line follows their header comment;
- `fprintf(stderr, ...)` becomes `SHERPA_ONNX_LOGE`, `abort()` becomes `SHERPA_ONNX_EXIT`;
- the command-line tool takes its options through `ParseOptions` and each config struct gets
  `Register(ParseOptions *)`;
- the speech model is loaded through `GetSessionOptions(config)` and `SHERPA_ONNX_TO_ORT_PATH`, and
  the template constructors for the Android asset manager and the OHOS resource manager are added;
- the small JSON reader is dropped in favour of the JSON library sherpa-onnx already fetches
  (`cmake/json.cmake`);
- the WAV reader is dropped in favour of `wave-reader.h`, and resampling comes from `OfflineStream`
  (the port only accepts 16 kHz);
- `cpplint` and `clang-format` with their configuration (the port was written to their style but
  has not been run through their linter).

## 3. Before each step

- **Before the proposal issue:** the timestamp fix is merged or at least reviewed; the browser demo
  is public on pronunciada.dev; the parity tables are in the public repository
  (`results/cpp_parity_en.md`, `results/cpp_parity_zh.md`); a measurement on one real phone.
- **Before pull request 1:** an answer to questions 1, 2 and 4; a tiny test bundle (a few hundred
  kilobytes) so that their CI can run a GoogleTest without downloading the model; the licence table
  for every file in the bundle, taken from `docs/LICENSING.md` (the speech model is CC BY 4.0; the
  English and Mandarin data files were fitted on speechocean762, FLEURS, AISHELL-3 and OMPAL, and
  the table says under which terms).
- **Before pull request 4:** the pitch tracker's behaviour in digital silence is settled in the
  Python package (see `results/cpp_parity_zh.md`: the Python tracker follows FFT rounding noise
  there, the C++ one does not), so that both give the same tones on every recording.
- **Every pull request:** their template asks whether the code was written with AI assistance and
  asks the contributor to confirm that they have reviewed and understand it. Bill answers that
  himself, as he did for the first pull request.

## 4. What I would not promise them

- Word stress, length and coaching are not in the C++ core yet.
- The Mandarin word probability in the C++ core is not yet the product's: the product also reads
  two more kinds of evidence from the model's internal layers (sound identity and contrast heads).
  On 60 native recordings the two differ by 0.02 on average. Sound-level tone numbers are the
  product's.
- Accuracy claims are the Python package's (the benchmark pages); the port inherits them only where
  the parity tables show the same numbers.
