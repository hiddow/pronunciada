# C++ port of the scoring core

One C++ code base for three uses: a demo that runs in the browser, measurements on a real phone,
and a library in the layout of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). It lives in
`cpp/` and follows sherpa-onnx's conventions (CMake, ONNX Runtime, kaldi-native-fbank, config
structs with `Validate()` / `ToString()`, an implementation class behind a pointer, a C API,
hyphenated file names), so the code fits that project's tree with a copy and a rename (section 7).

Text handling stays off the device. The port takes the expected sounds as input (the target format
of `pronunciada.core`, version 1) and never reads a dictionary.

## 1. What the minimal feature is

Pronunciada's scorer has two kinds of evidence. The first kind is computed from the speech model's
ordinary output, the frame-by-frame sound probabilities. The second kind reads more: the pitch of
the voice, or the speech model's internal layers. The minimal feature is the first kind only.

**Step 1, "posteriors only"** (English first; the code is the same for every language, but
only English and Mandarin are checked, and German, Japanese and Korean have extra word rules that
are not ported):

| stage | what it does | Python it mirrors |
|---|---|---|
| features | 80-bin fbank, kaldi-native-fbank, the options of `pronunciada/audio.py` | `audio.fbank` |
| edge padding | silence added around a tightly cut clip before the model, removed after | `audio.edge_pad`, `Scorer._posteriors` |
| speech model | ONNX Runtime on `model.q4.onnx` (52 MB) | `acoustic.AcousticModel` |
| adapter | the language's small correction of the model's output | `adapter.Adapter` |
| alignment | lattice of the expected sounds, forward-backward evidence, best path | `reference/lattice.py`, `reference/align.py` |
| feature table | per-sound, per-word and per-sentence inputs | `reference/features.py`, `features.sentence_table` |
| calibrators | gradient-boosted trees: sound, word, word 0-10, sentence | `reference/calibrate.py` |
| contrast caps | the round-16 caps on a few confusable sounds (English th, Mandarin aspiration) | `calibrate.apply_contrast_caps` |
| word presence | P(the word was said at all) | `scorer._present_prob` |
| results | sentence, word and sound probabilities, timestamps, "heard instead" | `Scorer._assemble` |

What this gives for **English**, measured against the released package on 15 practice clips before
any C++ was written (the Python package has switches that turn the other evidence off, so the
comparison is exact):

- every sound probability: identical to the product;
- every word's "sounds" probability and "was it said" probability: identical;
- the sentence probability: identical (the newer English sentence model changed the 0-10 scores,
  not the probability);
- the word's final probability: differs for 42 % of words, by 0.004 on average and 0.19 at most,
  because the product also multiplies in a word-stress factor.

**Step 2, Mandarin tones:** a pitch tracker, the tone model (a 0.7 MB ONNX file), the tone factor
in the word probability and the per-character score. The shipped tone model also reads two
internal layers of the speech model, so step 2 loads the "scoring" copy of the model file (same
weights, two more outputs declared; `scripts/export_sherpa_onnx.py --scoring`).

**What waits, stated plainly:**

- **Word stress** (English, German, Spanish, Italian, Portuguese, Russian) waits. It needs the pitch
  tracker and internal layers like the tone model, plus a reliability rule that reads the
  audio-quality check. It will reuse step 2's pitch code.
- **Length** (Japanese long and short sounds) waits.
- **Coaching** (the tips and "what to change") waits, and so does the audio-quality gate.
- The **head-based channels** wait: the sound-identity and contrast heads that read internal
  layers (Mandarin, Korean, Russian, Japanese, German, Spanish, Portuguese). For Mandarin this
  means that after step 2 a sixth of the sound probabilities still differ a little from the
  product (0.005 on average).
- The **0-10 and 0-2 human-scale scores** wait in their product form (English ones read internal
  layers and a small sequence model). The core computes the older, posteriors-only versions
  because the sentence probability needs them as inputs; they are not exposed yet.
- Not ported: the French carrier-recording trick for one-word clips, the optional explain-away
  second pass (off by default), word alternatives (Spanish numbers), resampling (input must be
  16 kHz mono).

The planned per-sound **contrast** score has a reserved place: an optional extra value per sound in
the result (section 4) and an optional section in the bundle (section 5). In Python it is being
built as a question about one sound against a named other sound
(`result.contrast(word, sound, against="i")`), so the C API will most likely also get a call of
that shape, `PronunciadaContrast(result, sound_index, against_ipa)`, which means a result keeps its
frame probabilities until it is freed. Nothing in the present structs has to change for that.

### Where it stands (29 November, evening): every scoring output, ten languages

The later rounds ported everything that produces a score. The C++ core now gives, for all ten
languages, every output of the default product: sentence probability and the four 0-10 sentence
scores, nativeness, word probability with its parts and its 0-10 score, tone, stress, length and
per-character scores, sound probabilities and 0-2 scores, timestamps and "heard instead". The
channels added: word stress with its reliability rule, the delivery measures, the human-scale score
models and the English sequence head, the round-17 contrast heads, the round-19 identity heads
(generic, German, Korean, Japanese) with their word rules, the extra-sound evidence, the German
word recalibration, the Japanese length channel and word step, the French carrier recordings for
short clips and the Spanish word alternatives. Parity: `results/cpp_parity_summary.md`.

Parity after the adapter fix (29 November, night): every language, the French short clips and the
Spanish number prompts are within 1e-4 of Python on every value (largest difference 2.6e-6), with
the pitch tracker's correlation summed directly in the Python reference. The five values that had
been over the tolerance came from the adapter's matrix product: NumPy hands it to Apple's
Accelerate library, which sums in another order. The features and the speech model's output were
already bit-identical (ONNX Runtime 1.28.2 in C++, 1.32.0 in Python); an earlier note that blamed
the versions was wrong. On Apple systems the C++ adapter now calls the same Accelerate routine
(`PRONUNCIADA_USE_ACCELERATE`, on by default); other builds keep the portable product and can
differ from Python in a posterior's last bits.

Still not ported, none of them a score: coaching (tips and sound feedback, including 1.1.6's
`result.contrast(...)` and `result.sound_feedback(...)`), the audio-quality gate (its
signal-to-noise estimate is ported because the stress rule reads it), the explain-away second pass
(off by default in every language), and resampling (input must be 16 kHz).

Two marks the Python scorer reads from the prompt text are taken as data, because the device has
no text: `"uncertain": true` on a word whose pronunciation is a guess, and `"oov": true` on a German
word read by letter rules. `scripts/make_cpp_demo.py` shows how a target is made with them.

## 2. Why this cut

"Posteriors only" came first because it is the largest piece that needs nothing new from
sherpa-onnx's model loading: `model.q4.onnx`
already loads there as an offline Zipformer CTC model. Everything after the speech model is plain
arithmetic on its output, about two thousand lines with no dependency. English needs the least
code. Mandarin comes second because the tone model is what Mandarin learners need most and it is
the part sherpa-onnx's users will ask about.

## 3. Module layout

```
cpp/
  CMakeLists.txt                  options PRONUNCIADA_ENABLE_{TESTS,BINARY,C_API,WASM}
  cmake/                          onnxruntime.cmake, kaldi-native-fbank.cmake (same pins as sherpa-onnx)
  pronunciada/csrc/
    pronunciation-scorer.{h,cc}            public class, config structs, result structs
    pronunciation-scorer-impl.{h,cc}       the pipeline (behind a pointer)
    pronunciation-bundle.{h,cc}            reader of the flat language bundle (file or memory)
    pronunciation-acoustic-model.{h,cc}    ONNX Runtime session, fbank, edge padding
    pronunciation-adapter.{h,cc}
    pronunciation-lattice.{h,cc}
    pronunciation-aligner.{h,cc}           evidence and best path
    pronunciation-features.{h,cc}          sound, word and sentence tables
    pronunciation-calibrator.{h,cc}        tree ensembles and calibration maps
    pronunciation-target.{h,cc}            the target (expected sounds) and its JSON reader
    pronunciation-math.h                   log-add, summation orders, quantiles
    pronunciation-pitch.{h,cc}             pitch tracker and frame features
    pronunciation-prosody.{h,cc}           tone and stress models, tone factor, character score
    pronunciation-delivery.{h,cc}          delivery measures and pooled layer inputs
    pronunciation-sentence-head.{h,cc}     the English sequence head
    pronunciation-heads.{h,cc}             contrast and identity heads
    pronunciation-lang-identity.{h,cc}     German, Korean and Japanese identity rules
    pronunciation-length.{h,cc}            Japanese length channel, extra-sound counts
    wave-reader.{h,cc}
    pronunciada-score.cc                   command-line tool: WAV + target JSON -> result JSON
  pronunciada/c-api/c-api.{h,cc}
  wasm/                                    Emscripten build, a plain demo page and a self-test
  python-api-examples/                     ctypes example over the C API
  build-wasm-simd.sh
```

Names follow sherpa-onnx: PascalCase types and functions, snake_case variables, a trailing
underscore on members, header guards `PRONUNCIADA_CSRC_<NAME>_H_`. The namespace here is
`pronunciada`; in sherpa-onnx it becomes `sherpa_onnx` and the files move to `sherpa-onnx/csrc/`
unchanged. C++17, no dependency beyond ONNX Runtime and kaldi-native-fbank. Every loader takes a
memory buffer as well as a path (Android assets, WebAssembly).

## 4. Public C API

```c
typedef struct PronunciadaScorerConfig {
  const char *model;        /* model.q4.onnx (step 2: model.q4.scoring.onnx) */
  const char *bundle;       /* pronunciada-<lang>.bin */
  int32_t num_threads;      /* 0 = ONNX Runtime default */
  const char *provider;     /* "cpu" */
  int32_t debug;
} PronunciadaScorerConfig;

typedef struct PronunciadaSound {
  const char *ipa;          /* the expected sound */
  float prob;               /* at the strictness of the call */
  float prob_lenient, prob_strict;
  float start, end;         /* seconds */
  const char *heard;        /* what was heard instead, NULL when prob >= 0.5 */
  float contrast;           /* reserved: per-sound contrast score, -1 = not computed */
} PronunciadaSound;

typedef struct PronunciadaSyllable {
  const char *text;
  int32_t first_sound, num_sounds;
  float start, end;
  int32_t tone_expected, tone_heard;   /* Mandarin; 0 = none */
  float tone_prob, prob;               /* tone and per-character score; -1 = none */
} PronunciadaSyllable;

typedef struct PronunciadaWord {
  const char *text;
  float prob;               /* sounds x presence (x tone factor in step 2) */
  float sounds_prob, present_prob, tone_prob;
  int32_t omitted;
  float start, end;
  int32_t first_sound, num_sounds, first_syllable, num_syllables;
} PronunciadaWord;

typedef struct PronunciadaResult {
  const char *error;        /* "" on success */
  float prob;               /* sentence */
  float strictness;
  float completeness;
  int32_t num_words, num_syllables, num_sounds;
  const PronunciadaWord *words;
  const PronunciadaSyllable *syllables;
  const PronunciadaSound *sounds;
  const char *warnings;     /* newline-separated, "" when none */
  const char *json;         /* the same result as JSON */
} PronunciadaResult;

const PronunciadaScorer *PronunciadaCreateScorer(const PronunciadaScorerConfig *config);
/* the model and the bundle from memory: Android assets, WebAssembly */
const PronunciadaScorer *PronunciadaCreateScorerFromBuffers(const PronunciadaScorerConfig *config,
                                                            const void *model, uint64_t model_size,
                                                            const void *bundle, uint64_t bundle_size);
void PronunciadaDestroyScorer(const PronunciadaScorer *scorer);

/* samples: mono, 16 kHz, in [-1, 1]. target_json: the "pronunciada-target" version 1 object. */
const PronunciadaResult *PronunciadaScore(const PronunciadaScorer *scorer, const float *samples,
                                          int32_t n, int32_t sample_rate, const char *target_json,
                                          float strictness);
void PronunciadaDestroyResult(const PronunciadaResult *result);
```

The target goes in as JSON because that is how it is made and stored (`phones_for` on a server
when the lesson is built) and because one string crosses every language binding without struct
marshalling. Results are structs owned by the library; new fields are only ever added at the end,
and the caller never allocates them, so adding the contrast score later breaks nobody. One word
field is new compared with today's target: an optional `"uncertain": true` on a word whose
reference pronunciation is a guess (a number, an abbreviation, a word read by letter rules). The
Python scorer derives it from the text; the port takes it as data.

## 5. Language bundle: one flat file

C++ does not read `.npz`, zip or JSON model files. `scripts/export_cpp_bundle.py` writes one file
per language, `pronunciada-<lang>.bin`:

```
bytes 0-7    "PRNCBNDL"
uint32       format version (1)
uint32       number of entries
per entry    uint16 name length, name (UTF-8), uint8 type, uint8 ndim, uint32 dims[ndim],
             uint64 offset, uint64 byte length
data         little-endian arrays, each aligned to 8 bytes
```

Types: float32, float64, int32, int64, uint8, uint32, int16, and "text" (UTF-8 bytes; lists of
strings are joined with newlines). The reader maps the file or wraps a memory buffer and hands out
typed views without copying. Entries, by prefix:

- `meta/…` language, bundle version, package version, the 127 tokens, the logit bias, the
  uncertain-word shift;
- `adapter/…` kind, floor, scale, weights;
- `native/…` the native statistics, flattened to sorted key tables;
- `dist` the 127 x 127 sound-distance table;
- `model/<name>/…` one tree ensemble per head, the input column names, the calibration maps,
  for: the language's sound model, the universal sound model, word, word 0-10, sentence;
- `caps/…`, `omission/…` the small logistic formulas;
- step 2: `tone/…` (the tone ONNX file as bytes, its settings, the projection of the internal
  layers), `tone_word/…`, `char/…`, `contrast_word/…`;
- reserved: `contrast/…` for the per-sound contrast score.

A reader ignores entries it does not know, so a newer bundle works with an older library for the
parts the library has. English is 3.2 MB (0.9 MB compressed), Mandarin 2.3 MB before the tone
model is added (0.8 MB compressed); most of it is the tree thresholds, stored as 8-byte numbers so
that C++ and Python compare the same values.

## 6. Parity plan

Python is the specification. Two checks, both scripted (`scripts/cpp_parity.py`) and both reported
as a table in `results/cpp_parity_<lang>.md`:

1. **Arithmetic check.** Python writes its adapted frame probabilities for each clip; the C++ tool
   reads them instead of running the speech model. Every probability must then agree to 1e-9.
   This proves the two thousand lines of ported logic, with no noise from the model.
2. **End-to-end check.** The C++ tool starts from the WAV file. Every sentence, word and sound
   probability must be within 1e-4 of Python. This is the gate in the task: at least 50 English
   practice clips (FLEURS train), then the same for Mandarin.

The Python side of the comparison is the released scorer with the evidence the port does not have
switched off through switches the package already has (`prosody=False, delivery=False`, and for
English the older sentence trees), and nothing in the Python scoring code is changed. The report
also says, per output, how far that configuration is from the default product, so nobody reads
"parity" as more than it is.

Known risk: the calibrators are decision trees, so a difference of one part in a million in the
speech model's output (another order of sums, another CPU) can in rare cases flip a branch
and move one probability by more than 1e-4. The arithmetic check separates that from a porting
mistake. If it happens the report shows the clip and the size.

### Results (29 November 2026, package 1.1.5, 60 FLEURS train clips per language)

| check | English | Mandarin, sounds only | Mandarin with tones |
|---|---|---|---|
| arithmetic (Python's frame probabilities in) | identical | largest difference 2.4e-8 | |
| end to end from the WAV file | 3.3e-7 | 6.6e-5 | 6.6e-5 against Python with the tracker's correlation summed directly |
| verdict | pass | pass | pass on that reference; 51 of 60 clips against the unchanged Python |

Reports: `results/cpp_parity_en.md`, `results/cpp_parity_zh_posteriors.md`, `results/cpp_parity_zh.md`.

The Mandarin tone result needs one sentence of explanation, and it is a finding about the Python
package, not about the port. In digital silence the Python pitch tracker's output is decided by
rounding noise of NumPy's FFT: on 4 of the 60 clips its own tone probabilities move by more than
1e-4 (by up to 0.30) when the recording is made one part in a million louder. The C++ tracker
computes the same quantity without that noise. Against a Python reference that does the same, all
60 clips agree to 1.1e-6 in the tone numbers; against the unchanged Python, 51 do, and the nine
others are the clips where the noise mattered.

### Step 1 of the second round: stress, delivery and the 0-10 scores (29 November, afternoon)

The C++ core now also has word stress (the stress model, the word-level stress channel and the
reliability rule that reads the audio check's signal-to-noise estimate), the delivery measures, the
0-2 sound score (per-sound layer inputs, native prototypes, the rank head), the 0-10 word score, the
product's sentence trees, the English sequence head, nativeness and the Mandarin sentence
recalibration. `--prosody 0` and `--delivery 0` switch them off.

| | against | every output within 1e-4 | largest difference |
|---|---|---|---|
| English, 60 clips | the default product, nothing switched off | 59 of 60 clips; all 60 against Python with the pitch tracker's correlation summed directly | 1.3e-6 on that reference |
| Mandarin, 60 clips | the default product with the round-17 contrast heads and the identity factor off | 51 of 60; all 60 on that reference | 6.6e-5 on that reference |

Reports (rewritten by every later run): `results/cpp_parity_en.md`, `results/cpp_parity_zh.md`. English is now the whole
product: every sound, word and sentence probability and every human-scale score. What Mandarin
still lacks is the two channels that read internal layers per sound (contrast heads, identity).

## 7. How the code maps onto sherpa-onnx's layout

| here | in sherpa-onnx's tree | notes |
|---|---|---|
| `cpp/pronunciada/csrc/pronunciation-*.{h,cc}` | `sherpa-onnx/csrc/` | same naming, namespace `pronunciada` in place of `sherpa_onnx` |
| `PronunciationScorerConfig` with `Validate()` / `ToString()` | the `Offline*Config` structs | model path, threads, provider, debug as there |
| `pronunciation-acoustic-model.cc` | `offline-zipformer-ctc-model.cc` | the same ZIPA model loads there as an offline Zipformer CTC model; the scorer also reads internal layers declared as extra outputs |
| `pronunciada-score.cc` | `sherpa-onnx/csrc/sherpa-onnx-offline-*.cc` tools | one WAV and one target in, JSON out |
| `cpp/pronunciada/c-api/c-api.{h,cc}` | `sherpa-onnx/c-api/c-api.{h,cc}` | opaque handles, result as JSON text plus a few numbers |
| `cpp/wasm/` | `wasm/` | Emscripten build, a page and a self-test |
| `cpp/python-api-examples/` | `python-api-examples/` | ctypes over the C API |
| `cpp/cmake/onnxruntime.cmake`, `kaldi-native-fbank.cmake` | `cmake/` | the same pinned versions (ONNX Runtime 1.28.2) |

What does not exist there: the language bundle (one flat file per language with the calibration
models, `scripts/export_cpp_bundle.py`), the target format (the expected sounds, made off the
device by `pronunciada.core.phones_for`), and the pitch tracker.

One detail of the model's metadata matters for any runtime that reads it: the exported ZIPA model
declares `subsampling_factor=2` (one output frame per 20 ms). A runtime that assumes 4 for every
Zipformer CTC model reports its timestamps at twice the true time; the port uses 2, fixed for
this model.

## 8. Browser and phone: where they stand

**Browser.** `cpp/build-wasm-simd.sh` builds the WebAssembly module (Emscripten 4.0.23 and the
static WebAssembly build of ONNX Runtime 1.28.2 that sherpa-onnx pins). The 52 MB model runs in it
unchanged and gives the native numbers (`results/cpp_wasm_check.md`). `scripts/make_cpp_demo.py`
assembles a local page for all ten languages (`cpp/wasm/index.html`, `app.js`): pick a language,
read one of three sentences whose expected sounds were computed beforehand, record with the
microphone, see the sentence, word and sound probabilities; "Measure this device" scores the
language's sample recording five times and shows the median time per sentence, the browser and the
device memory the browser reports.

**Download.** The page fetches the model and the language files itself instead of packing them
into the module, so that:

- the model (52.3 MB; it does not compress, about 49 MB with gzip) is downloaded once for all ten
  languages and kept in the browser's Cache Storage; the first visit asks before downloading it;
- a language file (3 to 9 MB) is downloaded the first time its language is chosen, and kept;
- the code (13.1 MB, 3.5 MB with gzip) is cached by the browser like any file.

A first visit therefore costs about 56 to 70 MB depending on whether the server compresses the
`.wasm` file, and a later visit nothing. Two ways to make it smaller, neither done: store the
language files' large network weights (the identity heads, 4.3 MB each) in 16 bits, which changes
their outputs and would need the accuracy gate; and give the page a smaller model variant, which
is a product decision.

**Threads (29 November, night).** There are now two ways the page runs the speech model, from the
same source and the same compiled module:

- *single-thread*: the module runs the model with the static ONNX Runtime 1.28.2 inside it, as
  before. Works on any host and in any browser with WebAssembly.
- *threaded*: the module only prepares the model's input and finishes the scoring
  (`PronunciationScorer::Prepare` and `Finish`; `--external-model 1` in the command-line tool runs
  the same path natively and gives identical results); the model itself runs in onnxruntime-web
  1.31.1 (`ort-wasm-simd-threaded.wasm`, MIT, from npm), which uses several threads. A threaded
  build of the static library is not available (sherpa-onnx publishes only 1.17.1 with threads, too
  old for the 4-bit model) and ONNX Runtime's source repository could not be reached from this
  machine, so the threaded runtime comes from Microsoft's own browser package. The small models
  (tone, stress, the English sequence head) still run inside the module, on one thread.

The page uses the threaded way only when `self.crossOriginIsolated` is true and onnxruntime-web
loads and opens the model; otherwise, or on any error there, it uses the single-thread way and says
nothing. `scripts/serve_cpp_demo.py` serves the page with the two headers that make it isolated
(`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`);
`--no-isolation` serves it without them to check the fallback. Measurements:
`results/cpp_wasm_threads.md`.

**Hosting with threads: what each option needs.** Not decided here.

- *GitHub Pages* cannot send headers. The workaround is a service worker that re-serves the site's
  own responses with the two headers (the "coi-serviceworker" approach, a ~3 KB MIT script). Costs:
  the first visit is not isolated, so it runs single-threaded or reloads itself once after the
  worker is installed; service workers are off in some private windows (Firefox), where the page
  stays single-threaded; a page opened from `file://` gets no worker.
- *Cloudflare Pages* (or Netlify) sends the headers from a `_headers` file: `/*` with
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.
  Isolated from the first visit, no worker, no reload. Needs a Cloudflare account and moving the
  site (or only the demo page) there.

What breaks under `require-corp`, either way:

- Anything loaded from another site without CORS: an image, script or iframe from another origin
  is blocked unless that site sends `Cross-Origin-Resource-Policy: cross-origin`. A YouTube or
  other video embed in an iframe on the same page is blocked; the video would sit on a page
  without the headers.
- Model downloads from Hugging Face keep working when the page fetches them with `fetch()` (a
  CORS request): Hugging Face sends `Access-Control-Allow-Origin` on the redirect and on its CDN
  (checked from the isolated page: a CORS fetch succeeded, a no-CORS one was blocked). They break
  if loaded any other way (a `<script>` or a no-CORS fetch).
- Google Fonts loaded in Chromium here under the headers; Safari was not checked. Self-hosting the
  two fonts removes the question.
- `Cross-Origin-Opener-Policy: same-origin` cuts the link to windows the page opens or was opened
  from (sign-in popups, `window.opener`). The page uses none.

Extra download for the threaded way: onnxruntime-web's threaded runtime, 14.8 MB (3.8 MB with
gzip, 2.4 MB with brotli), plus 78 KB of JavaScript, on top of the module (13.1 MB, 3.6 MB with
gzip), the model and the language file. The page loads it only when it will use it.

**Hosting decided (29 November, night): Cloudflare for the page** (static assets); the text server
goes on AWS Lambda. The page's
folder carries a `_headers` file (`cpp/wasm/_headers`) that sends the two isolation headers on every
path, so the threaded build works from the first visit; the GitHub Pages service-worker workaround
is not needed and was not written. The single-thread fallback and the `crossOriginIsolated` check
stay. Static assets there are limited to 25 MiB per file: every page file is under it (the largest
are onnxruntime-web's runtime, 14.9 MB, and the module, 13.1 MB) except the 52.3 MB model, which is
fetched from `MODEL_URL` (one constant at the top of `app.js`) with a CORS request and no
credentials, so it can sit on another site. `scripts/make_cpp_demo.py` also writes the WebAssembly
check (`tests/`, 185 MB) into the folder; it is not part of the page and must not be uploaded.

**Typed sentences.** Besides the three ready-made sentences per language, which need no server,
the page can take a sentence the visitor types (at most 200 characters). Only the text goes to a
small server (`TARGETS_URL` at the top of `app.js`; empty = no typing box); it returns the target
(`pronunciada.core.phones_for` with the two word marks the device reads), and the recording is
scored on the device as before. The server is `scripts/text_targets_server.py` (standard library
and pronunciada; `GET /health`, `POST /v1/targets`; origins allowed by
`PRONUNCIADA_ALLOWED_ORIGINS`, or none at all with `PRONUNCIADA_CORS_BY_PROXY=1` when a Lambda
function URL does CORS; the text is never logged). `cpp/wasm/text-server/Dockerfile` makes it a
Lambda container image: python:3.12-slim, linux/amd64, `pronunciada[zh,ja]==1.1.6` from PyPI with
Sudachi removed, and the AWS Lambda Web Adapter 1.1.0 as an extension, so the same server runs
unchanged in Lambda and locally (readiness check on `/health`). Run-time writes go to `/tmp`
(jieba's dictionary cache; HOME and caches point there); the Japanese dictionary ships inside the
package. Started locally, the process answers `/health` 0.8 to 0.9 s after launch, with the
Japanese and Chinese front-ends already loaded. Not built yet. Check: `results/cpp_typed_check.md`.

The page shows the sound probabilities and times only; the exact sound heard and coaching hints
are not shown; of the sound-level feedback, only the two-sound check is meant for the page.

**Phone.** The phone numbers come first from the page itself: open it on the phone and press
"Measure this device". A native measurement follows `docs/CPP_PHONE_MEASUREMENT.md`.

## 9. Building

On a machine with CMake and a working C++ compiler, `cmake -S cpp -B build` and
`cmake --build build` are enough. Two problems met on one macOS machine, neither a property of the
code:

- Homebrew refuses to install packages until the Xcode licence is accepted; CMake can come from
  its official release instead, and ONNX Runtime from the release sherpa-onnx pins (same checksum
  as in their CMake file).
- When the command-line tools' C++ headers are shadowed by an incomplete folder, pass
  `-DCMAKE_CXX_FLAGS="-nostdinc++ -isystem <SDK>/usr/include/c++/v1"` and set
  `DEVELOPER_DIR=/Library/Developer/CommandLineTools`.
