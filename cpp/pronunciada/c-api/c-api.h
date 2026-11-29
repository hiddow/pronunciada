// pronunciada/c-api/c-api.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_C_API_C_API_H_
#define PRONUNCIADA_C_API_C_API_H_

// C API of the pronunciation scorer.
//
//   PronunciadaScorerConfig config;
//   memset(&config, 0, sizeof(config));
//   config.model = "model.q4.onnx";
//   config.bundle = "pronunciada-en.bin";
//   const PronunciadaScorer *scorer = PronunciadaCreateScorer(&config);
//   const PronunciadaResult *r =
//       PronunciadaScore(scorer, samples, n, 16000, target_json, 0.5f);
//   if (r && !r->error[0]) { ... r->prob, r->words[i].prob, r->sounds[j].prob ... }
//   PronunciadaDestroyResult(r);
//   PronunciadaDestroyScorer(scorer);
//
// Every struct returned by the library is owned by the library and freed
// with the matching Destroy function. New fields are only ever added at the
// end of a result struct, and callers never allocate one, so a program built
// against an older header keeps working.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(PRONUNCIADA_BUILD_SHARED_LIBS)
#define PRONUNCIADA_API __declspec(dllexport)
#else
#define PRONUNCIADA_API
#endif
#else
#define PRONUNCIADA_API __attribute__((visibility("default")))
#endif

typedef struct PronunciadaScorerConfig {
  /// The speech model, model.q4.onnx. A language that scores tones needs
  /// model.q4.scoring.onnx.
  const char *model;
  /// The language bundle, pronunciada-<lang>.bin.
  const char *bundle;
  /// Threads of the speech model; 0 = ONNX Runtime's default.
  int32_t num_threads;
  /// "cpu" (NULL or "" means "cpu").
  const char *provider;
  /// 1 to print what is loaded.
  int32_t debug;
} PronunciadaScorerConfig;

typedef struct PronunciadaSound {
  /// The expected sound (IPA).
  const char *ipa;
  /// Probability that the sound was right, at the strictness of the call.
  float prob;
  float prob_lenient;
  float prob_strict;
  /// Seconds.
  float start;
  float end;
  /// What was heard instead: NULL when prob >= 0.5; "" means nothing was
  /// heard (the sound is missing).
  const char *heard;
  /// Reserved for the per-sound contrast score; -1 = not computed.
  float contrast;
} PronunciadaSound;

typedef struct PronunciadaSyllable {
  const char *text;
  int32_t first_sound;
  int32_t num_sounds;
  float start;
  float end;
  /// Mandarin: the expected and the heard tone, 1-5; 0 = none.
  int32_t tone_expected;
  int32_t tone_heard;
  /// Probability that the tone was right; -1 = not scored.
  float tone_prob;
  /// Mandarin: the per-character score; -1 = none.
  float prob;
  /// The expected stress: 1 primary, 2 secondary, 0 none; -1 = unset.
  int32_t stress_expected;
  /// On the syllable with primary stress of a word with two or more
  /// syllables: probability that the stress is there; -1 = not scored.
  float stress_prob;
} PronunciadaSyllable;

typedef struct PronunciadaWord {
  const char *text;
  /// sounds_prob x present_prob x the tone or stress factor, where the
  /// language has one.
  float prob;
  float sounds_prob;
  /// Probability that the word was said at all.
  float present_prob;
  /// The word's tone factor; -1 = none.
  float tone_prob;
  int32_t omitted;
  float start;
  float end;
  int32_t first_sound;
  int32_t num_sounds;
  int32_t first_syllable;
  int32_t num_syllables;
  /// Probability that the word's stress is right; -1 = none.
  float stress_prob;
} PronunciadaWord;

typedef struct PronunciadaResult {
  /// "" on success; otherwise why the target could not be scored, and the
  /// other fields are unset.
  const char *error;
  /// Sentence probability.
  float prob;
  float strictness;
  /// Share of the words that were said.
  float completeness;
  int32_t num_words;
  int32_t num_syllables;
  int32_t num_sounds;
  const PronunciadaWord *words;
  const PronunciadaSyllable *syllables;
  const PronunciadaSound *sounds;
  /// Newline-separated; "" when there is none.
  const char *warnings;
  /// The same result as a JSON object.
  const char *json;
} PronunciadaResult;

typedef struct PronunciadaScorer PronunciadaScorer;

/// Returns NULL when the configuration is not valid or a file cannot be
/// loaded (the reason is printed to standard error).
PRONUNCIADA_API const PronunciadaScorer *PronunciadaCreateScorer(
    const PronunciadaScorerConfig *config);

/// The model and the bundle from memory (Android assets, WebAssembly).
/// config->model and config->bundle are ignored.
PRONUNCIADA_API const PronunciadaScorer *PronunciadaCreateScorerFromBuffers(
    const PronunciadaScorerConfig *config, const void *model,
    uint64_t model_size, const void *bundle, uint64_t bundle_size);

PRONUNCIADA_API void PronunciadaDestroyScorer(const PronunciadaScorer *scorer);

/// The language of the bundle, for example "en". Owned by the scorer.
PRONUNCIADA_API const char *PronunciadaScorerLanguage(
    const PronunciadaScorer *scorer);

/// Scores a recording against its expected sounds.
///
/// @param samples      mono samples in [-1, 1]
/// @param n            number of samples
/// @param sample_rate  must be 16000
/// @param target_json  the "pronunciada-target" version 1 JSON object
/// @param strictness   0 lenient .. 1 strict; 0.5 is the default operating point
/// @return the result; free it with PronunciadaDestroyResult()
PRONUNCIADA_API const PronunciadaResult *PronunciadaScore(
    const PronunciadaScorer *scorer, const float *samples, int32_t n,
    int32_t sample_rate, const char *target_json, float strictness);

PRONUNCIADA_API void PronunciadaDestroyResult(const PronunciadaResult *result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // PRONUNCIADA_C_API_C_API_H_
