// pronunciada/csrc/pronunciation-scorer.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_H_

#include <memory>
#include <string>
#include <vector>

#include "pronunciada/csrc/pronunciation-acoustic-model.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

struct PronunciationScorerConfig {
  /// The speech model: model.q4.onnx (ZIPA small, Zipformer CTC). A language
  /// that scores tones needs model.q4.scoring.onnx, the same weights with
  /// two internal layers declared as outputs.
  std::string model;

  /// The language bundle written by scripts/export_cpp_bundle.py.
  std::string bundle;

  /// Threads of the speech model; 0 = ONNX Runtime's default.
  int32_t num_threads = 0;

  std::string provider = "cpu";

  /// Score tones (Mandarin) and word stress when the bundle has a model for
  /// them. false gives the sound-based scores alone and skips the pitch
  /// tracker.
  bool prosody = true;

  /// Compute the human-scale scores that read the delivery of the sentence
  /// and the speech model's internal layers (0-10 sentence and word scores,
  /// 0-2 sound scores, nativeness). false skips them: probabilities only.
  bool delivery = true;

  /// The caller runs the speech model itself (Prepare, then Finish), for
  /// example the browser page with a threaded ONNX Runtime. The scoring copy
  /// of the model, with every internal layer, is then assumed.
  bool external_model = false;

  bool debug = false;

  bool Validate() const;
  std::string ToString() const;
};

struct SoundScore {
  std::string ipa;  // the expected sound
  double prob = 0.0;  // at the strictness of the call
  double prob_lenient = 0.0;
  double prob_strict = 0.0;
  double start = 0.0;  // seconds
  double end = 0.0;
  /// What was heard instead; only set when prob < 0.5 (has_heard). An empty
  /// string then means nothing was heard (the sound is missing).
  bool has_heard = false;
  std::string heard;
  /// Reserved for the per-sound contrast score; -1 = not computed.
  double contrast = -1.0;
  /// The sound on the experts' 0-2 scale (2 = right, 0 = wrong or missing).
  double score = -1.0;
  /// Japanese length channel: "long" / "short" when the sound's length is
  /// judged, and the probability that it matches the text (-1 = not judged).
  std::string length_expected;
  double length_prob = -1.0;
  // evidence behind the score (natural-log likelihood ratios)
  double llr_sub = 0.0;
  double llr_del = 0.0;
};

struct SyllableScore {
  std::string text;
  int32_t first_sound = 0;
  int32_t num_sounds = 0;
  double start = 0.0;
  double end = 0.0;
  int32_t tone_expected = 0;  // 0 = none
  int32_t tone_heard = 0;
  double tone_prob = -1.0;    // -1 = not scored
  double prob = -1.0;         // per-character score (Mandarin); -1 = none
  int32_t stress_expected = -1;  // 1 primary, 2 secondary, 0 none; -1 = unset
  /// On the syllable with primary stress of a word with two or more
  /// syllables: probability that the stress is there; -1 = not scored.
  double stress_prob = -1.0;
};

struct WordScore {
  std::string text;
  /// sounds_prob x present_prob x the tone or stress factor, where the
  /// language has one
  double prob = 0.0;
  double sounds_prob = 0.0;
  double present_prob = 0.0;  // P(the word was said at all)
  double tone_prob = -1.0;    // -1 = no tone factor
  double stress_prob = -1.0;  // P(the word's stress is right); -1 = none
  double score = -1.0;        // the word on a 0-10 scale; -1 = not computed
  double length_prob = -1.0;  // the word's length factor; -1 = none
  bool omitted = false;
  double start = 0.0;
  double end = 0.0;
  int32_t first_sound = 0;
  int32_t num_sounds = 0;
  int32_t first_syllable = 0;
  int32_t num_syllables = 0;
};

struct PronunciationResult {
  /// Empty on success. Otherwise why the target could not be scored; the
  /// other fields are then unset.
  std::string error;

  double prob = 0.0;  // sentence
  double strictness = 0.5;
  double completeness = 0.0;  // share of words that were said
  /// The sentence on the experts' scales, each 0-1 (the 0-10 score / 10):
  /// accuracy, fluency, prosodic, total. -1 = not computed.
  double accuracy = -1.0;
  double fluency = -1.0;
  double prosodic = -1.0;
  double total = -1.0;
  /// Probability that the speaker sounds native; -1 = not computed.
  double nativeness = -1.0;
  std::vector<WordScore> words;
  std::vector<SyllableScore> syllables;
  std::vector<SoundScore> sounds;
  std::vector<std::string> warnings;
  /// Milliseconds per stage of the last call: fbank + model, adapter,
  /// alignment, features + calibrators.
  double ms_model = 0.0, ms_adapter = 0.0, ms_align = 0.0, ms_score = 0.0;

  std::string ToJson() const;
};

class PronunciationScorer {
 public:
  /// Returns nullptr (and logs why) when the configuration is not valid or a
  /// file cannot be loaded.
  static std::unique_ptr<PronunciationScorer> Create(
      const PronunciationScorerConfig &config);

  /// The model and the bundle from memory (Android assets, WebAssembly).
  static std::unique_ptr<PronunciationScorer> Create(
      const void *model, size_t model_size, const void *bundle,
      size_t bundle_size, const PronunciationScorerConfig &config);

  ~PronunciationScorer();

  const std::string &Language() const;

  /// samples: mono, 16 kHz, in [-1, 1] (values outside are clipped).
  /// strictness: 0 lenient .. 1 strict.
  PronunciationResult Score(const float *samples, int32_t n,
                            int32_t sample_rate, const Target &target,
                            float strictness = 0.5f) const;

  /// The same from the target's JSON text.
  PronunciationResult Score(const float *samples, int32_t n,
                            int32_t sample_rate, const std::string &target_json,
                            float strictness = 0.5f) const;

  /// Scoring with a speech model run by the caller, in two steps. Prepare
  /// returns the runs the model needs (features, and the frames of each run
  /// that belong to the clip) and the internal layers to return besides
  /// log_probs; the caller runs the model on each and passes its outputs, in
  /// the same order, to Finish. Score() is these two steps with the
  /// scorer's own model.
  struct Prepared {
    std::vector<float> samples;  // the clip, clipped to [-1, 1]
    ModelPlan plan;
    std::vector<std::string> outputs;
    std::string error;
  };
  Prepared Prepare(const float *samples, int32_t n, int32_t sample_rate,
                   const Target &target) const;
  PronunciationResult Finish(const Prepared &prepared,
                             const std::vector<ModelOutput> &outputs,
                             const Target &target, float strictness = 0.5f) const;

  /// Scores ready frame log-posteriors (already adapted): [num_frames, 127]
  /// row-major. For tests and the parity check; no speech model is run.
  PronunciationResult ScorePosteriors(const float *log_probs,
                                      int32_t num_frames, double duration_s,
                                      const Target &target,
                                      float strictness = 0.5f) const;

 private:
  PronunciationScorer();
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_H_
