// pronunciada/csrc/pronunciation-scorer-impl.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_IMPL_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_IMPL_H_

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pronunciada/csrc/pronunciation-acoustic-model.h"
#include "pronunciada/csrc/pronunciation-adapter.h"
#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-calibrator.h"
#include "pronunciada/csrc/pronunciation-features.h"
#include "pronunciada/csrc/pronunciation-heads.h"
#include "pronunciada/csrc/pronunciation-lang-identity.h"
#include "pronunciada/csrc/pronunciation-length.h"
#include "pronunciada/csrc/pronunciation-scorer.h"
#include "pronunciada/csrc/pronunciation-prosody.h"
#include "pronunciada/csrc/pronunciation-sentence-head.h"

namespace pronunciada {

// The pipeline behind PronunciationScorer: speech model -> adapter ->
// alignment evidence -> feature tables -> calibrators -> result. It mirrors
// Scorer._calibrate and Scorer._assemble of pronunciada/scorer.py for the
// evidence that is computed from the frame posteriors alone.
class PronunciationScorer::Impl {
 public:
  static std::unique_ptr<Impl> Create(const PronunciationScorerConfig &config,
                                      const void *model, size_t model_size,
                                      const void *bundle, size_t bundle_size);

  const std::string &Language() const { return lang_; }

  PronunciationResult Score(const float *samples, int32_t n,
                            int32_t sample_rate, const Target &target,
                            float strictness) const;

  Prepared Prepare(const float *samples, int32_t n, int32_t sample_rate,
                   const Target &target) const;
  PronunciationResult Finish(const Prepared &prepared,
                             const std::vector<ModelOutput> &outputs,
                             const Target &target, float strictness) const;

  // samples / acoustic: the audio and the model's extra outputs when they are
  // available (the pitch-based evidence needs them); nullptr otherwise.
  PronunciationResult ScorePosteriors(const float *lp, int32_t num_frames,
                                      double duration_s, const Target &target,
                                      float strictness,
                                      const AcousticOutput *acoustic,
                                      const float *samples, int32_t n,
                                      bool second = false) const;

 private:
  // A cap on the shown log-odds of one confusable class of sounds
  // (pronunciada/calibrate.py apply_contrast_caps).
  struct ContrastCap {
    std::unordered_set<std::string> members;
    // expected sound (or "*") -> competing tokens that make the cap fire
    std::unordered_map<std::string, std::unordered_set<std::string>> gate;
    std::vector<double> coef;
    double b = 0.0;
    double offset = 0.0;
  };

  bool Load(const PronunciationScorerConfig &config);
  bool CheckTarget(const Target &target, std::string *error) const;
  std::vector<double> CapLogits(const Table &tab) const;
  double PresentProb(const std::vector<double> &llr_del, int32_t a,
                     int32_t b) const;
  // false when no sound of the word is judged by a contrast cap
  bool ContrastWordFactor(const std::vector<double> &cap, int32_t a, int32_t b,
                          double s, double *factor) const;
  // P(the word's tones or its stress are right) from its scored syllables
  double ProsodyWordFactor(const std::vector<double> &probs, double s) const;
  // The stress factor of the word probability, weighted by how reliable the
  // pitch and energy evidence is for this word
  double StressReliabilityFactor(const std::vector<double> &probs,
                                 const std::vector<double> &reliability,
                                 double s) const;
  void CharScores(const Target &target, const Evidence &ev, const Table &tab,
                  const std::vector<double> &s_zl,
                  const std::vector<double> &s_zs,
                  const std::vector<double> &wzl,
                  const std::vector<double> &wzs,
                  const std::vector<double> &cap,
                  const std::vector<SyllableProsody> &tones,
                  PronunciationResult *r) const;

  PronunciationScorerConfig config_;
  std::unique_ptr<Bundle> bundle_;
  std::unique_ptr<AcousticModel> model_;
  std::string lang_;
  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int32_t> token_id_;
  EdgePadOptions pad_;
  CarrierOptions carriers_;
  Adapter adapter_;
  bool has_adapter_ = false;
  PhoneClasses classes_;
  NativeStats native_;
  bool has_native_ = false;
  std::vector<float> dist_;
  LevelModel universal_, sound_, word_, word_reg_, sentence_;
  bool has_sound_ = false;  // the language's own sound model
  double universal_bias_ = 0.0;
  double sound_bias_ = 0.0;
  std::vector<std::string> cap_features_;
  std::vector<ContrastCap> caps_;
  std::vector<double> omission_coef_;
  double omission_clip_ = 20.0;
  double uncertain_shift_ = 0.0;
  bool has_uncertain_shift_ = false;

  // tones (Mandarin) and word stress
  std::unique_ptr<ProsodyScorer> prosody_;
  std::vector<std::string> layers_;      // model outputs asked for besides the posteriors
  std::vector<double> pitch_taps_;       // 16 -> 8 kHz low-pass of the pitch tracker
  int32_t pitch_skip_ = 0;
  std::vector<double> prosody_word_coef_;  // empty: no word-level factor
  double prosody_word_c_len_ = 0.0;
  double prosody_word_c_str_ = 0.0;
  // per-sound channels on the internal layers
  ContrastHeads heads_;
  SoundIdentity identity_;
  bool has_identity_ = false;
  LangIdentity lang_id_;  // German, Korean, Japanese
  bool has_lang_id_ = false;
  bool insertion_ = false;  // the aligner computes the extra-sound evidence
  bool word_alternatives_ = false;  // re-score weak words against their other readings
  LengthChannel length_;    // Japanese
  bool has_length_ = false;
  // Japanese word step (pronunciada/word_step.py); empty: none
  std::map<std::string, double> step_;
  std::unordered_map<std::string, double> step_offsets_;
  double step_offset_global_ = 0.0;
  // German word recalibration
  std::vector<std::string> wl_features_;
  std::vector<double> wl_coef_;
  double wl_b0_ = 0.0, wl_clip_ = 12.0, wl_oov_shift_ = 0.0;

  // human-scale scores (config.delivery)
  struct Projection {
    std::vector<std::string> layers;  // "enc1", or "enc1.std" for half of it
    std::vector<std::string> names;
    std::vector<double> mu, sd, w, b;  // w: [inputs][outputs]
    bool Empty() const { return names.empty(); }
  };
  static Projection LoadProjection(const Bundle &b, const std::string &prefix);
  bool delivery_ = false;
  std::map<std::string, std::string> layer_output_;  // enc0 -> graph output name
  LevelModel word_score_;
  bool has_word_score_ = false;
  Projection word_score_proj_;
  LevelModel sound_score_, sound_rank_;
  bool has_sound_score_ = false, has_sound_rank_ = false;
  double sound_score_blend_ = 0.0, sound_rank_weight_ = 0.0;
  std::vector<float> ctx_mu_, ctx_sd_, ctx_w_, ctx_b_;   // neighbour projections
  std::vector<float> proto_mu_, proto_sd_, proto_p_;     // native prototypes
  std::unordered_map<std::string, int32_t> proto_index_;
  bool sentence_reads_delivery_ = false;
  Projection sentence_proj_;
  std::unique_ptr<SentenceHead> seq_;
  double seq_weight_ = 0.0, seq_sound_weight_ = 0.0, seq_word_weight_ = 0.0;
  std::vector<std::string> nat_layers_;
  std::vector<double> nat_mu_, nat_sd_, nat_w_, nat_ref_, nat_calib_, nat_penalty_;
  double nat_b_ = 0.0;
  std::map<std::string, std::vector<double>> recal_;  // score -> ridge coefficients

  // stress reliability rule (empty coef: none)
  std::vector<double> rel_mu_, rel_sd_, rel_median_, rel_coef_;
  double rel_b0_ = 0.0;
  double rel_shift_ = 0.0;
  std::vector<double> contrast_knee_;     // empty: no word-level contrast factor
  double contrast_width_ = 1.0;
  double contrast_floor_ = 1.0;
  LevelModel char_;                       // per-character score
  bool has_char_ = false;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_IMPL_H_
