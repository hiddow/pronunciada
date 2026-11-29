// pronunciada/csrc/pronunciation-scorer-impl.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_IMPL_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_IMPL_H_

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
#include "pronunciada/csrc/pronunciation-scorer.h"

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

  // samples / acoustic: the audio and the model's extra outputs when they are
  // available (the pitch-based evidence needs them); nullptr otherwise.
  PronunciationResult ScorePosteriors(const float *lp, int32_t num_frames,
                                      double duration_s, const Target &target,
                                      float strictness,
                                      const AcousticOutput *acoustic,
                                      const float *samples, int32_t n) const;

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

  PronunciationScorerConfig config_;
  std::unique_ptr<Bundle> bundle_;
  std::unique_ptr<AcousticModel> model_;
  std::string lang_;
  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int32_t> token_id_;
  EdgePadOptions pad_;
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
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_SCORER_IMPL_H_
