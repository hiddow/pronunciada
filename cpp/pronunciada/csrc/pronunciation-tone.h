// pronunciada/csrc/pronunciation-tone.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_TONE_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_TONE_H_

#include <memory>
#include <string>
#include <vector>

#include "pronunciada/csrc/pronunciation-acoustic-model.h"
#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

struct SyllableTone {
  bool scored = false;
  float probs[5] = {0, 0, 0, 0, 0};  // tones 1-5
  int32_t heard = 0;                 // 1-5
  // calibrated probability that the expected tone, or one of the tones
  // accepted in its place, was produced
  double prob = 0.0;
};

// Mandarin tones (pronunciada/prosody/__init__.py, ProsodyScorer for "zh"):
// a small sequence model over all syllables of the utterance. Its inputs per
// 10 ms frame are the pitch features, their local register, a low-frequency
// log-mel patch and, per syllable, a projection of two internal layers of
// the speech model.
class ToneScorer {
 public:
  // nullptr without an error when the bundle has no tone model.
  static std::unique_ptr<ToneScorer> Create(const Bundle &bundle,
                                            int32_t num_threads,
                                            std::string *error);
  ~ToneScorer();

  // Outputs of the speech model the tone model reads (may be empty).
  const std::vector<std::string> &LayerOutputs() const;

  // One entry per syllable. acoustic: the speech model's output with the
  // layers of LayerOutputs(); without them the tone model runs on pitch and
  // log-mel alone, as it was trained to when they are missing.
  std::vector<SyllableTone> Score(const float *samples, int32_t n,
                                  const Target &target, const Evidence &ev,
                                  const AcousticOutput *acoustic) const;

 private:
  ToneScorer();
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_TONE_H_
