// pronunciada/csrc/pronunciation-prosody.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_PROSODY_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_PROSODY_H_

#include <memory>
#include <string>
#include <vector>

#include "pronunciada/csrc/pronunciation-acoustic-model.h"
#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-pitch.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

struct SyllableProsody {
  // tone (Mandarin)
  bool tone_scored = false;
  float tone_probs[5] = {0, 0, 0, 0, 0};  // tones 1-5
  int32_t tone_heard = 0;                 // 1-5
  // calibrated probability that the expected tone, or one of the tones
  // accepted in its place, was produced
  double tone_prob = 0.0;
  // word stress: set on the syllable with primary stress of every word with
  // two or more syllables; calibrated probability that the stress is there
  bool stress_scored = false;
  double stress_prob = 0.0;
};

// Tones and word stress (pronunciada/prosody/__init__.py, ProsodyScorer).
//
// Mandarin tones: a small sequence model over all syllables of the utterance.
// Word stress (English, German, Spanish, Italian, Portuguese, Russian): a
// model that compares the syllables of one word. Both read, per 10 ms frame,
// the pitch features, their local register, a low-frequency log-mel patch
// and, per syllable, a projection of two internal layers of the speech model.
class ProsodyScorer {
 public:
  // nullptr without an error when the bundle has no prosody model.
  static std::unique_ptr<ProsodyScorer> Create(const Bundle &bundle,
                                               int32_t num_threads,
                                               std::string *error);
  ~ProsodyScorer();

  bool IsTone() const;

  // Outputs of the speech model the prosody model reads (may be empty).
  const std::vector<std::string> &LayerOutputs() const;

  // One entry per syllable. track: the pitch track of the recording.
  // acoustic: the speech model's output with the layers of LayerOutputs();
  // without them the model runs on pitch and log-mel alone, as it was
  // trained to when they are missing.
  std::vector<SyllableProsody> Score(const PitchTrack &track,
                                     const float *samples, int32_t n,
                                     const Target &target, const Evidence &ev,
                                     const AcousticOutput *acoustic) const;

 private:
  ProsodyScorer();
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_PROSODY_H_
