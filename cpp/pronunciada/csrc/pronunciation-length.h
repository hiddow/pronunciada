// pronunciada/csrc/pronunciation-length.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_LENGTH_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_LENGTH_H_

#include <string>
#include <unordered_map>
#include <vector>

#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-heads.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// The Japanese length channel (pronunciada/length.py with the round-19
// model and inputs of pronunciada/length_r19.py): is each long or short
// sound held for the right time? It reads timing from the alignment's onsets,
// the energy and spectrum of the 10 ms log-mel frames, the speech model's
// own length mark and a long / short counterfactual of the frame
// posteriors; boosted depth-3 trees give, per judged sound, the probability
// that its length matches the text.
class LengthChannel {
 public:
  // false when the bundle has none
  bool Load(const Bundle &bundle, const std::vector<std::string> &tokens);

  struct Result {
    std::vector<std::string> expected;  // "long" / "short" / "" per sound
    std::vector<double> prob;           // NaN where not judged
  };

  // lp: adapted log-posteriors [T][V]; fbank: [num_fbank][80].
  // sv: the sounds' layer vectors (nullptr: no head evidence).
  Result Score(const Target &target, const Evidence &ev, const float *lp,
               int32_t T, int32_t V, const float *fbank, int32_t num_fbank,
               const SoundVectors *sv) const;

  // The word factor (WordResult.length_prob) from its sounds' probabilities.
  double WordFactor(const std::vector<double> &probs, double strictness) const;

 private:
  struct Trees {
    std::vector<std::string> features;
    double init = 0.0, learning_rate = 0.0;
    std::vector<int32_t> feat;  // [K][7]
    std::vector<double> thr;    // [K][7]
    std::vector<double> leaf;   // [K][8]
    double Raw(const std::vector<double> &x) const;
  };

  std::vector<std::string> Labels(const Target &target) const;

  std::unordered_map<std::string, int32_t> token_id_;
  bool r19_labels_ = true;
  Trees v_, c_;
  std::vector<double> knee_;
  double width_ = 1.0, floor_ = 1.0;
  bool has_head_ = false;
  std::unordered_map<std::string, int32_t> head_class_;  // member -> class
  AttributeHead head_;
};

// Japanese: per word the number of sounds the free decoding heard over the
// word in addition to its text (pronunciada/word_match.py extra_counts).
std::vector<int32_t> ExtraCounts(const Target &target, const Evidence &ev,
                                 const std::vector<std::string> &tokens);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_LENGTH_H_
