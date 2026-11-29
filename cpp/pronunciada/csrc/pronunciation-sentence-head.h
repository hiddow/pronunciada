// pronunciada/csrc/pronunciation-sentence-head.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_SENTENCE_HEAD_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_SENTENCE_HEAD_H_

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-features.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// The sequence sentence head (pronunciada/sentence_head.py, English): a small
// transformer with one token per expected sound. Per sound it reads the mean
// of every encoder stack over the sound's frames, the aligner evidence, the
// expected sound and its position in the word; one utterance token reads the
// sentence inputs, the delivery measures and the pitch summary. It gives the
// four 0-10 sentence scores, a 0-2 score per sound and a 0-10 score per word.
class SentenceHead {
 public:
  struct Output {
    bool ok = false;
    double sentence[4] = {0, 0, 0, 0};  // accuracy, fluency, prosodic, total
    std::vector<double> sound;          // 0-2, empty when the network has none
    std::vector<double> word;           // 0-10, NaN for a word without sounds
  };

  // nullptr without an error when the bundle has no sequence head.
  static std::unique_ptr<SentenceHead> Create(const Bundle &bundle,
                                              std::string *error);
  ~SentenceHead();

  // The layers it reads, as keys (enc0 .. final).
  const std::vector<std::string> &Layers() const;

  // layer_means[key]: [num_sounds][dim] mean of the layer over each sound's
  // window. utterance: name -> value for the utterance token (missing = NaN).
  Output Run(const std::map<std::string, std::vector<float>> &layer_means,
             const Table &tab, const Target &target,
             const std::map<std::string, double> &utterance) const;

 private:
  SentenceHead();
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_SENTENCE_HEAD_H_
