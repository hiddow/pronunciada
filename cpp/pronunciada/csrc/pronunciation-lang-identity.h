// pronunciada/csrc/pronunciation-lang-identity.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_LANG_IDENTITY_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_LANG_IDENTITY_H_

#include <string>
#include <unordered_map>
#include <vector>

#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-heads.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// The language-specific sound-identity channels of round 19: German
// (pronunciada/de_identity.py), Korean (ko_identity.py) and Japanese
// (ja_identity.py). Each has its own sound classes, read from the expected
// sounds, and a small network on the sound's vector and its context.
// Evidence per judged sound: s = log P(expected class) - log max P(other
// class) (German: minus the class's native offset).
class LangIdentity {
 public:
  // false when the bundle has none
  bool Load(const Bundle &bundle, const std::string &lang);

  // Per sound: evidence (NaN where not judged) and the class ("" = none).
  void Evidence(const Target &target, const SoundVectors &sv,
                std::vector<double> *s, std::vector<std::string> *cls) const;

  // German: the word factor (1 above a knee, down to a floor); false when no
  // sound of the word is judged.
  bool KneeFactor(const std::vector<double> &s_word, double strictness,
                  double *factor) const;

  // Korean: per word the change of the word log-odds.
  std::vector<double> KoreanDeltas(const Target &target, const pronunciada::Evidence &ev,
                                   const std::vector<double> &s,
                                   const std::vector<std::string> &cls) const;

 private:
  std::vector<std::string> Classes(const Target &target) const;

  std::string lang_;
  std::vector<std::string> classes_;
  std::unordered_map<std::string, int32_t> index_;
  std::vector<float> mu_, sd_, w1_, b1_, w2_, b2_, w_, b_;
  std::unordered_map<std::string, double> offset_;
  std::vector<double> knee_;
  double width_ = 1.0, floor_ = 1.0;
  std::vector<double> coef_;
  double cap_up_ = 0.0, ins_c_ = 2.0, no_raise_below_ = 0.0;
  std::unordered_map<std::string, double> thr_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_LANG_IDENTITY_H_
