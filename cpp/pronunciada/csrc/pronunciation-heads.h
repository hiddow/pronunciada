// pronunciada/csrc/pronunciation-heads.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_HEADS_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_HEADS_H_

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// Evidence that reads the speech model's internal layers per sound.
//
// Every expected sound has a vector: the mean of encoder stacks 1, 3 and 5
// over its frames (1024 values), and a context vector: the mean of the
// previous and the next sound's vectors (its own at the ends).
struct SoundVectors {
  int32_t num_sounds = 0;
  int32_t dim = 0;
  std::vector<float> v;    // [num_sounds][dim]
  std::vector<float> ctx;  // [num_sounds][dim]

  void SetContext();
  const float *V(int32_t i) const { return &v[static_cast<size_t>(i) * dim]; }
  const float *C(int32_t i) const { return &ctx[static_cast<size_t>(i) * dim]; }
};

// One articulatory attribute head (pronunciada/attr_heads.py): a softmax on
// selected columns of the sound's vector, and of its context vector.
struct AttributeHead {
  std::vector<int32_t> cols;
  bool use_ctx = false;
  std::vector<float> mu, sd, w, b;  // w: [inputs][classes]
  std::vector<std::string> classes;

  void Load(const Bundle &bundle, const std::string &prefix);
  // class probabilities of sound i
  std::vector<float> Predict(const SoundVectors &sv, int32_t i) const;
};

// Round-17 contrast heads (pronunciada/contrast_heads.py): for a member
// sound, z = slope * (logit P(the expected head class) - s0); composed with
// the shown sound log-odds by the minimum where the contrast is a cap.
class ContrastHeads {
 public:
  void Load(const Bundle &bundle);
  bool Empty() const { return entries_.empty(); }

  // Per sound the lowest z over the caps that apply (NaN where none).
  std::vector<double> CapColumn(const Target &target,
                                const SoundVectors &sv) const;

 private:
  struct Entry {
    std::string contrast;
    bool cap = false;
    double s0 = 0.0, slope = 1.0;
    std::unordered_map<std::string, int32_t> member_class;  // ipa -> class index
    AttributeHead head;
    bool tense = false;  // Korean lax / tense head on the target's marks
    std::vector<float> t_mu, t_sd, t_w, t_b;
  };
  std::vector<Entry> entries_;
};

// Round-19 sound identity (pronunciada/identity.py): which of the language's
// sound classes was said, from a small network on the sound's vector and its
// context; the word rule moves the word probability.
class SoundIdentity {
 public:
  // false when the bundle has no identity head
  bool Load(const Bundle &bundle);

  // Per sound: evidence s (NaN where not judged) and its class ("" = none).
  void Evidence(const Target &target, const SoundVectors &sv,
                std::vector<double> *s, std::vector<std::string> *cls) const;

  // The word probability after the rule. s, cls: the word's sounds.
  // sounds: the word's sound probability; tone, contrast: its tone and
  // contrast factors (negative = none).
  double ApplyWord(const std::vector<double> &s,
                   const std::vector<std::string> &cls, double prob,
                   double strictness, double sounds, double tone,
                   double contrast) const;

 private:
  std::string Class(const std::string &ipa) const;

  std::vector<std::string> classes_;
  std::unordered_map<std::string, int32_t> index_;
  std::vector<float> mu_, sd_, w1_, b1_, w2_, b2_;
  int32_t hidden_ = 0;
  std::unordered_map<std::string, std::string> merge_;
  std::unordered_set<std::string> skip_;
  double skip_deletable_ = 0.0;
  std::unordered_map<std::string, double> offset_;
  std::string form_, on_;
  std::vector<double> knee_, coef_, tone_ramp_;
  double width_ = 1.0, floor_ = 1.0, cap_ = 3.0;
  double no_raise_below_ = 0.0, tone_gate_ = 0.0;
  std::unordered_map<std::string, double> no_raise_cls_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_HEADS_H_
