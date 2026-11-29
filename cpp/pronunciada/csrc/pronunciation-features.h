// pronunciada/csrc/pronunciation-features.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_FEATURES_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_FEATURES_H_

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// Calibrator input tables. A port of pronunciada/reference/features.py
// (phone_table, derive, word_table) and of sentence_table / pacing in
// pronunciada/features.py. A table is a set of named columns with one entry
// per sound, per word, or one entry for the sentence. Missing numbers are
// NaN; a missing text value is the empty string.

struct Table {
  int32_t rows = 0;
  std::unordered_map<std::string, std::vector<double>> num;
  std::unordered_map<std::string, std::vector<std::string>> text;

  // nullptr when the table has no such column
  const std::vector<double> *Num(const std::string &name) const;
  const std::vector<std::string> *Text(const std::string &name) const;
};

// vowel / stop / fricative / affricate / nasal / liquid-glide
class PhoneClasses {
 public:
  void Load(const Bundle &bundle);
  std::string BroadClass(const std::string &ipa) const;
  bool IsModifier(const std::string &code_point) const {
    return modifiers_.count(code_point) != 0;
  }

 private:
  std::unordered_set<std::string> vowels_, stops_, fricatives_, nasals_;
  std::unordered_set<std::string> liquids_, affricates_, modifiers_;
};

// Native speakers' statistics per sound, for z-scores. Back-off: sound and
// position in the word -> sound -> broad class -> all sounds; the first
// level with at least 30 observations.
class NativeStats {
 public:
  // false when the bundle has no native statistics
  bool Load(const Bundle &bundle);
  double Z(const PhoneClasses &classes, const std::string &phone,
           const std::string &position, const std::string &feature,
           double value) const;

 private:
  struct Stat { double count, mean, std; };
  const Stat *Find(const std::string &key) const;
  std::unordered_map<std::string, Stat> stats_;
};

struct FeatureContext {
  const std::vector<std::string> *tokens = nullptr;
  const std::unordered_map<std::string, int32_t> *token_id = nullptr;
  const PhoneClasses *classes = nullptr;
  const NativeStats *native = nullptr;  // may be nullptr
  const std::vector<float> *dist = nullptr;  // [V][V] sound distances
};

// Per-sound columns. lp: [num_frames, vocab] adapted log-posteriors;
// dur: audio length in seconds.
Table PhoneTable(const float *lp, int32_t num_frames, int32_t vocab,
                 const Target &target, const Evidence &ev,
                 const FeatureContext &ctx, double dur);

// Per-word columns. sl / ss / sr: per sound lenient log-odds, strict
// log-odds and 0-2 regression of the universal sound model.
Table WordTable(const Table &t, const std::vector<double> &sl,
                const std::vector<double> &ss, const std::vector<double> &sr);

// One row of sentence inputs. wl / ws / wr: per word lenient log-odds,
// strict log-odds and 0-10 regression.
Table SentenceTable(const Table &t, const std::vector<double> &sl,
                    const std::vector<double> &ss,
                    const std::vector<double> &sr, const Table &w,
                    const std::vector<double> &wl,
                    const std::vector<double> &ws,
                    const std::vector<double> &wr, double dur);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_FEATURES_H_
