// pronunciada/csrc/pronunciation-calibrator.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_CALIBRATOR_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_CALIBRATOR_H_

#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-features.h"

namespace pronunciada {

// Gradient-boosted tree ensembles with their calibration maps. A port of
// pronunciada/reference/calibrate.py (TreeEnsemble, Head, LevelModel).

// raw(x) = baseline + sum over trees of the leaf reached by x
// (scikit-learn HistGradientBoosting semantics).
class TreeEnsemble {
 public:
  void Load(const Bundle &bundle, const std::string &prefix);
  double Raw(std::vector<double> x) const;

 private:
  double Leaf(const std::vector<double> &x, int32_t root) const;

  std::vector<int32_t> feature_, left_, right_, cat_, roots_, known_cols_;
  std::vector<double> threshold_, value_;
  std::vector<uint8_t> missing_left_;
  std::vector<uint32_t> bitsets_, known_;
  double baseline_ = 0.0;
};

struct CalibratorHead {
  std::string name;
  bool is_prob = false;
  std::string calib;  // "platt", "isotonic" or "none"
  std::vector<double> params;  // platt: a, b
  std::vector<double> xs, ys;  // isotonic map
  bool has_clip = false;
  double clip_lo = 0.0, clip_hi = 0.0;
  TreeEnsemble trees;

  double Predict(const std::vector<double> &x) const;
};

// One calibrator: its input columns and its heads.
class LevelModel {
 public:
  // Reads the entries under model/<role>/.
  void Load(const Bundle &bundle, const std::string &role);

  // Input row i of a table: the numeric columns (a column the table does not
  // have is NaN), then per categorical column a one-hot block or one code.
  std::vector<double> Row(const Table &t, int32_t i) const;

  bool HasHead(const std::string &name) const { return heads_.count(name); }

  // Output of one head for an input row.
  double Predict(const std::string &head, const std::vector<double> &row) const;

  // The probability heads as log-odds: z_len = logit(P_len),
  // z_str = min(logit(min(P_str, P_len)), z_len).
  void Logits(const std::vector<double> &row, double *z_len,
              double *z_str) const;

  const std::vector<std::string> &NumColumns() const { return num_; }

 private:
  std::vector<std::string> num_, cat_;
  std::vector<std::unordered_map<std::string, int32_t>> vocab_;
  std::vector<int32_t> vocab_size_;
  std::vector<char> one_hot_;
  std::map<std::string, CalibratorHead> heads_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_CALIBRATOR_H_
