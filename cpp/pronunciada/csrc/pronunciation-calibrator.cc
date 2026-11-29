// pronunciada/csrc/pronunciation-calibrator.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-calibrator.h"

#include <cmath>
#include <limits>

#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr double kBig = std::numeric_limits<double>::max();

// Bit `code` (0..255) of a 256-bit set stored as 8 uint32 words
bool Bit(const uint32_t *words, int32_t code) {
  return ((words[code / 32] >> (code % 32)) & 1u) == 1u;
}

// np.interp for increasing xs, with the slope * d + y step done as one fused
// multiply-add (as production's NumPy build does)
double Interp(double x, const std::vector<double> &xs,
              const std::vector<double> &ys) {
  size_t n = xs.size();
  if (x != x) return x;
  if (x < xs[0]) return ys[0];
  if (x > xs[n - 1]) return ys[n - 1];
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (x >= xs[mid]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  size_t j = lo - 1;
  if (j == n - 1 || xs[j] == x) return ys[j];
  double slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
  double r = std::fma(slope, x - xs[j], ys[j]);
  if (r != r) {
    r = std::fma(slope, x - xs[j + 1], ys[j + 1]);
    if (r != r && ys[j] == ys[j + 1]) r = ys[j];
  }
  return r;
}

}  // namespace

void TreeEnsemble::Load(const Bundle &b, const std::string &p) {
  feature_ = b.Ints(p + "feature");
  threshold_ = b.Doubles(p + "threshold");
  value_ = b.Doubles(p + "value");
  std::vector<int32_t> ml = b.Ints(p + "missing_left");
  missing_left_.assign(ml.begin(), ml.end());
  cat_ = b.Ints(p + "cat");
  bitsets_ = b.U32(p + "bitsets");
  roots_ = b.Ints(p + "roots");
  baseline_ = b.Scalar(p + "baseline");
  if (b.Has(p + "known_cols")) {
    known_cols_ = b.Ints(p + "known_cols");
    known_ = b.U32(p + "known");
  }
  // left / right are stored relative to the tree's root
  std::vector<int32_t> l = b.Ints(p + "left"), r = b.Ints(p + "right");
  size_t n = feature_.size();
  left_.assign(n, 0);
  right_.assign(n, 0);
  for (size_t t = 0; t != roots_.size(); ++t) {
    size_t end = t + 1 < roots_.size() ? static_cast<size_t>(roots_[t + 1]) : n;
    for (size_t i = roots_[t]; i != end; ++i) {
      left_[i] = l[i] + roots_[t];
      right_[i] = r[i] + roots_[t];
    }
  }
}

double TreeEnsemble::Leaf(const std::vector<double> &x, int32_t root) const {
  int32_t node = root;
  while (feature_[node] >= 0) {
    double v = x[feature_[node]];
    bool right;
    if (v != v) {
      right = !missing_left_[node];
    } else if (cat_[node] >= 0) {
      // categorical split: right iff the code is outside the node's set
      bool in_range = v > -1.0 && v < 256.0;
      int32_t code = in_range ? static_cast<int32_t>(v) : -1;
      right = !(in_range && code >= 0 &&
                Bit(&bitsets_[static_cast<size_t>(cat_[node]) * 8], code));
    } else {
      double th = threshold_[node];
      if (!missing_left_[node] && th == kInf) th = kBig;
      right = v > th;
    }
    node = right ? right_[node] : left_[node];
  }
  return value_[node];
}

double TreeEnsemble::Raw(std::vector<double> x) const {
  // a categorical value that was not seen in training counts as missing
  for (size_t k = 0; k != known_cols_.size(); ++k) {
    double v = x[known_cols_[k]];
    bool ok = IsFinite(v) && v >= 0 && v < 256;
    if (!(ok && Bit(&known_[k * 8], static_cast<int32_t>(v)))) {
      x[known_cols_[k]] = kNaN;
    }
  }
  if (roots_.empty()) return baseline_;
  std::vector<double> leaves(roots_.size());
  for (size_t t = 0; t != roots_.size(); ++t) leaves[t] = Leaf(x, roots_[t]);
  return baseline_ + SumPairwise(leaves);
}

double CalibratorHead::Predict(const std::vector<double> &x) const {
  double r = trees.Raw(x);
  if (!is_prob) return has_clip ? Clip(r, clip_lo, clip_hi) : r;
  double p;
  if (calib == "platt") {
    p = Sigmoid(params[0] * r + params[1]);
  } else if (calib == "isotonic") {
    p = Interp(r, xs, ys);
  } else {
    p = Sigmoid(r);
  }
  return Clip(p, kProbClip, 1 - kProbClip);
}

void LevelModel::Load(const Bundle &b, const std::string &role) {
  std::string p = "model/" + role + "/";
  num_ = b.Lines(p + "num");
  cat_ = b.Lines(p + "cat");
  std::string encoding = b.Text(p + "encoding");
  for (const std::string &c : cat_) {
    std::vector<std::string> v = b.Lines(p + "vocab/" + c);
    std::unordered_map<std::string, int32_t> idx;
    for (size_t j = 0; j != v.size(); ++j) idx[v[j]] = static_cast<int32_t>(j);
    vocab_.push_back(std::move(idx));
    vocab_size_.push_back(static_cast<int32_t>(v.size()));
    // "mixed": the sound and its competitor as codes, the rest one-hot
    bool identity = c == "phone" || c == "comp_tok";
    one_hot_.push_back(encoding == "onehot" ||
                       (encoding == "mixed" && !identity));
  }
  for (const std::string &h : b.Lines(p + "heads")) {
    std::string q = p + h + "/";
    CalibratorHead head;
    head.name = h;
    head.is_prob = b.Text(q + "kind") == "prob";
    if (head.is_prob) {
      head.calib = b.Text(q + "calib");
      if (b.Has(q + "params")) head.params = b.Doubles(q + "params");
      if (b.Has(q + "calib_x")) {
        head.xs = b.Doubles(q + "calib_x");
        head.ys = b.Doubles(q + "calib_y");
      }
    }
    if (b.Has(q + "clip")) {
      std::vector<double> c = b.Doubles(q + "clip");
      head.has_clip = true;
      head.clip_lo = c[0];
      head.clip_hi = c[1];
    }
    head.trees.Load(b, q);
    heads_[h] = std::move(head);
  }
}

std::vector<double> LevelModel::Row(const Table &t, int32_t i) const {
  std::vector<double> r;
  r.reserve(num_.size() + 32);
  for (const std::string &c : num_) {
    const std::vector<double> *v = t.Num(c);
    r.push_back(v ? (*v)[i] : kNaN);
  }
  for (size_t k = 0; k != cat_.size(); ++k) {
    const std::vector<std::string> *v = t.Text(cat_[k]);
    std::string val = (v && !(*v)[i].empty()) ? (*v)[i] : "none";
    auto it = vocab_[k].find(val);
    int32_t code = it == vocab_[k].end() ? -1 : it->second;
    if (one_hot_[k]) {
      size_t at = r.size();
      r.resize(at + vocab_size_[k], 0.0);
      if (code >= 0) r[at + code] = 1.0;
    } else {
      r.push_back(code >= 0 ? code : kNaN);
    }
  }
  return r;
}

double LevelModel::Predict(const std::string &head,
                           const std::vector<double> &row) const {
  return heads_.at(head).Predict(row);
}

void LevelModel::Logits(const std::vector<double> &row, double *z_len,
                        double *z_str) const {
  double p_len = Predict("len", row);
  double p_str = Minimum(Predict("str", row), p_len);
  *z_len = Logit(p_len);
  *z_str = Minimum(Logit(p_str), *z_len);
}

}  // namespace pronunciada
