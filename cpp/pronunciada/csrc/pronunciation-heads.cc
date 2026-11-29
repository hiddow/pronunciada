// pronunciada/csrc/pronunciation-heads.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-heads.h"

#include <algorithm>
#include <cmath>

#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

// softmax of z in place, single precision as NumPy does it
void Softmax(std::vector<float> *z) {
  float m = *std::max_element(z->begin(), z->end());
  float sum = 0.0f;
  for (float &v : *z) {
    v = std::exp(v - m);
    sum += v;
  }
  for (float &v : *z) v /= sum;
}

double Logit6(double q) {
  q = std::min(std::max(q, 1e-6), 1 - 1e-6);
  return std::log(q / (1 - q));
}

}  // namespace

void SoundVectors::SetContext() {
  ctx.resize(v.size());
  for (int32_t i = 0; i != num_sounds; ++i) {
    const float *prv = V(i > 0 ? i - 1 : 0);
    const float *nxt = V(i + 1 < num_sounds ? i + 1 : num_sounds - 1);
    float *o = &ctx[static_cast<size_t>(i) * dim];
    for (int32_t c = 0; c != dim; ++c) o[c] = 0.5f * (prv[c] + nxt[c]);
  }
}

void AttributeHead::Load(const Bundle &b, const std::string &p) {
  cols = b.Ints(p + "cols");
  use_ctx = b.Ints(p + "ctx")[0] != 0;
  mu = b.Floats(p + "mu");
  sd = b.Floats(p + "sd");
  w = b.Floats(p + "W");
  this->b = b.Floats(p + "b");
  classes = b.Lines(p + "classes");
}

std::vector<float> AttributeHead::Predict(const SoundVectors &sv, int32_t i) const {
  std::vector<float> x;
  for (int32_t c : cols) x.push_back(sv.V(i)[c]);
  if (use_ctx) {
    for (int32_t c : cols) x.push_back(sv.C(i)[c]);
  }
  size_t k = b.size();
  std::vector<double> acc(k, 0.0);
  for (size_t j = 0; j != x.size(); ++j) {
    float z = (x[j] - mu[j]) / sd[j];
    for (size_t q = 0; q != k; ++q) acc[q] += static_cast<double>(z) * w[j * k + q];
  }
  std::vector<float> out(k);
  for (size_t q = 0; q != k; ++q) out[q] = static_cast<float>(acc[q]) + b[q];
  Softmax(&out);
  return out;
}

void ContrastHeads::Load(const Bundle &b) {
  if (!b.Has("heads/count")) return;
  int32_t n = b.Ints("heads/count")[0];
  for (int32_t k = 0; k != n; ++k) {
    std::string p = "heads/" + std::to_string(k) + "/";
    Entry e;
    e.contrast = b.Text(p + "contrast");
    e.cap = b.Ints(p + "cap")[0] != 0;
    e.s0 = b.Scalar(p + "s0");
    e.slope = b.Scalar(p + "slope");
    if (e.contrast == "tense") {
      e.tense = true;
      e.t_mu = b.Floats(p + "tense/mu");
      e.t_sd = b.Floats(p + "tense/sd");
      e.t_w = b.Floats(p + "tense/W");
      e.t_b = b.Floats(p + "tense/b");
    } else {
      e.head.Load(b, p + "attr/");
      std::vector<std::string> mem = b.Lines(p + "members");
      std::vector<std::string> cls = b.Lines(p + "member_class");
      for (size_t i = 0; i != mem.size(); ++i) {
        auto it = std::find(e.head.classes.begin(), e.head.classes.end(), cls[i]);
        if (it != e.head.classes.end()) {
          e.member_class[mem[i]] = static_cast<int32_t>(it - e.head.classes.begin());
        }
      }
    }
    entries_.push_back(std::move(e));
  }
}

std::vector<double> ContrastHeads::CapColumn(const Target &target,
                                             const SoundVectors &sv) const {
  int32_t n = target.sounds.size();
  std::vector<double> out(n, kNaN);
  for (const Entry &e : entries_) {
    if (!e.cap) continue;
    for (int32_t i = 0; i != n; ++i) {
      double z = kNaN;
      if (e.tense) {
        int32_t t = target.sounds[i].tense;
        if (t < 0) continue;
        // P(tense) from the sound's vector and its context
        size_t d = sv.dim;
        double acc[2] = {0, 0};
        for (size_t c = 0; c != 2 * d; ++c) {
          float x = c < d ? sv.V(i)[c] : sv.C(i)[c - d];
          float zc = (x - e.t_mu[c]) / e.t_sd[c];
          acc[0] += static_cast<double>(zc) * e.t_w[c * 2];
          acc[1] += static_cast<double>(zc) * e.t_w[c * 2 + 1];
        }
        std::vector<float> pz = {static_cast<float>(acc[0]) + e.t_b[0],
                                 static_cast<float>(acc[1]) + e.t_b[1]};
        Softmax(&pz);
        double q = t ? pz[1] : 1.0 - pz[1];
        z = e.slope * (Logit6(q) - e.s0);
      } else {
        auto it = e.member_class.find(target.sounds[i].ipa);
        if (it == e.member_class.end()) continue;
        std::vector<float> P = e.head.Predict(sv, i);
        z = e.slope * (Logit6(P[it->second]) - e.s0);
      }
      if (IsFinite(z)) out[i] = IsFinite(out[i]) ? std::min(out[i], z) : z;
    }
  }
  return out;
}

bool SoundIdentity::Load(const Bundle &b) {
  if (!b.Has("identity/classes")) return false;
  std::string p = "identity/";
  classes_ = b.Lines(p + "classes");
  for (size_t j = 0; j != classes_.size(); ++j) index_[classes_[j]] = j;
  mu_ = b.Floats(p + "mu");
  sd_ = b.Floats(p + "sd");
  w1_ = b.Floats(p + "W1");
  b1_ = b.Floats(p + "b1");
  w2_ = b.Floats(p + "W2");
  b2_ = b.Floats(p + "b2");
  hidden_ = b1_.size();
  for (const std::string &line : b.Lines(p + "merge")) {
    std::vector<std::string> kv = SplitString(line, '\t');
    merge_[kv[0]] = kv[1];
  }
  for (const std::string &c : b.Lines(p + "skip")) skip_.insert(c);
  skip_deletable_ = b.Scalar(p + "skip_deletable");
  std::vector<std::string> oc = b.Lines(p + "offset_classes");
  std::vector<double> ov = b.Doubles(p + "offset");
  for (size_t k = 0; k != oc.size(); ++k) offset_[oc[k]] = ov[k];
  form_ = b.Text(p + "form");
  on_ = b.Text(p + "on");
  if (form_ == "knee") {
    knee_ = b.Doubles(p + "knee");
    width_ = b.Scalar(p + "width");
    floor_ = b.Scalar(p + "floor");
  } else {
    coef_ = b.Doubles(p + "coef");
    cap_ = b.Scalar(p + "cap");
  }
  no_raise_below_ = b.Scalar(p + "no_raise_below");
  tone_gate_ = b.Scalar(p + "tone_gate");
  if (b.Has(p + "tone_ramp")) tone_ramp_ = b.Doubles(p + "tone_ramp");
  std::vector<std::string> nc = b.Lines(p + "no_raise_cls");
  std::vector<double> nv = b.Doubles(p + "no_raise_cls_below");
  for (size_t k = 0; k != nc.size(); ++k) no_raise_cls_[nc[k]] = nv[k];
  return true;
}

std::string SoundIdentity::Class(const std::string &ipa) const {
  auto it = merge_.find(ipa);
  return it == merge_.end() ? ipa : it->second;
}

void SoundIdentity::Evidence(const Target &target, const SoundVectors &sv,
                             std::vector<double> *s,
                             std::vector<std::string> *cls) const {
  int32_t n = target.sounds.size();
  s->assign(n, kNaN);
  cls->assign(n, "");
  int32_t nc = classes_.size();
  int32_t d = sv.dim, in = 2 * d;
  std::vector<float> x(in), h(hidden_), z(nc);
  for (int32_t i = 0; i != n; ++i) {
    const TargetSound &p = target.sounds[i];
    std::string c = Class(p.ipa);
    bool ok = !skip_.count(c) && index_.count(c);
    if (ok && IsFinite(skip_deletable_)) {
      for (const auto &a : p.alts) {
        if (a.first.empty() && a.second >= skip_deletable_) ok = false;
      }
    }
    if (!ok) continue;
    (*cls)[i] = c;
    // the classes the prompt allows for this sound
    std::unordered_set<int32_t> allow = {index_.at(c)};
    for (const auto &a : p.alts) {
      if (a.first.empty()) continue;
      auto it = index_.find(Class(a.first));
      if (it != index_.end()) allow.insert(it->second);
    }
    for (int32_t k = 0; k != in; ++k) {
      float v = k < d ? sv.V(i)[k] : sv.C(i)[k - d];
      x[k] = (v - mu_[k]) / sd_[k];
    }
    // one hidden layer with GELU (tanh form), then softmax
    std::vector<double> acc(hidden_, 0.0);
    for (int32_t k = 0; k != in; ++k) {
      double xv = x[k];
      const float *w = &w1_[static_cast<size_t>(k) * hidden_];
      for (int32_t q = 0; q != hidden_; ++q) acc[q] += xv * w[q];
    }
    for (int32_t q = 0; q != hidden_; ++q) {
      float a = static_cast<float>(acc[q]) + b1_[q];
      h[q] = 0.5f * a * (1.0f + std::tanh(0.7978845608f * (a + 0.044715f * a * a * a)));
    }
    std::vector<double> az(nc, 0.0);
    for (int32_t q = 0; q != hidden_; ++q) {
      double hv = h[q];
      const float *w = &w2_[static_cast<size_t>(q) * nc];
      for (int32_t j = 0; j != nc; ++j) az[j] += hv * w[j];
    }
    for (int32_t j = 0; j != nc; ++j) z[j] = static_cast<float>(az[j]) + b2_[j];
    Softmax(&z);
    auto lg = [](float p) { return std::log(std::min(std::max(p, 1e-9f), 1.0f)); };
    double best_other = -INFINITY;
    bool any = false;
    for (int32_t j = 0; j != nc; ++j) {
      if (allow.count(j)) continue;
      best_other = std::max(best_other, static_cast<double>(lg(z[j])));
      any = true;
    }
    double v = static_cast<double>(lg(z[index_.at(c)])) - (any ? best_other : -20.0);
    auto off = offset_.find(c);
    (*s)[i] = v - (off == offset_.end() ? 0.0 : off->second);
  }
}

double SoundIdentity::ApplyWord(const std::vector<double> &s_word,
                                const std::vector<std::string> &cls_word,
                                double prob, double strictness, double sounds,
                                double tone, double contrast) const {
  std::vector<double> v;
  std::vector<std::string> cls;
  for (size_t i = 0; i != s_word.size(); ++i) {
    if (IsFinite(s_word[i])) {
      v.push_back(s_word[i]);
      cls.push_back(cls_word[i]);
    }
  }
  if (v.empty()) return prob;
  double m = *std::min_element(v.begin(), v.end());
  if (form_ == "knee") {
    double st = std::min(std::max(strictness, 0.0), 1.0);
    double k = st <= 0.5 ? knee_[0] + (knee_[1] - knee_[0]) * 2 * st
                         : knee_[1] + (knee_[2] - knee_[1]) * (2 * st - 1);
    double t = std::min(std::max((k - m) / width_, 0.0), 1.0);
    return prob * (1.0 - (1.0 - floor_) * t);
  }
  // the "step" form: a bounded change of the word's log-odds
  std::vector<double> clipped, soft;
  for (double x : v) {
    clipped.push_back(std::min(x, 4.0));
    soft.push_back(1.0 / (1.0 + std::exp(2.0 * x)));
  }
  double f[5] = {std::min(m, 0.0), std::min(m + 4.0, 0.0),
                 SumPairwise(clipped) / clipped.size(), SumPairwise(soft), 1.0};
  double d = 0.0;
  for (int k = 0; k != 5; ++k) d += coef_[k] * f[k];
  d = std::min(d, cap_);
  if (IsFinite(no_raise_below_) && m < no_raise_below_) d = std::min(d, 0.0);
  if (d > 0 && tone >= 0) {
    if (IsFinite(tone_gate_) && tone < tone_gate_) d = 0.0;
    if (!tone_ramp_.empty()) {
      d *= std::min(std::max((tone - tone_ramp_[0]) / (tone_ramp_[1] - tone_ramp_[0]), 0.0), 1.0);
    }
  }
  if (d > 0 && !no_raise_cls_.empty()) {
    for (size_t i = 0; i != v.size(); ++i) {
      auto it = no_raise_cls_.find(cls[i]);
      if (it != no_raise_cls_.end() && v[i] < it->second) {
        d = 0.0;
        break;
      }
    }
  }
  auto step = [](double p, double dd) {
    p = std::min(std::max(p, 1e-6), 1 - 1e-6);
    double z = std::min(std::max(std::log(p / (1 - p)) + dd, -30.0), 30.0);
    return 1.0 / (1.0 + std::exp(-z));
  };
  if (on_ == "segmental" && sounds > 0) {
    double seg = sounds * (contrast >= 0 ? contrast : 1.0);
    return prob * step(seg, d) / seg;
  }
  if (on_ == "sounds" && sounds > 0) return prob * step(sounds, d) / sounds;
  return step(prob, d);
}

}  // namespace pronunciada
