// pronunciada/csrc/pronunciation-length.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-length.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>

#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr double kLn10 = 2.302585092994046;
constexpr int32_t kPauseSkip = 8;  // 10 ms frames of silence after a vowel
constexpr double kSilDb = 30.0;
constexpr double kCos = 0.85;
constexpr double kDipDb = 8.0;

const std::set<std::string> kVowels = {
    "a", "e", "i", "o", "u", "y", "æ", "ø", "œ", "ɐ", "ɑ", "ɒ", "ɔ", "ɘ", "ə", "ɛ",
    "ɜ", "ɞ", "ɤ", "ɨ", "ɪ", "ɯ", "ɵ", "ɶ", "ʉ", "ʊ", "ʌ", "ʏ"};
const std::set<std::string> kVoiceless = {"p", "t", "k", "s", "ʃ", "ç", "h", "f"};
const std::set<std::string> kFricEnd = {"s", "z", "ʃ", "ʒ", "ɕ", "ʑ", "ç", "h",
                                        "f", "v", "x", "θ", "ð"};

std::vector<std::string> Cp(const std::string &s) { return SplitUtf8(s); }

bool IsVowel(const std::string &ipa) {
  std::vector<std::string> c = Cp(ipa);
  return !c.empty() && kVowels.count(c[0]);
}

bool EndsWithColon(const std::string &ipa) {
  std::vector<std::string> c = Cp(ipa);
  return !c.empty() && c.back() == "ː";
}

std::string StripColon(const std::string &ipa) {
  std::string out;
  for (const std::string &c : Cp(ipa)) {
    if (c != "ː") out += c;
  }
  return out;
}

bool IsGem(const std::string &ipa) {
  std::vector<std::string> c = Cp(ipa);
  return c.size() >= 2 && c[0] == c[1] && !IsVowel(ipa);
}

// NumPy's pairwise summation, single precision
float SumF(const float *a, size_t n) {
  if (n < 8) {
    float r = 0.0f;
    for (size_t i = 0; i != n; ++i) r += a[i];
    return r;
  }
  if (n <= 128) {
    float r[8];
    for (int i = 0; i != 8; ++i) r[i] = a[i];
    size_t i = 8, stop = n - (n % 8);
    for (; i < stop; i += 8) {
      for (int j = 0; j != 8; ++j) r[j] += a[i + j];
    }
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return SumF(a, n2) + SumF(a + n2, n - n2);
}

// Python's max(a, b): a unless b > a (NaN stays where it is)
double PyMax(double a, double b) { return b > a ? b : a; }

// round half to even, as np.rint and Python's round
int64_t Rint(double x) { return static_cast<int64_t>(std::nearbyint(x)); }

int64_t FbIndex(int64_t t) { return Rint((t * 0.02 + 0.03) / 0.01); }

int64_t FloorDiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

// median of the finite values; NaN when none
double NanMedian(const std::vector<double> &x) {
  std::vector<double> v;
  for (double d : x) {
    if (d == d) v.push_back(d);
  }
  return v.empty() ? kNaN : Median(v);
}

bool IsSpace(const std::string &c) {
  static const std::set<std::string> kSpace = {
      " ", "\t", "\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x1f",
      "\xc2\x85", "\xc2\xa0", "\xe1\x9a\x80", "\xe2\x80\x80", "\xe2\x80\x81",
      "\xe2\x80\x82", "\xe2\x80\x83", "\xe2\x80\x84", "\xe2\x80\x85", "\xe2\x80\x86",
      "\xe2\x80\x87", "\xe2\x80\x88", "\xe2\x80\x89", "\xe2\x80\x8a", "\xe2\x80\xa8",
      "\xe2\x80\xa9", "\xe2\x80\xaf", "\xe2\x81\x9f", "\xe3\x80\x80"};
  return kSpace.count(c) != 0;
}

// Word w follows word w - 1 with nothing but spaces between them in the text
bool Joined(const Target &t, const std::vector<std::string> &text, int32_t w) {
  if (w <= 0) return false;
  int32_t a = t.words[w - 1].char_end, b = t.words[w].char_start;
  if (b < a) return false;
  for (int32_t i = a; i < b && i < static_cast<int32_t>(text.size()); ++i) {
    if (!IsSpace(text[i])) return false;
  }
  return true;
}

bool MergingPair(const Target &t, int32_t i, bool prev_v, bool next_v) {
  static const std::set<std::pair<std::string, std::string>> kMerging = {
      {"e", "i"}, {"o", "u"}, {"o", "ɯ"}};
  const std::string &a = t.sounds[i].ipa;
  if (next_v) {
    const std::string &b = t.sounds[i + 1].ipa;
    if (kMerging.count({a, b}) || a == StripColon(b)) return true;
  }
  if (prev_v) {
    const std::string &b = t.sounds[i - 1].ipa;
    if (kMerging.count({b, a}) || StripColon(b) == a) return true;
  }
  return false;
}

int32_t Morae(const Target &t, const TargetWord &w) {
  int32_t n = w.end_syllable - w.first_syllable;
  for (int32_t i = w.first_sound; i != w.end_sound; ++i) {
    const std::string &ip = t.sounds[i].ipa;
    if (EndsWithColon(ip) || IsGem(ip)) ++n;
  }
  return std::max(n, 1);
}

// the long form of a short sound and the other way round ("" = none)
std::string Twin(const std::string &ip) {
  std::vector<std::string> c = Cp(ip);
  if (IsVowel(ip)) {
    return EndsWithColon(ip) ? ip.substr(0, ip.size() - std::string("ː").size()) : ip + "ː";
  }
  auto tail = [&c](size_t from) {
    std::string s;
    for (size_t i = from; i < c.size(); ++i) s += c[i];
    return s;
  };
  if (c.size() >= 2 && c[0] == c[1]) return tail(1);
  if (c.size() >= 2 && c[0] == "t" && (tail(1) == "ttʃ" || tail(1) == "tts")) return tail(1);
  if (ip == "tʃ" || ip == "ts") return "t" + ip;
  return c[0] + ip;
}

// Viterbi log-score of a CTC token sequence over frames lp[t0, t1)
double BestPath(const std::vector<float> &lp, int32_t V, int32_t t0, int32_t t1,
                const std::vector<int32_t> &toks) {
  const double kNeg = -1e30;
  int32_t S = 2 * toks.size() + 1;
  std::vector<int32_t> lab(S);
  std::vector<char> skip(S, 0);
  for (int32_t s = 0; s != S; ++s) lab[s] = s % 2 == 0 ? 0 : toks[s / 2];
  for (int32_t s = 2; s < S; ++s) skip[s] = lab[s] != 0 && lab[s] != lab[s - 2];
  auto em = [&](int32_t t, int32_t s) {
    return static_cast<double>(lp[static_cast<size_t>(t) * V + lab[s]]);
  };
  std::vector<double> a(S, kNeg), b(S);
  a[0] = em(t0, 0);
  if (S > 1) a[1] = em(t0, 1);
  for (int32_t t = t0 + 1; t < t1; ++t) {
    b = a;
    for (int32_t s = 1; s < S; ++s) b[s] = std::max(b[s], a[s - 1]);
    for (int32_t s = 2; s < S; ++s) {
      if (skip[s]) b[s] = std::max(b[s], a[s - 2]);
    }
    for (int32_t s = 0; s != S; ++s) a[s] = b[s] + em(t, s);
  }
  return std::max(a[S - 1], S > 1 ? a[S - 2] : kNeg);
}

}  // namespace

double LengthChannel::Trees::Raw(const std::vector<double> &x) const {
  size_t K = leaf.size() / 8;
  std::vector<double> l(K);
  for (size_t k = 0; k != K; ++k) {
    int32_t node = 0;
    for (int d = 0; d != 3; ++d) {
      bool right = x[feat[k * 7 + node]] > thr[k * 7 + node];
      node = 2 * node + 1 + (right ? 1 : 0);
    }
    l[k] = leaf[k * 8 + node - 7];
  }
  return init + learning_rate * SumPairwise(l);
}

bool LengthChannel::Load(const Bundle &b, const std::vector<std::string> &tokens) {
  if (!b.Has("length/lang")) return false;
  for (size_t i = 0; i != tokens.size(); ++i) token_id_[tokens[i]] = i;
  r19_labels_ = b.Ints("length/r19_labels")[0] != 0;
  for (auto *t : {&v_, &c_}) {
    std::string p = std::string("length/model/") + (t == &v_ ? "v" : "c") + "/";
    t->features = b.Lines(p + "features");
    t->init = b.Scalar(p + "init");
    t->learning_rate = b.Scalar(p + "learning_rate");
    t->feat = b.Ints(p + "feat");
    t->thr = b.Doubles(p + "thr");
    t->leaf = b.Doubles(p + "leaf");
  }
  knee_ = b.Doubles("length/word/knee");
  width_ = b.Scalar("length/word/width");
  floor_ = b.Scalar("length/word/floor");
  has_head_ = b.Has("length/head/members");
  if (has_head_) {
    head_.Load(b, "length/head/attr/");
    std::vector<std::string> mem = b.Lines("length/head/members");
    std::vector<std::string> cls = b.Lines("length/head/member_class");
    for (size_t i = 0; i != mem.size(); ++i) {
      auto it = std::find(head_.classes.begin(), head_.classes.end(), cls[i]);
      if (it != head_.classes.end()) head_class_[mem[i]] = it - head_.classes.begin();
    }
  }
  return true;
}

std::vector<std::string> LengthChannel::Labels(const Target &t) const {
  int32_t n = t.sounds.size();
  std::vector<std::string> out(n);
  std::vector<std::string> text = Cp(t.text);
  auto word = [&t](int32_t i) { return t.sounds[i].word; };
  for (int32_t i = 0; i != n; ++i) {
    const TargetSound &p = t.sounds[i];
    if (p.length == "long" || p.length == "short") {
      out[i] = p.length;
      continue;
    }
    bool prev_v = i > 0 && word(i - 1) == p.word && IsVowel(t.sounds[i - 1].ipa);
    bool next_v = i + 1 < n && word(i + 1) == p.word && IsVowel(t.sounds[i + 1].ipa);
    if (r19_labels_ && !IsVowel(p.ipa) && !prev_v && i > 0 && IsVowel(t.sounds[i - 1].ipa) &&
        word(i - 1) == p.word - 1 && next_v && Joined(t, text, p.word)) {
      prev_v = true;  // a consonant right after the previous word's vowel, inside a phrase
    }
    const TargetWord &w = t.words[p.word];
    int32_t nsyl = w.end_syllable - w.first_syllable;
    if (p.nucleus && IsVowel(p.ipa) && Cp(StripColon(p.ipa)).size() == 1) {
      if (EndsWithColon(p.ipa)) {
        out[i] = "long";
      } else if (r19_labels_ && nsyl > 1 && !MergingPair(t, i, prev_v, next_v)) {
        out[i] = "short";
      } else if (!(prev_v || next_v) && nsyl > 1) {
        out[i] = "short";
      }
    } else if (!IsVowel(p.ipa) && prev_v && next_v) {
      if (IsGem(p.ipa)) {
        out[i] = "long";
      } else {
        const std::string &nx = t.sounds[i + 1].ipa;
        bool before_iu = nx == "i" || nx == "u" || nx == "ɯ";
        if (!(kVoiceless.count(Cp(p.ipa)[0]) && before_iu)) out[i] = "short";
      }
    }
  }
  return out;
}

LengthChannel::Result LengthChannel::Score(const Target &t, const Evidence &ev,
                                           const float *lpa, int32_t T, int32_t V,
                                           const float *fbank, int32_t nE,
                                           const SoundVectors *sv) const {
  int32_t n = t.sounds.size();
  Result res;
  res.expected.assign(n, "");
  res.prob.assign(n, kNaN);
  std::vector<std::string> lab = Labels(t);

  // ---- frame inputs
  std::vector<int64_t> on(n);
  std::vector<char> ok(n);
  for (int32_t i = 0; i != n; ++i) {
    on[i] = ev.slots[i].start_frame;
    ok[i] = ev.slots[i].alt_index >= 0;
  }
  int32_t colon_id = token_id_.at("ː");
  std::vector<double> colon(T);
  for (int32_t f = 0; f != T; ++f) {
    colon[f] = std::exp(static_cast<double>(lpa[static_cast<size_t>(f) * V + colon_id]));
  }
  std::vector<double> E(nE), row(80);
  for (int32_t f = 0; f != nE; ++f) {
    for (int32_t k = 0; k != 80; ++k) {
      row[k] = static_cast<double>(std::exp(fbank[static_cast<size_t>(f) * 80 + k]));
    }
    E[f] = std::log(SumPairwise(row) + 1e-10);
  }

  // ---- round-15 features
  double floor = nE ? Quantile(E, 0.05) : 0.0, loud = nE ? Quantile(E, 0.95) : 0.0;
  double sil = std::max(loud - kSilDb / 10.0 * kLn10, floor + 0.35 * (loud - floor));
  std::vector<int32_t> okidx;
  for (int32_t i = 0; i != n; ++i) {
    if (ok[i]) okidx.push_back(i);
  }
  std::vector<int32_t> nxt(n, -1);
  for (int32_t i = 0; i != n; ++i) {
    auto it = std::upper_bound(okidx.begin(), okidx.end(), i);
    if (it != okidx.end()) nxt[i] = *it;
  }
  std::vector<int64_t> r3;
  for (int32_t k = 2; k < nE; ++k) {
    if (E[k] < sil && E[k - 1] < sil && E[k - 2] < sil) r3.push_back(k);
  }
  std::vector<double> own(n, kNaN), voi(n, kNaN);
  for (int32_t i = 0; i != n; ++i) {
    if (!ok[i] || nxt[i] < 0) continue;
    own[i] = on[nxt[i]] - on[i];
    int64_t a = Rint((on[i] * 0.02 + 0.03) / 0.01);
    int64_t b = std::max(Rint((on[nxt[i]] * 0.02 + 0.03) / 0.01), a + 1);
    int64_t bb = std::min<int64_t>(b, nE);
    auto it = std::lower_bound(r3.begin(), r3.end(), a + 2);
    bool hit = it != r3.end() && *it < bb;
    voi[i] = hit ? std::max<int64_t>(*it - 2 - a, 1) : std::max<int64_t>(bb - a, 1);
  }
  std::vector<char> vow(n), isv(n);
  std::vector<int32_t> vlist;
  std::vector<double> own_v, voi_v;
  for (int32_t i = 0; i != n; ++i) {
    vow[i] = IsVowel(t.sounds[i].ipa);
    isv[i] = t.sounds[i].nucleus && vow[i];
    if (isv[i]) {
      vlist.push_back(i);
      own_v.push_back(own[i]);
      voi_v.push_back(voi[i]);
    }
  }
  double med_v = NanMedian(own_v), med_vv = NanMedian(voi_v);
  double rate = IsFinite(med_v) ? std::log(std::max(med_v, 1.0)) : 0.0;
  std::vector<double> span(n, kNaN), pre(n, kNaN);
  std::vector<int32_t> prv(n, -1);
  for (int32_t i = 0; i != n; ++i) {
    if (lab[i].empty() || vow[i]) continue;
    int32_t j = i - 1;
    while (j >= 0 && !vow[j] && t.sounds[j].word == t.sounds[i].word) --j;
    int32_t k = i + 1;
    if (j >= 0 && k < n && vow[j] && vow[k] && ok[j] && ok[k] && ok[i]) {
      span[i] = on[k] - on[j];
      pre[i] = on[i] - on[j];
      prv[i] = j;
    }
  }
  std::vector<double> sc_span, sc_pre;
  for (int32_t i = 0; i != n; ++i) {
    if (lab[i] == "short" && IsFinite(span[i])) {
      sc_span.push_back(span[i]);
      sc_pre.push_back(pre[i]);
    }
  }
  double med_span = !sc_span.empty() ? Median(sc_span) : NanMedian(span);
  double med_pre = !sc_pre.empty() ? Median(sc_pre) : NanMedian(pre);

  std::vector<int32_t> idx;
  std::vector<char> cls;  // 'v' / 'c'
  std::vector<std::map<std::string, double>> rows;
  for (int32_t i = 0; i != n; ++i) {
    if (lab[i].empty()) continue;
    const TargetSound &p = t.sounds[i];
    std::map<std::string, double> r;
    if (vow[i]) {
      if (!IsFinite(own[i]) || !IsFinite(med_v)) continue;
      if (2 * own[i] - voi[i] >= kPauseSkip) continue;  // before a pause: not judged
      int32_t k = std::lower_bound(vlist.begin(), vlist.end(), i) - vlist.begin();
      std::vector<double> nb;
      for (int32_t j : {k > 0 ? vlist[k - 1] : -1,
                        k + 1 < static_cast<int32_t>(vlist.size()) ? vlist[k + 1] : -1}) {
        if (j >= 0 && IsFinite(voi[j])) nb.push_back(voi[j]);
      }
      int64_t a = on[i], b = on[nxt[i]];
      double cp = 0.0;
      if (static_cast<int64_t>(colon.size()) > a) {
        int64_t e = std::min<int64_t>(std::max(b, a + 1), colon.size());
        cp = *std::max_element(colon.begin() + a, colon.begin() + e);
      }
      double wf = i + 1 == t.words[p.word].end_sound ? 1.0 : 0.0;
      r["r_own"] = std::log(std::max(own[i], 1.0) / PyMax(med_v, 1.0));
      r["r_voiced"] = std::log(voi[i] / PyMax(med_vv, 1.0));
      r["pause_after"] = std::log1p(std::max(2 * own[i] - voi[i], 0.0));
      double nbs = 0.0;
      for (double x : nb) nbs += x;
      r["nb_ratio"] = nb.empty() ? 0.0 : std::log(voi[i] / (nbs / nb.size()));
      r["colon_post"] = cp;
      r["word_final"] = wf;
      r["utt_final"] = (nxt[i] < 0 || (p.word == t.sounds[n - 1].word && wf)) ? 1.0 : 0.0;
      std::string c0 = Cp(p.ipa)[0];
      r["close_vowel"] = (c0 == "i" || c0 == "u" || c0 == "ɯ" || c0 == "y" || c0 == "ɪ" ||
                          c0 == "ʊ" || c0 == "ʏ") ? 1.0 : 0.0;
      r["log_rate"] = rate;
      std::string nx = i + 1 < n ? t.sounds[i + 1].ipa : "";
      r["next_fric"] = !nx.empty() && kFricEnd.count(Cp(nx).back()) ? 1.0 : 0.0;
      r["next_devoiced"] = (!nx.empty() && kVoiceless.count(Cp(nx)[0]) && i + 2 < n &&
                            (t.sounds[i + 2].ipa == "i" || t.sounds[i + 2].ipa == "u" ||
                             t.sounds[i + 2].ipa == "ɯ")) ? 1.0 : 0.0;
      r["final_x_dur"] = wf * r["r_voiced"];
      r["colon_x_dur"] = cp * r["r_voiced"];
      cls.push_back('v');
    } else {
      if (!IsFinite(span[i]) || !IsFinite(med_span)) continue;
      int32_t j = prv[i];
      int64_t a = FbIndex(on[j]), b = FbIndex(on[i + 1]);
      int64_t e = std::max(b, a + 1);
      std::vector<double> seg;
      for (int64_t q = std::max<int64_t>(a, 0); q < std::min<int64_t>(e, nE); ++q) seg.push_back(E[q]);
      double cl = 0.0;
      for (double x : seg) cl += x < sil;
      int64_t cb = on[i + 1];
      double cp = 0.0;
      if (static_cast<int64_t>(colon.size()) > on[j]) {
        int64_t ce = std::min<int64_t>(std::max(cb, on[j] + 1), colon.size());
        cp = *std::max_element(colon.begin() + on[j], colon.begin() + ce);
      }
      r["r_span"] = std::log(std::max(span[i], 1.0) / PyMax(med_span, 1.0));
      r["r_pre"] = std::log(std::max(pre[i], 0.5) / PyMax(med_pre, 0.5));
      r["closure"] = std::log1p(cl);
      r["closure_share"] = cl / std::max<double>(seg.size(), 1);
      r["min_energy"] = seg.empty() ? 0.0 : (*std::min_element(seg.begin(), seg.end()) - loud) / kLn10;
      std::string c0 = Cp(p.ipa)[0];
      r["fricative"] = (c0 == "s" || c0 == "ʃ" || c0 == "z" || c0 == "f" || c0 == "h" ||
                        c0 == "ɕ") ? 1.0 : 0.0;
      r["log_rate"] = rate;
      r["colon_post"] = cp;
      cls.push_back('c');
    }
    idx.push_back(i);
    rows.push_back(std::move(r));
  }

  // ---- head evidence: logit P(the attribute head's "long" = the expected value)
  std::vector<double> head_s(n, kNaN);
  if (has_head_ && sv && sv->num_sounds == n) {
    for (int32_t i = 0; i != n; ++i) {
      auto it = head_class_.find(t.sounds[i].ipa);
      if (it == head_class_.end()) continue;
      std::vector<float> P = head_.Predict(*sv, i);
      double q = std::min(std::max(static_cast<double>(P[it->second]), 1e-6), 1 - 1e-6);
      head_s[i] = std::log(q / (1 - q));
    }
  }
  for (size_t k = 0; k != idx.size(); ++k) {
    int32_t i = idx[k];
    rows[k]["head_rel"] = IsFinite(head_s[i]) ? head_s[i] : 0.0;
    rows[k]["has_head"] = IsFinite(head_s[i]) ? 1.0 : 0.0;
    rows[k]["exp_long"] = lab[i] == "long" ? 1.0 : 0.0;
  }

  // ---- round-19 inputs (pronunciada/length_r19.py extra)
  std::vector<float> Fn;
  if (nE) {
    std::vector<float> mean(80, 0.0f);
    for (int32_t f = 0; f != nE; ++f) {
      for (int32_t k = 0; k != 80; ++k) mean[k] += fbank[static_cast<size_t>(f) * 80 + k];
    }
    for (float &m : mean) m /= static_cast<float>(nE);
    Fn.resize(static_cast<size_t>(nE) * 80);
    std::vector<float> sq(80);
    for (int32_t f = 0; f != nE; ++f) {
      for (int32_t k = 0; k != 80; ++k) {
        float v = fbank[static_cast<size_t>(f) * 80 + k] - mean[k];
        Fn[static_cast<size_t>(f) * 80 + k] = v;
        sq[k] = v * v;
      }
      float nrm = std::sqrt(SumF(sq.data(), 80)) + 1e-6f;
      for (int32_t k = 0; k != 80; ++k) Fn[static_cast<size_t>(f) * 80 + k] /= nrm;
    }
  }
  double sil2 = std::max(loud - 3.0 * kLn10, floor + 0.35 * (loud - floor));
  int32_t nW = t.words.size();
  std::vector<double> wdur(nW), wmor(nW);
  for (int32_t k = 0; k != nW; ++k) {
    const TargetWord &w = t.words[k];
    int64_t s0 = on[w.first_sound];
    int64_t s1 = w.end_sound < n ? on[w.end_sound] : ev.slots[w.end_sound - 1].end_frame;
    wdur[k] = std::max<int64_t>(2 * (s1 - s0), 1);
    wmor[k] = Morae(t, w);
  }
  double tot_d = SumPairwise(wdur), tot_m = SumPairwise(wmor);
  // posteriors with blank = <blk> or the word separator
  std::vector<float> lp(lpa, lpa + static_cast<size_t>(T) * V);
  for (int32_t f = 0; f != T; ++f) {
    float &b0 = lp[static_cast<size_t>(f) * V];
    float b3 = lp[static_cast<size_t>(f) * V + 3];
    b0 = static_cast<float>(LogAddExp(b0, b3));
  }
  for (size_t k = 0; k != idx.size(); ++k) {
    int32_t i = idx[k];
    std::map<std::string, double> &r = rows[k];
    const TargetSound &p = t.sounds[i];
    int32_t wk = p.word;
    double md = tot_m - wmor[wk] >= 3 ? (tot_d - wdur[wk]) / std::max(tot_m - wmor[wk], 1.0)
                                      : tot_d / std::max(tot_m, 1.0);
    md = std::max(md, 3.0);
    r["rate_loc"] = std::log(md);
    bool own_long = EndsWithColon(p.ipa) || IsGem(p.ipa) || p.ipa == "ttʃ" || p.ipa == "tts";
    r["word_ratio"] = std::log(wdur[wk] / (std::max(wmor[wk] - own_long, 1.0) * md));
    int64_t a = FbIndex(on[i]);
    int64_t b = i + 1 < n ? FbIndex(on[i + 1]) : a + 8;
    int64_t c = std::min<int64_t>(std::max<int64_t>(FloorDiv(a + b, 2), 0), std::max(nE - 1, 0));
    if (IsVowel(p.ipa)) {
      double v = 0.0;
      if (nE) {
        std::vector<float> ref_v(80, 0.0f);
        int64_t lo = std::max<int64_t>(c - 1, 0), hi = std::min<int64_t>(c + 2, nE);
        for (int64_t q = lo; q < hi; ++q) {
          for (int32_t d = 0; d != 80; ++d) ref_v[d] += Fn[q * 80 + d];
        }
        std::vector<float> sq(80);
        for (int32_t d = 0; d != 80; ++d) {
          ref_v[d] /= static_cast<float>(hi - lo);
          sq[d] = ref_v[d] * ref_v[d];
        }
        float nrm = std::sqrt(SumF(sq.data(), 80)) + 1e-6f;
        for (float &x : ref_v) x /= nrm;
        auto cosine = [&](int64_t q) {
          float acc = 0.0f;
          for (int32_t d = 0; d != 80; ++d) acc += Fn[q * 80 + d] * ref_v[d];
          return acc;
        };
        int64_t L = c, R = c;
        while (L - 1 >= 0 && cosine(L - 1) >= kCos && E[L - 1] >= sil2) --L;
        while (R + 1 < nE && cosine(R + 1) >= kCos && E[R + 1] >= sil2) ++R;
        v = std::log((R - L + 1) / md);
      }
      r["v_stable"] = v;
      r["c_dip"] = 0.0;
    } else {
      double d = 0.0;
      if (nE && i > 0 && i + 1 < n) {
        int64_t fp = FbIndex(on[i - 1]);
        int64_t pa = fp + FloorDiv(a - fp, 2);
        int64_t f2 = i + 2 < n ? FbIndex(on[i + 2]) : b + 8;
        int64_t nb = b + FloorDiv(std::max<int64_t>(f2 - b, 0), 2);
        pa = std::max<int64_t>(pa, 0);
        nb = std::min<int64_t>(nb, nE - 1);
        if (nb > pa) {
          double thr = std::min(E[pa], E[nb]) - kDipDb / 10.0 * kLn10;
          int32_t best = 0, cur = 0;
          for (int64_t q = pa; q <= nb; ++q) {
            cur = E[q] < thr ? cur + 1 : 0;
            best = std::max(best, cur);
          }
          d = std::log((best + 1) / md);
        }
      }
      r["v_stable"] = 0.0;
      r["c_dip"] = d;
    }
    // counterfactual: the long form against the short form on these frames
    double cf = 0.0;
    std::string tw = Twin(p.ipa);
    auto ids = [this](const std::string &s, std::vector<int32_t> *out) {
      for (const std::string &ch : Cp(s)) {
        auto it = token_id_.find(ch);
        if (it == token_id_.end()) return false;
        out->push_back(it->second);
      }
      return true;
    };
    std::vector<int32_t> probe_a, probe_b;
    if (!tw.empty() && ids(tw, &probe_a) && ids(p.ipa, &probe_b)) {
      int32_t j0 = std::max(i - 1, 0), j1 = std::min(i + 2, n);
      int32_t t0 = ev.slots[j0].start_frame;
      int32_t t1 = std::max(ev.slots[j1 - 1].end_frame, ev.slots[i].end_frame);
      if (t1 - t0 >= 2) {
        std::vector<int32_t> seq_a, seq_b;
        for (int32_t j = j0; j != j1; ++j) {
          ids(t.sounds[j].ipa, &seq_a);
          ids(j == i ? tw : t.sounds[j].ipa, &seq_b);
        }
        int32_t n_fr = std::max(0, std::min(t1, T) - std::max(t0, 0));
        if (n_fr >= static_cast<int32_t>(seq_a.size()) && n_fr >= static_cast<int32_t>(seq_b.size()) &&
            n_fr > 0) {
          double ba = BestPath(lp, V, t0, t0 + n_fr, seq_a);
          double bb = BestPath(lp, V, t0, t0 + n_fr, seq_b);
          cf = Clip(ba - bb, -30.0, 30.0);
        }
      }
    }
    r["cf_llr"] = own_long ? cf : -cf;
  }

  // ---- the trees: P(the sound's length matches its text)
  for (size_t k = 0; k != idx.size(); ++k) {
    const Trees &M = cls[k] == 'v' ? v_ : c_;
    std::vector<double> x;
    for (const std::string &f : M.features) x.push_back(rows[k].at(f));
    double z = M.Raw(x);
    res.expected[idx[k]] = lab[idx[k]];
    res.prob[idx[k]] = 1.0 / (1.0 + std::exp(-Clip(z, -30.0, 30.0)));
  }
  return res;
}

double LengthChannel::WordFactor(const std::vector<double> &probs, double s) const {
  double zmin = kInf;
  for (double p : probs) {
    double q = Clip(p, 1e-6, 1 - 1e-6);
    zmin = std::min(zmin, std::log(q / (1 - q)));
  }
  s = std::min(std::max(s, 0.0), 1.0);
  double knee = s <= 0.5 ? knee_[0] + (knee_[1] - knee_[0]) * 2 * s
                         : knee_[1] + (knee_[2] - knee_[1]) * (2 * s - 1);
  double t = std::min(std::max((knee - zmin) / width_, 0.0), 1.0);
  return 1.0 - (1.0 - floor_) * t;
}

// ---------------------------------------------------------------- word match

namespace {

using Toks = std::vector<std::string>;

// length marks dropped; a doubled symbol counts once
Toks ToToks(const std::string &s) {
  Toks k;
  for (const std::string &c : Cp(s)) {
    if (c == "ː") continue;
    if (!k.empty() && c == k.back()) continue;
    k.push_back(c);
  }
  return k;
}

using Cost = std::tuple<int32_t, int32_t, int32_t, int32_t>;  // total, ins, del, sub

// cheapest alignment of heard b against variant a
std::tuple<int32_t, int32_t, int32_t> Edit(const Toks &a, const Toks &b) {
  size_t n = a.size(), m = b.size();
  std::vector<std::vector<Cost>> D(n + 1, std::vector<Cost>(m + 1, Cost(0, 0, 0, 0)));
  for (size_t i = 0; i <= n; ++i) {
    for (size_t j = 0; j <= m; ++j) {
      if (i == 0 && j == 0) continue;
      bool have = false;
      Cost best;
      if (i && j) {
        const Cost &c = D[i - 1][j - 1];
        int32_t s = a[i - 1] != b[j - 1];
        best = Cost(std::get<0>(c) + s, std::get<1>(c), std::get<2>(c), std::get<3>(c) + s);
        have = true;
      }
      if (i) {
        const Cost &c = D[i - 1][j];
        Cost x(std::get<0>(c) + 1, std::get<1>(c), std::get<2>(c) + 1, std::get<3>(c));
        if (!have || x < best) best = x;
        have = true;
      }
      if (j) {
        const Cost &c = D[i][j - 1];
        Cost x(std::get<0>(c) + 1, std::get<1>(c) + 1, std::get<2>(c), std::get<3>(c));
        if (!have || x < best) best = x;
      }
      D[i][j] = best;
    }
  }
  const Cost &c = D[n][m];
  return {std::get<1>(c), std::get<2>(c), std::get<3>(c)};
}

}  // namespace

std::vector<int32_t> ExtraCounts(const Target &t, const Evidence &ev,
                                 const std::vector<std::string> &tokens) {
  static const std::map<std::string, std::string> kSplit = {
      {"tʃ", "tdʒ"}, {"tɕ", "tdʑ"}, {"ts", "tdz"}};
  const std::vector<FreeToken> &free = ev.free_tokens;
  std::vector<double> mids;
  for (const FreeToken &f : free) mids.push_back((f.start + f.end) / 2.0);
  int32_t nw = t.words.size();
  std::vector<std::pair<int32_t, int32_t>> spans(nw, {-1, -1});
  std::vector<char> has(nw, 0);
  for (int32_t k = 0; k != nw; ++k) {
    for (int32_t i = t.words[k].first_sound; i != t.words[k].end_sound; ++i) {
      const SlotEvidence &s = ev.slots[i];
      if (s.end_frame <= s.start_frame) continue;
      if (!has[k]) {
        spans[k] = {s.start_frame, s.end_frame};
        has[k] = 1;
      } else {
        spans[k].first = std::min(spans[k].first, s.start_frame);
        spans[k].second = std::max(spans[k].second, s.end_frame);
      }
    }
  }
  std::vector<int32_t> out(nw, 0);
  for (int32_t k = 0; k != nw; ++k) {
    if (!has[k]) continue;
    double a = -1e9, b = 1e9;
    for (int32_t j = k - 1; j >= 0; --j) {
      if (has[j]) {
        a = (spans[j].second + spans[k].first) / 2.0;
        break;
      }
    }
    for (int32_t j = k + 1; j < nw; ++j) {
      if (has[j]) {
        b = (spans[k].second + spans[j].first) / 2.0;
        break;
      }
    }
    std::string heard_s;
    for (size_t q = 0; q != free.size(); ++q) {
      if (a <= mids[q] && mids[q] < b && tokens[free[q].token] != "ː") heard_s += tokens[free[q].token];
    }
    Toks heard = ToToks(heard_s);
    // each sound: its canonical form or one of its alternatives
    std::vector<std::vector<Toks>> vars;
    for (int32_t i = t.words[k].first_sound; i != t.words[k].end_sound; ++i) {
      const TargetSound &p = t.sounds[i];
      std::vector<Toks> vs = {ToToks(p.ipa)};
      for (const auto &al : p.alts) vs.push_back(ToToks(al.first));
      size_t base = vs.size();
      for (size_t q = 0; q != base; ++q) {
        std::string joined;
        for (const std::string &c : vs[q]) joined += c;
        auto it = kSplit.find(joined);
        if (it != kSplit.end()) vs.push_back(ToToks(it->second));
      }
      std::sort(vs.begin(), vs.end());
      vs.erase(std::unique(vs.begin(), vs.end()), vs.end());
      vars.push_back(vs);
    }
    size_t n = vars.size(), m = heard.size();
    const Cost kInfCost(1 << 30, 0, 0, 0);
    std::vector<std::vector<Cost>> D(n + 1, std::vector<Cost>(m + 1, kInfCost));
    D[0][0] = Cost(0, 0, 0, 0);
    for (size_t j = 1; j <= m; ++j) D[0][j] = Cost(j, j, 0, 0);
    for (size_t i = 1; i <= n; ++i) {
      for (size_t j = 0; j <= m; ++j) {
        Cost best = kInfCost;
        for (size_t kk = j >= 3 ? j - 3 : 0; kk <= j; ++kk) {
          const Cost &c = D[i - 1][kk];
          if (std::get<0>(c) >= (1 << 30)) continue;
          Toks seg(heard.begin() + kk, heard.begin() + j);
          for (const Toks &v : vars[i - 1]) {
            auto e = Edit(v, seg);
            int32_t ins = std::get<0>(e), dl = std::get<1>(e), sb = std::get<2>(e);
            Cost x(std::get<0>(c) + ins + dl + sb, std::get<1>(c) + ins, std::get<2>(c) + dl,
                   std::get<3>(c) + sb);
            if (x < best) best = x;
          }
        }
        if (j) {
          const Cost &c = D[i][j - 1];
          if (std::get<0>(c) < (1 << 30)) {
            Cost x(std::get<0>(c) + 1, std::get<1>(c) + 1, std::get<2>(c), std::get<3>(c));
            if (x < best) best = x;
          }
        }
        D[i][j] = best;
      }
    }
    out[k] = std::get<1>(D[n][m]);
  }
  return out;
}

}  // namespace pronunciada
