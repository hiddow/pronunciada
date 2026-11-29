// pronunciada/csrc/pronunciation-lang-identity.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-lang-identity.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

const std::set<std::string> kVowels = {
    "a", "e", "i", "o", "u", "y", "æ", "ø", "œ", "ɐ", "ɑ", "ɒ", "ɔ", "ɘ", "ə", "ɛ",
    "ɜ", "ɞ", "ɤ", "ɨ", "ɪ", "ɯ", "ɵ", "ɶ", "ʉ", "ʊ", "ʌ", "ʏ"};

bool IsVowel(const std::string &ipa) {
  std::vector<std::string> cp = SplitUtf8(ipa);
  return !cp.empty() && kVowels.count(cp[0]);
}

std::string Join(const std::vector<std::string> &cp, size_t from, size_t to) {
  std::string s;
  for (size_t i = from; i < to && i < cp.size(); ++i) s += cp[i];
  return s;
}

bool EndsWith(const std::string &s, const std::string &end) {
  return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0;
}

// ---------------------------------------------------------------- German

const std::map<std::string, std::string> kDeRVowel = {
    {"eːɐ", "eː"}, {"iːɐ", "iː"}, {"uːɐ", "uː"}, {"oːɐ", "oː"}, {"yːɐ", "yː"},
    {"øːɐ", "øː"}, {"ɛːɐ", "ɛː"}, {"aːɐ", "ɑː"}, {"ɑːɐ", "ɑː"}};
const std::set<std::string> kDeSkip = {"ʀ", "ʁ", "r", "ɾ", "ə", "ɐ", "ʔ"};
const std::map<std::string, std::string> kDeMerge = {
    {"z", "s"}, {"x", "ç"}, {"aɪ", "ai"}, {"aʊ", "au"}, {"aː", "ɑː"}};
const std::map<std::string, std::string> kDeDevoice = {
    {"b", "p"}, {"d", "t"}, {"g", "k"}, {"v", "f"}, {"z", "s"}, {"ʒ", "ʃ"}};

std::string Map(const std::map<std::string, std::string> &m, const std::string &k) {
  auto it = m.find(k);
  return it == m.end() ? k : it->second;
}

std::vector<std::string> GermanClasses(const Target &t) {
  std::vector<std::string> out;
  for (size_t i = 0; i != t.sounds.size(); ++i) {
    const TargetSound &p = t.sounds[i];
    std::string ipa = p.ipa;
    bool last = static_cast<int32_t>(i) == t.words[p.word].end_sound - 1;
    if (kDeSkip.count(ipa)) {
      out.push_back("");
      continue;
    }
    if (p.nucleus) {
      ipa = Map(kDeRVowel, ipa);
      if (EndsWith(ipa, "ɐ")) {
        out.push_back("");
        continue;
      }
      if (last && (ipa == "eː" || ipa == "e") && t.syllables[p.syllable].stress != 1) {
        out.push_back("");  // unstressed final -e: a schwa
        continue;
      }
      out.push_back(Map(kDeMerge, ipa));
      continue;
    }
    if (last) ipa = Map(kDeDevoice, ipa);
    out.push_back(Map(kDeMerge, ipa));
  }
  return out;
}

// ---------------------------------------------------------------- Korean

const char *const kJamoV = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ";

// the vowel jamo of a precomposed Hangul syllable ("" otherwise)
std::string HangulVowel(const std::string &text) {
  std::vector<std::string> cp = SplitUtf8(text);
  if (cp.empty()) return "";
  const std::string &c = cp[0];
  if (c.size() != 3) return "";
  uint32_t code = ((c[0] & 0x0F) << 12) | ((c[1] & 0x3F) << 6) | (c[2] & 0x3F);
  if (code < 0xAC00 || code >= 0xAC00 + 11172) return "";
  int32_t o = code - 0xAC00;
  std::vector<std::string> v = SplitUtf8(kJamoV);
  return v[(o % 588) / 28];
}

const std::map<std::string, std::string> kKoVowel = {
    {"ㅏ", "a"}, {"ㅑ", "a"}, {"ㅘ", "a"}, {"ㅓ", "ʌ"}, {"ㅕ", "ʌ"}, {"ㅝ", "ʌ"},
    {"ㅗ", "o"}, {"ㅛ", "o"}, {"ㅜ", "u"}, {"ㅠ", "u"}, {"ㅡ", "ɯ"}, {"ㅣ", "i"},
    {"ㅟ", "i"}, {"ㅐ", "e"}, {"ㅒ", "e"}, {"ㅔ", "e"}, {"ㅖ", "e"}, {"ㅙ", "e"},
    {"ㅚ", "e"}, {"ㅞ", "e"}};
const std::map<std::string, std::string> kKoPlain = {
    {"b", "p"}, {"d", "t"}, {"g", "k"}, {"dʒ", "tʃ"}, {"ɾ", "r"}, {"l", "r"}, {"ʃ", "s"}};
const std::map<std::string, std::string> kKoCoda = {
    {"k", "k"}, {"n", "n"}, {"t", "t"}, {"l", "l"}, {"m", "m"}, {"p", "p"}, {"ŋ", "ŋ"}};
const std::map<std::string, std::set<std::string>> kKoRealised = {
    {"a", {"a"}}, {"ʌ", {"ɔ"}}, {"o", {"o", "u"}}, {"u", {"u"}},
    {"ɯ", {"ɯ", "ə", "u", "e"}}, {"i", {"i"}}, {"e", {"e"}}};
const std::map<std::string, std::string> kKoIpaVowel = {
    {"a", "a"}, {"ɐ", "a"}, {"ɑ", "a"}, {"ɔ", "ʌ"}, {"ʌ", "ʌ"}, {"o", "o"}, {"u", "u"},
    {"ɯ", "ɯ"}, {"ə", "ɯ"}, {"ɨ", "ɯ"}, {"i", "i"}, {"e", "e"}, {"ɛ", "e"}};

std::vector<std::string> KoreanClasses(const Target &t) {
  std::vector<std::string> out;
  for (size_t i = 0; i != t.sounds.size(); ++i) {
    const TargetSound &p = t.sounds[i];
    const TargetSyllable &syl = t.syllables[p.syllable];
    int32_t nuc = -1;
    for (int32_t k = syl.first_sound; k != syl.end_sound; ++k) {
      if (t.sounds[k].nucleus) {
        nuc = k;
        break;
      }
    }
    const std::string &ipa = p.ipa;
    if (p.nucleus) {
      if (SplitUtf8(ipa).size() != 1) {
        out.push_back("");
        continue;
      }
      std::string v = HangulVowel(syl.text);
      if (v == "ㅢ") {
        out.push_back("");  // ㅢ (i / ɯi / e readings) is not judged
        continue;
      }
      auto sp = kKoVowel.find(v);
      if (sp != kKoVowel.end() && kKoRealised.at(sp->second).count(ipa)) {
        out.push_back(sp->second);
      } else {
        auto it = kKoIpaVowel.find(ipa);
        out.push_back(it == kKoIpaVowel.end() ? "" : it->second);
      }
    } else if (ipa == "j" || ipa == "w") {
      out.push_back(ipa);
    } else if (nuc >= 0 && static_cast<int32_t>(i) > nuc) {
      auto it = kKoCoda.find(ipa);
      out.push_back(it == kKoCoda.end() ? "" : it->second + "_");
    } else {
      bool asp = EndsWith(ipa, "ʰ");
      std::string base = asp ? ipa.substr(0, ipa.size() - std::string("ʰ").size()) : ipa;
      base = Map(kKoPlain, base);
      static const std::set<std::string> ok = {"k", "t", "p", "tʃ", "s", "h", "n", "m", "r"};
      if (!ok.count(base)) {
        out.push_back("");
        continue;
      }
      out.push_back(base + (asp ? "ʰ" : p.tense == 1 ? "*" : ""));
    }
  }
  return out;
}

// coda / final (the word's last syllable, words of 2+) / initial / medial
std::vector<std::string> KoreanPositions(const Target &t) {
  std::vector<std::string> out;
  for (size_t i = 0; i != t.sounds.size(); ++i) {
    const TargetSound &p = t.sounds[i];
    const TargetWord &w = t.words[p.word];
    const TargetSyllable &syl = t.syllables[p.syllable];
    int32_t nuc = -1;
    for (int32_t k = syl.first_sound; k != syl.end_sound; ++k) {
      if (t.sounds[k].nucleus) {
        nuc = k;
        break;
      }
    }
    if (nuc >= 0 && static_cast<int32_t>(i) > nuc) {
      out.push_back("coda");
    } else if (p.syllable == w.end_syllable - 1 && w.end_syllable - w.first_syllable > 1) {
      out.push_back("final");
    } else if (p.syllable == w.first_syllable) {
      out.push_back("initial");
    } else {
      out.push_back("medial");
    }
  }
  return out;
}

// ---------------------------------------------------------------- Japanese

const std::map<std::string, std::string> kJaMap = {
    {"ɯ", "u"}, {"dz", "z"}, {"ʒ", "dʒ"}, {"ɾ", "r"}, {"ç", "h"}, {"ɸ", "f"}};

std::vector<std::string> JapaneseClasses(const Target &t) {
  std::vector<std::string> out;
  for (const TargetSound &p : t.sounds) {
    std::vector<std::string> cp = SplitUtf8(p.ipa);
    if (p.nucleus && IsVowel(p.ipa)) {
      std::string base = Map(kJaMap, cp[0]);
      size_t plain = 0;
      for (const std::string &c : cp) plain += c != "ː";
      if (std::string("aiueo").find(base) == std::string::npos || base.size() != 1 || plain != 1) {
        out.push_back("");
        continue;
      }
      out.push_back(base + (cp.back() == "ː" ? "ː" : ""));
      continue;
    }
    if (p.nucleus) {
      out.push_back("N");
      continue;
    }
    std::string ip = p.ipa;
    bool gem = false;
    if (cp.size() >= 2 && cp[0] == cp[1]) {
      ip = Join(cp, 1, cp.size());
      gem = true;
    } else if (ip == "ttʃ" || ip == "tts") {
      ip = Join(cp, 1, cp.size());
      gem = true;
    }
    out.push_back(Map(kJaMap, ip) + (gem ? "ː" : ""));
  }
  return out;
}

void Softmax(std::vector<float> *z) {
  float m = *std::max_element(z->begin(), z->end());
  float sum = 0.0f;
  for (float &v : *z) {
    v = std::exp(v - m);
    sum += v;
  }
  for (float &v : *z) v /= sum;
}

}  // namespace

bool LangIdentity::Load(const Bundle &b, const std::string &lang) {
  if (!b.Has("lang_id/classes")) return false;
  lang_ = lang;
  classes_ = b.Lines("lang_id/classes");
  for (size_t j = 0; j != classes_.size(); ++j) index_[classes_[j]] = j;
  mu_ = b.Floats("lang_id/mu");
  sd_ = b.Floats("lang_id/sd");
  if (b.Has("lang_id/W1")) {
    w1_ = b.Floats("lang_id/W1");
    b1_ = b.Floats("lang_id/b1");
    w2_ = b.Floats("lang_id/W2");
    b2_ = b.Floats("lang_id/b2");
  } else {
    w_ = b.Floats("lang_id/W");
    b_ = b.Floats("lang_id/b");
  }
  if (b.Has("lang_id/offset_classes")) {
    std::vector<std::string> oc = b.Lines("lang_id/offset_classes");
    std::vector<double> ov = b.Doubles("lang_id/offset");
    for (size_t k = 0; k != oc.size(); ++k) offset_[oc[k]] = ov[k];
  }
  if (b.Has("lang_id/knee")) {
    knee_ = b.Doubles("lang_id/knee");
    width_ = b.Scalar("lang_id/width");
    floor_ = b.Scalar("lang_id/floor");
  }
  if (b.Has("lang_id/coef")) {
    coef_ = b.Doubles("lang_id/coef");
    cap_up_ = b.Scalar("lang_id/cap_up");
    ins_c_ = b.Scalar("lang_id/ins_c");
    no_raise_below_ = b.Scalar("lang_id/no_raise_below");
    std::vector<std::string> tk = b.Lines("lang_id/thr_keys");
    std::vector<double> tv = b.Doubles("lang_id/thr");
    for (size_t k = 0; k != tk.size(); ++k) thr_[tk[k]] = tv[k];
  }
  return true;
}

std::vector<std::string> LangIdentity::Classes(const Target &target) const {
  if (lang_ == "de") return GermanClasses(target);
  if (lang_ == "ko") return KoreanClasses(target);
  return JapaneseClasses(target);
}

void LangIdentity::Evidence(const Target &target, const SoundVectors &sv,
                            std::vector<double> *s,
                            std::vector<std::string> *cls) const {
  int32_t n = target.sounds.size();
  *cls = Classes(target);
  s->assign(n, kNaN);
  int32_t nc = classes_.size(), d = sv.dim, in = 2 * d;
  bool mlp = !w1_.empty();
  int32_t hidden = mlp ? static_cast<int32_t>(b1_.size()) : 0;
  std::vector<float> x(in), h(hidden), z(nc);
  for (int32_t i = 0; i != n; ++i) {
    auto it = index_.find((*cls)[i]);
    if ((*cls)[i].empty() || it == index_.end()) continue;
    for (int32_t k = 0; k != in; ++k) {
      float v = k < d ? sv.V(i)[k] : sv.C(i)[k - d];
      x[k] = (v - mu_[k]) / sd_[k];
    }
    std::vector<double> az(nc, 0.0);
    if (mlp) {
      std::vector<double> acc(hidden, 0.0);
      for (int32_t k = 0; k != in; ++k) {
        double xv = x[k];
        const float *w = &w1_[static_cast<size_t>(k) * hidden];
        for (int32_t q = 0; q != hidden; ++q) acc[q] += xv * w[q];
      }
      for (int32_t q = 0; q != hidden; ++q) {
        float a = static_cast<float>(acc[q]) + b1_[q];
        h[q] = 0.5f * a * (1.0f + std::tanh(0.7978845608f * (a + 0.044715f * a * a * a)));
      }
      for (int32_t q = 0; q != hidden; ++q) {
        double hv = h[q];
        const float *w = &w2_[static_cast<size_t>(q) * nc];
        for (int32_t j = 0; j != nc; ++j) az[j] += hv * w[j];
      }
      for (int32_t j = 0; j != nc; ++j) z[j] = static_cast<float>(az[j]) + b2_[j];
    } else {
      for (int32_t k = 0; k != in; ++k) {
        double xv = x[k];
        const float *w = &w_[static_cast<size_t>(k) * nc];
        for (int32_t j = 0; j != nc; ++j) az[j] += xv * w[j];
      }
      for (int32_t j = 0; j != nc; ++j) z[j] = static_cast<float>(az[j]) + b_[j];
    }
    Softmax(&z);
    auto lg = [](float p) { return std::log(std::min(std::max(p, 1e-9f), 1.0f)); };
    int32_t j = it->second;
    float best = -INFINITY;
    for (int32_t q = 0; q != nc; ++q) {
      if (q != j) best = std::max(best, lg(z[q]));
    }
    float v = lg(z[j]) - best;
    auto off = offset_.find((*cls)[i]);
    if (lang_ == "ko") {
      (*s)[i] = v;  // in single precision, as production
    } else {
      (*s)[i] = static_cast<double>(v) - (off == offset_.end() ? 0.0 : off->second);
    }
  }
}

bool LangIdentity::KneeFactor(const std::vector<double> &s_word, double st,
                              double *factor) const {
  double m = kInf;
  for (double x : s_word) {
    if (IsFinite(x)) m = std::min(m, x);
  }
  if (m == kInf || knee_.empty()) return false;
  st = std::min(std::max(st, 0.0), 1.0);
  double k = st <= 0.5 ? knee_[0] + (knee_[1] - knee_[0]) * 2 * st
                       : knee_[1] + (knee_[2] - knee_[1]) * (2 * st - 1);
  double t = std::min(std::max((k - m) / width_, 0.0), 1.0);
  *factor = 1.0 - (1.0 - floor_) * t;
  return true;
}

std::vector<double> LangIdentity::KoreanDeltas(const Target &t, const pronunciada::Evidence &ev,
                                               const std::vector<double> &s_raw,
                                               const std::vector<std::string> &cls) const {
  int32_t n = t.sounds.size();
  std::vector<std::string> pos = KoreanPositions(t);
  std::vector<double> s(n, kNaN);
  for (int32_t i = 0; i != n; ++i) {
    if (cls[i].empty()) continue;
    auto it = thr_.find(cls[i] + "|" + pos[i]);
    if (it == thr_.end()) it = thr_.find(cls[i] + "|*");
    s[i] = s_raw[i] - (it == thr_.end() ? 0.0 : it->second);
  }
  std::vector<double> fr;
  for (const SlotEvidence &sl : ev.slots) {
    if (sl.n_frames > 0) fr.push_back(sl.n_frames);
  }
  double rate = fr.empty() ? 3.0 : Median(fr);
  std::vector<double> out(t.words.size(), 0.0);
  for (size_t j = 0; j != t.words.size(); ++j) {
    int32_t a = t.words[j].first_sound, b = t.words[j].end_sound;
    if (b <= a) continue;
    std::vector<double> v;
    for (int32_t i = a; i != b; ++i) {
      if (IsFinite(s[i])) v.push_back(s[i]);
    }
    double smin = v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
    // extra-sound evidence at the word's boundaries and inside it
    double insm = 0.0;
    bool any = false;
    double mn = kInf;
    for (int32_t k = a - 1; k < b; ++k) {
      if (k < 0 || k >= static_cast<int32_t>(ev.llr_ins.size())) continue;
      if (IsFinite(ev.llr_ins[k])) {
        mn = std::min(mn, ev.llr_ins[k]);
        any = true;
      }
    }
    if (any) insm = Clip(mn, -40.0, 0.0);
    double dmin = kInf;
    int32_t st = ev.slots[a].start_frame, en = ev.slots[a].end_frame;
    for (int32_t i = a; i != b; ++i) {
      dmin = std::min(dmin, ev.slots[i].llr_del);
      st = std::min(st, ev.slots[i].start_frame);
      en = std::max(en, ev.slots[i].end_frame);
    }
    double delm = Clip(dmin, -40.0, 40.0);
    double dur = std::log(std::max(en - st, 1) / ((b - a) * rate));
    std::vector<double> clipped, neg;
    for (double x : v) {
      clipped.push_back(Clip(x, -10.0, 10.0));
      neg.push_back(Clip(-x, 0.0, 1.0));
    }
    double x[8] = {std::min(smin, 0.0), std::min(smin + 4.0, 0.0),
                   v.empty() ? 0.0 : SumPairwise(clipped) / clipped.size(),
                   SumPairwise(neg), std::min(insm + ins_c_, 0.0), std::min(delm, 0.0),
                   std::fabs(dur), 1.0};
    double z = 0.0;
    for (int k = 0; k != 8; ++k) z += x[k] * coef_[k];
    out[j] = std::min(z, cap_up_);
    if (IsFinite(no_raise_below_) && smin < no_raise_below_) out[j] = std::min(out[j], 0.0);
  }
  return out;
}

}  // namespace pronunciada
