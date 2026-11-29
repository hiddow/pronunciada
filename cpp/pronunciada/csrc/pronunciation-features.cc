// pronunciada/csrc/pronunciation-features.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-features.h"

#include <algorithm>
#include <cmath>

#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr double kEps = 1e-8;
constexpr double kOmitLlrDel = -2.0;
constexpr double kFrameShift = 0.02;
constexpr double kMinCount = 30;
constexpr double kPauseMinS = 0.2;

const char *const kNeighbourStats[] = {
    "ws_min",           "ws_min2",          "wl_min",
    "ws_mean",          "ws_share_below",   "word_min_llr_sub",
    "word_sum_llr_sub", "word_mean_llr_del"};

double Mean(const double *x, size_t n) { return SumPairwise(x, n) / n; }

// Run codes 0, 1, ... of consecutive equal keys
std::vector<int32_t> Groups(const std::vector<double> &keys) {
  std::vector<int32_t> out(keys.size());
  int32_t c = -1;
  for (size_t i = 0; i != keys.size(); ++i) {
    if (i == 0 || keys[i] != keys[i - 1]) ++c;
    out[i] = c;
  }
  return out;
}

// Per group: sum of the finite values (in order, from 0) / their count
std::vector<double> GMean(const std::vector<double> &x,
                          const std::vector<int32_t> &g, int32_t n) {
  std::vector<double> s(n, 0.0), c(n, 0.0), out(n);
  for (size_t i = 0; i != x.size(); ++i) {
    bool ok = IsFinite(x[i]);
    s[g[i]] += ok ? x[i] : 0.0;
    c[g[i]] += ok ? 1.0 : 0.0;
  }
  for (int32_t k = 0; k != n; ++k) {
    out[k] = c[k] > 0 ? s[k] / std::max(c[k], 1.0) : kNaN;
  }
  return out;
}

std::vector<double> GMin(const std::vector<double> &x,
                         const std::vector<int32_t> &g, int32_t n) {
  std::vector<double> m(n, kInf);
  for (size_t i = 0; i != x.size(); ++i) {
    if (IsFinite(x[i]) && x[i] < m[g[i]]) m[g[i]] = x[i];
  }
  for (double &v : m) {
    if (!IsFinite(v)) v = kNaN;
  }
  return m;
}

// Per group the second-smallest finite value (the smallest for one value)
std::vector<double> GMin2(const std::vector<double> &x,
                          const std::vector<int32_t> &g, int32_t n) {
  std::vector<std::vector<double>> vals(n);
  for (size_t i = 0; i != x.size(); ++i) {
    vals[g[i]].push_back(IsFinite(x[i]) ? x[i] : kInf);
  }
  std::vector<double> out(n);
  for (int32_t k = 0; k != n; ++k) {
    std::vector<double> &vs = vals[k];
    std::sort(vs.begin(), vs.end());
    double m = (vs.size() > 1 && IsFinite(vs[1])) ? vs[1]
                                                  : (vs.empty() ? kInf : vs[0]);
    out[k] = IsFinite(m) ? m : kNaN;
  }
  return out;
}

std::vector<double> GSum(const std::vector<double> &x,
                         const std::vector<int32_t> &g, int32_t n) {
  std::vector<double> s(n, 0.0);
  for (size_t i = 0; i != x.size(); ++i) s[g[i]] += x[i];
  return s;
}

std::vector<double> Below0(const std::vector<double> &x) {
  std::vector<double> out(x.size());
  for (size_t i = 0; i != x.size(); ++i) out[i] = x[i] < 0 ? 1.0 : 0.0;
  return out;
}

std::vector<double> Broadcast(const std::vector<double> &per_group,
                              const std::vector<int32_t> &g) {
  std::vector<double> out(g.size());
  for (size_t i = 0; i != g.size(); ++i) out[i] = per_group[g[i]];
  return out;
}

void Lines(const Bundle &b, const char *name,
           std::unordered_set<std::string> *out) {
  for (const std::string &s : b.Lines(name)) out->insert(s);
}

}  // namespace

const std::vector<double> *Table::Num(const std::string &name) const {
  auto it = num.find(name);
  return it == num.end() ? nullptr : &it->second;
}

const std::vector<std::string> *Table::Text(const std::string &name) const {
  auto it = text.find(name);
  return it == text.end() ? nullptr : &it->second;
}

void PhoneClasses::Load(const Bundle &b) {
  Lines(b, "phones/vowels", &vowels_);
  Lines(b, "phones/stops", &stops_);
  Lines(b, "phones/fricatives", &fricatives_);
  Lines(b, "phones/nasals", &nasals_);
  Lines(b, "phones/liquids", &liquids_);
  Lines(b, "phones/affricates", &affricates_);
  Lines(b, "phones/modifiers", &modifiers_);
}

std::string PhoneClasses::BroadClass(const std::string &ipa) const {
  std::vector<std::string> cps = SplitUtf8(ipa);
  if (!cps.empty() && vowels_.count(cps[0])) return "vowel";
  std::vector<std::string> base;
  for (const std::string &c : cps) {
    if (!modifiers_.count(c)) base.push_back(c);
  }
  if (base.size() >= 2 && affricates_.count(base[0] + base[1])) {
    return "affricate";
  }
  std::string c = !base.empty() ? base[0] : (!cps.empty() ? cps[0] : "?");
  if (stops_.count(c)) return "stop";
  if (fricatives_.count(c)) return "fricative";
  if (nasals_.count(c)) return "nasal";
  if (liquids_.count(c)) return "liquid-glide";
  for (const std::string &x : base) {
    if (vowels_.count(x)) return "vowel";
  }
  return "fricative";
}

bool NativeStats::Load(const Bundle &b) {
  if (!b.Has("native/keys")) return false;
  std::vector<std::string> keys = b.Lines("native/keys");
  std::vector<double> count = b.Doubles("native/count");
  std::vector<double> mean = b.Doubles("native/mean");
  std::vector<double> sd = b.Doubles("native/std");
  for (size_t i = 0; i != keys.size(); ++i) {
    stats_[keys[i]] = {count[i], mean[i], sd[i]};
  }
  return true;
}

const NativeStats::Stat *NativeStats::Find(const std::string &key) const {
  auto it = stats_.find(key);
  if (it == stats_.end() || it->second.count < kMinCount) return nullptr;
  return &it->second;
}

double NativeStats::Z(const PhoneClasses &classes, const std::string &phone,
                      const std::string &position, const std::string &feature,
                      double value) const {
  const Stat *d = Find("P\t" + phone + "\t" + position + "\t" + feature);
  if (!d) d = Find("H\t" + phone + "\t" + feature);
  if (!d) d = Find("C\t" + classes.BroadClass(phone) + "\t" + feature);
  if (!d) {
    auto it = stats_.find("G\t" + feature);
    d = &it->second;
  }
  return (value - d->mean) / std::max(d->std, 1e-3);
}

Table PhoneTable(const float *lp, int32_t T, int32_t V, const Target &target,
                 const Evidence &ev, const FeatureContext &ctx, double dur) {
  int32_t n = static_cast<int32_t>(target.sounds.size());
  Table t;
  t.rows = n;
  if (n == 0) return t;
  const std::vector<std::string> &tokens = *ctx.tokens;
  auto col = [&t, n](const char *name) -> std::vector<double> & {
    auto &v = t.num[name];
    v.assign(n, kNaN);
    return v;
  };
  auto tcol = [&t, n](const char *name) -> std::vector<std::string> & {
    auto &v = t.text[name];
    v.assign(n, std::string());
    return v;
  };

  std::vector<double> s(n);
  for (int32_t i = 0; i != n; ++i) s[i] = ev.slots[i].llr_sub;

  // ---- utterance and word statistics of llr_sub
  double utt_mean = Mean(s.data(), n);
  double utt_median = Median(s);
  size_t nw = target.words.size();
  std::vector<double> wmean(nw), wmin(nw);
  for (size_t k = 0; k != nw; ++k) {
    int32_t a = target.words[k].first_sound, b = target.words[k].end_sound;
    wmean[k] = Mean(&s[a], b - a);
    wmin[k] = *std::min_element(s.begin() + a, s.begin() + b);
  }

  auto &c_word = col("word_index");
  auto &c_syl = col("syllable_index");
  auto &c_idx = col("phone_index");
  auto &c_nuc = col("is_nucleus");
  auto &c_stress = col("stress");
  auto &c_sub = col("llr_sub");
  auto &c_del = col("llr_del");
  auto &c_nf = col("n_frames");
  auto &c_peak = col("peak_post");
  auto &c_alt = col("alt_index");
  auto &c_start = col("start_frame");
  auto &c_end = col("end_frame");
  auto &c_spf = col("llr_sub_per_frame");
  auto &c_zsub = col("z_llr_sub");
  auto &c_zdel = col("z_llr_del");
  auto &c_znf = col("z_n_frames");
  auto &c_prev = col("prev_llr_sub");
  auto &c_next = col("next_llr_sub");
  auto &c_wmean = col("word_mean_llr_sub");
  auto &c_wmin = col("word_min_llr_sub");
  auto &t_phone = tcol("phone");
  auto &t_cls = tcol("cls");
  auto &t_pos = tcol("position");
  auto &t_heard = tcol("heard");
  auto &t_wtext = tcol("word_text");
  for (const char *k : {"utt_mean_llr_sub", "utt_median_llr_sub", "utt_dur",
                        "phones_per_s", "utt_n_phones"}) {
    col(k);
  }
  std::fill(t.num["utt_mean_llr_sub"].begin(), t.num["utt_mean_llr_sub"].end(),
            utt_mean);
  std::fill(t.num["utt_median_llr_sub"].begin(),
            t.num["utt_median_llr_sub"].end(), utt_median);
  std::fill(t.num["utt_dur"].begin(), t.num["utt_dur"].end(), dur);
  std::fill(t.num["phones_per_s"].begin(), t.num["phones_per_s"].end(),
            dur > 0 ? n / dur : kNaN);
  std::fill(t.num["utt_n_phones"].begin(), t.num["utt_n_phones"].end(), n);

  for (int32_t i = 0; i != n; ++i) {
    const TargetSound &p = target.sounds[i];
    const TargetWord &w = target.words[p.word];
    const SlotEvidence &e = ev.slots[i];
    std::string pos = (w.end_sound - w.first_sound == 1) ? "only"
                      : i == w.first_sound               ? "initial"
                      : i == w.end_sound - 1             ? "final"
                                                         : "medial";
    c_word[i] = p.word;
    c_syl[i] = p.syllable;
    c_idx[i] = i;
    c_nuc[i] = p.nucleus ? 1.0 : 0.0;
    int32_t stress = target.syllables[p.syllable].stress;
    c_stress[i] = stress < 0 ? kNaN : stress;
    c_sub[i] = s[i];
    c_del[i] = e.llr_del;
    c_nf[i] = e.n_frames;
    c_peak[i] = e.peak_post;
    c_alt[i] = e.alt_index;
    c_start[i] = e.start_frame;
    c_end[i] = e.end_frame;
    c_spf[i] = s[i] / std::max(e.n_frames, 1);
    t_phone[i] = p.ipa;
    t_cls[i] = ctx.classes->BroadClass(p.ipa);
    t_pos[i] = pos;
    t_heard[i] = e.heard;
    t_wtext[i] = w.text;
    if (ctx.native) {
      c_zsub[i] = ctx.native->Z(*ctx.classes, p.ipa, pos, "llr_sub", s[i]);
      c_zdel[i] = ctx.native->Z(*ctx.classes, p.ipa, pos, "llr_del", e.llr_del);
      c_znf[i] =
          ctx.native->Z(*ctx.classes, p.ipa, pos, "n_frames", e.n_frames);
    }
    c_prev[i] = i > 0 ? s[i - 1] : kNaN;
    c_next[i] = i + 1 < n ? s[i + 1] : kNaN;
    c_wmean[i] = wmean[p.word];
    c_wmin[i] = wmin[p.word];
  }

  // ---- posteriors over each sound's span, padded by one frame on each side
  auto &c_span = col("span_frames_padded");
  auto &c_blank = col("blank_mean");
  auto &c_ent = col("ent_nonblank");
  auto &c_dist = col("comp_dist");
  auto &t_comp_cls = tcol("comp_cls");
  const char *prefixes[2] = {"", "last_"};
  std::vector<double> *c_can_mean[2], *c_can_max[2], *c_comp_mean[2];
  std::vector<double> *c_comp_max[2], *c_ratio[2];
  std::vector<std::string> *t_comp_tok[2];
  for (int k = 0; k != 2; ++k) {
    std::string pre = prefixes[k];
    c_can_mean[k] = &col((pre + "can_mean").c_str());
    c_can_max[k] = &col((pre + "can_max").c_str());
    c_comp_mean[k] = &col((pre + "comp_mean").c_str());
    c_comp_max[k] = &col((pre + "comp_max").c_str());
    c_ratio[k] = &col((pre + "log_ratio_comp").c_str());
    t_comp_tok[k] = &tcol((pre + "comp_tok").c_str());
  }
  std::vector<double> W, m(V), mnb(V - 4), q(V - 4), mm;
  for (int32_t i = 0; i != n; ++i) {
    if (T == 0) {
      c_span[i] = 0;
      continue;
    }
    int32_t sf = ev.slots[i].start_frame, ef = ev.slots[i].end_frame;
    int32_t a = std::max(sf - 1, 0);
    int32_t b = std::min((ef <= sf ? sf : ef) + 1, T);
    if (b <= a) {
      a = std::max(T - 1, 0);
      b = T;
    }
    int32_t nfr = b - a;
    W.resize(static_cast<size_t>(nfr) * V);
    for (int32_t r = 0; r != nfr; ++r) {
      for (int32_t k = 0; k != V; ++k) {
        W[static_cast<size_t>(r) * V + k] = std::exp(
            static_cast<double>(lp[static_cast<size_t>(a + r) * V + k]));
      }
    }
    for (int32_t k = 0; k != V; ++k) {
      double acc = 0.0;
      for (int32_t r = 0; r != nfr; ++r) acc += W[static_cast<size_t>(r) * V + k];
      m[k] = acc / nfr;
    }
    for (int32_t k = 4; k != V; ++k) mnb[k - 4] = m[k];
    double tot = SumPairwise(mnb);
    double den = kEps > tot ? kEps : tot;
    for (size_t k = 0; k != mnb.size(); ++k) {
      double x = mnb[k] / den;
      q[k] = x * std::log(x + 1e-12);
    }
    c_span[i] = nfr;
    c_blank[i] = m[0] + m[3];
    c_ent[i] = -SumPairwise(q);

    std::vector<int32_t> ids;
    for (const std::string &ch : SplitUtf8(target.sounds[i].ipa)) {
      ids.push_back(ctx.token_id->at(ch));
    }
    // competitor: the best other sound over the span
    mm = mnb;
    for (int32_t k : ids) {
      if (k >= 4 && k < V) mm[k - 4] = -1.0;
    }
    int32_t best = 0;
    for (size_t k = 0; k != mm.size(); ++k) {
      if (mm[k] > mm[best]) best = static_cast<int32_t>(k);
    }
    int32_t c = 4 + best;
    auto col_max = [&](int32_t k) {
      double mx = W[k];
      for (int32_t r = 1; r < nfr; ++r) {
        mx = std::max(mx, W[static_cast<size_t>(r) * V + k]);
      }
      return mx;
    };
    for (int k = 0; k != 2; ++k) {
      if (k == 1 && ids.size() < 2) continue;  // no second token: stays NaN
      int32_t tid = k == 0 ? ids.front() : ids.back();
      (*c_can_mean[k])[i] = m[tid];
      (*c_can_max[k])[i] = col_max(tid);
      (*t_comp_tok[k])[i] = tokens[c];
      (*c_comp_mean[k])[i] = m[c];
      (*c_comp_max[k])[i] = col_max(c);
      (*c_ratio[k])[i] = std::log(m[tid] + kEps) - std::log(m[c] + kEps);
      if (k == 0) {
        c_dist[i] = tid == c ? 0.0
                             : static_cast<double>(
                                   (*ctx.dist)[static_cast<size_t>(tid) * V + c]);
        t_comp_cls[i] = ctx.classes->IsModifier(tokens[c])
                            ? "modifier"
                            : ctx.classes->BroadClass(tokens[c]);
      }
    }
  }

  // ---- derived columns
  auto &d_alt = col("alt_nonzero");
  auto &d_rel = col("llr_sub_rel");
  auto &d_has_last = col("has_last");
  auto &d_prev_del = col("prev_llr_del");
  auto &d_next_del = col("next_llr_del");
  auto &d_rel_word = col("llr_sub_rel_word");
  for (int32_t i = 0; i != n; ++i) {
    d_alt[i] = c_alt[i] != 0 ? 1.0 : 0.0;
    d_rel[i] = c_sub[i] - utt_median;
    d_has_last[i] = IsFinite((*c_can_mean[1])[i]) ? 1.0 : 0.0;
    d_prev_del[i] = i > 0 ? c_del[i - 1] : kNaN;
    d_next_del[i] = i + 1 < n ? c_del[i + 1] : kNaN;
    d_rel_word[i] = c_sub[i] - c_wmean[i];
  }
  t.num["is_nucleus_f"] = c_nuc;
  t.num["stress_f"] = c_stress;
  std::vector<int32_t> wg = Groups(c_word);
  int32_t ng = wg.back() + 1;
  std::vector<int32_t> g0(n, 0);
  std::vector<double> ones(n, 1.0);
  std::vector<double> del_neg = Below0(c_del);
  t.num["word_mean_llr_del"] = Broadcast(GMean(c_del, wg, ng), wg);
  t.num["word_min_llr_del"] = Broadcast(GMin(c_del, wg, ng), wg);
  t.num["word_n_phones"] = Broadcast(GSum(ones, wg, ng), wg);
  t.num["word_share_del"] = Broadcast(GMean(del_neg, wg, ng), wg);
  t.num["word_frames"] = Broadcast(GSum(c_nf, wg, ng), wg);
  t.num["utt_mean_llr_del"] = Broadcast(GMean(c_del, g0, 1), g0);
  t.num["utt_p10_llr_sub"] = std::vector<double>(n, Quantile(c_sub, 0.10));
  t.num["utt_share_del"] = Broadcast(GMean(del_neg, g0, 1), g0);
  std::vector<double> mz = GMean(c_zsub, g0, 1);
  t.num["utt_mean_z_llr_sub"] = Broadcast(mz, g0);
  auto &d_zrel = col("z_llr_sub_rel");
  for (int32_t i = 0; i != n; ++i) d_zrel[i] = c_zsub[i] - mz[0];
  t.num["utt_mean_peak_post"] = Broadcast(GMean(c_peak, g0, 1), g0);
  t.num["utt_mean_log_ratio_comp"] = Broadcast(GMean(*c_ratio[0], g0, 1), g0);
  return t;
}

Table WordTable(const Table &t, const std::vector<double> &sl,
                const std::vector<double> &ss, const std::vector<double> &sr) {
  const std::vector<double> &wi = t.num.at("word_index");
  const std::vector<double> &dl = t.num.at("llr_del");
  int32_t n = static_cast<int32_t>(sl.size());
  std::vector<int32_t> wg = Groups(wi);
  int32_t nw = n ? wg.back() + 1 : 0;
  std::vector<int32_t> first;
  for (int32_t i = 0; i != n; ++i) {
    if (i == 0 || wg[i] != wg[i - 1]) first.push_back(i);
  }
  std::vector<int32_t> g0(n, 0);
  Table w;
  w.rows = nw;
  auto pick = [&](const char *name) {
    const std::vector<double> &x = t.num.at(name);
    std::vector<double> out(nw);
    for (int32_t k = 0; k != nw; ++k) out[k] = x[first[k]];
    return out;
  };
  w.num["word_index"] = pick("word_index");
  auto &row = w.num["row"];
  for (int32_t i : first) row.push_back(i);
  w.num["wl_mean"] = GMean(sl, wg, nw);
  w.num["wl_min"] = GMin(sl, wg, nw);
  w.num["ws_mean"] = GMean(ss, wg, nw);
  w.num["ws_min"] = GMin(ss, wg, nw);
  w.num["wl_share_below"] = GMean(Below0(sl), wg, nw);
  w.num["ws_share_below"] = GMean(Below0(ss), wg, nw);
  w.num["wr_mean"] = GMean(sr, wg, nw);
  w.num["wr_min"] = GMin(sr, wg, nw);
  w.num["n_phones"] = GSum(std::vector<double>(n, 1.0), wg, nw);
  for (const char *c : {"word_mean_llr_sub", "word_min_llr_sub",
                        "word_mean_llr_del", "word_min_llr_del",
                        "word_share_del", "word_frames"}) {
    w.num[c] = pick(c);
  }
  std::vector<double> neg(n);
  for (int32_t i = 0; i != n; ++i) neg[i] = -dl[i];
  std::vector<double> mx = GMin(neg, wg, nw);
  auto &om = w.num["omitted_f"];
  om.resize(nw);
  for (int32_t k = 0; k != nw; ++k) om[k] = (-mx[k]) < kOmitLlrDel ? 1.0 : 0.0;
  w.num["utt_ws_mean"] = std::vector<double>(nw, GMean(ss, g0, 1)[0]);
  w.num["utt_wl_min"] = std::vector<double>(nw, GMin(sl, g0, 1)[0]);
  w.num["wl_min2"] = GMin2(sl, wg, nw);
  w.num["ws_min2"] = GMin2(ss, wg, nw);
  w.num["word_sum_llr_sub"] = GSum(t.num.at("llr_sub"), wg, nw);
  for (const char *c : kNeighbourStats) {
    const std::vector<double> x = w.num.at(c);
    std::string name = c;
    std::vector<double> prv(nw, kNaN), nxt(nw, kNaN), dp(nw), dn(nw);
    for (int32_t k = 0; k != nw; ++k) {
      if (k > 0) prv[k] = x[k - 1];
      if (k + 1 < nw) nxt[k] = x[k + 1];
      dp[k] = x[k] - prv[k];
      dn[k] = x[k] - nxt[k];
    }
    w.num["prev_" + name] = prv;
    w.num["next_" + name] = nxt;
    w.num["dprev_" + name] = dp;
    w.num["dnext_" + name] = dn;
  }
  auto &pf = w.num["word_pos_first"];
  auto &pl = w.num["word_pos_last"];
  pf.assign(nw, 0.0);
  pl.assign(nw, 0.0);
  if (nw) {
    pf[0] = 1.0;
    pl[nw - 1] = 1.0;
  }
  w.num["stress_prob"] = std::vector<double>(nw, kNaN);
  w.num["tone_prob"] = std::vector<double>(nw, kNaN);
  return w;
}

Table SentenceTable(const Table &t, const std::vector<double> &sl,
                    const std::vector<double> &ss,
                    const std::vector<double> &sr, const Table &w,
                    const std::vector<double> &wl,
                    const std::vector<double> &ws,
                    const std::vector<double> &wr, double dur) {
  std::vector<int32_t> g(sl.size(), 0), gw(wl.size(), 0);
  Table out;
  out.rows = 1;
  auto set = [&out](const char *name, double v) { out.num[name] = {v}; };
  set("w_len_mean", GMean(wl, gw, 1)[0]);
  set("w_len_min", GMin(wl, gw, 1)[0]);
  set("w_len_min2", GMin2(wl, gw, 1)[0]);
  set("w_str_min2", GMin2(ws, gw, 1)[0]);
  set("w_str_mean", GMean(ws, gw, 1)[0]);
  set("w_str_min", GMin(ws, gw, 1)[0]);
  set("w_len_share_below", GMean(Below0(wl), gw, 1)[0]);
  set("w_str_share_below", GMean(Below0(ws), gw, 1)[0]);
  set("w_reg_mean", GMean(wr, gw, 1)[0]);
  set("w_reg_min", GMin(wr, gw, 1)[0]);
  set("s_len_mean", GMean(sl, g, 1)[0]);
  set("s_len_min", GMin(sl, g, 1)[0]);
  set("s_str_mean", GMean(ss, g, 1)[0]);
  set("s_str_p10", ss.empty() ? kNaN : Quantile(ss, 0.10));
  set("s_len_share_below", GMean(Below0(sl), g, 1)[0]);
  set("s_str_share_below", GMean(Below0(ss), g, 1)[0]);
  set("s_reg_mean", GMean(sr, g, 1)[0]);
  set("completeness", 1.0 - GMean(w.num.at("omitted_f"), gw, 1)[0]);
  set("n_words", static_cast<double>(wl.size()));
  set("mean_llr_sub", GMean(t.num.at("llr_sub"), g, 1)[0]);
  set("mean_z_llr_sub", GMean(t.num.at("z_llr_sub"), g, 1)[0]);
  set("share_del", GMean(Below0(t.num.at("llr_del")), g, 1)[0]);

  // pacing from the sounds' spans: speaking rate, pauses, share of speech
  const std::vector<double> &sf = t.num.at("start_frame");
  const std::vector<double> &ef = t.num.at("end_frame");
  std::vector<std::pair<int64_t, int64_t>> spans;
  for (size_t i = 0; i != sf.size(); ++i) {
    if (ef[i] > sf[i]) {
      spans.emplace_back(static_cast<int64_t>(sf[i]),
                         static_cast<int64_t>(ef[i]));
    }
  }
  double rate = 0.0, n_pauses = 0.0, pause_total = 0.0, share = 0.0;
  if (!spans.empty() && dur > 0) {
    std::stable_sort(spans.begin(), spans.end(),
                     [](const auto &a, const auto &b) { return a.first < b.first; });
    std::vector<double> gaps;
    int64_t reach = spans[0].second, lo = spans[0].first, hi = spans[0].second;
    for (size_t i = 1; i != spans.size(); ++i) {
      double gap = (spans[i].first - reach) * kFrameShift;
      if (gap > kPauseMinS) gaps.push_back(gap);
      reach = std::max(reach, spans[i].second);
      lo = std::min(lo, spans[i].first);
      hi = std::max(hi, spans[i].second);
    }
    double span = (hi - lo) * kFrameShift;
    double gsum = SumPairwise(gaps);
    double speech = std::max(span - gsum, kFrameShift);
    rate = spans.size() / speech;
    n_pauses = static_cast<double>(gaps.size());
    pause_total = gsum;
    share = std::min(speech / dur, 1.0);
  }
  set("articulation_rate", rate);
  set("n_pauses", n_pauses);
  set("pause_total_s", pause_total);
  set("speech_share", share);
  return out;
}

}  // namespace pronunciada
