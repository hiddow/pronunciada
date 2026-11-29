// pronunciada/csrc/pronunciation-delivery.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-delivery.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr double kFrameShift = 0.02;
constexpr double kPauseMinS = 0.2;
constexpr double kT0 = 0.03;   // start time of model frame 0
constexpr double kHop = 0.01;  // fbank and pitch frame hop
constexpr float kClipLevel = 0.99f;
constexpr double kOctaveJumpSt = 7.0;
constexpr double kFinalPitchS = 0.3;

struct Pause {
  int32_t a, b, before, after;  // frames [a, b), sound before, sound after
};

void Segments(const Evidence &ev, std::vector<std::pair<int32_t, int32_t>> *segs,
              std::vector<Pause> *pauses) {
  std::vector<int32_t> o;
  for (size_t i = 0; i != ev.slots.size(); ++i) {
    if (ev.slots[i].end_frame > ev.slots[i].start_frame) o.push_back(i);
  }
  if (o.empty()) return;
  std::stable_sort(o.begin(), o.end(), [&ev](int32_t x, int32_t y) {
    return ev.slots[x].start_frame < ev.slots[y].start_frame;
  });
  int32_t a = ev.slots[o[0]].start_frame, reach = ev.slots[o[0]].end_frame;
  int32_t last = o[0];
  for (size_t k = 1; k != o.size(); ++k) {
    int32_t i = o[k];
    int32_t s = ev.slots[i].start_frame, e = ev.slots[i].end_frame;
    if ((s - reach) * kFrameShift > kPauseMinS) {
      segs->emplace_back(a, reach);
      if (pauses) pauses->push_back({reach, s, last, i});
      a = s;
    }
    if (e >= reach) {
      reach = e;
      last = i;
    }
  }
  segs->emplace_back(a, reach);
}

double Mean(const std::vector<double> &x) {
  return x.empty() ? kNaN : SumPairwise(x) / x.size();
}

// np.std (population); NaN for an empty vector
double Std(const std::vector<double> &x) {
  if (x.empty()) return kNaN;
  double m = Mean(x);
  std::vector<double> d(x.size());
  for (size_t i = 0; i != x.size(); ++i) d[i] = (x[i] - m) * (x[i] - m);
  return std::sqrt(SumPairwise(d) / d.size());
}

// delivery._std: NaN below two values
double Std2(const std::vector<double> &x) { return x.size() >= 2 ? Std(x) : kNaN; }

// least-squares slope of y on t; NaN below three points
double Slope(const std::vector<double> &t, const std::vector<double> &y) {
  if (t.size() < 3) return kNaN;
  auto mm = std::minmax_element(t.begin(), t.end());
  if (*mm.second - *mm.first <= 0) return kNaN;
  double tm = Mean(t), ym = Mean(y);
  std::vector<double> num(t.size()), den(t.size());
  for (size_t i = 0; i != t.size(); ++i) {
    double tc = t[i] - tm;
    num[i] = tc * (y[i] - ym);
    den[i] = tc * tc;
  }
  return SumPairwise(num) / SumPairwise(den);
}

// 10 ms frames covered by the speech segments
std::vector<char> To10(int32_t n10, const std::vector<std::pair<int32_t, int32_t>> &segs) {
  std::vector<char> m(std::max(n10, 0), 0);
  for (const auto &s : segs) {
    int32_t a = std::max(2 * s.first + 3, 0);
    int32_t b = std::max(std::min(2 * s.second + 3, n10), 0);
    for (int32_t i = a; i < b; ++i) m[i] = 1;
  }
  return m;
}

// Levenshtein alignment -> (insertions, substitutions, deletions) along one
// optimal path; ties prefer substitution, then deletion
void EditOps(const std::vector<int32_t> &ref, const std::vector<int32_t> &hyp,
             int32_t *ins, int32_t *subs, int32_t *dels) {
  int32_t n = ref.size(), m = hyp.size();
  *ins = *subs = *dels = 0;
  if (n == 0 || m == 0) {
    *ins = m;
    *dels = n;
    return;
  }
  size_t W = m + 1;
  std::vector<int32_t> D(static_cast<size_t>(n + 1) * W);
  for (int32_t j = 0; j <= m; ++j) D[j] = j;
  for (int32_t i = 1; i <= n; ++i) {
    D[i * W] = i;
    for (int32_t j = 1; j <= m; ++j) {
      int32_t sub = D[(i - 1) * W + j - 1] + (hyp[j - 1] != ref[i - 1]);
      int32_t del = D[(i - 1) * W + j] + 1;
      int32_t in = D[i * W + j - 1] + 1;
      D[i * W + j] = std::min(std::min(sub, del), in);
    }
  }
  int32_t i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 &&
        D[i * W + j] == D[(i - 1) * W + j - 1] + (hyp[j - 1] != ref[i - 1])) {
      *subs += hyp[j - 1] != ref[i - 1];
      --i;
      --j;
    } else if (i > 0 && D[i * W + j] == D[(i - 1) * W + j] + 1) {
      ++*dels;
      --i;
    } else {
      ++*ins;
      --j;
    }
  }
}

}  // namespace

std::vector<std::pair<int32_t, int32_t>> SpeechSegments(const Evidence &ev) {
  std::vector<std::pair<int32_t, int32_t>> segs;
  Segments(ev, &segs, nullptr);
  return segs;
}

std::map<std::string, double> DeliveryFeatures(const DeliveryInput &in) {
  static const char *const kNames[] = {
      "v_int_mean", "v_int_std", "v_int_cv", "v_npvi", "w_rate_mean",
      "w_rate_std", "w_rate_min", "w_rate_max", "final_lengthening",
      "vowel_share", "pauses_per_word", "pause_mean_s", "pause_max_s",
      "pauses_in_word", "lead_sil_s", "trail_sil_s", "run_length",
      "phonation_ratio", "voiced_share", "f0_std_st", "f0_range_st",
      "f0_abs_slope", "f0_declination", "f0_final_slope", "f0_turns_per_s",
      "f0_word_mean_std", "f0_word_range_mean", "f0_jump_rate", "en_std_db",
      "en_range_db", "en_word_std_db", "en_speech_minus_pause_db",
      "clipped_share", "dec_ins_rate", "dec_sub_rate", "dec_del_rate",
      "dec_extra_in_pauses", "post_max_mean", "post_entropy_mean",
      "blank_share_speech", "f0_med_hz", "f0_p10_hz", "f0_p90_hz"};
  std::map<std::string, double> out;
  for (const char *k : kNames) out[k] = kNaN;
  const Target &target = *in.target;
  const Evidence &ev = *in.ev;
  const PitchTrack *trk = in.track;
  int32_t T = in.num_frames, V = in.vocab;
  double dur = in.num_samples / 16000.0;

  // ---- the speaker's pitch range (pronunciada/sentence_head.py f0_summary)
  if (trk) {
    std::vector<double> v;
    for (int32_t i = 0; i != trk->NumFrames(); ++i) {
      if (trk->voiced[i] && trk->f0[i] > 0) v.push_back(trk->f0[i]);
    }
    if (!v.empty()) {
      out["f0_med_hz"] = static_cast<float>(Median(v));
      out["f0_p10_hz"] = static_cast<float>(Quantile(v, 0.10));
      out["f0_p90_hz"] = static_cast<float>(Quantile(v, 0.90));
    }
  }

  if (in.num_samples) {
    int32_t c = 0;
    for (int32_t i = 0; i != in.num_samples; ++i) c += std::fabs(in.samples[i]) >= kClipLevel;
    out["clipped_share"] = static_cast<double>(c) / in.num_samples;
  }
  std::vector<std::pair<int32_t, int32_t>> segs;
  std::vector<Pause> pauses;
  Segments(ev, &segs, &pauses);
  int32_t n = target.sounds.size();
  if (segs.empty() || n == 0 || dur <= 0) return out;
  int32_t nw = target.words.size();
  int32_t first = segs.front().first, last = segs.back().second;
  double speech_frames = 0;
  for (const auto &s : segs) speech_frames += s.second - s.first;
  double speech_s = speech_frames * kFrameShift;
  double span_s = (last - first) * kFrameShift;
  auto ok = [&ev](int32_t i) { return ev.slots[i].end_frame > ev.slots[i].start_frame; };

  // ---- rhythm: intervals between vowel onsets, word rates
  std::vector<double> on;
  for (int32_t i = 0; i != n; ++i) {
    if (ok(i) && target.sounds[i].nucleus) on.push_back(ev.slots[i].start_frame);
  }
  std::sort(on.begin(), on.end());
  for (double &x : on) x = x * kFrameShift;
  if (on.size() >= 3) {
    std::vector<double> d;
    for (size_t i = 1; i != on.size(); ++i) {
      if (on[i] - on[i - 1] > 0) d.push_back(on[i] - on[i - 1]);
    }
    if (d.size() >= 2) {
      double mean = Mean(d), sd = Std(d);
      out["v_int_mean"] = mean;
      out["v_int_std"] = sd;
      out["v_int_cv"] = sd / std::max(mean, 1e-6);
      std::vector<double> pv;
      for (size_t i = 1; i != d.size(); ++i) {
        pv.push_back(std::fabs(d[i] - d[i - 1]) / ((d[i] + d[i - 1]) / 2));
      }
      out["v_npvi"] = 100.0 * Mean(pv);
    }
  }
  std::vector<double> w_on(nw, kNaN), w_end(nw, kNaN), w_np(nw, 0.0);
  for (int32_t k = 0; k != nw; ++k) {
    const TargetWord &w = target.words[k];
    w_np[k] = w.end_sound - w.first_sound;
    for (int32_t i = w.first_sound; i != w.end_sound; ++i) {
      if (!ok(i)) continue;
      double s = ev.slots[i].start_frame, e = ev.slots[i].end_frame;
      w_on[k] = w_on[k] == w_on[k] ? std::min(w_on[k], s) : s;
      w_end[k] = w_end[k] == w_end[k] ? std::max(w_end[k], e) : e;
    }
  }
  std::vector<int32_t> have;
  for (int32_t k = 0; k != nw; ++k) {
    if (IsFinite(w_on[k])) have.push_back(k);
  }
  if (!have.empty()) {
    // a word lasts from its onset to the next word's onset, but never across
    // a pause (then: to its own end)
    std::vector<double> wd(have.size()), rate(have.size());
    for (size_t q = 0; q != have.size(); ++q) {
      int32_t k = have[q];
      double nxt = q + 1 < have.size() ? w_on[have[q + 1]] : kNaN;
      double own = w_end[k];
      bool gap_pause = IsFinite(nxt) && (nxt - own) * kFrameShift > kPauseMinS;
      wd[q] = ((!IsFinite(nxt) || gap_pause ? own : nxt) - w_on[k]) * kFrameShift;
      wd[q] = std::max(wd[q], kFrameShift);
      rate[q] = w_np[k] / wd[q];
    }
    out["w_rate_mean"] = Mean(rate);
    out["w_rate_std"] = Std2(rate);
    out["w_rate_min"] = *std::min_element(rate.begin(), rate.end());
    out["w_rate_max"] = *std::max_element(rate.begin(), rate.end());
    if (have.size() >= 2) {
      std::vector<double> per;
      for (size_t q = 0; q != have.size(); ++q) {
        per.push_back(wd[q] / std::max(w_np[have[q]], 1.0));
      }
      double final = per.back();
      per.pop_back();
      out["final_lengthening"] = final / std::max(Median(per), 1e-6);
    }
  }
  double tot = 0, vow = 0;
  for (int32_t i = 0; i != n; ++i) {
    if (!ok(i)) continue;
    double len = ev.slots[i].end_frame - ev.slots[i].start_frame;
    tot += len;
    if (target.sounds[i].nucleus) vow += len;
  }
  out["vowel_share"] = tot > 0 ? vow / tot : kNaN;

  // ---- pauses
  std::vector<double> pl;
  double in_word = 0;
  for (const Pause &p : pauses) {
    pl.push_back((p.b - p.a) * kFrameShift);
    in_word += target.sounds[p.before].word == target.sounds[p.after].word;
  }
  out["pauses_per_word"] = static_cast<double>(pauses.size()) / std::max(nw, 1);
  out["pause_mean_s"] = pl.empty() ? 0.0 : Mean(pl);
  out["pause_max_s"] = pl.empty() ? 0.0 : *std::max_element(pl.begin(), pl.end());
  out["pauses_in_word"] = in_word;
  out["lead_sil_s"] = kT0 + first * kFrameShift;
  out["trail_sil_s"] = std::max(dur - (kT0 + last * kFrameShift), 0.0);
  out["run_length"] = nw / (pauses.size() - in_word + 1);
  out["phonation_ratio"] = span_s > 0 ? speech_s / span_s : kNaN;

  // ---- pitch
  if (trk) {
    int32_t n10 = trk->NumFrames();
    std::vector<char> sp10 = To10(n10, segs), vo(n10, 0);
    int32_t n_sp = 0, n_vo = 0;
    for (int32_t i = 0; i != n10; ++i) {
      vo[i] = sp10[i] && trk->voiced[i] && trk->f0[i] > 0;
      n_sp += sp10[i];
      n_vo += vo[i];
    }
    out["voiced_share"] = static_cast<double>(n_vo) / std::max(n_sp, 1);
    if (n_vo >= 5) {
      // semitones relative to the median
      std::vector<double> fv;
      for (int32_t i = 0; i != n10; ++i) {
        if (vo[i]) fv.push_back(trk->f0[i]);
      }
      double med = Median(fv);
      std::vector<double> st(n10, kNaN), sv, tv;
      for (int32_t i = 0; i != n10; ++i) {
        if (!vo[i]) continue;
        st[i] = 12.0 * std::log2(trk->f0[i] / med);
        sv.push_back(st[i]);
        tv.push_back(i * kHop + kHop / 2);
      }
      out["f0_std_st"] = Std(sv);
      out["f0_range_st"] = Quantile(sv, 0.95) - Quantile(sv, 0.05);
      std::vector<double> smooth;
      int32_t jumps = 0;
      for (int32_t i = 1; i != n10; ++i) {
        if (!(vo[i] && vo[i - 1])) continue;
        double d = st[i] - st[i - 1];
        if (std::fabs(d) > kOctaveJumpSt) {
          ++jumps;
        } else {
          smooth.push_back(std::fabs(d));
        }
      }
      out["f0_abs_slope"] = smooth.empty() ? kNaN : Mean(smooth) / kHop;
      out["f0_jump_rate"] = jumps / (n_vo * kHop);
      out["f0_declination"] = Slope(tv, sv);
      std::vector<double> ft, fs;
      for (size_t i = 0; i != tv.size(); ++i) {
        if (tv[i] >= tv.back() - kFinalPitchS) {
          ft.push_back(tv[i]);
          fs.push_back(sv[i]);
        }
      }
      out["f0_final_slope"] = Slope(ft, fs);
      // turning points of the 5-frame smoothed contour inside voiced runs
      int32_t turns = 0;
      int32_t i = 0;
      while (i < n10) {
        if (!vo[i]) {
          ++i;
          continue;
        }
        int32_t j = i;
        while (j < n10 && vo[j]) ++j;
        if (j - i >= 7) {
          std::vector<double> c, dd;
          for (int32_t k = i; k + 5 <= j; ++k) {
            double acc = 0.0;
            for (int32_t q = 0; q != 5; ++q) acc += st[k + q] * 0.2;
            c.push_back(acc);
          }
          for (size_t k = 1; k != c.size(); ++k) {
            double d = c[k] - c[k - 1];
            if (std::fabs(d) > 0.05) dd.push_back(d);
          }
          for (size_t k = 1; k < dd.size(); ++k) turns += (dd[k] > 0) != (dd[k - 1] > 0);
        }
        i = j;
      }
      out["f0_turns_per_s"] = turns / (n_vo * kHop);
      std::vector<double> wm, wr;
      for (int32_t k : have) {
        int32_t a10 = static_cast<int32_t>(2 * w_on[k] + 3);
        int32_t b10 = std::min(static_cast<int32_t>(2 * w_end[k] + 3), n10);
        std::vector<double> v;
        for (int32_t q = a10; q < b10; ++q) {
          if (vo[q]) v.push_back(st[q]);
        }
        if (v.size() >= 3) {
          wm.push_back(Mean(v));
          auto mm = std::minmax_element(v.begin(), v.end());
          wr.push_back(*mm.second - *mm.first);
        }
      }
      out["f0_word_mean_std"] = Std2(wm);
      out["f0_word_range_mean"] = wr.empty() ? kNaN : Mean(wr);
    }
  }

  // ---- loudness: frame energy in dB from the log-mel features
  if (in.num_fbank) {
    int32_t n10 = in.num_fbank;
    std::vector<double> en(n10), e(80);
    const double k = 10.0 / std::log(10.0);
    for (int32_t i = 0; i != n10; ++i) {
      const float *row = in.fbank + static_cast<size_t>(i) * 80;
      double mx = row[0];
      for (int32_t b = 1; b != 80; ++b) mx = std::max(mx, static_cast<double>(row[b]));
      for (int32_t b = 0; b != 80; ++b) e[b] = std::exp(row[b] - mx);
      en[i] = k * (mx + std::log(SumPairwise(e)));
    }
    std::vector<char> sp = To10(n10, segs);
    std::vector<double> es, rest;
    for (int32_t i = 0; i != n10; ++i) (sp[i] ? es : rest).push_back(en[i]);
    if (es.size() >= 5) {
      out["en_std_db"] = Std(es);
      out["en_range_db"] = Quantile(es, 0.95) - Quantile(es, 0.05);
      if (rest.size() >= 5) {
        out["en_speech_minus_pause_db"] = Median(es) - Median(rest);
      }
      std::vector<double> wm;
      for (int32_t kk : have) {
        int32_t a10 = static_cast<int32_t>(2 * w_on[kk] + 3);
        int32_t b10 = static_cast<int32_t>(2 * w_end[kk] + 3);
        if (b10 <= a10) continue;
        std::vector<double> v;
        for (int32_t q = a10; q < std::min(b10, n10); ++q) v.push_back(en[q]);
        wm.push_back(Mean(v));
      }
      out["en_word_std_db"] = Std2(wm);
    }
  }

  // ---- disfluency: what the recogniser decodes freely against the prompt
  std::vector<int32_t> ids(T);
  for (int32_t t = 0; t != T; ++t) {
    const float *row = in.log_probs + static_cast<size_t>(t) * V;
    ids[t] = static_cast<int32_t>(std::max_element(row, row + V) - row);
  }
  std::vector<int32_t> hyp, hyp_t, refids;
  for (int32_t t = 0; t != T; ++t) {
    if ((t == 0 || ids[t] != ids[t - 1]) && ids[t] >= 4) {
      hyp.push_back(ids[t]);
      hyp_t.push_back(t);
    }
  }
  for (const TargetSound &p : target.sounds) {
    for (const std::string &c : SplitUtf8(p.ipa)) refids.push_back(in.token_id->at(c));
  }
  int32_t ins = 0, subs = 0, dels = 0;
  EditOps(refids, hyp, &ins, &subs, &dels);
  double nr = std::max<size_t>(refids.size(), 1);
  out["dec_ins_rate"] = ins / nr;
  out["dec_sub_rate"] = subs / nr;
  out["dec_del_rate"] = dels / nr;
  std::vector<char> msk(T, 0);
  for (const auto &s : segs) {
    for (int32_t t = std::max(s.first, 0); t < std::min(s.second, T); ++t) msk[t] = 1;
  }
  int32_t extra = 0;
  for (int32_t t : hyp_t) extra += !msk[std::min(std::max(t, 0), std::max(T - 1, 0))];
  out["dec_extra_in_pauses"] = static_cast<double>(extra) / std::max(nw, 1);
  std::vector<double> pmax, ent, blank, row(V);
  for (int32_t t = 0; t != T; ++t) {
    if (!msk[t]) continue;
    const float *lp = in.log_probs + static_cast<size_t>(t) * V;
    double mx = 0.0;
    for (int32_t k = 0; k != V; ++k) {
      double L = lp[k], P = std::exp(L);
      mx = std::max(mx, P);
      row[k] = P * (P > 0 ? L : 0.0);
    }
    pmax.push_back(mx);
    ent.push_back(-SumPairwise(row));
    blank.push_back(ids[t] == 0 || ids[t] == 3 ? 1.0 : 0.0);
  }
  if (!pmax.empty()) {
    out["post_max_mean"] = Mean(pmax);
    out["post_entropy_mean"] = Mean(ent);
    out["blank_share_speech"] = Mean(blank);
  }
  return out;
}

void MeanFrames(const std::vector<float> &layer, int32_t dim, int32_t a,
                int32_t b, float *out) {
  std::fill(out, out + dim, 0.0f);
  for (int32_t t = a; t < b; ++t) {
    const float *row = &layer[static_cast<size_t>(t) * dim];
    for (int32_t c = 0; c != dim; ++c) out[c] += row[c];
  }
  float n = static_cast<float>(b - a);
  for (int32_t c = 0; c != dim; ++c) out[c] /= n;
}

void MeanStdFrames(const std::vector<float> &layer, int32_t dim,
                   const std::vector<int32_t> &frames, float *out) {
  std::fill(out, out + 2 * dim, 0.0f);
  float n = static_cast<float>(frames.size());
  for (int32_t t : frames) {
    const float *row = &layer[static_cast<size_t>(t) * dim];
    for (int32_t c = 0; c != dim; ++c) out[c] += row[c];
  }
  for (int32_t c = 0; c != dim; ++c) out[c] /= n;
  for (int32_t t : frames) {
    const float *row = &layer[static_cast<size_t>(t) * dim];
    for (int32_t c = 0; c != dim; ++c) {
      float d = row[c] - out[c];
      out[dim + c] += d * d;
    }
  }
  for (int32_t c = 0; c != dim; ++c) out[dim + c] = std::sqrt(out[dim + c] / n);
}

std::vector<float> PoolLayer(const std::vector<float> &layer, int32_t T,
                             int32_t dim,
                             const std::vector<std::pair<int32_t, int32_t>> &segs) {
  std::vector<char> m(T, 0);
  for (const auto &s : segs) {
    for (int32_t t = std::max(s.first, 0); t < std::min(s.second, T); ++t) m[t] = 1;
  }
  std::vector<int32_t> frames;
  for (int32_t t = 0; t != T; ++t) {
    if (m[t]) frames.push_back(t);
  }
  if (frames.size() < 2) {
    frames.resize(T);
    std::iota(frames.begin(), frames.end(), 0);
  }
  std::vector<float> out(2 * static_cast<size_t>(dim));
  MeanStdFrames(layer, dim, frames, out.data());
  return out;
}

std::vector<std::pair<int32_t, int32_t>> WordFrameSpans(const Target &target,
                                                        const Evidence &ev,
                                                        int32_t num_frames) {
  int32_t T = std::max(num_frames, 1);
  std::vector<std::pair<int32_t, int32_t>> out;
  for (const TargetWord &w : target.words) {
    int32_t lo = 0, hi = 0;
    bool any = false;
    for (int32_t i = w.first_sound; i != w.end_sound; ++i) {
      int32_t s = ev.slots[i].start_frame, e = ev.slots[i].end_frame;
      if (e <= s) continue;
      lo = any ? std::min(lo, s) : s;
      hi = any ? std::max(hi, e) : e;
      any = true;
    }
    if (!any) {
      int32_t c = w.end_sound > w.first_sound ? ev.slots[w.first_sound].start_frame : 0;
      lo = c - 1;
      hi = c + 1;
    }
    lo = std::min(std::max(lo, 0), T - 1);
    hi = std::min(std::max(hi, lo + 1), T);
    out.emplace_back(lo, hi);
  }
  return out;
}

std::vector<std::pair<int32_t, int32_t>> SoundWindows(const Evidence &ev,
                                                      int32_t T) {
  std::vector<std::pair<int32_t, int32_t>> out;
  for (const SlotEvidence &sl : ev.slots) {
    int32_t a = sl.start_frame, b = sl.end_frame;
    if (b <= a) {
      a = a - 1;
      b = a + 2;
    }
    a = std::max(a - 1, 0);
    b = std::min(b + 1, T);
    if (b <= a) {
      a = std::max(std::min(a, T - 1), 0);
      b = a + 1;
    }
    out.emplace_back(a, b);
  }
  return out;
}

}  // namespace pronunciada
