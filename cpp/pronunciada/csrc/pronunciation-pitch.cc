// pronunciada/csrc/pronunciation-pitch.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-pitch.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr int32_t kFs = 8000;       // internal rate of the tracker
constexpr int32_t kWin = 320;       // 40 ms at 8 kHz
constexpr int32_t kHop = 80;        // 10 ms at 8 kHz
constexpr int32_t kCandidates = 4;  // per frame
constexpr double kFmin = 50.0;
constexpr double kFmax = 600.0;
constexpr double kOctaveCost = 0.03;  // per octave below fmax
constexpr double kVoiceD0 = 0.60;     // d' at which P(voiced) = 0.5
constexpr double kVoiceDs = 0.07;
constexpr double kEnergyDb0 = -56.0;
constexpr double kEnergyDs = 4.0;
constexpr double kJumpCost = 12.0;   // per octave between consecutive frames
constexpr double kSwitchCost = 2.0;  // voiced <-> unvoiced
constexpr double kLocalScale = 25.0;
constexpr int32_t kPad = 6;  // a syllable window may extend this far
constexpr int32_t kRegHalf = 75;

// NumPy's pairwise summation, float32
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

float MeanF(const std::vector<float> &x) {
  return SumF(x.data(), x.size()) / static_cast<float>(x.size());
}

// np.std of a float32 vector
float StdF(const std::vector<float> &x, float mean) {
  std::vector<float> d(x.size());
  for (size_t i = 0; i != x.size(); ++i) {
    float v = x[i] - mean;
    d[i] = v * v;
  }
  return std::sqrt(SumF(d.data(), d.size()) / static_cast<float>(d.size()));
}

float ClipF(float x, float lo, float hi) { return std::min(std::max(x, lo), hi); }

// ((p[3:-1] - p[1:-3]) + 2 * (p[4:] - p[:-4])) / 10 on the edge-padded column
std::vector<float> Delta(const std::vector<float> &feats, int32_t T, int32_t col) {
  auto at = [&](int32_t i) {
    return feats[static_cast<size_t>(std::min(std::max(i, 0), T - 1)) *
                     kNumPitchFeatures + col];
  };
  std::vector<float> out(T);
  for (int32_t i = 0; i != T; ++i) {
    out[i] = ((at(i + 1) - at(i - 1)) + 2.0f * (at(i + 2) - at(i - 2))) / 10.0f;
  }
  return out;
}

// 16 kHz -> 8 kHz: scipy.signal.resample_poly(x, 1, 2)
std::vector<float> Downsample(const float *x, int32_t n,
                              const std::vector<double> &taps, int32_t skip) {
  int32_t n_out = (n + 1) / 2;
  int32_t K = static_cast<int32_t>(taps.size());
  std::vector<float> y(n_out);
  for (int32_t i = 0; i != n_out; ++i) {
    // y[i] = sum_q taps[K - 1 - q] * x[(i + skip) * 2 - K + 1 + q]
    int32_t base = (i + skip) * 2 - K + 1;
    double acc = 0.0;
    for (int32_t q = 0; q != K; ++q) {
      int32_t j = base + q;
      if (j >= 0 && j < n) acc += taps[K - 1 - q] * static_cast<double>(x[j]);
    }
    y[i] = static_cast<float>(acc);
  }
  return y;
}

}  // namespace

PitchTrack TrackPitch(const float *samples, int32_t n,
                      const std::vector<double> &taps, int32_t skip) {
  PitchTrack tr;
  int32_t T = (n + 80) / 160;
  if (T == 0) return tr;
  std::vector<float> x = Downsample(samples, n, taps, skip);
  float mean = MeanF(x);
  for (float &v : x) v -= mean;

  const int32_t lmin = std::max(2, static_cast<int32_t>(std::floor(kFs / kFmax)));
  const int32_t lmax = static_cast<int32_t>(std::ceil(kFs / kFmin));
  const int32_t L = lmax + 2;
  const int32_t length = kWin + L;
  // frame i starts at 80 i - 120 (it is centred on the 10 ms grid)
  const int32_t left = kWin / 2 - 40;
  int32_t need = (T - 1) * kHop + length;
  std::vector<float> pad(static_cast<size_t>(need) + left + 1, 0.0f);
  int32_t nn = std::min(static_cast<int32_t>(x.size()), need);
  std::copy(x.begin(), x.begin() + nn, pad.begin() + left);
  // running energy
  std::vector<double> C(pad.size() + 1, 0.0);
  for (size_t k = 0; k != pad.size(); ++k) {
    double v = pad[k];
    C[k + 1] = C[k] + v * v;
  }

  const int32_t K = kCandidates;
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> ccost(static_cast<size_t>(T) * K), cfreq(ccost.size());
  std::vector<double> best_val(T), edb(T);
  std::vector<double> d(L + 1), dn(L + 1), cost(L - 1), val(L - 1), tau_f(L - 1);
  std::vector<int32_t> order(L - 1);
  for (int32_t i = 0; i != T; ++i) {
    const float *fr = &pad[static_cast<size_t>(i) * kHop];
    int32_t start = i * kHop;
    double e0 = C[start + kWin] - C[start];
    // YIN difference d(tau) = sum_j (a_j - b_{j + tau})^2 over a 40 ms
    // window, from the cross-correlation r and the running energy
    d[0] = 0.0;
    for (int32_t tau = 1; tau <= L; ++tau) {
      double r = 0.0;
      for (int32_t j = 0; j != kWin; ++j) {
        r += static_cast<double>(fr[j]) * static_cast<double>(fr[j + tau]);
      }
      // production computes r with a single-precision FFT
      double rf = static_cast<double>(static_cast<float>(r));
      double et = C[start + tau + kWin] - C[start + tau];
      d[tau] = std::max(e0 + et - 2.0 * rf, 0.0);
    }
    // Note on flat frames. A frame of constant signal (digital silence, after
    // the mean of the recording is removed) has d = 0 at every lag, so it has
    // no minimum and is unvoiced here. Production computes the correlation
    // with a single-precision FFT; its rounding noise then decides the minima
    // and with them the voicing probability and sometimes a spurious pitch,
    // which no other FFT reproduces (results/cpp_parity_zh.md).
    // cumulative mean normalised difference
    dn[0] = 1.0;
    double cs = 0.0;
    for (int32_t tau = 1; tau <= L; ++tau) {
      cs += d[tau];
      dn[tau] = d[tau] * tau / std::max(cs, 1e-12);
    }
    // local minima inside the lag range, with parabolic interpolation
    for (int32_t lag = 1; lag != L; ++lag) {
      double y0 = dn[lag - 1], y1 = dn[lag], y2 = dn[lag + 1];
      bool is_min = y1 <= y0 && y1 < y2 && lag >= lmin && lag <= lmax;
      double den = y0 - 2 * y1 + y2;
      double off = std::fabs(den) > 1e-12 ? 0.5 * (y0 - y2) / den : 0.0;
      off = std::min(std::max(off, -0.5), 0.5);
      val[lag - 1] = y1 - 0.25 * (y0 - y2) * off;
      tau_f[lag - 1] = lag + off;
      cost[lag - 1] =
          is_min ? std::min(std::max(val[lag - 1], 0.0), 2.0) +
                       kOctaveCost * std::log2(std::max(tau_f[lag - 1], 1.0) /
                                               (kFs / kFmax))
                 : inf;
    }
    // the K deepest minima
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(),
                      [&cost](int32_t a, int32_t b) {
                        return cost[a] < cost[b] || (cost[a] == cost[b] && a < b);
                      });
    double best = inf;
    for (int32_t k = 0; k != K; ++k) {
      int32_t j = order[k];
      bool valid = std::isfinite(cost[j]);
      ccost[static_cast<size_t>(i) * K + k] = valid ? cost[j] : inf;
      cfreq[static_cast<size_t>(i) * K + k] = valid ? kFs / tau_f[j] : 100.0;
      best = std::min(best, valid ? val[j] : 1.0);
    }
    best_val[i] = best;
    edb[i] = 10 * std::log10(e0 / kWin + 1e-10);
  }
  double ref = Quantile(edb, 0.95);
  for (double &v : edb) v -= ref;

  // voicing probability from the best d' and the frame energy
  std::vector<double> pv(T);
  for (int32_t i = 0; i != T; ++i) {
    double ez = (edb[i] - kEnergyDb0) / kEnergyDs;
    double z = (kVoiceD0 - best_val[i]) / kVoiceDs + ez;
    z = std::min(z, ez + 3.0);  // very quiet frames stay unvoiced
    pv[i] = 1.0 / (1.0 + std::exp(-std::min(std::max(z, -30.0), 30.0)));
  }

  // Viterbi over {K candidates, unvoiced}: a jump cost per octave between
  // voiced frames, a switch cost between voiced and unvoiced
  const int32_t S = K + 1;
  std::vector<double> em(static_cast<size_t>(T) * S), lf(static_cast<size_t>(T) * K);
  for (int32_t i = 0; i != T; ++i) {
    double lv = std::log(pv[i] + 1e-6);
    for (int32_t k = 0; k != K; ++k) {
      double c = ccost[static_cast<size_t>(i) * K + k];
      em[static_cast<size_t>(i) * S + k] =
          (std::isfinite(c) ? kLocalScale * c : 1e4) - lv;
      lf[static_cast<size_t>(i) * K + k] =
          std::log2(cfreq[static_cast<size_t>(i) * K + k]);
    }
    em[static_cast<size_t>(i) * S + K] = -std::log(1 - pv[i] + 1e-6);
  }
  std::vector<int32_t> back(static_cast<size_t>(T) * S, 0);
  std::vector<double> acc(em.begin(), em.begin() + S), next(S);
  for (int32_t t = 1; t != T; ++t) {
    for (int32_t j = 0; j != S; ++j) {
      double best = inf;
      int32_t arg = 0;
      for (int32_t p = 0; p != S; ++p) {
        double tr_cost;
        if (p == K && j == K) {
          tr_cost = 0.0;
        } else if (p < K && j < K) {
          tr_cost = kJumpCost * std::fabs(lf[static_cast<size_t>(t - 1) * K + p] -
                                          lf[static_cast<size_t>(t) * K + j]);
        } else {
          tr_cost = kSwitchCost;
        }
        double tot = tr_cost + acc[p];
        if (tot < best) {
          best = tot;
          arg = p;
        }
      }
      back[static_cast<size_t>(t) * S + j] = arg;
      next[j] = best + em[static_cast<size_t>(t) * S + j];
    }
    acc.swap(next);
  }
  std::vector<int32_t> path(T);
  path[T - 1] = static_cast<int32_t>(std::min_element(acc.begin(), acc.end()) -
                                     acc.begin());
  for (int32_t t = T - 1; t > 0; --t) {
    path[t - 1] = back[static_cast<size_t>(t) * S + path[t]];
  }

  tr.f0.assign(T, 0.0f);
  tr.voiced.assign(T, 0);
  tr.voicing.resize(T);
  tr.energy_db.resize(T);
  for (int32_t i = 0; i != T; ++i) {
    if (path[i] < K) {
      tr.voiced[i] = 1;
      tr.f0[i] = static_cast<float>(cfreq[static_cast<size_t>(i) * K + path[i]]);
    }
    tr.voicing[i] = static_cast<float>(pv[i]);
    tr.energy_db[i] = static_cast<float>(edb[i]);
  }
  return tr;
}

std::vector<float> PitchFrameFeatures(const PitchTrack &tr) {
  int32_t T = tr.NumFrames();
  std::vector<float> out(static_cast<size_t>(T) * kNumPitchFeatures, 0.0f);
  if (T == 0) return out;
  // log-F0, z-scored over the voiced frames, interpolated through the rest
  std::vector<int32_t> idx;
  std::vector<float> lfv;
  for (int32_t i = 0; i != T; ++i) {
    if (tr.voiced[i] && tr.f0[i] > 0) {
      idx.push_back(i);
      lfv.push_back(std::log(std::max(tr.f0[i], 1.0f)));
    }
  }
  if (idx.size() >= 5) {
    float mu = MeanF(lfv);
    float sd = std::max(StdF(lfv, mu), 0.05f);
    for (float &v : lfv) v = (v - mu) / sd;
    size_t j = 0;  // idx[j] <= i < idx[j + 1]
    for (int32_t i = 0; i != T; ++i) {
      double v;
      if (i <= idx.front()) {
        v = lfv.front();
      } else if (i >= idx.back()) {
        v = lfv.back();
      } else {
        while (idx[j + 1] <= i) ++j;
        if (idx[j] == i) {
          v = lfv[j];
        } else {
          double slope = (static_cast<double>(lfv[j + 1]) - lfv[j]) /
                         (idx[j + 1] - idx[j]);
          v = std::fma(slope, static_cast<double>(i - idx[j]),
                       static_cast<double>(lfv[j]));
        }
      }
      out[static_cast<size_t>(i) * kNumPitchFeatures] =
          ClipF(static_cast<float>(v), -5.0f, 5.0f);
    }
  }
  // log-energy, z-scored over the frames above -50 dB
  std::vector<float> loud;
  for (float e : tr.energy_db) {
    if (e > -50.0f) loud.push_back(e);
  }
  const std::vector<float> &basis = loud.size() >= 5 ? loud : tr.energy_db;
  float mu = MeanF(basis);
  float sd = std::max(StdF(basis, mu), 1.0f);
  for (int32_t i = 0; i != T; ++i) {
    float *o = &out[static_cast<size_t>(i) * kNumPitchFeatures];
    o[1] = tr.voicing[i];
    o[2] = ClipF((tr.energy_db[i] - mu) / sd, -5.0f, 5.0f);
  }
  std::vector<float> d0 = Delta(out, T, 0), d2 = Delta(out, T, 2);
  for (int32_t i = 0; i != T; ++i) {
    float *o = &out[static_cast<size_t>(i) * kNumPitchFeatures];
    o[3] = d0[i] * 5.0f;
    o[4] = d2[i] * 5.0f;
  }
  return out;
}

std::vector<float> RegisterFeatures(const std::vector<float> &feats, int32_t T) {
  std::vector<float> out(static_cast<size_t>(T) * 2, 0.0f);
  if (T == 0) return out;
  // centred moving sums over +-kRegHalf frames, from cumulative sums
  std::vector<double> cn(T + 1, 0.0), cd(T + 1, 0.0);
  for (int32_t i = 0; i != T; ++i) {
    const float *f = &feats[static_cast<size_t>(i) * kNumPitchFeatures];
    double w = std::min(std::max(f[1], 0.0f), 1.0f);
    cn[i + 1] = cn[i] + f[0] * w;
    cd[i + 1] = cd[i] + w;
  }
  for (int32_t i = 0; i != T; ++i) {
    int32_t hi = std::min(i + kRegHalf + 1, T), lo = std::max(i - kRegHalf, 0);
    double num = cn[hi] - cn[lo], den = cd[hi] - cd[lo];
    double reg = den > 1.0 ? num / std::max(den, 1e-6) : 0.0;
    double lf0 = feats[static_cast<size_t>(i) * kNumPitchFeatures];
    out[static_cast<size_t>(i) * 2] =
        static_cast<float>(std::min(std::max(lf0 - reg, -5.0), 5.0));
    out[static_cast<size_t>(i) * 2 + 1] =
        static_cast<float>(std::min(std::max(reg, -5.0), 5.0));
  }
  return out;
}

std::vector<float> LowMelFeatures(const float *samples, int32_t n, int32_t T,
                                  const std::vector<float> &bank,
                                  int32_t num_bins,
                                  const std::vector<float> &window) {
  const int32_t kFrame = 400, kShift = 160, kFft = 512;
  int32_t cols = static_cast<int32_t>(bank.size()) / num_bins;
  std::vector<float> out(static_cast<size_t>(T) * cols, 0.0f);
  if (T == 0) return out;
  // frame i is the 25 ms window centred at 0.01 i + 0.005 s
  std::vector<float> pad(static_cast<size_t>(kShift) * (T - 1) + kFrame, 0.0f);
  const int32_t left = 200 - 80;
  int32_t len = std::max(0, std::min(n, static_cast<int32_t>(pad.size()) - left));
  std::copy(samples, samples + len, pad.begin() + left);
  // cos / sin of the first num_bins bins of a 512-point transform
  std::vector<double> cs(static_cast<size_t>(num_bins) * kFrame), sn(cs.size());
  const double kTwoPi = 6.283185307179586;
  for (int32_t k = 0; k != num_bins; ++k) {
    for (int32_t j = 0; j != kFrame; ++j) {
      double a = kTwoPi * k * j / kFft;
      cs[static_cast<size_t>(k) * kFrame + j] = std::cos(a);
      sn[static_cast<size_t>(k) * kFrame + j] = std::sin(a);
    }
  }
  std::vector<float> fr(kFrame), pre(kFrame), lm(out.size());
  std::vector<float> pw(num_bins), e(T), row(cols);
  for (int32_t i = 0; i != T; ++i) {
    std::copy(pad.begin() + static_cast<size_t>(i) * kShift,
              pad.begin() + static_cast<size_t>(i) * kShift + kFrame, fr.begin());
    float mean = SumF(fr.data(), kFrame) / kFrame;  // DC removed
    for (float &v : fr) v -= mean;
    pre[0] = fr[0] * 0.03f;  // pre-emphasis 0.97
    for (int32_t j = 1; j != kFrame; ++j) pre[j] = fr[j] - 0.97f * fr[j - 1];
    for (int32_t j = 0; j != kFrame; ++j) pre[j] *= window[j];
    for (int32_t k = 0; k != num_bins; ++k) {
      double re = 0.0, im = 0.0;
      const double *c = &cs[static_cast<size_t>(k) * kFrame];
      const double *s = &sn[static_cast<size_t>(k) * kFrame];
      for (int32_t j = 0; j != kFrame; ++j) {
        re += pre[j] * c[j];
        im -= pre[j] * s[j];
      }
      float ref = static_cast<float>(re), imf = static_cast<float>(im);
      pw[k] = ref * ref + imf * imf;
    }
    for (int32_t b = 0; b != cols; ++b) {
      double acc = 0.0;
      for (int32_t k = 0; k != num_bins; ++k) {
        acc += static_cast<double>(pw[k]) * bank[static_cast<size_t>(k) * cols + b];
      }
      row[b] = std::log(std::max(static_cast<float>(acc), 1e-10f));
      lm[static_cast<size_t>(i) * cols + b] = row[b];
    }
    e[i] = SumF(row.data(), cols) / cols;
  }
  // the per-bin mean over the louder frames is removed
  std::vector<double> es(e.begin(), e.end());
  float thr = static_cast<float>(Quantile(es, 0.3));
  std::vector<int32_t> loud;
  for (int32_t i = 0; i != T; ++i) {
    if (e[i] > thr) loud.push_back(i);
  }
  if (loud.size() < 5) {
    loud.resize(T);
    std::iota(loud.begin(), loud.end(), 0);
  }
  for (int32_t b = 0; b != cols; ++b) {
    float acc = 0.0f;
    for (int32_t i : loud) acc += lm[static_cast<size_t>(i) * cols + b];
    float mu = acc / static_cast<float>(loud.size());
    for (int32_t i = 0; i != T; ++i) {
      float v = (lm[static_cast<size_t>(i) * cols + b] - mu) / 4.0f;
      out[static_cast<size_t>(i) * cols + b] = ClipF(v, -5.0f, 5.0f);
    }
  }
  return out;
}

std::vector<SyllableWindow> SyllableWindows(const Target &target,
                                            const Evidence &ev, int32_t T) {
  int32_t n = static_cast<int32_t>(target.syllables.size());
  std::vector<int32_t> ts(n, -1), te(n, -1), ns(n, -1), ne(n, -1);
  for (int32_t si = 0; si != n; ++si) {
    const TargetSyllable &s = target.syllables[si];
    for (int32_t pi = s.first_sound; pi != s.end_sound; ++pi) {
      int32_t a = ev.slots[pi].start_frame, b = ev.slots[pi].end_frame;
      if (b <= a) continue;
      a = 2 * a + 3;
      b = 2 * b + 3;
      ts[si] = ts[si] < 0 ? a : std::min(ts[si], a);
      te[si] = std::max(te[si], b);
      if (target.sounds[pi].nucleus) {
        ns[si] = a;
        ne[si] = b;
      }
    }
  }
  // syllables without any aligned sound: placed between their neighbours
  std::vector<int32_t> have;
  for (int32_t si = 0; si != n; ++si) {
    if (ts[si] >= 0) have.push_back(si);
  }
  std::vector<int32_t> ts0 = ts, te0 = te;
  for (int32_t si = 0; si != n; ++si) {
    if (ts0[si] >= 0) continue;
    int32_t prv = -1, nxt = -1;
    for (int32_t h : have) {
      if (h < si) prv = h;
      if (h > si && nxt < 0) nxt = h;
    }
    int32_t a = prv >= 0 ? te0[prv] : (nxt >= 0 ? ts0[nxt] : 0);
    int32_t b = nxt >= 0 ? ts0[nxt] : a;
    ts[si] = te[si] = b >= a ? std::min(a, b) : a;
  }
  auto clip = [T](int32_t v) { return std::min(std::max(v, 0), T); };
  for (int32_t si = 0; si != n; ++si) {
    ts[si] = clip(ts[si]);
    te[si] = clip(te[si]);
  }
  std::vector<SyllableWindow> out(n);
  for (int32_t si = 0; si != n; ++si) {
    int32_t lo = ts[si] - kPad, hi = te[si] + kPad;
    if (si > 0) lo = std::max(lo, (te[si - 1] + ts[si] + 1) / 2);
    if (si + 1 < n) hi = std::min(hi, (te[si] + ts[si + 1]) / 2);
    lo = clip(lo);
    hi = clip(std::max(hi, lo + 1));
    if (hi <= lo) lo = std::max(0, hi - 1);
    int32_t a = ns[si] >= 0 ? ns[si] : lo;
    int32_t b = ns[si] >= 0 ? ne[si] : hi;
    a = std::max(a, lo);
    b = std::min(std::max(b, a + 1), hi);
    if (b <= a) {
      a = lo;
      b = hi;
    }
    out[si] = {lo, hi, a, b, ts[si], te[si]};
  }
  return out;
}

void ContextInput(const std::vector<float> &feats, int32_t T, int32_t dim,
                  const std::vector<SyllableWindow> &wins, int32_t i,
                  int32_t L, float *x) {
  const int32_t kF = kNumPitchFeatures;
  int32_t width = dim + kNumContextMasks;
  std::fill(x, x + static_cast<size_t>(L) * width, 0.0f);
  int32_t count = static_cast<int32_t>(wins.size());
  const SyllableWindow &w = wins[i];
  int32_t a = i > 0 ? wins[i - 1].start : std::max(0, w.start - 15);
  int32_t b = i + 1 < count ? wins[i + 1].end : std::min(T, w.end + 15);
  a = std::min(a, w.start);
  b = std::max(b, w.end);
  if (b - a > L) {
    // too long: cropped around the target syllable
    int32_t c = (w.start + w.end) / 2;
    a = std::max(a, std::min(c - L / 2, b - L));
    b = a + L;
  }
  int32_t n = std::max(0, std::min(b, T) - a);
  for (int32_t r = 0; r != n; ++r) {
    const float *f = &feats[static_cast<size_t>(a + r) * dim];
    float *o = x + static_cast<size_t>(r) * width;
    std::copy(f, f + kF, o);
    std::copy(f + kF, f + dim, o + kF + kNumContextMasks);
    o[kF + 4] = 1.0f;  // valid
  }
  auto mark = [&](int32_t s, int32_t e, int32_t col) {
    s = std::max(0, s - a);
    e = std::max(0, std::min(e, a + n) - a);
    for (int32_t r = s; r < e; ++r) x[static_cast<size_t>(r) * width + col] = 1.0f;
  };
  mark(w.start, w.end, kF);          // the target syllable
  mark(w.nuc_start, w.nuc_end, kF + 1);  // its nucleus
  if (i > 0) mark(wins[i - 1].start, wins[i - 1].end, kF + 2);
  if (i + 1 < count) mark(wins[i + 1].start, wins[i + 1].end, kF + 3);
}

}  // namespace pronunciada
