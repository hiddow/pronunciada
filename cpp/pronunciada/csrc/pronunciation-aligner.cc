// pronunciada/csrc/pronunciation-aligner.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-aligner.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr double kLogFloor = -1.0e6;      // stand-in for log(0) in the output
constexpr double kImpossibleLlr = -1.0e3;  // every llr when nothing fits
constexpr double kWildFloor = -50.0;
constexpr int32_t kNonSpeech = 4;  // token ids 0..3 are not sounds

// Emission table: [T][V + 2]; columns 0..V-1 the token log-posteriors,
// V = blank (<blk> or the word marker), V + 1 = wildcard (any other token).
struct Emissions {
  int32_t T = 0;
  int32_t C = 0;  // V + 2
  std::vector<double> tab;

  double At(int32_t t, int32_t col) const { return tab[t * C + col]; }
};

Emissions EmissionTable(const float *lp, int32_t T, int32_t V) {
  Emissions e;
  e.T = T;
  e.C = V + 2;
  e.tab.resize(static_cast<size_t>(T) * e.C);
  std::vector<double> nb(V - 2);
  for (int32_t t = 0; t != T; ++t) {
    double *r = &e.tab[static_cast<size_t>(t) * e.C];
    for (int32_t k = 0; k != V; ++k) r[k] = lp[static_cast<size_t>(t) * V + k];
    nb[0] = r[1];
    nb[1] = r[2];
    for (int32_t k = 4; k != V; ++k) nb[k - 2] = r[k];
    double m = MaxList(nb);
    double s = 0.0;
    for (double x : nb) s += std::exp(x - m);
    double wild = m + std::log(s);
    r[V] = LogAddExp(r[0], r[3]);
    r[V + 1] = Maximum(wild, kWildFloor);
  }
  return e;
}

std::vector<int32_t> Columns(const Lattice &lat, int32_t V) {
  std::vector<int32_t> cols(lat.lab.size());
  for (size_t s = 0; s != cols.size(); ++s) {
    int32_t l = lat.lab[s];
    cols[s] = l == kBlankLabel ? V : (l == kWildLabel ? V + 1 : l);
  }
  return cols;
}

// Per state: predecessors in arc creation order, the state itself first
// (self-loop, weight 0), padded to the same length with (state S, -inf).
struct Preds {
  int32_t K1 = 1;
  std::vector<int32_t> p;  // [S][K1]
  std::vector<double> w;
};

Preds BuildPreds(const Lattice &lat) {
  int32_t S = lat.NumStates();
  std::vector<int32_t> count(S, 1);
  for (int32_t d : lat.dst) ++count[d];
  Preds out;
  out.K1 = S ? *std::max_element(count.begin(), count.end()) : 1;
  out.p.assign(static_cast<size_t>(S) * out.K1, S);
  out.w.assign(static_cast<size_t>(S) * out.K1, kNegInf);
  std::vector<int32_t> fill(S, 1);
  for (int32_t s = 0; s != S; ++s) {
    out.p[static_cast<size_t>(s) * out.K1] = s;
    out.w[static_cast<size_t>(s) * out.K1] = 0.0;
  }
  for (size_t a = 0; a != lat.src.size(); ++a) {
    int32_t d = lat.dst[a];
    size_t at = static_cast<size_t>(d) * out.K1 + fill[d]++;
    out.p[at] = lat.src[a];
    out.w[at] = lat.w[a];
  }
  return out;
}

// --------------------------------------------------------------- exact

// Full-sum log score per block of states, in the log domain.
std::vector<double> ForwardLog(const Lattice &lat, const Emissions &em,
                               const std::vector<int32_t> &cols,
                               const std::vector<int32_t> &blocks) {
  int32_t T = em.T;
  int32_t S = lat.NumStates();
  size_t nb = blocks.size() - 1;
  if (T == 0) return std::vector<double>(nb, kNegInf);
  Preds pr = BuildPreds(lat);
  std::vector<double> a(S + 1), next(S + 1), terms(pr.K1), work;
  for (int32_t s = 0; s != S; ++s) a[s] = lat.init[s] + em.At(0, cols[s]);
  a[S] = kNegInf;
  for (int32_t t = 1; t != T; ++t) {
    for (int32_t s = 0; s != S; ++s) {
      const int32_t *p = &pr.p[static_cast<size_t>(s) * pr.K1];
      const double *w = &pr.w[static_cast<size_t>(s) * pr.K1];
      for (int32_t k = 0; k != pr.K1; ++k) terms[k] = a[p[k]] + w[k];
      next[s] = Lse(terms.data(), terms.size(), true, &work) + em.At(t, cols[s]);
    }
    next[S] = kNegInf;
    a.swap(next);
  }
  std::vector<double> out(nb), seg;
  for (size_t b = 0; b != nb; ++b) {
    seg.clear();
    for (int32_t s = blocks[b]; s != blocks[b + 1]; ++s) {
      seg.push_back(a[s] + lat.fin[s]);
    }
    double m = MaxList(seg);
    if (!IsFinite(m)) {
      out[b] = kNegInf;
    } else {
      for (double &v : seg) v = std::exp(v - m);
      out[b] = m + std::log(SumPairwise(seg));
    }
  }
  return out;
}

// (L_can, L_wild, L_del) from explicit lattices; slots not in `which` get NaN
void ExactScores(const std::vector<Slot> &slots, const Emissions &em, int32_t V,
                 const std::vector<int32_t> &which, double *l_can,
                 std::vector<double> *l_wild, std::vector<double> *l_del) {
  size_t n = slots.size();
  std::vector<Lattice> lats;
  lats.push_back(BuildLattice(slots));
  for (int32_t i : which) {
    std::vector<Slot> v = slots;
    v[i] = WildSlot(slots[i]);
    lats.push_back(BuildLattice(v));
    v = slots;
    v.erase(v.begin() + i);
    lats.push_back(BuildLattice(v));
  }
  std::vector<int32_t> offs;
  Lattice big = ConcatLattices(lats, &offs);
  std::vector<double> L = ForwardLog(big, em, Columns(big, V), offs);
  *l_can = L[0];
  l_wild->assign(n, kNaN);
  l_del->assign(n, kNaN);
  for (size_t q = 0; q != which.size(); ++q) {
    (*l_wild)[which[q]] = L[1 + 2 * q];
    (*l_del)[which[q]] = L[2 + 2 * q];
  }
}

// --------------------------------------------------------------- fast

enum class FastStatus { kOk, kImpossible, kUnderflow };

// One scaled forward and one backward pass on the canonical lattice; every
// slot's variants are stitched from them (see the Python reference).
FastStatus FastScores(const std::vector<Slot> &slots, const Lattice &lat,
                      const Emissions &em, int32_t V, double *l_can,
                      std::vector<double> *l_wild, std::vector<double> *l_del,
                      bool insertion, std::vector<double> *l_ins) {
  int32_t n = static_cast<int32_t>(slots.size());
  int32_t T = em.T;
  int32_t S = lat.NumStates();
  std::vector<int32_t> cols = Columns(lat, V);
  size_t nA = lat.src.size();

  int32_t longest = 1;
  for (const Slot &sl : slots) {
    for (const SlotAlt &a : sl.alts) {
      longest = std::max(longest, static_cast<int32_t>(a.ids.size()));
    }
  }
  int32_t slack = 2 * longest + 2;

  // reachability: fewest steps from START to each state (d0) and to END (d1)
  const int32_t big = 1 << 30;
  std::vector<int32_t> d0(S), d1(S);
  for (int32_t s = 0; s != S; ++s) {
    d0[s] = IsFinite(lat.init[s]) ? 1 : big;
    d1[s] = IsFinite(lat.fin[s]) ? 0 : big;
  }
  std::vector<int32_t> order(nA);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&lat](int32_t a, int32_t b) {
    return lat.dst[a] < lat.dst[b];
  });
  for (int32_t a : order) {
    int32_t u = lat.src[a], v = lat.dst[a];
    if (d0[u] + 1 < d0[v]) d0[v] = d0[u] + 1;
  }
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&lat](int32_t a, int32_t b) {
    return lat.src[a] > lat.src[b];
  });
  for (int32_t a : order) {
    int32_t u = lat.src[a], v = lat.dst[a];
    if (d1[v] + 1 < d1[u]) d1[u] = d1[v] + 1;
  }
  int32_t min_len = big;
  for (int32_t s = 0; s != S; ++s) {
    if (IsFinite(lat.init[s]) && d1[s] + 1 < min_len) min_len = d1[s] + 1;
  }
  if (min_len > T) {
    *l_can = kNegInf;
    l_wild->assign(n, kNaN);
    l_del->assign(n, kNaN);
    return FastStatus::kImpossible;
  }

  // exp of the emission table, once
  std::vector<double> etab(em.tab.size());
  for (size_t i = 0; i != etab.size(); ++i) etab[i] = std::exp(em.tab[i]);
  // em_f: zero where END is no longer reachable; em_s: zero where the state
  // cannot be reached yet
  auto em_f = [&](int32_t t, int32_t s) {
    return (T - 1 - t) >= (d1[s] - slack) ? etab[t * em.C + cols[s]] : 0.0;
  };
  auto em_s = [&](int32_t t, int32_t s) {
    return t >= (d0[s] - 1 - slack) ? etab[t * em.C + cols[s]] : 0.0;
  };

  std::vector<double> w(nA);
  for (size_t k = 0; k != nA; ++k) w[k] = std::exp(lat.w[k]);

  // ---- forward
  std::vector<double> ahat(static_cast<size_t>(T) * S), A(T);
  std::vector<double> a(S), inc(S);
  for (int32_t s = 0; s != S; ++s) a[s] = std::exp(lat.init[s]) * em_f(0, s);
  double c = SumPairwise(a);
  if (!(c > 0)) return FastStatus::kUnderflow;
  for (int32_t s = 0; s != S; ++s) a[s] /= c;
  std::copy(a.begin(), a.end(), ahat.begin());
  double acc = std::log(c);
  A[0] = acc;
  for (int32_t t = 1; t != T; ++t) {
    std::fill(inc.begin(), inc.end(), 0.0);
    for (size_t k = 0; k != nA; ++k) inc[lat.dst[k]] += a[lat.src[k]] * w[k];
    for (int32_t s = 0; s != S; ++s) a[s] = (a[s] + inc[s]) * em_f(t, s);
    c = SumPairwise(a);
    if (!(c > 0)) return FastStatus::kUnderflow;
    for (int32_t s = 0; s != S; ++s) a[s] /= c;
    std::copy(a.begin(), a.end(), ahat.begin() + static_cast<size_t>(t) * S);
    acc += std::log(c);
    A[t] = acc;
  }
  std::vector<double> fin(S), tmp(S);
  for (int32_t s = 0; s != S; ++s) {
    fin[s] = std::exp(lat.fin[s]);
    tmp[s] = a[s] * fin[s];
  }
  double z = SumPairwise(tmp);
  if (!(z > 0)) return FastStatus::kUnderflow;
  *l_can = A[T - 1] + std::log(z);

  // ---- backward
  std::vector<double> bhat(static_cast<size_t>(T) * S), B(T, 0.0);
  std::vector<double> b = fin, g(S);
  std::copy(b.begin(), b.end(), bhat.begin() + static_cast<size_t>(T - 1) * S);
  acc = 0.0;
  for (int32_t t = T - 1; t > 0; --t) {
    for (int32_t s = 0; s != S; ++s) g[s] = b[s] * em_s(t, s);
    std::fill(inc.begin(), inc.end(), 0.0);
    for (size_t k = 0; k != nA; ++k) inc[lat.src[k]] += w[k] * g[lat.dst[k]];
    for (int32_t s = 0; s != S; ++s) b[s] = g[s] + inc[s];
    double d = SumPairwise(b);
    for (int32_t s = 0; s != S; ++s) b[s] = b[s] / d;
    std::copy(b.begin(), b.end(), bhat.begin() + static_cast<size_t>(t - 1) * S);
    acc += std::log(d);
    B[t - 1] = acc;
  }
  if (n == 0) {
    l_wild->clear();
    l_del->clear();
    return FastStatus::kOk;
  }

  SlotArcs ar = BuildSlotArcs(slots, lat);
  const int32_t kStart = S, kEnd = S + 1;
  // alpha_aug row r = alpha at frame r - 1 (row 0: START = 1), scale A_aug[r];
  // eb_aug row r = em_s[r] * beta at frame r (row T: END = 1), scale B_aug[r]
  auto alpha_aug = [&](int32_t r, int32_t s) {
    if (s == kEnd) return 0.0;
    if (r == 0) return s == kStart ? 1.0 : 0.0;
    return s == kStart ? 0.0 : ahat[static_cast<size_t>(r - 1) * S + s];
  };
  auto eb_aug = [&](int32_t r, int32_t s) {
    if (s == kStart) return 0.0;
    if (r == T) return s == kEnd ? 1.0 : 0.0;
    return s == kEnd ? 0.0 : em_s(r, s) * bhat[static_cast<size_t>(r) * S + s];
  };
  auto A_aug = [&](int32_t r) { return r == 0 ? 0.0 : A[r - 1]; };
  auto B_aug = [&](int32_t r) { return r == T ? 0.0 : B[r]; };
  bool pw_frames = n == 1;
  std::vector<double> work, col, terms;

  // ---- deletion: bypass arcs around slot i
  struct CrossArc { int32_t p, q; double ew; };
  std::vector<std::vector<CrossArc>> cross(n);
  for (const auto &x : ar.cross) {
    cross[x.slot].push_back({x.src, x.dst, std::exp(x.w)});
  }
  l_del->assign(n, 0.0);
  for (int32_t i = 0; i != n; ++i) {
    col.assign(T + 1, 0.0);
    terms.assign(cross[i].size() + 1, 0.0);  // + one zero term, as production
    for (int32_t r = 0; r <= T; ++r) {
      for (size_t k = 0; k != cross[i].size(); ++k) {
        const CrossArc &x = cross[i][k];
        terms[k] = alpha_aug(r, x.p) * x.ew * eb_aug(r, x.q);
      }
      col[r] = std::log(SumFirstPw(terms.data(), terms.size())) +
               (A_aug(r) + B_aug(r));
    }
    (*l_del)[i] = Lse(col.data(), col.size(), pw_frames, &work);
  }

  // ---- wildcard: flow into slot i at frame t (inj) and out of it (out)
  struct EdgeArc { int32_t s; double ew; };
  std::vector<std::vector<EdgeArc>> inn(n), outa(n);
  for (const auto &x : ar.in) inn[x.slot].push_back({x.src, std::exp(x.w)});
  for (const auto &x : ar.out) outa[x.slot].push_back({x.dst, std::exp(x.w)});
  std::vector<double> inj(static_cast<size_t>(T) * n);
  std::vector<double> out(static_cast<size_t>(T) * n);
  for (int32_t t = 0; t != T; ++t) {
    for (int32_t i = 0; i != n; ++i) {
      terms.assign(inn[i].size() + 1, 0.0);
      for (size_t k = 0; k != inn[i].size(); ++k) {
        terms[k] = alpha_aug(t, inn[i][k].s) * inn[i][k].ew;
      }
      inj[static_cast<size_t>(t) * n + i] =
          std::log(SumFirstPw(terms.data(), terms.size()));
      terms.assign(outa[i].size() + 1, 0.0);
      for (size_t k = 0; k != outa[i].size(); ++k) {
        terms[k] = eb_aug(t + 1, outa[i][k].s) * outa[i][k].ew;
      }
      out[static_cast<size_t>(t) * n + i] =
          std::log(SumFirstPw(terms.data(), terms.size()));
    }
  }
  // (slot, chain length - 1, chain log weight), slot-major
  std::vector<int32_t> p_slot, p_last;
  std::vector<double> p_w;
  for (int32_t i = 0; i != n; ++i) {
    for (const auto &kw : WildChains(slots[i])) {
      p_slot.push_back(i);
      p_last.push_back(kw.first - 1);
      p_w.push_back(kw.second);
    }
  }
  if (p_slot.empty()) {
    *l_wild = *l_del;
    return FastStatus::kOk;
  }
  int32_t P = static_cast<int32_t>(p_slot.size());
  int32_t n_ins = insertion && n > 1 ? n - 1 : 0;
  int32_t Kmax = std::max(*std::max_element(p_last.begin(), p_last.end()) + 1,
                          n_ins ? 2 : 1);
  // the insertion evidence of gap i reuses the first weight-0 chain row of
  // slot i + 1, or gets an extra row fed like slot i + 1's wildcard
  std::vector<int32_t> ins_row(n_ins, -1), row_slot(p_slot);
  std::vector<double> row_w(p_w);
  if (n_ins) {
    for (int32_t i = 0; i != n_ins; ++i) {
      for (int32_t r = 0; r != P; ++r) {
        if (p_w[r] == 0.0 && p_slot[r] == i + 1) {
          ins_row[i] = r;
          break;
        }
      }
    }
    for (int32_t i = 0; i != n_ins; ++i) {
      if (ins_row[i] < 0) {
        ins_row[i] = static_cast<int32_t>(row_slot.size());
        row_slot.push_back(i + 1);
        row_w.push_back(0.0);
      }
    }
  }
  int32_t R2 = static_cast<int32_t>(row_slot.size());
  std::vector<double> occ_ins(n_ins ? static_cast<size_t>(T) * n_ins * 2 : 0);
  // chain recursion in the log domain, rescaled by the forward scale:
  //   W_0[t] = logaddexp(W_0[t-1], feed[t]) + lew[t]
  //   W_k[t] = logaddexp(W_k[t-1], logaddexp(W_{k-1}[t-1], B_{k-1}[t-1])) + lew
  //   B_k[t] = logaddexp(B_k[t-1], W_k[t-1]) + leb[t]
  std::vector<double> Wc(static_cast<size_t>(R2) * Kmax, kNegInf);
  std::vector<double> Bc(static_cast<size_t>(R2) * Kmax, kNegInf);
  std::vector<double> Wn(Wc.size()), Bn(Bc.size());
  std::vector<double> occ(static_cast<size_t>(T) * P);
  for (int32_t t = 0; t != T; ++t) {
    double logc = A_aug(t + 1) - A_aug(t);
    double lew = em.At(t, V + 1) - logc;
    double leb = em.At(t, V) - logc;
    for (int32_t r = 0; r != R2; ++r) {
      const double *wc = &Wc[static_cast<size_t>(r) * Kmax];
      const double *bc = &Bc[static_cast<size_t>(r) * Kmax];
      double *wn = &Wn[static_cast<size_t>(r) * Kmax];
      double *bn = &Bn[static_cast<size_t>(r) * Kmax];
      double feed = inj[static_cast<size_t>(t) * n + row_slot[r]] + row_w[r];
      wn[0] = LogAddExp(wc[0], feed) + lew;
      for (int32_t k = 1; k != Kmax; ++k) {
        wn[k] = LogAddExp(wc[k], LogAddExp(wc[k - 1], bc[k - 1])) + lew;
      }
      for (int32_t k = 0; k != Kmax; ++k) {
        bn[k] = LogAddExp(bc[k], wc[k]) + leb;
      }
      // occupancy of the chain's last state at frame t
      if (r < P) {
        occ[static_cast<size_t>(t) * P + r] =
            LogAddExp(wn[p_last[r]], bn[p_last[r]]);
      }
    }
    for (int32_t i = 0; i != n_ins; ++i) {
      // one or two extra sounds: chain states 0 and 1 of the row
      const double *wn = &Wn[static_cast<size_t>(ins_row[i]) * Kmax];
      const double *bn = &Bn[static_cast<size_t>(ins_row[i]) * Kmax];
      for (int32_t kk = 0; kk != 2; ++kk) {
        occ_ins[(static_cast<size_t>(t) * n_ins + i) * 2 + kk] = LogAddExp(wn[kk], bn[kk]);
      }
    }
    Wc.swap(Wn);
    Bc.swap(Bn);
  }
  std::vector<double> l_x(n, kNegInf);
  for (int32_t r = 0; r != P; ++r) {
    col.assign(T, 0.0);
    for (int32_t t = 0; t != T; ++t) {
      col[t] = occ[static_cast<size_t>(t) * P + r] +
               out[static_cast<size_t>(t) * n + p_slot[r]] +
               (A[t] + B_aug(t + 1));
    }
    l_x[p_slot[r]] =
        LogAddExp(l_x[p_slot[r]], Lse(col.data(), col.size(), true, &work));
  }
  l_wild->assign(n, 0.0);
  for (int32_t i = 0; i != n; ++i) {
    (*l_wild)[i] = LogAddExp(l_x[i], (*l_del)[i]);
  }
  if (n_ins) {
    // the extra sounds are fed like slot i + 1's wildcard and drained like slot i's
    l_ins->assign(n, kNaN);
    for (int32_t i = 0; i != n_ins; ++i) {
      double lc = kNegInf;
      for (int32_t kk = 0; kk != 2; ++kk) {
        col.assign(T, 0.0);
        for (int32_t t = 0; t != T; ++t) {
          double o = out[static_cast<size_t>(t) * n + i];
          double oc = occ_ins[(static_cast<size_t>(t) * n_ins + i) * 2 + kk];
          if (kk == Kmax - 1 && !(o > kNegInf)) oc = kNegInf;
          col[t] = oc + o + (A[t] + B_aug(t + 1));
        }
        lc = LogAddExp(lc, Lse(col.data(), col.size(), false, &work));
      }
      (*l_ins)[i] = LogAddExp(*l_can, lc);
    }
  }
  return FastStatus::kOk;
}

// --------------------------------------------------------------- Viterbi

// Best path; the final state is the first maximiser, and back-pointers are
// recomputed on the way back (the first predecessor reaching the maximum).
std::vector<int32_t> Viterbi(const Lattice &lat, const Emissions &em, int32_t V) {
  int32_t T = em.T;
  int32_t S = lat.NumStates();
  if (T == 0) return {};
  std::vector<int32_t> cols = Columns(lat, V);
  Preds pr = BuildPreds(lat);
  int32_t K1 = pr.K1;
  size_t W = static_cast<size_t>(S) + 1;
  std::vector<double> D(static_cast<size_t>(T) * W);
  for (int32_t s = 0; s != S; ++s) D[s] = lat.init[s] + em.At(0, cols[s]);
  D[S] = kNegInf;
  for (int32_t t = 1; t != T; ++t) {
    const double *prev = &D[static_cast<size_t>(t - 1) * W];
    double *row = &D[static_cast<size_t>(t) * W];
    for (int32_t s = 0; s != S; ++s) {
      const int32_t *p = &pr.p[static_cast<size_t>(s) * K1];
      const double *w = &pr.w[static_cast<size_t>(s) * K1];
      double best = kNegInf;
      bool nan = false;
      for (int32_t k = 0; k != K1; ++k) {
        double v = prev[p[k]] + w[k];
        if (v != v) {
          nan = true;
          break;
        }
        if (v > best) best = v;
      }
      row[s] = (nan ? kNaN : best) + em.At(t, cols[s]);
    }
    row[S] = kNegInf;
  }
  const double *last = &D[static_cast<size_t>(T - 1) * W];
  int32_t s = 0;
  double best = last[0] + lat.fin[0];
  for (int32_t j = 0; j != S; ++j) {
    double x = last[j] + lat.fin[j];
    if (x != x) {
      s = j;
      best = x;
      break;
    }
    if (x > best) {
      s = j;
      best = x;
    }
  }
  if (!IsFinite(best)) return {};
  std::vector<int32_t> path(T, 0);
  path[T - 1] = s;
  for (int32_t t = T - 1; t > 0; --t) {
    const double *prev = &D[static_cast<size_t>(t - 1) * W];
    const int32_t *p = &pr.p[static_cast<size_t>(s) * K1];
    const double *w = &pr.w[static_cast<size_t>(s) * K1];
    int32_t kbest = 0;
    double cbest = prev[p[0]] + w[0];
    for (int32_t k = 0; k != K1; ++k) {
      double v = prev[p[k]] + w[k];
      if (v != v) {
        kbest = k;
        break;
      }
      if (v > cbest) {
        kbest = k;
        cbest = v;
      }
    }
    s = p[kbest];
    path[t - 1] = s;
  }
  return path;
}

// Collapsed greedy decode: per frame the first arg-max; runs merge; ids 0..3
// dropped.
std::vector<FreeToken> GreedyTokens(const float *lp, int32_t T, int32_t V) {
  std::vector<int32_t> ids(T);
  for (int32_t t = 0; t != T; ++t) {
    const float *row = lp + static_cast<size_t>(t) * V;
    int32_t best = 0;
    for (int32_t k = 0; k != V; ++k) {
      if (row[k] != row[k]) {
        best = k;
        break;
      }
      if (row[k] > row[best]) best = k;
    }
    ids[t] = best;
  }
  std::vector<FreeToken> out;
  int32_t t = 0;
  while (t < T) {
    int32_t e = t + 1;
    while (e < T && ids[e] == ids[t]) ++e;
    if (ids[t] >= kNonSpeech) out.push_back({ids[t], t, e});
    t = e;
  }
  return out;
}

}  // namespace

Evidence ScoreSlots(const float *lp, int32_t T, int32_t V,
                    const std::vector<Slot> &slots,
                    const std::vector<std::string> &tokens, bool exact,
                    bool insertion) {
  int32_t n = static_cast<int32_t>(slots.size());
  Evidence ev;
  ev.n_frames = T;
  if (T) ev.free_tokens = GreedyTokens(lp, T, V);
  Lattice lat = BuildLattice(slots);
  Emissions em = EmissionTable(lp, T, V);
  std::vector<int32_t> all(n);
  std::iota(all.begin(), all.end(), 0);

  double l_can = kNegInf;
  std::vector<double> l_wild(n, kNegInf), l_del(n, kNegInf), l_ins;
  if (T) {
    FastStatus st = FastStatus::kUnderflow;
    if (!exact) {
      st = FastScores(slots, lat, em, V, &l_can, &l_wild, &l_del, insertion, &l_ins);
    }
    if (st != FastStatus::kOk) l_ins.clear();
    if (st == FastStatus::kUnderflow) {
      ExactScores(slots, em, V, all, &l_can, &l_wild, &l_del);
    }
  }
  if (IsFinite(l_can) && n && !exact) {
    // slots whose stitched values are not usable are recomputed exactly
    std::vector<int32_t> bad;
    for (int32_t i = 0; i != n; ++i) {
      if (!IsFinite(l_wild[i]) || !IsFinite(l_del[i]) ||
          l_wild[i] < l_can - 1e-6) {
        bad.push_back(i);
      }
    }
    if (!bad.empty()) {
      double unused = 0.0;
      std::vector<double> w2, d2;
      ExactScores(slots, em, V, bad, &unused, &w2, &d2);
      for (int32_t i : bad) {
        l_wild[i] = w2[i];
        l_del[i] = d2[i];
      }
    }
  }
  bool possible = IsFinite(l_can);
  ev.possible = possible;
  if (insertion) {
    ev.llr_ins.assign(n, kNaN);
    if (possible && !l_ins.empty()) {
      for (int32_t i = 0; i != n; ++i) ev.llr_ins[i] = Minimum(l_can - l_ins[i], 0.0);
    }
  }
  ev.l_can = possible ? l_can : kLogFloor;
  ev.slots.resize(n);
  for (int32_t i = 0; i != n; ++i) {
    SlotEvidence &o = ev.slots[i];
    if (!possible) {
      o.llr_sub = o.llr_del = kImpossibleLlr;
      continue;
    }
    o.llr_sub = Minimum(l_can - l_wild[i], 0.0);
    double v = IsFinite(l_del[i]) ? l_can - Maximum(l_del[i], kLogFloor)
                                  : -kImpossibleLlr;
    if (v == v) v = std::min(std::max(v, kImpossibleLlr), -kImpossibleLlr);
    o.llr_del = v;
  }

  // spans from the best path
  std::vector<int32_t> path;
  if (possible && n) path = Viterbi(lat, em, V);
  for (int32_t i = 0; i != n; ++i) {
    SlotEvidence &o = ev.slots[i];
    int32_t s = 0, e = 0, k = -1;
    if (!path.empty()) {
      int32_t first = -1, last = -1, after = -1;
      for (int32_t t = 0; t != T; ++t) {
        int32_t st = path[t];
        if (lat.slot[st] == i && lat.is_tok[st]) {
          if (first < 0) first = t;
          last = t;
        }
        if (after < 0 && lat.slot[st] > i) after = t;
      }
      if (first >= 0) {
        s = first;
        e = last + 1;
        k = lat.alt[path[first]];
      } else {
        s = e = after >= 0 ? after : T;
      }
    }
    o.start_frame = s;
    o.end_frame = e;
    o.alt_index = k;
    o.n_frames = e - s;
    if (k >= 0 && e > s) {
      int32_t ft = lat.first_tok[i].at(k);
      double m = kNegInf;
      for (int32_t t = s; t != e; ++t) {
        double v = lp[static_cast<size_t>(t) * V + ft];
        if (v != v) {
          m = kNaN;
          break;
        }
        if (v > m) m = v;
      }
      // production evaluates this in float32
      o.peak_post = static_cast<double>(static_cast<float>(std::exp(m)));
    }
    if (e > s) {
      for (const FreeToken &f : ev.free_tokens) {
        if (f.end > s && f.start < e) o.heard += tokens[f.token];
      }
    }
  }
  return ev;
}

}  // namespace pronunciada
