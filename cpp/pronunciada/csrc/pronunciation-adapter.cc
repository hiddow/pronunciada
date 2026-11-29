// pronunciada/csrc/pronunciation-adapter.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-adapter.h"

#include <algorithm>
#include <cmath>

#if PRONUNCIADA_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace pronunciada {

namespace {

// out[t][j] = sum_i x[t][i] * w[i][j] + b[j]; x: [T][cin], w: [cin][cout].
//
// With Apple's Accelerate (macOS, iOS) the product is the single-precision
// matrix product NumPy computes on those systems (it calls the same
// cblas_sgemm), so the adapted posteriors are the Python package's to the
// last bit. Elsewhere the products are accumulated in double and rounded
// once, which differs from any single-precision BLAS in the last bits.
std::vector<float> Affine(const std::vector<float> &x, int32_t T, int32_t cin,
                          const std::vector<float> &w,
                          const std::vector<float> &b, bool relu) {
  int32_t cout = static_cast<int32_t>(b.size());
  std::vector<float> out(static_cast<size_t>(T) * cout);
#if PRONUNCIADA_USE_ACCELERATE
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, cout, cin, 1.0f,
              x.data(), cin, w.data(), cout, 0.0f, out.data(), cout);
  for (int32_t t = 0; t != T; ++t) {
    float *o = &out[static_cast<size_t>(t) * cout];
    for (int32_t j = 0; j != cout; ++j) {
      float v = o[j] + b[j];
      o[j] = relu ? std::max(v, 0.0f) : v;
    }
  }
  return out;
#endif
  std::vector<double> acc(cout);
  for (int32_t t = 0; t != T; ++t) {
    std::fill(acc.begin(), acc.end(), 0.0);
    const float *xr = &x[static_cast<size_t>(t) * cin];
    for (int32_t i = 0; i != cin; ++i) {
      double xi = xr[i];
      if (xi == 0.0) continue;
      const float *wr = &w[static_cast<size_t>(i) * cout];
      for (int32_t j = 0; j != cout; ++j) acc[j] += xi * wr[j];
    }
    float *o = &out[static_cast<size_t>(t) * cout];
    for (int32_t j = 0; j != cout; ++j) {
      float v = static_cast<float>(acc[j]) + b[j];
      o[j] = relu ? std::max(v, 0.0f) : v;
    }
  }
  return out;
}

// [T][c] -> [T][k * c]: frames t - k/2 .. t + k/2 side by side, edges repeated
std::vector<float> Windows(const std::vector<float> &x, int32_t T, int32_t c,
                           int32_t k) {
  std::vector<float> out(static_cast<size_t>(T) * k * c);
  int32_t half = k / 2;
  for (int32_t t = 0; t != T; ++t) {
    for (int32_t d = 0; d != k; ++d) {
      int32_t src = std::min(std::max(t + d - half, 0), T - 1);
      std::copy(x.begin() + static_cast<size_t>(src) * c,
                x.begin() + static_cast<size_t>(src + 1) * c,
                out.begin() + (static_cast<size_t>(t) * k + d) * c);
    }
  }
  return out;
}

// NumPy's pairwise summation, float32
float SumPairwiseF(const float *a, size_t n) {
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
  return SumPairwiseF(a, n2) + SumPairwiseF(a + n2, n - n2);
}

}  // namespace

bool Adapter::Load(const Bundle &b) {
  if (!b.Has("adapter/kind")) return false;
  kind_ = b.Text("adapter/kind");
  floor_ = static_cast<float>(b.Scalar("adapter/floor"));
  scale_ = static_cast<float>(b.Scalar("adapter/scale"));
  if (kind_ == "linear") {
    w_ = b.Floats("adapter/W");
    b_ = b.Floats("adapter/b");
  } else if (kind_ == "ctx") {
    w_ = b.Floats("adapter/W");  // [K][V][V] = [K * V][V]
    b_ = b.Floats("adapter/b");
    k_ = b.Shape("adapter/W")[0];
  } else if (kind_ == "conv") {
    w1_ = b.Floats("adapter/W1");
    b1_ = b.Floats("adapter/b1");
    w2_ = b.Floats("adapter/W2");
    b2_ = b.Floats("adapter/b2");
    wo_ = b.Floats("adapter/Wo");
    bo_ = b.Floats("adapter/bo");
    k_ = b.Shape("adapter/W1")[0];
  } else {
    fprintf(stderr, "pronunciada: unknown adapter kind '%s'\n", kind_.c_str());
    return false;
  }
  return true;
}

void Adapter::Apply(std::vector<float> *lp, int32_t T, int32_t V) const {
  if (T == 0) return;
  std::vector<float> x(lp->size());
  for (size_t i = 0; i != x.size(); ++i) {
    x[i] = std::max((*lp)[i], floor_) / scale_;
  }
  std::vector<float> delta;
  if (kind_ == "linear") {
    delta = Affine(x, T, V, w_, b_, false);
  } else if (kind_ == "ctx") {
    delta = Affine(Windows(x, T, V, k_), T, k_ * V, w_, b_, false);
  } else {
    int32_t h1 = static_cast<int32_t>(b1_.size());
    int32_t h2 = static_cast<int32_t>(b2_.size());
    std::vector<float> h = Affine(Windows(x, T, V, k_), T, k_ * V, w1_, b1_, true);
    h = Affine(Windows(h, T, h1, k_), T, k_ * h1, w2_, b2_, true);
    delta = Affine(h, T, h2, wo_, bo_, false);
  }
  // log-softmax over each frame, in float32 as NumPy does it
  std::vector<float> e(V);
  for (int32_t t = 0; t != T; ++t) {
    float *z = &(*lp)[static_cast<size_t>(t) * V];
    const float *d = &delta[static_cast<size_t>(t) * V];
    float m = -INFINITY;
    for (int32_t j = 0; j != V; ++j) {
      z[j] += d[j];
      m = std::max(m, z[j]);
    }
    for (int32_t j = 0; j != V; ++j) {
      z[j] -= m;
      e[j] = std::exp(z[j]);
    }
    float ls = std::log(SumPairwiseF(e.data(), V));
    for (int32_t j = 0; j != V; ++j) z[j] -= ls;
  }
}

}  // namespace pronunciada
