// pronunciada/csrc/pronunciation-math.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_MATH_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_MATH_H_

// Scalar helpers shared by the scoring code. Every value is an IEEE-754
// double and every sum names its order, so that the results agree with the
// Python reference (pronunciada/reference/numeric.py) to the last bits. The
// library is compiled with -ffp-contract=off for the same reason.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace pronunciada {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kLog2 = 0.6931471805599453;

inline bool IsFinite(double x) { return std::isfinite(x); }

// log(exp(x) + exp(y)) with NumPy's formula
inline double LogAddExp(double x, double y) {
  if (x == y) return x + kLog2;
  double d = x - y;
  if (d > 0.0) return x + std::log1p(std::exp(-d));
  if (d <= 0.0) return y + std::log1p(std::exp(d));
  return x + y;  // NaN
}

// np.maximum / np.minimum: NaN if either input is NaN
inline double Maximum(double a, double b) {
  if (a != a || b != b) return kNaN;
  return a >= b ? a : b;
}

inline double Minimum(double a, double b) {
  if (a != a || b != b) return kNaN;
  return a <= b ? a : b;
}

// np.max: NaN if any value is NaN; -inf for an empty list
inline double MaxList(const double *x, size_t n) {
  double m = kNegInf;
  for (size_t i = 0; i != n; ++i) {
    if (x[i] != x[i]) return kNaN;
    if (x[i] > m) m = x[i];
  }
  return m;
}

inline double MaxList(const std::vector<double> &x) {
  return MaxList(x.data(), x.size());
}

inline double SumSeq(const double *x, size_t n) {
  double r = 0.0;
  for (size_t i = 0; i != n; ++i) r += x[i];
  return r;
}

// NumPy's pairwise summation of a contiguous vector
inline double SumPairwise(const double *a, size_t n) {
  if (n < 8) {
    double r = 0.0;
    for (size_t i = 0; i != n; ++i) r += a[i];
    return r;
  }
  if (n <= 128) {
    double r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    double r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
    size_t i = 8;
    size_t stop = n - (n % 8);
    for (; i < stop; i += 8) {
      r0 += a[i];
      r1 += a[i + 1];
      r2 += a[i + 2];
      r3 += a[i + 3];
      r4 += a[i + 4];
      r5 += a[i + 5];
      r6 += a[i + 6];
      r7 += a[i + 7];
    }
    double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return SumPairwise(a, n2) + SumPairwise(a + n2, n - n2);
}

inline double SumPairwise(const std::vector<double> &x) {
  return SumPairwise(x.data(), x.size());
}

// x[0] + pairwise(x[1:])
inline double SumFirstPw(const double *x, size_t n) {
  if (n == 0) return 0.0;
  return x[0] + SumPairwise(x + 1, n - 1);
}

// log-sum-exp: m = max, mm = m if finite else 0, mm + log(sum(exp(x - mm)))
inline double Lse(const double *x, size_t n, bool pairwise,
                  std::vector<double> *work) {
  double m = MaxList(x, n);
  double mm = IsFinite(m) ? m : 0.0;
  work->resize(n);
  for (size_t i = 0; i != n; ++i) (*work)[i] = std::exp(x[i] - mm);
  double s = pairwise ? SumPairwise(work->data(), n) : SumSeq(work->data(), n);
  return mm + std::log(s);
}

// np.quantile, method "linear"; NaN if any value is NaN
inline double Quantile(std::vector<double> x, double q) {
  for (double v : x) {
    if (v != v) return kNaN;
  }
  std::sort(x.begin(), x.end());
  size_t n = x.size();
  double vi = (n - 1) * q;
  double prev = std::floor(vi);
  double a, b, g;
  if (vi >= n - 1) {
    a = b = x[n - 1];
    g = vi + 1;
  } else {
    a = x[static_cast<size_t>(prev)];
    b = x[static_cast<size_t>(prev) + 1];
    g = vi - prev;
  }
  double diff = b - a;
  if (g >= 0.5) return b - diff * (1 - g);
  return a + diff * g;
}

inline double Median(std::vector<double> x) {
  for (double v : x) {
    if (v != v) return kNaN;
  }
  std::sort(x.begin(), x.end());
  size_t n = x.size();
  if (n % 2) return x[n / 2];
  return (x[n / 2 - 1] + x[n / 2]) / 2.0;
}

inline double Clip(double x, double lo, double hi) {
  if (x != x) return x;
  return x < lo ? lo : (x > hi ? hi : x);
}

constexpr double kProbClip = 1e-4;

inline double Logit(double p) {
  p = Clip(p, kProbClip, 1 - kProbClip);
  return std::log(p) - std::log1p(-p);
}

inline double Sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

inline double ClipStrictness(double s) {
  return std::min(std::max(s, -0.5), 1.5);
}

// (1 - s) * z_len + s * z_str
inline double BlendLogit(double z_len, double z_str, double s) {
  s = ClipStrictness(s);
  return (1.0 - s) * z_len + s * z_str;
}

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_MATH_H_
