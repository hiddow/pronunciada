// pronunciada/csrc/pronunciation-adapter.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_ADAPTER_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_ADAPTER_H_

#include <string>
#include <vector>

#include "pronunciada/csrc/pronunciation-bundle.h"

namespace pronunciada {

// Per-language correction of the speech model's log-posteriors
// (pronunciada/adapter.py):
//
//   lp' = log_softmax(lp + f(x)),   x = max(lp, floor) / scale
//
//   linear  f[t] = x[t] W + b
//   ctx     f[t] = sum over k of x[t + k] W_k + b      (edge-replicated)
//   conv    two edge-replicated convolutions with ReLU, then a linear layer
class Adapter {
 public:
  // false when the bundle has no adapter: the posteriors are used as they are
  bool Load(const Bundle &bundle);

  // lp: [num_frames, vocab] row-major, replaced by the adapted values
  void Apply(std::vector<float> *lp, int32_t num_frames, int32_t vocab) const;

 private:
  std::string kind_;
  float floor_ = 0.0f;
  float scale_ = 1.0f;
  int32_t k_ = 1;  // context width of ctx / conv
  std::vector<float> w_, b_, w1_, b1_, w2_, b2_, wo_, bo_;
};

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_ADAPTER_H_
