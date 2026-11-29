// pronunciada/csrc/pronunciation-sentence-head.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-sentence-head.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

class SentenceHead::Impl {
 public:
  Impl() : env_(ORT_LOGGING_LEVEL_ERROR, "pronunciada-sentence-head") {}

  void Load(const Bundle &b) {
    Ort::SessionOptions so;
    so.SetLogSeverityLevel(3);
    so.SetIntraOpNumThreads(1);
    so.SetInterOpNumThreads(1);
    size_t n = 0;
    const uint8_t *onnx = b.Bytes("seq/onnx", &n);
    sess_ = std::make_unique<Ort::Session>(env_, onnx, n, so);
    layers_ = b.Lines("seq/layers");
    tab_cols_ = b.Lines("seq/tab_cols");
    utt_cols_ = b.Lines("seq/utt_cols");
    std::vector<std::string> vocab = b.Lines("seq/vocab");
    for (size_t i = 0; i != vocab.size(); ++i) vocab_[vocab[i]] = i + 1;
    tab_mu_ = b.Doubles("seq/tab_mu");
    tab_sd_ = b.Doubles("seq/tab_sd");
    tab_clip_ = b.Scalar("seq/tab_clip");
    utt_mu_ = b.Doubles("seq/utt_mu");
    utt_sd_ = b.Doubles("seq/utt_sd");
    utt_clip_ = b.Scalar("seq/utt_clip");
    for (const std::string &k : layers_) {
      lay_mu_.push_back(b.Floats("seq/lay_" + k + "_mu"));
      lay_sd_.push_back(b.Floats("seq/lay_" + k + "_sd"));
    }
    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t i = 0; i != sess_->GetOutputCount(); ++i) {
      outputs_.push_back(sess_->GetOutputNameAllocated(i, alloc).get());
    }
  }

  const std::vector<std::string> &Layers() const { return layers_; }

  Output Run(const std::map<std::string, std::vector<float>> &means,
             const Table &tab, const Target &target,
             const std::map<std::string, double> &utt) const {
    Output out;
    int64_t n = target.sounds.size();
    if (n == 0) return out;
    for (const std::string &k : layers_) {
      if (!means.count(k)) return out;
    }
    auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    std::vector<std::string> names;
    std::vector<Ort::Value> inputs;
    // per sound: every layer's mean over the sound's frames, standardised
    std::vector<std::vector<float>> xs(layers_.size());
    for (size_t l = 0; l != layers_.size(); ++l) {
      const std::vector<float> &m = means.at(layers_[l]);
      int64_t dim = lay_mu_[l].size();
      xs[l].resize(m.size());
      for (int64_t i = 0; i != n; ++i) {
        for (int64_t c = 0; c != dim; ++c) {
          xs[l][i * dim + c] = (m[i * dim + c] - lay_mu_[l][c]) / lay_sd_[l][c];
        }
      }
      std::array<int64_t, 3> shape = {1, n, dim};
      names.push_back("x_" + layers_[l]);
      inputs.push_back(Ort::Value::CreateTensor<float>(
          mem, xs[l].data(), xs[l].size(), shape.data(), 3));
    }
    // per sound: the aligner evidence, standardised and clipped
    int64_t nt = tab_cols_.size();
    std::vector<float> xt(n * nt);
    for (int64_t c = 0; c != nt; ++c) {
      const std::vector<double> *col = tab.Num(tab_cols_[c]);
      for (int64_t i = 0; i != n; ++i) {
        xt[i * nt + c] = Norm(col ? (*col)[i] : kNaN, tab_mu_[c], tab_sd_[c], tab_clip_);
      }
    }
    std::array<int64_t, 3> xt_shape = {1, n, nt};
    names.push_back("xt");
    inputs.push_back(Ort::Value::CreateTensor<float>(mem, xt.data(), xt.size(),
                                                     xt_shape.data(), 3));
    // the expected sound, and its position in the word: first 1, inside 2,
    // last 3, the only one 4
    std::vector<int64_t> pid(n), ppos(n);
    for (int64_t i = 0; i != n; ++i) {
      auto it = vocab_.find(target.sounds[i].ipa);
      pid[i] = it == vocab_.end() ? 0 : it->second;
      bool first = i == 0 || target.sounds[i - 1].word != target.sounds[i].word;
      bool last = i == n - 1 || target.sounds[i + 1].word != target.sounds[i].word;
      ppos[i] = first && last ? 4 : first ? 1 : last ? 3 : 2;
    }
    std::array<int64_t, 2> id_shape = {1, n};
    names.push_back("pid");
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, pid.data(), n,
                                                       id_shape.data(), 2));
    names.push_back("ppos");
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, ppos.data(), n,
                                                       id_shape.data(), 2));
    // the utterance token
    int64_t nu = utt_cols_.size();
    std::vector<float> xu(nu);
    for (int64_t c = 0; c != nu; ++c) {
      auto it = utt.find(utt_cols_[c]);
      xu[c] = Norm(it == utt.end() ? kNaN : it->second, utt_mu_[c], utt_sd_[c],
                   utt_clip_);
    }
    std::array<int64_t, 2> xu_shape = {1, nu};
    names.push_back("xu");
    inputs.push_back(Ort::Value::CreateTensor<float>(mem, xu.data(), nu,
                                                     xu_shape.data(), 2));

    std::vector<const char *> in_names, out_names;
    for (const std::string &s : names) in_names.push_back(s.c_str());
    for (const std::string &s : outputs_) out_names.push_back(s.c_str());
    auto res = sess_->Run(Ort::RunOptions{nullptr}, in_names.data(),
                          inputs.data(), inputs.size(), out_names.data(),
                          out_names.size());
    auto clip01 = [](float v) {
      return std::min(std::max(static_cast<double>(v), 0.0), 1.0);
    };
    for (size_t k = 0; k != outputs_.size(); ++k) {
      const float *v = res[k].GetTensorData<float>();
      if (outputs_[k] == "sentence") {
        for (int j = 0; j != 4; ++j) out.sentence[j] = clip01(v[j]) * 10.0;
        out.ok = true;
      } else if (outputs_[k] == "phone") {
        out.sound.resize(n);
        for (int64_t i = 0; i != n; ++i) out.sound[i] = clip01(v[i]) * 2.0;
      } else if (outputs_[k] == "word_part") {
        // a word's score: the mean of its sounds' contributions
        size_t nw = target.words.size();
        out.word.assign(nw, kNaN);
        for (size_t w = 0; w != nw; ++w) {
          std::vector<double> part;
          for (int32_t i = target.words[w].first_sound; i != target.words[w].end_sound; ++i) {
            part.push_back(v[i]);
          }
          if (part.empty()) continue;
          double m = SumPairwise(part) / part.size();
          out.word[w] = std::min(std::max(m, 0.0), 1.0) * 10.0;
        }
      }
    }
    return out;
  }

 private:
  // (x - mu) / sd, NaN -> 0, clipped
  static float Norm(double x, double mu, double sd, double clip) {
    double z = (x - mu) / sd;
    if (z != z) z = 0.0;
    return static_cast<float>(std::min(std::max(z, -clip), clip));
  }

  Ort::Env env_;
  std::unique_ptr<Ort::Session> sess_;
  std::vector<std::string> layers_, tab_cols_, utt_cols_, outputs_;
  std::unordered_map<std::string, int64_t> vocab_;
  std::vector<double> tab_mu_, tab_sd_, utt_mu_, utt_sd_;
  double tab_clip_ = 0.0, utt_clip_ = 0.0;
  std::vector<std::vector<float>> lay_mu_, lay_sd_;
};

SentenceHead::SentenceHead() : impl_(std::make_unique<Impl>()) {}

SentenceHead::~SentenceHead() = default;

std::unique_ptr<SentenceHead> SentenceHead::Create(const Bundle &bundle,
                                                   std::string *error) {
  if (!bundle.Has("seq/onnx")) return nullptr;
  auto h = std::unique_ptr<SentenceHead>(new SentenceHead);
  try {
    h->impl_->Load(bundle);
  } catch (const Ort::Exception &e) {
    if (error) *error = std::string("cannot load the sentence head: ") + e.what();
    return nullptr;
  }
  return h;
}

const std::vector<std::string> &SentenceHead::Layers() const {
  return impl_->Layers();
}

SentenceHead::Output SentenceHead::Run(
    const std::map<std::string, std::vector<float>> &layer_means,
    const Table &tab, const Target &target,
    const std::map<std::string, double> &utterance) const {
  return impl_->Run(layer_means, tab, target, utterance);
}

}  // namespace pronunciada
