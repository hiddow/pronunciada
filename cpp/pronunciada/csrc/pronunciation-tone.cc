// pronunciada/csrc/pronunciation-tone.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-tone.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "pronunciada/csrc/pronunciation-pitch.h"

namespace pronunciada {

class ToneScorer::Impl {
 public:
  Impl() : env_(ORT_LOGGING_LEVEL_ERROR, "pronunciada-tone") {}

  void Load(const Bundle &b, int32_t num_threads) {
    Ort::SessionOptions so;
    so.SetLogSeverityLevel(3);
    so.SetIntraOpNumThreads(num_threads > 0 ? std::min(num_threads, 2) : 2);
    so.SetInterOpNumThreads(1);
    size_t n = 0;
    const uint8_t *onnx = b.Bytes("tone/onnx", &n);
    sess_ = std::make_unique<Ort::Session>(env_, onnx, n, so);
    temperature_ = static_cast<float>(b.Scalar("tone/temperature"));
    platt_ = b.Doubles("tone/platt");
    ctx_len_ = b.Ints("tone/ctx_len")[0];
    for (const std::string &k : b.Lines("tone/inputs")) {
      reg_ = reg_ || k == "reg";
      lowmel_ = lowmel_ || k == "lowmel";
      zemb_ = zemb_ || k == "zemb";
    }
    for (const std::string &k : b.Lines("tone/leniency")) rules_.insert(k);
    if (zemb_) {
      zemb_mu_ = b.Floats("tone/zemb_mu");
      zemb_w_ = b.Floats("tone/zemb_W");
      zemb_dim_ = b.Shape("tone/zemb_W")[1];
      layers_ = b.Lines("tone/zemb_outputs");
    }
    if (lowmel_) {
      bank_ = b.Floats("tone/lowmel_bank");
      bank_bins_ = b.Shape("tone/lowmel_bank")[0];
      window_ = b.Floats("tone/lowmel_window");
    }
    taps_ = b.Doubles("pitch/resample_taps");
    skip_ = b.Ints("pitch/resample_skip")[0];
  }

  const std::vector<std::string> &LayerOutputs() const { return layers_; }

  std::vector<SyllableTone> Score(const float *samples, int32_t n,
                                  const Target &target, const Evidence &ev,
                                  const AcousticOutput *ac) const {
    int32_t ns = static_cast<int32_t>(target.syllables.size());
    std::vector<SyllableTone> out(ns);
    bool any = false;
    for (const TargetSyllable &s : target.syllables) any = any || s.tone > 0;
    if (ns == 0 || !any) return out;

    PitchTrack tr = TrackPitch(samples, n, taps_, skip_);
    int32_t T = tr.NumFrames();
    std::vector<float> base = PitchFrameFeatures(tr);
    std::vector<SyllableWindow> wins = SyllableWindows(target, ev, T);

    // frame features side by side: pitch, register, low mel, layer projection
    std::vector<float> reg, mel, zf;
    int32_t mel_dim = 0, z_dim = 0;
    if (reg_) reg = RegisterFeatures(base, T);
    if (lowmel_) {
      mel = LowMelFeatures(samples, n, T, bank_, bank_bins_, window_);
      mel_dim = static_cast<int32_t>(bank_.size()) / bank_bins_;
    }
    if (zemb_) {
      z_dim = zemb_dim_ + 1;
      zf = LayerFrames(target, ev, wins, ac, T);
    }
    int32_t dim = kNumPitchFeatures + (reg_ ? 2 : 0) + mel_dim + z_dim;
    std::vector<float> feats(static_cast<size_t>(T) * dim);
    for (int32_t t = 0; t != T; ++t) {
      float *o = &feats[static_cast<size_t>(t) * dim];
      o = std::copy_n(&base[static_cast<size_t>(t) * kNumPitchFeatures],
                      kNumPitchFeatures, o);
      if (reg_) o = std::copy_n(&reg[static_cast<size_t>(t) * 2], 2, o);
      if (mel_dim) o = std::copy_n(&mel[static_cast<size_t>(t) * mel_dim], mel_dim, o);
      if (z_dim) std::copy_n(&zf[static_cast<size_t>(t) * z_dim], z_dim, o);
    }

    // one network input per syllable, all syllables in order
    int32_t width = dim + kNumContextMasks;
    std::vector<float> x(static_cast<size_t>(ns) * ctx_len_ * width);
    for (int32_t i = 0; i != ns; ++i) {
      ContextInput(feats, T, dim, wins, i, ctx_len_,
                   &x[static_cast<size_t>(i) * ctx_len_ * width]);
    }
    auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    std::array<int64_t, 3> shape = {ns, ctx_len_, width};
    Ort::Value input = Ort::Value::CreateTensor<float>(
        mem, x.data(), x.size(), shape.data(), shape.size());
    const char *in_names[] = {"x"};
    Ort::AllocatorWithDefaultOptions alloc;
    auto out_name = sess_->GetOutputNameAllocated(0, alloc);
    const char *out_names[] = {out_name.get()};
    auto res = sess_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1,
                          out_names, 1);
    const float *logits = res[0].GetTensorData<float>();

    for (int32_t i = 0; i != ns; ++i) {
      const TargetSyllable &s = target.syllables[i];
      if (s.tone <= 0) continue;
      SyllableTone &o = out[i];
      // softmax with the model's temperature
      float z[5], m = -INFINITY, sum = 0.0f;
      for (int k = 0; k != 5; ++k) {
        z[k] = logits[i * 5 + k] / temperature_;
        m = std::max(m, z[k]);
      }
      for (int k = 0; k != 5; ++k) {
        z[k] = std::exp(z[k] - m);
        sum += z[k];
      }
      int32_t best = 0;
      for (int k = 0; k != 5; ++k) {
        o.probs[k] = z[k] / sum;
        if (o.probs[k] > o.probs[best]) best = k;
      }
      o.heard = best + 1;
      // the tones accepted for this syllable
      std::set<int32_t> acc = {s.tone};
      acc.insert(s.tone_alts.begin(), s.tone_alts.end());
      if (s.tone == 5) {
        // a neutral tone may be read with its full tone ...
        if (rules_.count("neutral") && s.tone_lexical && s.tone_lexical != 5) {
          acc.insert(s.tone_lexical);
        }
        // ... and after tones 1, 2, 4 and 5 it is a short fall, which the
        // model cannot tell from a reduced tone 4
        if (rules_.count("neutral4") && i > 0) {
          int32_t prev = target.syllables[i - 1].tone;
          if (prev == 1 || prev == 2 || prev == 4 || prev == 5) acc.insert(4);
        }
      }
      if (rules_.count("yibu") && s.tone == 2 &&
          (s.text == "\xE4\xB8\x80" || s.text == "\xE4\xB8\x8D")) {  // 一 不
        acc.insert(4);
      }
      float p_acc = 0.0f;
      for (int32_t t : acc) {
        if (t >= 1 && t <= 5) p_acc += o.probs[t - 1];
      }
      double p = std::min(std::max(static_cast<double>(p_acc), 1e-6), 1 - 1e-6);
      double lg = std::log(p / (1 - p));
      o.prob = 1.0 / (1.0 + std::exp(-(platt_[0] * lg + platt_[1])));
      o.scored = true;
    }
    return out;
  }

 private:
  // [T][zemb_dim + 1]: per syllable the mean of the speech model's layers
  // over its aligned frames, projected, spread over the syllable's window;
  // the last column says the projection is there.
  std::vector<float> LayerFrames(const Target &target, const Evidence &ev,
                                 const std::vector<SyllableWindow> &wins,
                                 const AcousticOutput *ac, int32_t T) const {
    int32_t zd = zemb_dim_ + 1;
    std::vector<float> out(static_cast<size_t>(T) * zd, 0.0f);
    if (!ac) return out;
    std::vector<const std::vector<float> *> layers;
    std::vector<int32_t> dims;
    int32_t C = 0;
    for (const std::string &name : layers_) {
      auto it = ac->layers.find(name);
      if (it == ac->layers.end()) return out;
      layers.push_back(&it->second);
      dims.push_back(ac->layer_dim.at(name));
      C += dims.back();
    }
    int32_t frames = ac->num_frames;
    std::vector<float> pooled(C);
    std::vector<double> acc(zemb_dim_);
    for (size_t si = 0; si != target.syllables.size(); ++si) {
      const TargetSyllable &s = target.syllables[si];
      std::vector<int32_t> fr;
      for (int32_t pi = s.first_sound; pi != s.end_sound; ++pi) {
        for (int32_t j = ev.slots[pi].start_frame; j < ev.slots[pi].end_frame; ++j) {
          if (j >= 0 && j < frames) fr.push_back(j);
        }
      }
      if (fr.empty()) {
        // no aligned frame: the frame at the first sound's start
        int32_t a = s.end_sound > s.first_sound
                        ? ev.slots[s.first_sound].start_frame
                        : 0;
        fr.push_back(std::min(std::max(a, 0), std::max(frames - 1, 0)));
      }
      if (frames == 0) continue;
      int32_t col = 0;
      for (size_t l = 0; l != layers.size(); ++l) {
        for (int32_t c = 0; c != dims[l]; ++c) {
          float sum = 0.0f;
          for (int32_t j : fr) sum += (*layers[l])[static_cast<size_t>(j) * dims[l] + c];
          pooled[col++] = sum / static_cast<float>(fr.size());
        }
      }
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int32_t c = 0; c != C; ++c) {
        double v = pooled[c] - zemb_mu_[c];
        const float *w = &zemb_w_[static_cast<size_t>(c) * zemb_dim_];
        for (int32_t k = 0; k != zemb_dim_; ++k) acc[k] += v * w[k];
      }
      const SyllableWindow &w = wins[si];
      for (int32_t t = w.start; t < w.end && t < T; ++t) {
        float *o = &out[static_cast<size_t>(t) * zd];
        for (int32_t k = 0; k != zemb_dim_; ++k) {
          o[k] = std::min(std::max(static_cast<float>(acc[k]), -5.0f), 5.0f);
        }
        o[zemb_dim_] = 1.0f;
      }
    }
    return out;
  }

  Ort::Env env_;
  std::unique_ptr<Ort::Session> sess_;
  float temperature_ = 1.0f;
  std::vector<double> platt_;
  int32_t ctx_len_ = 160;
  bool reg_ = false, lowmel_ = false, zemb_ = false;
  std::set<std::string> rules_;
  std::vector<float> zemb_mu_, zemb_w_;
  int32_t zemb_dim_ = 0;
  std::vector<std::string> layers_;
  std::vector<float> bank_, window_;
  int32_t bank_bins_ = 0;
  std::vector<double> taps_;
  int32_t skip_ = 0;
};

ToneScorer::ToneScorer() : impl_(std::make_unique<Impl>()) {}

ToneScorer::~ToneScorer() = default;

std::unique_ptr<ToneScorer> ToneScorer::Create(const Bundle &bundle,
                                               int32_t num_threads,
                                               std::string *error) {
  if (!bundle.Has("tone/onnx")) return nullptr;
  auto t = std::unique_ptr<ToneScorer>(new ToneScorer);
  try {
    t->impl_->Load(bundle, num_threads);
  } catch (const Ort::Exception &e) {
    if (error) *error = std::string("cannot load the tone model: ") + e.what();
    return nullptr;
  }
  return t;
}

const std::vector<std::string> &ToneScorer::LayerOutputs() const {
  return impl_->LayerOutputs();
}

std::vector<SyllableTone> ToneScorer::Score(const float *samples, int32_t n,
                                            const Target &target,
                                            const Evidence &ev,
                                            const AcousticOutput *ac) const {
  return impl_->Score(samples, n, target, ev, ac);
}

}  // namespace pronunciada
