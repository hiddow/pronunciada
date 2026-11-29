// pronunciada/csrc/pronunciation-prosody.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-prosody.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <utility>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "pronunciada/csrc/pronunciation-pitch.h"

namespace pronunciada {

class ProsodyScorer::Impl {
 public:
  Impl() : env_(ORT_LOGGING_LEVEL_ERROR, "pronunciada-prosody") {}

  void Load(const Bundle &b, int32_t num_threads) {
    Ort::SessionOptions so;
    so.SetLogSeverityLevel(3);
    so.SetIntraOpNumThreads(num_threads > 0 ? std::min(num_threads, 2) : 2);
    so.SetInterOpNumThreads(1);
    size_t n = 0;
    const uint8_t *onnx = b.Bytes("prosody/onnx", &n);
    sess_ = std::make_unique<Ort::Session>(env_, onnx, n, so);
    tone_ = b.Text("prosody/kind") == "tone";
    platt_ = b.Doubles("prosody/platt");
    ctx_len_ = b.Ints("prosody/ctx_len")[0];
    if (tone_) {
      temperature_ = static_cast<float>(b.Scalar("prosody/temperature"));
      for (const std::string &k : b.Lines("prosody/leniency")) rules_.insert(k);
    } else {
      lang_id_ = b.Ints("prosody/lang_id")[0];  // -1: the model takes no language
    }
    for (const std::string &k : b.Lines("prosody/inputs")) {
      reg_ = reg_ || k == "reg";
      lowmel_ = lowmel_ || k == "lowmel";
      zemb_ = zemb_ || k == "zemb";
    }
    if (zemb_) {
      zemb_mu_ = b.Floats("prosody/zemb_mu");
      zemb_w_ = b.Floats("prosody/zemb_W");
      zemb_dim_ = b.Shape("prosody/zemb_W")[1];
      layers_ = b.Lines("prosody/zemb_outputs");
    }
    if (lowmel_) {
      bank_ = b.Floats("prosody/lowmel_bank");
      bank_bins_ = b.Shape("prosody/lowmel_bank")[0];
      window_ = b.Floats("prosody/lowmel_window");
    }
  }

  bool IsTone() const { return tone_; }

  const std::vector<std::string> &LayerOutputs() const { return layers_; }

  std::vector<SyllableProsody> Score(const PitchTrack &tr, const float *samples,
                                     int32_t n, const Target &target,
                                     const Evidence &ev,
                                     const AcousticOutput *ac) const {
    int32_t ns = static_cast<int32_t>(target.syllables.size());
    std::vector<SyllableProsody> out(ns);
    if (ns == 0) return out;
    // which syllables go to the model
    std::vector<int32_t> rows;                          // syllable of each row
    std::vector<std::pair<int32_t, int32_t>> groups;    // stress: words [s0, s1)
    if (tone_) {
      bool any = false;
      for (const TargetSyllable &s : target.syllables) any = any || s.tone > 0;
      if (!any) return out;
      for (int32_t i = 0; i != ns; ++i) rows.push_back(i);  // all, in order
    } else {
      for (const TargetWord &w : target.words) {
        bool primary = false;
        for (int32_t i = w.first_syllable; i != w.end_syllable; ++i) {
          primary = primary || target.syllables[i].stress == 1;
        }
        if (w.end_syllable - w.first_syllable < 2 || !primary) continue;
        groups.emplace_back(w.first_syllable, w.end_syllable);
        for (int32_t i = w.first_syllable; i != w.end_syllable; ++i) rows.push_back(i);
      }
      if (rows.empty()) return out;
    }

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

    // one network input per row
    int32_t nr = static_cast<int32_t>(rows.size());
    int32_t width = dim + kNumContextMasks;
    std::vector<float> x(static_cast<size_t>(nr) * ctx_len_ * width);
    for (int32_t r = 0; r != nr; ++r) {
      ContextInput(feats, T, dim, wins, rows[r], ctx_len_,
                   &x[static_cast<size_t>(r) * ctx_len_ * width]);
    }
    auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    std::array<int64_t, 3> shape = {nr, ctx_len_, width};
    std::vector<Ort::Value> inputs;
    std::vector<const char *> in_names = {"x"};
    inputs.push_back(Ort::Value::CreateTensor<float>(mem, x.data(), x.size(),
                                                     shape.data(), shape.size()));
    std::vector<float> extra;
    std::vector<int64_t> lang(nr, lang_id_);
    std::array<int64_t, 2> extra_shape = {nr, kStressExtra};
    std::array<int64_t, 1> lang_shape = {nr};
    if (!tone_) {
      for (const auto &g : groups) StressExtra(feats, dim, wins, g, &extra);
      inputs.push_back(Ort::Value::CreateTensor<float>(
          mem, extra.data(), extra.size(), extra_shape.data(), 2));
      in_names.push_back("extra");
      if (lang_id_ >= 0) {
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            mem, lang.data(), lang.size(), lang_shape.data(), 1));
        in_names.push_back("lang");
      }
    }
    Ort::AllocatorWithDefaultOptions alloc;
    auto out_name = sess_->GetOutputNameAllocated(0, alloc);
    const char *out_names[] = {out_name.get()};
    auto res = sess_->Run(Ort::RunOptions{nullptr}, in_names.data(),
                          inputs.data(), inputs.size(), out_names, 1);
    const float *logits = res[0].GetTensorData<float>();

    if (!tone_) {
      // softmax over the syllables of each word; the probability of the
      // syllable that should carry the stress, calibrated
      int32_t k = 0;
      for (const auto &g : groups) {
        int32_t len = g.second - g.first;
        float m = -INFINITY, sum = 0.0f;
        for (int32_t j = 0; j != len; ++j) m = std::max(m, logits[k + j]);
        std::vector<float> pr(len);
        for (int32_t j = 0; j != len; ++j) {
          pr[j] = std::exp(logits[k + j] - m);
          sum += pr[j];
        }
        for (int32_t j = 0; j != len; ++j) {
          if (target.syllables[g.first + j].stress == 1) {
            SyllableProsody &o = out[g.first + j];
            o.stress_scored = true;
            o.stress_prob = Platt(pr[j] / sum);
            break;
          }
        }
        k += len;
      }
      return out;
    }

    for (int32_t i = 0; i != ns; ++i) {
      const TargetSyllable &s = target.syllables[i];
      if (s.tone <= 0) continue;
      SyllableProsody &o = out[i];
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
        o.tone_probs[k] = z[k] / sum;
        if (o.tone_probs[k] > o.tone_probs[best]) best = k;
      }
      o.tone_heard = best + 1;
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
        if (t >= 1 && t <= 5) p_acc += o.tone_probs[t - 1];
      }
      o.tone_prob = Platt(p_acc);
      o.tone_scored = true;
    }
    return out;
  }

 private:
  static constexpr int32_t kStressExtra = 7;

  double Platt(float prob) const {
    double p = std::min(std::max(static_cast<double>(prob), 1e-6), 1 - 1e-6);
    double lg = std::log(p / (1 - p));
    return 1.0 / (1.0 + std::exp(-(platt_[0] * lg + platt_[1])));
  }

  // Word-relative cues for the syllables of one word: log duration and log
  // nucleus duration, nucleus energy, nucleus mean and syllable maximum
  // log-F0 (each minus the word mean), nucleus F0 slope, nucleus voicing.
  static void StressExtra(const std::vector<float> &feats, int32_t dim,
                          const std::vector<SyllableWindow> &wins,
                          const std::pair<int32_t, int32_t> &word,
                          std::vector<float> *out) {
    size_t base = out->size();
    int32_t len = word.second - word.first;
    auto col = [&](int32_t a, int32_t b, int32_t c) {
      std::vector<float> v;
      for (int32_t t = a; t < b; ++t) v.push_back(feats[static_cast<size_t>(t) * dim + c]);
      return v;
    };
    auto mean = [](const std::vector<float> &v) {
      // NumPy's pairwise order only differs from this for 8 or more values
      // in the last bit
      double s = 0.0;
      for (float x : v) s += x;
      return static_cast<float>(s / v.size());
    };
    for (int32_t i = word.first; i != word.second; ++i) {
      const SyllableWindow &w = wins[i];
      int32_t na = w.nuc_start, nb = w.nuc_end;
      if (nb <= na) {
        na = w.start;
        nb = w.end;
      }
      std::vector<float> n0 = col(na, nb, 0), n1 = col(na, nb, 1), n2 = col(na, nb, 2);
      std::vector<float> s0 = col(w.start, w.end, 0);
      out->push_back(static_cast<float>(std::log(std::max(w.end - w.start, 1))));
      out->push_back(static_cast<float>(std::log(std::max(w.nuc_end - w.nuc_start, 1))));
      out->push_back(mean(n2));
      out->push_back(mean(n0));
      out->push_back(*std::max_element(s0.begin(), s0.end()));
      out->push_back(n0.back() - n0.front());
      out->push_back(mean(n1));
    }
    // the first five, relative to the word's mean
    for (int32_t c = 0; c != 5; ++c) {
      float sum = 0.0f;
      for (int32_t r = 0; r != len; ++r) sum += (*out)[base + r * kStressExtra + c];
      float m = sum / static_cast<float>(len);
      for (int32_t r = 0; r != len; ++r) (*out)[base + r * kStressExtra + c] -= m;
    }
  }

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
  bool tone_ = true;
  int32_t lang_id_ = -1;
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
};

ProsodyScorer::ProsodyScorer() : impl_(std::make_unique<Impl>()) {}

ProsodyScorer::~ProsodyScorer() = default;

std::unique_ptr<ProsodyScorer> ProsodyScorer::Create(const Bundle &bundle,
                                                     int32_t num_threads,
                                                     std::string *error) {
  if (!bundle.Has("prosody/onnx")) return nullptr;
  auto t = std::unique_ptr<ProsodyScorer>(new ProsodyScorer);
  try {
    t->impl_->Load(bundle, num_threads);
  } catch (const Ort::Exception &e) {
    if (error) *error = std::string("cannot load the prosody model: ") + e.what();
    return nullptr;
  }
  return t;
}

bool ProsodyScorer::IsTone() const { return impl_->IsTone(); }

const std::vector<std::string> &ProsodyScorer::LayerOutputs() const {
  return impl_->LayerOutputs();
}

std::vector<SyllableProsody> ProsodyScorer::Score(
    const PitchTrack &track, const float *samples, int32_t n,
    const Target &target, const Evidence &ev, const AcousticOutput *ac) const {
  return impl_->Score(track, samples, n, target, ev, ac);
}

}  // namespace pronunciada
