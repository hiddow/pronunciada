// pronunciada/csrc/pronunciation-acoustic-model.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-acoustic-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "kaldi-native-fbank/csrc/online-feature.h"
#include "onnxruntime_cxx_api.h"  // NOLINT
#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr int32_t kNumMelBins = 80;
constexpr int32_t kMinFbankFrames = 9;        // fewer: padded with silence
constexpr float kSilenceFeat = -15.942384719848633f;  // log-mel of silence
constexpr int32_t kEdgeFrame = 320;           // 20 ms

// (20 ms frames of non-speech before the speech, after it, frames in the
// clip); false for an empty or digitally silent clip.
bool SpeechFrames(const float *wav, int32_t len, const EdgePadOptions &o,
                  int32_t *lead, int32_t *trail, int32_t *frames) {
  int32_t n = len / kEdgeFrame;
  if (n == 0) return false;
  std::vector<double> db(n), x(kEdgeFrame);
  for (int32_t i = 0; i != n; ++i) {
    for (int32_t k = 0; k != kEdgeFrame; ++k) x[k] = wav[i * kEdgeFrame + k];
    double mean = SumPairwise(x) / kEdgeFrame;
    for (double &v : x) {
      v -= mean;
      v = v * v;
    }
    db[i] = 10.0 * std::log10(SumPairwise(x) / kEdgeFrame + 1e-12);
  }
  double p95 = Quantile(db, 0.95);
  if (p95 < -90) return false;
  // background noise: the quietest 60 ms
  double floor = kInf;
  if (n >= 3) {
    const double k = 1.0 / 3;
    for (int32_t i = 0; i + 2 < n; ++i) {
      floor = std::min(floor, db[i] * k + db[i + 1] * k + db[i + 2] * k);
    }
  } else {
    floor = *std::min_element(db.begin(), db.end());
  }
  double thr = std::min(std::max(p95 - o.rel_db, floor + o.noise_db), p95 - 6.0);
  int32_t first = -1, last = -1;
  for (int32_t i = 0; i != n; ++i) {
    if (db[i] >= thr) {
      if (first < 0) first = i;
      last = i;
    }
  }
  if (first < 0) return false;
  *lead = first;
  *trail = n - 1 - last;
  *frames = n;
  return true;
}

int32_t NumOutputFrames(int32_t num_fbank_frames) {
  return std::max((std::max(num_fbank_frames, kMinFbankFrames) - 7) / 2, 0);
}

}  // namespace

void EdgePad(const float *samples, int32_t n, const EdgePadOptions &o,
             int32_t *before, int32_t *after) {
  *before = *after = 0;
  double per_s = static_cast<double>(AcousticModel::kSampleRate) / kEdgeFrame;
  int32_t want = static_cast<int32_t>(std::nearbyint(o.target_s * per_s));
  if (want <= 0) return;
  int32_t lead = 0, trail = 0, frames = 0;
  if (!SpeechFrames(samples, n, o, &lead, &trail, &frames)) return;
  int32_t trig = static_cast<int32_t>(std::nearbyint(o.trigger_s * per_s));
  if (lead < std::min(trig, want)) *before = want - lead;
  if (trail < std::min(trig, want)) *after = want - trail;
}

std::vector<float> ComputeFbank(const float *samples, int32_t n,
                                int32_t *num_frames) {
  knf::FbankOptions opts;
  opts.frame_opts.samp_freq = AcousticModel::kSampleRate;
  opts.frame_opts.frame_shift_ms = 10.0f;
  opts.frame_opts.frame_length_ms = 25.0f;
  opts.frame_opts.dither = 0.0f;
  opts.frame_opts.preemph_coeff = 0.97f;
  opts.frame_opts.remove_dc_offset = true;
  opts.frame_opts.window_type = "povey";
  opts.frame_opts.round_to_power_of_two = true;
  opts.frame_opts.snip_edges = false;
  opts.mel_opts.num_bins = kNumMelBins;
  opts.mel_opts.low_freq = 20.0f;
  opts.mel_opts.high_freq = -400.0f;
  opts.use_energy = false;
  opts.use_power = true;
  opts.use_log_fbank = true;
  knf::OnlineFbank fbank(opts);
  fbank.AcceptWaveform(AcousticModel::kSampleRate, samples, n);
  fbank.InputFinished();
  int32_t T = fbank.NumFramesReady();
  int32_t rows = std::max(T, kMinFbankFrames);
  std::vector<float> out(static_cast<size_t>(rows) * kNumMelBins, kSilenceFeat);
  for (int32_t i = 0; i != T; ++i) {
    std::memcpy(&out[static_cast<size_t>(i) * kNumMelBins], fbank.GetFrame(i),
                sizeof(float) * kNumMelBins);
  }
  *num_frames = rows;
  return out;
}

class AcousticModel::Impl {
 public:
  Impl() : env_(ORT_LOGGING_LEVEL_ERROR, "pronunciada") {}

  void Init(const std::string *path, const void *data, size_t n,
            int32_t num_threads) {
    Ort::SessionOptions so;
    so.SetLogSeverityLevel(3);
    // one preallocated block per input shape otherwise: every clip length is
    // a new shape
    so.DisableMemPattern();
    if (num_threads > 0) {
      so.SetIntraOpNumThreads(num_threads);
      so.SetInterOpNumThreads(1);
    }
    if (path) {
      sess_ = std::make_unique<Ort::Session>(env_, path->c_str(), so);
    } else {
      sess_ = std::make_unique<Ort::Session>(env_, data, n, so);
    }
    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t i = 0; i != sess_->GetOutputCount(); ++i) {
      outputs_.push_back(sess_->GetOutputNameAllocated(i, alloc).get());
    }
  }

  bool HasOutput(const std::string &name) const {
    return std::find(outputs_.begin(), outputs_.end(), name) != outputs_.end();
  }

  // One model run on fbank features; the outputs keep rows [skip, skip + keep)
  AcousticOutput Forward(std::vector<float> feats, int32_t num_fbank,
                         int32_t skip, int32_t keep,
                         const std::vector<std::string> &extra) const {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    std::array<int64_t, 3> shape = {1, num_fbank, kNumMelBins};
    int64_t len = num_fbank;
    std::array<int64_t, 1> len_shape = {1};
    std::array<Ort::Value, 2> inputs = {
        Ort::Value::CreateTensor<float>(mem, feats.data(), feats.size(),
                                        shape.data(), shape.size()),
        Ort::Value::CreateTensor<int64_t>(mem, &len, 1, len_shape.data(), 1)};
    const char *input_names[] = {"x", "x_lens"};
    std::vector<const char *> names = {"log_probs", "log_probs_len"};
    for (const std::string &e : extra) names.push_back(e.c_str());
    auto res = sess_->Run(Ort::RunOptions{nullptr}, input_names, inputs.data(),
                          2, names.data(), names.size());

    AcousticOutput out;
    auto lp_shape = res[0].GetTensorTypeAndShapeInfo().GetShape();
    int32_t n = static_cast<int32_t>(res[1].GetTensorData<int64_t>()[0]);
    out.vocab = static_cast<int32_t>(lp_shape[2]);
    if (keep < 0) {
      skip = 0;
      keep = n;
    }
    skip = std::min(skip, n);
    keep = std::min(keep, n - skip);
    out.num_frames = keep;
    const float *lp = res[0].GetTensorData<float>();
    out.log_probs.assign(lp + static_cast<size_t>(skip) * out.vocab,
                         lp + static_cast<size_t>(skip + keep) * out.vocab);
    for (size_t k = 0; k != extra.size(); ++k) {
      // [T, 1, C] or [1, T, C]: either way the frames are consecutive rows
      auto sh = res[2 + k].GetTensorTypeAndShapeInfo().GetShape();
      int32_t dim = static_cast<int32_t>(sh.back());
      const float *v = res[2 + k].GetTensorData<float>();
      out.layers[extra[k]].assign(v + static_cast<size_t>(skip) * dim,
                                  v + static_cast<size_t>(skip + keep) * dim);
      out.layer_dim[extra[k]] = dim;
    }
    return out;
  }

 private:
  Ort::Env env_;
  std::unique_ptr<Ort::Session> sess_;
  std::vector<std::string> outputs_;
};

AcousticModel::AcousticModel() : impl_(std::make_unique<Impl>()) {}

AcousticModel::~AcousticModel() = default;

std::unique_ptr<AcousticModel> AcousticModel::Create(const std::string &path,
                                                     int32_t num_threads,
                                                     std::string *error) {
  auto m = std::unique_ptr<AcousticModel>(new AcousticModel);
  try {
    m->impl_->Init(&path, nullptr, 0, num_threads);
  } catch (const Ort::Exception &e) {
    if (error) *error = std::string("cannot load the model: ") + e.what();
    return nullptr;
  }
  return m;
}

std::unique_ptr<AcousticModel> AcousticModel::Create(const void *data, size_t n,
                                                     int32_t num_threads,
                                                     std::string *error) {
  auto m = std::unique_ptr<AcousticModel>(new AcousticModel);
  try {
    m->impl_->Init(nullptr, data, n, num_threads);
  } catch (const Ort::Exception &e) {
    if (error) *error = std::string("cannot load the model: ") + e.what();
    return nullptr;
  }
  return m;
}

bool AcousticModel::HasOutput(const std::string &name) const {
  return impl_->HasOutput(name);
}

namespace {

double Rms(const float *x, int32_t n) {
  std::vector<double> sq(n);
  for (int32_t i = 0; i != n; ++i) sq[i] = static_cast<double>(x[i]) * x[i];
  return n ? std::sqrt(SumPairwise(sq) / n) : 0.0;
}

}  // namespace

AcousticOutput AcousticModel::Run(const float *samples, int32_t n,
                                  const EdgePadOptions &pad,
                                  const std::vector<std::string> &extra,
                                  const CarrierOptions *carriers) const {
  int32_t num_fbank = 0;
  std::vector<float> feats = ComputeFbank(samples, n, &num_fbank);
  int32_t before = 0, after = 0;
  EdgePad(samples, n, pad, &before, &after);
  int32_t lead = 0, trail = 0, frames = 0;
  if (carriers && !carriers->recordings.empty() &&
      SpeechFrames(samples, n, pad, &lead, &trail, &frames) &&
      (frames - lead - trail) * static_cast<double>(kEdgeFrame) / kSampleRate <=
          carriers->max_speech_s) {
    // each carrier at the clip's own speech level, then a gap, the clip and
    // the trailing pad; its frames are dropped from the output
    double ra = Rms(samples + lead * kEdgeFrame, (frames - trail - lead) * kEdgeFrame);
    int32_t gap = std::max(before, static_cast<int32_t>(std::nearbyint(
                                       carriers->gap_s * kSampleRate / kEdgeFrame)));
    int32_t n_out = NumOutputFrames(num_fbank);
    std::vector<AcousticOutput> outs;
    for (const std::vector<float> &rec : carriers->recordings) {
      std::vector<float> car = rec;
      int32_t cl = 0, ct = 0, cn = 0;
      if (ra > 0 && SpeechFrames(car.data(), car.size(), pad, &cl, &ct, &cn)) {
        double rb = Rms(car.data() + cl * kEdgeFrame, (cn - ct - cl) * kEdgeFrame);
        if (rb > 0) {
          for (float &v : car) {
            v = std::min(std::max(static_cast<float>(v * (ra / rb)), -1.0f), 1.0f);
          }
        }
      }
      std::vector<float> x(car);
      x.resize(car.size() + static_cast<size_t>(gap) * kEdgeFrame, 0.0f);
      int32_t head = static_cast<int32_t>(x.size()) / kEdgeFrame;
      x.insert(x.end(), samples, samples + n);
      x.resize(x.size() + static_cast<size_t>(after) * kEdgeFrame, 0.0f);
      int32_t nf = 0;
      std::vector<float> fx = ComputeFbank(x.data(), x.size(), &nf);
      outs.push_back(impl_->Forward(std::move(fx), nf, head, n_out, extra));
    }
    // the model's hearing averaged over the carriers
    AcousticOutput out = outs[0];
    size_t m = outs.size(), len = out.log_probs.size();
    std::vector<double> st(m);
    for (size_t i = 0; i != len; ++i) {
      double mx = -INFINITY;
      for (size_t c = 0; c != m; ++c) {
        st[c] = outs[c].log_probs[i];
        mx = std::max(mx, st[c]);
      }
      std::vector<double> e(m);
      for (size_t c = 0; c != m; ++c) e[c] = std::exp(st[c] - mx);
      out.log_probs[i] = static_cast<float>(mx + std::log(SumPairwise(e) / m));
    }
    for (auto &kv : out.layers) {
      std::vector<float> &v = kv.second;
      for (size_t i = 0; i != v.size(); ++i) {
        float acc = 0.0f;
        for (size_t c = 0; c != m; ++c) acc += outs[c].layers.at(kv.first)[i];
        v[i] = acc / static_cast<float>(m);
      }
    }
    out.fbank = std::move(feats);
    out.num_fbank = num_fbank;
    return out;
  }
  if (before == 0 && after == 0) {
    std::vector<float> keep = feats;
    AcousticOutput out = impl_->Forward(std::move(feats), num_fbank, 0, -1, extra);
    out.fbank = std::move(keep);
    out.num_fbank = num_fbank;
    return out;
  }
  std::vector<float> own = feats;
  int32_t own_frames = num_fbank;
  // A clip trimmed tightly around the speech hides its first and last sounds
  // from the model. It hears the clip with silence added; its output is cut
  // back to the clip's own frames, so the timeline does not change.
  int32_t n_out = NumOutputFrames(num_fbank);
  std::vector<float> padded(static_cast<size_t>(before + after) * kEdgeFrame + n,
                            0.0f);
  std::copy(samples, samples + n,
            padded.begin() + static_cast<size_t>(before) * kEdgeFrame);
  int32_t padded_fbank = 0;
  feats = ComputeFbank(padded.data(), static_cast<int32_t>(padded.size()),
                       &padded_fbank);
  AcousticOutput out =
      impl_->Forward(std::move(feats), padded_fbank, before, n_out, extra);
  out.fbank = std::move(own);
  out.num_fbank = own_frames;
  return out;
}

}  // namespace pronunciada
