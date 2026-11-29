// pronunciada/csrc/pronunciation-scorer-impl.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-scorer-impl.h"

#include <algorithm>
#include <chrono>  // NOLINT
#include <cmath>
#include <limits>
#include <utility>

#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-delivery.h"
#include "pronunciada/csrc/pronunciation-lattice.h"
#include "pronunciada/csrc/pronunciation-math.h"

namespace pronunciada {

namespace {

constexpr double kMinAudioS = 0.25;
constexpr float kSilencePeak = 1e-4f;
constexpr double kBig = std::numeric_limits<double>::max();

double NowMs() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(
             Clock::now().time_since_epoch())
      .count();
}

double Round3(double x) { return std::round(x * 1000.0) / 1000.0; }

// Start time of output frame j
double FrameToTime(int32_t j) {
  return j * AcousticModel::kFrameShift + AcousticModel::kTimeOffset;
}

// The audio check's signal-to-noise estimate (pronunciada/quality.py
// measure): 95th minus 10th percentile of the level of 20 ms frames, in dB,
// rounded to four decimals. NaN for an empty or digitally silent recording.
double SnrDb(const float *wav, int32_t n) {
  const int32_t kFrame = 320;
  int32_t frames = n / kFrame;
  if (frames == 0) return kNaN;
  std::vector<double> db(frames), x(kFrame);
  for (int32_t i = 0; i != frames; ++i) {
    for (int32_t k = 0; k != kFrame; ++k) x[k] = wav[i * kFrame + k];
    double mean = SumPairwise(x) / kFrame;
    for (double &v : x) {
      v -= mean;
      v = v * v;
    }
    db[i] = 10.0 * std::log10(SumPairwise(x) / kFrame + 1e-12);
  }
  double p10 = Quantile(db, 0.10), p95 = Quantile(db, 0.95);
  if (p95 < -90) return kNaN;
  return std::round((p95 - p10) * 1e4) / 1e4;
}

// A word whose reference pronunciation is a guess is moved towards
// acceptance by `shift` log-odds (pronunciada/uncertain_word.py)
double ApplyShift(double prob, double shift) {
  if (!(prob > 0.0 && prob < 1.0)) return prob;
  double p = std::min(std::max(prob, 1e-6), 1 - 1e-6);
  return 1.0 / (1.0 + std::exp(-(std::log(p / (1 - p)) + shift)));
}

}  // namespace

std::unique_ptr<PronunciationScorer::Impl> PronunciationScorer::Impl::Create(
    const PronunciationScorerConfig &config, const void *model,
    size_t model_size, const void *bundle, size_t bundle_size) {
  auto impl = std::make_unique<Impl>();
  std::string error;
  impl->bundle_ = bundle ? Bundle::FromBuffer(bundle, bundle_size, &error)
                         : Bundle::FromFile(config.bundle, &error);
  if (!impl->bundle_) {
    fprintf(stderr, "pronunciada: %s\n", error.c_str());
    return nullptr;
  }
  if (model) {
    impl->model_ =
        AcousticModel::Create(model, model_size, config.num_threads, &error);
  } else if (!config.model.empty()) {
    impl->model_ = AcousticModel::Create(config.model, config.num_threads, &error);
  }
  if (!impl->model_ && (model || !config.model.empty())) {
    fprintf(stderr, "pronunciada: %s\n", error.c_str());
    return nullptr;
  }
  if (!impl->Load(config)) return nullptr;
  return impl;
}

bool PronunciationScorer::Impl::Load(const PronunciationScorerConfig &config) {
  config_ = config;
  const Bundle &b = *bundle_;
  lang_ = b.Text("meta/lang");
  tokens_ = b.Lines("meta/tokens");
  for (size_t i = 0; i != tokens_.size(); ++i) {
    token_id_[tokens_[i]] = static_cast<int32_t>(i);
  }
  pad_.target_s = b.Scalar("meta/edge_target_s");
  pad_.trigger_s = b.Scalar("meta/edge_trigger_s");
  pad_.rel_db = b.Scalar("meta/edge_rel_db");
  pad_.noise_db = b.Scalar("meta/edge_noise_db");
  if (b.Has("carrier/count")) {
    int32_t nc = b.Ints("carrier/count")[0];
    for (int32_t k = 0; k != nc; ++k) {
      carriers_.recordings.push_back(b.Floats("carrier/" + std::to_string(k)));
    }
    if (nc) {
      carriers_.max_speech_s = b.Scalar("carrier/max_speech_s");
      carriers_.gap_s = b.Scalar("carrier/gap_s");
    }
  }
  has_adapter_ = adapter_.Load(b);
  classes_.Load(b);
  has_native_ = native_.Load(b);
  dist_ = b.Floats("dist");
  universal_.Load(b, "universal");
  has_sound_ = b.Has("model/sound/num");
  if (has_sound_) sound_.Load(b, "sound");
  word_.Load(b, "word");
  word_reg_.Load(b, "word_reg");
  sentence_.Load(b, "sentence");
  universal_bias_ = b.Scalar("meta/universal_bias");
  sound_bias_ = b.Scalar("meta/sound_bias");
  int32_t n_caps = b.Ints("caps/count")[0];
  if (n_caps) cap_features_ = b.Lines("caps/features");
  for (int32_t k = 0; k != n_caps; ++k) {
    std::string p = "caps/" + std::to_string(k) + "/";
    ContrastCap cap;
    for (const std::string &m : b.Lines(p + "members")) cap.members.insert(m);
    for (const std::string &line : b.Lines(p + "gate")) {
      std::vector<std::string> kv = SplitString(line, '\t');
      auto &set = cap.gate[kv[0]];
      if (kv.size() > 1) {
        for (const std::string &tok : SplitString(kv[1], ' ')) set.insert(tok);
      }
    }
    cap.coef = b.Doubles(p + "coef");
    cap.b = b.Scalar(p + "b");
    cap.offset = b.Scalar(p + "offset");
    caps_.push_back(std::move(cap));
  }
  omission_coef_ = b.Doubles("omission/coef");
  omission_clip_ = b.Scalar("omission/clip");
  uncertain_shift_ = b.Scalar("meta/uncertain_shift");
  has_uncertain_shift_ = uncertain_shift_ == uncertain_shift_;
  // ---- tones and word stress
  std::string error;
  if (config.prosody) {
    prosody_ = ProsodyScorer::Create(b, config.num_threads, &error);
  }
  if (!prosody_ && !error.empty()) {
    fprintf(stderr, "pronunciada: %s\n", error.c_str());
    return false;
  }
  if (b.Has("pitch/resample_taps")) {
    pitch_taps_ = b.Doubles("pitch/resample_taps");
    pitch_skip_ = b.Ints("pitch/resample_skip")[0];
  }
  if (prosody_ && (model_ || config.external_model)) {
    layers_ = prosody_->LayerOutputs();
    for (const std::string &name : layers_) {
      if (model_ && !model_->HasOutput(name)) {
        fprintf(stderr,
                "pronunciada: the model file does not declare the internal "
                "layer '%s' that the tone and stress models read; they run on "
                "pitch alone. Use the scoring copy of the model "
                "(model.q4.scoring.onnx).\n",
                name.c_str());
        layers_.clear();
        break;
      }
    }
  }
  if (b.Has("prosody_word/coef")) {
    prosody_word_coef_ = b.Doubles("prosody_word/coef");
    prosody_word_c_len_ = b.Scalar("prosody_word/c_len");
    prosody_word_c_str_ = b.Scalar("prosody_word/c_str");
  }
  // ---- human-scale scores
  if (b.Has("layers/keys")) {
    std::vector<std::string> keys = b.Lines("layers/keys");
    std::vector<std::string> outs = b.Lines("layers/outputs");
    for (size_t k = 0; k != keys.size(); ++k) layer_output_[keys[k]] = outs[k];
  }
  // ---- per-sound heads: they read encoder stacks 1, 3 and 5
  heads_.Load(b);
  has_identity_ = identity_.Load(b);
  has_lang_id_ = lang_id_.Load(b, lang_);
  insertion_ = lang_ == "ko" || (lang_ == "ja" && b.Has("word_step/c0"));
  word_alternatives_ = b.Has("meta/word_alternatives") && b.Ints("meta/word_alternatives")[0] != 0;
  has_length_ = length_.Load(b, tokens_);
  if (b.Has("word_step/c0")) {
    for (const char *k : {"c0", "a_id", "k_id", "a_len", "k_len", "a_mm", "cap", "a_long",
                          "k_long", "a_ins", "k_ins"}) {
      step_[k] = b.Scalar(std::string("word_step/") + k);
    }
    std::vector<std::string> ok = b.Lines("word_step/offset_keys");
    std::vector<double> ov = b.Doubles("word_step/offsets");
    for (size_t q = 0; q != ok.size(); ++q) step_offsets_[ok[q]] = ov[q];
    step_offset_global_ = b.Scalar("word_step/offset_global");
  }
  if (b.Has("word_lang/features")) {
    wl_features_ = b.Lines("word_lang/features");
    wl_coef_ = b.Doubles("word_lang/coef");
    wl_b0_ = b.Scalar("word_lang/b0");
    wl_clip_ = b.Scalar("word_lang/clip");
    wl_oov_shift_ = b.Scalar("word_lang/oov_shift");
  }
  if ((!heads_.Empty() || has_identity_ || has_lang_id_) && (model_ || config.external_model)) {
    for (const char *k : {"enc1", "enc3", "enc5"}) {
      const std::string &name = layer_output_.at(k);
      if (model_ && !model_->HasOutput(name)) {
        fprintf(stderr,
                "pronunciada: the model file does not declare the internal layer "
                "'%s'; the contrast and identity heads are skipped. Use the "
                "scoring copy of the model (model.q4.scoring.onnx).\n",
                name.c_str());
        heads_ = ContrastHeads();
        has_identity_ = false;
        has_lang_id_ = false;
        break;
      }
      if (std::find(layers_.begin(), layers_.end(), name) == layers_.end()) {
        layers_.push_back(name);
      }
    }
  }
  delivery_ = config.delivery && b.Has("layers/keys");
  if (delivery_) {
    has_word_score_ = b.Has("model/word_score/num");
    if (has_word_score_) {
      word_score_.Load(b, "word_score");
      word_score_proj_ = LoadProjection(b, "word_score_proj/");
    }
    has_sound_score_ = b.Has("model/sound_score/num");
    if (has_sound_score_) {
      sound_score_.Load(b, "sound_score");
      sound_score_blend_ = b.Scalar("sound_score/blend");
      ctx_mu_ = b.Floats("sound_ctx/mu");
      ctx_sd_ = b.Floats("sound_ctx/sd");
      ctx_w_ = b.Floats("sound_ctx/W");
      ctx_b_ = b.Floats("sound_ctx/b");
      proto_mu_ = b.Floats("sound_proto/mu");
      proto_sd_ = b.Floats("sound_proto/sd");
      proto_p_ = b.Floats("sound_proto/P");
      std::vector<std::string> ph = b.Lines("sound_proto/phones");
      for (size_t i = 0; i != ph.size(); ++i) proto_index_[ph[i]] = i;
      has_sound_rank_ = b.Has("model/sound_rank/num");
      if (has_sound_rank_) {
        sound_rank_.Load(b, "sound_rank");
        sound_rank_weight_ = b.Scalar("sound_rank/weight");
      }
    }
    sentence_proj_ = LoadProjection(b, "sentence_proj/");
    for (const std::string &c : sentence_.NumColumns()) {
      sentence_reads_delivery_ = sentence_reads_delivery_ || c == "v_int_mean";
    }
    seq_ = SentenceHead::Create(b, &error);
    if (!seq_ && !error.empty()) {
      fprintf(stderr, "pronunciada: %s\n", error.c_str());
      return false;
    }
    if (seq_) {
      seq_weight_ = b.Scalar("seq/weight");
      seq_sound_weight_ = b.Scalar("seq/sound_weight");
      seq_word_weight_ = b.Scalar("seq/word_weight");
    }
    if (b.Has("nativeness/layers")) {
      nat_layers_ = b.Lines("nativeness/layers");
      nat_mu_ = b.Doubles("nativeness/mu");
      nat_sd_ = b.Doubles("nativeness/sd");
      nat_w_ = b.Doubles("nativeness/W");
      nat_b_ = b.Scalar("nativeness/b");
      nat_ref_ = b.Doubles("nativeness/reference");
      nat_calib_ = b.Doubles("nativeness/calibration");
      if (b.Has("nativeness/penalty")) nat_penalty_ = b.Doubles("nativeness/penalty");
    }
    if (b.Has("sentence_recal/scores")) {
      for (const std::string &k : b.Lines("sentence_recal/scores")) {
        recal_[k] = b.Doubles("sentence_recal/" + k);
      }
    }
    // every layer these read, plus the prosody model's
    std::vector<std::string> need;
    auto add_key = [&](const std::string &key) {
      std::string k = key.substr(0, key.find('.'));
      const std::string &name = layer_output_.at(k);
      if (std::find(need.begin(), need.end(), name) == need.end()) need.push_back(name);
    };
    for (const std::string &k : word_score_proj_.layers) add_key(k);
    for (const std::string &k : sentence_proj_.layers) add_key(k);
    for (const std::string &k : nat_layers_) add_key(k);
    if (seq_) {
      for (const std::string &k : seq_->Layers()) add_key(k);
    }
    if (has_sound_score_) {
      for (const char *k : {"enc1", "enc3", "enc5"}) add_key(k);
    }
    for (const std::string &name : need) {
      if (model_ && !model_->HasOutput(name)) {
        fprintf(stderr,
                "pronunciada: the model file does not declare the internal "
                "layer '%s'; the human-scale scores are skipped. Use the "
                "scoring copy of the model (model.q4.scoring.onnx).\n",
                name.c_str());
        delivery_ = false;
        break;
      }
      if (std::find(layers_.begin(), layers_.end(), name) == layers_.end()) {
        layers_.push_back(name);
      }
    }
  }
  if (b.Has("stress_rel/coef")) {
    rel_mu_ = b.Doubles("stress_rel/rel_mu");
    rel_sd_ = b.Doubles("stress_rel/rel_sd");
    rel_median_ = b.Doubles("stress_rel/rel_median");
    rel_coef_ = b.Doubles("stress_rel/coef");
    rel_b0_ = b.Scalar("stress_rel/b0");
    rel_shift_ = b.Scalar("stress_rel/shift");
  }
  if (b.Has("contrast_word/knee")) {
    contrast_knee_ = b.Doubles("contrast_word/knee");
    contrast_width_ = b.Scalar("contrast_word/width");
    contrast_floor_ = b.Scalar("contrast_word/floor");
  }
  has_char_ = prosody_ && prosody_->IsTone() && b.Has("model/char/num");
  if (has_char_) char_.Load(b, "char");
  if (config.debug) {
    fprintf(stderr,
            "pronunciada: language %s, %zu tokens, adapter %s, %d cap(s), "
            "%s %s\n",
            lang_.c_str(), tokens_.size(), has_adapter_ ? "yes" : "no", n_caps,
            prosody_ && !prosody_->IsTone() ? "stress" : "tones",
            prosody_ ? (layers_.empty() ? "pitch only" : "yes") : "no");
  }
  return true;
}

PronunciationScorer::Impl::Projection PronunciationScorer::Impl::LoadProjection(
    const Bundle &b, const std::string &prefix) {
  Projection p;
  if (!b.Has(prefix + "W")) return p;
  p.layers = b.Lines(prefix + "layers");
  p.names = b.Lines(prefix + "names");
  p.mu = b.Doubles(prefix + "mu");
  p.sd = b.Doubles(prefix + "sd");
  p.w = b.Doubles(prefix + "W");
  p.b = b.Doubles(prefix + "b");
  return p;
}

// Word-level contrast factor (pronunciada/contrast_word.py): 1 while the
// lowest contrast log-odds of the word's judged sounds is above a knee placed
// at a low native quantile, then falling to `floor` over `width`.
bool PronunciationScorer::Impl::ContrastWordFactor(const std::vector<double> &cap,
                                                   int32_t a, int32_t b,
                                                   double s,
                                                   double *factor) const {
  if (contrast_knee_.empty()) return false;
  double lo = kInf;
  for (int32_t i = a; i != b; ++i) {
    if (IsFinite(cap[i])) lo = std::min(lo, cap[i]);
  }
  if (lo == kInf) return false;
  const std::vector<double> &k = contrast_knee_;
  s = std::min(std::max(s, 0.0), 1.0);
  double knee = s <= 0.5 ? k[0] + (k[1] - k[0]) * 2 * s
                         : k[1] + (k[2] - k[1]) * (2 * s - 1);
  double t = std::min(std::max((knee - lo) / contrast_width_, 0.0), 1.0);
  *factor = 1.0 - (1.0 - contrast_floor_) * t;
  return true;
}

// P(the word's tones, or its stress, are right) from the lowest and
// second-lowest log-odds over its scored syllables (pronunciada/scorer.py
// _pros_prob)
double PronunciationScorer::Impl::ProsodyWordFactor(
    const std::vector<double> &probs, double s) const {
  std::vector<double> q;
  for (double p : probs) q.push_back(Logit(p));
  std::sort(q.begin(), q.end());
  const std::vector<double> &c = prosody_word_coef_;
  double z = c[0] + c[1] * q[0] + c[2] * (q.size() > 1 ? q[1] : q[0]) +
             c[3] * static_cast<double>(q.size());
  double zl = z + prosody_word_c_len_, zs = z + prosody_word_c_str_;
  return Sigmoid(BlendLogit(zl, std::min(zs, zl), s));
}

// pronunciada/stress_rel.py factor(): a logistic regression of the stress
// evidence with its interactions with the reliability of the pitch and
// energy evidence for the word, moved towards acceptance by a fixed shift.
// reliability: voiced share, mean voicing probability and mean energy over
// the word, log number of syllables, clip SNR, speaking rate (NaN = unknown).
double PronunciationScorer::Impl::StressReliabilityFactor(
    const std::vector<double> &probs, const std::vector<double> &reliability,
    double s) const {
  std::vector<double> q;
  for (double p : probs) {
    double c = Clip(p, 1e-6, 1 - 1e-6);
    q.push_back(std::log(c / (1 - c)));
  }
  std::sort(q.begin(), q.end());
  double f[3] = {q[0], q.size() > 1 ? q[1] : q[0], static_cast<double>(q.size())};
  size_t nr = rel_mu_.size();
  std::vector<double> x(f, f + 3), rz(nr);
  for (size_t k = 0; k != nr; ++k) {
    double v = IsFinite(reliability[k]) ? reliability[k] : rel_median_[k];
    rz[k] = (v - rel_mu_[k]) / rel_sd_[k];
  }
  for (size_t k = 0; k != nr; ++k) x.push_back(f[0] * rz[k]);
  for (size_t k = 0; k != nr; ++k) x.push_back(rz[k]);
  double z = 0.0;
  for (size_t k = 0; k != x.size(); ++k) z += x[k] * rel_coef_[k];
  z += rel_b0_;
  // strictness: the shipped channel's own spread around s = 0.5
  const std::vector<double> &c = prosody_word_coef_;
  double z0 = c[0] + c[1] * f[0] + c[2] * f[1] + c[3] * f[2];
  double zl = z0 + prosody_word_c_len_;
  double zs = std::min(z0 + prosody_word_c_str_, zl);
  s = std::min(std::max(s, 0.0), 1.0);
  z += ((1 - s) * zl + s * zs) - (0.5 * zl + 0.5 * zs);
  return 1.0 / (1.0 + std::exp(-(z + rel_shift_)));
}

bool PronunciationScorer::Impl::CheckTarget(const Target &target,
                                            std::string *error) const {
  if (!target.lang.empty() && target.lang != lang_) {
    *error = "target is for '" + target.lang + "', the bundle is for '" +
             lang_ + "'";
    return false;
  }
  if (target.sounds.empty()) {
    *error = "no scorable sounds in the target";
    return false;
  }
  for (const TargetSound &p : target.sounds) {
    std::vector<std::string> cps = SplitUtf8(p.ipa);
    if (cps.empty() || classes_.IsModifier(cps[0])) {
      *error = "'" + p.ipa + "' is not a sound (docs/PHONES.md)";
      return false;
    }
  }
  return true;
}

// Per sound, the capped log-odds of the contrast caps that fire (NaN where
// none does): a small logistic on the raw evidence of one sound.
std::vector<double> PronunciationScorer::Impl::CapLogits(const Table &tab) const {
  int32_t n = tab.rows;
  std::vector<double> out(n, kNaN);
  if (caps_.empty() || n == 0) return out;
  const std::vector<std::string> &phone = tab.text.at("phone");
  const std::vector<std::string> &comp = tab.text.at("comp_tok");
  std::vector<const std::vector<double> *> cols;
  for (const std::string &f : cap_features_) cols.push_back(&tab.num.at(f));
  for (const ContrastCap &c : caps_) {
    for (int32_t i = 0; i != n; ++i) {
      if (!c.members.count(phone[i]) || comp[i].empty()) continue;
      auto g = c.gate.find(phone[i]);
      if (g == c.gate.end()) g = c.gate.find("*");
      if (g == c.gate.end() || !g->second.count(comp[i])) continue;
      double z = 0.0;
      for (size_t k = 0; k != cols.size(); ++k) {
        double v = (*cols[k])[i];
        // nan -> 0, +inf -> 30, -inf -> -30, then clipped to [-30, 30]
        v = v != v ? 0.0 : std::min(std::max(v, -30.0), 30.0);
        z += v * c.coef[k];
      }
      z = z + c.b + c.offset;
      out[i] = out[i] == out[i] ? std::min(out[i], z) : z;
    }
  }
  return out;
}

// P(the word was said): logistic on the largest and mean llr_del of its
// sounds (pronunciada/scorer.py _present_prob)
double PronunciationScorer::Impl::PresentProb(const std::vector<double> &llr_del,
                                              int32_t a, int32_t b) const {
  std::vector<double> d;
  for (int32_t i = a; i != b; ++i) {
    double v = llr_del[i];
    if (v != v) {
      v = 0.0;
    } else if (v == kInf) {
      v = kBig;
    } else if (v == kNegInf) {
      v = -kBig;
    }
    d.push_back(Clip(v, -omission_clip_, omission_clip_));
  }
  double mx = *std::max_element(d.begin(), d.end());
  double mean = SumPairwise(d) / d.size();
  const std::vector<double> &c = omission_coef_;
  double z = c[0] + c[1] * mx + c[2] * mean + c[3] * (d.size() == 1 ? 1.0 : 0.0) +
             c[4] * (d.size() == 2 ? 1.0 : 0.0);
  return Sigmoid(z);
}

// Mandarin: one score per character (pronunciada/char_score.py). Trees on
// the syllable's tone evidence, its sounds' evidence and its word's sound
// evidence, read at strictness 0.5 whatever the strictness of the call;
// the score is 1 - P(a teacher marks the character wrong).
void PronunciationScorer::Impl::CharScores(
    const Target &target, const Evidence &ev, const Table &tab,
    const std::vector<double> &s_zl, const std::vector<double> &s_zs,
    const std::vector<double> &wzl, const std::vector<double> &wzs,
    const std::vector<double> &cap, const std::vector<SyllableProsody> &tones,
    PronunciationResult *r) const {
  auto lg = [](double p) {
    return std::log(Clip(p, 1e-6, 1 - 1e-6) / Clip(1 - p, 1e-6, 1.0));
  };
  // np.min / np.mean of a possibly empty selection
  auto mn = [](const std::vector<double> &x) {
    if (x.empty()) return kNaN;
    double m = kInf;
    for (double v : x) {
      if (v != v) return kNaN;
      m = std::min(m, v);
    }
    return m;
  };
  auto me = [](const std::vector<double> &x) {
    return x.empty() ? kNaN : SumPairwise(x) / x.size();
  };
  int32_t n = static_cast<int32_t>(target.syllables.size());
  int32_t np = static_cast<int32_t>(target.sounds.size());
  std::vector<double> p05(np);
  for (int32_t i = 0; i != np; ++i) {
    p05[i] = Sigmoid(BlendLogit(s_zl[i], s_zs[i], 0.5));
  }
  const std::vector<double> &llr = tab.num.at("llr_sub");
  const std::vector<double> &z = tab.num.at("z_llr_sub");
  const std::vector<double> &pk = tab.num.at("peak_post");
  const std::vector<double> &llr_del = tab.num.at("llr_del");
  auto one_hot = [](int32_t tone, std::vector<double> *row) {
    int32_t t = std::min(std::max(tone, 0), 5);
    for (int32_t k = 0; k != 6; ++k) row->push_back(k == t ? 1.0 : 0.0);
  };
  for (int32_t si = 0; si != n; ++si) {
    const TargetSyllable &sy = target.syllables[si];
    if (sy.tone <= 0 || !tones[si].tone_scored) continue;
    int32_t a = sy.first_sound, b = sy.end_sound;
    std::vector<double> row;
    // tone: its log-odds, the five tone posteriors, the expected tone and
    // the tones around it, length and position
    row.push_back(lg(tones[si].tone_prob));
    for (int k = 0; k != 5; ++k) row.push_back(lg(tones[si].tone_probs[k]));
    one_hot(sy.tone, &row);
    one_hot(si > 0 ? target.syllables[si - 1].tone : 0, &row);
    one_hot(si + 1 < n ? target.syllables[si + 1].tone : 0, &row);
    int32_t frames =
        b > a ? std::max(ev.slots[b - 1].end_frame - ev.slots[a].start_frame, 1)
              : 1;
    row.push_back(std::log1p(static_cast<double>(frames)));
    row.push_back(static_cast<double>(si) / std::max(n - 1, 1));
    row.push_back(si == n - 1 ? 1.0 : 0.0);
    row.push_back(si == 0 ? 1.0 : 0.0);
    // sounds: all of them, the onset, the nucleus and the coda
    std::vector<int32_t> idx, nuc, on, co;
    for (int32_t i = a; i != b; ++i) {
      idx.push_back(i);
      if (target.sounds[i].nucleus) nuc.push_back(i);
    }
    for (int32_t i : idx) {
      if (nuc.empty() || i < nuc.front()) on.push_back(i);
      if (!nuc.empty() && i > nuc.back()) co.push_back(i);
    }
    auto take = [](const std::vector<double> &x, const std::vector<int32_t> &ix) {
      std::vector<double> out;
      for (int32_t i : ix) out.push_back(x[i]);
      return out;
    };
    std::vector<double> lgp;
    for (int32_t i : idx) lgp.push_back(lg(p05[i]));
    row.push_back(lg(mn(take(p05, idx))));
    row.push_back(lg(mn(take(p05, on))));
    row.push_back(lg(mn(take(p05, nuc))));
    row.push_back(lg(mn(take(p05, co))));
    row.push_back(me(lgp));
    row.push_back(mn(take(llr, idx)));
    row.push_back(me(take(llr, idx)));
    row.push_back(mn(take(z, idx)));
    row.push_back(me(take(z, idx)));
    row.push_back(mn(take(pk, idx)));
    row.push_back(me(take(pk, idx)));
    row.push_back(mn(take(llr, on)));
    row.push_back(mn(take(llr, nuc)));
    row.push_back(mn(take(llr, co)));
    row.push_back(mn(take(z, on)));
    row.push_back(mn(take(z, nuc)));
    row.push_back(static_cast<double>(idx.size()));
    row.push_back(on.empty() ? 0.0 : 1.0);
    row.push_back(co.empty() ? 0.0 : 1.0);
    // the word
    const TargetWord &tw = target.words[sy.word];
    double w05 = Sigmoid(BlendLogit(wzl[sy.word],
                                    Minimum(wzs[sy.word], wzl[sy.word]), 0.5));
    double present = PresentProb(llr_del, tw.first_sound, tw.end_sound);
    double con = 1.0;
    ContrastWordFactor(cap, tw.first_sound, tw.end_sound, 0.5, &con);
    row.push_back(lg(w05));
    row.push_back(lg(present));
    row.push_back(lg(con));
    row.push_back(static_cast<double>(tw.end_syllable - tw.first_syllable));
    if (!IsFinite(row[0])) continue;
    r->syllables[si].prob = 1.0 - char_.Predict("err", row);
  }
}

PronunciationScorer::Prepared PronunciationScorer::Impl::Prepare(
    const float *samples, int32_t n, int32_t sample_rate, const Target &target) const {
  Prepared p;
  if (sample_rate != AcousticModel::kSampleRate) {
    p.error = "sample_rate must be 16000 (got " + std::to_string(sample_rate) +
              "); resample before scoring";
    return p;
  }
  if (!CheckTarget(target, &p.error)) return p;
  p.samples.assign(samples, samples + n);
  for (float &v : p.samples) v = std::min(std::max(v, -1.0f), 1.0f);
  p.plan = AcousticModel::Plan(p.samples.data(), n, pad_,
                               carriers_.recordings.empty() ? nullptr : &carriers_);
  p.outputs = layers_;
  return p;
}

PronunciationResult PronunciationScorer::Impl::Score(const float *samples,
                                                     int32_t n,
                                                     int32_t sample_rate,
                                                     const Target &target,
                                                     float strictness) const {
  PronunciationResult r;
  if (!model_) {
    r.error = "this scorer was created without a speech model";
    return r;
  }
  Prepared p = Prepare(samples, n, sample_rate, target);
  if (!p.error.empty()) {
    r.error = p.error;
    return r;
  }
  double t0 = NowMs();
  std::vector<ModelOutput> outs;
  for (const ModelRun &run : p.plan.runs) outs.push_back(model_->Forward(run, p.outputs));
  double ms_model = NowMs() - t0;
  r = Finish(p, outs, target, strictness);
  r.ms_model = ms_model;
  return r;
}

PronunciationResult PronunciationScorer::Impl::Finish(const Prepared &p,
                                                      const std::vector<ModelOutput> &outputs,
                                                      const Target &target,
                                                      float strictness) const {
  PronunciationResult r;
  if (!p.error.empty()) {
    r.error = p.error;
    return r;
  }
  if (outputs.size() != p.plan.runs.size()) {
    r.error = "Finish needs one model output per planned run";
    return r;
  }
  const float *wav = p.samples.data();
  int32_t n = static_cast<int32_t>(p.samples.size());
  AcousticOutput ac = AcousticModel::Combine(p.plan, outputs);
  double t1 = NowMs();
  if (has_adapter_) adapter_.Apply(&ac.log_probs, ac.num_frames, ac.vocab);
  double t2 = NowMs();
  double dur = static_cast<double>(n) / AcousticModel::kSampleRate;
  r = ScorePosteriors(ac.log_probs.data(), ac.num_frames, dur, target,
                      strictness, &ac, wav, n);
  r.ms_adapter = t2 - t1;
  if (!r.error.empty()) return r;
  if (word_alternatives_) {
    // round 20 (Spanish numbers): a word below 0.9 that has other readings is
    // scored against each of them on the same posteriors; the best word-level
    // values are kept (sounds, syllables and times keep the first pass)
    const double kGate = 0.9;
    const int32_t kMaxWords = 4, kMaxReadings = 3;
    int32_t done = 0;
    for (int32_t wi = 0; wi != static_cast<int32_t>(target.words.size()); ++wi) {
      if (done >= kMaxWords) break;
      if (!(r.words[wi].prob < kGate) || target.words[wi].alternatives.empty()) continue;
      WordScore best = r.words[wi];
      bool better = false;
      int32_t tried = 0;
      for (const WordReading &rd : target.words[wi].alternatives) {
        if (tried++ >= kMaxReadings) break;
        Target t2 = ReplaceWord(target, wi, rd);
        PronunciationResult r2 = ScorePosteriors(ac.log_probs.data(), ac.num_frames, dur, t2,
                                                 strictness, &ac, wav, n, true);
        if (!r2.error.empty()) continue;
        if (r2.words[wi].prob > best.prob) {
          best = r2.words[wi];
          better = true;
        }
      }
      if (better) {
        WordScore &w = r.words[wi];
        w.prob = best.prob;
        w.sounds_prob = best.sounds_prob;
        w.stress_prob = best.stress_prob;
        w.tone_prob = best.tone_prob;
        w.present_prob = best.present_prob;
        w.omitted = best.omitted;
        w.length_prob = best.length_prob;
      }
      ++done;
    }
  }
  std::vector<std::string> warn;
  if (dur < kMinAudioS) {
    char buf[64];
    snprintf(buf, sizeof(buf), "audio is very short (%.2f s)", dur);
    warn.push_back(buf);
  }
  float peak = 0.0f;
  for (float v : p.samples) peak = std::max(peak, std::fabs(v));
  if (n == 0 || peak < kSilencePeak) warn.push_back("audio is silent");
  r.warnings.insert(r.warnings.begin(), warn.begin(), warn.end());
  return r;
}

PronunciationResult PronunciationScorer::Impl::ScorePosteriors(
    const float *lp, int32_t T, double dur, const Target &target,
    float strictness, const AcousticOutput *acoustic, const float *samples,
    int32_t num_samples, bool second) const {
  PronunciationResult r;
  if (!CheckTarget(target, &r.error)) return r;
  int32_t V = static_cast<int32_t>(tokens_.size());
  std::vector<Slot> slots;
  if (!SlotsFromSounds(target.sounds, token_id_, &slots, &r.error)) return r;
  r.warnings = target.warnings;

  // ---- evidence
  double t0 = NowMs();
  Evidence ev = ScoreSlots(lp, T, V, slots, tokens_, false, insertion_);
  double t1 = NowMs();
  bool fits = ev.possible && ev.l_can > -1e5;
  if (!fits) {
    r.warnings.push_back("the text is too long for the audio (the expected "
                         "sounds cannot all fit)");
  }

  // ---- feature table and calibrators (Scorer._calibrate)
  FeatureContext ctx;
  ctx.tokens = &tokens_;
  ctx.token_id = &token_id_;
  ctx.classes = &classes_;
  ctx.native = has_native_ ? &native_ : nullptr;
  ctx.dist = &dist_;
  Table tab = PhoneTable(lp, T, V, target, ev, ctx, dur);
  int32_t n = tab.rows;
  int32_t nw = static_cast<int32_t>(target.words.size());
  // the universal sound model feeds the word and sentence levels
  std::vector<double> uzl(n), uzs(n), ureg(n);
  for (int32_t i = 0; i != n; ++i) {
    std::vector<double> row = universal_.Row(tab, i);
    universal_.Logits(row, &uzl[i], &uzs[i]);
    uzl[i] += universal_bias_;
    uzs[i] += universal_bias_;
    ureg[i] = universal_.Predict("reg", row);
  }
  // the probabilities shown come from the language's own sound model
  std::vector<double> zl = uzl, zs = uzs;
  if (has_sound_) {
    for (int32_t i = 0; i != n; ++i) {
      sound_.Logits(sound_.Row(tab, i), &zl[i], &zs[i]);
      zl[i] += sound_bias_;
      zs[i] += sound_bias_;
    }
  }
  std::vector<double> cap = CapLogits(tab);
  for (int32_t i = 0; i != n; ++i) {
    if (cap[i] == cap[i]) {
      zl[i] = Minimum(zl[i], cap[i]);
      zs[i] = Minimum(zs[i], cap[i]);
    }
  }
  // ---- the per-sound heads on the internal layers
  SoundVectors sv;
  std::vector<double> id_s;
  std::vector<std::string> id_cls;
  if ((!heads_.Empty() || has_identity_ || has_lang_id_) && acoustic && n) {
    std::vector<const std::vector<float> *> L;
    std::vector<int32_t> D;
    for (const char *k : {"enc1", "enc3", "enc5"}) {
      auto it = acoustic->layers.find(layer_output_.at(k));
      if (it == acoustic->layers.end()) break;
      L.push_back(&it->second);
      D.push_back(acoustic->layer_dim.at(layer_output_.at(k)));
    }
    if (L.size() == 3) {
      sv.num_sounds = n;
      sv.dim = D[0] + D[1] + D[2];
      sv.v.resize(static_cast<size_t>(n) * sv.dim);
      std::vector<std::pair<int32_t, int32_t>> win = SoundWindows(ev, T);
      for (int32_t i = 0; i != n; ++i) {
        float *o = &sv.v[static_cast<size_t>(i) * sv.dim];
        for (size_t l = 0; l != 3; ++l) {
          MeanFrames(*L[l], D[l], win[i].first, win[i].second, o);
          o += D[l];
        }
      }
      sv.SetContext();
    }
  }
  if (sv.num_sounds && !heads_.Empty()) {
    // composed with the shown log-odds (and the contrast evidence) by the minimum
    std::vector<double> hz = heads_.CapColumn(target, sv);
    for (int32_t i = 0; i != n; ++i) {
      if (!IsFinite(hz[i])) continue;
      zl[i] = Minimum(zl[i], hz[i]);
      zs[i] = Minimum(zs[i], hz[i]);
      cap[i] = IsFinite(cap[i]) ? std::min(cap[i], hz[i]) : hz[i];
    }
  }
  if (sv.num_sounds && has_identity_) identity_.Evidence(target, sv, &id_s, &id_cls);
  std::vector<double> lid_s;
  std::vector<std::string> lid_cls;
  if (sv.num_sounds && has_lang_id_) lang_id_.Evidence(target, sv, &lid_s, &lid_cls);
  // ---- tones and word stress, from the audio and the alignment
  PitchTrack track;
  std::vector<SyllableProsody> tones;
  bool have_track = false;
  if ((prosody_ || delivery_) && samples) {
    track = TrackPitch(samples, num_samples, pitch_taps_, pitch_skip_);
    have_track = true;
  }
  if (prosody_ && samples) {
    tones = prosody_->Score(track, samples, num_samples, target, ev, acoustic);
  }
  bool is_tone = prosody_ && prosody_->IsTone();

  // ---- internal layers: per sound, per word, per utterance
  bool scores = delivery_ && acoustic && samples && !pitch_taps_.empty() && !second;
  auto layer = [&](const std::string &key) -> const std::vector<float> * {
    auto it = acoustic->layers.find(layer_output_.at(key));
    return it == acoustic->layers.end() ? nullptr : &it->second;
  };
  auto dim_of = [&](const std::string &key) {
    return acoustic->layer_dim.at(layer_output_.at(key));
  };
  std::map<std::string, std::vector<float>> pooled;  // key -> mean ++ std
  std::map<std::string, std::vector<float>> sound_means;
  std::vector<std::pair<int32_t, int32_t>> segs = SpeechSegments(ev);
  if (scores) {
    for (const auto &kv : layer_output_) {
      const std::vector<float> *v = layer(kv.first);
      if (!v) continue;
      pooled[kv.first] = PoolLayer(*v, T, dim_of(kv.first), segs);
      int32_t dim = dim_of(kv.first);
      std::vector<float> &m = sound_means[kv.first];
      m.resize(static_cast<size_t>(n) * dim);
      std::vector<std::pair<int32_t, int32_t>> win = SoundWindows(ev, T);
      for (int32_t i = 0; i != n; ++i) {
        MeanFrames(*v, dim, win[i].first, win[i].second, &m[static_cast<size_t>(i) * dim]);
      }
    }
  }
  // a projection of pooled vectors: z = ((x - mu) / sd) @ W + b
  auto project = [&](const Projection &p, const std::vector<std::vector<float>> &parts,
                     std::vector<double> *z) {
    std::vector<double> x;
    for (const auto &v : parts) x.insert(x.end(), v.begin(), v.end());
    size_t no = p.names.size();
    z->assign(no, 0.0);
    std::vector<double> zz(x.size());
    for (size_t i = 0; i != x.size(); ++i) zz[i] = (x[i] - p.mu[i]) / p.sd[i];
    for (size_t j = 0; j != no; ++j) {
      double acc = 0.0;
      for (size_t i = 0; i != x.size(); ++i) acc += zz[i] * p.w[i * no + j];
      (*z)[j] = acc + p.b[j];
    }
  };
  auto pooled_part = [&](const std::string &key) {
    size_t dot = key.find('.');
    const std::vector<float> &v = pooled.at(key.substr(0, dot));
    if (dot == std::string::npos) return v;
    size_t h = v.size() / 2;
    return key.substr(dot + 1) == "mean" ? std::vector<float>(v.begin(), v.begin() + h)
                                         : std::vector<float>(v.begin() + h, v.end());
  };

  // ---- the 0-2 sound score (English): per-sound layer inputs
  std::vector<double> sreg;      // reported 0-2 score
  std::vector<double> sblend;    // the score the word model reads
  std::vector<double> splen, spstr;
  if (scores && has_sound_score_) {
    int32_t d1 = dim_of("enc1"), d3 = dim_of("enc3"), d5 = dim_of("enc5");
    int32_t d = d1 + d3 + d5;
    std::vector<float> V(static_cast<size_t>(n) * d);
    for (int32_t i = 0; i != n; ++i) {
      float *o = &V[static_cast<size_t>(i) * d];
      o = std::copy_n(&sound_means["enc1"][static_cast<size_t>(i) * d1], d1, o);
      o = std::copy_n(&sound_means["enc3"][static_cast<size_t>(i) * d3], d3, o);
      std::copy_n(&sound_means["enc5"][static_cast<size_t>(i) * d5], d5, o);
    }
    // cosine to the native prototype of the expected sound (best over its
    // accepted variants), best cosine to any other sound, their margin
    int32_t np = static_cast<int32_t>(proto_index_.size());
    std::vector<double> pc(n, kNaN), po(n, kNaN), pm(n, kNaN), ph(n, 0.0);
    std::vector<float> z(d);
    for (int32_t i = 0; i != n; ++i) {
      double norm = 0.0;
      for (int32_t c = 0; c != d; ++c) {
        z[c] = (V[static_cast<size_t>(i) * d + c] - proto_mu_[c]) / proto_sd_[c];
        norm += static_cast<double>(z[c]) * z[c];
      }
      float nf = static_cast<float>(std::sqrt(norm)) + 1e-8f;
      for (float &v : z) v /= nf;
      std::vector<int32_t> acc;
      auto it = proto_index_.find(target.sounds[i].ipa);
      if (it != proto_index_.end()) acc.push_back(it->second);
      for (const auto &a : target.sounds[i].alts) {
        auto jt = proto_index_.find(a.first);
        if (jt != proto_index_.end()) acc.push_back(jt->second);
      }
      if (acc.empty()) continue;
      std::vector<float> cosv(np);
      for (int32_t q = 0; q != np; ++q) {
        float acc_c = 0.0f;
        for (int32_t c = 0; c != d; ++c) acc_c += z[c] * proto_p_[static_cast<size_t>(q) * d + c];
        cosv[q] = acc_c;
      }
      float ce = -INFINITY, bo = -1.0f;
      std::vector<char> mine(np, 0);
      for (int32_t q : acc) {
        ce = std::max(ce, cosv[q]);
        mine[q] = 1;
      }
      bool any_other = false;
      float best_other = -INFINITY;
      for (int32_t q = 0; q != np; ++q) {
        if (!mine[q]) {
          best_other = std::max(best_other, cosv[q]);
          any_other = true;
        }
      }
      if (any_other) bo = best_other;
      pc[i] = ce;
      po[i] = bo;
      pm[i] = ce - bo;  // in single precision, as production
      ph[i] = 1.0;
    }
    tab.num["proto_cos"] = pc;
    tab.num["proto_other"] = po;
    tab.num["proto_margin"] = pm;
    tab.num["proto_has"] = ph;
    // the sound with its neighbours, projected
    std::vector<double> cp(n), ca(n), cc(n);
    std::vector<float> x(3 * static_cast<size_t>(d));
    for (int32_t i = 0; i != n; ++i) {
      std::fill(x.begin(), x.end(), 0.0f);
      if (i > 0) std::copy_n(&V[static_cast<size_t>(i - 1) * d], d, x.begin());
      std::copy_n(&V[static_cast<size_t>(i) * d], d, x.begin() + d);
      if (i + 1 < n) std::copy_n(&V[static_cast<size_t>(i + 1) * d], d, x.begin() + 2 * d);
      double acc[3] = {0, 0, 0};
      for (size_t c = 0; c != x.size(); ++c) {
        float zc = (x[c] - ctx_mu_[c]) / ctx_sd_[c];
        for (int j = 0; j != 3; ++j) acc[j] += static_cast<double>(zc) * ctx_w_[c * 3 + j];
      }
      cp[i] = static_cast<float>(acc[0] + ctx_b_[0]);
      ca[i] = static_cast<float>(acc[1] + ctx_b_[1]);
      cc[i] = static_cast<float>(acc[2] + ctx_b_[2]);
    }
    tab.num["ctx_proj"] = cp;
    tab.num["ctx_any"] = ca;
    tab.num["ctx_clear"] = cc;
    sreg.resize(n);
    sblend.resize(n);
    splen.resize(n);
    spstr.resize(n);
    for (int32_t i = 0; i != n; ++i) {
      std::vector<double> row = sound_score_.Row(tab, i);
      double reg = sound_score_.Predict("reg", row);
      double pl = sound_score_.Predict("len", row);
      double ps = Minimum(sound_score_.Predict("str", row), pl);
      double bl = (Clip(reg, 0.0, 2.0) + sound_score_blend_ * (pl + ps)) /
                  (1.0 + sound_score_blend_);
      splen[i] = pl;
      spstr[i] = ps;
      sblend[i] = bl;
      sreg[i] = bl;
      if (has_sound_rank_ && sound_rank_weight_ > 0) {
        double lt2 = sound_rank_.Predict("lt2", row);
        sreg[i] = (bl + sound_rank_weight_ * 2.0 * (1.0 - lt2)) / (1.0 + sound_rank_weight_);
      }
    }
  }

  Table W = WordTable(tab, uzl, uzs, ureg);
  std::vector<double> wzl(nw), wzs(nw), wreg(nw);
  for (int32_t k = 0; k != nw; ++k) word_.Logits(word_.Row(W, k), &wzl[k], &wzs[k]);
  W.num["word_z_len"] = wzl;
  W.num["word_z_str"] = wzs;
  for (int32_t k = 0; k != nw; ++k) {
    wreg[k] = word_reg_.Predict("reg", word_reg_.Row(W, k));
  }
  Table S = SentenceTable(tab, uzl, uzs, ureg, W, wzl, wzs, wreg, dur);
  // ---- delivery measures, the 0-10 word score, the sentence inputs
  std::vector<double> wscore = wreg;  // reported 0-10 word score
  std::map<std::string, double> dv;
  if (scores) {
    DeliveryInput din;
    din.samples = samples;
    din.num_samples = num_samples;
    din.fbank = acoustic->fbank.data();
    din.num_fbank = acoustic->num_fbank;
    din.log_probs = lp;
    din.num_frames = T;
    din.vocab = V;
    din.target = &target;
    din.ev = &ev;
    din.token_id = &token_id_;
    din.track = have_track ? &track : nullptr;
    dv = DeliveryFeatures(din);
    if (!sentence_proj_.Empty()) {
      std::vector<std::vector<float>> parts;
      for (const std::string &k : sentence_proj_.layers) parts.push_back(pooled_part(k));
      std::vector<double> z;
      project(sentence_proj_, parts, &z);
      for (size_t j = 0; j != z.size(); ++j) dv[sentence_proj_.names[j]] = z[j];
    }
    for (const std::string &c : sentence_.NumColumns()) {
      auto it = dv.find(c);
      if (it != dv.end()) S.num[c] = {it->second};
    }
    if (has_word_score_) {
      // the word's own frames of the projection's layers, mean ++ std
      std::vector<std::pair<int32_t, int32_t>> spans = WordFrameSpans(target, ev, T);
      size_t no = word_score_proj_.names.size();
      std::vector<std::vector<double>> zcols(no, std::vector<double>(nw));
      for (int32_t k = 0; k != nw; ++k) {
        std::vector<int32_t> frames;
        for (int32_t t = spans[k].first; t < spans[k].second; ++t) frames.push_back(t);
        std::vector<std::vector<float>> parts;
        for (const std::string &key : word_score_proj_.layers) {
          int32_t dim = dim_of(key);
          std::vector<float> v(2 * static_cast<size_t>(dim));
          MeanStdFrames(*layer(key), dim, frames, v.data());
          parts.push_back(std::move(v));
        }
        std::vector<double> z;
        project(word_score_proj_, parts, &z);
        for (size_t j = 0; j != no; ++j) zcols[j][k] = z[j];
      }
      for (size_t j = 0; j != no; ++j) W.num[word_score_proj_.names[j]] = zcols[j];
      bool reads_ss = false;
      for (const std::string &c : word_score_.NumColumns()) reads_ss = reads_ss || c == "ss_mean";
      if (reads_ss) {
        // per word, from the sound-score model: mean and lowest score, lowest
        // P(strict) and P(lenient), share of sounds below 1.5
        std::vector<double> c0(nw, kNaN), c1(nw, kNaN), c2(nw, kNaN), c3(nw, kNaN), c4(nw, kNaN);
        if (!sblend.empty()) {
          for (int32_t k = 0; k != nw; ++k) {
            std::vector<double> b, below;
            double ps = kInf, pl = kInf;
            for (int32_t i = target.words[k].first_sound; i != target.words[k].end_sound; ++i) {
              if (!IsFinite(sblend[i])) continue;
              b.push_back(sblend[i]);
              below.push_back(sblend[i] < 1.5 ? 1.0 : 0.0);
              ps = std::min(ps, spstr[i]);
              pl = std::min(pl, splen[i]);
            }
            if (b.empty()) continue;
            c0[k] = SumPairwise(b) / b.size();
            c1[k] = *std::min_element(b.begin(), b.end());
            c2[k] = ps;
            c3[k] = pl;
            c4[k] = SumPairwise(below) / below.size();
          }
        }
        W.num["ss_mean"] = c0;
        W.num["ss_min"] = c1;
        W.num["ss_pstr_min"] = c2;
        W.num["ss_plen_min"] = c3;
        W.num["ss_share_below"] = c4;
      }
      for (int32_t k = 0; k != nw; ++k) {
        wscore[k] = word_score_.Predict("reg", word_score_.Row(W, k));
      }
    }
    if (!sblend.empty()) {
      // utterance summaries of the sound and word scores
      auto share = [](const std::vector<double> &v, double thr) {
        std::vector<double> b;
        for (double x : v) b.push_back(x < thr ? 1.0 : 0.0);
        return SumPairwise(b) / b.size();
      };
      auto mean = [](const std::vector<double> &v) { return SumPairwise(v) / v.size(); };
      std::vector<double> v, ps, pl, w;
      for (int32_t i = 0; i != n; ++i) {
        if (!IsFinite(sblend[i])) continue;
        v.push_back(sblend[i]);
        ps.push_back(spstr[i]);
        pl.push_back(splen[i]);
      }
      for (double x : wscore) {
        if (IsFinite(x)) w.push_back(x);
      }
      auto set = [&S](const char *k, double x) { S.num[k] = {x}; };
      if (!v.empty()) {
        set("u_ss_mean", mean(v));
        set("u_ss_min", *std::min_element(v.begin(), v.end()));
        set("u_ss_p10", Quantile(v, 0.10));
        set("u_ss_below15", share(v, 1.5));
        set("u_ss_below10", share(v, 1.0));
        set("u_pstr_mean", mean(ps));
        set("u_pstr_min", *std::min_element(ps.begin(), ps.end()));
        set("u_plen_mean", mean(pl));
        set("u_plen_min", *std::min_element(pl.begin(), pl.end()));
      }
      if (!w.empty()) {
        set("u_w_mean", mean(w));
        set("u_w_min", *std::min_element(w.begin(), w.end()));
        set("u_w_p10", Quantile(w, 0.10));
        set("u_w_below5", share(w, 5.0));
        set("u_w_below7", share(w, 7.0));
      }
    }
  }
  if (!scores) {
    // without the speech model's layers: the sound score of the sound model
    sblend.clear();
  }
  if (sreg.empty() && scores) {
    sreg = ureg;
    if (has_sound_) {
      for (int32_t i = 0; i != n; ++i) sreg[i] = sound_.Predict("reg", sound_.Row(tab, i));
    }
  }
  std::vector<double> srow = sentence_.Row(S, 0);
  double sent_zl = 0.0, sent_zs = 0.0;
  sentence_.Logits(srow, &sent_zl, &sent_zs);
  double sent_reg[4] = {kNaN, kNaN, kNaN, kNaN};
  static const char *const kHeads[4] = {"reg_accuracy", "reg_fluency", "reg_prosodic",
                                        "reg_total"};
  if (scores) {
    for (int j = 0; j != 4; ++j) {
      if (sentence_.HasHead(kHeads[j])) sent_reg[j] = sentence_.Predict(kHeads[j], srow);
    }
    if (seq_) {
      // the sequence head, blended into the 0-10 scores
      std::map<std::string, double> utt = dv;
      for (const auto &kv : S.num) utt[kv.first] = kv.second[0];
      std::map<std::string, std::vector<float>> means;
      for (const std::string &k : seq_->Layers()) means[k] = sound_means.at(k);
      SentenceHead::Output o = seq_->Run(means, tab, target, utt);
      if (o.ok) {
        for (int j = 0; j != 4; ++j) {
          sent_reg[j] = Clip((1 - seq_weight_) * sent_reg[j] + seq_weight_ * o.sentence[j],
                             0.0, 10.0);
        }
        if (seq_sound_weight_ != 0 && o.sound.size() == static_cast<size_t>(n)) {
          for (int32_t i = 0; i != n; ++i) {
            sreg[i] = Clip((1 - seq_sound_weight_) * sreg[i] + seq_sound_weight_ * o.sound[i],
                           0.0, 2.0);
          }
        }
        if (seq_word_weight_ != 0 && o.word.size() == static_cast<size_t>(nw)) {
          for (int32_t k = 0; k != nw; ++k) {
            if (IsFinite(o.word[k])) {
              wscore[k] = Clip((1 - seq_word_weight_) * wscore[k] + seq_word_weight_ * o.word[k],
                               0.0, 10.0);
            }
          }
        }
      }
    }
    if (!nat_layers_.empty()) {
      // how native the recording sounds, from the pooled layers
      std::vector<double> x;
      bool all = true;
      for (const std::string &k : nat_layers_) {
        auto it = pooled.find(k);
        if (it == pooled.end()) {
          all = false;
          break;
        }
        x.insert(x.end(), it->second.begin(), it->second.end());
      }
      if (all) {
        std::vector<double> z(x.size());
        for (size_t i = 0; i != x.size(); ++i) z[i] = (x[i] - nat_mu_[i]) / nat_sd_[i];
        double raw = 0.0;
        for (size_t i = 0; i != z.size(); ++i) raw += z[i] * nat_w_[i];
        double u = ((raw + nat_b_) - nat_ref_[0]) / nat_ref_[1];
        r.nativeness = 1.0 / (1.0 + std::exp(-(nat_calib_[0] * u + nat_calib_[1])));
        if (!nat_penalty_.empty()) {
          double pen = nat_penalty_[2] *
                       Clip((nat_penalty_[0] - u) / nat_penalty_[1], 0.0, 1.0);
          if (pen > 0) sent_reg[3] = Clip(sent_reg[3] - pen, 0.0, 10.0);
        }
      }
    }
  }
  std::vector<double> s_zl = zl, s_zs(n);
  for (int32_t i = 0; i != n; ++i) s_zs[i] = Minimum(zs[i], zl[i]);
  if (!fits) {
    // nothing was said in a scorable way: every level gets the floor
    double lo = Logit(kProbClip);
    std::fill(s_zl.begin(), s_zl.end(), lo);
    std::fill(s_zs.begin(), s_zs.end(), lo);
    std::fill(wzl.begin(), wzl.end(), lo);
    std::fill(wzs.begin(), wzs.end(), lo);
    sent_zl = sent_zs = lo;
  }

  // German: the shown word log-odds recalibrated (pronunciada/word_lang.py)
  std::vector<double> wzl_shown = wzl, wzs_shown = wzs;
  if (!wl_coef_.empty()) {
    for (int32_t k = 0; k != nw; ++k) {
      double rest = wl_b0_;
      for (size_t f = 0; f != wl_features_.size(); ++f) {
        double x;
        if (wl_features_[f] == "log_n") {
          x = std::log(std::max(1.0, W.num.at("n_phones")[k]));
        } else {
          x = W.num.at(wl_features_[f])[k];
          x = x != x ? 0.0 : Clip(x, -wl_clip_, wl_clip_);
        }
        rest += wl_coef_[f + 1] * x;
      }
      if (target.words[k].oov) rest += wl_oov_shift_;
      double zlc = Clip(wzl[k], -wl_clip_, wl_clip_);
      double zsc = Clip(Minimum(wzs[k], wzl[k]), -wl_clip_, wl_clip_);
      wzl_shown[k] = wl_coef_[0] * zlc + rest;
      wzs_shown[k] = wl_coef_[0] * zsc + rest;
    }
  }
  // Japanese: the length channel, and what the word step reads
  LengthChannel::Result lres;
  bool have_len = has_length_ && fits && acoustic;
  if (have_len) {
    lres = length_.Score(target, ev, lp, T, V, acoustic->fbank.data(), acoustic->num_fbank,
                         sv.num_sounds ? &sv : nullptr);
  }
  bool use_step = !step_.empty() && !lid_s.empty() && fits;
  std::vector<int32_t> extra;
  if (use_step && step_.at("a_mm") != 0) extra = ExtraCounts(target, ev, tokens_);
  // Korean: the change of each word's log-odds from the identity evidence
  std::vector<double> ko_delta;
  if (lang_ == "ko" && !lid_s.empty()) ko_delta = lang_id_.KoreanDeltas(target, ev, lid_s, lid_cls);

  // ---- result (Scorer._assemble)
  double s = ClipStrictness(strictness);
  r.strictness = s;
  const std::vector<double> &llr_del = tab.num.at("llr_del");
  r.sounds.resize(n);
  for (int32_t i = 0; i != n; ++i) {
    SoundScore &p = r.sounds[i];
    const SlotEvidence &e = ev.slots[i];
    p.ipa = target.sounds[i].ipa;
    p.prob = Sigmoid(BlendLogit(s_zl[i], s_zs[i], s));
    p.prob_lenient = Sigmoid(s_zl[i]);
    p.prob_strict = Sigmoid(s_zs[i]);
    p.start = Round3(FrameToTime(e.start_frame));
    p.end = Round3(FrameToTime(e.end_frame));
    p.has_heard = p.prob < 0.5;
    if (p.has_heard && e.n_frames > 0) p.heard = e.heard;
    p.llr_sub = e.llr_sub;
    p.llr_del = e.llr_del;
    if (have_len && IsFinite(lres.prob[i])) {
      p.length_prob = lres.prob[i];
      p.length_expected = lres.expected[i];
    }
  }
  r.syllables.resize(target.syllables.size());
  r.words.resize(nw);
  // the span of a word or syllable: its sounds that have frames
  auto span = [&r](int32_t a, int32_t b, double fallback, double *st,
                   double *en) {
    bool any = false;
    for (int32_t i = a; i != b; ++i) {
      const SoundScore &x = r.sounds[i];
      if (x.end > x.start) {
        *st = any ? std::min(*st, x.start) : x.start;
        *en = any ? std::max(*en, x.end) : x.end;
        any = true;
      }
    }
    if (!any) *st = *en = fallback;
    return any;
  };
  // what the stress reliability rule needs about the whole recording
  bool use_rel = !rel_coef_.empty() && !is_tone && !prosody_word_coef_.empty() &&
                 !tones.empty();
  double rate = kNaN, snr = kNaN;
  if (use_rel) {
    bool any = false;
    double lo = 0.0, hi = 0.0;
    for (const TargetWord &tw : target.words) {
      double a = 0.0, b = 0.0;
      if (span(tw.first_sound, tw.end_sound, 0.0, &a, &b) && b > a) {
        lo = any ? std::min(lo, a) : a;
        hi = any ? std::max(hi, b) : b;
        any = true;
      }
    }
    if (any && hi - lo > 0) rate = target.syllables.size() / (hi - lo);
    snr = SnrDb(samples, num_samples);
  }
  int32_t n_omitted = 0;
  for (int32_t k = 0; k != nw; ++k) {
    const TargetWord &tw = target.words[k];
    WordScore &w = r.words[k];
    w.text = tw.text;
    w.first_sound = tw.first_sound;
    w.num_sounds = tw.end_sound - tw.first_sound;
    w.first_syllable = tw.first_syllable;
    w.num_syllables = tw.end_syllable - tw.first_syllable;
    span(tw.first_sound, tw.end_sound, r.sounds[tw.first_sound].start, &w.start,
         &w.end);
    for (int32_t si = tw.first_syllable; si != tw.end_syllable; ++si) {
      const TargetSyllable &ts = target.syllables[si];
      SyllableScore &sy = r.syllables[si];
      sy.text = ts.text;
      sy.first_sound = ts.first_sound;
      sy.num_sounds = ts.end_sound - ts.first_sound;
      sy.tone_expected = ts.tone;
      sy.stress_expected = ts.stress;
      span(ts.first_sound, ts.end_sound, w.start, &sy.start, &sy.end);
    }
    w.sounds_prob = Sigmoid(BlendLogit(wzl_shown[k], Minimum(wzs_shown[k], wzl_shown[k]), s));
    double prob = w.sounds_prob;
    // tone or stress factor: from the word's scored syllables
    std::vector<double> pp;
    for (int32_t si = tw.first_syllable; si != tw.end_syllable; ++si) {
      if (si >= static_cast<int32_t>(tones.size())) break;
      if (tones[si].tone_scored) {
        r.syllables[si].tone_heard = tones[si].tone_heard;
        r.syllables[si].tone_prob = tones[si].tone_prob;
        pp.push_back(tones[si].tone_prob);
      }
      if (tones[si].stress_scored) {
        r.syllables[si].stress_prob = tones[si].stress_prob;
        pp.push_back(tones[si].stress_prob);
      }
    }
    if (!pp.empty()) {
      double &shown = is_tone ? w.tone_prob : w.stress_prob;
      if (!prosody_word_coef_.empty()) {
        shown = ProsodyWordFactor(pp, s);
        double factor = shown;
        if (use_rel) {
          // voiced share, voicing and energy of the pitch frames inside the word
          double voiced = 0.0;
          float voicing = 0.0f, energy = 0.0f;
          int32_t count = 0;
          for (int32_t i = 0; i != track.NumFrames(); ++i) {
            double t = i * 0.01 + 0.005;
            if (t >= w.start && t < w.end) {
              voiced += track.voiced[i] ? 1.0 : 0.0;
              voicing += track.voicing[i];
              energy += track.energy_db[i];
              ++count;
            }
          }
          std::vector<double> rel = {
              count ? voiced / count : kNaN,
              count ? static_cast<double>(voicing / static_cast<float>(count)) : kNaN,
              count ? static_cast<double>(energy / static_cast<float>(count)) : kNaN,
              std::log(static_cast<double>(std::max(1, w.num_syllables))), snr,
              rate};
          factor = StressReliabilityFactor(pp, rel, s);
        }
        prob = prob * factor;
      } else {
        shown = *std::min_element(pp.begin(), pp.end());
      }
    }
    if (have_len) {
      // the length factor (applied here unless the word step takes the evidence)
      std::vector<double> lv;
      for (int32_t i = tw.first_sound; i != tw.end_sound; ++i) {
        if (IsFinite(lres.prob[i])) lv.push_back(lres.prob[i]);
      }
      if (!lv.empty()) {
        w.length_prob = length_.WordFactor(lv, s);
        if (!use_step) prob *= w.length_prob;
      }
    }
    double p_con = 1.0;
    bool has_con = ContrastWordFactor(cap, tw.first_sound, tw.end_sound, s, &p_con);
    if (has_con) prob *= p_con;
    if (lang_ == "de" && !lid_s.empty()) {
      std::vector<double> ws(lid_s.begin() + tw.first_sound, lid_s.begin() + tw.end_sound);
      double f = 1.0;
      if (lang_id_.KneeFactor(ws, s, &f)) prob *= f;
    }
    if (!id_s.empty()) {
      // which sound was said: the identity rule moves the word probability
      std::vector<double> ws(id_s.begin() + tw.first_sound, id_s.begin() + tw.end_sound);
      std::vector<std::string> wc(id_cls.begin() + tw.first_sound, id_cls.begin() + tw.end_sound);
      double tone = is_tone && !pp.empty() && !prosody_word_coef_.empty() ? w.tone_prob : -1.0;
      prob = identity_.ApplyWord(ws, wc, prob, s, w.sounds_prob, tone, has_con ? p_con : -1.0);
    }
    w.present_prob = PresentProb(llr_del, tw.first_sound, tw.end_sound);
    prob = prob * w.present_prob;
    w.omitted = w.present_prob < 0.5;
    if (!ko_delta.empty()) {
      // shift the word's log-odds
      double pq = std::min(std::max(prob, 1e-6), 1 - 1e-6);
      double pn = 1.0 / (1.0 + std::exp(-(std::log(pq / (1 - pq)) + ko_delta[k])));
      prob *= pn / pq;
    }
    if (use_step) {
      // Japanese: a capped two-sided step on the word log-odds
      auto lg = [](double x) { return std::log(std::max(x, 1e-6) / std::max(1 - x, 1e-6)); };
      bool has_s = false, has_len_v = false, has_long = false;
      double smin = kInf, zlen = kInf, zlong = kInf;
      static const std::string kV = "aeiouyæøœɐɑɒɔɘəɛɜɞɤɨɪɯɵɶʉʊʌʏ";
      for (int32_t i = tw.first_sound; i != tw.end_sound; ++i) {
        if (IsFinite(lid_s[i])) {
          const char *pos = i == tw.end_sound - 1 ? "final" : i == tw.first_sound ? "first" : "mid";
          auto it = step_offsets_.find(lid_cls[i] + "|" + pos);
          smin = std::min(smin, lid_s[i] - (it == step_offsets_.end() ? step_offset_global_ : it->second));
          has_s = true;
        }
        if (have_len && IsFinite(lres.prob[i])) {
          zlen = std::min(zlen, lg(lres.prob[i]));
          has_len_v = true;
          std::vector<std::string> cp = SplitUtf8(target.sounds[i].ipa);
          if (lres.expected[i] == "long" && !cp.empty() && kV.find(cp[0]) != std::string::npos) {
            zlong = std::min(zlong, lg(lres.prob[i]));
            has_long = true;
          }
        }
      }
      double ins = kInf;
      bool has_ins = false;
      for (int32_t q = std::max(tw.first_sound - 1, 0); q < tw.end_sound - 1; ++q) {
        if (q < static_cast<int32_t>(ev.llr_ins.size()) && IsFinite(ev.llr_ins[q])) {
          ins = std::min(ins, ev.llr_ins[q]);
          has_ins = true;
        }
      }
      if (!has_ins) ins = 0.0;
      double u = step_.at("c0") - step_.at("a_mm") * (extra.empty() ? 0 : extra[k]);
      if (has_s) u += step_.at("a_id") * std::min(smin - step_.at("k_id"), 0.0);
      if (has_len_v) u += step_.at("a_len") * std::min(zlen - step_.at("k_len"), 0.0);
      if (has_long) u += step_.at("a_long") * std::min(zlong - step_.at("k_long"), 0.0);
      u += step_.at("a_ins") * std::min(ins - step_.at("k_ins"), 0.0);
      double st = std::min(u, step_.at("cap"));
      double pq = std::min(std::max(prob, 1e-6), 1 - 1e-6);
      double z = std::log(pq / (1 - pq)) + st;
      prob = 1.0 / (1.0 + std::exp(-std::max(std::min(z, 30.0), -30.0)));
    }
    if (has_uncertain_shift_ && tw.uncertain) {
      prob = ApplyShift(prob, uncertain_shift_);
    }
    w.prob = prob;
    if (w.omitted) ++n_omitted;
  }
  if (has_char_ && !tones.empty()) {
    CharScores(target, ev, tab, s_zl, s_zs, wzl, wzs, cap, tones, &r);
  }
  if (scores) {
    for (int32_t i = 0; i != n; ++i) r.sounds[i].score = sreg[i];
    for (int32_t k = 0; k != nw; ++k) r.words[k].score = wscore[k];
    double sc[4];
    for (int j = 0; j != 4; ++j) sc[j] = Clip(sent_reg[j] / 10.0, 0.0, 1.0);
    if (!recal_.empty()) {
      // Mandarin: accuracy and prosody recalibrated with the tone evidence
      std::vector<double> t;
      for (const SyllableScore &sy : r.syllables) {
        if (sy.tone_prob >= 0) t.push_back(sy.tone_prob);
      }
      if (t.empty()) t.push_back(1.0);
      std::vector<double> lt, below;
      for (double x : t) {
        lt.push_back(std::log(Clip(x, 1e-3, 1.0)));
        below.push_back(x < 0.5 ? 1.0 : 0.0);
      }
      double f[7] = {sc[0], sc[1], sc[2], sc[3], SumPairwise(t) / t.size(),
                     SumPairwise(lt) / lt.size(), SumPairwise(below) / below.size()};
      for (const auto &kv : recal_) {
        int j = kv.first == "accuracy" ? 0 : kv.first == "fluency" ? 1
              : kv.first == "prosodic" ? 2 : 3;
        double z = 0.0;
        for (int q = 0; q != 7; ++q) z += kv.second[q + 1] * f[q];
        sc[j] = Clip((kv.second[0] + z - 1) / 4, 0.0, 1.0);
      }
    }
    r.accuracy = sc[0];
    r.fluency = sc[1];
    r.prosodic = sc[2];
    r.total = sc[3];
  }
  r.prob = Sigmoid(BlendLogit(sent_zl, Minimum(sent_zs, sent_zl), s));
  r.completeness = nw ? 1.0 - static_cast<double>(n_omitted) / nw : 0.0;
  double t2 = NowMs();
  r.ms_align = t1 - t0;
  r.ms_score = t2 - t1;
  return r;
}

}  // namespace pronunciada
