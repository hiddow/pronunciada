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
  if (prosody_) {
    pitch_taps_ = b.Doubles("pitch/resample_taps");
    pitch_skip_ = b.Ints("pitch/resample_skip")[0];
  }
  if (prosody_ && model_) {
    layers_ = prosody_->LayerOutputs();
    for (const std::string &name : layers_) {
      if (!model_->HasOutput(name)) {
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

PronunciationResult PronunciationScorer::Impl::Score(const float *samples,
                                                     int32_t n,
                                                     int32_t sample_rate,
                                                     const Target &target,
                                                     float strictness) const {
  PronunciationResult r;
  if (sample_rate != AcousticModel::kSampleRate) {
    r.error = "sample_rate must be 16000 (got " + std::to_string(sample_rate) +
              "); resample before scoring";
    return r;
  }
  if (!model_) {
    r.error = "this scorer was created without a speech model";
    return r;
  }
  if (!CheckTarget(target, &r.error)) return r;
  std::vector<float> wav(samples, samples + n);
  for (float &v : wav) v = std::min(std::max(v, -1.0f), 1.0f);

  double t0 = NowMs();
  AcousticOutput ac = model_->Run(wav.data(), n, pad_, layers_);
  double t1 = NowMs();
  if (has_adapter_) adapter_.Apply(&ac.log_probs, ac.num_frames, ac.vocab);
  double t2 = NowMs();
  double dur = static_cast<double>(n) / AcousticModel::kSampleRate;
  r = ScorePosteriors(ac.log_probs.data(), ac.num_frames, dur, target,
                      strictness, &ac, wav.data(), n);
  r.ms_model = t1 - t0;
  r.ms_adapter = t2 - t1;
  if (!r.error.empty()) return r;
  std::vector<std::string> warn;
  if (dur < kMinAudioS) {
    char buf[64];
    snprintf(buf, sizeof(buf), "audio is very short (%.2f s)", dur);
    warn.push_back(buf);
  }
  float peak = 0.0f;
  for (float v : wav) peak = std::max(peak, std::fabs(v));
  if (n == 0 || peak < kSilencePeak) warn.push_back("audio is silent");
  r.warnings.insert(r.warnings.begin(), warn.begin(), warn.end());
  return r;
}

PronunciationResult PronunciationScorer::Impl::ScorePosteriors(
    const float *lp, int32_t T, double dur, const Target &target,
    float strictness, const AcousticOutput *acoustic, const float *samples,
    int32_t num_samples) const {
  PronunciationResult r;
  if (!CheckTarget(target, &r.error)) return r;
  int32_t V = static_cast<int32_t>(tokens_.size());
  std::vector<Slot> slots;
  if (!SlotsFromSounds(target.sounds, token_id_, &slots, &r.error)) return r;
  r.warnings = target.warnings;

  // ---- evidence
  double t0 = NowMs();
  Evidence ev = ScoreSlots(lp, T, V, slots, tokens_);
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
  Table W = WordTable(tab, uzl, uzs, ureg);
  std::vector<double> wzl(nw), wzs(nw), wreg(nw);
  for (int32_t k = 0; k != nw; ++k) word_.Logits(word_.Row(W, k), &wzl[k], &wzs[k]);
  W.num["word_z_len"] = wzl;
  W.num["word_z_str"] = wzs;
  for (int32_t k = 0; k != nw; ++k) {
    wreg[k] = word_reg_.Predict("reg", word_reg_.Row(W, k));
  }
  Table S = SentenceTable(tab, uzl, uzs, ureg, W, wzl, wzs, wreg, dur);
  double sent_zl = 0.0, sent_zs = 0.0;
  sentence_.Logits(sentence_.Row(S, 0), &sent_zl, &sent_zs);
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

  // ---- tones and word stress, from the audio and the alignment
  PitchTrack track;
  std::vector<SyllableProsody> tones;
  if (prosody_ && samples) {
    track = TrackPitch(samples, num_samples, pitch_taps_, pitch_skip_);
    tones = prosody_->Score(track, samples, num_samples, target, ev, acoustic);
  }
  bool is_tone = prosody_ && prosody_->IsTone();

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
    w.sounds_prob = Sigmoid(BlendLogit(wzl[k], Minimum(wzs[k], wzl[k]), s));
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
    double p_con = 1.0;
    if (ContrastWordFactor(cap, tw.first_sound, tw.end_sound, s, &p_con)) {
      prob *= p_con;
    }
    w.present_prob = PresentProb(llr_del, tw.first_sound, tw.end_sound);
    prob = prob * w.present_prob;
    w.omitted = w.present_prob < 0.5;
    if (has_uncertain_shift_ && tw.uncertain) {
      prob = ApplyShift(prob, uncertain_shift_);
    }
    w.prob = prob;
    if (w.omitted) ++n_omitted;
  }
  if (has_char_ && !tones.empty()) {
    CharScores(target, ev, tab, s_zl, s_zs, wzl, wzs, cap, tones, &r);
  }
  r.prob = Sigmoid(BlendLogit(sent_zl, Minimum(sent_zs, sent_zl), s));
  r.completeness = nw ? 1.0 - static_cast<double>(n_omitted) / nw : 0.0;
  double t2 = NowMs();
  r.ms_align = t1 - t0;
  r.ms_score = t2 - t1;
  return r;
}

}  // namespace pronunciada
