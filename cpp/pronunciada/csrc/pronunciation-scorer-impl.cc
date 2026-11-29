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
  if (config.debug) {
    fprintf(stderr, "pronunciada: language %s, %zu tokens, adapter %s, %d cap(s)\n",
            lang_.c_str(), tokens_.size(), has_adapter_ ? "yes" : "no", n_caps);
  }
  return true;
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
  AcousticOutput ac = model_->Run(wav.data(), n, pad_, {});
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
  (void)acoustic;
  (void)samples;
  (void)num_samples;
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
  int32_t n_omitted = 0;
  for (int32_t k = 0; k != nw; ++k) {
    const TargetWord &tw = target.words[k];
    WordScore &w = r.words[k];
    w.text = tw.text;
    w.first_sound = tw.first_sound;
    w.num_sounds = tw.end_sound - tw.first_sound;
    w.first_syllable = tw.first_syllable;
    w.num_syllables = tw.end_syllable - tw.first_syllable;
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
    };
    span(tw.first_sound, tw.end_sound, r.sounds[tw.first_sound].start, &w.start,
         &w.end);
    for (int32_t si = tw.first_syllable; si != tw.end_syllable; ++si) {
      const TargetSyllable &ts = target.syllables[si];
      SyllableScore &sy = r.syllables[si];
      sy.text = ts.text;
      sy.first_sound = ts.first_sound;
      sy.num_sounds = ts.end_sound - ts.first_sound;
      sy.tone_expected = ts.tone;
      span(ts.first_sound, ts.end_sound, w.start, &sy.start, &sy.end);
    }
    w.sounds_prob = Sigmoid(BlendLogit(wzl[k], Minimum(wzs[k], wzl[k]), s));
    w.present_prob = PresentProb(llr_del, tw.first_sound, tw.end_sound);
    double prob = w.sounds_prob * w.present_prob;
    w.omitted = w.present_prob < 0.5;
    if (has_uncertain_shift_ && tw.uncertain) {
      prob = ApplyShift(prob, uncertain_shift_);
    }
    w.prob = prob;
    if (w.omitted) ++n_omitted;
  }
  r.prob = Sigmoid(BlendLogit(sent_zl, Minimum(sent_zs, sent_zl), s));
  r.completeness = nw ? 1.0 - static_cast<double>(n_omitted) / nw : 0.0;
  double t2 = NowMs();
  r.ms_align = t1 - t0;
  r.ms_score = t2 - t1;
  return r;
}

}  // namespace pronunciada
