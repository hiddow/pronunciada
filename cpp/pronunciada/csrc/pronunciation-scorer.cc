// pronunciada/csrc/pronunciation-scorer.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-scorer.h"

#include <cstdio>
#include <sstream>
#include <utility>

#include "pronunciada/csrc/pronunciation-scorer-impl.h"

namespace pronunciada {

bool PronunciationScorerConfig::Validate() const {
  if (model.empty()) {
    fprintf(stderr, "Please provide --model (model.q4.onnx)\n");
    return false;
  }
  if (bundle.empty()) {
    fprintf(stderr, "Please provide --bundle (pronunciada-<lang>.bin)\n");
    return false;
  }
  if (provider != "cpu") {
    fprintf(stderr, "Only the cpu provider is supported. Given: %s\n",
            provider.c_str());
    return false;
  }
  return true;
}

std::string PronunciationScorerConfig::ToString() const {
  std::ostringstream os;
  os << "PronunciationScorerConfig(";
  os << "model=\"" << model << "\", ";
  os << "bundle=\"" << bundle << "\", ";
  os << "num_threads=" << num_threads << ", ";
  os << "provider=\"" << provider << "\", ";
  os << "prosody=" << (prosody ? "True" : "False") << ", ";
  os << "delivery=" << (delivery ? "True" : "False") << ", ";
  os << "debug=" << (debug ? "True" : "False") << ")";
  return os.str();
}

namespace {

void Num(std::ostringstream &os, const char *key, double v, bool comma = true) {
  char buf[40];
  if (v != v) {
    snprintf(buf, sizeof(buf), "null");
  } else {
    snprintf(buf, sizeof(buf), "%.17g", v);
  }
  os << "\"" << key << "\": " << buf << (comma ? ", " : "");
}

}  // namespace

std::string PronunciationResult::ToJson() const {
  std::ostringstream os;
  os << "{";
  if (!error.empty()) {
    os << "\"error\": \"" << JsonEscape(error) << "\"}";
    return os.str();
  }
  Num(os, "prob", prob);
  Num(os, "strictness", strictness);
  Num(os, "completeness", completeness);
  if (total >= 0) {
    os << "\"scores\": {";
    Num(os, "accuracy", accuracy);
    Num(os, "fluency", fluency);
    Num(os, "prosodic", prosodic);
    Num(os, "total", total, false);
    os << "}, ";
  }
  if (nativeness >= 0) Num(os, "nativeness", nativeness);
  os << "\"warnings\": [";
  for (size_t i = 0; i != warnings.size(); ++i) {
    os << (i ? ", " : "") << "\"" << JsonEscape(warnings[i]) << "\"";
  }
  os << "], \"timing_ms\": {";
  Num(os, "model", ms_model);
  Num(os, "adapter", ms_adapter);
  Num(os, "align", ms_align);
  Num(os, "score", ms_score, false);
  os << "}, \"words\": [";
  for (size_t k = 0; k != words.size(); ++k) {
    const WordScore &w = words[k];
    os << (k ? ", " : "") << "{\"text\": \"" << JsonEscape(w.text) << "\", ";
    Num(os, "prob", w.prob);
    Num(os, "sounds_prob", w.sounds_prob);
    Num(os, "present_prob", w.present_prob);
    if (w.tone_prob >= 0) Num(os, "tone_prob", w.tone_prob);
    if (w.stress_prob >= 0) Num(os, "stress_prob", w.stress_prob);
    if (w.score >= 0) Num(os, "score", w.score);
    if (w.length_prob >= 0) Num(os, "length_prob", w.length_prob);
    os << "\"omitted\": " << (w.omitted ? "true" : "false") << ", ";
    Num(os, "start", w.start);
    Num(os, "end", w.end);
    os << "\"syllables\": [";
    for (int32_t j = 0; j != w.num_syllables; ++j) {
      const SyllableScore &sy = syllables[w.first_syllable + j];
      os << (j ? ", " : "") << "{\"text\": \"" << JsonEscape(sy.text) << "\", ";
      if (sy.tone_expected) {
        os << "\"tone_expected\": " << sy.tone_expected << ", ";
      }
      if (sy.tone_prob >= 0) {
        os << "\"tone_heard\": " << sy.tone_heard << ", ";
        Num(os, "tone_prob", sy.tone_prob);
      }
      if (sy.prob >= 0) Num(os, "prob", sy.prob);
      if (sy.stress_prob >= 0) Num(os, "stress_prob", sy.stress_prob);
      Num(os, "start", sy.start);
      Num(os, "end", sy.end, false);
      os << "}";
    }
    os << "], \"phones\": [";
    for (int32_t j = 0; j != w.num_sounds; ++j) {
      const SoundScore &p = sounds[w.first_sound + j];
      os << (j ? ", " : "") << "{\"ipa\": \"" << JsonEscape(p.ipa) << "\", ";
      Num(os, "prob", p.prob);
      Num(os, "p_lenient", p.prob_lenient);
      Num(os, "p_strict", p.prob_strict);
      Num(os, "start", p.start);
      Num(os, "end", p.end);
      if (p.contrast >= 0) Num(os, "contrast", p.contrast);
      if (p.score >= 0) Num(os, "score", p.score);
      if (p.length_prob >= 0) {
        Num(os, "length_prob", p.length_prob);
        os << "\"length_expected\": \"" << p.length_expected << "\", ";
      }
      Num(os, "llr_sub", p.llr_sub);
      Num(os, "llr_del", p.llr_del);
      if (p.has_heard) {
        os << "\"heard\": \"" << JsonEscape(p.heard) << "\"";
      } else {
        os << "\"heard\": null";
      }
      os << "}";
    }
    os << "]}";
  }
  os << "]}";
  return os.str();
}

PronunciationScorer::PronunciationScorer() = default;

PronunciationScorer::~PronunciationScorer() = default;

std::unique_ptr<PronunciationScorer> PronunciationScorer::Create(
    const PronunciationScorerConfig &config) {
  if (!config.Validate()) return nullptr;
  auto s = std::unique_ptr<PronunciationScorer>(new PronunciationScorer);
  s->impl_ = Impl::Create(config, nullptr, 0, nullptr, 0);
  if (!s->impl_) return nullptr;
  return s;
}

std::unique_ptr<PronunciationScorer> PronunciationScorer::Create(
    const void *model, size_t model_size, const void *bundle,
    size_t bundle_size, const PronunciationScorerConfig &config) {
  auto s = std::unique_ptr<PronunciationScorer>(new PronunciationScorer);
  s->impl_ = Impl::Create(config, model, model_size, bundle, bundle_size);
  if (!s->impl_) return nullptr;
  return s;
}

const std::string &PronunciationScorer::Language() const {
  return impl_->Language();
}

PronunciationResult PronunciationScorer::Score(const float *samples, int32_t n,
                                               int32_t sample_rate,
                                               const Target &target,
                                               float strictness) const {
  return impl_->Score(samples, n, sample_rate, target, strictness);
}

PronunciationResult PronunciationScorer::Score(const float *samples, int32_t n,
                                               int32_t sample_rate,
                                               const std::string &target_json,
                                               float strictness) const {
  Target target;
  PronunciationResult r;
  if (!ParseTarget(target_json, &target, &r.error)) return r;
  return impl_->Score(samples, n, sample_rate, target, strictness);
}

PronunciationScorer::Prepared PronunciationScorer::Prepare(
    const float *samples, int32_t n, int32_t sample_rate, const Target &target) const {
  return impl_->Prepare(samples, n, sample_rate, target);
}

PronunciationResult PronunciationScorer::Finish(const Prepared &prepared,
                                                const std::vector<ModelOutput> &outputs,
                                                const Target &target,
                                                float strictness) const {
  return impl_->Finish(prepared, outputs, target, strictness);
}

PronunciationResult PronunciationScorer::ScorePosteriors(
    const float *log_probs, int32_t num_frames, double duration_s,
    const Target &target, float strictness) const {
  return impl_->ScorePosteriors(log_probs, num_frames, duration_s, target,
                                strictness, nullptr, nullptr, 0);
}

}  // namespace pronunciada
