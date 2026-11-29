// pronunciada/c-api/c-api.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/c-api/c-api.h"

#include <memory>
#include <string>
#include <vector>

#include "pronunciada/csrc/pronunciation-scorer.h"

struct PronunciadaScorer {
  std::unique_ptr<pronunciada::PronunciationScorer> impl;
};

namespace {

// A result and the storage its pointers refer to. `c` is the first member,
// so the struct handed to the caller is also the pointer that is freed.
struct ResultHolder {
  PronunciadaResult c;
  pronunciada::PronunciationResult r;
  std::string warnings, json;
  std::vector<PronunciadaWord> words;
  std::vector<PronunciadaSyllable> syllables;
  std::vector<PronunciadaSound> sounds;
};

pronunciada::PronunciationScorerConfig Convert(const PronunciadaScorerConfig *c) {
  pronunciada::PronunciationScorerConfig config;
  config.model = c->model ? c->model : "";
  config.bundle = c->bundle ? c->bundle : "";
  config.num_threads = c->num_threads;
  config.provider = (c->provider && c->provider[0]) ? c->provider : "cpu";
  config.debug = c->debug != 0;
  return config;
}

}  // namespace

const PronunciadaScorer *PronunciadaCreateScorer(
    const PronunciadaScorerConfig *config) {
  if (!config) return nullptr;
  auto impl = pronunciada::PronunciationScorer::Create(Convert(config));
  if (!impl) return nullptr;
  auto *s = new PronunciadaScorer;
  s->impl = std::move(impl);
  return s;
}

const PronunciadaScorer *PronunciadaCreateScorerFromBuffers(
    const PronunciadaScorerConfig *config, const void *model,
    uint64_t model_size, const void *bundle, uint64_t bundle_size) {
  if (!config || !model || !bundle) return nullptr;
  auto impl = pronunciada::PronunciationScorer::Create(
      model, model_size, bundle, bundle_size, Convert(config));
  if (!impl) return nullptr;
  auto *s = new PronunciadaScorer;
  s->impl = std::move(impl);
  return s;
}

void PronunciadaDestroyScorer(const PronunciadaScorer *scorer) { delete scorer; }

const char *PronunciadaScorerLanguage(const PronunciadaScorer *scorer) {
  return scorer ? scorer->impl->Language().c_str() : "";
}

const PronunciadaResult *PronunciadaScore(const PronunciadaScorer *scorer,
                                          const float *samples, int32_t n,
                                          int32_t sample_rate,
                                          const char *target_json,
                                          float strictness) {
  if (!scorer || !target_json || (n > 0 && !samples)) return nullptr;
  auto *h = new ResultHolder;
  h->r = scorer->impl->Score(samples, n, sample_rate, std::string(target_json),
                             strictness);
  const pronunciada::PronunciationResult &r = h->r;
  h->json = r.ToJson();
  for (size_t i = 0; i != r.warnings.size(); ++i) {
    h->warnings += (i ? "\n" : "") + r.warnings[i];
  }
  for (const auto &p : r.sounds) {
    PronunciadaSound s;
    s.ipa = p.ipa.c_str();
    s.prob = static_cast<float>(p.prob);
    s.prob_lenient = static_cast<float>(p.prob_lenient);
    s.prob_strict = static_cast<float>(p.prob_strict);
    s.start = static_cast<float>(p.start);
    s.end = static_cast<float>(p.end);
    s.heard = p.has_heard ? p.heard.c_str() : nullptr;
    s.contrast = static_cast<float>(p.contrast);
    h->sounds.push_back(s);
  }
  for (const auto &y : r.syllables) {
    PronunciadaSyllable s;
    s.text = y.text.c_str();
    s.first_sound = y.first_sound;
    s.num_sounds = y.num_sounds;
    s.start = static_cast<float>(y.start);
    s.end = static_cast<float>(y.end);
    s.tone_expected = y.tone_expected;
    s.tone_heard = y.tone_heard;
    s.tone_prob = static_cast<float>(y.tone_prob);
    s.prob = static_cast<float>(y.prob);
    s.stress_expected = y.stress_expected;
    s.stress_prob = static_cast<float>(y.stress_prob);
    h->syllables.push_back(s);
  }
  for (const auto &w : r.words) {
    PronunciadaWord o;
    o.text = w.text.c_str();
    o.prob = static_cast<float>(w.prob);
    o.sounds_prob = static_cast<float>(w.sounds_prob);
    o.present_prob = static_cast<float>(w.present_prob);
    o.tone_prob = static_cast<float>(w.tone_prob);
    o.omitted = w.omitted ? 1 : 0;
    o.start = static_cast<float>(w.start);
    o.end = static_cast<float>(w.end);
    o.first_sound = w.first_sound;
    o.num_sounds = w.num_sounds;
    o.first_syllable = w.first_syllable;
    o.num_syllables = w.num_syllables;
    o.stress_prob = static_cast<float>(w.stress_prob);
    h->words.push_back(o);
  }
  PronunciadaResult &c = h->c;
  c.error = r.error.c_str();
  c.prob = static_cast<float>(r.prob);
  c.strictness = static_cast<float>(r.strictness);
  c.completeness = static_cast<float>(r.completeness);
  c.num_words = static_cast<int32_t>(h->words.size());
  c.num_syllables = static_cast<int32_t>(h->syllables.size());
  c.num_sounds = static_cast<int32_t>(h->sounds.size());
  c.words = h->words.data();
  c.syllables = h->syllables.data();
  c.sounds = h->sounds.data();
  c.warnings = h->warnings.c_str();
  c.json = h->json.c_str();
  return &h->c;
}

void PronunciadaDestroyResult(const PronunciadaResult *result) {
  delete reinterpret_cast<const ResultHolder *>(result);
}
