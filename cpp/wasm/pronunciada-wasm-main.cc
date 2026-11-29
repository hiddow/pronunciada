// wasm/pronunciada-wasm-main.cc
//
// Copyright (c)  2026  Moglearn
//
// The functions the browser calls. They wrap the C API so that JavaScript
// passes and receives only numbers and strings: the result comes back as one
// JSON string, and no struct layout is shared with JavaScript.

#include <cstdlib>
#include <cstring>
#include <string>

#include "pronunciada/c-api/c-api.h"

extern "C" {

// model, bundle: paths in the Emscripten file system (the preloaded assets).
// Returns 0 when the files cannot be loaded.
const PronunciadaScorer *PronunciadaWasmCreate(const char *model,
                                               const char *bundle,
                                               int32_t num_threads) {
  PronunciadaScorerConfig config;
  memset(&config, 0, sizeof(config));
  config.model = model;
  config.bundle = bundle;
  config.num_threads = num_threads;
  return PronunciadaCreateScorer(&config);
}

// The model and the language file from memory (copied by the library; the
// caller frees its buffers afterwards).
const PronunciadaScorer *PronunciadaWasmCreateFromBuffers(const void *model,
                                                          uint32_t model_size,
                                                          const void *bundle,
                                                          uint32_t bundle_size,
                                                          int32_t num_threads) {
  PronunciadaScorerConfig config;
  memset(&config, 0, sizeof(config));
  config.num_threads = num_threads;
  return PronunciadaCreateScorerFromBuffers(&config, model, model_size, bundle,
                                            bundle_size);
}

void PronunciadaWasmDestroy(const PronunciadaScorer *scorer) {
  PronunciadaDestroyScorer(scorer);
}

const char *PronunciadaWasmLanguage(const PronunciadaScorer *scorer) {
  return PronunciadaScorerLanguage(scorer);
}

// Returns the result as a JSON string allocated with malloc(); the caller
// frees it. On failure the object has one member, "error".
char *PronunciadaWasmScore(const PronunciadaScorer *scorer,
                           const float *samples, int32_t n,
                           int32_t sample_rate, const char *target_json,
                           float strictness) {
  const PronunciadaResult *r =
      PronunciadaScore(scorer, samples, n, sample_rate, target_json, strictness);
  std::string json = r ? r->json : "{\"error\": \"no scorer or no target\"}";
  PronunciadaDestroyResult(r);
  char *out = static_cast<char *>(malloc(json.size() + 1));
  memcpy(out, json.c_str(), json.size() + 1);
  return out;
}

}  // extern "C"

int main() { return 0; }
