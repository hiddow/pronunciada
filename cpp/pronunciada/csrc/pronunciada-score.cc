// pronunciada/csrc/pronunciada-score.cc
//
// Copyright (c)  2026  Moglearn
//
// Scores a recording against its expected sounds and prints the result as
// JSON.
//
//   pronunciada-score --model model.q4.onnx --bundle pronunciada-en.bin \
//       --wav clip.wav --target target.json [--strictness 0.5]
//
// The target is the "pronunciada-target" JSON object that the Python
// package's phones_for(text, lang) returns (docs/PHONES.md).

#include <sys/resource.h>

#include <algorithm>
#include <chrono>  // NOLINT
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "pronunciada/csrc/pronunciation-acoustic-model.h"
#include "pronunciada/csrc/pronunciation-adapter.h"
#include "pronunciada/csrc/pronunciation-bundle.h"
#include "pronunciada/csrc/pronunciation-pitch.h"
#include "pronunciada/csrc/pronunciation-scorer.h"
#include "pronunciada/csrc/wave-reader.h"

namespace {

const char *kUsage = R"usage(
Score a recording against its expected sounds.

  pronunciada-score --model model.q4.onnx --bundle pronunciada-en.bin \
      --wav clip.wav --target target.json

Options:
  --model PATH        the speech model (model.q4.onnx)
  --bundle PATH       the language bundle (pronunciada-<lang>.bin)
  --wav PATH          16 kHz mono WAVE file (16-bit PCM or 32-bit float)
  --target PATH       the expected sounds, JSON (pronunciada-target version 1)
  --strictness X      0 lenient .. 1 strict (default 0.5)
  --num-threads N     threads of the speech model (default: ONNX Runtime's)
  --out PATH          write the result there instead of standard output
  --list PATH         score many clips with one model load: one clip per line,
                      "wav<TAB>target<TAB>out"
  --posteriors PATH   score ready frame log-posteriors (raw float32,
                      frames x 127) instead of running the speech model;
                      needs --num-samples; in a list: a fourth and a fifth
                      column
  --num-samples N     length of the recording in samples, with --posteriors
  --prosody 0         do not score tones or word stress: sound-based scores only
  --external-model 1  run the speech model outside the scorer, between
                      Prepare and Finish (the path of the threaded browser
                      build); the results are the same
  --delivery 0        skip the human-scale scores (0-10 sentence and word
                      scores, 0-2 sound scores, nativeness)
  --repeat N          score each clip N times and report the last (timing)
  --benchmark         with --list: after one warm-up pass, score every clip
                      --repeat times and print load time, time per clip
                      (median, 90th percentile, worst), speed against real
                      time and peak memory as one JSON object; no result files
  --debug             print what is loaded
)usage";

bool ReadFile(const std::string &path, std::string *out) {
  std::ifstream is(path, std::ios::binary);
  if (!is) return false;
  std::ostringstream ss;
  ss << is.rdbuf();
  *out = ss.str();
  return true;
}

struct Job {
  std::string wav, target, out, posteriors;
  long num_samples = 0;
};

// --external-model 1: the scorer is created without the speech model and
// this one is run between Prepare and Finish (the browser's threaded path)
std::unique_ptr<pronunciada::AcousticModel> g_external_holder;
const pronunciada::AcousticModel *g_external = nullptr;

int RunJob(const pronunciada::PronunciationScorer &scorer, const Job &job,
           float strictness, int repeat) {
  std::string target_json, error;
  if (!ReadFile(job.target, &target_json)) {
    fprintf(stderr, "cannot read %s\n", job.target.c_str());
    return 1;
  }
  pronunciada::Target target;
  if (!pronunciada::ParseTarget(target_json, &target, &error)) {
    fprintf(stderr, "%s: %s\n", job.target.c_str(), error.c_str());
    return 1;
  }
  pronunciada::PronunciationResult r;
  if (!job.posteriors.empty()) {
    std::string raw;
    if (!ReadFile(job.posteriors, &raw)) {
      fprintf(stderr, "cannot read %s\n", job.posteriors.c_str());
      return 1;
    }
    std::vector<float> lp(raw.size() / sizeof(float));
    memcpy(lp.data(), raw.data(), lp.size() * sizeof(float));
    for (int k = 0; k != repeat; ++k) {
      r = scorer.ScorePosteriors(lp.data(), static_cast<int32_t>(lp.size() / 127),
                                 job.num_samples / 16000.0, target, strictness);
    }
  } else {
    std::vector<float> samples;
    int32_t sample_rate = 0;
    if (!pronunciada::ReadWave(job.wav, &samples, &sample_rate, &error)) {
      fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    for (int k = 0; k != repeat; ++k) {
      if (g_external) {
        // the two-step path a caller with its own speech model uses
        auto p = scorer.Prepare(samples.data(), static_cast<int32_t>(samples.size()),
                                sample_rate, target);
        std::vector<pronunciada::ModelOutput> outs;
        for (const auto &run : p.plan.runs) outs.push_back(g_external->Forward(run, p.outputs));
        r = scorer.Finish(p, outs, target, strictness);
      } else {
        r = scorer.Score(samples.data(), static_cast<int32_t>(samples.size()),
                         sample_rate, target, strictness);
      }
    }
  }
  std::string json = r.ToJson();
  if (job.out.empty()) {
    std::cout << json << "\n";
  } else {
    std::ofstream os(job.out, std::ios::binary);
    os << json << "\n";
  }
  if (!r.error.empty()) {
    fprintf(stderr, "%s: %s\n", job.wav.c_str(), r.error.c_str());
    return 1;
  }
  return 0;
}

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Peak resident memory of this process, MB
double PeakMemoryMb() {
  struct rusage u;
  getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
  return u.ru_maxrss / (1024.0 * 1024.0);  // bytes
#else
  return u.ru_maxrss / 1024.0;  // kilobytes
#endif
}

// Timing of the whole pipeline on a list of recordings: what a phone
// measurement reports (docs/CPP_PHONE_MEASUREMENT.md).
int Benchmark(const pronunciada::PronunciationScorer &scorer,
              const std::vector<Job> &jobs, float strictness, int repeat,
              double load_ms, int num_threads) {
  struct Clip {
    std::vector<float> samples;
    pronunciada::Target target;
  };
  std::vector<Clip> clips;
  double audio_s = 0.0;
  for (const Job &j : jobs) {
    Clip c;
    std::string json, error;
    int32_t rate = 0;
    if (!ReadFile(j.target, &json) ||
        !pronunciada::ParseTarget(json, &c.target, &error) ||
        !pronunciada::ReadWave(j.wav, &c.samples, &rate, &error) ||
        rate != 16000) {
      fprintf(stderr, "cannot use %s: %s\n", j.wav.c_str(), error.c_str());
      return 1;
    }
    audio_s += c.samples.size() / 16000.0;
    clips.push_back(std::move(c));
  }
  auto run = [&](const Clip &c) {
    return scorer.Score(c.samples.data(), static_cast<int32_t>(c.samples.size()),
                        16000, c.target, strictness);
  };
  for (const Clip &c : clips) run(c);  // warm-up
  std::vector<double> total, model, align, score;
  for (int k = 0; k != repeat; ++k) {
    for (const Clip &c : clips) {
      double t = NowMs();
      pronunciada::PronunciationResult r = run(c);
      total.push_back(NowMs() - t);
      model.push_back(r.ms_model + r.ms_adapter);
      align.push_back(r.ms_align);
      score.push_back(r.ms_score);
    }
  }
  auto pct = [](std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(q * (v.size() - 1) + 0.5)];
  };
  double sum = 0.0;
  for (double v : total) sum += v;
  printf("{\"language\": \"%s\", \"clips\": %zu, \"audio_s\": %.1f, "
         "\"threads\": %d, \"repeat\": %d, \"load_ms\": %.0f, "
         "\"clip_ms\": {\"median\": %.1f, \"p90\": %.1f, \"max\": %.1f}, "
         "\"median_ms\": {\"features_and_model\": %.1f, \"alignment\": %.1f, "
         "\"scoring\": %.1f}, \"times_real_time\": %.1f, "
         "\"peak_memory_mb\": %.0f}\n",
         scorer.Language().c_str(), clips.size(), audio_s, num_threads, repeat,
         load_ms, pct(total, 0.5), pct(total, 0.9), pct(total, 1.0),
         pct(model, 0.5), pct(align, 0.5), pct(score, 0.5),
         audio_s * repeat * 1000.0 / sum, PeakMemoryMb());
  return 0;
}

// development aid: the adapted frame log-posteriors the C++ speech model,
// edge padding and adapter give for one recording (raw float32, frames x 127)
int DumpPosteriors(const pronunciada::PronunciationScorerConfig &config,
                   const std::string &wav, const std::string &out) {
  std::string error;
  auto bundle = pronunciada::Bundle::FromFile(config.bundle, &error);
  auto model = bundle ? pronunciada::AcousticModel::Create(config.model, config.num_threads, &error)
                      : nullptr;
  std::vector<float> samples;
  int32_t rate = 0;
  if (!model || !pronunciada::ReadWave(wav, &samples, &rate, &error)) {
    fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  pronunciada::EdgePadOptions pad;
  pad.target_s = bundle->Scalar("meta/edge_target_s");
  pad.trigger_s = bundle->Scalar("meta/edge_trigger_s");
  pad.rel_db = bundle->Scalar("meta/edge_rel_db");
  pad.noise_db = bundle->Scalar("meta/edge_noise_db");
  pronunciada::AcousticOutput ac =
      model->Run(samples.data(), static_cast<int32_t>(samples.size()), pad, {});
  {
    // the stages before the adapter too: <out>.raw (the model's output),
    // <out>.fbank (the recording's own log-mel features)
    std::ofstream raw(out + ".raw", std::ios::binary);
    raw.write(reinterpret_cast<const char *>(ac.log_probs.data()),
              ac.log_probs.size() * sizeof(float));
    std::ofstream fb(out + ".fbank", std::ios::binary);
    fb.write(reinterpret_cast<const char *>(ac.fbank.data()), ac.fbank.size() * sizeof(float));
  }
  pronunciada::Adapter adapter;
  if (adapter.Load(*bundle)) adapter.Apply(&ac.log_probs, ac.num_frames, ac.vocab);
  std::ofstream os(out, std::ios::binary);
  os.write(reinterpret_cast<const char *>(ac.log_probs.data()),
           ac.log_probs.size() * sizeof(float));
  return 0;
}

int DumpPitch(const std::string &bundle_path, const std::string &wav,
              const std::string &out) {
  std::string error;
  auto bundle = pronunciada::Bundle::FromFile(bundle_path, &error);
  std::vector<float> samples;
  int32_t sample_rate = 0;
  if (!bundle || !pronunciada::ReadWave(wav, &samples, &sample_rate, &error)) {
    fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  int32_t n = static_cast<int32_t>(samples.size());
  pronunciada::PitchTrack tr = pronunciada::TrackPitch(
      samples.data(), n, bundle->Doubles("pitch/resample_taps"),
      bundle->Ints("pitch/resample_skip")[0]);
  int32_t T = tr.NumFrames();
  std::vector<float> ff = pronunciada::PitchFrameFeatures(tr);
  std::vector<float> reg = pronunciada::RegisterFeatures(ff, T);
  int32_t bins = bundle->Shape("prosody/lowmel_bank")[0];
  std::vector<float> bank = bundle->Floats("prosody/lowmel_bank");
  int32_t cols = static_cast<int32_t>(bank.size()) / bins;
  std::vector<float> mel = pronunciada::LowMelFeatures(
      samples.data(), n, T, bank, bins, bundle->Floats("prosody/lowmel_window"));
  std::ofstream os(out, std::ios::binary);
  for (int32_t i = 0; i != T; ++i) {
    float row[4] = {tr.f0[i], tr.voiced[i] ? 1.0f : 0.0f, tr.voicing[i],
                    tr.energy_db[i]};
    os.write(reinterpret_cast<const char *>(row), sizeof(row));
    os.write(reinterpret_cast<const char *>(&ff[i * 5]), 5 * sizeof(float));
    os.write(reinterpret_cast<const char *>(&reg[i * 2]), 2 * sizeof(float));
    os.write(reinterpret_cast<const char *>(&mel[i * cols]), cols * sizeof(float));
  }
  return 0;
}

}  // namespace

int main(int argc, char *argv[]) {
  std::map<std::string, std::string> opt;
  bool debug = false;
  bool benchmark = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      fputs(kUsage, stdout);
      return 0;
    }
    if (a == "--debug") {
      debug = true;
      continue;
    }
    if (a == "--benchmark") {
      benchmark = true;
      continue;
    }
    if (a.rfind("--", 0) != 0 || i + 1 >= argc) {
      fprintf(stderr, "unexpected argument %s\n%s", a.c_str(), kUsage);
      return 2;
    }
    opt[a.substr(2)] = argv[++i];
  }
  pronunciada::PronunciationScorerConfig config;
  config.model = opt["model"];
  config.bundle = opt["bundle"];
  config.num_threads = atoi(opt.count("num-threads") ? opt["num-threads"].c_str() : "0");
  config.debug = debug;
  config.prosody = !opt.count("prosody") || opt["prosody"] != "0";
  config.delivery = !opt.count("delivery") || opt["delivery"] != "0";
  float strictness = opt.count("strictness") ? static_cast<float>(atof(opt["strictness"].c_str())) : 0.5f;
  int repeat = opt.count("repeat") ? atoi(opt["repeat"].c_str()) : 1;

  if (opt.count("dump-posteriors")) {
    return DumpPosteriors(config, opt["wav"], opt["dump-posteriors"]);
  }
  if (opt.count("dump-pitch")) {
    // development aid: the pitch track and the tone model's frame features of
    // one recording as raw float32 rows (f0, voiced, voicing, energy, the 5
    // pitch features, the 2 register features, the low-mel columns)
    return DumpPitch(config.bundle, opt["wav"], opt["dump-pitch"]);
  }

  std::vector<Job> jobs;
  if (opt.count("list")) {
    std::ifstream is(opt["list"]);
    if (!is) {
      fprintf(stderr, "cannot read %s\n", opt["list"].c_str());
      return 2;
    }
    std::string line;
    while (std::getline(is, line)) {
      if (line.empty()) continue;
      std::vector<std::string> f;
      std::stringstream ss(line);
      std::string cell;
      while (std::getline(ss, cell, '\t')) f.push_back(cell);
      if (f.size() < 3) {
        fprintf(stderr, "bad list line: %s\n", line.c_str());
        return 2;
      }
      Job j;
      j.wav = f[0];
      j.target = f[1];
      j.out = f[2];
      if (f.size() >= 5) {
        j.posteriors = f[3];
        j.num_samples = atol(f[4].c_str());
      }
      jobs.push_back(j);
    }
  } else {
    Job j;
    j.wav = opt["wav"];
    j.target = opt["target"];
    j.out = opt["out"];
    j.posteriors = opt["posteriors"];
    j.num_samples = opt.count("num-samples") ? atol(opt["num-samples"].c_str()) : 0;
    if (j.target.empty() || (j.wav.empty() && j.posteriors.empty())) {
      fputs(kUsage, stderr);
      return 2;
    }
    jobs.push_back(j);
  }
  bool all_posteriors = true;
  for (const Job &j : jobs) all_posteriors = all_posteriors && !j.posteriors.empty();

  std::unique_ptr<pronunciada::PronunciationScorer> scorer;
  double t_load = NowMs();
  if (opt.count("external-model") && opt["external-model"] != "0") {
    std::string bundle, error;
    if (!ReadFile(config.bundle, &bundle)) {
      fprintf(stderr, "cannot read %s\n", config.bundle.c_str());
      return 2;
    }
    g_external_holder = pronunciada::AcousticModel::Create(config.model, config.num_threads, &error);
    if (!g_external_holder) {
      fprintf(stderr, "%s\n", error.c_str());
      return 2;
    }
    g_external = g_external_holder.get();
    config.external_model = true;
    scorer = pronunciada::PronunciationScorer::Create(nullptr, 0, bundle.data(),
                                                      bundle.size(), config);
  } else if (all_posteriors && config.model.empty()) {
    // no speech model needed: only the bundle is loaded
    std::string bundle;
    if (!ReadFile(config.bundle, &bundle)) {
      fprintf(stderr, "cannot read %s\n", config.bundle.c_str());
      return 2;
    }
    scorer = pronunciada::PronunciationScorer::Create(nullptr, 0, bundle.data(),
                                                      bundle.size(), config);
  } else {
    if (debug) fprintf(stderr, "%s\n", config.ToString().c_str());
    scorer = pronunciada::PronunciationScorer::Create(config);
  }
  if (!scorer) return 2;
  int rc = 0;
  if (benchmark) {
    rc = Benchmark(*scorer, jobs, strictness, repeat, NowMs() - t_load,
                   config.num_threads);
  } else {
    for (const Job &j : jobs) rc |= RunJob(*scorer, j, strictness, repeat);
  }
  // the model goes before ONNX Runtime's own static state does
  scorer.reset();
  g_external = nullptr;
  g_external_holder.reset();
  return rc;
}
