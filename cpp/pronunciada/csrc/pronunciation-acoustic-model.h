// pronunciada/csrc/pronunciation-acoustic-model.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_ACOUSTIC_MODEL_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_ACOUSTIC_MODEL_H_

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace pronunciada {

// How a tightly cut clip is padded with silence before the speech model
// (pronunciada/audio.py edge_pad).
struct EdgePadOptions {
  double target_s = 0.3;    // silence the model gets on a tightly cut side
  double trigger_s = 0.06;  // a side is tightly cut below this
  double rel_db = 35.0;
  double noise_db = 12.0;
};

// French: a clip whose speech is short is heard after each of a few native
// recordings (pronunciada/audio.py carriers); the model's output is averaged
// over them and cut back to the clip's own frames.
struct CarrierOptions {
  std::vector<std::vector<float>> recordings;  // 16 kHz, whole 20 ms frames
  double max_speech_s = 1.2;  // longer clips are not touched
  double gap_s = 0.1;         // silence between the carrier and the clip
};

struct AcousticOutput {
  int32_t num_frames = 0;
  int32_t vocab = 0;
  std::vector<float> log_probs;  // [num_frames][vocab]
  // extra graph outputs that were asked for: name -> [num_frames][dim]
  std::map<std::string, std::vector<float>> layers;
  std::map<std::string, int32_t> layer_dim;
  // the log-mel features of the recording itself: [num_fbank][80]
  std::vector<float> fbank;
  int32_t num_fbank = 0;
};

// One run of the speech model: its input features and which of its output
// frames belong to the clip.
struct ModelRun {
  std::vector<float> features;  // [num_fbank][80]
  int32_t num_fbank = 0;
  int32_t skip = 0;   // output frames to drop at the start
  int32_t keep = -1;  // output frames to keep after them; -1 = all
};

// What the model has to be run on for one recording: one run, or one per
// carrier recording (French short clips), whose outputs are averaged.
struct ModelPlan {
  std::vector<ModelRun> runs;
  std::vector<float> fbank;  // the recording's own features
  int32_t num_fbank = 0;
};

// The model's output for one run, as the model returns it: log_probs
// [num_frames][vocab] (num_frames = its "log_probs_len" output) and the
// asked-for layers, each [num_frames][dim].
struct ModelOutput {
  int32_t num_frames = 0;
  int32_t vocab = 0;
  std::vector<float> log_probs;
  std::map<std::string, std::vector<float>> layers;
  std::map<std::string, int32_t> layer_dim;
};

// The speech model (ZIPA Zipformer CTC, an ONNX file) with its features:
// 16 kHz mono samples -> 80-bin fbank -> frame log-posteriors, one frame per
// 20 ms, frame j starting at 0.02 j + 0.03 s.
class AcousticModel {
 public:
  static constexpr double kFrameShift = 0.02;
  static constexpr double kTimeOffset = 0.03;
  static constexpr int32_t kSampleRate = 16000;

  // Returns nullptr and fills *error when the model cannot be loaded.
  static std::unique_ptr<AcousticModel> Create(const std::string &path,
                                               int32_t num_threads,
                                               std::string *error);
  static std::unique_ptr<AcousticModel> Create(const void *data, size_t n,
                                               int32_t num_threads,
                                               std::string *error);
  ~AcousticModel();

  bool HasOutput(const std::string &name) const;

  // extra: names of further graph outputs to return (step 2; may be empty)
  AcousticOutput Run(const float *samples, int32_t n, const EdgePadOptions &pad,
                     const std::vector<std::string> &extra,
                     const CarrierOptions *carriers = nullptr) const;

  // One model run, outputs as the model gives them.
  ModelOutput Forward(const ModelRun &run, const std::vector<std::string> &extra) const;

  // The runs a recording needs (edge padding, carriers). Needs no model: a
  // caller that runs the model elsewhere (the browser's threaded ONNX
  // Runtime) uses Plan and Combine around its own runs.
  static ModelPlan Plan(const float *samples, int32_t n, const EdgePadOptions &pad,
                        const CarrierOptions *carriers);

  // The clip's frames of each run, averaged over the runs.
  static AcousticOutput Combine(const ModelPlan &plan,
                                const std::vector<ModelOutput> &outputs);

 private:
  AcousticModel();
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// 80-bin log-mel fbank [num_frames][80] with the options of
// pronunciada/audio.py (lhotse-compatible).
std::vector<float> ComputeFbank(const float *samples, int32_t n,
                                int32_t *num_frames);

// Whole 20 ms frames of silence to add before and after the clip.
void EdgePad(const float *samples, int32_t n, const EdgePadOptions &opts,
             int32_t *before, int32_t *after);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_ACOUSTIC_MODEL_H_
