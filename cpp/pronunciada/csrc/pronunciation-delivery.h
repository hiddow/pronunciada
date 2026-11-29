// pronunciada/csrc/pronunciation-delivery.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_DELIVERY_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_DELIVERY_H_

#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-pitch.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// Sentence "delivery" measures: rhythm, pauses, pitch, loudness and the
// recogniser's disfluency evidence of one utterance, and the pooling of the
// speech model's internal layers. A port of pronunciada/delivery.py and of
// the pitch summary of pronunciada/sentence_head.py.
//
// "Speech" is the stretch from the first sound's start to the last sound's
// end of the alignment, minus silent gaps longer than 0.2 s between sounds.

struct DeliveryInput {
  const float *samples = nullptr;  // 16 kHz
  int32_t num_samples = 0;
  const float *fbank = nullptr;    // [num_fbank][80] log-mel of the recording
  int32_t num_fbank = 0;
  const float *log_probs = nullptr;  // [num_frames][vocab], adapted
  int32_t num_frames = 0;
  int32_t vocab = 0;
  const Target *target = nullptr;
  const Evidence *ev = nullptr;
  const std::unordered_map<std::string, int32_t> *token_id = nullptr;
  const PitchTrack *track = nullptr;  // nullptr: the pitch group stays NaN
};

// name -> value; NaN where a measure is undefined. The names are those of
// pronunciada.delivery (RHYTHM, PAUSES, PITCH, LOUDNESS, DISFLUENCY) plus
// f0_med_hz, f0_p10_hz, f0_p90_hz.
std::map<std::string, double> DeliveryFeatures(const DeliveryInput &in);

// Speech segments [a, b) in model frames.
std::vector<std::pair<int32_t, int32_t>> SpeechSegments(const Evidence &ev);

// [2 * dim]: mean then standard deviation of a layer [num_frames][dim] over
// the speech frames (over all frames when fewer than two are speech).
std::vector<float> PoolLayer(const std::vector<float> &layer, int32_t num_frames,
                             int32_t dim,
                             const std::vector<std::pair<int32_t, int32_t>> &segs);

// Per word the frame span [a, b) from its first sound's start to its last
// sound's end (a word without frames: the two frames around its position).
std::vector<std::pair<int32_t, int32_t>> WordFrameSpans(const Target &target,
                                                        const Evidence &ev,
                                                        int32_t num_frames);

// Per sound the frame window of its span widened by one frame on each side
// (empty span: the two frames around its position).
std::vector<std::pair<int32_t, int32_t>> SoundWindows(const Evidence &ev,
                                                      int32_t num_frames);

// Mean of a layer over frames [a, b), accumulated in single precision as
// NumPy does; out: dim values.
void MeanFrames(const std::vector<float> &layer, int32_t dim, int32_t a,
                int32_t b, float *out);

// Mean then standard deviation over frames [a, b); out: 2 * dim values.
void MeanStdFrames(const std::vector<float> &layer, int32_t dim,
                   const std::vector<int32_t> &frames, float *out);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_DELIVERY_H_
