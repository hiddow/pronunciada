// pronunciada/csrc/pronunciation-pitch.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_PITCH_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_PITCH_H_

#include <vector>

#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// Pitch tracking and the frame features of the tone model. A port of
// pronunciada/prosody/f0.py and pronunciada/prosody/features.py.
//
// Frame grid: 10 ms; frame i is centred at 0.01 i + 0.005 s and there are
// (num_samples + 80) / 160 frames, the grid of the fbank features. Frame j of
// the speech model (20 ms) starts at 10 ms frame 2 j + 3.

struct PitchTrack {
  std::vector<float> f0;         // Hz, 0 where unvoiced
  std::vector<char> voiced;      // the tracker's decision
  std::vector<float> voicing;    // voicing probability
  std::vector<float> energy_db;  // frame energy, 0 = the 95th percentile

  int32_t NumFrames() const { return static_cast<int32_t>(f0.size()); }
};

// YIN-style candidates and Viterbi smoothing.
// samples: 16 kHz mono; taps / skip: the 16 -> 8 kHz low-pass and the number
// of output samples it delays (bundle entries pitch/resample_taps,
// pitch/resample_skip).
PitchTrack TrackPitch(const float *samples, int32_t n,
                      const std::vector<double> &taps, int32_t skip);

constexpr int32_t kNumPitchFeatures = 5;

// [num_frames][5]: log-F0 (z-scored over the voiced frames, interpolated
// through unvoiced stretches), voicing, log-energy (z-scored), and the
// regression deltas of the first and the third.
std::vector<float> PitchFrameFeatures(const PitchTrack &track);

// [num_frames][2]: log-F0 minus its local register, and the register (the
// voicing-weighted moving mean of log-F0 over +-0.75 s).
std::vector<float> RegisterFeatures(const std::vector<float> &feats,
                                    int32_t num_frames);

// [num_frames][bank columns]: low-frequency log-mel frames on the pitch grid.
// bank: [bins][columns] row-major mel filters; window: 400 samples.
std::vector<float> LowMelFeatures(const float *samples, int32_t n,
                                  int32_t num_frames,
                                  const std::vector<float> &bank,
                                  int32_t num_bins,
                                  const std::vector<float> &window);

// A syllable's place on the 10 ms grid.
struct SyllableWindow {
  int32_t start = 0;  // window [start, end)
  int32_t end = 0;
  int32_t nuc_start = 0;  // the nucleus (falls back to the window)
  int32_t nuc_end = 0;
  int32_t tok_start = 0;  // span of the syllable's aligned sounds
  int32_t tok_end = 0;
};

std::vector<SyllableWindow> SyllableWindows(const Target &target,
                                            const Evidence &ev,
                                            int32_t num_frames);

// Number of mask columns the network input adds to the pitch features
constexpr int32_t kNumContextMasks = 5;

// Network input of syllable i: [ctx_len][dim + 5], the frames from the
// previous syllable's start to the next syllable's end, left-aligned and zero
// padded. Columns: the 5 pitch features, 5 masks (target, nucleus, previous,
// next, valid), then the remaining dim - 5 feature columns.
// feats: [num_frames][dim]. out: ctx_len * (dim + 5) values.
void ContextInput(const std::vector<float> &feats, int32_t num_frames,
                  int32_t dim, const std::vector<SyllableWindow> &wins,
                  int32_t i, int32_t ctx_len, float *out);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_PITCH_H_
