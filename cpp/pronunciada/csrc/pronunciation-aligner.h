// pronunciada/csrc/pronunciation-aligner.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_ALIGNER_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_ALIGNER_H_

#include <string>
#include <vector>

#include "pronunciada/csrc/pronunciation-lattice.h"

namespace pronunciada {

// CTC forced alignment and per-sound evidence. A port of
// pronunciada/reference/align.py (score_slots); the quantities are defined
// there. All values are natural logs.

struct SlotEvidence {
  // min(L_can - L_wild, 0): how much better "any speech" explains the audio
  // than the expected sound
  double llr_sub = 0.0;
  // L_can - L_del: how much the audio needs this sound to be there
  double llr_del = 0.0;
  // frames [start_frame, end_frame) where the best path emits this sound's
  // tokens; empty when the best path skips it
  int32_t start_frame = 0;
  int32_t end_frame = 0;
  int32_t alt_index = -1;  // alternative used by the best path, -1 = none
  double peak_post = 0.0;
  std::string heard;  // greedy tokens over the span
  int32_t n_frames = 0;
};

struct FreeToken {
  int32_t token = 0;
  int32_t start = 0;
  int32_t end = 0;  // exclusive
};

struct Evidence {
  std::vector<SlotEvidence> slots;
  double l_can = 0.0;     // log P(audio | expected sounds); -1e6 if impossible
  bool possible = false;  // the expected sounds fit into the audio
  int32_t n_frames = 0;
  std::vector<FreeToken> free_tokens;
  // with insertion evidence: per gap after slot i, min(L_can - L_ins, 0), how
  // much better one or two extra sounds there explain the audio (NaN where it
  // is not computed); empty otherwise
  std::vector<double> llr_ins;
};

// lp: [num_frames, vocab] row-major adapted log-posteriors.
// exact = true skips the fast stitched pass (tests).
// insertion: also compute the extra-sound evidence (Korean, Japanese).
Evidence ScoreSlots(const float *lp, int32_t num_frames, int32_t vocab,
                    const std::vector<Slot> &slots,
                    const std::vector<std::string> &tokens, bool exact = false,
                    bool insertion = false);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_ALIGNER_H_
