// pronunciada/csrc/pronunciation-lattice.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_LATTICE_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_LATTICE_H_

#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pronunciada/csrc/pronunciation-math.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// Target sounds -> CTC token lattice. A port of
// pronunciada/reference/lattice.py; the comments there define the terms.
//
// slot   one target sound, with one or more alternatives (token sequences
//        with a log weight) and possibly skippable
// state  a lattice node with a label: a token id, kBlankLabel or kWildLabel
//        ("any speech"). Every state has an implicit self-loop. States are
//        numbered in creation order, which is topological.

constexpr int32_t kBlankLabel = -1;
constexpr int32_t kWildLabel = -2;

struct SlotAlt {
  std::vector<int32_t> ids;
  double weight = 0.0;
  int32_t index = 0;  // 0 canonical, k >= 1 the k-th entry of the target's alts
};

struct Slot {
  std::vector<SlotAlt> alts;
  double skip = kNegInf;                        // log weight of skipping
  std::vector<std::pair<int32_t, double>> wild;  // wildcard chains (length, w)

  bool Skippable() const { return skip > kNegInf; }
};

struct Lattice {
  std::vector<int32_t> lab, slot, alt;
  std::vector<char> is_tok;
  std::vector<double> init, fin;
  // arcs in creation order; self-loops are not listed
  std::vector<int32_t> src, dst;
  std::vector<double> w;
  std::vector<std::vector<std::pair<int32_t, double>>> entries;
  std::vector<std::vector<int32_t>> exits;
  std::vector<std::map<int32_t, int32_t>> first_tok;  // alt index -> token id

  int32_t NumStates() const { return static_cast<int32_t>(lab.size()); }
};

// Arcs of the canonical lattice around each slot, for the stitched evidence
// pass. Virtual states: S = START (source only), S + 1 = END.
struct SlotArcs {
  struct In { int32_t slot, src; double w; };
  struct Out { int32_t slot, dst; double w; };
  struct Cross { int32_t slot, src, dst; double w; };
  std::vector<In> in;
  std::vector<Out> out;
  std::vector<Cross> cross;
};

// Returns false when a sound uses a symbol that is not a token.
bool SlotsFromSounds(const std::vector<TargetSound> &sounds,
                     const std::unordered_map<std::string, int32_t> &token_id,
                     std::vector<Slot> *slots, std::string *error);

// One wildcard chain per distinct alternative length, sorted by length
std::vector<std::pair<int32_t, double>> WildChains(const Slot &slot);

// "Any speech or nothing" in place of a slot
Slot WildSlot(const Slot &slot);

Lattice BuildLattice(const std::vector<Slot> &slots);

// Block-diagonal union; offsets[b] = first state of block b
Lattice ConcatLattices(const std::vector<Lattice> &lats,
                       std::vector<int32_t> *offsets);

SlotArcs BuildSlotArcs(const std::vector<Slot> &slots, const Lattice &lat);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_LATTICE_H_
