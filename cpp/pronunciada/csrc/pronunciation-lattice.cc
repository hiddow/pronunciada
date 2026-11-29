// pronunciada/csrc/pronunciation-lattice.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-lattice.h"

#include <algorithm>

#include "pronunciada/csrc/pronunciation-bundle.h"

namespace pronunciada {

namespace {

// May state u be followed by token state v without a blank in between?
bool DirectOk(int32_t lab_u, int32_t lab_v) {
  return lab_u == kBlankLabel || lab_u == kWildLabel || lab_v == kWildLabel ||
         lab_u != lab_v;
}

const std::vector<int32_t> kLeadingBlank = {0};

}  // namespace

bool SlotsFromSounds(const std::vector<TargetSound> &sounds,
                     const std::unordered_map<std::string, int32_t> &token_id,
                     std::vector<Slot> *slots, std::string *error) {
  slots->clear();
  auto ids_of = [&](const std::string &ipa, std::vector<int32_t> *ids) {
    for (const std::string &c : SplitUtf8(ipa)) {
      auto it = token_id.find(c);
      if (it == token_id.end() || it->second < 4) {
        if (error) *error = "'" + ipa + "' uses a symbol that is not a token";
        return false;
      }
      ids->push_back(it->second);
    }
    return true;
  };
  for (const TargetSound &p : sounds) {
    Slot s;
    SlotAlt canonical;
    if (!ids_of(p.ipa, &canonical.ids)) return false;
    s.alts.push_back(std::move(canonical));
    int32_t k = 0;
    for (const auto &a : p.alts) {
      ++k;
      if (!a.first.empty()) {
        SlotAlt alt;
        if (!ids_of(a.first, &alt.ids)) return false;
        alt.weight = a.second;
        alt.index = k;
        s.alts.push_back(std::move(alt));
      } else {
        s.skip = LogAddExp(s.skip, a.second);
      }
    }
    slots->push_back(std::move(s));
  }
  return true;
}

std::vector<std::pair<int32_t, double>> WildChains(const Slot &slot) {
  std::map<int32_t, double> best;
  for (const SlotAlt &a : slot.alts) {
    int32_t n = static_cast<int32_t>(a.ids.size());
    auto it = best.find(n);
    if (it == best.end() || a.weight > it->second) best[n] = a.weight;
  }
  return std::vector<std::pair<int32_t, double>>(best.begin(), best.end());
}

Slot WildSlot(const Slot &slot) {
  Slot s;
  s.skip = 0.0;
  s.wild = WildChains(slot);
  return s;
}

Lattice BuildLattice(const std::vector<Slot> &slots) {
  Lattice L;
  auto add = [&L](int32_t label, int32_t s, int32_t a, bool tok) {
    L.lab.push_back(label);
    L.slot.push_back(s);
    L.alt.push_back(a);
    L.is_tok.push_back(tok);
    return static_cast<int32_t>(L.lab.size()) - 1;
  };
  auto arc = [&L](int32_t s, int32_t d, double w) {
    L.src.push_back(s);
    L.dst.push_back(d);
    L.w.push_back(w);
  };
  add(kBlankLabel, -1, -1, false);

  int32_t n = static_cast<int32_t>(slots.size());
  for (int32_t i = 0; i != n; ++i) {
    const Slot &sl = slots[i];
    std::vector<std::pair<int32_t, double>> ent;
    std::vector<int32_t> ex;
    std::map<int32_t, int32_t> ft;
    // wildcard chains first, then the alternatives in order
    std::vector<SlotAlt> chains;
    for (const auto &kw : sl.wild) {
      SlotAlt c;
      c.ids.assign(kw.first, kWildLabel);
      c.weight = kw.second;
      c.index = -2;
      chains.push_back(std::move(c));
    }
    chains.insert(chains.end(), sl.alts.begin(), sl.alts.end());
    for (const SlotAlt &c : chains) {
      int32_t prev_u = -1, prev_b = -1;
      for (int32_t tid : c.ids) {
        int32_t u = add(tid, i, c.index, true);
        int32_t b = add(kBlankLabel, i, c.index, false);
        arc(u, b, 0.0);
        if (prev_u < 0) {
          ent.emplace_back(u, c.weight);
          if (c.index >= 0) ft[c.index] = tid;
        } else {
          if (DirectOk(L.lab[prev_u], tid)) arc(prev_u, u, 0.0);
          arc(prev_b, u, 0.0);
        }
        prev_u = u;
        prev_b = b;
      }
      ex.push_back(prev_u);
      ex.push_back(prev_b);
    }
    L.entries.push_back(std::move(ent));
    L.exits.push_back(std::move(ex));
    L.first_tok.push_back(std::move(ft));
  }

  int32_t S = L.NumStates();
  L.init.assign(S, kNegInf);
  L.fin.assign(S, kNegInf);
  L.init[0] = 0.0;
  auto exits_ext = [&L](int32_t j) -> const std::vector<int32_t> & {
    return j < 0 ? kLeadingBlank : L.exits[j];
  };

  for (int32_t k = 0; k != n; ++k) {
    double gap = 0.0;
    int32_t j = k - 1;
    while (j >= -1) {
      for (int32_t p : exits_ext(j)) {
        for (const auto &vw : L.entries[k]) {
          if (DirectOk(L.lab[p], L.lab[vw.first])) {
            arc(p, vw.first, gap + vw.second);
          }
        }
      }
      if (j < 0 || !slots[j].Skippable()) break;
      gap += slots[j].skip;
      --j;
    }
    // START -> entries(k) when slots 0..k-1 are all skippable
    bool all_skip = true;
    double g0 = 0.0;
    for (int32_t s = 0; s != k; ++s) {
      if (!slots[s].Skippable()) all_skip = false;
      g0 += slots[s].skip;
    }
    if (all_skip && g0 > kNegInf) {
      for (const auto &vw : L.entries[k]) {
        L.init[vw.first] = LogAddExp(L.init[vw.first], g0 + vw.second);
      }
    }
  }
  for (int32_t j = -1; j != n; ++j) {
    bool all_skip = true;
    double g = 0.0;
    for (int32_t s = j + 1; s != n; ++s) {
      if (!slots[s].Skippable()) all_skip = false;
      g += slots[s].skip;
    }
    if (all_skip) {
      for (int32_t p : exits_ext(j)) L.fin[p] = LogAddExp(L.fin[p], g);
    }
  }
  return L;
}

Lattice ConcatLattices(const std::vector<Lattice> &lats,
                       std::vector<int32_t> *offsets) {
  Lattice big;
  offsets->assign(1, 0);
  for (const Lattice &l : lats) {
    int32_t o = offsets->back();
    big.lab.insert(big.lab.end(), l.lab.begin(), l.lab.end());
    big.slot.insert(big.slot.end(), l.slot.begin(), l.slot.end());
    big.alt.insert(big.alt.end(), l.alt.begin(), l.alt.end());
    big.is_tok.insert(big.is_tok.end(), l.is_tok.begin(), l.is_tok.end());
    big.init.insert(big.init.end(), l.init.begin(), l.init.end());
    big.fin.insert(big.fin.end(), l.fin.begin(), l.fin.end());
    for (int32_t x : l.src) big.src.push_back(x + o);
    for (int32_t x : l.dst) big.dst.push_back(x + o);
    big.w.insert(big.w.end(), l.w.begin(), l.w.end());
    offsets->push_back(o + l.NumStates());
  }
  return big;
}

SlotArcs BuildSlotArcs(const std::vector<Slot> &slots, const Lattice &lat) {
  int32_t S = lat.NumStates();
  int32_t kStart = S, kEnd = S + 1;
  int32_t n = static_cast<int32_t>(slots.size());
  auto ex = [&lat](int32_t j) -> const std::vector<int32_t> & {
    return j < 0 ? kLeadingBlank : lat.exits[j];
  };
  // prefix_skip[i]: slots 0..i-1 are all skippable; prefix_sum[i]: their sum
  std::vector<char> prefix_skip(n + 1, 1);
  std::vector<double> prefix_sum(n + 1, 0.0);
  for (int32_t i = 0; i != n; ++i) {
    prefix_skip[i + 1] = prefix_skip[i] && slots[i].Skippable();
    prefix_sum[i + 1] = prefix_sum[i] + slots[i].skip;
  }

  SlotArcs out;
  for (int32_t i = 0; i != n; ++i) {
    double gap = 0.0;
    int32_t j = i - 1;
    while (j >= -1) {
      for (int32_t p : ex(j)) out.in.push_back({i, p, gap});
      if (j < 0 || !slots[j].Skippable()) break;
      gap += slots[j].skip;
      --j;
    }
    if (prefix_skip[i]) out.in.push_back({i, kStart, prefix_sum[i]});

    gap = 0.0;
    for (int32_t k = i + 1; k <= n; ++k) {
      if (k == n) {
        out.out.push_back({i, kEnd, gap});
        break;
      }
      for (const auto &vw : lat.entries[k]) {
        out.out.push_back({i, vw.first, gap + vw.second});
      }
      if (!slots[k].Skippable()) break;
      gap += slots[k].skip;
    }

    std::vector<std::pair<int32_t, double>> lefts;
    gap = 0.0;
    j = i - 1;
    while (j >= -1) {
      lefts.emplace_back(j, gap);
      if (j < 0 || !slots[j].Skippable()) break;
      gap += slots[j].skip;
      --j;
    }
    bool start_ok = prefix_skip[i];
    double g_start = start_ok ? prefix_sum[i] : kNegInf;
    double gap_r = 0.0;
    for (int32_t k = i + 1; k <= n; ++k) {
      if (k == n) {
        for (const auto &jl : lefts) {
          for (int32_t p : ex(jl.first)) {
            out.cross.push_back({i, p, kEnd, jl.second + gap_r});
          }
        }
      } else {
        for (const auto &vw : lat.entries[k]) {
          for (const auto &jl : lefts) {
            for (int32_t p : ex(jl.first)) {
              if (DirectOk(lat.lab[p], lat.lab[vw.first])) {
                out.cross.push_back(
                    {i, p, vw.first, jl.second + gap_r + vw.second});
              }
            }
          }
          if (start_ok) {
            out.cross.push_back(
                {i, kStart, vw.first, g_start + gap_r + vw.second});
          }
        }
        if (!slots[k].Skippable()) break;
        gap_r += slots[k].skip;
      }
    }
  }
  return out;
}

}  // namespace pronunciada
