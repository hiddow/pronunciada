// pronunciada/csrc/pronunciation-target.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_TARGET_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_TARGET_H_

#include <string>
#include <utility>
#include <vector>

namespace pronunciada {

// The expected sounds of a prompt: the "pronunciada-target" version 1 object
// of pronunciada/core.py (docs/PHONES.md), flattened. It is made off the
// device by a text front-end; the scorer takes it as data.

struct TargetSound {
  std::string ipa;  // one sound, one or more token code points
  // acceptable variants: (ipa, log prior); an empty ipa = may be dropped
  std::vector<std::pair<std::string, double>> alts;
  bool nucleus = false;
  // Korean obstruents: 1 tense (fortis), 0 lax; -1 = not marked
  int32_t tense = -1;
  // Japanese, Italian, German: "long" / "short" when the prompt fixes the
  // length; empty = not fixed
  std::string length;
  int32_t word = 0;
  int32_t syllable = 0;
};

struct TargetSyllable {
  std::string text;
  int32_t word = 0;
  int32_t first_sound = 0;
  int32_t end_sound = 0;        // exclusive
  int32_t stress = -1;          // 1 primary, 2 secondary, 0 none; -1 = unset
  int32_t tone = 0;             // Mandarin surface tone 1-5; 0 = unset
  int32_t tone_lexical = 0;
  std::vector<int32_t> tone_alts;
};

// One other reading of a whole word (a number's other standard readings):
// its syllables and sounds, indices relative to the reading.
struct WordReading {
  std::vector<TargetSyllable> syllables;
  std::vector<TargetSound> sounds;
};

struct TargetWord {
  std::string text;
  int32_t first_syllable = 0;
  int32_t end_syllable = 0;
  int32_t first_sound = 0;
  int32_t end_sound = 0;
  // the reference pronunciation is a guess (a number, an abbreviation, a
  // word read by letter rules): the word needs stronger evidence to be
  // flagged. Optional field "uncertain" of a word in the target.
  bool uncertain = false;
  // German: the word was read by letter rules (not in the lexicon); the
  // front-end notes it as "oov:<word>". Optional field "oov" of a word.
  bool oov = false;
  // offsets of the word in the prompt text, in code points ("char_span")
  int32_t char_start = 0;
  int32_t char_end = 0;
  // other readings of the word ("alternatives"); the scorer re-scores a weak
  // word against them and keeps the best word-level values
  std::vector<WordReading> alternatives;
};

struct Target {
  std::string lang;
  std::string text;
  std::vector<std::string> warnings;
  std::vector<TargetWord> words;
  std::vector<TargetSyllable> syllables;
  std::vector<TargetSound> sounds;
};

// Returns false and fills *error for malformed JSON or a malformed target.
bool ParseTarget(const std::string &json, Target *target, std::string *error);

// The target with word `word` read as `reading` (indices rebuilt).
Target ReplaceWord(const Target &target, int32_t word, const WordReading &reading);

// s with the characters JSON requires escaped (no surrounding quotes)
std::string JsonEscape(const std::string &s);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_TARGET_H_
