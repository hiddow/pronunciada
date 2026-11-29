// pronunciada/csrc/pronunciation-target.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-target.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>

namespace pronunciada {

namespace {

// A small JSON reader: enough for the target (objects, arrays, strings with
// escapes, numbers, true / false / null). No dependency.
struct Json {
  enum Kind { kNull, kBool, kNumber, kString, kArray, kObject } kind = kNull;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;

  const Json *Find(const char *key) const {
    for (const auto &kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string &s) : s_(s) {}

  bool Parse(Json *out, std::string *error) {
    if (!Value(out, 0)) {
      if (error) *error = "invalid JSON near byte " + std::to_string(i_);
      return false;
    }
    Space();
    if (i_ != s_.size()) {
      if (error) *error = "unexpected text after the JSON value";
      return false;
    }
    return true;
  }

 private:
  void Space() {
    while (i_ < s_.size() && strchr(" \t\r\n", s_[i_])) ++i_;
  }

  bool Literal(const char *w) {
    size_t n = strlen(w);
    if (s_.compare(i_, n, w) != 0) return false;
    i_ += n;
    return true;
  }

  static void AppendUtf8(uint32_t c, std::string *out) {
    if (c < 0x80) {
      out->push_back(static_cast<char>(c));
    } else if (c < 0x800) {
      out->push_back(static_cast<char>(0xC0 | (c >> 6)));
      out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
      out->push_back(static_cast<char>(0xE0 | (c >> 12)));
      out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
      out->push_back(static_cast<char>(0xF0 | (c >> 18)));
      out->push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
  }

  bool Hex4(uint32_t *v) {
    if (i_ + 4 > s_.size()) return false;
    *v = 0;
    for (int k = 0; k != 4; ++k) {
      char c = s_[i_++];
      *v <<= 4;
      if (c >= '0' && c <= '9') {
        *v |= c - '0';
      } else if (c >= 'a' && c <= 'f') {
        *v |= c - 'a' + 10;
      } else if (c >= 'A' && c <= 'F') {
        *v |= c - 'A' + 10;
      } else {
        return false;
      }
    }
    return true;
  }

  bool String(std::string *out) {
    if (i_ >= s_.size() || s_[i_] != '"') return false;
    ++i_;
    out->clear();
    while (i_ < s_.size()) {
      char c = s_[i_++];
      if (c == '"') return true;
      if (c != '\\') {
        out->push_back(c);
        continue;
      }
      if (i_ >= s_.size()) return false;
      char e = s_[i_++];
      switch (e) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          uint32_t v = 0;
          if (!Hex4(&v)) return false;
          if (v >= 0xD800 && v < 0xDC00 && s_.compare(i_, 2, "\\u") == 0) {
            i_ += 2;
            uint32_t lo = 0;
            if (!Hex4(&lo)) return false;
            v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
          }
          AppendUtf8(v, out);
          break;
        }
        default:
          return false;
      }
    }
    return false;
  }

  bool Value(Json *out, int depth) {
    if (depth > 64) return false;
    Space();
    if (i_ >= s_.size()) return false;
    char c = s_[i_];
    if (c == '{') {
      ++i_;
      out->kind = Json::kObject;
      Space();
      if (i_ < s_.size() && s_[i_] == '}') {
        ++i_;
        return true;
      }
      while (true) {
        Space();
        std::string key;
        if (!String(&key)) return false;
        Space();
        if (i_ >= s_.size() || s_[i_++] != ':') return false;
        Json v;
        if (!Value(&v, depth + 1)) return false;
        out->obj.emplace_back(std::move(key), std::move(v));
        Space();
        if (i_ >= s_.size()) return false;
        if (s_[i_] == ',') {
          ++i_;
          continue;
        }
        if (s_[i_] == '}') {
          ++i_;
          return true;
        }
        return false;
      }
    }
    if (c == '[') {
      ++i_;
      out->kind = Json::kArray;
      Space();
      if (i_ < s_.size() && s_[i_] == ']') {
        ++i_;
        return true;
      }
      while (true) {
        Json v;
        if (!Value(&v, depth + 1)) return false;
        out->arr.push_back(std::move(v));
        Space();
        if (i_ >= s_.size()) return false;
        if (s_[i_] == ',') {
          ++i_;
          continue;
        }
        if (s_[i_] == ']') {
          ++i_;
          return true;
        }
        return false;
      }
    }
    if (c == '"') {
      out->kind = Json::kString;
      return String(&out->str);
    }
    if (Literal("true")) {
      out->kind = Json::kBool;
      out->b = true;
      return true;
    }
    if (Literal("false")) {
      out->kind = Json::kBool;
      return true;
    }
    if (Literal("null")) return true;
    // Python's json writes these for non-finite floats
    if (Literal("-Infinity")) {
      out->kind = Json::kNumber;
      out->num = -1.0 / 0.0;
      return true;
    }
    if (Literal("Infinity")) {
      out->kind = Json::kNumber;
      out->num = 1.0 / 0.0;
      return true;
    }
    const char *start = s_.c_str() + i_;
    char *end = nullptr;
    double v = strtod(start, &end);
    if (end == start) return false;
    i_ += static_cast<size_t>(end - start);
    out->kind = Json::kNumber;
    out->num = v;
    return true;
  }

  const std::string &s_;
  size_t i_ = 0;
};

std::string Str(const Json *j) {
  return (j && j->kind == Json::kString) ? j->str : std::string();
}

// null / absent -> fallback
int32_t OptInt(const Json *j, int32_t fallback) {
  return (j && j->kind == Json::kNumber) ? static_cast<int32_t>(j->num)
                                         : fallback;
}

bool ParseSyllables(const Json &syls, int32_t wi, std::vector<TargetSyllable> *syllables,
                    std::vector<TargetSound> *sounds, std::string *error) {
  auto fail = [error](const std::string &m) {
    if (error) *error = m;
    return false;
  };
    for (const Json &sy : syls.arr) {
      const Json *phones = sy.kind == Json::kObject ? sy.Find("phones") : nullptr;
      if (!phones || phones->kind != Json::kArray) {
        return fail("a syllable has no 'phones' list");
      }
      TargetSyllable syl;
      syl.text = Str(sy.Find("text"));
      syl.word = wi;
      syl.stress = OptInt(sy.Find("stress"), -1);
      syl.tone = OptInt(sy.Find("tone"), 0);
      syl.tone_lexical = OptInt(sy.Find("tone_lexical"), 0);
      if (const Json *ta = sy.Find("tone_alts")) {
        for (const Json &x : ta->arr) syl.tone_alts.push_back(OptInt(&x, 0));
      }
      syl.first_sound = static_cast<int32_t>((*sounds).size());
      int32_t si = static_cast<int32_t>((*syllables).size());
      for (const Json &ph : phones->arr) {
        TargetSound s;
        s.ipa = Str(ph.kind == Json::kObject ? ph.Find("ipa") : nullptr);
        if (s.ipa.empty()) return fail("a sound has no 'ipa'");
        const Json *nuc = ph.Find("nucleus");
        s.nucleus = nuc && nuc->kind == Json::kBool && nuc->b;
        const Json *tense = ph.Find("tense");
        if (tense && tense->kind == Json::kBool) s.tense = tense->b ? 1 : 0;
        s.length = Str(ph.Find("length"));
        s.word = wi;
        s.syllable = si;
        if (const Json *alts = ph.Find("alts")) {
          for (const Json &a : alts->arr) {
            if (a.kind != Json::kArray || a.arr.size() != 2 ||
                a.arr[0].kind != Json::kString ||
                a.arr[1].kind != Json::kNumber) {
              return fail("an 'alts' entry must be [ipa, log prior]");
            }
            s.alts.emplace_back(a.arr[0].str, a.arr[1].num);
          }
        }
        (*sounds).push_back(std::move(s));
      }
      syl.end_sound = static_cast<int32_t>((*sounds).size());
      (*syllables).push_back(std::move(syl));
    }
  return true;
}

}  // namespace

bool ParseTarget(const std::string &json, Target *t, std::string *error) {
  auto fail = [error](const std::string &m) {
    if (error) *error = m;
    return false;
  };
  Json root;
  if (!JsonParser(json).Parse(&root, error)) return false;
  const Json *words = root.kind == Json::kObject ? root.Find("words") : nullptr;
  if (!words || words->kind != Json::kArray) {
    return fail("target must be an object with a 'words' list");
  }
  const Json *fmt = root.Find("format");
  const Json *ver = root.Find("version");
  if ((fmt && Str(fmt) != "pronunciada-target") || OptInt(ver, 1) != 1) {
    return fail("unsupported target format or version");
  }
  if (words->arr.empty()) return fail("target has no words");
  *t = Target();
  t->lang = Str(root.Find("lang"));
  t->text = Str(root.Find("text"));
  if (const Json *w = root.Find("warnings")) {
    for (const Json &x : w->arr) t->warnings.push_back(Str(&x));
  }
  for (const Json &w : words->arr) {
    const Json *syls = w.kind == Json::kObject ? w.Find("syllables") : nullptr;
    if (!syls || syls->kind != Json::kArray || syls->arr.empty()) {
      return fail("a word has no syllables");
    }
    TargetWord word;
    word.text = Str(w.Find("text"));
    const Json *unc = w.Find("uncertain");
    word.uncertain = unc && unc->kind == Json::kBool && unc->b;
    if (const Json *cs = w.Find("char_span")) {
      if (cs->kind == Json::kArray && cs->arr.size() == 2) {
        word.char_start = OptInt(&cs->arr[0], 0);
        word.char_end = OptInt(&cs->arr[1], 0);
      }
    }
    const Json *oov = w.Find("oov");
    word.oov = oov && oov->kind == Json::kBool && oov->b;
    word.first_syllable = static_cast<int32_t>(t->syllables.size());
    word.first_sound = static_cast<int32_t>(t->sounds.size());
    int32_t wi = static_cast<int32_t>(t->words.size());
    if (!ParseSyllables(*syls, wi, &t->syllables, &t->sounds, error)) return false;
    if (const Json *alts = w.Find("alternatives")) {
      for (const Json &reading : alts->arr) {
        WordReading rd;
        if (reading.kind != Json::kArray || reading.arr.empty() ||
            !ParseSyllables(reading, 0, &rd.syllables, &rd.sounds, error)) {
          return fail("a word's alternative reading is malformed");
        }
        word.alternatives.push_back(std::move(rd));
      }
    }
    word.end_syllable = static_cast<int32_t>(t->syllables.size());
    word.end_sound = static_cast<int32_t>(t->sounds.size());
    if (word.end_sound == word.first_sound) return fail("a word has no sounds");
    t->words.push_back(std::move(word));
  }
  return true;
}

Target ReplaceWord(const Target &t, int32_t wi, const WordReading &rd) {
  Target out;
  out.lang = t.lang;
  out.text = t.text;
  out.warnings = t.warnings;
  for (int32_t k = 0; k != static_cast<int32_t>(t.words.size()); ++k) {
    TargetWord w = t.words[k];
    std::vector<TargetSyllable> syls;
    std::vector<TargetSound> snds;
    if (k == wi) {
      syls = rd.syllables;
      snds = rd.sounds;
    } else {
      for (int32_t si = w.first_syllable; si != w.end_syllable; ++si) {
        TargetSyllable sy = t.syllables[si];
        sy.first_sound -= w.first_sound;
        sy.end_sound -= w.first_sound;
        syls.push_back(sy);
      }
      for (int32_t i = w.first_sound; i != w.end_sound; ++i) {
        TargetSound p = t.sounds[i];
        p.syllable -= w.first_syllable;
        snds.push_back(p);
      }
    }
    int32_t s0 = out.syllables.size(), p0 = out.sounds.size();
    for (TargetSyllable sy : syls) {
      sy.word = k;
      sy.first_sound += p0;
      sy.end_sound += p0;
      out.syllables.push_back(sy);
    }
    for (TargetSound p : snds) {
      p.word = k;
      p.syllable += s0;
      out.sounds.push_back(p);
    }
    w.first_syllable = s0;
    w.end_syllable = out.syllables.size();
    w.first_sound = p0;
    w.end_sound = out.sounds.size();
    out.words.push_back(w);
  }
  return out;
}

std::string JsonEscape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

}  // namespace pronunciada
