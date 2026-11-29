// pronunciada/csrc/pronunciation-bundle.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_BUNDLE_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_BUNDLE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace pronunciada {

// One language's scoring data: a flat file of named, typed arrays written by
// scripts/export_cpp_bundle.py (layout in that file and in docs/CPP_PORT.md).
// Entries the reader does not know are ignored, so a newer bundle works with
// an older library for the parts the library has.
class Bundle {
 public:
  // Returns nullptr and fills *error when the file is missing or malformed.
  static std::unique_ptr<Bundle> FromFile(const std::string &path,
                                          std::string *error);

  // The buffer is copied.
  static std::unique_ptr<Bundle> FromBuffer(const void *data, size_t n,
                                            std::string *error);

  bool Has(const std::string &name) const;

  // The accessors below abort with a message naming the entry when it is
  // missing or has the wrong type: a bundle is built by our own script, so a
  // mismatch is a packaging error, not user input.
  std::string Text(const std::string &name) const;
  std::vector<std::string> Lines(const std::string &name) const;
  std::vector<double> Doubles(const std::string &name) const;
  std::vector<float> Floats(const std::string &name) const;
  std::vector<int32_t> Ints(const std::string &name) const;
  std::vector<uint32_t> U32(const std::string &name) const;
  std::vector<int32_t> Shape(const std::string &name) const;
  double Scalar(const std::string &name) const;

  // Raw bytes of an entry (an embedded ONNX file, for example).
  const uint8_t *Bytes(const std::string &name, size_t *n) const;

 private:
  struct Entry {
    uint8_t type = 0;
    std::vector<int32_t> dims;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
  };

  bool Parse(std::string *error);
  const Entry &Get(const std::string &name) const;

  std::vector<uint8_t> data_;
  std::unordered_map<std::string, Entry> entries_;
};

// Splits UTF-8 text into code points (each returned as its UTF-8 bytes).
std::vector<std::string> SplitUtf8(const std::string &s);

std::vector<std::string> SplitString(const std::string &s, char sep);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_BUNDLE_H_
