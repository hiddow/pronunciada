// pronunciada/csrc/pronunciation-bundle.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-bundle.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace pronunciada {

namespace {

enum Type : uint8_t {
  kText = 0,
  kFloat32 = 1,
  kFloat64 = 2,
  kInt16 = 3,
  kInt32 = 4,
  kInt64 = 5,
  kUint8 = 6,
  kUint32 = 7,
};

const int kItemSize[] = {1, 4, 8, 2, 4, 8, 1, 4};

[[noreturn]] void Fatal(const std::string &name, const char *what) {
  fprintf(stderr, "pronunciada bundle: entry '%s': %s\n", name.c_str(), what);
  abort();
}

template <typename T>
T Load(const uint8_t *p) {
  T v;
  memcpy(&v, p, sizeof(T));
  return v;
}

// Converts the stored array to a vector of Out
template <typename Out>
std::vector<Out> Convert(const uint8_t *p, uint8_t type, size_t n) {
  std::vector<Out> out(n);
  for (size_t i = 0; i != n; ++i) {
    switch (type) {
      case kFloat32:
        out[i] = static_cast<Out>(Load<float>(p + 4 * i));
        break;
      case kFloat64:
        out[i] = static_cast<Out>(Load<double>(p + 8 * i));
        break;
      case kInt16:
        out[i] = static_cast<Out>(Load<int16_t>(p + 2 * i));
        break;
      case kInt32:
        out[i] = static_cast<Out>(Load<int32_t>(p + 4 * i));
        break;
      case kInt64:
        out[i] = static_cast<Out>(Load<int64_t>(p + 8 * i));
        break;
      case kUint8:
        out[i] = static_cast<Out>(p[i]);
        break;
      case kUint32:
        out[i] = static_cast<Out>(Load<uint32_t>(p + 4 * i));
        break;
      default:
        break;
    }
  }
  return out;
}

}  // namespace

std::unique_ptr<Bundle> Bundle::FromFile(const std::string &path,
                                         std::string *error) {
  std::ifstream is(path, std::ios::binary | std::ios::ate);
  if (!is) {
    if (error) *error = "cannot open " + path;
    return nullptr;
  }
  std::streamsize n = is.tellg();
  is.seekg(0);
  auto b = std::unique_ptr<Bundle>(new Bundle);
  b->data_.resize(static_cast<size_t>(n));
  is.read(reinterpret_cast<char *>(b->data_.data()), n);
  if (!is || !b->Parse(error)) return nullptr;
  return b;
}

std::unique_ptr<Bundle> Bundle::FromBuffer(const void *data, size_t n,
                                           std::string *error) {
  auto b = std::unique_ptr<Bundle>(new Bundle);
  const uint8_t *p = static_cast<const uint8_t *>(data);
  b->data_.assign(p, p + n);
  if (!b->Parse(error)) return nullptr;
  return b;
}

bool Bundle::Parse(std::string *error) {
  auto fail = [error](const char *m) {
    if (error) *error = m;
    return false;
  };
  const uint8_t *p = data_.data();
  size_t n = data_.size();
  if (n < 16 || memcmp(p, "PRNCBNDL", 8) != 0) {
    return fail("not a pronunciada bundle");
  }
  if (Load<uint32_t>(p + 8) != 1) return fail("unsupported bundle version");
  uint32_t count = Load<uint32_t>(p + 12);
  size_t i = 16;
  for (uint32_t k = 0; k != count; ++k) {
    if (i + 2 > n) return fail("truncated bundle");
    uint16_t len = Load<uint16_t>(p + i);
    i += 2;
    if (i + len + 2 > n) return fail("truncated bundle");
    std::string name(reinterpret_cast<const char *>(p + i), len);
    i += len;
    Entry e;
    e.type = p[i];
    uint8_t ndim = p[i + 1];
    i += 2;
    if (e.type > kUint32 || i + 4u * ndim + 16 > n) {
      return fail("malformed bundle entry");
    }
    for (uint8_t d = 0; d != ndim; ++d) {
      e.dims.push_back(static_cast<int32_t>(Load<uint32_t>(p + i)));
      i += 4;
    }
    e.offset = Load<uint64_t>(p + i);
    e.nbytes = Load<uint64_t>(p + i + 8);
    i += 16;
    if (e.offset > n || e.nbytes > n - e.offset) {
      return fail("bundle entry outside the file");
    }
    entries_[name] = std::move(e);
  }
  return true;
}

bool Bundle::Has(const std::string &name) const {
  return entries_.count(name) != 0;
}

const Bundle::Entry &Bundle::Get(const std::string &name) const {
  auto it = entries_.find(name);
  if (it == entries_.end()) Fatal(name, "missing");
  return it->second;
}

std::string Bundle::Text(const std::string &name) const {
  const Entry &e = Get(name);
  if (e.type != kText) Fatal(name, "is not text");
  return std::string(reinterpret_cast<const char *>(data_.data() + e.offset),
                     e.nbytes);
}

std::vector<std::string> Bundle::Lines(const std::string &name) const {
  std::string s = Text(name);
  if (s.empty()) return {};
  return SplitString(s, '\n');
}

std::vector<double> Bundle::Doubles(const std::string &name) const {
  const Entry &e = Get(name);
  if (e.type == kText) Fatal(name, "is text, not numbers");
  return Convert<double>(data_.data() + e.offset, e.type,
                         e.nbytes / kItemSize[e.type]);
}

std::vector<float> Bundle::Floats(const std::string &name) const {
  const Entry &e = Get(name);
  if (e.type == kText) Fatal(name, "is text, not numbers");
  return Convert<float>(data_.data() + e.offset, e.type,
                        e.nbytes / kItemSize[e.type]);
}

std::vector<int32_t> Bundle::Ints(const std::string &name) const {
  const Entry &e = Get(name);
  if (e.type == kText || e.type == kFloat32 || e.type == kFloat64) {
    Fatal(name, "is not an integer array");
  }
  return Convert<int32_t>(data_.data() + e.offset, e.type,
                          e.nbytes / kItemSize[e.type]);
}

std::vector<uint32_t> Bundle::U32(const std::string &name) const {
  const Entry &e = Get(name);
  if (e.type != kUint32) Fatal(name, "is not uint32");
  return Convert<uint32_t>(data_.data() + e.offset, e.type, e.nbytes / 4);
}

std::vector<int32_t> Bundle::Shape(const std::string &name) const {
  return Get(name).dims;
}

double Bundle::Scalar(const std::string &name) const {
  auto v = Doubles(name);
  if (v.size() != 1) Fatal(name, "is not a scalar");
  return v[0];
}

const uint8_t *Bundle::Bytes(const std::string &name, size_t *n) const {
  const Entry &e = Get(name);
  *n = e.nbytes;
  return data_.data() + e.offset;
}

std::vector<std::string> SplitUtf8(const std::string &s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : 4;
    if (i + len > s.size()) len = s.size() - i;
    out.push_back(s.substr(i, len));
    i += len;
  }
  return out;
}

std::vector<std::string> SplitString(const std::string &s, char sep) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t pos = s.find(sep, start);
    if (pos == std::string::npos) {
      out.push_back(s.substr(start));
      break;
    }
    out.push_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

}  // namespace pronunciada
