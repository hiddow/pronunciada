// pronunciada/csrc/wave-reader.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/wave-reader.h"

#include <cstdint>
#include <cstring>
#include <fstream>

namespace pronunciada {

namespace {

template <typename T>
T Load(const uint8_t *p) {
  T v;
  memcpy(&v, p, sizeof(T));
  return v;
}

}  // namespace

bool ReadWave(const std::string &path, std::vector<float> *samples,
              int32_t *sample_rate, std::string *error) {
  auto fail = [error](const std::string &m) {
    if (error) *error = m;
    return false;
  };
  std::ifstream is(path, std::ios::binary | std::ios::ate);
  if (!is) return fail("cannot open " + path);
  std::streamsize size = is.tellg();
  is.seekg(0);
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  is.read(reinterpret_cast<char *>(buf.data()), size);
  const uint8_t *p = buf.data();
  size_t n = buf.size();
  if (n < 12 || memcmp(p, "RIFF", 4) != 0 || memcmp(p + 8, "WAVE", 4) != 0) {
    return fail(path + " is not a WAVE file");
  }
  uint16_t format = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  const uint8_t *data = nullptr;
  size_t data_len = 0;
  size_t i = 12;
  while (i + 8 <= n) {
    uint32_t len = Load<uint32_t>(p + i + 4);
    const uint8_t *body = p + i + 8;
    size_t avail = n - (i + 8);
    if (memcmp(p + i, "fmt ", 4) == 0 && len >= 16 && avail >= 16) {
      format = Load<uint16_t>(body);
      channels = Load<uint16_t>(body + 2);
      rate = Load<uint32_t>(body + 4);
      bits = Load<uint16_t>(body + 14);
      // WAVE_FORMAT_EXTENSIBLE: the real format is the first two bytes of
      // the sub-format
      if (format == 0xFFFE && len >= 26 && avail >= 26) {
        format = Load<uint16_t>(body + 24);
      }
    } else if (memcmp(p + i, "data", 4) == 0) {
      data = body;
      data_len = len > avail ? avail : len;
      break;
    }
    i += 8 + len + (len & 1);
  }
  if (!data || channels == 0) return fail(path + ": no fmt or data chunk");
  bool pcm16 = format == 1 && bits == 16;
  bool f32 = format == 3 && bits == 32;
  if (!pcm16 && !f32) {
    return fail(path + ": only 16-bit PCM and 32-bit float WAVE are supported");
  }
  size_t width = bits / 8;
  size_t frames = data_len / (width * channels);
  samples->resize(frames);
  for (size_t t = 0; t != frames; ++t) {
    double acc = 0.0;
    for (uint16_t c = 0; c != channels; ++c) {
      const uint8_t *q = data + (t * channels + c) * width;
      acc += pcm16 ? Load<int16_t>(q) / 32768.0 : Load<float>(q);
    }
    (*samples)[t] = static_cast<float>(channels == 1 ? acc : acc / channels);
  }
  *sample_rate = static_cast<int32_t>(rate);
  return true;
}

}  // namespace pronunciada
