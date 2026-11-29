// pronunciada/csrc/wave-reader.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_WAVE_READER_H_
#define PRONUNCIADA_CSRC_WAVE_READER_H_

#include <string>
#include <vector>

namespace pronunciada {

// Reads a RIFF WAVE file: 16-bit PCM or 32-bit float, any channel count
// (channels are averaged). Samples are returned in [-1, 1].
// Returns false and fills *error on failure.
bool ReadWave(const std::string &path, std::vector<float> *samples,
              int32_t *sample_rate, std::string *error);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_WAVE_READER_H_
