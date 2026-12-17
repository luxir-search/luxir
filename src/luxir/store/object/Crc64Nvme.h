// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace luxir {

class Crc64Nvme {
  static constexpr auto table = [] {
    std::array<uint64_t, 256> values = {};
    for (uint64_t i = 0; i < values.size(); ++i) {
      uint64_t bits = i;
      for (int bit = 0; bit < 8; ++bit) {
        bits = (bits >> 1) ^ ((bits & 1) ? 0x9a6c9329ac4bc9b5ULL : 0);
      }
      values[i] = bits;
    }
    return values;
  }();
  uint64_t crc = UINT64_MAX; // CRC-64/NVME uses reflected bits and complements both ends.
public:
  void update(std::span<const std::byte> bytes) noexcept {
    for (auto byte : bytes) crc = (crc >> 8) ^ table[(uint8_t)(crc ^ (uint8_t)byte)];
  }
  uint64_t value() const noexcept { return ~crc; }
  static uint64_t digest(std::span<const std::byte> bytes) noexcept {
    Crc64Nvme crc;
    crc.update(bytes);
    return crc.value();
  }
};

} // namespace luxir
