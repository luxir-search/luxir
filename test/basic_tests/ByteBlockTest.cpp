// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>

#include "test/LuxirTest.h"
#include "luxir/util/ByteBlock.h"
#include "luxir/util/screaming.h"

namespace luxir::test {
namespace {

template <class Block>
std::array<uint8_t, 64> bytesOf(const Block& block) {
  static_assert(sizeof(Block) == 64);
  return std::bit_cast<std::array<uint8_t, 64>>(block);
}

// Each block that this CPU has does what the plain loops do.
TEST(ByteBlockTest, likeThePlainLoops) {
  std::mt19937_64 rng(17);
  ByteTable table;
  std::array<uint8_t, 65> a, b;  // not aligned
  for (int round = 0; round < 2000; round++) {
    // Also few different values, which makes equal bytes, zeros and sums above 255.
    uint64_t kinds = rng() % 3;
    auto byte = [&] { return (uint8_t)(kinds == 0 ? rng() : kinds == 1 ? rng() % 3 : 253 + rng() % 3); };
    for (auto* bytes : {&a, &b}) std::ranges::generate(*bytes, byte);
    std::ranges::generate(table, [&] { return (uint8_t)rng(); });
    uint64_t mask = round % 5 == 0 ? ~0ull : round % 5 == 1 ? 0 : rng() & rng();
    auto run = [&]<class Block>() {
      auto x = Block::load(a.data() + 1), y = Block::load(b.data() + 1);
      return std::tuple(bytesOf(x), bytesOf(Block::fill(a[0])), bytesOf(Block::look(table, x, mask)),
                        bytesOf(most(x, y)), bytesOf(add(x, y)), atLeast(x, y));
    };
    auto plain = run.template operator()<PortableByteBlock>();
    ASSERT_EQ(plain, run.template operator()<ByteBlock>()) << round;
#if defined(__AVX2__)
    ASSERT_EQ(plain, run.template operator()<Avx2ByteBlock>()) << round;
#endif
  }
}

// Bytes and bits that a mask has are moved side by side, and bits back again.
TEST(ByteBlockTest, sideBySide) {
  std::mt19937_64 rng(18);
  for (int round = 0; round < 2000; round++) {
    uint64_t mask = rng();
    for (int fewer = round % 6; fewer-- > 0;) mask &= rng();
    if (round % 50 == 0) mask = round % 100 == 0 ? ~0ull : 0;
    std::array<uint8_t, 65> from;
    std::ranges::generate(from, [&] { return (uint8_t)rng(); });
    std::array<uint8_t, 64> to;
    gatherBytes(from.data() + 1, mask, to.data());
    uint64_t bits = rng(), low = screaming::BitSet::extractBits(bits, mask), want = 0;
    int at = 0;
    for (int i = 0; i < 64; i++) {
      if (!(mask >> i & 1)) continue;
      ASSERT_EQ(from[(size_t)i + 1], to[(size_t)at]) << round;
      want |= (bits >> i & 1) << at++;
    }
    ASSERT_EQ(want, low) << round;
    ASSERT_EQ(bits & mask, screaming::BitSet::depositBits(low, mask)) << round;
  }
}

} // namespace
} // namespace luxir::test
