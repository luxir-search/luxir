// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>

#include "test/LuxirTest.h"
#include "luxir/util/ByteBlock.h"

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

} // namespace
} // namespace luxir::test
