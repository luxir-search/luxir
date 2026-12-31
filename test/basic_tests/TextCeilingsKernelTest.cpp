// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>

#include "test/LuxirTest.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"
#include "luxir/query/TextCeilingsKernel.h"

namespace luxir::test {
namespace {

using Bits = std::array<uint64_t, 64>;
constexpr size_t OMISSIONS = TypoQuery::MAX_OMISSIONS;

// Every kernel that this CPU can run keeps the same documents, whichever are asked for
// together.
TEST(TextCeilingsKernelTest, everyLevelKeepsTheSame) {
  auto levels = ceilings::supported();
  std::mt19937_64 rng((uint64_t)testing::UnitTest::GetInstance()->random_seed());
  auto below = [&](uint64_t n) { return (size_t)(rng() % n); };
  // Lengths in less than a byte.
  TestIndex index;
  TestField body(index, "body_w");
  body.startIndexing();
  const std::string_view text = "a b c d e f g h";
  for (int32_t doc = 0; doc < 2 * 4096; doc++) body.add(doc, text.substr(0, 1 + 2 * below(8)));
  index.flush();
  index.initReader();
  auto& postings = index.reader->segments()[0].postingsReader();
  const NormsReader packed(postings, *postings.fieldInfo("body_w"));
  ASSERT_TRUE(packed.isPackedByDoc());
  int64_t asked = 0, kept = 0, cut = 0;
  for (int round = 0; round < 600; round++) {
    SCOPED_TRACE(round);
    // Bytes up to a random limit, as the codes of lengths and factors are.
    auto bytes = [&](std::span<uint8_t> to, uint64_t limit) {
      uint64_t n = 1 + below(limit);
      std::ranges::generate(to, [&] { return (uint8_t)below(n); });
    };
    ceilings::State state;
    // A window begins anywhere, and may be short.
    const int32_t start = (int32_t)below(2) * (int32_t)(1 + below(4096));
    const size_t words = below(2) ? 64 : 1 + below(64);
    state.maxDoc = start + 1 + (int32_t)below(64 * words);
    state.places = 1 + below(5);
    state.tie = std::array{0.0f, 0.4f, 1.0f}[below(3)];
    state.close = below(2) != 0;
    state.positionalOmissions = state.places > 2 ? below(std::min(state.places - 2, OMISSIONS) + 1) : 0;
    state.shortLast = below(2) != 0;
    bytes(state.best, 256);
    bytes(state.others, 256);
    state.best[0] = state.others[0] = 0;  // of what has nothing
    std::vector<ceilings::Field> fields(1 + below(3));
    std::vector<std::vector<uint8_t>> columns(fields.size() + 2, std::vector<uint8_t>((size_t)state.maxDoc));
    for (auto& column : columns) bytes(column, 256);
    for (size_t f = 0; f < fields.size(); f++) {
      switch (below(4)) {
        case 0: break;
        case 1: fields[f].packed = &packed; break;
        default: fields[f].flat = columns[f].data();
      }
      fields[f].together = below(2) != 0;
      fields[f].single = below(2) != 0;
      bytes(fields[f].start, 60);
      bytes(fields[f].whole, 60);
    }
    state.fields = fields;

    std::vector<ScoreFloorProvider::Coded> coded(below(3));
    for (size_t i = 0; i < coded.size(); i++) coded[i].byDoc = columns[fields.size() + i].data();
    std::array<ByteTable, 2> deficits;
    for (auto& table : deficits) bytes(table, 140);
    std::array<ByteTable, 1 + OMISSIONS> needs, hopeless;
    for (auto& table : needs) bytes(table, 256);
    for (auto& table : hopeless) bytes(table, 2);
    state.coded = coded;
    state.deficits = deficits;
    state.needs = needs;
    state.hopeless = hopeless;
    state.byReading = below(2) != 0;

    // From next to none up to all of them.
    auto docs = [&] {
      Bits to;
      int fewer = (int)below(5);
      for (auto& word : to) {
        word = fewer == 0 ? ~0ull : rng();
        for (int i = 1; i < fewer; i++) word &= rng();
      }
      return to;
    };
    std::vector<ceilings::Class> classes;
    std::vector<Bits> held;
    held.reserve(2 * state.places * fields.size() * 2);
    for (size_t p = 0; p < state.places; p++) {
      for (size_t f = 0; f < fields.size(); f++) {
        for (size_t n = below(3); n > 0; n--) {
          auto& to = classes.emplace_back();
          to.place = (int32_t)p;
          to.places = 1 + (int32_t)below(state.places - p);
          to.field = (int32_t)f;
          to.literal = below(2) != 0;
          to.wholeLiteral = below(2) != 0;
          to.everyday = below(2) != 0;
          to.bits = held.emplace_back(docs()).data();
          if (below(2) != 0) to.wholeBits = held.emplace_back(docs()).data();
          to.reading = (uint8_t)below(ceilings::READINGS);
          for (auto& table : to.text) bytes(table, 120);
          for (auto& table : to.wholeText) bytes(table, 120);
          for (auto& table : to.unit) bytes(table, 60);
        }
      }
    }
    std::vector<const ceilings::Class*> found;
    for (const auto& c : classes) found.push_back(&c);
    state.found = found;
    state.count = found.size();

    auto window = [words](Bits& bits) { return std::span(bits).first(words); };
    Bits all = docs();
    for (int32_t doc = state.maxDoc; doc < start + 4096; doc++) all[(size_t)(doc - start) / 64] &= ~(1ull << (doc - start) % 64);
    std::array<Bits, OMISSIONS> lacking;
    state.omitted = below(OMISSIONS + 1);
    Bits rest = all;
    for (size_t k = 0; k < state.omitted; k++) {
      lacking[k] = docs();
      for (size_t w = 0; w < rest.size(); w++) rest[w] &= ~(lacking[k][w] &= rest[w]);
      state.lacking[k] = lacking[k].data();
    }

    std::vector<ceilings::Bytes> lengths(2 * fields.size()), units(fields.size());
    std::vector<uint64_t> who(4 * classes.size()), places(2 * state.places * fields.size());
    size_t at = 0;
    for (auto* word : {&state.word, &state.side}) {
      word->lengths = std::span(lengths).subspan(at * fields.size(), fields.size());
      word->here = std::span(who).subspan(2 * at * classes.size(), classes.size());
      word->whole = std::span(who).subspan((2 * at + 1) * classes.size(), classes.size());
      at++;
    }
    state.units = units;
    state.present = std::span(places).first(places.size() / 2);
    state.literal = std::span(places).last(places.size() / 2);
    std::vector<size_t> optional;
    for (size_t i = 0; i < state.literal.size(); i++) if (below(4) == 0) optional.push_back(i);
    state.optional = optional;

    Bits want = all;
    uint64_t wantCut = levels[0].keep(state, window(want), start);
    for (const auto& level : levels) {
      SCOPED_TRACE(level.name);
      Bits got = all;
      ASSERT_EQ(wantCut, level.keep(state, window(got), start));
      ASSERT_EQ(want, got);
      Bits some = docs(), others = all;
      for (size_t w = 0; w < all.size(); w++) others[w] &= ~(some[w] &= all[w]);
      ASSERT_EQ(wantCut, level.keep(state, window(some), start) + level.keep(state, window(others), start));
      for (size_t w = 0; w < all.size(); w++) ASSERT_EQ(want[w], some[w] | others[w]) << w;
    }
    for (size_t w = 0; w < all.size(); w++) {
      ASSERT_EQ(0ull, want[w] & ~all[w]);
      asked += std::popcount(all[w]);
      kept += std::popcount(want[w]);
    }
    cut += (int64_t)wantCut;
  }
  // Neither all nor nothing.
  EXPECT_GT(kept, asked / 20);
  EXPECT_LT(kept, asked * 19 / 20);
  EXPECT_GT(cut, 0);
  EXPECT_LT(cut, asked - kept);
}

} // namespace
} // namespace luxir::test
