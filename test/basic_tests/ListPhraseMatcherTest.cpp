// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <random>

#include <gtest/gtest.h>

#include "luxir/query/ListPhraseMatcher.h"
#include "luxir/query/PhrasePrefixQuery.h"
#include "test/TestIndex.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr std::array<std::string_view, 3> alphabet = {"a", "b", "c"};

struct Frequency {
  int32_t count = 0;
  float weight = 0;
};

template<class Docs = DocsPosEnum, class Pos = PosEnum>
std::vector<Frequency> readFrequencies(Query::Scorer* scorer, size_t docCount, int32_t slop) {
  using Exact = PhraseQuery::PhraseScorer<PhraseQuery::ExactMatcher, Docs, Pos>;
  using Sloppy = PhraseQuery::PhraseScorer<PhraseQuery::SloppyMatcher, Docs, Pos>;
  std::vector<Frequency> frequencies(docCount);
  if (!scorer) return frequencies;
  for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
    auto& freq = frequencies[(size_t)doc];
    if (slop > 0) {
      auto& sloppy = dynamic_cast<Sloppy&>(*scorer);
      freq.count = sloppy.countPositionMatchesForTests();
      freq.weight = sloppy.phraseFreqForTests();
    } else {
      auto& exact = dynamic_cast<Exact&>(*scorer);
      freq.count = exact.numMatches();
      freq.weight = exact.phraseFreqForTests();
    }
  }
  return frequencies;
}

std::vector<std::vector<int32_t>> bruteExact(std::span<const uint8_t> doc,
                                             std::span<const uint8_t> slots,
                                             std::span<const int32_t> offsets) {
  std::vector<std::vector<int32_t>> matches;
  for (int32_t base = 0; base + offsets.back() < (int32_t)doc.size(); base++) {
    size_t slot = 0;
    while (slot < slots.size() && (doc[(size_t)(base + offsets[slot])] & slots[slot])) slot++;
    if (slot == slots.size()) {
      std::vector<int32_t> positions;
      for (int32_t offset : offsets) positions.push_back(base + offset);
      matches.push_back(std::move(positions));
    }
  }
  return matches;
}

} // namespace

class ListPhraseMatcherTest : public LuxirTest {};

TEST_F(ListPhraseMatcherTest, randomMatchesAgainstPostingsAndBruteForce) {
  std::mt19937 rng(121);
  TestIndex index;
  TestField field(index, "body_w");
  field.startIndexing();
  auto& postings = *field.inverter->indexHandlers.at(field.name);
  std::vector<std::vector<uint8_t>> documents(40);
  for (size_t doc = 0; doc < documents.size(); doc++) {
    auto& tokens = documents[doc];
    tokens.resize(5 + rng() % 12);
    std::vector<std::string_view> terms;
    std::vector<int32_t> positions;
    for (size_t pos = 0; pos < tokens.size(); pos++) {
      if (pos != 0 && rng() % 4 == 0) continue;
      tokens[pos] = (uint8_t)(1 + rng() % 7);
      for (size_t t = 0; t < alphabet.size(); t++) {
        if ((tokens[pos] & (1 << t)) == 0) continue;
        terms.push_back(alphabet[t]);
        positions.push_back((int32_t)pos);
      }
    }
    field.inverter->setDoc((int32_t)doc);
    postings.indexTokens(*field.inverter, terms, positions);
  }
  index.flush();
  index.initReader();

  for (int32_t trial = 0; trial < 70; trial++) {
    SCOPED_TRACE(trial);
    const int32_t slop = trial % 7;
    bool multi = trial % 2 == 0;
    size_t slotCount = 2 + rng() % 4;
    std::vector<uint8_t> masks;
    std::vector<std::string_view> terms;
    std::vector<std::vector<std::string_view>> alternatives(slotCount);
    std::vector<std::span<const std::string_view>> slots;
    std::vector<int32_t> offsets;
    for (auto& alternativesForSlot : alternatives) {
      uint8_t mask = multi ? (uint8_t)(1 + rng() % 7) : (uint8_t)(1 << (rng() % alphabet.size()));
      if (slop > 0 && trial % 4 == 1) mask = 1;  // Repeated singleton slots in a sloppy walk.
      masks.push_back(mask);
      for (size_t t = 0; t < alphabet.size(); t++) {
        if (mask & (1 << t)) alternativesForSlot.push_back(alphabet[t]);
      }
      slots.emplace_back(alternativesForSlot);
      terms.push_back(alternativesForSlot.front());
      offsets.push_back(offsets.empty() ? 0 : offsets.back() + (int32_t)(rng() % 4));
    }

    PhrasePositionLists lists;
    ListPhraseMatcher matcher(lists, slots, offsets, slop);
    auto scope = index.pool.rewindScopeGuard();
    Query::Context context(index.pool, *index.reader);
    PhraseQuery query = multi ? PhraseQuery(index.pool, field.name, slots, offsets, slop)
                              : PhraseQuery(field.name, terms, offsets, slop);
    auto* weight = query.createPositionalWeight(context, Query::NEED_SCORES);
    auto* scorer = weight->createWordScorer(index.pool, context.topReader.segments()[0]);
    auto frequencies = multi ? readFrequencies<UnionDocsPosEnum, UnionPosEnum>(scorer, documents.size(), slop)
                             : readFrequencies(scorer, documents.size(), slop);

    for (size_t doc = 0; doc < documents.size(); doc++) {
      SCOPED_TRACE(doc);
      const auto& tokens = documents[doc];
      lists.clear();
      for (size_t t = 0; t < alphabet.size(); t++) {
        if (auto* list = lists.find(alphabet[t])) {
          for (size_t pos = 0; pos < tokens.size(); pos++) {
            if (tokens[pos] & (1 << t)) list->push_back((int32_t)pos);
          }
        }
      }

      int32_t count = 0;
      float freq = 0;
      std::vector<std::vector<int32_t>> exact;
      std::vector<int32_t> previous(slotCount, -1);
      matcher.forEachMatch([&](std::span<const int32_t> positions, int32_t length) {
        ASSERT_EQ(slotCount, positions.size());
        int32_t lo = positions[0] - offsets[0];
        int32_t hi = lo;
        for (size_t slot = 0; slot < slotCount; slot++) {
          int32_t pos = positions[slot];
          ASSERT_GE(pos, 0);
          ASSERT_LT((size_t)pos, tokens.size());
          EXPECT_GE(pos, previous[slot]) << "slot " << slot;
          previous[slot] = pos;
          EXPECT_NE(0, tokens[(size_t)pos] & masks[slot]);
          if (slop > 0) {
            for (size_t other = 0; other < slot; other++) {
              if (masks[slot] & masks[other]) {
                EXPECT_NE(pos, positions[other]);
              }
            }
          }
          lo = std::min(lo, pos - offsets[slot]);
          hi = std::max(hi, pos - offsets[slot]);
        }
        EXPECT_EQ(hi - lo, length);
        EXPECT_LE(length, slop);
        count++;
        freq += 1.0f / (float)(1 + length);
        if (slop == 0) exact.emplace_back(positions.begin(), positions.end());
      });
      if (slop == 0) {
        EXPECT_EQ(bruteExact(tokens, masks, offsets), exact);
      }
      EXPECT_EQ(count > 0, matcher.matches());
      EXPECT_EQ(frequencies[doc].count, count);
      EXPECT_FLOAT_EQ(frequencies[doc].weight, freq);
    }
  }
}

TEST_F(ListPhraseMatcherTest, stackedExactSlotsAndSingleSlotShareLists) {
  TestIndex index;
  TestField field(index, "body_w");
  field.startIndexing();
  field.add(0, "a");
  field.add(1, "ab");
  index.flush();
  index.initReader();

  std::string_view leading[] = {"a"};
  std::string_view expansions[] = {"ab", "a"};  // Ordinals 1 then 0, after the leading slot.
  std::span<const std::string_view> slots[] = {leading, expansions};
  int32_t offsets[] = {0, 0};
  PhrasePositionLists lists;
  ListPhraseMatcher stacked(lists, slots, offsets, 0);
  ListPhraseMatcher single(lists, std::span(slots).last(1), std::span(offsets).last(1), 6);
  ListPhraseMatcher sloppy(lists, slots, offsets, 1);
  lists.find("a")->push_back(0);
  EXPECT_EQ(nullptr, lists.find("absent"));
  EXPECT_TRUE(stacked.takesTerm(0, lists.find("a")));
  EXPECT_FALSE(stacked.takesTerm(0, lists.find("ab")));
  EXPECT_TRUE(stacked.takesTerm(1, lists.find("a")));
  EXPECT_TRUE(stacked.takesTerm(1, lists.find("ab")));

  std::vector<std::vector<int32_t>> matches;
  stacked.forEachMatch([&](std::span<const int32_t> positions, int32_t length) {
    EXPECT_EQ(0, length);
    matches.emplace_back(positions.begin(), positions.end());
  });
  EXPECT_EQ((std::vector<std::vector<int32_t>>{{0, 0}}), matches);

  Query::Context context(index.pool, *index.reader);
  PhrasePrefixQuery query(field.name, leading, offsets, "a", 0, 50);
  auto* weight = query.createWeight(context, Query::NEED_SCORES);
  auto* scorer = weight->createScorer(index.pool, context.topReader.segments()[0]);
  auto frequencies = readFrequencies<UnionDocsPosEnum, UnionPosEnum>(scorer, 2, 0);
  EXPECT_EQ((int32_t)matches.size(), frequencies[0].count);
  EXPECT_EQ(0, frequencies[1].count);

  lists.find("ab")->assign({0, 3});
  std::vector<int32_t> singleMatches;
  single.forEachMatch([&](std::span<const int32_t> positions, int32_t length) {
    ASSERT_EQ(1u, positions.size());
    EXPECT_EQ(0, length);
    singleMatches.push_back(positions[0]);
  });
  EXPECT_EQ((std::vector<int32_t>{0, 3}), singleMatches);
  EXPECT_TRUE(single.matches());

  lists.find("a")->push_back(1);
  int32_t sloppyCount = 0;
  memtrack::AllocScope allocations;
  bool found = sloppy.matches();
  sloppy.forEachMatch([&](std::span<const int32_t>, int32_t) { sloppyCount++; });
  long bytes = allocations.bytes();
  EXPECT_TRUE(found);
  EXPECT_GT(sloppyCount, 0);
  if (memtrack::counting_enabled) {
    EXPECT_EQ(0, bytes);
  }
  lists.clear();
  EXPECT_FALSE(stacked.matches());
  EXPECT_FALSE(single.matches());
}
