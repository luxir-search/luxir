// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/PostingsUnion.h"
#include "luxir/search/RequestMemTracker.h"
#include "test/CollectionHelper.h"
#include "test/TestReadScope.h"

namespace luxir::test {

TEST(PositionalUnionTest, maskStartingPastFirstWindowAndPulsedPositions) {
  CollectionHelper helper("positional_union_late");
  constexpr int32_t later = DocsEnumMeta::L1_DOCS + 1;
  std::vector<Doc> docs;
  for (int32_t id = 0; id <= later + 3; ++id) docs.push_back(flatdoc("id", std::to_string(id)));
  docs[0].push_back({"title_w", "common"});
  std::string text = "only common";
  for (int i = 0; i < 131; ++i) text += " repeat";
  docs[later].push_back({"title_w", text});
  docs[later + 1].push_back({"title_w", "common"});
  docs[later + 2].push_back({"title_w", "zebra"});
  docs[later + 3].push_back({"title_w", "zebra"});
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments().front().postingsReader();
  TestReadScope reads;
  MemPool pool;
  TermsEnum terms(pool, postings, *postings.fieldInfo("title_w"));
  ChunkedArray<TermsEnum::PostingsState> states(pool, 4);
  while (terms.nextTerm()) states.push_back(terms.postingsState());
  ASSERT_EQ(4u, states.size());
  std::array<int32_t, 2> mask{later, later + 1};
  RequestMemTracker memory(1 << 20);
  RequestMemResource tracked(memory, "positional union test");
  {
    PositionalUnion direct(states.view(), reader->segments().front().maxDoc(), mask, PositionalUnion::Route::CURSORS, 1 << 20, &tracked);
    PositionalUnion masked(states.view(), reader->segments().front().maxDoc(), mask, PositionalUnion::Route::MASKED, 1 << 20, &tracked);
    EXPECT_TRUE(masked.read(0).empty());
    auto row = masked.read(later);
    ASSERT_EQ(133u, row.size());
    EXPECT_EQ((WordOccurrence{0, 0, 1}), row.front());
    EXPECT_EQ((WordOccurrence{132, 132, 2}), row.back());
    EXPECT_TRUE(std::ranges::equal(row, direct.read(later)));
    EXPECT_TRUE(std::ranges::equal(masked.read(later + 1), direct.read(later + 1)));
    EXPECT_EQ(1u, masked.stats().walks);
    EXPECT_EQ(2u, masked.stats().advances);
    EXPECT_GT(memory.bytes(), 0u);
  }
  EXPECT_EQ(0u, memory.bytes());
  EXPECT_GT(memory.peak(), 133u * sizeof(WordOccurrence));

  // The two sources would otherwise keep their stripes until the request ended.
  RequestMemTracker scopedMemory(1 << 20);
  RequestMemResource scopedResource(scopedMemory, "segment positional stripes");
  size_t oneSegmentPeak = 0;
  for (int segment = 0; segment < 30; ++segment) {
    EXPECT_EQ(0u, scopedMemory.bytes());
    auto scope = pool.rewindScopeGuard();
    for (int field = 0; field < 2; ++field) {
      auto* source = pool.make_scoped<PositionalUnion>(states.view(), reader->segments().front().maxDoc(),
          mask, PositionalUnion::Route::MASKED, 1 << 20, &scopedResource);
      EXPECT_EQ(133u, source->read(later).size());
    }
    if (segment == 0) oneSegmentPeak = scopedMemory.peak();
    EXPECT_EQ(oneSegmentPeak, scopedMemory.peak());
  }
  EXPECT_EQ(0u, scopedMemory.bytes());
  EXPECT_GT(scopedMemory.peak(), 133u * sizeof(WordOccurrence));

  ASSERT_TRUE(terms.seek("only"));
  auto tooWide = terms.postingsState();
  tooWide.termOrdinal = 1LL << 32;
  ChunkedArray<TermsEnum::PostingsState> invalid(pool, 1);
  invalid.push_back(tooWide);
  for (auto route : {PositionalUnion::Route::CURSORS, PositionalUnion::Route::MASKED}) {
    PositionalUnion walk(invalid.view(), reader->segments().front().maxDoc(), mask, route);
    EXPECT_THROW(walk.read(later), SegmentCorruptError);
  }
}

} // namespace luxir::test
