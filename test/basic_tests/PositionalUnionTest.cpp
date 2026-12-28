// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/PostingsUnion.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/search/RequestMemTracker.h"
#include "test/CollectionHelper.h"
#include "test/TestReadScope.h"

namespace luxir::test {

TEST(PositionalUnionTest, rowsPastTheFirstWindowAndPulsedPositions) {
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
  RequestMemTracker memory(1 << 20);
  RequestMemResource tracked(memory, "positional union test");
  {
    PositionalUnion direct(states.view(), reader->segments().front().maxDoc(), PositionalUnion::Route::CURSORS, 1 << 20, &tracked);
    PositionalUnion windows(states.view(), reader->segments().front().maxDoc(), PositionalUnion::Route::WINDOWS, 1 << 20, &tracked);
    auto row = windows.read(later);
    ASSERT_EQ(133u, row.size());
    EXPECT_EQ((WordOccurrence{0, 0, 1}), row.front());
    EXPECT_EQ((WordOccurrence{132, 132, 2}), row.back());
    EXPECT_TRUE(std::ranges::equal(row, direct.read(later)));
    EXPECT_TRUE(std::ranges::equal(windows.read(later + 1), direct.read(later + 1)));
    EXPECT_EQ(1u, windows.stats().walks);
    EXPECT_EQ(2u, windows.stats().advances);
    EXPECT_GT(memory.bytes(), 0u);
  }
  EXPECT_EQ(0u, memory.bytes());
  EXPECT_GT(memory.peak(), 133u * sizeof(WordOccurrence));

  // The two sources would otherwise keep their windows until the request ended.
  RequestMemTracker scopedMemory(1 << 20);
  RequestMemResource scopedResource(scopedMemory, "segment positional windows");
  size_t oneSegmentPeak = 0;
  for (int segment = 0; segment < 30; ++segment) {
    EXPECT_EQ(0u, scopedMemory.bytes());
    auto scope = pool.rewindScopeGuard();
    for (int field = 0; field < 2; ++field) {
      auto* source = pool.make_scoped<PositionalUnion>(states.view(), reader->segments().front().maxDoc(),
          PositionalUnion::Route::WINDOWS, 1 << 20, &scopedResource);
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
  for (auto route : {PositionalUnion::Route::CURSORS, PositionalUnion::Route::WINDOWS}) {
    PositionalUnion walk(invalid.view(), reader->segments().front().maxDoc(), route);
    EXPECT_THROW(walk.read(later), SegmentCorruptError);
  }
}

// Whichever document of a segment is read first, it has the words of all lists.
TEST(PositionalUnionTest, firstDocumentAnywhere) {
  CollectionHelper helper("positional_union_first");
  constexpr int32_t window = DocsEnumMeta::L1_DOCS;
  const std::vector<int32_t> filled{0, 1, 7, window - 1, window, window + 1, 2 * window, 3 * window};
  constexpr int32_t many = 20;
  std::string text;
  for (int32_t word = 0; word < many; ++word) text += (char)('a' + word) + std::string(" ");
  std::vector<Doc> docs;
  for (int32_t id = 0; id <= filled.back(); ++id) docs.push_back(flatdoc("id", std::to_string(id)));
  for (auto doc : filled) docs[(size_t)doc].push_back({"title_w", text});
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& segment = reader->segments().front();
  TestReadScope reads;
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), *segment.postingsReader().fieldInfo("title_w"));
  ChunkedArray<TermsEnum::PostingsState> all(pool, many), one(pool, 1);
  while (terms.nextTerm()) all.push_back(terms.postingsState());
  one.push_back(all.view()[0]);
  for (auto route : {PositionalUnion::Route::AUTO, PositionalUnion::Route::WINDOWS, PositionalUnion::Route::CURSORS}) {
    for (auto* lists : {&one, &all}) {
      for (size_t first = 0; first < filled.size(); ++first) {
        for (bool batch : {false, true}) {
          SCOPED_TRACE(testing::Message() << "route " << (int)route << ", lists " << lists->size() << ", batch " << batch);
          PositionalUnion words(lists->view(), segment.maxDoc(), route);
          auto rest = std::span(filled).subspan(first);
          if (batch) words.expect(rest);
          for (auto doc : rest) {
            auto row = words.read(doc);
            ASSERT_EQ(lists->size(), row.size()) << doc << " after " << rest.front();
            EXPECT_EQ((int32_t)row.size() - 1, row.back().first);
          }
        }
      }
    }
  }
}

// Lists begin, end and pause anywhere. Whatever is skipped between two rows, no row lacks anything.
TEST(PositionalUnionTest, gapsAndNarrowWindows) {
  CollectionHelper helper("positional_union_gaps");
  std::mt19937 random(7);
  constexpr int32_t size = 5 * DocsEnumMeta::L1_DOCS + 77;
  std::vector<Doc> docs;
  for (int32_t id = 0; id < size; ++id) {
    std::string text;
    for (auto n = random() % 6; n > 0; --n) text += "f" + std::to_string(random() % 5) + " ";
    if (id % 1000 < 3) text += "r" + std::to_string(random() % 300) + " ";
    if (id % 7000 == 50) for (int n = 0; n < 700; ++n) text += "long ";
    docs.push_back(flatdoc("id", std::to_string(id), "title_w", text));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments().front();
  TestReadScope reads;
  MemPool pool;
  auto& field = *segment.postingsReader().fieldInfo("title_w");
  TermsEnum terms(pool, segment.postingsReader(), field);
  ChunkedArray<TermsEnum::PostingsState> states(pool, (size_t)field.indexedTotals().numTerms);
  std::vector<std::vector<WordOccurrence>> expected((size_t)segment.maxDoc());
  while (terms.nextTerm()) {
    states.push_back(terms.postingsState());
    DocsPosEnum docs(terms.postingsState());
    PosEnum positions(docs);
    for (auto doc = docs.nextDoc(); doc != PostingsReader::END; doc = docs.nextDoc()) {
      positions.startPositions();
      for (auto p = positions.nextPosition(); p != PostingsReader::END; p = positions.nextPosition()) {
        expected[(size_t)doc].push_back(WordOccurrence{p, p, (uint32_t)terms.ord()});
      }
    }
  }
  for (auto& row : expected) std::ranges::sort(row);
  using Route = PositionalUnion::Route;
  for (auto [gap, route] : {std::pair{1, Route::WINDOWS}, {40, Route::WINDOWS}, {3000, Route::WINDOWS}, {1, Route::AUTO},
                            {40, Route::AUTO}, {3000, Route::AUTO}, {40, Route::CURSORS}}) {
    for (size_t bytes : {(size_t)12'000, PositionalUnion::defaultBufferBytes}) {
      SCOPED_TRACE(testing::Message() << "gap " << gap << ", route " << (int)route << ", bytes " << bytes);
      PositionalUnion windows(states.view(), segment.maxDoc(), route, bytes);
      PositionalUnion batches(states.view(), segment.maxDoc(), route, bytes);
      std::vector<int32_t> batch;
      for (int32_t doc = (int32_t)(random() % (uint32_t)gap); doc < segment.maxDoc();) {
        batch.clear();
        for (auto n = 1 + random() % 128; n > 0 && doc < segment.maxDoc(); --n) {
          batch.push_back(doc);
          doc += 1 + (int32_t)(random() % (uint32_t)(2 * gap));
        }
        if (random() % 4 == 0) doc = batch.back();
        batches.expect(batch);
        const auto rate = gap == 3000 ? 1 : 1 + random() % 8;
        for (auto asked : batch) {
          if (random() % 2) {
            EXPECT_GT(batches.cost(asked, batches.lastRead()), 0);
          }
          if (random() % rate) continue;
          ASSERT_TRUE(std::ranges::equal(expected[(size_t)asked], windows.read(asked))) << asked;
          ASSERT_TRUE(std::ranges::equal(expected[(size_t)asked], batches.read(asked))) << asked;
        }
      }
      if (route == Route::WINDOWS) {
        EXPECT_GT(windows.stats().walks, 1u);
      }
      EXPECT_LE(batches.stats().postings, windows.stats().postings);
    }
  }
}

} // namespace luxir::test
