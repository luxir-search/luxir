// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>

#include "luxir/query/PostingsUnion.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/search/WordRows.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/TestReadScope.h"

namespace luxir::test {
namespace {

constexpr std::string_view schema = R"({
  "fields":{
    "title":{"type":"text","endpos":true,"stored":false,"analyzer":{
      "tokenizer":"whitespace","filters":[{"name":"stop","params":{"words":["the"]}},"example_stack_x"]}},
    "lines":{"parent":"title","multi":"array"},
    "plain":{"type":"text","analyzer":"whitespace","multi":"array"},
    "scalar":{"type":"text","analyzer":"whitespace"}
  }
})";

void setWordRowsSchema(CollectionHelper& helper) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, schema, arena));
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
}

} // namespace

TEST(WordRowsTest, configuredBudget) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.search.word_rows_max_bytes = 17 * 1024 * 1024;
  LuxirNode node(config);
  EXPECT_EQ((uint64_t)config.search.word_rows_max_bytes, node.getWordRows().limit());
}

TEST(WordRowsTest, primingAndPinnedBudget) {
  CollectionHelper helper("word_rows_prime");
  setWordRowsSchema(helper);
  auto& cache = LuxirTest::luxirNode->getWordRows();
  auto limit = cache.stats().maxBytes;
  auto reset = scope_guard([&] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(1024 * 1024);
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  auto& manager = writer->snapshots.readers;
  manager.wordRows->prime("", "title");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "title", "x the z"), UpdateMessage::COMMIT).success);
  auto reader = manager.getReader();
  cache.waitIdle();
  auto& segment = reader->segments().front();
  auto& field = *segment.postingsReader().fieldInfo("title");
  uint64_t bytes = cache.stats().bytes;
  ASSERT_GT(bytes, 0u);

  {
    WordRowsSearch pinned;
    auto* table = pinned.find(*reader, segment, field, 10);
    ASSERT_NE(nullptr, table);
    std::vector<WordOccurrence> scratch(table->capacity(0));
    auto words = table->read(0, scratch);
    ASSERT_EQ(3u, words.size());
    EXPECT_EQ(0, words[0].first);
    EXPECT_EQ(0, words[1].first);
    EXPECT_EQ(2, words[2].first);

    cache.setMaxBytes(0);
    EXPECT_EQ(bytes, cache.stats().bytes);
    cache.setMaxBytes(bytes);
    WordRowsSearch miss;
    EXPECT_EQ(nullptr, miss.find(*reader, segment, field, 10));
    cache.waitIdle();
    EXPECT_EQ(bytes, cache.stats().bytes);
    EXPECT_EQ(3u, table->read(0, scratch).size());
  }
  EXPECT_EQ(0u, cache.stats().bytes);
  cache.setMaxBytes(1024 * 1024);
  {
    WordRowsSearch retry;
    EXPECT_EQ(nullptr, retry.find(*reader, segment, field, 10));
  }
  cache.waitIdle();
  WordRowsSearch ready;
  EXPECT_NE(nullptr, ready.find(*reader, segment, field, 10));
}

TEST(WordRowsTest, longUnmarkedArray) {
  CollectionHelper helper("word_rows_long");
  setWordRowsSchema(helper);
  auto& cache = LuxirTest::luxirNode->getWordRows();
  auto limit = cache.stats().maxBytes;
  auto reset = scope_guard([&] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(1024 * 1024);
  std::string words;
  for (int i = 0; i < 3000; ++i) words += "one ";
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "plain", std::vector<std::string>{words, "two"}),
                           UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments().front();
  auto& field = *segment.postingsReader().fieldInfo("plain");
  {
    WordRowsSearch miss;
    EXPECT_EQ(nullptr, miss.find(*reader, segment, field, 2 * WordRowsPolicy::buildCost(field)));
  }
  cache.waitIdle();
  WordRowsSearch ready;
  auto* table = ready.find(*reader, segment, field, 1);
  ASSERT_NE(nullptr, table);
  std::vector<WordOccurrence> scratch(table->capacity(0));
  auto row = table->read(0, scratch);
  ASSERT_EQ(3001u, row.size());
  EXPECT_EQ(0, row.front().first);
  EXPECT_EQ(2999, row[2999].first);
  EXPECT_EQ(3100, row.back().first);
}

TEST(WordRowsTest, pinnedTinyTableYieldsToLargerSegment) {
  CollectionHelper helper("word_rows_pressure");
  setWordRowsSchema(helper);
  auto& cache = LuxirTest::luxirNode->getWordRows();
  auto reset = scope_guard([&, limit = cache.limit()] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(1 << 20);
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  ASSERT_TRUE(helper.index(flatdoc("id", "tiny", "title", "word"), UpdateMessage::COMMIT).success);
  std::vector<Doc> batch;
  for (int i = 0; i < 128; ++i) batch.push_back(flatdoc("id", std::to_string(i), "title", "word other"));
  ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  auto reader = writer->snapshots.readers.getReader();
  auto& tiny = reader->segments().front();
  auto& large = reader->segments().back();
  const auto& smallField = *tiny.postingsReader().fieldInfo("title");
  const auto& bigField = *large.postingsReader().fieldInfo("title");
  auto big = WordRowsPolicy::estimatedBytes(bigField, large.maxDoc());
  auto request = [&](const Segment& segment, const DecodedFieldRecord& field, double work) {
    WordRowsSearch search;
    bool hit = search.find(*reader, segment, field, work) != nullptr;
    cache.waitIdle();
    return hit;
  };
  auto start = cache.stats();
  EXPECT_FALSE(request(tiny, smallField, 1));
  EXPECT_EQ(start.built, cache.stats().built);
  EXPECT_FALSE(request(tiny, smallField, 2));
  ASSERT_EQ(start.built + 1, cache.stats().built);
  {
    WordRowsSearch pinned;
    auto* table = pinned.find(*reader, tiny, smallField, 0);
    ASSERT_NE(nullptr, table);
    auto before = cache.stats();
    cache.setMaxBytes(big.peak - 1);
    std::atomic<int> scans = 0;
    Signal::listen("wordRowsBuild", [&](void*, void*, void*) -> void* { ++scans; return nullptr; });
    auto unlisten = scope_guard([&] { Signal::unlisten("wordRowsBuild"); });
    for (int i = 0; i < 5; ++i) EXPECT_FALSE(request(large, bigField, 512));
    EXPECT_EQ(before.refused + 1, cache.stats().refused);
    EXPECT_EQ(before.evicted, cache.stats().evicted);
    EXPECT_EQ(0, scans.load());

    cache.setMaxBytes(big.peak);
    for (int i = 0; i < 5; ++i) EXPECT_FALSE(request(large, bigField, 512));
    EXPECT_EQ(before.refused + 2, cache.stats().refused);
    EXPECT_EQ(before.evicted + 1, cache.stats().evicted);
    EXPECT_EQ(before.bytes, cache.stats().bytes);
    EXPECT_EQ(0, scans.load());
    std::array<WordOccurrence, 1> scratch;
    EXPECT_EQ(1u, table->read(0, scratch).size());
    EXPECT_FALSE(request(tiny, smallField, 0));
  }
  EXPECT_FALSE(request(large, bigField, 0));
  EXPECT_TRUE(request(large, bigField, 0));
  EXPECT_LE(cache.stats().bytes, cache.limit());
}

TEST(WordRowsTest, positionAndNormEdges) {
  CollectionHelper helper("word_rows_edges");
  setWordRowsSchema(helper);
  auto& cache = LuxirTest::luxirNode->getWordRows();
  auto reset = scope_guard([&, limit = cache.limit()] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(1 << 20);
  auto writer = helper.getIndexWriter();
  auto& manager = writer->snapshots.readers;
  for (auto name : {"title", "scalar"}) manager.wordRows->prime("", name);
  std::vector<Doc> batch;
  for (auto n : {39, 40, 254, 255, 256}) {
    std::string text;
    for (int i = 0; i < n; ++i) text += "z ";
    batch.push_back(flatdoc("id", std::to_string(n), "scalar", text, "title", text));
  }
  ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  auto reader = manager.getReader();
  cache.waitIdle();
  auto& segment = reader->segments().front();
  for (auto name : {"title", "scalar"}) {
    WordRowsSearch search;
    auto* rows = search.find(*reader, segment, *segment.postingsReader().fieldInfo(name), 0);
    ASSERT_NE(nullptr, rows);
    int32_t doc = 0;
    for (int n : {39, 40, 254, 255, 256}) {
      std::vector<WordOccurrence> out(rows->capacity(doc));
      auto words = rows->read(doc++, out);
      ASSERT_EQ((size_t)n, words.size());
      for (int i = 0; i < n; ++i) EXPECT_EQ((WordOccurrence{i, i, 0}), words[(size_t)i]);
    }
  }
}

TEST(WordRowsTest, positionsAgreeWithPostings) {
  CollectionHelper helper("word_rows_parity");
  setWordRowsSchema(helper);
  auto& cache = LuxirTest::luxirNode->getWordRows();
  auto limit = cache.stats().maxBytes;
  auto reset = scope_guard([&] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(32 * 1024 * 1024);
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  std::mt19937 random((uint32_t)LuxirTest::rng_seed);
  int32_t nextId = 0;
  auto index = [&](int32_t count) {
    std::vector<Doc> batch;
    for (int32_t i = 0; i < count; ++i) {
      std::vector<std::string> values;
      for (auto v = random() % 4; v > 0; --v) {
        std::string value;
        for (auto n = random() % 12; n > 0; --n) {
          auto term = random() % 23;
          if (term == 0) value += "x ";
          else if (term < 5) value += "the ";
          else value += "w" + std::to_string(term) + " ";
        }
        values.push_back(std::move(value));
      }
      batch.push_back(flatdoc("id", std::to_string(nextId++), "lines", values));
    }
    ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  };

  auto check = [&](size_t segmentCount) {
    TestReadScope reads;
    auto reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(segmentCount, reader->segments().size());
    for (auto& segment : reader->segments()) {
      auto& postings = segment.postingsReader();
      auto& field = *postings.fieldInfo("lines");
      WordRowsSearch demand;
      demand.find(*reader, segment, field, 2 * WordRowsPolicy::buildCost(field));
    }
    cache.waitIdle();
    for (auto& segment : reader->segments()) {
      SCOPED_TRACE(segment.ord);
      auto& postings = segment.postingsReader();
      auto& field = *postings.fieldInfo("lines");
      WordRowsSearch ready;
      auto* table = ready.find(*reader, segment, field, 100);
      ASSERT_NE(table, nullptr);
      MemPool pool;
      TermsEnum dictionary(pool, postings, field);
      ChunkedArray<TermsEnum::PostingsState> admitted(pool, (size_t)field.indexedTotals().numTerms);
      std::vector<std::vector<WordOccurrence>> expected((size_t)segment.maxDoc());
      std::vector<uint8_t> selected((size_t)field.indexedTotals().numTerms);
      while (dictionary.nextTerm()) {
        auto ord = (uint32_t)dictionary.ord();
        auto state = dictionary.postingsState();
        if ((selected[ord] = random() % 4 != 0)) admitted.push_back(state);
        DocsPosEnum docs(state);
        PosEnum positions(docs);
        for (auto doc = docs.nextDoc(); doc != PostingsReader::END; doc = docs.nextDoc()) {
          positions.startPositions();
          for (auto p = positions.nextPosition(); p != PostingsReader::END; p = positions.nextPosition()) {
            expected[(size_t)doc].push_back({p, p, ord});
          }
        }
      }

      std::vector<int32_t> mask;
      auto* live = segment.liveDocSet();
      for (int32_t doc = 0; doc < segment.maxDoc(); ++doc) {
        if ((!live || live->get(doc)) && random() % 3 != 0) mask.push_back(doc);
      }
      PositionalUnion direct(admitted.view(), segment.maxDoc(), mask, PositionalUnion::Route::CURSORS);
      PositionalUnion masked(admitted.view(), segment.maxDoc(), mask, PositionalUnion::Route::MASKED);
      PositionalUnion range(admitted.view(), segment.maxDoc(), 2, segment.maxDoc() - 1, std::pmr::get_default_resource());
      // Small allowance forces a rewalk, including individual rows that
      // cannot be staged in even one bucket.
      PositionalUnion striped(admitted.view(), segment.maxDoc(), mask, PositionalUnion::Route::MASKED, 600);
      std::vector<WordOccurrence> decoded, matching;
      for (int32_t doc = 0; doc < segment.maxDoc(); ++doc) {
        auto& wanted = expected[(size_t)doc];
        std::ranges::sort(wanted);
        decoded.resize(table->capacity(doc));
        EXPECT_TRUE(std::ranges::equal(wanted, table->read(doc, decoded))) << doc;
        matching.clear();
        if (std::ranges::binary_search(mask, doc)) {
          for (auto occurrence : wanted) if (selected[occurrence.ordinal]) matching.push_back(occurrence);
        }
        EXPECT_TRUE(std::ranges::equal(matching, direct.read(doc))) << doc;
        EXPECT_TRUE(std::ranges::equal(matching, masked.read(doc))) << doc;
        if (doc < 96) {
          EXPECT_TRUE(std::ranges::equal(matching, striped.read(doc))) << doc;
        }
        matching.clear();
        if (doc >= 2 && doc < segment.maxDoc() - 1) {
          for (auto occurrence : wanted) if (selected[occurrence.ordinal]) matching.push_back(occurrence);
        }
        EXPECT_TRUE(std::ranges::equal(matching, range.read(doc))) << doc;
      }
      EXPECT_EQ(1u, masked.stats().walks);
      EXPECT_GT(striped.stats().walks, 1u);
    }
  };

  index(DocsEnumMeta::L1_DOCS + 29);
  check(1);
  index(57);
  CollectionHelper::UpdateBuilder update;
  for (int32_t id = 1; id < nextId; id += 89) update.remove(std::to_string(id));
  ASSERT_TRUE(helper.submit(update.commit()).success);
  check(2);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  check(1);
}

TEST(WordRowsTest, maskedStripeRecoversAfterAnOversizeRow) {
  CollectionHelper helper("word_rows_stripe");
  setWordRowsSchema(helper);
  std::string huge;
  for (int i = 0; i < 1500; ++i) huge += "one ";
  std::vector<Doc> docs{flatdoc("id", "0", "plain", std::vector<std::string>{huge})};
  std::vector<int32_t> mask{0};
  for (int32_t doc = 1; doc <= 512; ++doc) {
    docs.push_back(flatdoc("id", std::to_string(doc), "plain", std::vector<std::string>{"one two"}));
    mask.push_back(doc);
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  TestReadScope reads;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments().front().postingsReader();
  MemPool pool;
  TermsEnum dictionary(pool, postings, *postings.fieldInfo("plain"));
  ChunkedArray<TermsEnum::PostingsState> states(pool, 2);
  while (dictionary.nextTerm()) states.push_back(dictionary.postingsState());

  constexpr auto route = PositionalUnion::Route::MASKED;
  PositionalUnion afterHuge(states.view(), (int32_t)docs.size(), mask, route, 1400);
  PositionalUnion fresh(states.view(), (int32_t)docs.size(), std::span(mask).subspan(1), route, 1400);
  ASSERT_EQ(1500u, afterHuge.read(0).size());
  for (int32_t doc : std::span(mask).subspan(1)) {
    auto expected = fresh.read(doc);
    ASSERT_EQ(2u, expected.size());
    EXPECT_TRUE(std::ranges::equal(expected, afterHuge.read(doc)));
  }
  EXPECT_LT(fresh.stats().walks, 64u);
  EXPECT_LE(afterHuge.stats().walks, fresh.stats().walks + 6);
}

} // namespace luxir::test
