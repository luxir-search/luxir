// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"
#include "luxir/query/TermReadResolver.h"

#include <functional>
#include <set>
#include <tuple>

using namespace luxir;
using namespace luxir::test;

namespace {

// Queries that scan a dictionary hold it whole in every segment. On a cached
// image the declared dictionaries are read in one round across segments,
// instead of the routing data and term blocks of each segment in turn.
class DictionaryReadsTest : public ::testing::TestWithParam<bool> {
protected:
  static constexpr int SEGMENTS = 4;

  std::shared_ptr<StrictStorageCounters> counters() {
    auto previous = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = previous; });
    return std::make_shared<StrictStorageCounters>(minCacheChunk());
  }

  static void index(CollectionHelper& collection) {
    collection.getIndexWriter()->setMergeFactor(100);
    for (int segment = 0; segment < SEGMENTS; ++segment) {
      std::vector<Doc> docs;
      // Dictionaries span many cache chunks, so a scan's reads are not resident from the open.
      for (int i = 0; i < 1000; ++i) {
        auto text = std::format("apple{}x{} band{} pad{}{:04} {}", segment, i, i % 7, std::string(40, 'q'), i,
                                i % 3 ? "apricot banana" : "aprikot");
        docs.push_back(flatdoc("id", std::format("{}-{}", segment, i), "body_w", text,
                               "tag_s", std::format("tag{}{:03}{}", segment, i, std::string(40, 'q'))));
      }
      ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }
};

struct ScanCase {
  const char* name;
  const char* field;
  std::function<void(OpCursor&, std::pmr::memory_resource&)> build;
};

const ScanCase CASES[] = {
    {"prefix", "body_w", [](OpCursor& q, auto&) { q.prefixQuery("body_w", "ap"); }},
    {"wildcard", "body_w", [](OpCursor& q, auto&) { q.wildcardQuery("body_w", "ba*d*"); }},
    {"regex", "body_w", [](OpCursor& q, auto&) { q.regexQuery("body_w", "apple[13]x1[0-9]"); }},
    {"fuzzy", "body_w", [](OpCursor& q, auto&) { q.fuzzyQuery("body_w", "aprikat", 1, 0, 0); }},
    {"range", "tag_s", [](OpCursor& q, auto& mr) {
       qb::setQuery(q, qb::range(mr, "tag_s", qb::valStr(mr, "tag015"), nullptr, nullptr, qb::valStr(mr, "tag330")));
     }},
};

std::vector<std::pair<std::string, float>> hits(const LocalReq& req) {
  std::vector<std::pair<std::string, float>> result;
  for (const auto& doc : req.getAllDocs("q")) {
    auto* id = find(doc, "id");
    auto* score = find(doc, "_score_");
    result.emplace_back(id ? std::get<std::string>(*id) : "", score ? std::get<float>(*score) : 0);
  }
  return result;
}

using Part = std::tuple<PartKind, uint64_t, uint64_t>;

// The routing data and term blocks of the field in every segment. Segments
// share a layout, so the parts are told apart by kind and extent alone.
std::set<Part> dictionaryParts(IndexReader& reader, std::string_view name) {
  std::set<Part> parts;
  for (auto& segment : reader.segments()) {
    auto* field = segment.postingsReader().fieldInfo(name);
    if (!field || !field->terms()) continue;
    auto add = [&](field_parts::Slice slice, PartKind kind) {
      parts.emplace(kind, slice.location.offset(), slice.bytes);
    };
    add(field->termBlockOffsets(), PartKind::TERM_OFFSETS);
    add(field->termTrie(), PartKind::TERM_TRIE);
    add(field->terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
  }
  return parts;
}

TEST_P(DictionaryReadsTest, ScansReadDeclaredDictionariesInOneRound) {
  CollectionHelper collection;
  ASSERT_NO_FATAL_FAILURE(index(collection));
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ((size_t)SEGMENTS, direct->segments().size());

  auto search = [&](const ScanCase& query, const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = reader;
    auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(-1);
    query.build(q, req->mr);
    req->execute(-2);
    return req;
  };
  for (const auto& query : CASES) {
    SCOPED_TRACE(query.name);
    auto expected = search(query, direct);
    ASSERT_OK(expected);
    ASSERT_GT(expected->getMatchCount("q"), 0);
    auto scanned = dictionaryParts(*direct, query.field);
    int dictionaryRounds[2] = {};
    for (bool declared : {false, true}) {
      SCOPED_TRACE(declared);
      auto disable = std::exchange(TermReadResolver::disableDictionariesForTests, !declared);
      auto restore = scope_guard([&] { TermReadResolver::disableDictionariesForTests = disable; });
      auto counts = counters();
      StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
      auto cached = std::make_shared<IndexReader>(dir, snapshot);
      ASSERT_TRUE(cached->hasCachedBaseImages());
      int positions = 0;
      counts->observeRounds([&](std::span<const cache::CacheRead> required) {
        dictionaryRounds[declared] += std::ranges::any_of(required, [&](const auto& read) {
          return scanned.contains({read.kind, read.extent.offset(), read.extent.length()});
        });
        positions += std::ranges::count(required, PartKind::POSITIONS, &cache::CacheRead::kind);
      });
      auto clear = scope_guard([&] { counts->observeRounds({}); });
      auto actual = search(query, cached);
      ASSERT_OK(actual);
      EXPECT_EQ(expected->getMatchCount("q"), actual->getMatchCount("q"));
      EXPECT_EQ(hits(*expected), hits(*actual));
      // A scan unions docs; no query here reads positions.
      EXPECT_EQ(0, positions);
    }
    // Each segment's scan pins its blocks when it starts. The routing data
    // shares a chunk with the catalog here, so it is resident from the open.
    EXPECT_EQ(SEGMENTS, dictionaryRounds[false]);
    EXPECT_EQ(1, dictionaryRounds[true]);
  }
}

INSTANTIATE_TEST_SUITE_P(Engines, DictionaryReadsTest, ::testing::Bool());

} // namespace
