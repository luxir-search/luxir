// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/PrefixFrequency.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermReadResolver.h"
#include "luxir/util/automaton/WildcardCompiler.h"

#include <functional>
#include <set>
#include <tuple>

using namespace luxir;
using namespace luxir::test;

namespace {

std::string sku(int i, int segment) {
  return std::format("{:04}{:03}{}", i, segment, std::string(i == 150 ? 340 : 40, '7'));
}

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
                               "tag_s", std::format("tag{}{:03}{}", segment, i, std::string(40, 'q')),
                               "sku_s", sku(i, segment)));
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

std::vector<std::pair<std::string, float>> hits(const LocalReq& req, std::string_view op = "q") {
  std::vector<std::pair<std::string, float>> result;
  for (const auto& doc : req.getAllDocs(op)) {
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

struct DictionaryBytes {
  struct Body {
    uint64_t fileBytes, start, end;
  };
  std::vector<Body> bodies;
  uint64_t whole = 0;
  uint64_t read = 0;

  DictionaryBytes(IndexReader& reader, std::string_view field) {
    for (auto& segment : reader.segments()) {
      auto& postings = segment.postingsReader();
      auto blocks = postings.fieldInfo(field)->terms()->dictionaryBlocks();
      auto extent = postings.core().part(blocks, PartKind::TERM_BLOCKS).whole().extent();
      bodies.push_back({extent.fileSize(), extent.offset(), extent.end()});
      whole += blocks.bytes;
    }
  }

  void observe(std::span<const cache::CacheRead> ranges) {
    for (const auto& range : ranges) {
      if (range.kind != PartKind::TERM_BLOCKS) continue;
      uint64_t overlap = 0;
      for (auto body : bodies) {
        if (body.fileBytes != range.extent.fileSize()) continue;
        auto start = std::max(body.start, range.extent.offset());
        auto end = std::min(body.end, range.extent.end());
        if (start < end) overlap = std::max(overlap, end - start);
      }
      read += overlap;
    }
  }
};

TEST_P(DictionaryReadsTest, NarrowScansReadOnlyIntersectingBlocks) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  CollectionHelper collection(node);
  ASSERT_NO_FATAL_FAILURE(index(collection));
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto previous = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(previous); });
  const ScanCase queries[] = {
      {"prefix", "sku_s", [](OpCursor& q, auto&) { q.prefixQuery("sku_s", "0150"); }},
      {"fitted prefix", "sku_s", [](OpCursor& q, auto&) { q.prefixQuery("sku_s", sku(150, 2)); }},
      {"miss", "sku_s", [](OpCursor& q, auto&) { q.prefixQuery("sku_s", "0150x"); }},
      {"automaton prefix", "sku_s", [](OpCursor& q, auto&) {
         q.prefixQuery("sku_s", "0150");
         std::get<api::PrefixQuery>(q.rawQuery().kind).case_insensitive = true;
       }},
      {"case variant rewrite", "sku_s", [](OpCursor& q, auto&) {
         q.matchQuery("sku_s", sku(151, 2));
         std::get<api::Match>(q.rawQuery().kind).case_insensitive = true;
       }},
      {"exclusive", "sku_s", [](OpCursor& q, auto& mr) {
         qb::setQuery(q, qb::range(mr, "sku_s", nullptr, qb::valStr(mr, sku(150, 0)),
                                 qb::valStr(mr, sku(151, 3)), nullptr));
       }},
      {"backwards", "sku_s", [](OpCursor& q, auto& mr) {
         qb::setQuery(q, qb::range(mr, "sku_s", nullptr, qb::valStr(mr, sku(159, 0)),
                                 qb::valStr(mr, "0150"), nullptr));
       }},
      {"open upper", "sku_s", [](OpCursor& q, auto& mr) {
         qb::setQuery(q, qb::range(mr, "sku_s", qb::valStr(mr, "0900"), nullptr, nullptr, nullptr));
       }},
      {"open lower", "sku_s", [](OpCursor& q, auto& mr) {
         qb::setQuery(q, qb::range(mr, "sku_s", nullptr, nullptr, qb::valStr(mr, "0002"), nullptr));
       }},
  };
  for (const auto& query : queries) {
    SCOPED_TRACE(query.name);
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    DictionaryBytes bytes(*cached, query.field);
    counts->discardUnpinned();
    auto search = [&](auto reader) {
      auto req = localReq(collection.getSearchEngine());
      req->reader = std::move(reader);
      auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(-1);
      query.build(q, req->mr);
      req->execute(-2);
      return req;
    };
    auto expected = search(direct);
    ASSERT_OK(expected);
    counts->observeRounds([&](auto ranges) { bytes.observe(ranges); });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    auto actual = search(cached);
    ASSERT_OK(actual);
    EXPECT_EQ(expected->getMatchCount("q"), actual->getMatchCount("q"));
    EXPECT_EQ(hits(*expected), hits(*actual));
    EXPECT_GT(bytes.read, 0u);
    EXPECT_LT(bytes.read, bytes.whole / 4);
    auto before = counts->sourceReads();
    ASSERT_OK(search(cached));
    EXPECT_EQ(before, counts->sourceReads());
  }
}

TEST_P(DictionaryReadsTest, AutomataAndInstantFiltersReadReachableBlocks) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  CollectionHelper collection(node);
  std::vector<Doc> docs;
  for (int i = 0; i < 8000; ++i) {
    auto value = std::format("prod-{:06}{}", 968000 + i, std::string(80, (char)('a' + i % 26)));
    if (i == 0) value = "NI";
    if (i == 1) value = "Stainkea";
    if (i == 5151) value = "prod-973151";
    docs.push_back(flatdoc("id", std::to_string(i), "brand_s", value, "title_un", "shoe"));
  }
  ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto previous = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(previous); });
  for (std::string_view pattern : {"NI", "brand:ni", "?tain*", "PROD-973151"}) {
    SCOPED_TRACE(pattern);
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    DictionaryBytes bytes(*cached, "brand_s");
    counts->discardUnpinned();
    auto search = [&](auto reader) {
      auto req = localReq(collection.getSearchEngine());
      req->reader = std::move(reader);
      auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(-1);
      if (pattern == "brand:ni") {
        EXPECT_TRUE(api::read_json(q.rawQuery(), R"({"instant_query":{"q":"brand:ni","fields":["title_un"],
          "relax":false,"qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}})", req->mr));
      } else if (pattern == "?tain*") {
        q.wildcardQuery("brand_s", pattern);
      } else {
        q.matchQuery("brand_s", pattern);
        std::get<api::Match>(q.rawQuery().kind).case_insensitive = true;
      }
      req->execute(-2);
      return req;
    };
    auto expected = search(direct);
    ASSERT_OK(expected);
    EXPECT_EQ(1, expected->getMatchCount("q"));
    counts->observeRounds([&](auto ranges) { bytes.observe(ranges); });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    auto actual = search(cached);
    ASSERT_OK(actual);
    EXPECT_EQ(hits(*expected), hits(*actual));
    EXPECT_GT(bytes.read, 0u);
    EXPECT_LT(bytes.read, bytes.whole / 4);
    RecordProperty(std::string(pattern) + "_body_bytes", std::to_string(bytes.read));
    RecordProperty("whole_body_bytes", std::to_string(bytes.whole));
  }
}

TEST_P(DictionaryReadsTest, TypedFilterArmsShareABodyRound) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  auto cutoff = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(cutoff); });
  for (bool nested : {false, true}) {
    SCOPED_TRACE(nested);
    CollectionHelper collection(node, nested ? "nested" : "flat");
    if (nested) {
      SchemaBuilder schema;
      schema.field("items").type = api::FieldDef::FieldClass::NESTED;
      schema.field("items.brand").type = api::FieldDef::FieldClass::STRING;
      schema.set(collection.collection());
    }
    auto field = nested ? "items.brand" : "brand_s";
    CollectionHelper::UpdateBuilder input;
    for (int i = 0; i < 4800; ++i) {
      auto value = std::format("prod-{:05}{}", i, std::string(80, (char)('a' + i % 26)));
      if (i == 800) value = "Nike";
      if (i == 3000) value = "Stainkea";
      auto json = nested ? std::format(R"({{"id":"{}","items":[{{"brand":"{}"}}]}})", i, value)
                         : std::format(R"({{"id":"{}","brand_s":"{}"}})", i, value);
      input.addRaw([&](auto& doc, auto& arena) { EXPECT_TRUE(api::read_json(doc, json, arena)); });
    }
    input.commit();
    ASSERT_TRUE(collection.submit(input).success);
    auto writer = collection.getIndexWriter();
    auto snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    std::shared_ptr<Directory> source(writer, &writer->dir);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    auto search = [&](auto reader) {
      auto req = localReq(collection.getSearchEngine());
      req->reader = std::move(reader);
      for (auto [name, typed] : {std::pair{"q", "ni"}, {"second", "st"}}) {
        auto& q = req->topDocs(name).fields({"id", "_score_"}).countLimit().limit(-1);
        EXPECT_TRUE(api::read_json(q.rawQuery(), std::format(R"({{"instant_query":{{"q":"brand:{}", "fields":["title_un"],
          "relax":false,"qualifiers":{{"brand":{{"fields":["{}"],"filter":true}}}}}}}})", typed, field), req->mr));
      }
      req->execute(-2);
      return req;
    };
    auto expected = search(direct);
    ASSERT_OK(expected);
    EXPECT_EQ(1, expected->getMatchCount("q"));
    EXPECT_EQ(1, expected->getMatchCount("second"));
    for (bool warm : {false, true}) {
      SCOPED_TRACE(warm);
      auto counts = counters();
      StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
      auto cached = std::make_shared<IndexReader>(dir, snapshot);
      auto rows = nested ? cached->view("items") : cached;
      ASSERT_TRUE(rows);
      DictionaryBytes bytes(*rows, field);
      counts->discardUnpinned();
      if (warm) {
        TestReadScope reads;
        for (auto& segment : rows->segments()) {
          auto& postings = segment.postingsReader();
          auto* record = postings.fieldInfo(field);
          ASSERT_NE(nullptr, record);
          auto& scope = *currentReadScope();
          scope.pin(postings.core().part(record->termTrie(), PartKind::TERM_TRIE).whole());
          scope.pin(postings.core().part(record->termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
        }
      }
      counts->observeRounds([&](auto ranges) { bytes.observe(ranges); });
      auto clear = scope_guard([&] { counts->observeRounds({}); });
      using Event = TermReadResolver::WaveEvent;
      size_t start = 0;
      int bodyRounds = 0;
      auto observe = [&](const Event& event) {
        if (event.phase == Event::Phase::SEALED) start = counts->sourceReads();
        else if (counts->sourceReads() > start && std::ranges::any_of(event.frontier, [](const auto& slot) {
          return slot.range.kind() == PartKind::TERM_BLOCKS;
        })) ++bodyRounds;
      };
      TermReadResolver::Observer observer(observe);
      auto* previous = TermReadResolver::setObserverForTests(&observer);
      auto reset = scope_guard([&] { TermReadResolver::setObserverForTests(previous); });
      auto actual = search(cached);
      ASSERT_OK(actual);
      EXPECT_EQ(hits(*expected), hits(*actual));
      EXPECT_EQ(hits(*expected, "second"), hits(*actual, "second"));
      for (auto name : {"q", "second"}) {
        ASSERT_EQ(1u, actual->docList(name)->typed_values.size());
        EXPECT_EQ(api::TypedValue::Reading::BEGINNING, actual->docList(name)->typed_values.front().reading);
      }
      EXPECT_EQ(1, bodyRounds);
      EXPECT_GT(bytes.read, 0u);
      EXPECT_LT(bytes.read, bytes.whole / 3);
      RecordProperty(std::format("{}_{}_body_bytes", nested ? "child" : "root", warm ? "warm" : "cold"),
                     std::to_string(bytes.read));
    }
  }
}

TEST_P(DictionaryReadsTest, TypoListsAndSampledSplitsShareWaves) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  for (bool nested : {false, true}) {
    SCOPED_TRACE(nested);
    CollectionHelper collection(node, nested ? "nested" : "flat");
    auto title = nested ? "items.title_un" : "title_un";
    auto body = nested ? "items.body_un" : "body_un";
    if (nested) {
      SchemaBuilder schema;
      schema.field("items").type = api::FieldDef::FieldClass::NESTED;
      schema.field(title).parent = "_un";
      schema.field(body).parent = "_un";
      schema.set(collection.collection());
    }
    auto writer = collection.getIndexWriter();
    writer->setAutomaticMerges(false);
    std::vector<std::string> deletes;
    for (int seg = 0; seg < 3; ++seg) {
      CollectionHelper::UpdateBuilder input;
      for (int i = 0; i < 600; ++i) {
        auto id = std::format("{}-{}", seg, i);
        if (i == 1) deletes.push_back(id);
        auto text = std::string(i % 2 == 0 ? "station" : "sattions");
        if (i < 300) text += " red fox";
        if (i >= 580) text += " redf fence ox";
        // Keep the tested lists away from the chunks warmed by dictionary and norm reads.
        constexpr std::string_view gaps[] = {"alpha", "golf", "sept", "winter"};
        for (auto gap : gaps) for (int j = 0; j < 64; ++j) {
          if ((i + j) % 5) text += std::format(" {}{:02}", gap, j);
        }
        auto doc = nested ? std::format(R"({{"id":"{}","items":[{{"title_un":"{}","body_un":"{}"}}]}})", id, text, text)
                          : std::format(R"({{"id":"{}","title_un":"{}","body_un":"{}"}})", id, text, text);
        input.addRaw([&](auto& out, auto& mr) { EXPECT_TRUE(api::read_json(out, doc, mr)); });
      }
      input.commit(false);
      ASSERT_TRUE(collection.submit(input).success);
    }
    ASSERT_TRUE(collection.deleteByIds(deletes, UpdateMessage::COMMIT).success);
    auto snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    std::shared_ptr<Directory> source(writer, &writer->dir);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    ASSERT_EQ(3u, direct->segments().size());

    for (bool split : {false, true}) for (bool scored : {false, true}) {
      SCOPED_TRACE(std::format("split={} scored={}", split, scored));
      auto counts = counters();
      StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
      auto cached = std::make_shared<IndexReader>(dir, snapshot);
      counts->discardUnpinned();
      auto search = [&](auto reader, std::vector<std::string>& explain) {
        auto req = localReq(collection.getSearchEngine());
        req->reader = std::move(reader);
        req->resolvedFields = &explain;
        if (nested && !scored) req->setReadPinLimit(4 << 20);
        auto& q = req->topDocs("q").fields({"id"}).getScores(scored).countLimit().limit(-1);
        if (!scored) qb::sort(q, "id", qb::ASC);
        EXPECT_TRUE(api::read_json(q.rawQuery(), std::format(R"({{"instant_query":{{"q":"{} ",
          "fields":["{}","{}"],"typos":{},"relax":{{"typos_below":"always","max_missing":0}}}}}})",
          split ? "redfox" : "sattion", title, body, split ? "false" : "true"), req->mr));
        req->execute(-2);
        return req;
      };
      std::vector<std::string> expectedNotes, actualNotes;
      auto expected = search(direct, expectedNotes);
      ASSERT_OK(expected);
      EXPECT_GT(expected->getMatchCount("q"), 0);
      using Event = TermReadResolver::WaveEvent;
      int waves = 0, skipped = 0;
      std::set<PartKind> parts;
      std::set<std::pair<std::string, size_t>> recipients;
      auto observe = [&](const Event& event) {
        if (event.phase != Event::Phase::SEALED) return;
        bool chosen = false;
        for (const auto& r : event.recipients) {
          auto kind = event.frontier[r.slot].range.kind();
          if (!r.term || (kind != PartKind::DOCS && kind != PartKind::POSITIONS)) continue;
          auto term = *r.term;
          if (term == "redf" || term == "ox") ++skipped;
          if (split ? term == "red" || term == "fox" : term == "station" || term == "sattions") {
            chosen = true;
            parts.insert(kind);
            recipients.emplace(r.field, r.segment);
          }
        }
        waves += chosen;
      };
      TermReadResolver::Observer observer(observe);
      auto* previous = TermReadResolver::setObserverForTests(&observer);
      auto reset = scope_guard([&] { TermReadResolver::setObserverForTests(previous); });
      auto actual = search(cached, actualNotes);
      ASSERT_OK(actual);
      EXPECT_EQ(hits(*expected), hits(*actual));
      EXPECT_EQ(expectedNotes, actualNotes);
      EXPECT_EQ(6u, recipients.size());
      EXPECT_TRUE(parts.contains(PartKind::DOCS));
      if (split) {
        EXPECT_TRUE(parts.contains(PartKind::POSITIONS));
      }
      EXPECT_EQ(0, skipped);
      RecordProperty(std::format("{}_{}_{}_waves", nested ? "nested" : "root", split ? "split" : "typo",
                                 scored ? "scored" : "unscored"), std::to_string(waves));
      EXPECT_LE(waves, split ? 1 : 2);
    }
  }
}

TEST_P(DictionaryReadsTest, SplitSamplesBindOnlyPossibleSegments) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  CollectionHelper collection(node);
  auto writer = collection.getIndexWriter();
  writer->setAutomaticMerges(false);
  std::string manyReds;
  for (int i = 0; i < 240; ++i) manyReds += "red ";
  for (int seg = 0; seg < 3; ++seg) {
    std::vector<Doc> docs;
    for (int i = 0; i < 48; ++i) {
      auto doc = flatdoc("id", std::format("{}-{}", seg, i), "body_un", seg == 1 ? manyReds : "red fox");
      if (seg == 0) doc.push_back(flatdoc("tag_s", "keep").front());
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(3u, direct->segments().size());
  MemPool pool;
  std::string blockedFile;
  field_parts::Slice blockedDocs, blockedPositions;
  std::string outsideFile;
  field_parts::Slice outsidePositions;
  for (auto& segment : direct->segments()) {
    auto& postings = segment.postingsReader();
    auto& field = *postings.fieldInfo("body_un");
    TermsEnum terms(pool, postings, field);
    if (terms.seek("fox")) {
      if (!postings.fieldInfo("tag_s")) {
        TermsEnum::PostingsFacts facts;
        terms.postingsFacts(facts);
        outsidePositions = facts.positions;
        outsideFile = Postings::getIndexFileName(postings.core().segmentName(), outsidePositions.location.filenum());
      }
      continue;
    }
    ASSERT_TRUE(terms.seek("red"));
    TermsEnum::PostingsFacts facts;
    terms.postingsFacts(facts);
    blockedFile = std::string(postings.core().segmentName());
    blockedDocs = facts.docs;
    blockedPositions = facts.positions;
  }
  ASSERT_GT(blockedPositions.bytes, blockedDocs.bytes);
  ASSERT_GT(outsidePositions.bytes, 0u);
  auto search = [&](auto reader) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = std::move(reader);
    auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(10);
    EXPECT_TRUE(api::read_json(q.rawQuery(), R"({"boolean":{"required":[
      {"instant_query":{"q":"redfox ","fields":["body_un"],"typos":false,
                        "relax":{"max_missing":0}}}],"filter":["tag_s:keep"]}})", req->mr));
    req->execute(false);
    return req;
  };
  auto expected = search(direct);
  ASSERT_OK(expected);
  ASSERT_EQ(48, expected->getMatchCount("q"));

  auto counts = counters();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto fileFor = [&](const field_parts::Slice& part) { return Postings::getIndexFileName(blockedFile, part.location.filenum()); };
  const auto docsFile = fileFor(blockedDocs);
  const auto posFile = fileFor(blockedPositions);
  int missedSegmentReads = 0;
  bool sampledOutsideFilter = false;
  counts->observeChecks([&](std::string_view name, ReadExtent extent, PartKind kind) {
    auto overlaps = [&](const field_parts::Slice& part) {
      return extent.offset() < part.end().offset() && extent.end() > part.location.offset();
    };
    if ((kind == PartKind::DOCS && name == docsFile && overlaps(blockedDocs))
        || (kind == PartKind::POSITIONS && name == posFile && overlaps(blockedPositions))) {
      ++missedSegmentReads;
      throw FileIOException("split cannot match in this segment");
    }
    if (kind == PartKind::POSITIONS && name == outsideFile && overlaps(outsidePositions)) {
      sampledOutsideFilter = true;
    }
  });
  counts->discardUnpinned();
  auto actual = search(cached);
  ASSERT_OK(actual);
  EXPECT_EQ(hits(*expected), hits(*actual));
  EXPECT_EQ(48, actual->getMatchCount("q"));
  EXPECT_EQ(0, missedSegmentReads);
  EXPECT_TRUE(sampledOutsideFilter);
}

TEST_P(DictionaryReadsTest, FrequencyAndWitnessEntryPointsReadWindows) {
  CollectionHelper collection;
  auto writer = collection.getIndexWriter();
  writer->setMergeFactor(100);
  std::vector<std::string> deletes;
  for (int segment = 0; segment < SEGMENTS; ++segment) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1000; ++i) {
      auto id = std::format("{}-{}", segment, i);
      std::vector<std::string> tags{sku(10 * i, segment)};
      if (i < 40 && segment != SEGMENTS - 1) tags.emplace_back("5555a");
      if (i >= 20 && i < 50) tags.emplace_back("5555b");
      if (i == 0 || i == 2) tags.emplace_back("6666a");
      if (i == 0) tags.emplace_back("7777a");
      if (i < 2) deletes.push_back(id);
      docs.push_back(flatdoc("id", id, "skus_ss", tags));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(collection.deleteByIds(deletes, UpdateMessage::COMMIT).success);
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto counts = counters();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  FilterCache cache({.minSegmentDocs = 0, .admissionThreshold = 1});
  ASSERT_TRUE(cache.onReaderPublished(reader));
  auto previous = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(previous); });
  DictionaryBytes bytes(reader, "skus_ss");
  counts->observeRounds([&](auto ranges) { bytes.observe(ranges); });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  PrefixQuery heavy("skus_ss", "5555"), witness("skus_ss", "6666"), deleted("skus_ss", "7777");
  auto check = [&](auto run) {
    counts->discardUnpinned();
    bytes.read = 0;
    TestReadScope reads;
    MemPool pool;
    auto uses = std::make_shared<FilterCache::UseRegistry>(&cache, reader);
    Query::Context context(pool, reader, {}, nullptr, {}, uses);
    run(context);
    EXPECT_GT(bytes.read, 0u);
    EXPECT_LT(bytes.read, bytes.whole / 4);
  };
  check([&](auto& context) {
    EXPECT_EQ(true, heavy.termWitness(context));
  });
  check([&](auto& context) {
    std::set<std::string> names;
    auto collect = [&](std::string_view term) { names.emplace(term); };
    EXPECT_TRUE(heavy.findsAnyTerm(context, collect));
    EXPECT_EQ((std::set<std::string>{"5555a", "5555b"}), names);
  });
  check([&](auto& context) {
    auto fields = std::array{heavy.declareFrequency(context), witness.declareFrequency(context),
                             deleted.declareFrequency(context)};
    oneapi::tbb::task_arena arena(4);
    FanoutScope tasks(&arena, FanoutPolicy::EVERY);
    ASSERT_TRUE(PrefixFrequency::collect(fields, &tasks));
    EXPECT_EQ(240, fields.front().statistics().sum);
    EXPECT_EQ(8, fields[1].statistics().sum);
  });
  check([&](auto& context) {
    auto admitted = heavy.declareFrequency(context);
    ASSERT_TRUE(PrefixFrequency::collect(std::span(&admitted, 1)));
    auto afterCollect = bytes.read;
    EXPECT_GT(admitted.estimate(), 0);
    EXPECT_GT(bytes.read, afterCollect);
  });
  check([&](auto& context) {
    auto admitted = witness.declareFrequency(context);
    ASSERT_TRUE(PrefixFrequency::collect(std::span(&admitted, 1)));
    auto afterCollect = bytes.read;
    EXPECT_FALSE(admitted.atMost(0));
    EXPECT_GT(bytes.read, afterCollect);
  });
  check([&](auto& context) {
    auto admitted = deleted.declareFrequency(context);
    ASSERT_TRUE(PrefixFrequency::collect(std::span(&admitted, 1)));
    SkipStatsScope work;
    EXPECT_TRUE(admitted.atMost(0));
    EXPECT_EQ(1, SkipStats::termScanBindings);
    for (const auto& segment : admitted.segments()) EXPECT_EQ(0, segment.exact);
  });
}

TEST_P(DictionaryReadsTest, ScoredRewriteUsesWindowsInProofExcludedSegments) {
  CollectionHelper collection;
  auto writer = collection.getIndexWriter();
  writer->setMergeFactor(100);
  for (int segment = 0; segment < 2; ++segment) {
    std::vector<Doc> docs;
    for (int i = 0; i < 900; ++i) {
      auto gate = i == 0 ? "a" : i == 1 && segment == 0 ? "m" : "z";
      auto doc = flatdoc("id", std::format("{}-{}", segment, i), "gate_s", gate,
                         "sku_s", i == 1 ? (segment == 0 ? "nI" : "Ni") : sku(i, segment));
      if (segment == 0 && i == 0) doc.push_back(flatdoc("sparse_s", "present").front());
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto counts = counters();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  ASSERT_EQ(2u, reader.segments().size());
  for (const auto& segment : reader.segments()) ASSERT_FALSE(segment.hasTermMembership());
  auto previous = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(previous); });
  counts->discardUnpinned();
  TestReadScope reads;
  MemPool pool;
  std::optional<TermFactsCache> facts;
  Query::PlanningContext planning(pool, reader);
  planning.sharedTermFacts = &facts;
  automaton::Budget budget;
  auto dfa = automaton::compileWildcard("NI", budget, nullptr, true);
  ASSERT_EQ(automaton::ByteDfaKind::NORMAL, dfa.view().classify());
  AutomatonQuery variant("sku_s", AutomatonQuery::Kind::MATCH, true, "NI", dfa.view(),
                         automaton::ByteDfaKind::NORMAL, {}, {});
  TermQuery gate("gate_s", "m");
  Query* required[] = {&gate};
  Query* optional[] = {&variant};
  BooleanQuery query(required, optional, {}, {});
  query.validateLogical(planning);
  ReadDeclarer projection(std::pmr::new_delete_resource());
  projection.root(query, planning, Query::NEED_SCORES);
  auto* mask = planning.pruning->findMask(query, planning);
  ASSERT_TRUE(mask && mask->consumers().all());
  TermFactsCache* caches[] = {&facts.value()};
  TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, nullptr, &projection);
  ASSERT_FALSE(mask->catalogRestricted());
  ASSERT_FALSE(mask->test(1)); // Exact term evidence settled the root before weight entry.
  ASSERT_TRUE(mask->test(0));
  ASSERT_TRUE(variant.dictionaryCover());
  const auto& variants = *facts->getCachedFieldInfo("sku_s");
  EXPECT_NE(nullptr, variants.dictionaryView(1, {}, &variant));
  auto& postings = reader.segments()[1].postingsReader();
  auto body = postings.fieldInfo("sku_s")->terms()->dictionaryBlocks();
  auto file = Postings::getIndexFileName(postings.core().segmentName(), body.location.filenum());
  int whole = 0;
  counts->observeChecks([&](std::string_view name, ReadExtent extent, PartKind kind) {
    if (kind == PartKind::TERM_BLOCKS && name == file && extent.offset() == body.location.offset()
        && extent.length() == body.bytes) ++whole;
  });
  auto clear = scope_guard([&] { counts->observeChecks({}); });
  google::protobuf::Arena arena;
  auto* context = Query::Context::create(&arena, planning);
  auto checking = std::exchange(Query::verifyReadDeclarationsForTests, true);
  auto reset = scope_guard([&] { Query::verifyReadDeclarationsForTests = checking; });
  ReadVerification verification(false);
  verification.root(query, planning, Query::NEED_SCORES);
  auto* weight = context->createRootWeight(query, Query::NEED_SCORES);
#ifndef NDEBUG
  EXPECT_GT(verification.countsFor(QueryKind::AUTOMATON).lookupsChecked, 0u);
#endif
  EXPECT_TRUE(weight->provenEmpty(reader.segments()[1]));
  EXPECT_EQ(0, whole);
  auto& sparse = *facts->getCachedFieldInfo("sparse_s");
  facts->bindDictionaries(sparse);
  auto binding = facts->bindDictionaryScan(sparse, {{"present", "present"}, {}});
  EXPECT_NE(nullptr, binding.at(0));
  EXPECT_EQ(nullptr, binding.at(1));
}

INSTANTIATE_TEST_SUITE_P(Engines, DictionaryReadsTest, ::testing::Bool());

} // namespace
