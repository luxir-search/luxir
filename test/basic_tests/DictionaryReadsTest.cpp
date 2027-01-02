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
#include "luxir/query/TermRangeQuery.h"
#include "luxir/query/TermReadResolver.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/automaton/WildcardCompiler.h"

#include <functional>
#include <random>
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

TEST_P(DictionaryReadsTest, PhrasePrefixAndFuzzyWindowsIncludePrunedSegments) {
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
  for (bool fuzzy : {false, true}) {
    SCOPED_TRACE(fuzzy);
    auto search = [&](auto reader) {
      auto req = localReq(collection.getSearchEngine());
      req->reader = std::move(reader);
      auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(-1);
      if (fuzzy) q.fuzzyQuery("body_w", "apple0x1", 2, 7, 50);
      else qb::setQuery(q, qb::matchPhrasePrefix(req->mr, "body_w", "apricot ban"));
      auto leaf = q.rawQuery();
      qb::setQuery(q, qb::boolean(req->mr, {leaf}, {}, {}, {qb::match(req->mr, "id", "0-1")}));
      req->execute(false);
      return req;
    };
    auto expected = search(direct);
    ASSERT_OK(expected);
    ASSERT_EQ(1, expected->getMatchCount("q"));
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    DictionaryBytes bytes(*cached, "body_w");
    counts->discardUnpinned();
    counts->observeRounds([&](auto ranges) { bytes.observe(ranges); });
    using Event = TermReadResolver::WaveEvent;
    std::set<size_t> windowSegments;
    auto observe = [&](const Event& event) {
      if (event.phase != Event::Phase::SEALED) return;
      for (const auto& r : event.recipients) {
        if (r.field == "body_w" && !r.term && event.frontier[r.slot].range.kind() == PartKind::TERM_BLOCKS) {
          windowSegments.insert(r.segment);
        }
      }
    };
    TermReadResolver::Observer observer(observe);
    auto* old = TermReadResolver::setObserverForTests(&observer);
    auto reset = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
    auto actual = search(cached);
    ASSERT_OK(actual);
    EXPECT_EQ(hits(*expected), hits(*actual));
    EXPECT_GT(windowSegments.size(), 1u);
    EXPECT_GT(bytes.read, 0u);
    EXPECT_LT(bytes.read, bytes.whole / 4);
    RecordProperty(fuzzy ? "fuzzy_window_bytes" : "phrase_window_bytes", std::to_string(bytes.read));
    RecordProperty("whole_dictionary_bytes", std::to_string(bytes.whole));
  }
}

TEST_P(DictionaryReadsTest, DocsSpansAndSingleListWitnesses) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  config.search.read_ahead_max_bytes = 1; // Zero means unlimited.
  LuxirNode noAdvice(config);
  CollectionHelper collection(node);
  auto writer = collection.getIndexWriter();
  writer->setAutomaticMerges(false);
  std::vector<std::string> deletes;
  std::vector<std::string> filler;
  for (int i = 0; i < 60; ++i) filler.push_back(std::format("amiddle{:02}", i));
  for (int i = 0; i < 60; ++i) filler.push_back(std::format("zbig{:02}", i));
  constexpr int LEAVES = 2;
  for (int seg = 0; seg < LEAVES; ++seg) {
    std::vector<Doc> docs;
    for (int i = 0; i < 3072; ++i) {
      auto id = std::format("{}-{}", seg, i);
      std::vector<std::string> tags;
      for (int j = 0; j < (int)filler.size(); ++j) {
        if ((i + j) % 5) tags.push_back(filler[(size_t)j]);
      }
      if (i < 180 && i % 5 < 2) tags.emplace_back("aaz");
      if (i >= 300 && i < 641) tags.emplace_back("axz");
      if (i < 43) tags.emplace_back("AAZ");
      if (i >= 1450 && i < 1482) tags.emplace_back("zzend");
      if (i == 121) tags.emplace_back("pulse");
      if (i < 2) tags.emplace_back("dead");
      if (i == 0 || i == 4) tags.emplace_back("live");
      if (seg == 0 && i == 124) tags.emplace_back("zptail");
      if (i % 2 == 0) tags.push_back(std::format("spad{:05}", i));
      if (i < 3) deletes.push_back(id);
      std::string body;
      for (const auto& tag : tags) {
        body += tag;
        body += ' ';
      }
      docs.push_back(flatdoc("id", id, "tag_ss", tags, "other_un", body));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(collection.deleteByIds(deletes, UpdateMessage::COMMIT).success);
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ((size_t)LEAVES, direct->segments().size());
  uint64_t whole = 0;
  for (auto& segment : direct->segments()) {
    for (const auto& run : segment.postingsReader().fieldInfo("tag_ss")->terms()->runs) whole += run.docs.bytes;
  }
  auto bytesOf = [&](std::span<const std::string_view> keys) {
    MemPool scratch;
    uint64_t bytes = 0;
    for (auto& segment : direct->segments()) {
      auto& postings = segment.postingsReader();
      TermsEnum terms(scratch, postings, *postings.fieldInfo("tag_ss"));
      for (auto key : keys) {
        EXPECT_TRUE(terms.seek(key));
        TermsEnum::PostingsFacts facts;
        terms.postingsFacts(facts);
        bytes += facts.docs.bytes;
      }
    }
    return bytes;
  };
  const ScanCase scans[] = {
    {"prefix", "tag_ss", [](auto& q, auto&) { q.prefixQuery("tag_ss", "aa"); }},
    {"exclusive", "tag_ss", [](auto& q, auto& mr) {
      qb::setQuery(q, qb::range(mr, "tag_ss", nullptr, qb::valStr(mr, "AAZ"), nullptr, qb::valStr(mr, "amiddle00")));
    }},
    {"open", "tag_ss", [](auto& q, auto& mr) {
      qb::setQuery(q, qb::range(mr, "tag_ss", nullptr, qb::valStr(mr, "zbig59"), nullptr, nullptr));
    }},
    {"case", "tag_ss", [](auto& q, auto&) {
      q.prefixQuery("tag_ss", "Aa");
      std::get<api::PrefixQuery>(q.rawQuery().kind).case_insensitive = true;
    }},
    {"wildcard", "tag_ss", [](auto& q, auto&) { q.wildcardQuery("tag_ss", "a*z"); }},
    {"pulse", "tag_ss", [](auto& q, auto&) { q.prefixQuery("tag_ss", "pulse"); }},
    {"capped", "tag_ss", [](auto& q, auto&) { q.prefixQuery("tag_ss", "a", 1); }},
    {"cover", "tag_ss", [](auto& q, auto&) { q.regexQuery("tag_ss", "aaz|zzend"); }},
  };
  using namespace std::string_view_literals;
  auto aa = bytesOf(std::array{"aaz"sv});
  ASSERT_GT(aa, (uint64_t)LEAVES);
  std::vector<std::string_view> prefixed{"aaz", "axz"};
  prefixed.insert(prefixed.end(), filler.begin(), filler.begin() + 60);
  auto expectedBytes = std::array{aa, aa, bytesOf(std::array{"zzend"sv}), bytesOf(std::array{"AAZ"sv, "aaz"sv}),
                                  bytesOf(std::array{"aaz"sv, "axz"sv}), (uint64_t)0, bytesOf(prefixed),
                                  bytesOf(std::array{"aaz"sv, "zzend"sv})};
  auto dictionaryFloor = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restoreFloor = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(dictionaryFloor); });
  for (size_t i = 0; i < std::size(scans); ++i) {
    const auto& scan = scans[i];
    SCOPED_TRACE(scan.name);
    auto search = [&](SearchEngine& engine, auto reader, uint64_t cap, bool parallel) {
      auto req = localReq(engine);
      req->reader = std::move(reader);
      if (cap) req->setReadPinLimit(cap);
      auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(-1);
      scan.build(q, req->mr);
      req->execute(parallel);
      return req;
    };
    auto expected = search(collection.getSearchEngine(), direct, 0, false);
    ASSERT_OK(expected);
    ASSERT_GT(expected->getMatchCount("q"), 0);
    uint64_t narrowPeak = 0;
    for (bool advise : {true, false}) {
      auto counts = counters();
      StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
      auto cached = std::make_shared<IndexReader>(dir, snapshot);
      counts->discardUnpinned();
      uint64_t bytes = 0;
      int rounds = 0;
      std::set<std::tuple<std::string, uint64_t, uint64_t>> docsChecks;
      std::vector<uint64_t> advised;
      counts->observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
        if (kind == PartKind::DOCS && docsChecks.emplace(file, extent.offset(), extent.length()).second) {
          bytes += extent.length();
        }
      });
      counts->observeRounds([&](auto ranges) {
        rounds += std::ranges::count(ranges, PartKind::DOCS, &cache::CacheRead::kind) != 0;
      });
      counts->observeAdvice([&](auto ranges) {
        for (auto& read : ranges) if (read.kind == PartKind::DOCS) advised.push_back(read.extent.length());
      });
      auto& engine = advise ? collection.getSearchEngine() : noAdvice.getSearchEngine();
      auto actual = search(engine, cached, 0, advise);
      ASSERT_OK(actual);
      EXPECT_EQ(hits(*expected), hits(*actual));
      EXPECT_EQ(expected->getMatchCount("q"), actual->getMatchCount("q"));
      EXPECT_EQ(expectedBytes[i], bytes);
      auto waits = counts->readCounts().pendingDocsRounds;
      EXPECT_LE(rounds, expectedBytes[i] ? LEAVES : 0);
      EXPECT_LE(waits, (uint64_t)rounds);
      if (advise && expectedBytes[i]) {
        EXPECT_TRUE(std::ranges::is_sorted(advised));
      } else {
        EXPECT_TRUE(advised.empty());
      }
      RecordProperty(std::format("{}_{}_docs_bytes", scan.name, advise ? "advised" : "demand"), std::to_string(bytes));
      RecordProperty(std::format("{}_{}_docs_waits", scan.name, advise ? "advised" : "demand"), std::to_string(waits));
      narrowPeak = std::max(narrowPeak, actual->readPinnedPeak());
    }
    if (i != 0) continue;
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    uint64_t bytes = 0;
    counts->observeRounds([&](auto ranges) {
      for (auto& read : ranges) if (read.kind == PartKind::DOCS) bytes += read.extent.length();
    });
    counts->discardUnpinned();
    auto disabled = std::exchange(TermReadResolver::disableDictionariesForTests, true);
    auto restore = scope_guard([&] { TermReadResolver::disableDictionariesForTests = disabled; });
    auto legacy = search(noAdvice.getSearchEngine(), cached, 0, false);
    ASSERT_OK(legacy);
    EXPECT_EQ(hits(*expected), hits(*legacy));
    EXPECT_EQ(whole, bytes);
    RecordProperty("legacy_docs_bytes", std::to_string(bytes));
    RecordProperty("legacy_docs_waits", std::to_string(counts->readCounts().pendingDocsRounds));
    auto cap = narrowPeak + 2 * minCacheChunk(); // Enough for dictionary guards as well as the lists.
    ASSERT_LT(cap, legacy->readPinnedPeak());
    EXPECT_EQ("request_pin_limit_exceeded", search(noAdvice.getSearchEngine(), cached, cap, false)->errorCode());
    TermReadResolver::disableDictionariesForTests = disabled;
    ASSERT_OK(search(noAdvice.getSearchEngine(), cached, cap, false));
  }

  {
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    std::minstd_rand rng(20);
    for (int i = 0; i < 6; ++i) {
      auto suffix = std::format("{:02}", rng() % 60);
      bool folded = i % 2 != 0;
      auto search = [&](auto reader) {
        auto req = localReq(collection.getSearchEngine());
        req->reader = std::move(reader);
        auto add = [&](auto op) -> auto& { return req->topDocs(op).fields({"id", "_score_"}).countLimit().limit(12); };
        auto& p = add("prefix").prefixQuery("tag_ss", (folded ? "AMIDDLE" : "amiddle") + suffix.substr(0, 1));
        std::get<api::PrefixQuery>(p.rawQuery().kind).case_insensitive = folded;
        auto& w = add("wildcard").wildcardQuery("tag_ss", (folded ? "A*" : "a*") + suffix.substr(1));
        std::get<api::WildcardQuery>(w.rawQuery().kind).case_insensitive = folded;
        qb::setQuery(add("range"), qb::range(req->mr, "tag_ss", nullptr, qb::valStr(req->mr, folded ? "AAZ" : "aaz"),
                                           nullptr, qb::valStr(req->mr, "amiddle" + suffix)));
        req->execute(folded);
        return req;
      };
      auto expected = search(direct);
      auto actual = search(cached);
      ASSERT_OK(expected);
      ASSERT_OK(actual);
      for (auto op : {"prefix", "wildcard", "range"}) {
        EXPECT_EQ(hits(*expected, op), hits(*actual, op));
        EXPECT_EQ(expected->getMatchCount(op), actual->getMatchCount(op));
      }
    }
  }

  {
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    IndexReader cached(dir, snapshot);
    counts->discardUnpinned();
    TestReadScope reads;
    MemPool pool;
    Query::Context context(pool, cached);
    auto& unused = cached.segments().front().postingsReader();
    auto unusedRun = unused.fieldInfo("tag_ss")->terms()->runs.front().docs;
    auto unusedFile = Postings::getIndexFileName(unused.core().segmentName(), unusedRun.location.filenum());
    int refused = 0;
    bool refuseDemand = false;
    counts->observeChecks([&](std::string_view name, ReadExtent extent, PartKind kind) {
      if (kind == PartKind::DOCS && refuseDemand) throw FileIOException("required DOCS read");
      if (kind == PartKind::DOCS && name == unusedFile
          && extent.offset() >= unusedRun.location.offset() && extent.end() <= unusedRun.end().offset()) {
        ++refused;
        throw FileIOException("unused DOCS advice");
      }
    });
    int advice = 0;
    counts->observeAdvice([&](auto ranges) {
      advice += std::ranges::count(ranges, PartKind::DOCS, &cache::CacheRead::kind);
    });
    PrefixQuery tags("tag_ss", "zz"), other("other_un", "zz");
    auto* weight = tags.buildWeight(context, 0);
    ASSERT_NE(nullptr, other.buildWeight(context, 0));
    EXPECT_EQ(1, refused);
    EXPECT_EQ(2 * LEAVES - 1, advice);
    auto& segment = cached.segments().back();
    refuseDemand = true;
    EXPECT_THROW(weight->createScorer(pool, segment), FileIOException);
    refuseDemand = false;
    auto gather = [&] {
      auto* scorer = weight->createScorer(pool, segment);
      EXPECT_NE(nullptr, scorer);
      std::vector<int32_t> docs;
      if (scorer) for (auto doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) docs.push_back(doc);
      return docs;
    };
    auto first = gather();
    EXPECT_FALSE(first.empty());
    weight->releaseSegmentState(segment);
    EXPECT_EQ(first, gather());
    EXPECT_EQ(1, refused);
  }

  auto counts = counters();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  IndexReader cached(dir, snapshot);
  MemPool scratch;
  uint64_t checked = 0;
  counts->observeChecks([&](auto, auto extent, PartKind kind) {
    if (kind == PartKind::DOCS) checked += extent.length();
  });
  for (bool single : {false, true}) {
    counts->discardUnpinned();
    auto before = counts->readCounts().pendingDocsRounds;
    checked = 0;
    TestReadScope reads;
    TermFactsCache cache(scratch, cached);
    for (auto& segment : cached.segments()) {
      auto& postings = segment.postingsReader();
      auto& field = *postings.fieldInfo("tag_ss");
      TermsEnum terms(scratch, postings, field);
      ASSERT_EQ(3, segment.numDeletes());
      for (auto key : {"dead"sv, "live"sv}) {
        ASSERT_TRUE(terms.seek(key));
        if (single) EXPECT_EQ(key == "live", cache.hasLivePosting(segment, field, terms, segment.numDeletes()));
        else terms.docsState();
      }
    }
    EXPECT_EQ(single ? bytesOf(std::array{"dead"sv, "live"sv}) : whole, checked);
    auto waits = counts->readCounts().pendingDocsRounds - before;
    RecordProperty(single ? "witness_docs_bytes" : "legacy_witness_docs_bytes", std::to_string(checked));
    RecordProperty(single ? "witness_docs_waits" : "legacy_witness_docs_waits", std::to_string(waits));
  }

  auto limitError = [&](IndexReader& reader, MultiTermLimits limits) -> std::string {
    TestReadScope reads;
    MultiTermBudget budget(limits);
    MemPool pool;
    Query::Context context(pool, reader, {&budget});
    PrefixQuery query("tag_ss", "a");
    auto* weight = query.buildWeight(context, 0);
    try {
      weight->createScorer(pool, reader.segments().front());
    } catch (const ResourceExhaustedError& error) {
      return std::string(error.code);
    }
    return {};
  };
  for (auto limits : {MultiTermLimits{.maxExpansions = 1}, MultiTermLimits{.maxTermsExamined = 1}}) {
    auto error = limitError(*direct, limits);
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(error, limitError(cached, limits));
  }

  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(collection.submit(merge.commit(true, 1)).success);
  auto merged = *writer->snapshots.snapshot();
  merged.openCores.clear();
  auto mergedDirect = std::make_shared<IndexReader>(*source, merged);
  ASSERT_EQ(1u, mergedDirect->segments().size());
  auto& postings = mergedDirect->segments().front().postingsReader();
  auto& field = *postings.fieldInfo("other_un");
  auto runs = field.terms()->runs;
  ASSERT_GT(runs.size(), 1u);
  TermsEnum terms(scratch, postings, field);
  int64_t boundary = runs[runs.size() / 2].firstTermOrd;
  terms.seekOrd(boundary - 2);
  auto lower = std::string((std::string_view)terms.term());
  terms.seekOrd(boundary + 1);
  auto upper = std::string((std::string_view)terms.term());
  auto searchMerged = [&](auto reader) {
    auto req = localReq(noAdvice.getSearchEngine());
    req->reader = std::move(reader);
    auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(-1);
    qb::setQuery(q, qb::range(req->mr, "other_un",
        qb::valStr(req->mr, lower), nullptr, qb::valStr(req->mr, upper), nullptr));
    req->execute(false);
    return req;
  };
  auto expected = searchMerged(mergedDirect);
  ASSERT_OK(expected);
  auto mergedCounts = counters();
  StrictDirectory mergedDir(source, mergedCounts, StrictWholeFiles::DENY);
  auto mergedCached = std::make_shared<IndexReader>(mergedDir, merged);
  mergedCounts->discardUnpinned();
  int docsRounds = 0, docsSpans = 0;
  uint64_t mergedBytes = 0;
  mergedCounts->observeRounds([&](auto ranges) {
    int n = 0;
    for (auto& read : ranges) if (read.kind == PartKind::DOCS) {
      ++n;
      mergedBytes += read.extent.length();
    }
    docsRounds += n != 0;
    docsSpans += n;
  });
  auto actual = searchMerged(mergedCached);
  ASSERT_OK(actual);
  EXPECT_EQ(hits(*expected), hits(*actual));
  EXPECT_EQ(1, docsRounds);
  EXPECT_EQ(2, docsSpans);
  RecordProperty("merged_docs_bytes", std::to_string(mergedBytes));
  RecordProperty("merged_docs_waits", std::to_string(mergedCounts->readCounts().pendingDocsRounds));

  if (!GetParam()) return;
  // Warm the cover hulls. The last run has the pulse-only match as well as
  // non-matching DOCS in its guard. An earlier run holds the first live list.
  auto& mergedSegment = mergedCached->segments().front();
  auto& mergedPostings = mergedSegment.postingsReader();
  const auto& mergedField = *mergedPostings.fieldInfo("other_un");
  {
    TestReadScope reads;
    for (const auto& run : mergedField.terms()->runs) {
      if (run.docs.bytes) currentReadScope()->pin(mergedPostings.core().part(run.docs, PartKind::DOCS).whole());
    }
  }
  ASSERT_TRUE(terms.seek("zptail"));
  ASSERT_EQ(1, terms.docFreq());
  ASSERT_EQ(&runs.back(), &terms.dictionaryRun());
  ASSERT_TRUE(terms.seek("aaz"));
  ASSERT_NE(&runs.back(), &terms.dictionaryRun());
  auto failRun = [&](const field_parts::TermRun& run) {
    auto file = Postings::getIndexFileName(mergedPostings.core().segmentName(), run.docs.location.filenum());
    mergedCounts->observeChecks([file, part = run.docs](std::string_view name, ReadExtent extent, PartKind kind) {
      if (kind == PartKind::DOCS && name == file && extent.offset() < part.end().offset()
          && extent.end() > part.location.offset()) throw FileIOException("unreached DOCS run");
    });
  };
  failRun(mergedField.terms()->runs.back());
  auto guarded = localReq(collection.getSearchEngine());
  guarded->reader = mergedCached;
  guarded->topDocs("q").regexQuery("other_un", "aaz|zptail").countLimit();
  guarded->execute(false);
  ASSERT_OK(guarded);
  EXPECT_GT(guarded->getMatchCount("q"), 1);

  failRun(mergedField.terms()->runs[runs.size() / 2]);
  TestReadScope reads;
  MultiTermBudget budget({.maxExpansions = 1});
  Query::Context context(scratch, *mergedCached, {&budget});
  TermRangeQuery query("other_un", lower, true, upper, true);
  auto* weight = query.buildWeight(context, 0);
  try {
    weight->createScorer(scratch, mergedSegment);
    ADD_FAILURE() << "expected expansion limit";
  } catch (const ResourceExhaustedError& error) {
    EXPECT_EQ("too_many_expansions", error.code);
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

// A resident dictionary has no window that bounds the scan. A fixed beginning does.
TEST_P(DictionaryReadsTest, ResidentDictionaryKeepsDocsSpans) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  CollectionHelper collection(node);
  std::vector<Doc> docs;
  for (int i = 0; i < 3000; ++i) {
    std::vector<std::string> tags;
    for (int j = 0; j < 3; ++j) tags.push_back(std::format("pad{:05}", 3 * i + j));
    for (int j = 0; j < 100; ++j) if ((i + j) % 5) tags.push_back(std::format("big{:02}", j));
    if (i % 3 == 0) tags.emplace_back("aaz");
    if (i % 7 == 0) tags.emplace_back("AAZ");
    docs.push_back(flatdoc("id", std::to_string(i), "tag_ss", tags));
  }
  ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  const auto& terms = *direct->segments().front().postingsReader().fieldInfo("tag_ss")->terms();
  ASSERT_EQ(1u, terms.runs.size());
  for (std::string_view pattern : {"a*z", "*z"}) {
    SCOPED_TRACE(pattern);
    auto search = [&](auto reader) {
      auto req = localReq(collection.getSearchEngine());
      req->reader = std::move(reader);
      auto& q = req->topDocs("q").fields({"id"}).countLimit().limit(-1);
      q.wildcardQuery("tag_ss", pattern);
      req->execute(false);
      return req;
    };
    auto expected = search(direct);
    ASSERT_OK(expected);
    ASSERT_GE(expected->getMatchCount("q"), 1000);
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    counts->discardUnpinned();
    {
      TestReadScope reads;
      MemPool pool;
      Query::Context context(pool, *cached);
      context.bindDictionaries(*context.getCachedFieldInfo("tag_ss"));
    }
    uint64_t largest = 0;
    counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
      if (kind == PartKind::DOCS) largest = std::max(largest, extent.length());
    });
    auto actual = search(cached);
    ASSERT_OK(actual);
    EXPECT_EQ(hits(*expected), hits(*actual));
    ASSERT_GT(largest, 0u);
    if (pattern == "*z") EXPECT_EQ(terms.runs.front().docs.bytes, largest);
    else EXPECT_LT(largest, terms.runs.front().docs.bytes / 10);
  }
}

// The first segment answers whether the word is rare. The list of the other one is only a hint.
TEST_P(DictionaryReadsTest, UnusedLiveCountHintDoesNotFail) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  CollectionHelper collection(node);
  auto writer = collection.getIndexWriter();
  writer->setAutomaticMerges(false);
  // A word in more than a tenth of the texts is common: 150 to 230 of 1900 have to be counted.
  std::vector<std::string> deletes;
  for (int seg = 0; seg < 2; ++seg) {
    std::vector<Doc> docs;
    for (int i = 0; i < (seg ? 1300 : 600); ++i) {
      std::string body = i < (seg ? 20 : 210) ? "book" : "";
      if (seg ? i < 20 : i >= 540) deletes.push_back(std::format("{}-{}", seg, i));
      for (int j = 0; j < 96; ++j) if ((i + j) % 5) body += std::format(" a{:02} z{:02}", j, j);
      auto doc = flatdoc("id", std::format("{}-{}", seg, i), "body_un", body);
      if (seg == 0) doc.push_back(flatdoc("tag_s", "keep").front());
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(collection.deleteByIds(deletes, UpdateMessage::COMMIT).success);
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(2u, direct->segments().size());
  MemPool pool;
  auto& other = direct->segments()[1].postingsReader();
  TermsEnum terms(pool, other, *other.fieldInfo("body_un"));
  ASSERT_TRUE(terms.seek("book"));
  TermsEnum::PostingsFacts facts;
  terms.postingsFacts(facts);
  auto refusedFile = Postings::getIndexFileName(other.core().segmentName(), facts.docs.location.filenum());
  auto search = [&](auto reader) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = std::move(reader);
    auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(-1);
    EXPECT_TRUE(api::read_json(q.rawQuery(), R"({"boolean":{"required":[
      {"instant_query":{"q":"book ","fields":["body_un"],"typos":true,
                        "relax":{"typos_below":"always","max_missing":0}}}],"filter":["tag_s:keep"]}})", req->mr));
    req->execute(false);
    return req;
  };
  auto expected = search(direct);
  ASSERT_OK(expected);
  ASSERT_EQ(210, expected->getMatchCount("q"));
  auto counts = counters();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  int refused = 0;
  counts->observeChecks([&](std::string_view name, ReadExtent extent, PartKind kind) {
    if (kind == PartKind::DOCS && name == refusedFile && extent.offset() < facts.docs.end().offset()
        && extent.end() > facts.docs.location.offset()) {
      ++refused;
      throw FileIOException("a list that is not needed");
    }
  });
  counts->discardUnpinned();
  auto actual = search(cached);
  ASSERT_OK(actual);
  EXPECT_EQ(hits(*expected), hits(*actual));
  EXPECT_GT(refused, 0);
}

TEST_P(DictionaryReadsTest, TypoScreenAdvisesLiveWitnessesTogether) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  CollectionHelper collection(node);
  std::vector<std::string> candidates;
  for (int at : {2, 4}) for (char ch = 'a'; ch <= 'z'; ++ch) {
    if (ch == 'c') continue;
    auto term = std::string("ccccccc");
    term[(size_t)at] = ch;
    candidates.push_back(term);
  }
  std::vector<Doc> docs;
  for (int i = 0; i < 1800; ++i) {
    auto body = i < 100 ? candidates[(size_t)i / 2] : std::string();
    for (int j = 0; j < 96; ++j) {
      if ((i + j) % 5) body += std::format(" a{:02} z{:02}", j, j);
    }
    docs.push_back(flatdoc("id", std::to_string(i), "body_un", body));
  }
  ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(collection.deleteByIds({"100", "101", "102"}, UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  std::shared_ptr<Directory> source(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto counts = counters();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto search = [&](auto reader) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = std::move(reader);
    auto& q = req->topDocs("q").fields({"id", "_score_"}).countLimit().limit(10);
    EXPECT_TRUE(api::read_json(q.rawQuery(), R"({"instant_query":{"q":"ccccccc ","fields":["body_un"],
        "typos":true,"relax":{"typos_below":"always","max_missing":0}}})", req->mr));
    req->execute(false);
    return req;
  };
  auto expected = search(direct);
  ASSERT_OK(expected);
  ASSERT_GT(expected->getMatchCount("q"), 0);
  counts->discardUnpinned();
  int waves = 0, advised = 0;
  counts->observeAdvice([&](auto ranges) {
    auto n = (int)std::ranges::count(ranges, PartKind::DOCS, &cache::CacheRead::kind);
    waves += n != 0;
    advised += n;
  });
  auto actual = search(cached);
  ASSERT_OK(actual);
  EXPECT_EQ(hits(*expected), hits(*actual));
  EXPECT_EQ(expected->getMatchCount("q"), actual->getMatchCount("q"));
  EXPECT_EQ(1, waves);
  EXPECT_EQ(50, advised);
  auto waits = counts->readCounts().pendingDocsRounds;
  EXPECT_LE(waits, 5u);
  RecordProperty("witness_advice_lists", advised);
  RecordProperty("witness_advice_rounds", waves);
  RecordProperty("docs_waits", std::to_string(waits));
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

    if (nested) continue;
    // The last slot of a phrase has many terms. Their lists are read together.
    auto counts = counters();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    counts->discardUnpinned();
    auto search = [&](auto reader) {
      auto req = localReq(collection.getSearchEngine());
      req->reader = std::move(reader);
      qb::setQuery(req->topDocs("q").fields({"id"}).getScores(true).countLimit().limit(10),
                   qb::matchPhrasePrefix(req->mr, body, "golf00 golf0"));
      req->execute(false);
      return req;
    };
    auto expected = search(direct);
    ASSERT_OK(expected);
    ASSERT_GT(expected->getMatchCount("q"), 0);
    std::set<std::string> endings;
    int waves = 0;
    auto observe = [&](const TermReadResolver::WaveEvent& event) {
      if (event.phase != TermReadResolver::WaveEvent::Phase::SEALED) return;
      bool reads = false;
      for (const auto& r : event.recipients) {
        if (!r.term || event.frontier[r.slot].range.kind() != PartKind::POSITIONS) continue;
        endings.emplace(*r.term);
        reads = true;
      }
      waves += reads;
    };
    TermReadResolver::Observer observer(observe);
    auto* previous = TermReadResolver::setObserverForTests(&observer);
    auto reset = scope_guard([&] { TermReadResolver::setObserverForTests(previous); });
    auto actual = search(cached);
    ASSERT_OK(actual);
    EXPECT_EQ(hits(*expected), hits(*actual));
    EXPECT_EQ(10u, endings.size());  // golf00 to golf09
    EXPECT_EQ(1, waves);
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
