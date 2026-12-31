// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <format>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#include "luxir/index/IndexWriter.h"
#include "luxir/query/BKDQueryWeight.h"
#include "luxir/query/TermReadResolver.h"
#include "luxir/reader/BKDReader.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/IndexReader.h"
#include "luxir/server/LuxirNode.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

constexpr const char* body = "body_w";
constexpr const char* location = "location";
constexpr const char* span = "span";
constexpr const char* vec = "vec";
constexpr int DOCS = 24000;

using MakeQuery = std::function<api::Query(std::pmr::memory_resource&)>;

// Points spread over the world, and intervals of at most 1000 in a million.
// With `gaps`, some documents have no value, some have two points and all have
// a vector.
void buildIndex(CollectionHelper& collection, int segments, int docs = DOCS, bool gaps = false) {
  SchemaBuilder schema;
  auto& text = schema.field(body);
  text.type = api::FieldDef::FieldClass::TEXT;
  text.stored = false;
  schema.analyzer(text, "whitespace");
  auto& geo = schema.field(location);
  geo.type = api::FieldDef::FieldClass::GEO_POINT;
  geo.index = api::FieldDef::IndexMode::RANGE;
  geo.column = true;
  if (gaps) geo.multi = api::FieldDef::MultiMode::DEFAULT;
  auto& interval = schema.field(span);
  interval.type = api::FieldDef::FieldClass::LONG_RANGE;
  interval.index = api::FieldDef::IndexMode::RANGE;
  if (gaps) {
    auto& vector = schema.field(vec);
    vector.type = api::FieldDef::FieldClass::VECTOR;
    vector.dims = 2;
    vector.metric = api::VectorMetric::L2;
  }
  schema.set(collection.collection());
  collection.getIndexWriter()->setMergeFactor(segments + 2);
  std::mt19937_64 random(7);
  auto uniform = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(random); };
  for (int segment = 0; segment < segments; ++segment) {
    CollectionHelper::UpdateBuilder batch;
    for (int doc = 0; doc < docs; ++doc) {
      batch.addRaw([&](api::Map& map, std::pmr::memory_resource& mr) {
        auto slot = [&](std::string_view name) -> auto& {
          return api::build::mapSlot<api::Val>(map.fields, 5, name, mr)->kind;
        };
        slot("id") = api::build::arenaStr(mr, std::format("s{}d{}", segment, doc));
        // "rare" is in the first segment only.
        slot(body) = std::string_view(doc % 4000 == 7 ? segment ? "seldom" : "seldom rare" : doc % 2 ? "odd" : "even");
        if (!gaps || doc % 5) {
          double lon = uniform(-180, 180), lat = uniform(-90, 90);
          auto pair = [&](auto& kind, double scale) {
            auto* lonLat = api::build::allocArray(kind.template emplace<api::ArrDouble>().v, 2, mr);
            lonLat[0] = lon * scale;
            lonLat[1] = lat * scale;
          };
          if (gaps && doc % 7 == 0) {
            auto* points = api::build::allocArray(slot(location).emplace<api::ArrVal>().v, 2, mr);
            pair(points[0].kind, 1.0);
            pair(points[1].kind, 0.5);
          } else {
            pair(slot(location), 1.0);
          }
        }
        if (gaps) {
          auto* values = api::build::allocArray(slot(vec).emplace<api::ArrFloat>().v, 2, mr);
          values[0] = (float)uniform(-1, 1);
          values[1] = (float)uniform(-1, 1);
        }
        if (!gaps || doc % 3) {
          auto& range = slot(span).emplace<api::Map>();
          auto from = (int64_t)(random() % 1'000'000);
          api::build::mapSlot<api::Val>(range.fields, 2, "gte", mr)->kind = from;
          api::build::mapSlot<api::Val>(range.fields, 2, "lte", mr)->kind = from + (int64_t)(random() % 1000);
        }
      });
    }
    batch.commit();
    ASSERT_TRUE(collection.submit(batch).success);
  }
}

api::Query spanRange(std::pmr::memory_resource& mr, int64_t lo, int64_t hi) {
  return qb::range(mr, span, qb::valI64(mr, lo), nullptr, qb::valI64(mr, hi), nullptr);
}

std::vector<std::pair<const char*, MakeQuery>> smallQueries() {
  return {
      {"box", [](auto& mr) { return qb::geoBox(mr, location, 10, 14, 20, 26); }},
      {"distance", [](auto& mr) { return qb::geoDistance(mr, location, 40, -70, 300'000); }},
      {"polygon", [](auto& mr) {
        return qb::geoPolygon(mr, location, {{.outer = {{-20, 100}, {-12, 104}, {-20, 108}, {-20, 100}}}});
      }},
      {"range field", [](auto& mr) { return spanRange(mr, 500'000, 501'000); }},
  };
}

struct Options {
  const char* term = nullptr;
  int64_t limit = 1000;
  int64_t countLimit = -1;
  int32_t parallel = -2;
  bool knn = false;
};

LocalReqHandle search(CollectionHelper& collection, std::shared_ptr<IndexReader> reader, const MakeQuery& query,
                      Options options = {}) {
  auto req = localReq(collection.getSearchEngine());
  req->reader = std::move(reader);
  auto& top = req->topDocs();
  auto& mr = top.mr();
  top.limit(options.limit).countLimit(options.countLimit).getScores().documentFormat(api::DocFormat::COLUMNS);
  if (options.limit) top.fields({"id"});
  if (options.knn) {
    top.rawQuery() = qb::knn(mr, vec, {0.3f, 0.7f}, 20, 0, true);
    top.filter(query(mr));
  } else if (!options.term) top.rawQuery() = query(mr);
  else if (query) top.matchQuery(body, options.term).filter(query(mr));
  else top.matchQuery(body, options.term);
  req->execute(options.parallel);
  return req;
}

std::vector<std::string> ids(const LocalReq& req) {
  if (!req.getMatchCount()) return {};  // Without hits there is no column.
  const auto& values = std::get<api::ColStr>(req.docList()->columns.at("id").kind).v;
  return {values.begin(), values.end()};
}

// A reader over its own cold cache, with what its queries asked for by kind.
struct Cold {
  std::shared_ptr<StrictStorageCounters> counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0);
  std::shared_ptr<IndexReader> reader;
  std::mutex mutex;
  std::map<PartKind, std::set<std::tuple<std::string, uint64_t, uint64_t>>> asks;  // File, offset, length.

  explicit Cold(const std::shared_ptr<Directory>& shared) {
    StrictDirectory dir(shared, counts, StrictWholeFiles::DENY);
    reader = std::make_shared<IndexReader>(dir);
    counts->observeChecks([this](std::string_view file, ReadExtent extent, PartKind kind) {
      std::lock_guard lock(mutex);
      asks[kind].emplace(file, extent.offset(), extent.length());
    });
  }
  ~Cold() { counts->observeChecks({}); }

  bool readsValues(IndexReader::Segment& segment, std::string_view field) {
    auto blocks = segment.postingsReader().fieldInfo(field)->numberColumn()->blocks();
    auto file = Postings::getIndexFileName(segment.segmentCore().segmentName(), blocks.location.filenum());
    return asks[PartKind::COLUMN].contains({file, blocks.location.offset(), blocks.bytes});
  }
  uint64_t rounds() const { return counts->readCounts().rounds; }
};

uint64_t leafBytes(IndexReader& reader, std::string_view field) {
  uint64_t total = 0;
  for (auto& segment : reader.segments()) total += segment.postingsReader().fieldInfo(field)->points()->leavesBytes;
  return total;
}

class PointRangeReadTest : public LuxirTest {
protected:
  LuxirNode node;
  CollectionHelper collection{node};
  std::shared_ptr<Directory> shared;
  std::shared_ptr<IndexReader> direct;

  void open() {
    auto writer = collection.getIndexWriter();
    shared = std::shared_ptr<Directory>(writer, &writer->dir);
    direct = std::make_shared<IndexReader>(*shared);
  }
};

} // namespace

// A small shape reads the directories of every segment in one round, then the
// leaves it does not prune in another: no column value, and a small part of
// the leaves. A count reads only crossing leaves. A warm repeat reads nothing.
TEST_F(PointRangeReadTest, SmallShapesReadOnlyTheirLeaves) {
  for (int segments : {1, 4}) {
    CollectionHelper collection(node, std::format("points{}", segments));
    ASSERT_NO_FATAL_FAILURE(buildIndex(collection, segments, DOCS * (int)(minCacheChunk() / 4096)));
    auto writer = collection.getIndexWriter();
    auto shared = std::shared_ptr<Directory>(writer, &writer->dir);
    auto direct = std::make_shared<IndexReader>(*shared);
    ASSERT_EQ((size_t)segments, direct->segments().size());
    for (const auto& [name, query] : smallQueries()) {
      const char* field = std::string_view(name) == "range field" ? span : location;
      for (int64_t limit : {0, 1000}) {
        SCOPED_TRACE(std::format("{} segments={} limit={}", name, segments, limit));
        auto expected = search(collection, direct, query, {.limit = limit});
        ASSERT_TRUE(expected->ok()) << expected->errorMsg();
        ASSERT_GT(expected->getMatchCount(), 0);

        Cold cold(shared);
        auto before = cold.rounds();
        auto bytes = cold.counts->sourceBytes();
        SkipStatsScope stats;
        auto actual = search(collection, cold.reader, query, {.limit = limit});
        ASSERT_TRUE(actual->ok()) << actual->errorMsg();
        EXPECT_EQ(expected->getMatchCount(), actual->getMatchCount());
        // The open may have left a directory resident, in the last chunk of a file.
        auto pointRounds = SkipStats::pointPartRounds;
        EXPECT_GE(pointRounds, segments == 1 ? 1 : 2);
        EXPECT_LE(pointRounds, 2);
        if (limit) {
          EXPECT_EQ(ids(*expected), ids(*actual));
          EXPECT_EQ(segments, SkipStats::geoBKDArms + SkipStats::rangeFieldBKDArms);
        } else {
          EXPECT_EQ(pointRounds, cold.rounds() - before);
          EXPECT_LT(cold.counts->sourceBytes() - bytes, leafBytes(*direct, field) / 2);
        }
        for (auto& segment : cold.reader->segments()) EXPECT_FALSE(cold.readsValues(segment, field));

        auto reads = cold.counts->sourceReads();
        auto warm = search(collection, cold.reader, query, {.limit = limit});
        ASSERT_TRUE(warm->ok()) << warm->errorMsg();
        EXPECT_EQ(expected->getMatchCount(), warm->getMatchCount());
        EXPECT_EQ(reads, cold.counts->sourceReads());
        EXPECT_EQ(pointRounds, SkipStats::pointPartRounds);
      }
    }
  }
}

// The leaves asked for are those of the reader's own plan, and a shape that
// needs most leaves asks for the whole part once.
TEST_F(PointRangeReadTest, PrunedLeavesAreNotRead) {
  ASSERT_NO_FATAL_FAILURE(buildIndex(collection, 1));
  open();
  auto& segment = direct->segments().front();
  const auto& info = *segment.postingsReader().fieldInfo(location);
  auto leaves = info.points()->leaves();
  BKDReader bkd(segment.postingsReader(), info);
  auto check = [&](double minLat, double maxLat, double minLon, double maxLon, size_t parts) {
    BKDBoxRelation relation(geo::encodeLatitude(minLat), geo::encodeLatitude(maxLat),
                            geo::encodeLongitude(minLon), geo::encodeLongitude(maxLon));
    std::vector<BKDReader::LeafCells> cells;
    bkd.estimateIntersect(relation, [&](const auto& cell) { cells.push_back(cell); });
    // The whole part is tried first, in case it is resident.
    std::set<std::pair<uint64_t, uint64_t>> wanted{{leaves.location.offset(), leaves.bytes}};
    for (const auto& run : bkd.leafRuns(cells, false, leafGapBytes(segment.segmentCore(), leaves))) {
      wanted.emplace(leaves.location.offset() + bkd.leafFP(run.first), bkd.leafFP(run.end) - bkd.leafFP(run.first));
    }
    EXPECT_EQ(parts, wanted.size());
    Cold cold(shared);
    auto req = search(collection, cold.reader, [&](auto& mr) {
      return qb::geoBox(mr, location, minLat, maxLat, minLon, maxLon);
    });
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    std::set<std::pair<uint64_t, uint64_t>> asked;
    for (const auto& [file, offset, length] : cold.asks[PartKind::POINTS]) asked.emplace(offset, length);
    EXPECT_EQ(wanted, asked);
  };
  check(10, 14, 20, 26, 2);
  check(-2, 2, -170, 170, 3);
  check(-89, 89, -179, 179, 1);
}

// Beside a term, the directories come with the term's own reads, in the
// segments the term leaves possible, and the leaves follow in one round.
TEST_F(PointRangeReadTest, DirectoriesJoinTheTermsReads) {
  ASSERT_NO_FATAL_FAILURE(buildIndex(collection, 4));
  open();
  for (const auto& [name, query] : smallQueries()) {
    SCOPED_TRACE(name);
    auto roundsOf = [&](const char* term, const MakeQuery& filter) {
      Cold cold(shared);
      auto before = cold.rounds();
      auto req = search(collection, cold.reader, filter, {.term = term, .limit = 0});
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(search(collection, direct, filter, {.term = term, .limit = 0})->getMatchCount(), req->getMatchCount());
      return cold.rounds() - before;
    };
    SkipStatsScope stats;
    auto alone = roundsOf("odd", {});
    EXPECT_EQ(0, SkipStats::pointPartRounds);
    EXPECT_LE(roundsOf("odd", query), std::max<uint64_t>(alone, 2) + 1);
    EXPECT_EQ(1, SkipStats::pointPartRounds);
  }

  // Only the first segment holds "rare", which is sparse enough to verify the
  // candidates in the column: no segment reads a leaf.
  Cold cold(shared);
  auto broad = [](auto& mr) { return qb::geoBox(mr, location, -80, 80, -170, 170); };
  SkipStatsScope stats;
  auto req = search(collection, cold.reader, broad, {.term = "rare"});
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(ids(*search(collection, direct, broad, {.term = "rare"})), ids(*req));
  EXPECT_GT(SkipStats::geoSparseVerifyArms, 0);
  EXPECT_TRUE(cold.asks[PartKind::POINTS].empty());
  for (auto& segment : cold.reader->segments()) {
    EXPECT_EQ(segment.ord == 0, cold.readsValues(segment, location)) << segment.ord;
  }
}

// A page that stops in the first segment reads nothing of the others, and one
// that goes on reads the rest in shared rounds.
TEST_F(PointRangeReadTest, AStoppingPageReadsOneSegment) {
  ASSERT_NO_FATAL_FAILURE(buildIndex(collection, 4));
  open();
  Cold cold(shared);
  auto broad = [](auto& mr) { return qb::geoBox(mr, location, -80, 80, -170, 170); };
  auto req = search(collection, cold.reader, broad, {.limit = 5, .countLimit = 5});
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(ids(*search(collection, direct, broad, {.limit = 5, .countLimit = 5})), ids(*req));
  EXPECT_TRUE(cold.asks[PartKind::POINTS].empty());
  EXPECT_EQ(1U, cold.asks[PartKind::POINTS_INDEX].size());
  for (auto& segment : cold.reader->segments()) {
    EXPECT_EQ(segment.ord == 0, cold.readsValues(segment, location)) << segment.ord;
  }

  Cold rest(shared);
  auto narrow = [](auto& mr) { return qb::geoBox(mr, location, 10, 14, 20, 26); };
  SkipStatsScope stats;
  auto going = search(collection, rest.reader, narrow, {.limit = 1000, .countLimit = 1000});
  ASSERT_TRUE(going->ok()) << going->errorMsg();
  EXPECT_EQ(ids(*search(collection, direct, narrow, {.limit = 1000, .countLimit = 1000})), ids(*going));
  EXPECT_EQ(4U, rest.asks[PartKind::POINTS_INDEX].size());
  EXPECT_LE(SkipStats::pointPartRounds, 3);
}

// Cold and warm answers match direct images over sparse and multi-valued
// fields with deletes, for random shapes, serial and parallel, alone, beside
// a term and as the filter of a vector scan.
TEST_F(PointRangeReadTest, RandomShapesMatchDirectImages) {
  ASSERT_NO_FATAL_FAILURE(buildIndex(collection, 3, 6000, true));
  CollectionHelper::UpdateBuilder deletes;
  for (int doc = 0; doc < 6000; doc += 11) deletes.remove(std::format("s1d{}", doc));
  deletes.commit();
  ASSERT_TRUE(collection.submit(deletes).success);
  open();
  std::mt19937_64 random(3);
  auto uniform = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(random); };
  auto rounds = (int)scaleTestWork(24);
  for (int i = 0; i < rounds; ++i) {
    double lat = uniform(-80, 60), lon = uniform(-170, 100), size = std::pow(10, uniform(-1, 1.8));
    auto lo = (int64_t)(random() % 1'000'000);
    MakeQuery query;
    switch (i % 4) {
      case 0: query = [=](auto& mr) { return qb::geoBox(mr, location, lat, std::min(90.0, lat + size), lon, lon + size); }; break;
      case 1: query = [=](auto& mr) { return qb::geoDistance(mr, location, lat, lon, size * 100'000); }; break;
      case 2: query = [=](auto& mr) {
        return qb::geoPolygon(mr, location, {{.outer = {{lat, lon}, {std::min(89.0, lat + size), lon + size / 2},
                                                        {lat, lon + size}, {lat, lon}}}});
      }; break;
      default: query = [=](auto& mr) { return spanRange(mr, lo, lo + (int64_t)(size * size * 300)); };
    }
    Cold cold(shared);
    for (Options options : {Options{}, Options{.limit = 0}, Options{.term = "odd"}, Options{.term = "seldom"},
                            Options{.parallel = -1}, Options{.limit = 3, .countLimit = 3}, Options{.knn = true}}) {
      SCOPED_TRACE(std::format("query={} term={} limit={} parallel={} knn={}", i, options.term ? options.term : "",
                               options.limit, options.parallel, options.knn));
      // The first pass finds what the options before it left resident; a second cache starts cold.
      Cold fresh(shared);
      auto expected = search(collection, direct, query, options);
      ASSERT_TRUE(expected->ok()) << expected->errorMsg();
      for (auto& reader : {cold.reader, fresh.reader, fresh.reader}) {
        auto actual = search(collection, reader, query, options);
        ASSERT_TRUE(actual->ok()) << actual->errorMsg();
        if (options.countLimit < 0) {
          EXPECT_EQ(expected->getMatchCount(), actual->getMatchCount());
        }
        if (options.limit) {
          EXPECT_EQ(ids(*expected), ids(*actual));
        }
      }
    }
  }
}

} // namespace luxir::test
