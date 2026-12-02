// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/index/OrdColWriter.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"

namespace luxir::test {
namespace {

constexpr const char* body = "body_w";
constexpr const char* witness = "mid";
constexpr const char* first = "alpha";
constexpr const char* second = "zeta";

using Ask = std::tuple<std::string, PartKind, uint64_t, uint64_t>;
using Asks = std::set<Ask>;

class ConstrainedReadBaselineTest : public ::testing::TestWithParam<bool> {
protected:
  CollectionHelper helper;

  std::shared_ptr<StrictStorageCounters> counters() {
    auto previous = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = previous; });
    return std::make_shared<StrictStorageCounters>(4096);
  }

  template<class Check>
  void readers(Check check) {
    auto writer = helper.getIndexWriter();
    auto snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    auto source = std::shared_ptr<Directory>(writer, &writer->dir);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    auto counts = counters();
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    check(direct, cached, *counts);
  }

  LocalReqHandle request(const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    return req;
  }

  OpCursor& scored(LocalReq& req) {
    return req.topDocs().limit(10).withStats().fields({"_score_"}).documentFormat(api::DocFormat::COLUMNS);
  }

  void siblings(int segments, bool present) {
    helper.getIndexWriter()->setMergeFactor(segments + 2);
    SplitMix64 rng(7);
    for (int seg = 0; seg < segments; ++seg) {
      std::vector<Doc> docs;
      for (int doc = 0; doc < 512; ++doc) {
        auto row = flatdoc("id", std::format("{}-{}", seg, doc));
        if (doc % 4 == 0) {
          std::string text = "alpha zeta alpha zeta";
          if (present && seg == 0 && doc == 0) text += " mid";
          // A cold dictionary chunk forces the phrase through resolver projection.
          if (!present) {
            for (int i = 0; i < 4; ++i) std::format_to(std::back_inserter(text), " n{:016x}{:016x}", rng(), rng());
          }
          row.emplace_back(body, std::move(text));
        }
        docs.push_back(std::move(row));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }
};

std::string partFile(SegmentCore& core, field_parts::Slice slice) {
  return Postings::getIndexFileName(core.segmentName(), slice.location.filenum());
}

void addAsk(Asks& expected, SegmentCore& core, field_parts::Slice slice, PartKind kind) {
  ASSERT_GT(slice.bytes, 0u);
  expected.emplace(partFile(core, slice), kind, slice.location.offset(), slice.bytes);
}

TermsEnum::PostingsFacts termFacts(TermsEnum& terms, std::string_view value) {
  if (!terms.seek(value)) {
    ADD_FAILURE() << value;
    return {};
  }
  TermsEnum::PostingsFacts facts;
  terms.postingsFacts(facts);
  return facts;
}

Asks siblingAsks(IndexReader& direct, int firstDead, bool positioned) {
  Asks expected;
  TestReadScope scope;
  for (auto& segment : direct.segments().subspan(firstDead)) {
    auto& postings = segment.postingsReader();
    auto& core = postings.core();
    auto& field = *postings.fieldInfo(body);
    EXPECT_EQ(field_parts::NormsMode::SPARSE, field.norms()->mode);
    addAsk(expected, core, field.normsValues(segment.maxDoc()), PartKind::NORMS);
    addAsk(expected, core, field.docsBitmap(), PartKind::DOCS_BITMAP);
    MemPool pool;
    TermsEnum terms(pool, postings, field);
    for (auto term : {first, second}) {
      auto facts = termFacts(terms, term);
      addAsk(expected, core, facts.docs, PartKind::DOCS);
      if (positioned) addAsk(expected, core, facts.positions, PartKind::POSITIONS);
    }
  }
  return expected;
}

Asks deadAsks(LocalReq& req, StrictStorageCounters& counts, IndexReader& reader, int firstDead) {
  std::set<std::string> files;
  for (auto& segment : reader.segments().subspan(firstDead)) {
    auto& core = segment.segmentCore();
    core.forEachBaseFile([&](uint32_t number, uint64_t) {
      files.insert(Postings::getIndexFileName(core.segmentName(), number));
    });
  }
  Asks actual;
  counts.observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
    if ((kind == PartKind::DOCS || kind == PartKind::POSITIONS || kind == PartKind::NORMS
         || kind == PartKind::DOCS_BITMAP) && files.contains(std::string(file))) {
      actual.emplace(file, kind, extent.offset(), extent.length());
    }
  });
  auto clear = scope_guard([&] { counts.observeChecks({}); });
  req.execute(-2);
  return actual;
}

void checkStats(LocalReq& req, std::string_view field, std::string_view term, int df, int ttf) {
  auto& cache = *req.createPlanningContext(*req.reader)->sharedTermFacts;
  ASSERT_TRUE(cache);
  auto* info = cache->getCachedFieldInfo(field);
  ASSERT_NE(nullptr, info);
  auto entry = info->termInfos.find(term);
  ASSERT_NE(info->termInfos.end(), entry);
  EXPECT_EQ(df, entry->second.termStats.docFreq);
  EXPECT_EQ(ttf, entry->second.termStats.totalTermFreq);
}

TEST_P(ConstrainedReadBaselineTest, AbsentPhraseAsksForDeadSiblingStreams) {
  constexpr size_t currentDeadAsks = 6; // Current behavior: two DOCS, two POSITIONS, norms and presence.
  siblings(1, false);
  readers([&](auto direct, auto cached, auto& counts) {
    auto search = [&](auto reader) {
      auto req = request(reader);
      scored(*req).phraseTerms(body, {witness, first, second});
      return req;
    };
    auto control = search(direct);
    control->execute(-2);
    ASSERT_TRUE(control->ok()) << control->errorMsg();
    EXPECT_EQ(0, control->getMatchCount("q"));
    auto req = search(cached);
    auto actual = deadAsks(*req, counts, *cached, 0);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(0, req->getMatchCount("q"));
    EXPECT_EQ(currentDeadAsks, actual.size());
    EXPECT_EQ(siblingAsks(*direct, 0, true), actual);
    checkStats(*req, body, witness, 0, 0);
    checkStats(*req, body, first, 128, 256);
    checkStats(*req, body, second, 128, 256);
  });
}

TEST_P(ConstrainedReadBaselineTest, RareAndAsksForDeadSiblingDocsAndSparseNorms) {
  constexpr size_t currentDeadAsksPerSegment = 4; // Current behavior: two DOCS, norms and presence.
  constexpr int segments = 10;
  siblings(segments, true);
  readers([&](auto direct, auto cached, auto& counts) {
    for (bool commonFirst : {false, true}) {
      auto req = request(cached);
      auto rare = qb::match(req->mr, body, witness);
      auto a = qb::match(req->mr, body, first);
      auto z = qb::match(req->mr, body, second);
      scored(*req).rawQuery() = commonFirst ? qb::boolean(req->mr, {a, z, rare}, {}, {}, {})
                                          : qb::boolean(req->mr, {rare, a, z}, {}, {}, {});
      counts.discardUnpinned();
      auto actual = deadAsks(*req, counts, *cached, 1);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(1, req->getMatchCount("q"));
      EXPECT_EQ(currentDeadAsksPerSegment * (segments - 1), actual.size());
      EXPECT_EQ(siblingAsks(*direct, 1, false), actual);
      checkStats(*req, body, witness, 1, 1);
      checkStats(*req, body, first, 128 * segments, 256 * segments);
      checkStats(*req, body, second, 128 * segments, 256 * segments);
    }
  });
}

TEST_P(ConstrainedReadBaselineTest, FarSeekAsksForWholeCommonDocs) {
  constexpr size_t currentDocsAsks = 2; // Current behavior: each term's whole DOCS extent.
  std::vector<Doc> docs;
  for (int doc = 0; doc < 9000; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    if (doc % 2 == 0) row.emplace_back(body, std::string(first));
    if (doc == 100 || doc == 8800) row.emplace_back("drive_w", std::string(witness));
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  readers([&](auto direct, auto cached, auto& counts) {
    auto req = request(cached);
    scored(*req).matchQuery("drive_w", witness).filter(qb::match(req->mr, body, first));
    Asks expected;
    {
      TestReadScope scope;
      auto& postings = direct->segments().front().postingsReader();
      MemPool pool;
      TermsEnum terms(pool, postings, *postings.fieldInfo(body));
      addAsk(expected, postings.core(), termFacts(terms, first).docs, PartKind::DOCS);
      TermsEnum drive(pool, postings, *postings.fieldInfo("drive_w"));
      addAsk(expected, postings.core(), termFacts(drive, witness).docs, PartKind::DOCS);
    }
    Asks actual;
    counts.observeChecks([&](std::string_view name, ReadExtent extent, PartKind kind) {
      if (kind == PartKind::DOCS) actual.emplace(name, kind, extent.offset(), extent.length());
    });
    auto clear = scope_guard([&] { counts.observeChecks({}); });
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(2, req->getMatchCount("q"));
    EXPECT_EQ(currentDocsAsks, actual.size());
    EXPECT_EQ(expected, actual);
    checkStats(*req, body, first, 4500, 4500);
  });
}

TEST_P(ConstrainedReadBaselineTest, SmallPageAsksForWholeOrdinalColumnAndStoredRegion) {
  constexpr size_t currentWholeParts = 1; // Current behavior: each projection asks for its whole data extent.
  SchemaBuilder schema;
  auto& field = schema.field("payload");
  field.type = api::FieldDef::FieldClass::TEXT;
  field.index = api::FieldDef::IndexMode::NONE;
  field.multi = api::FieldDef::MultiMode::SINGLE;
  field.stored = true;
  schema.set(helper.collection());
  auto previous = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(previous); });
  std::vector<Doc> docs;
  for (int doc = 0; doc < 256; ++doc) {
    docs.push_back(flatdoc("id", std::to_string(doc), "body_w", doc < 10 ? "mid" : "other",
                           "payload", std::string(512, 'x') + std::to_string(doc)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  readers([&](auto direct, auto cached, auto& counts) {
    auto& postings = direct->segments().front().postingsReader();
    auto id = postings.fieldInfo("id")->ordColumn()->values();
    auto stored = postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE)->stored()->chunks();
    for (bool text : {false, true}) {
      const auto slice = text ? stored : id;
      const auto kind = text ? PartKind::STORED : PartKind::COLUMN;
      auto req = request(cached);
      scored(*req).matchQuery(body, witness).fields({text ? "payload" : "id"});
      Asks expected, actual;
      addAsk(expected, postings.core(), slice, kind);
      counts.observeChecks([&](std::string_view name, ReadExtent extent, PartKind asked) {
        if (asked == kind) actual.emplace(name, asked, extent.offset(), extent.length());
      });
      auto clear = scope_guard([&] { counts.observeChecks({}); });
      req->execute(-2);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(10, req->getMatchCount("q"));
      EXPECT_EQ(currentWholeParts, actual.size());
      EXPECT_EQ(expected, actual);
    }
  });
}

INSTANTIATE_TEST_SUITE_P(ReferenceAndProduction, ConstrainedReadBaselineTest, ::testing::Bool());

} // namespace
} // namespace luxir::test
