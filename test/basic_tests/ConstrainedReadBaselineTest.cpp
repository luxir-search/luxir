// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/index/OrdColWriter.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/FilterCache.h"
#include "luxir/util/random.h"
#include "test/CacheTestUtils.h"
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
    return std::make_shared<StrictStorageCounters>(minCacheChunk());
  }

  template<class Check>
  void readers(Check check, std::shared_ptr<FilterCache> filters = nullptr) {
    auto writer = helper.getIndexWriter();
    auto snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    auto source = std::shared_ptr<Directory>(writer, &writer->dir);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    auto counts = counters();
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(directory, snapshot, nullptr, ReaderCaches{filters});
    if (filters) {
      EXPECT_TRUE(filters->onReaderPublished(*cached));
    }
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

  void siblings(int segments, bool present, bool addHit = false) {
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
          if (addHit && doc < 16) row.emplace_back("hit_w", "hit");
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
    EXPECT_EQ(field_parts::NormsMode::CONSTANT, field.norms()->mode);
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

void compareAnswer(LocalReq& cached, LocalReq& direct, std::string_view op, int matches) {
  ASSERT_TRUE(cached.ok()) << cached.errorMsg();
  ASSERT_TRUE(direct.ok()) << direct.errorMsg();
  EXPECT_EQ(matches, direct.getMatchCount(op));
  EXPECT_EQ(direct.getMatchCount(op), cached.getMatchCount(op));
  if (!matches) return;
  auto scores = [&](LocalReq& req) {
    return std::get<api::ColFloat>(req.docList(op)->columns.at("_score_").kind).v;
  };
  EXPECT_TRUE(std::ranges::equal(scores(cached), scores(direct)));
}

void prime(IndexReader& reader, const Asks& ranges) {
  OperationReadScope preload;
  for (auto& segment : reader.segments()) {
    auto& core = segment.segmentCore();
    core.forEachBaseFile([&](uint32_t number, uint64_t) {
      auto name = Postings::getIndexFileName(core.segmentName(), number);
      for (const auto& [file, kind, offset, size] : ranges) {
        if (name == file) preload.scope.pin(ReadPart(*core.getFile(number), offset, size, kind).whole());
      }
    });
  }
}

TEST_P(ConstrainedReadBaselineTest, AbsentPhraseSkipsDeadSiblingStreams) {
  constexpr size_t deadSiblingAsks = 0;
  siblings(1, false);
  readers([&](auto direct, auto cached, auto& counts) {
    for (int slot = 0; slot < 3; ++slot) {
      SCOPED_TRACE(slot);
      std::array words = {first, second, witness};
      std::rotate(words.begin(), words.begin() + (2 - slot), words.end());
      auto search = [&](auto reader) {
        auto req = request(reader);
        scored(*req).rawQuery() = qb::phraseWords(req->mr, body, {words[0], words[1], words[2]});
        return req;
      };
      auto control = search(direct);
      control->execute(-2);
      auto req = search(cached);
      counts.discardUnpinned();
      EXPECT_EQ(deadSiblingAsks, deadAsks(*req, counts, *cached, 0).size());
      compareAnswer(*req, *control, "q", 0);
      checkStats(*req, body, witness, 0, 0);
      checkStats(*req, body, first, 128, 256);
      checkStats(*req, body, second, 128, 256);
    }
  });
}

TEST_P(ConstrainedReadBaselineTest, AbsentPhraseWithPartialResidency) {
  siblings(1, false);
  readers([&](auto direct, auto cached, auto& counts) {
    auto& postings = direct->segments().front().postingsReader();
    const auto& field = *postings.fieldInfo(body);
    Asks dictionary;
    addAsk(dictionary, postings.core(), field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
    if (field.termBlockOffsets().bytes) addAsk(dictionary, postings.core(), field.termBlockOffsets(), PartKind::TERM_OFFSETS);
    if (field.termTrie().bytes) addAsk(dictionary, postings.core(), field.termTrie(), PartKind::TERM_TRIE);
    for (bool blocks : {true, false}) {
      SCOPED_TRACE(blocks);
      counts.discardUnpinned();
      prime(*cached, blocks ? dictionary : siblingAsks(*direct, 0, true));
      auto search = [&](auto reader) {
        auto req = request(reader);
        scored(*req).phraseTerms(body, {first, second, witness});
        return req;
      };
      auto control = search(direct);
      control->execute(-2);
      auto req = search(cached);
      SkipStatsScope stats;
      EXPECT_TRUE(deadAsks(*req, counts, *cached, 0).empty());
      if (blocks) {
        EXPECT_EQ(0, SkipStats::termReadBatches);
        EXPECT_EQ(0, SkipStats::termReadRounds);
      }
      compareAnswer(*req, *control, "q", 0);
      checkStats(*req, body, witness, 0, 0);
      checkStats(*req, body, first, 128, 256);
      checkStats(*req, body, second, 128, 256);
    }
  });
}

TEST_P(ConstrainedReadBaselineTest, RareAndSkipsDeadSiblingDocsAndSparseNorms) {
  constexpr size_t deadAsksPerSegment = 0;
  constexpr int segments = 10;
  siblings(segments, true);
  readers([&](auto direct, auto cached, auto& counts) {
    for (bool commonFirst : {false, true}) {
      auto search = [&](auto reader) {
        auto req = request(reader);
        auto rare = qb::match(req->mr, body, witness);
        auto a = qb::match(req->mr, body, first);
        auto z = qb::match(req->mr, body, second);
        scored(*req).rawQuery() = commonFirst ? qb::boolean(req->mr, {a, z, rare}, {}, {}, {})
                                             : qb::boolean(req->mr, {rare, a, z}, {}, {}, {});
        return req;
      };
      auto control = search(direct);
      control->execute(-2);
      auto req = search(cached);
      counts.discardUnpinned();
      EXPECT_EQ(deadAsksPerSegment * (segments - 1), deadAsks(*req, counts, *cached, 1).size());
      compareAnswer(*req, *control, "q", 1);
      checkStats(*req, body, witness, 1, 1);
      checkStats(*req, body, first, 128 * segments, 256 * segments);
      checkStats(*req, body, second, 128 * segments, 256 * segments);
    }
  });
}

TEST_P(ConstrainedReadBaselineTest, LiveDisjunctionOmitsDeadPhraseStreams) {
  siblings(1, false, true);
  readers([&](auto direct, auto cached, auto& counts) {
    auto search = [&](auto reader) {
      auto req = request(reader);
      scored(*req).rawQuery() = qb::boolean(req->mr, {}, {
          qb::phraseWords(req->mr, body, {witness, first, second}), qb::match(req->mr, "hit_w", "hit")}, {}, {}, 1);
      return req;
    };
    auto control = search(direct);
    control->execute(-2);
    auto req = search(cached);
    auto deadOnly = siblingAsks(*direct, 0, true);
    ASSERT_EQ(6u, deadOnly.size());
    auto actual = deadAsks(*req, counts, *cached, 0);
    Asks phraseAsks;
    std::ranges::set_intersection(actual, deadOnly, std::inserter(phraseAsks, phraseAsks.end()));
    EXPECT_TRUE(phraseAsks.empty()) << testing::PrintToString(phraseAsks);
    compareAnswer(*req, *control, "q", 4);
    checkStats(*req, body, witness, 0, 0);
    checkStats(*req, body, first, 128, 256);
    checkStats(*req, body, second, 128, 256);
    checkStats(*req, "hit_w", "hit", 4, 4);
  });
}

TEST_P(ConstrainedReadBaselineTest, ExactAbsenceRespectsOptionalVotesAndExclusions) {
  siblings(2, true);
  readers([&](auto direct, auto cached, auto& counts) {
    for (bool exclude : {false, true}) {
      auto search = [&](auto reader) {
        auto req = request(reader);
        auto rare = qb::match(req->mr, body, witness);
        auto a = qb::match(req->mr, body, first);
        auto z = qb::match(req->mr, body, second);
        scored(*req).rawQuery() = exclude ? qb::boolean(req->mr, {a, z}, {}, {rare})
                                         : qb::boolean(req->mr, {a}, {z, rare}, {}, {}, 2);
        return req;
      };
      auto control = search(direct);
      control->execute(-2);
      auto req = search(cached);
      counts.discardUnpinned();
      auto actual = deadAsks(*req, counts, *cached, 1);
      EXPECT_EQ(exclude ? siblingAsks(*direct, 1, false) : Asks(), actual);
      compareAnswer(*req, *control, "q", exclude ? 255 : 1);
      checkStats(*req, body, witness, 1, 1);
      checkStats(*req, body, first, 256, 512);
      checkStats(*req, body, second, 256, 512);
    }
  });
}

TEST_P(ConstrainedReadBaselineTest, SharedTermKeepsOnlyLiveConsumersProducts) {
  siblings(2, true);
  readers([&](auto direct, auto cached, auto& counts) {
    auto search = [&](auto reader) {
      auto req = request(reader);
      scored(*req).phraseTerms(body, {first, second, witness});
      req->topDocs("shared").limit(10).withStats().fields({"_score_"})
          .documentFormat(api::DocFormat::COLUMNS).matchQuery(body, first);
      return req;
    };
    auto control = search(direct);
    control->execute(-2);
    auto req = search(cached);
    auto actual = deadAsks(*req, counts, *cached, 1);
    Asks expected;
    {
      TestReadScope read;
      auto& postings = direct->segments()[1].postingsReader();
      const auto& field = *postings.fieldInfo(body);
      addAsk(expected, postings.core(), field.normsValues(512), PartKind::NORMS);
      addAsk(expected, postings.core(), field.docsBitmap(), PartKind::DOCS_BITMAP);
      MemPool pool;
      TermsEnum terms(pool, postings, field);
      addAsk(expected, postings.core(), termFacts(terms, first).docs, PartKind::DOCS);
    }
    EXPECT_EQ(expected, actual);
    compareAnswer(*req, *control, "q", 1);
    compareAnswer(*req, *control, "shared", 256);
    checkStats(*req, body, witness, 1, 1);
    checkStats(*req, body, first, 256, 512);
    checkStats(*req, body, second, 256, 512);
  });
}

TEST_P(ConstrainedReadBaselineTest, OpaqueSiblingRemainsPossible) {
  siblings(1, false, true);
  readers([&](auto direct, auto cached, auto& counts) {
    auto search = [&](auto reader) {
      auto req = request(reader);
      scored(*req).rawQuery() = qb::boolean(req->mr, {
          qb::prefix(req->mr, "hit_w", "hi"), qb::match(req->mr, body, first),
          qb::match(req->mr, body, witness)}, {}, {}, {});
      return req;
    };
    auto control = search(direct);
    control->execute(-2);
    auto req = search(cached);
    EXPECT_TRUE(deadAsks(*req, counts, *cached, 0).empty());
    compareAnswer(*req, *control, "q", 0);
    checkStats(*req, body, witness, 0, 0);
    checkStats(*req, body, first, 128, 256);
  });
}

TEST_P(ConstrainedReadBaselineTest, DisjunctionKeepsItsOnlyOpaqueVote) {
  siblings(1, false, true);
  readers([&](auto direct, auto cached, auto&) {
    auto search = [&](auto reader) {
      auto req = request(reader);
      scored(*req).rawQuery() = qb::boolean(req->mr, {}, {
          qb::match(req->mr, body, witness), qb::prefix(req->mr, "hit_w", "hi")}, {}, {}, 1);
      return req;
    };
    auto control = search(direct);
    control->execute(-2);
    auto req = search(cached);
    req->execute(-2);
    compareAnswer(*req, *control, "q", 4);
    checkStats(*req, body, witness, 0, 0);
  });
}

TEST_P(ConstrainedReadBaselineTest, IndependentFilterBuildKeepsItsMembership) {
  siblings(2, false);
  auto filters = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  readers([&](auto direct, auto cached, auto& counts) {
    auto search = [&](auto reader) {
      auto req = request(reader);
      scored(*req).phraseTerms(body, {first, second, witness});
      req->topDocs("filter").limit(0).countLimit().rawQuery()
          = qb::boolean(req->mr, {}, {}, {qb::match(req->mr, body, first)});
      return req;
    };
    auto control = search(direct);
    control->execute(-2);
    auto req = search(cached);
    auto actual = deadAsks(*req, counts, *cached, 0);
    Asks expected;
    {
      TestReadScope scope;
      for (auto& segment : direct->segments()) {
        auto& postings = segment.postingsReader();
        MemPool pool;
        TermsEnum terms(pool, postings, *postings.fieldInfo(body));
        addAsk(expected, postings.core(), termFacts(terms, first).docs, PartKind::DOCS);
      }
    }
    EXPECT_EQ(expected, actual);
    compareAnswer(*req, *control, "q", 0);
    EXPECT_EQ(768, control->getMatchCount("filter"));
    EXPECT_EQ(control->getMatchCount("filter"), req->getMatchCount("filter"));
    EXPECT_GT(filters->counters().builds, 0u);
    checkStats(*req, body, witness, 0, 0);
    checkStats(*req, body, first, 256, 512);
    checkStats(*req, body, second, 256, 512);
  }, filters);
}

TEST_P(ConstrainedReadBaselineTest, ToParentAndNestedRootKeepTheirOwnMasks) {
  helper.getIndexWriter()->setMergeFactor(4);
  for (int i = 0; i < 2; ++i) {
    CollectionHelper::UpdateBuilder input;
    auto json = std::format(R"({{"id":"{}","body_w":"alpha zeta{}","child_nested":[{{"body_w":"alpha zeta mid","flag_w":"alpha zeta{}"}}]}})",
                            i, i == 0 ? " mid" : "", i == 0 ? " mid" : "");
    input.addRaw([&](auto& doc, auto& mr) { ASSERT_TRUE(api::read_json(doc, json, mr)); });
    ASSERT_TRUE(helper.submit(input.commit()).success);
  }
  readers([&](auto direct, auto cached, auto& counts) {
    auto search = [&](auto reader) {
      auto req = request(reader);
      scored(*req).rawQuery() = qb::boolean(req->mr, {
          qb::toParent(req->mr, "child_nested", qb::phraseWords(req->mr, body, {first, second})),
          qb::match(req->mr, body, witness)});
      auto& nested = req->topDocs("nested").countLimit().limit(1).getScores()
          .fields({"_score_"}).documentFormat(api::DocFormat::COLUMNS);
      nested.rawOp().domain.emplace().to = "child_nested";
      nested.phraseTerms(body, {first, second, witness});
      return req;
    };
    auto control = search(direct);
    control->execute(-2);
    auto req = search(cached);
    req->execute(-2);
    compareAnswer(*req, *control, "q", 1);
    compareAnswer(*req, *control, "nested", 2);
    checkStats(*req, body, witness, 1, 1);
    auto& nested = req->pinView("child_nested");
    auto& cache = **req->createPlanningContext(*nested)->sharedTermFacts;
    auto* field = cache.getCachedFieldInfo("child_nested.body_w");
    ASSERT_NE(nullptr, field);
    for (auto term : {first, second, witness}) {
      auto entry = field->termInfos.find(term);
      ASSERT_NE(field->termInfos.end(), entry);
      EXPECT_EQ(2, entry->second.termStats.docFreq);
      EXPECT_EQ(2, entry->second.termStats.totalTermFreq);
    }

    auto joined = [&](auto reader) {
      auto joinedReq = request(reader);
      scored(*joinedReq).rawQuery() = qb::boolean(joinedReq->mr, {
          qb::match(joinedReq->mr, body, first),
          qb::toParent(joinedReq->mr, "child_nested", qb::match(joinedReq->mr, "flag_w", witness))});
      return joinedReq;
    };
    auto directJoin = joined(direct);
    directJoin->execute(-2);
    auto warm = joined(cached);
    warm->execute(-2);
    ASSERT_TRUE(warm->ok()) << warm->errorMsg();
    auto joinedReq = joined(cached);
    auto calls = counts.sourceReads();
    EXPECT_TRUE(deadAsks(*joinedReq, counts, *cached, 1).empty());
    compareAnswer(*joinedReq, *directJoin, "q", 1);
    EXPECT_EQ(calls, counts.sourceReads());
    checkStats(*joinedReq, body, first, 2, 2);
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

TEST_P(ConstrainedReadBaselineTest, SmallPageReadsHitChunksAndOrdinalPoints) {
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
    const auto& idField = *postings.fieldInfo("id");
    auto id = idField.ordColumn()->values();
    uint64_t width = OrdColumnFormat::directWidth(idField.indexedTotals().numTerms, 1);  // Every doc has an id.
    auto* field = postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
    auto stored = field->stored()->chunks();
    StoredFieldsReader oracle(postings, *field);
    std::vector<int64_t> docs, offsets;
    oracle.readChunkDirectory(docs, offsets);
    ASSERT_GT(offsets.size(), 1u);
    ASSERT_GE(docs[1], 10);
    for (bool text : {false, true}) {
      auto slice = text ? stored : id;
      if (text) slice.bytes = offsets[1];
      const auto kind = text ? PartKind::STORED : PartKind::COLUMN;
      auto run = [&](const auto& reader) {
        auto req = request(reader);
        scored(*req).matchQuery(body, witness).fields({text ? "payload" : "id"});
        return req;
      };
      auto control = run(direct);
      control->execute(-2);
      ASSERT_OK(control);
      auto req = run(cached);
      req->testForceOrdinalPoints = true;
      Asks expected, actual;
      if (text) {
        addAsk(expected, postings.core(), slice, kind);
      } else {
        for (int doc = 0; doc < 10; ++doc) {
          uint64_t begin = doc * width / 8;
          addAsk(expected, postings.core(), id.subSlice(begin, ((doc + 1) * width + 7) / 8 - begin), kind);
        }
      }
      counts.observeChecks([&](std::string_view name, ReadExtent extent, PartKind asked) {
        if (asked == kind) actual.emplace(name, asked, extent.offset(), extent.length());
      });
      auto clear = scope_guard([&] { counts.observeChecks({}); });
      req->execute(-2);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(10, req->getMatchCount("q"));
      auto values = [&](LocalReq& query) {
        return std::get<api::ColStr>(query.docList("q")->columns.at(text ? "payload" : "id").kind).v;
      };
      EXPECT_TRUE(std::ranges::equal(values(*control), values(*req)));
      EXPECT_EQ(expected, actual);
    }
  });
}

INSTANTIATE_TEST_SUITE_P(ReferenceAndProduction, ConstrainedReadBaselineTest, ::testing::Bool());

} // namespace
} // namespace luxir::test
