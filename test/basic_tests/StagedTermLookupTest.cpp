// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/PhrasePositionProbe.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/RawTermField.h"
#include "test/StrictStorage.h"
#include "test/ReadSources.h"
#include "test/TestReadScope.h"
#include "luxir/query/TermFactsCache.h"
#include "luxir/query/QueryPruning.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/ToParentQuery.h"
#include "luxir/search/OwnershipRelation.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/ApiError.h"
#include "test/CacheTestUtils.h"
#include <future>
#include <numeric>

using namespace luxir;
using namespace luxir::test;

namespace {

class StagedTermLookupTest : public ::testing::TestWithParam<bool> {
protected:
  std::shared_ptr<StrictStorageCounters> counters() {
    auto previous = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = previous; });
    return std::make_shared<StrictStorageCounters>(minCacheChunk());
  }
};

const TermsEnum::PostingsState* resolveTerm(TermFactsCache& cache, CachedFieldInfo& field,
    std::string_view key, uint8_t products = TERM_DOCS | TERM_POSITIONS) {
  auto* info = cache.getCachedTerminfo(field, key, TERM_STATS | products);
  return info ? info->statsState(0) : nullptr;
}

std::vector<RawTermSpec> rawTerms(int count, bool longNames = false) {
  std::vector<RawTermSpec> terms;
  for (int i = 0; i < count; ++i) {
    auto name = std::format("t{:05d}", i);
    if (longNames) name += std::string(180, (char)('a' + i % 26));
    RawTermSpec term{name, {{800000 + i * 2, i % 3 == 0 ? 3 : 1}}};
    if (i % 3 == 2) term.docs.push_back({800001 + i * 2, 2});
    terms.push_back(std::move(term));
  }
  return terms;
}

void checkDocs(const TermsEnum::PostingsState& state, const RawTermSpec& expected) {
  DocsPosEnum docs(state);
  std::optional<PosEnum> positions;
  if (state.hasPositions) positions.emplace(docs);
  for (const auto& doc : expected.docs) {
    ASSERT_EQ(doc.docid, docs.nextDoc());
    if (state.hasFreqs) { EXPECT_EQ(doc.tf, docs.termFreq()); }
    if (state.hasPositions) {
      positions->startPositions();
      for (int i = 0; i < doc.tf; ++i) EXPECT_EQ(i * 2, positions->nextPosition());
    }
  }
  EXPECT_EQ(DocsEnumMeta::END, docs.nextDoc());
}

// Open the real committed catalog through either cache, without reusing resident cores.
class CachedIndex {
public:
  StrictDirectory dir;
  IndexReader reader;

private:
  static auto snapshot(CollectionHelper& collection) {
    auto result = *collection.getIndexWriter()->snapshots.snapshot();
    result.openCores.clear();
    return result;
  }
public:
  CachedIndex(CollectionHelper& collection, std::shared_ptr<StrictStorageCounters> counts,
              std::shared_ptr<FilterCache> filterCache = nullptr)
      : dir(std::shared_ptr<Directory>(collection.getIndexWriter(), &collection.getIndexWriter()->dir),
            counts, StrictWholeFiles::DENY), reader(dir, snapshot(collection), nullptr, std::move(filterCache)) {}
};

struct ProjectedWeight {
  MemPool pool;
  TermReadBatch batch;
  std::optional<TermFactsCache> cache;
  Query::PlanningContext planning;
  ReadDeclarer projection;
  google::protobuf::Arena arena;
  int handoffs = 0;

  explicit ProjectedWeight(IndexReader& reader)
      : planning(pool, reader), projection(std::pmr::new_delete_resource()) {
    planning.sharedTermFacts = &cache;
    planning.termReadBatch = &batch;
  }

  void arm() {
    batch.owner = this;
    batch.onMiss = [](void* owner, const TermReadBatch::Demand& demand) {
      auto& fixture = *static_cast<ProjectedWeight*>(owner);
      ++fixture.handoffs;
      TermFactsCache* caches[] = {&fixture.cache.value()};
      TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, &demand, &fixture.projection);
    };
  }
};

bool asked(const StrictStorageCounters& counts, SegmentCore& core, field_parts::Slice slice) {
  return slice.bytes && counts.fileStats(Postings::getIndexFileName(core.segmentName(), slice.location.filenum()))
      .parts.contains({slice.location.offset(), slice.bytes});
}

TEST_P(StagedTermLookupTest, AdjacentPositionsWithGroupedAndPulsedTerms) {
  CollectionHelper collection;
  CollectionHelper::UpdateBuilder update;
  for (int i = 0; i < 256; ++i) {
    update.add(flatdoc("id", std::to_string(i), "body_w", std::format("needle term{}", i)));
  }
  ASSERT_TRUE(collection.submit(update.commit()).success);
  CachedIndex index(collection, counters());
  ASSERT_EQ(1u, index.reader.segments().size());
  auto& postings = index.reader.segments().front().postingsReader();
  auto* field = postings.fieldInfo("body_w");
  ASSERT_NE(nullptr, field);

  TestReadScope reads;
  MemPool pool;
  auto check = [](const char* path, auto&& lookup) {
    SCOPED_TRACE(path);
    auto first = lookup("needle");
    auto second = lookup("term123");
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    EXPECT_EQ(256, first->docFreq);
    EXPECT_EQ(1, second->docFreq);
    EXPECT_TRUE(matchesAdjacentFirstPositions(*first, *second));
  };
  TermFactsCache cache(pool, index.reader);
  auto& cachedField = *cache.getCachedFieldInfo("body_w");
  check("resolver", [&](std::string_view term) { return resolveTerm(cache, cachedField, term); });
  TermsEnum whole(pool, postings, *field);
  check("whole", [&](std::string_view term) -> std::optional<TermsEnum::PostingsState> {
    if (!whole.seek(term)) return std::nullopt;
    return whole.postingsState();
  });
}

void indexRoutingTerms(CollectionHelper& collection) {
  collection.getIndexWriter()->setMergeFactor(100);
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(collection.indexAll({flatdoc("id", std::format("{}a", i), "body_w", "a b", "price_i", (int64_t)i),
                                     flatdoc("id", std::format("{}b", i), "body_w", "a", "price_i", (int64_t)i),
                                     flatdoc("id", std::format("{}c", i), "body_w", "b", "price_i", (int64_t)i),
                                     flatdoc("id", std::format("{}d", i), "body_w", "c", "price_i", (int64_t)i)},
                                    UpdateMessage::COMMIT).success);
  }
}

TEST_P(StagedTermLookupTest, ColdAndWarmCodecParityAcrossPartialBlocksAndRunSplits) {
  for (auto flags : {FieldType::INDEX_DOCS, FieldType::INDEX_DOCS_FREQS_POSITIONS}) {
    for (int blockTerms : {7, 32}) {
      auto saved = TextWriter::setRunSplitBytesForTests(blockTerms == 7 ? 0 : UINT64_MAX);
      auto restore = scope_guard([&] { TextWriter::setRunSplitBytesForTests(saved); });
      auto ram = std::make_shared<RAMDir>();
      MemPool writerPool;
      std::unique_ptr<SegmentCore> original;
      auto terms = rawTerms(67);
      buildRawField(*ram, writerPool, flags, terms, original, blockTerms);
      auto counts = counters();
      StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
      IndexReader reader(dir, rawTermSnapshot(*original));
      for (int pass = 0; pass < 2; ++pass) {
        OperationReadScope reads;
        ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
        MemPool pool;
        TermFactsCache cache(pool, reader);
        auto& field = *cache.getCachedFieldInfo("f");
        auto before = counts->readCounts();
        auto sources = counts->sourceReads();
        for (const auto& term : terms) {
          auto* state = resolveTerm(cache, field, term.name);
          ASSERT_TRUE(state) << term.name;
          checkDocs(*state, term);
        }
        EXPECT_FALSE(resolveTerm(cache, field, "t00000!"));
        EXPECT_FALSE(resolveTerm(cache, field, "t99999"));
        if (pass) {
          EXPECT_EQ(sources, counts->sourceReads());
          EXPECT_EQ(before.rounds, counts->readCounts().rounds);
          // Outside a request, each lookup lends its routing and its block through a ledger of their own.
          EXPECT_LE(counts->readCounts().ledgers, before.ledgers + 1 + 2 * (terms.size() + 2));
        }
      }
    }
  }
}

TEST_P(StagedTermLookupTest, SingleBlockZeroWidthOffsetsAndInlineOrExternalPulse) {
  for (int tf : {1, 3}) {
    auto ram = std::make_shared<RAMDir>();
    MemPool pool;
    std::unique_ptr<SegmentCore> original;
    RawTermSpec term{"only", {{900000, tf}}};
    buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, {term}, original);
    auto counts = counters();
    StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, rawTermSnapshot(*original));
    auto& core = reader.segments()[0].postingsReader().core();
    auto* field = core.rootReader().fieldInfo("f");
    EXPECT_EQ(0u, field->terms()->blockOffsets(1).bytes);
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    TermFactsCache cache(pool, reader);
    auto& cachedField = *cache.getCachedFieldInfo("f");
    auto* state = resolveTerm(cache, cachedField, term.name);
    ASSERT_TRUE(state);
    auto& facts = cachedField.termInfos.at(term.name).cold->segments[0].facts;
    EXPECT_EQ(0u, facts.docs.bytes);
    EXPECT_EQ(tf != 1, facts.positions.bytes != 0);
    checkDocs(*state, term);
  }
}

TEST_P(StagedTermLookupTest, ColdFrontierSurvivesReclamationBeforeStreamBinding) {
  for (auto cutoff : {(uint64_t)0, UINT64_MAX}) {
    auto saved = TermReadResolver::setSmallDictionaryBytesForTests(cutoff);
    auto restore = scope_guard([&] { TermReadResolver::setSmallDictionaryBytesForTests(saved); });
    auto ram = std::make_shared<RAMDir>();
    MemPool pool;
    std::unique_ptr<SegmentCore> original;
    auto terms = rawTerms(1025, true);
    buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, terms, original);
    auto counts = counters();
    StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, rawTermSnapshot(*original));
    auto& core = reader.segments()[0].postingsReader().core();
    counts->discardUnpinned();
    auto* field = core.rootReader().fieldInfo("f");
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    TermFactsCache cache(pool, reader);
    auto& cachedField = *cache.getCachedFieldInfo("f");
    auto* term = cache.getCachedTerminfo(cachedField, terms[500].name, TERM_STATS);
    ASSERT_TRUE(term);
    auto* facts = &term->cold->segments[0].facts;
    auto frontier = facts->state.termImpactFrontier;
    ASSERT_GT(frontier.len, 0u);
    EXPECT_LE(frontier.len, 1538u);
    std::string copy(frontier.ptr, frontier.len);
    EXPECT_GT(counts->discardUnpinned(), 0u);
    // The reference engine only discards explicitly; production executes its real retire/scan/discard protocol.
    TermsEnum exact(pool, core.rootReader(), *field, TermsEnum::Exact{});
    exact.bindRouting(field->termBlockOffsets().bytes ? core.slice(field->termBlockOffsets(), PartKind::TERM_OFFSETS) : ReadView(),
                      core.slice(field->termTrie(), PartKind::TERM_TRIE));
    auto part = exact.blockPart(exact.routeBlock(terms[500].name));
    OperationReadScope probe;
    EXPECT_FALSE(probe.scope.tryPin(core.part(part.slice, PartKind::TERM_BLOCKS).whole()));
    EXPECT_EQ(copy, std::string(frontier.ptr, frontier.len));
    auto* state = resolveTerm(cache, cachedField, terms[500].name);
    ASSERT_TRUE(state);
    checkDocs(*state, terms[500]);
    EXPECT_EQ(copy, std::string(state->termImpactFrontier.ptr, state->termImpactFrontier.len));
    for (auto [part, run] : {std::pair{facts->docs, field->terms()->runs[0].docs},
                             std::pair{facts->positions, field->terms()->runs[0].positions}}) {
      ASSERT_LT(part.bytes, run.bytes);
      auto name = Postings::getIndexFileName(core.segmentName(), part.location.filenum());
      auto asked = counts->fileStats(name).parts;
      EXPECT_TRUE(asked.contains({part.location.offset(), part.bytes}));
      EXPECT_FALSE(asked.contains({run.location.offset(), run.bytes}));
    }
  }
}

TEST_P(StagedTermLookupTest, WarmBlockIsReturnedWithNoRoundAndOneRoutingPin) {
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  auto terms = rawTerms(67);
  buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, terms, original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  auto& core = reader.segments()[0].postingsReader().core();
  auto* field = core.rootReader().fieldInfo("f");
  {
    TestReadScope warm;
    TermsEnum whole(pool, core.rootReader(), *field);
    ASSERT_TRUE(whole.seek(terms[2].name));
    whole.postingsState();
  }
  OperationReadScope reads;
  auto before = counts->readCounts();
  auto sources = counts->sourceReads();
  auto checks = counts->totalChecks();
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  TermFactsCache cache(pool, reader);
  auto& cachedField = *cache.getCachedFieldInfo("f");
  auto* state = resolveTerm(cache, cachedField, terms[2].name);
  ASSERT_TRUE(state);
  auto after = counts->readCounts();
  EXPECT_EQ(GetParam() ? 2u : 4u, after.virtualPins - before.virtualPins);
  EXPECT_EQ(5u, counts->totalChecks() - checks); // Two routing kinds share one pin; block, docs and positions each pin.
  EXPECT_EQ(0u, after.rounds - before.rounds);
  EXPECT_EQ(3u, after.ledgers - before.ledgers); // Docs and positions stay. Routing and the block are lent.
  EXPECT_EQ(sources, counts->sourceReads());
  counts->discardUnpinned();
  TermsEnum exact(pool, core.rootReader(), *field, TermsEnum::Exact{});
  exact.bindRouting(core.slice(field->termBlockOffsets(), PartKind::TERM_OFFSETS),
                    core.slice(field->termTrie(), PartKind::TERM_TRIE));
  auto part = exact.blockPart(exact.routeBlock(terms[2].name));
  auto block = core.slice(part.slice, PartKind::TERM_BLOCKS);
  auto frontier = state->termImpactFrontier;
  ASSERT_GT(frontier.len, 0u);
  EXPECT_TRUE(std::less<>()(frontier.ptr, block.data()) || std::greater_equal<>()(frontier.ptr, block.data() + block.size()));
  checkDocs(*state, terms[2]);
}

TEST_P(StagedTermLookupTest, StatsDocsPositionsUpgradeWithoutReseekingOrDoubleCounting) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.index(flatdoc("id", "one", "body_w", "alpha alpha beta"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(collection.index(flatdoc("id", "two", "body_w", "alpha beta"), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  ASSERT_TRUE(field && field->staged());
  auto* stats = cache.getCachedTerminfo(*field, "alpha", TERM_STATS);
  ASSERT_TRUE(stats);
  EXPECT_EQ(2, stats->termStats.docFreq);
  EXPECT_EQ(3, stats->termStats.totalTermFreq);
  for (size_t i = 0; i < reader.segments().size(); ++i) {
    EXPECT_EQ(TERM_STATS, stats->available(i));
    EXPECT_EQ(nullptr, stats->postingsStates[i]);
    EXPECT_NE(nullptr, stats->statsState(i));
    EXPECT_THROW(stats->useDocsEnum<DocsEnumTier::DOCS>(pool, reader.segments()[i]), ApiError);
    EXPECT_THROW(stats->useDocsEnum<DocsEnumTier::POSITIONS>(pool, reader.segments()[i]), ApiError);
  }
  auto* docs = cache.getCachedTerminfo(*field, "alpha", TERM_DOCS);
  ASSERT_EQ(stats, docs);
  auto* state = docs->postingsStates[0];
  ASSERT_NE(nullptr, state);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, docs->available(0));
  EXPECT_THROW(docs->useDocsEnum<DocsEnumTier::POSITIONS>(pool, reader.segments()[0]), ApiError);
  auto pins = counts->totalChecks();
  auto* phrase = cache.getCachedTerminfo(*field, "alpha", TERM_DOCS | TERM_POSITIONS);
  ASSERT_EQ(docs, phrase);
  EXPECT_EQ(state, phrase->postingsStates[0]);
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, phrase->available(0));
  EXPECT_LE(counts->totalChecks() - pins, reader.segments().size()); // Only previously unbound positions.
  Similarity::TermStats totals;
  EXPECT_TRUE(cache.lookupTermStats(*field, "alpha", totals));
  EXPECT_EQ(2, totals.docFreq);
  EXPECT_EQ(3, totals.totalTermFreq);
  auto checks = counts->totalChecks();
  EXPECT_EQ(nullptr, cache.getCachedTerminfo(*field, "zzzz", TERM_STATS | TERM_DOCS | TERM_POSITIONS));
  EXPECT_EQ(checks, counts->totalChecks()); // Catalog absence before constructing a cursor or reading routing.
}

TEST_P(StagedTermLookupTest, FailedBindingKeepsFoundFactsAndCanRetry) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.index(flatdoc("id", "one", "body_w", "alpha alpha beta"), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot(); snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  auto* stats = cache.getCachedTerminfo(*field, "alpha", TERM_STATS);
  ASSERT_TRUE(stats);
  counts->failNextRounds(1);
  EXPECT_THROW(cache.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS | TERM_POSITIONS), FileIOException);
  EXPECT_EQ(CachedTermInfo::SegmentFacts::Status::FOUND, stats->cold->segments[0].status);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, stats->available(0));
  EXPECT_EQ(stats, cache.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS | TERM_POSITIONS));
  EXPECT_EQ(1, stats->termStats.docFreq);
  EXPECT_EQ(2, stats->termStats.totalTermFreq);
}

TEST_P(StagedTermLookupTest, AChildViewSkipsSegmentsWithoutItsRowSpace) {
  CollectionHelper collection;
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"one","child_nested":[{"body_w":"alpha alpha"}]})", arena));
  });
  ASSERT_TRUE(collection.submit(input.commit()).success);
  ASSERT_TRUE(collection.index(flatdoc("id", "two", "parent_w", "alpha"), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot(); snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
  IndexReader root(dir, snapshot);
  auto reader = root.view("child_nested");
  ASSERT_TRUE(reader);
  ASSERT_EQ(2u, reader->segments().size());
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, *reader);
  auto* field = cache.getCachedFieldInfo("child_nested.body_w");
  ASSERT_NE(nullptr, field);
  auto* term = cache.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS | TERM_POSITIONS);
  ASSERT_NE(nullptr, term);
  EXPECT_EQ(1, term->termStats.docFreq);
  EXPECT_EQ(2, term->termStats.totalTermFreq);
  int absent = 0;
  for (const auto& segment : term->cold->segments) absent += segment.status == CachedTermInfo::SegmentFacts::Status::ABSENT;
  EXPECT_EQ(1, absent);
}

TEST_P(StagedTermLookupTest, SmallDictionaryJoinsColdRoutingAtThePolicyBoundary) {
  CollectionHelper collection;
  std::string body, tail;
  for (const auto& term : rawTerms(257, true)) body += term.name + ' ';
  for (const auto& term : rawTerms(1025, true)) tail += term.name + ' ';
  ASSERT_TRUE(collection.index(flatdoc("id", "one", "body_w", body, "tail_w", tail), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot(); snapshot.openCores.clear();
  for (bool small : {false, true}) {
    auto counts = counters();
    StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, snapshot);
    counts->discardUnpinned();
    auto& postings = reader.segments()[0].postingsReader();
    auto* field = postings.fieldInfo("body_w");
    auto dictionary = field->terms()->dictionaryBlocks();
    ASSERT_LT(dictionary.bytes, TermReadResolver::SMALL_DICTIONARY_BYTES);
    auto saved = TermReadResolver::setSmallDictionaryBytesForTests(dictionary.bytes - (small ? 0 : 1));
    auto restore = scope_guard([&] { TermReadResolver::setSmallDictionaryBytesForTests(saved); });
    MemPool pool;
    OperationReadScope reads;
    TermsEnum exact(pool, postings, *field, TermsEnum::Exact{});
    bool coldRouting = false;
    exact.routingParts([&](auto part, auto kind) {
      coldRouting |= !reads.scope.tryPin(postings.core().part(part, kind).whole()).has_value();
    });
    ASSERT_TRUE(coldRouting); // A second field separates routing from the catalog's pinned chunk.
    std::vector<std::vector<PartKind>> rounds;
    counts->observeRounds([&](auto asks) {
      rounds.emplace_back();
      for (const auto& ask : asks) rounds.back().push_back(ask.kind);
    });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    TermFactsCache cache(pool, reader);
    auto& cachedField = *cache.getCachedFieldInfo("body_w");
    ASSERT_TRUE(resolveTerm(cache, cachedField, rawTerms(1, true)[0].name, 0));
    ASSERT_FALSE(rounds.empty());
    EXPECT_EQ(small, std::ranges::find(rounds[0], PartKind::TERM_BLOCKS) != rounds[0].end());
    EXPECT_EQ(small ? 1u : 2u, rounds.size());
  }
}

TEST_P(StagedTermLookupTest, SourceFailureDrainsAndTheNextDemandRetries) {
  class Sources final : public DelegatingDirectory {
  public:
    std::map<std::string, std::shared_ptr<GatedReadSource>, std::less<>> gates;
    explicit Sources(std::shared_ptr<Directory> inner) : DelegatingDirectory(inner) {
      std::vector<Directory::FileInfo> files;
      inner->listFiles(files);
      for (const auto& file : files) gates[file.name] = std::make_shared<GatedReadSource>(
          std::make_shared<CountingReadSource>(inner->openSource(file.name)));
    }
    std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions = {}) override {
      auto it = gates.find(name);
      return it == gates.end() ? nullptr : it->second;
    }
  };
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  auto terms = rawTerms(1025, true);
  buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, terms, original);
  auto sources = std::make_shared<Sources>(ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto drive = [&](auto&& work, bool fail) {
    auto future = std::async(std::launch::async, work);
    auto drain = scope_guard([&] {
      for (const auto& [name, source] : sources->gates) source->setEnqueueLimit(0);
      for (const auto& [name, source] : sources->gates) for (auto ticket : source->pending()) source->complete(ticket);
      if (future.valid()) future.wait();
      for (const auto& [name, source] : sources->gates) source->setEnqueueLimit(SIZE_MAX);
    });
    EXPECT_TRUE(waitForCache([&] {
      for (const auto& [name, source] : sources->gates) {
        auto pending = source->pending();
        for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
          source->complete(*it, fail ? std::make_exception_ptr(FileIOException("staged source failure")) : nullptr);
        }
      }
      return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }));
    future.get();
  };
  auto snapshot = rawTermSnapshot(*original);
  std::unique_ptr<IndexReader> reader;
  ASSERT_NO_THROW(drive([&] { reader = std::make_unique<IndexReader>(dir, snapshot); }, false));
  counts->discardUnpinned();
  auto saved = TermReadResolver::setSmallDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallDictionaryBytesForTests(saved); });
  OperationReadScope reads;
  TermFactsCache cache(pool, *reader);
  auto& field = *cache.getCachedFieldInfo("f");
  auto work = [&] {
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    auto* state = resolveTerm(cache, field, terms[500].name);
    ASSERT_TRUE(state);
    checkDocs(*state, terms[500]);
  };
  EXPECT_THROW(drive(work, true), FileIOException);
  ASSERT_NO_THROW(drive(work, false));
  for (const auto& [name, source] : sources->gates) EXPECT_TRUE(source->pending().empty());
}

TEST_P(StagedTermLookupTest, RootMasksUpgradeOnlyConsumerStreamsAndKeepViewStats) {
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(100);
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(collection.indexAll({flatdoc("id", std::format("{}a", i), "body_w", "alpha alpha beta", "price_i", (int64_t)i),
                                     flatdoc("id", std::format("{}b", i), "body_w", "alpha alpha beta", "price_i", (int64_t)i)},
                                    UpdateMessage::COMMIT).success);
  }
  auto counts = counters();
  CachedIndex index(collection, counts);
  ASSERT_EQ(3u, index.reader.segments().size());
  TestReadScope reads;
  MemPool pool;
  google::protobuf::Arena arena;
  Query::PlanningContext planning(pool, index.reader);
  std::optional<TermFactsCache> facts;
  planning.sharedTermFacts = &facts;
  auto& context = *Query::Context::create(&arena, planning);
  TermQuery term("body_w", "alpha");
  std::string_view words[] = {"alpha", "beta"};
  int32_t offsets[] = {0, 1};
  PhraseQuery phrase("body_w", words, offsets);
  NumericPredicateQuery first("price_i", 0, 0), last("price_i", 2, 2);
  Query* required[] = {&term};
  Query* phraseRequired[] = {&phrase};
  Query* firstFilter[] = {&first};
  Query* lastFilter[] = {&last};
  BooleanQuery a(required, {}, {}, firstFilter), b(phraseRequired, {}, {}, lastFilter);
  a.validateLogical(planning); b.validateLogical(planning);
  ReadDeclarer declarations;
  declarations.root(a, planning, Query::NEED_SCORES);
  declarations.root(b, planning, Query::NEED_SCORES);
  auto* field = facts->getCachedFieldInfo("body_w");
  auto& demand = *field->termInfos.at("alpha").cold->requested;
  EXPECT_TRUE(demand.docs.test(0)); EXPECT_FALSE(demand.docs.test(1)); EXPECT_TRUE(demand.docs.test(2));
  EXPECT_FALSE(demand.positions.test(0)); EXPECT_FALSE(demand.positions.test(1)); EXPECT_TRUE(demand.positions.test(2));
  context.createRootWeight(a, Query::NEED_SCORES);
  auto& alpha = field->termInfos.at("alpha");
  EXPECT_EQ(6, alpha.termStats.docFreq);
  EXPECT_EQ(12, alpha.termStats.totalTermFreq);
  auto* state = alpha.postingsStates[0];
  ASSERT_NE(nullptr, state);
  for (size_t i = 0; i < 3; ++i) {
    auto& core = index.reader.segments()[i].postingsReader().core();
    EXPECT_EQ(i == 0, asked(*counts, core, alpha.cold->segments[i].facts.docs));
    EXPECT_FALSE(asked(*counts, core, alpha.cold->segments[i].facts.positions));
    EXPECT_EQ(i == 0, asked(*counts, core, field->segInfos.at(i)->normsValues(2)));
  }
  // Root construction restored the standalone context's unrestricted binding.
  auto* beta = context.getCachedTerminfo(*field, "beta", TERM_STATS | TERM_DOCS);
  for (size_t i = 0; i < 3; ++i) EXPECT_EQ(TERM_STATS | TERM_DOCS, beta->available(i));
  context.createRootWeight(b, Query::NEED_SCORES);
  EXPECT_EQ(state, alpha.postingsStates[0]);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, alpha.available(0));
  EXPECT_EQ(TERM_STATS, alpha.available(1));
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, alpha.available(2));
  EXPECT_EQ(nullptr, alpha.postingsStates[1]);
  EXPECT_EQ(2, alpha.docFreq(1));
  EXPECT_NE(nullptr, alpha.statsState(1));
  // A later unrestricted phrase upgrades positions at 0 and both streams at 1.
  phrase.validateLogical(planning);
  declarations.root(phrase, planning, 0);
  context.createRootWeight(phrase, 0);
  EXPECT_EQ(state, alpha.postingsStates[0]);
  for (size_t i = 0; i < 3; ++i) EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, alpha.available(i));
  auto checks = counts->totalChecks();
  Similarity::TermStats stats;
  EXPECT_TRUE(facts->lookupTermStats(*field, "alpha", stats));
  EXPECT_EQ(6, stats.docFreq); EXPECT_EQ(12, stats.totalTermFreq);
  context.createRootWeight(a, Query::NEED_SCORES);
  EXPECT_EQ(checks, counts->totalChecks());
}

TEST_P(StagedTermLookupTest, ProhibitedRoutingCannotPublishOutsideItsConsumerMask) {
  auto previous = std::exchange(StrictStorageCounters::productionEngine, GetParam());
  auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = previous; });
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode node(config);
  CollectionHelper collection(node);
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  collection.getIndexWriter()->snapshots.readers.filterCache = cache;
  ASSERT_NO_FATAL_FAILURE(indexRoutingTerms(collection));
  auto reader = collection.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  {
    auto req = localReq(collection.getSearchEngine());
    auto excluded = qb::boolean(req->mr, {qb::match(req->mr, "body_w", "a")}, {}, {},
                                {qb::match(req->mr, "body_w", "b")});
    req->topDocs().countLimit().limit(10).rawQuery() = qb::boolean(req->mr,
        {qb::range(req->mr, "price_i", qb::valI64(req->mr, 0), nullptr, qb::valI64(req->mr, 0), nullptr)},
        {}, {excluded});
    req->execute(1);
    EXPECT_OK(req);
    EXPECT_EQ(3, req->getMatchCount());
  }
  EXPECT_GT(cache->counters().builds, 0u);
  TermQuery b("body_w", "b");
  FilterKeyContext keys{.schemaGen = collection.collection().getSchema()->gen_, .timeZone = {}};
  {
    MemPool pool;
    Query::Context context(pool, *reader, {}, nullptr, keys);
    auto* use = context.getFilterUse(b);
    ASSERT_NE(nullptr, use);
    auto first = use->look(0);
    ASSERT_TRUE(first);
    EXPECT_EQ(2, first->card());
    EXPECT_FALSE(use->look(1));
  }
  {
    auto req = localReq(collection.getSearchEngine());
    req->topDocs().countLimit().limit(10).rawQuery() = qb::boolean(req->mr, {}, {}, {},
        {qb::match(req->mr, "body_w", "b"),
         qb::range(req->mr, "price_i", qb::valI64(req->mr, 1), nullptr, qb::valI64(req->mr, 1), nullptr)});
    req->execute(1);
    EXPECT_OK(req);
    EXPECT_EQ(2, req->getMatchCount());
  }
  MemPool pool;
  Query::Context context(pool, *reader, {}, nullptr, keys);
  auto second = context.getFilterUse(b)->look(1);
  ASSERT_TRUE(second);
  EXPECT_EQ(2, second->card());
  EXPECT_TRUE(second->docSet()->get(0)); EXPECT_FALSE(second->docSet()->get(1));
  EXPECT_TRUE(second->docSet()->get(2)); EXPECT_FALSE(second->docSet()->get(3));
}

TEST_P(StagedTermLookupTest, LocalRestrictionLeavesCompoundCacheComplete) {
  CollectionHelper collection;
  for (int segment : {0, 1}) {
    auto id = std::to_string(segment);
    ASSERT_TRUE(collection.indexAll({
        flatdoc("id", id + "a", "body_w", "a b", "price_i", segment),
        flatdoc("id", id + "b", "body_w", "a", "price_i", segment),
        flatdoc("id", id + "c", "body_w", "a b", "price_i", segment),
        flatdoc("id", id + "d", "body_w", "live", "price_i", segment),
    }, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(collection.deleteById("1a", UpdateMessage::COMMIT).success);
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  CachedIndex index(collection, counters(), cache);
  ASSERT_TRUE(cache->onReaderPublished(index.reader));
  auto reader = std::shared_ptr<IndexReader>(&index.reader, [](IndexReader*) {});
  auto direct = collection.getIndexWriter()->snapshots.readers.getReader();
  FilterKeyContext keys{.schemaGen = collection.collection().getSchema()->gen_, .timeZone = {}};
  TermQuery a("body_w", "a"), b("body_w", "b"), live("body_w", "live");
  Query* clauses[] = {&a, &b};
  BooleanQuery conjunction(clauses, {}, {}, {});
  ConstantScoreQuery compound(&conjunction);
  auto run = [&](bool restricted, const std::shared_ptr<IndexReader>& view) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = view;
    auto& mr = req->mr;
    auto key = qb::constantScore(mr, qb::boolean(mr, {qb::match(mr, "body_w", "a"),
                                                   qb::match(mr, "body_w", "b")}), 1.0f);
    auto range = qb::range(mr, "price_i", qb::valI64(mr, 0), nullptr, qb::valI64(mr, 0), nullptr);
    auto used = restricted ? qb::boolean(mr, {key}, {}, {}, {range})
        : qb::boolean(mr, {key}, {}, {}, {qb::match(mr, "body_w", "a")});
    auto& top = req->topDocs().countLimit().limit(10).getScores().fields({"_version_", "_score_"});
    top.rawQuery() = qb::boolean(mr, {}, {used, qb::match(mr, "body_w", "live")}, {}, {}, 1);
    req->execute(-2);
    return req;
  };
  auto check = [&](bool restricted) {
    auto actual = run(restricted, reader);
    auto expected = run(restricted, direct);
    ASSERT_TRUE(actual->ok()) << actual->errorMsg();
    ASSERT_TRUE(expected->ok()) << expected->errorMsg();
    ASSERT_EQ(restricted ? 4 : 5, actual->getMatchCount());
    EXPECT_EQ(expected->getMatchCount(), actual->getMatchCount());
    EXPECT_TRUE(std::ranges::equal(std::get<api::ColFloat>(expected->docList()->columns.at("_score_").kind).v,
                                   std::get<api::ColFloat>(actual->docList()->columns.at("_score_").kind).v));
    EXPECT_TRUE(std::ranges::equal(std::get<api::ColInt>(expected->docList()->columns.at("_version_").kind).v,
                                   std::get<api::ColInt>(actual->docList()->columns.at("_version_").kind).v));
  };
  ASSERT_NO_FATAL_FAILURE(check(true));
  {
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader, {}, nullptr, keys);
    auto* use = context.getFilterUse(compound);
    ASSERT_NE(nullptr, use);
    EXPECT_FALSE(use->look(1));
    EXPECT_EQ(FilterCache::Probe::Kind::BYPASS, use->probe(1, FilterCache::Work::assumed().observedOnly()).kind());
  }
  {
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader, {}, nullptr, keys);
    auto& planning = context.planningContext();
    compound.validateLogical(planning);
    ReadVerification verification(false);
    verification.root(compound, planning, Query::NEED_SCORES);
    verification.root(compound, planning, 0);
    auto* scored = context.createRootWeight(compound, Query::NEED_SCORES);
    auto* raw = context.createRootWeight(compound, 0);
    ASSERT_NE(scored, raw);
    auto* use = context.getFilterUse(compound);
    ASSERT_NE(nullptr, use);
    for (auto& segment : index.reader.segments()) {
      auto ord = (size_t)segment.ord;
      auto before = cache->counters();
      bool hit = use->look(ord).has_value();
      auto* supplier = QueryPrep::filterSupplier(pool, *scored, use, index.reader, segment,
          QueryPrep::FilterSupplierMode::EXHAUSTIVE_CLAUSE, 0, Query::SupplierExecutionMode::ORDINARY,
          FilterCache::Work::nanoseconds(1000000), raw, 1.0f);
      ASSERT_NE(nullptr, supplier);
      EXPECT_EQ(before.builds + !hit, cache->counters().builds);
      auto candidate = use->look(ord);
      ASSERT_TRUE(candidate) << ord;
      EXPECT_EQ(2, candidate->card());
      EXPECT_TRUE(candidate->docSet()->get(0));
      EXPECT_TRUE(candidate->docSet()->get(2));
      auto* effective = use->effectiveDocSet(ord, index.reader);
      ASSERT_NE(nullptr, effective);
      EXPECT_EQ(ord == 0 ? 2 : 1, effective->card());
      EXPECT_EQ(ord == 0, effective->get(0));
      EXPECT_TRUE(effective->get(2));
    }
    EXPECT_FALSE(context.getFilterUse(live)->look(1));
  }
  for (bool restricted : {true, false, false, true}) {
    auto hits = cache->counters().hits;
    ASSERT_NO_FATAL_FAILURE(check(restricted));
    EXPECT_GT(cache->counters().hits, hits);
  }
  {
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader, {}, nullptr, keys);
    auto* use = context.getFilterUse(compound);
    EXPECT_EQ(FilterCache::Probe::Kind::HIT, use->probe(1).kind());
    ASSERT_TRUE(use->rawDocSet(1));
    EXPECT_EQ(2, use->rawDocSet(1)->card());
  }
}

TEST_P(StagedTermLookupTest, SparseCostAndChildSourcesHonorInheritedMembership) {
  CollectionHelper collection;
  ASSERT_NO_FATAL_FAILURE(indexRoutingTerms(collection));
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  CachedIndex index(collection, counters(), cache);
  cache->onReaderPublished(index.reader);
  TestReadScope reads;
  MemPool pool;
  Query::Context context(pool, index.reader);
  TermQuery a("body_w", "a"), b("body_w", "b");
  NumericPredicateQuery first("price_i", 0, 0);
  Query* required[] = {&a};
  Query* innerFilters[] = {&b};
  BooleanQuery inner({}, required, {}, innerFilters, 1); // minShouldMatch preserves the nested supplier boundary.
  Query* filters[] = {&inner, &first};
  BooleanQuery query(required, {}, {}, filters);
  query.validateLogical(context.planningContext());
  ASSERT_FALSE(query.mayRequirePreparation());
  auto* weight = context.createRootWeight(query, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto& excluded = index.reader.segments()[1];
  EXPECT_TRUE(weight->provenEmpty(excluded));
#ifndef NDEBUG
  EXPECT_TRUE(weight->rawMembershipComplete(excluded));
  const auto& inherited = BooleanQuery::mandatoryWeightForTests(*weight, 0);
  EXPECT_TRUE(inherited.provenEmpty(excluded));
  EXPECT_FALSE(inherited.rawMembershipComplete(excluded));
#endif
  EXPECT_EQ(0, weight->sparseFilteredTopKCost(pool, excluded));
  auto* use = context.getFilterUse(b);
  ASSERT_NE(nullptr, use);
  EXPECT_FALSE(use->look(1));
  // The child rejects the segment even when the caller bypasses the root entry.
  auto before = cache->counters();
  EXPECT_EQ(0, weight->sparseFilteredTopKCostImpl(pool, excluded));
  EXPECT_EQ(before.buildAttempts, cache->counters().buildAttempts);
  EXPECT_EQ(before.builds, cache->counters().builds);
  EXPECT_FALSE(use->look(1));
  auto probe = use->probe(1);
  EXPECT_EQ(FilterCache::Probe::Kind::BUILD, probe.kind());
}

TEST_P(StagedTermLookupTest, LateMissingPhraseTermLeavesEarlierFactsReusable) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body_w", "alpha beta zebra"),
                                   flatdoc("id", "b", "body_w", "alpha beta zebra")}, UpdateMessage::COMMIT).success);
  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope reads;
  MemPool pool;
  Query::Context context(pool, index.reader);
  std::string_view words[] = {"alpha", "middle"};
  int32_t offsets[] = {0, 1};
  PhraseQuery phrase("body_w", words, offsets);
  phrase.validateLogical(context.planningContext());
  auto* weight = context.createRootWeight(phrase, Query::NEED_SCORES);
  EXPECT_EQ(nullptr, weight->createScorer(pool, index.reader.segments()[0]));
  SkipStatsScope stats;
  TermQuery term("body_w", "alpha");
  term.validateLogical(context.planningContext());
  weight = context.createRootWeight(term, Query::NEED_SCORES);
  EXPECT_EQ(0, SkipStats::termDictionarySeeks);
  auto* scorer = weight->createScorer(pool, index.reader.segments()[0]);
  ASSERT_NE(nullptr, scorer);
  EXPECT_EQ(0, scorer->next()); EXPECT_GT(scorer->score(), 0);
}

TEST_P(StagedTermLookupTest, MaskAndPositionUpgradesSurviveDictionaryReclamation) {
  CollectionHelper collection;
  auto terms = rawTerms(1025, true);
  std::string text;
  for (const auto& term : terms) { text += term.name; text += ' '; }
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(collection.indexAll({flatdoc("id", std::format("{}a", i), "body_w", text),
                                     flatdoc("id", std::format("{}b", i), "body_w", text)}, UpdateMessage::COMMIT).success);
  }
  auto counts = counters();
  CachedIndex index(collection, counts);
  counts->discardUnpinned();
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, index.reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  auto* term = cache.getCachedTerminfo(*field, terms[500].name, TERM_STATS);
  ASSERT_NE(nullptr, term);
  auto first = SegmentSet::select(pool, 2, [](size_t i) { return i == 0; });
  cache.getCachedTerminfo(*field, terms[500].name, TERM_DOCS, first);
  auto* state = term->postingsStates[0];
  ASSERT_NE(nullptr, state);
  EXPECT_GT(counts->discardUnpinned(), 0u);
  for (auto& segment : index.reader.segments()) {
    auto& postings = segment.postingsReader();
    TermsEnum exact(pool, postings, *field->segInfos.at(segment), TermsEnum::Exact{});
    std::vector<ReadView> routing;
    exact.routingParts([&](auto part, auto kind) { routing.push_back(postings.core().slice(part, kind)); });
    exact.bindRouting(routing[0], routing[1]);
    auto block = exact.blockPart(exact.routeBlock(terms[500].name));
    OperationReadScope probe;
    EXPECT_FALSE(probe.scope.tryPin(postings.core().part(block.slice, PartKind::TERM_BLOCKS).whole()));
  }
  SkipStatsScope seeks;
  std::vector<PartKind> kinds;
  counts->observeRounds([&](auto asks) { for (const auto& ask : asks) kinds.push_back(ask.kind); });
  auto restore = scope_guard([&] { counts->observeRounds({}); });
  EXPECT_EQ(term, cache.getCachedTerminfo(*field, terms[500].name, TERM_DOCS | TERM_POSITIONS));
  EXPECT_EQ(state, term->postingsStates[0]);
  EXPECT_EQ(4, term->termStats.docFreq);
  EXPECT_EQ(0, SkipStats::termDictionarySeeks);
  for (auto kind : kinds) EXPECT_TRUE(kind == PartKind::DOCS || kind == PartKind::POSITIONS);
  for (auto& segment : index.reader.segments()) {
    auto* docs = term->useDocsEnum<DocsEnumTier::POSITIONS>(pool, segment);
    ASSERT_NE(nullptr, docs);
    PosEnum positions(*docs);
    EXPECT_EQ(0, docs->nextDoc());
    positions.startPositions();
    EXPECT_EQ(500, positions.nextPosition());
  }
}

TEST_P(StagedTermLookupTest, StatsAndCatalogAbsenceHaveNoStreamAsks) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body_w", "alpha alpha zebra"),
                                   flatdoc("id", "b", "body_w", "alpha zebra")}, UpdateMessage::COMMIT).success);
  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, index.reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  auto verify = std::exchange(QueryPruning::verifyTermAbsenceForTests, false);
  auto restore = scope_guard([&] { QueryPruning::verifyTermAbsenceForTests = verify; });
  auto checks = counts->totalChecks();
  auto sourceReads = counts->sourceReads();
  EXPECT_EQ(nullptr, cache.getCachedTerminfo(*field, "zzzz", TERM_STATS | TERM_DOCS | TERM_POSITIONS | FIELD_NORMS));
  EXPECT_EQ(checks, counts->totalChecks());
  EXPECT_EQ(sourceReads, counts->sourceReads());
  Similarity::TermStats stats;
  ASSERT_TRUE(cache.lookupTermStats(*field, "alpha", stats));
  auto& info = field->termInfos.at("alpha");
  auto& core = index.reader.segments()[0].postingsReader().core();
  EXPECT_EQ(TERM_STATS, info.available(0));
  EXPECT_FALSE(asked(*counts, core, info.cold->segments[0].facts.docs));
  EXPECT_FALSE(asked(*counts, core, info.cold->segments[0].facts.positions));
  EXPECT_FALSE(asked(*counts, core, field->segInfos.at(0)->normsValues(2)));
  checks = counts->totalChecks();
  EXPECT_TRUE(cache.lookupTermStats(*field, "alpha", stats));
  EXPECT_EQ(checks, counts->totalChecks());
  EXPECT_EQ(nullptr, cache.getCachedTerminfo(*field, "middle", TERM_STATS | TERM_DOCS | TERM_POSITIONS | FIELD_NORMS));
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, field->termInfos.at("middle").available(0));
  EXPECT_FALSE(asked(*counts, core, field->segInfos.at(0)->normsValues(2)));
}

TEST_P(StagedTermLookupTest, TermRootTakesItsProofFromTheResolverNotACatalogWalk) {
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(5);
  for (std::string body : {"alpha zebra", "omega zebra"}) {
    ASSERT_TRUE(collection.indexAll({flatdoc("id", body, "body_w", body)}, UpdateMessage::COMMIT).success);
  }
  CachedIndex index(collection, counters());
  ASSERT_EQ(2u, index.reader.segments().size());
  TestReadScope read;
  MemPool pool;
  Query::Context context(pool, index.reader);
  TermQuery term("body_w", "alpha");
  term.validateLogical(context.planningContext());
  SkipStatsScope stats;
  auto* weight = context.createRootWeight(term, Query::NEED_SCORES);
  EXPECT_FALSE(weight->provenEmpty(index.reader.segments()[0]));
  EXPECT_TRUE(weight->provenEmpty(index.reader.segments()[1]));
  EXPECT_EQ(1, SkipStats::catalogVisits); // Only where the resolver found the term absent.
}

TEST_P(StagedTermLookupTest, TermNormsIntersectFoundSegmentsAndDoNotReadAbsentFields) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body_w", "alpha beta"),
                                   flatdoc("id", "b", "body_w", "alpha beta")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "c", "body_w", "beta zebra"),
                                   flatdoc("id", "d", "body_w", "beta zebra")}, UpdateMessage::COMMIT).success);
  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, index.reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  ASSERT_EQ(2u, index.reader.segments().size());
  auto* term = cache.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS | FIELD_NORMS);
  ASSERT_NE(nullptr, term);
  for (size_t i = 0; i < 2; ++i) {
    auto& core = index.reader.segments()[i].postingsReader().core();
    EXPECT_EQ(i == 0, asked(*counts, core, field->segInfos.at(i)->normsValues(2)));
  }
  auto checks = counts->totalChecks();
  EXPECT_EQ(nullptr, cache.getCachedFieldInfo("missing_w"));
  EXPECT_EQ(checks, counts->totalChecks());
}

TEST_P(StagedTermLookupTest, NormsRetainWholeValuesAndPresenceForFlatAndSparseFields) {
  for (int present : {10, 5, 4}) {
    CollectionHelper collection;
    collection.clear();
    std::vector<Doc> docs;
    for (int i = 0; i < 10; ++i) {
      if (i < present) docs.push_back(flatdoc("id", std::to_string(i), "body_w", "alpha alpha beta"));
      else docs.push_back(flatdoc("id", std::to_string(i)));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
    auto counts = counters();
    CachedIndex index(collection, counts);
    TestReadScope reads;
    MemPool pool;
    TermFactsCache cache(pool, index.reader);
    auto* field = cache.getCachedFieldInfo("body_w");
    auto& postings = index.reader.segments()[0].postingsReader();
    auto* record = field->segInfos.at(0);
    ASSERT_EQ(1u, index.reader.segments().size());
    ASSERT_EQ(10, postings.maxDoc());
    ASSERT_EQ(present, record->docsWithField);
    EXPECT_EQ(present >= 5 ? field_parts::NormsMode::FLAT : field_parts::NormsMode::SPARSE, record->norms()->mode);
    auto* term = cache.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS);
    ASSERT_NE(nullptr, term);
    EXPECT_FALSE(asked(*counts, postings.core(), record->normsValues(10)));
    EXPECT_EQ(term, cache.getCachedTerminfo(*field, "alpha", TERM_STATS | TERM_DOCS | FIELD_NORMS));
    EXPECT_TRUE(asked(*counts, postings.core(), record->normsValues(10)));
    EXPECT_EQ(present != 10, asked(*counts, postings.core(), record->docsBitmap()));
    auto before = counts->sourceReads();
    NormsReader norms(postings, *record);
    for (int i = 0; i < present; ++i) EXPECT_EQ(3, norms.value(i));
    EXPECT_EQ(before, counts->sourceReads());
    auto checks = counts->totalChecks();
    cache.bindFieldNorms(*field);
    EXPECT_EQ(checks, counts->totalChecks());
  }
}

TEST_P(StagedTermLookupTest, CombinedFieldBindsLengthsWithoutAMatchingTermInThatField) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body_w", "alpha alpha", "other_w", "length length length"),
                                   flatdoc("id", "b", "body_w", "alpha", "other_w", "length")}, UpdateMessage::COMMIT).success);
  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope reads;
  MemPool pool;
  Query::Context context(pool, index.reader);
  std::string_view fields[] = {"body_w", "other_w"};
  float weights[] = {1, 1};
  CombinedFieldQuery::Term terms[] = {{0, "alpha"}, {1, "alpha"}};
  CombinedFieldQuery query(fields, weights, terms);
  query.validateLogical(context.planningContext());
  auto* weight = context.createRootWeight(query, Query::NEED_SCORES);
  auto& segment = index.reader.segments()[0];
  auto& postings = segment.postingsReader();
  auto* other = postings.fieldInfo("other_w");
  EXPECT_TRUE(asked(*counts, postings.core(), other->normsValues(2)));
  auto before = counts->sourceReads();
  auto* scorer = weight->createScorer(pool, segment);
  ASSERT_NE(nullptr, scorer);
  EXPECT_EQ(0, scorer->next());
  EXPECT_GT(scorer->score(), 0);
  EXPECT_EQ(before, counts->sourceReads());
}

TEST_P(StagedTermLookupTest, CombinedFieldPlansPresenceWhenLengthNormsAreOmitted) {
  CollectionHelper collection;
  SchemaBuilder schema;
  auto& other = schema.field("other");
  other.type = api::FieldDef::FieldClass::TEXT;
  other.norms = false;
  schema.set(collection.collection());
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body_w", "alpha", "other", "longer length"),
                                   flatdoc("id", "b", "body_w", "alpha")}, UpdateMessage::COMMIT).success);
  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope reads;
  MemPool pool;
  Query::Context context(pool, index.reader);
  std::string_view fields[] = {"body_w", "other"};
  float weights[] = {1, 1};
  CombinedFieldQuery::Term terms[] = {{0, "alpha"}};
  CombinedFieldQuery query(fields, weights, terms);
  query.validateLogical(context.planningContext());
  auto* weight = context.createRootWeight(query, Query::NEED_SCORES);
  auto& segment = index.reader.segments()[0];
  auto& postings = segment.postingsReader();
  auto* field = postings.fieldInfo("other");
  ASSERT_FALSE(field->norms());
  ASSERT_TRUE(field->docsBitmap());
  EXPECT_TRUE(asked(*counts, postings.core(), field->docsBitmap()));
  auto before = counts->sourceReads();
  auto* scorer = weight->createScorer(pool, segment);
  ASSERT_NE(nullptr, scorer);
  ASSERT_EQ(0, scorer->next());
  float present = scorer->score();
  ASSERT_EQ(1, scorer->next());
  EXPECT_GT(scorer->score(), present);
  EXPECT_EQ(before, counts->sourceReads());
}

TEST_P(StagedTermLookupTest, ScoreSuppressingWrappersDoNotReadNorms) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body_w", "alpha beta", "other_w", "length length"),
                                   flatdoc("id", "b", "body_w", "alpha beta", "other_w", "length")}, UpdateMessage::COMMIT).success);
  for (bool combined : {false, true}) {
    auto counts = counters();
    CachedIndex index(collection, counts);
    TestReadScope reads;
    MemPool pool;
    Query::Context context(pool, index.reader);
    std::string_view fields[] = {"body_w", "other_w"};
    float weights[] = {1, 1};
    CombinedFieldQuery::Term terms[] = {{0, "alpha"}};
    CombinedFieldQuery multi(fields, weights, terms);
    std::string_view words[] = {"alpha", "beta"};
    int32_t offsets[] = {0, 1};
    PhraseQuery phrase("body_w", words, offsets);
    ConstantScoreQuery query(combined ? static_cast<Query*>(&multi) : &phrase);
    query.validateLogical(context.planningContext());
    auto* weight = context.createRootWeight(query, Query::NEED_SCORES);
    auto& segment = index.reader.segments()[0];
    auto* scorer = weight->createScorer(pool, segment);
    ASSERT_NE(nullptr, scorer);
    EXPECT_EQ(0, scorer->next());
    EXPECT_EQ(1, scorer->score());
    for (auto field : fields) {
      auto& postings = segment.postingsReader();
      EXPECT_FALSE(asked(*counts, postings.core(), postings.fieldInfo(field)->normsValues(2)));
    }
  }
}

class ConstructorReadQuery final : public Query {
  TermQuery& child;
  bool throughChild;
  int32_t handoffOrdinal; // Select this segment before an exact lookup can reenter planning.
public:
  ConstructorReadQuery(TermQuery& child, bool throughChild, int32_t handoffOrdinal = -1)
      : Query(QueryKind::TEST), child(child), throughChild(throughChild), handoffOrdinal(handoffOrdinal) {}

  FilterKeyScope appendFilterKey(FilterKeyBuilder&, const FilterKeyContext&) const override {
    return FilterKeyScope::UNCACHEABLE;
  }

  void validateLogicalImpl(PlanningContext& planning, float multiplier) const override {
    child.validateLogical(planning, multiplier);
  }

  Weight* createWeight(Context& context, int32_t flags, float multiplier) override {
    // Streams are bound where the enclosing root can still match.
    auto segments = context.topReader.segments();
    auto& leaf = handoffOrdinal >= 0 ? segments[(size_t)handoffOrdinal]
        : *std::ranges::find_if(segments, [&](auto& segment) { return context.consumesSegment(segment); });
    if (!throughChild) {
      auto* field = context.getCachedFieldInfo(child.getField());
      if (handoffOrdinal >= 0) {
        EXPECT_TRUE(context.consumesSegment(leaf));
        auto* stats = context.getCachedTerminfo(*field, child.getTerm(), TERM_STATS);
        EXPECT_NE(nullptr, stats);
        EXPECT_FALSE(context.consumesSegment(leaf));
        EXPECT_EQ(TERM_STATS, stats->available((size_t)handoffOrdinal));
      }
      auto* info = context.getCachedTerminfo(*field, child.getTerm(), TERM_STATS | TERM_DOCS);
      auto* docs = info->useDocsEnum<DocsEnumTier::DOCS>(context.pool, leaf);
      EXPECT_NE(nullptr, docs);
      if (docs) {
        EXPECT_EQ(0, docs->nextDoc());
      }
    }
    auto* weight = child.buildWeight(context, flags, multiplier);
    if (throughChild) {
      auto* scorer = weight->createScorer(context.pool, leaf);
      EXPECT_EQ(0, scorer->next());
    }
    return weight;
  }
};

TEST_P(StagedTermLookupTest, OpaqueConstructorReadsDocsEagerlyInsideAndOutsideCompound) {
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(4);
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body_w", "alpha zeta"),
                                   flatdoc("id", "b", "body_w", "zeta")}, UpdateMessage::COMMIT).success);
  CachedIndex index(collection, counters());
  for (bool throughChild : {false, true}) {
    for (bool compound : {false, true}) {
      TestReadScope read;
      MemPool pool;
      Query::Context context(pool, index.reader);
      TermQuery alpha("body_w", "alpha"), absent("body_w", "mid");
      ConstructorReadQuery opaque(alpha, throughChild);
      Query* must[] = {&opaque, &absent};
      BooleanQuery conjunction(must, {}, {}, {});
      auto& query = compound ? (Query&)conjunction : (Query&)opaque;
      auto& planning = context.planningContext();
      query.validateLogical(planning);
      ReadVerification verification(false);
      verification.root(query, planning, 0);
      auto* weight = context.createRootWeight(query, 0);
      auto& segment = index.reader.segments().front();
      EXPECT_EQ(compound, weight->provenEmpty(segment));
      EXPECT_EQ(compound, weight->createScorer(pool, segment) == nullptr);
    }
  }

  ASSERT_TRUE(collection.indexAll({flatdoc("id", "c", "body_w", "alpha mid zeta")},
                                  UpdateMessage::COMMIT).success);
  CachedIndex partial(collection, counters());
  for (bool throughChild : {false, true}) {
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, partial.reader);
    TermQuery rare("body_w", "mid"), common("body_w", "alpha");
    ConstructorReadQuery opaque(common, throughChild);
    Query* must[] = {&rare};
    Query* should[] = {&opaque};
    BooleanQuery query(must, should, {}, {});
    query.validateLogical(context.planningContext());
    auto& dead = partial.reader.segments().front();
    EXPECT_TRUE(context.createRootWeight(query, 0)->provenEmpty(dead));
    // Only the scored construction visits the opaque optional clause.
    EXPECT_TRUE(context.createRootWeight(query, Query::NEED_SCORES)->provenEmpty(dead));
  }
}

TEST_P(StagedTermLookupTest, EagerConstructorKeepsItsEntrySegmentsAcrossColdHandoff) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(12);
  for (int seg = 0; seg < 10; ++seg) {
    std::vector<Doc> rows;
    for (int doc = 0; doc < 256; ++doc) {
      auto row = flatdoc("id", std::format("{}-{}", seg, doc));
      if (seg < 9) {
        uint32_t salt = (uint32_t)doc * 0x9e3779b9;
        auto value = std::format("alpha alpha zeta n{:08x}x{:08x}", salt, salt ^ 0xb5297a4d);
        if (seg == 0 && doc == 0) value += " mid";
        row.emplace_back("body_w", std::move(value));
      }
      rows.push_back(std::move(row));
    }
    ASSERT_TRUE(collection.indexAll(rows, UpdateMessage::COMMIT).success);
  }
  auto counts = counters();
  CachedIndex index(collection, counts);
  ASSERT_EQ(10u, index.reader.segments().size());
  TestReadScope read;
  ProjectedWeight request(index.reader);
  auto& planning = request.planning;
  TermQuery common("body_w", "alpha"), rare("body_w", "mid");
  ConstructorReadQuery eager(common, false, 1);
  Query* must[] = {&eager, &rare};
  BooleanQuery root(must, {}, {}, {});
  root.validateLogical(planning);
  ReadVerification verification(false);
  verification.root(root, planning, 0);
  request.projection.root(root, planning, 0);
  auto& mask = planning.pruning->membership(root, planning).mask;
  const auto entry = mask.consumers();
  EXPECT_TRUE(entry.test(1));
  EXPECT_FALSE(entry.test(9));
  request.arm();
  auto* context = Query::Context::create(&request.arena, planning);
  auto* weight = context->createRootWeight(root, 0);
  EXPECT_EQ(1, request.handoffs);
  EXPECT_TRUE(entry.test(1));
  ASSERT_TRUE(mask.proofFinal());
  EXPECT_FALSE(mask.consumers().test(1));
  EXPECT_FALSE(weight->provenEmpty(index.reader.segments().front()));
  for (auto& segment : index.reader.segments().subspan(1)) EXPECT_TRUE(weight->provenEmpty(segment));
  auto& term = request.cache->getCachedFieldInfo("body_w")->termInfos.at("alpha");
  EXPECT_EQ(9 * 256, term.termStats.docFreq);
  EXPECT_EQ(2 * 9 * 256, term.termStats.totalTermFreq);
}

TEST_P(StagedTermLookupTest, ExactRootPruningPreservesSharedRecordedDemand) {
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(5);
  for (int seg = 0; seg < 3; ++seg) {
    ASSERT_TRUE(collection.indexAll({flatdoc("id", std::to_string(seg), "body_w", "alpha zeta",
        "price_i", (int64_t)seg)}, UpdateMessage::COMMIT).success);
  }
  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope read;
  ProjectedWeight request(index.reader);
  auto& planning = request.planning;
  std::string_view words[] = {"alpha", "b"};
  int32_t offsets[] = {0, 1};
  PhraseQuery missing("body_w", words, offsets);
  TermQuery common("body_w", "alpha");
  NumericPredicateQuery first("price_i", 0, 0);
  Query* filter[] = {&first};
  Query* a[] = {&missing};
  Query* b[] = {&common};
  BooleanQuery rootA(a, {}, {}, filter), rootB(b, {}, {}, filter);
  ReadDeclarer reads;
  ReadVerification verification(false);
  for (auto* root : {&rootA, &rootB}) {
    root->validateLogical(planning);
    verification.root(*root, planning, 0);
    reads.root(*root, planning, 0);
  }
  auto& membership = planning.pruning->membership(rootA, planning).mask;
  TermFactsCache* caches[] = {&request.cache.value()};
  TermReadResolver::resolveDeclared(*currentReadScope(), caches);
  auto& term = request.cache->getCachedFieldInfo("body_w")->termInfos.at("alpha");
  ASSERT_TRUE(term.cold->requestedReady);
  ASSERT_EQ(membership.consumers(), term.cold->requested->docs);
  auto* context = Query::Context::create(&request.arena, planning);
  auto& leaf = index.reader.segments().front();
  EXPECT_TRUE(context->createRootWeight(rootA, 0)->provenEmpty(leaf));
  EXPECT_TRUE(term.cold->requested->docs.test(0));
  EXPECT_FALSE(term.cold->requested->docs.test(1));
  if (Query::verifyReadDeclarationsForTests) {
    EXPECT_TRUE(verification.demands(rootA, planning, 0).at({&planning, "body_w", "alpha"}).docs.test(0));
  }
  auto checks = counts->totalChecks();
  auto* weight = context->createRootWeight(rootB, 0);
  EXPECT_EQ(checks, counts->totalChecks());
  auto* scorer = weight->createScorer(request.pool, leaf);
  ASSERT_NE(nullptr, scorer);
  EXPECT_EQ(0, scorer->next());
}

void witnessCorpus(CollectionHelper& collection, bool nested, Similarity::TermStats& expected) {
  collection.getIndexWriter()->setMergeFactor(4);
  for (int seg = 0; seg < 2; ++seg) {
    CollectionHelper::UpdateBuilder rows;
    for (int doc = 0; doc < 4096; ++doc) {
      uint32_t pattern = (uint32_t)doc * 0x9e3779b9;
      int tf = (int)(pattern >> 27);
      auto body = std::format("zeta ballast{:06d}x{:08x}", doc, pattern);
      for (int i = 0; i < tf; ++i) body += " alpha";
      expected.docFreq += tf > 0;
      expected.totalTermFreq += tf;
      auto witness = seg == 0 ? "alpha zeta" : "alpha mid zeta";
      auto json = nested
          ? std::format(R"({{"id":"{}-{}","body_w":"{}","price_i":{},"child_nested":[{{"witness_w":"{}"}}]}})",
                        seg, doc, body, seg, witness)
          : std::format(R"({{"id":"{}-{}","body_w":"{}","price_i":{},"witness_w":"{}"}})",
                        seg, doc, body, seg, witness);
      rows.addRaw([&](auto& out, auto& mr) { ASSERT_TRUE(api::read_json(out, json, mr)); });
    }
    ASSERT_TRUE(collection.submit(rows.commit()).success);
  }
}

TEST_P(StagedTermLookupTest, IndependentWitnessDropsColdSiblingStreams) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  auto threshold = TermReadResolver::setSmallDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallDictionaryBytesForTests(threshold); });
  // Mode 4 leaves the parent's dictionary cold, so the resolver's release walk needs the child's proof.
  for (int mode : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(mode);
    bool prebuilt = mode == 1 || mode >= 3;
    bool nested = mode == 2;
    CollectionHelper collection;
    Similarity::TermStats expected;
    ASSERT_NO_FATAL_FAILURE(witnessCorpus(collection, nested, expected));
    auto counts = counters();
    CachedIndex index(collection, counts);
    auto child = nested ? index.reader.view("child_nested") : nullptr;
    auto& source = nested ? *child : index.reader;
    std::string_view field = nested ? "child_nested.witness_w" : "witness_w";
    TermQuery common("body_w", "alpha"), witness(field, prebuilt ? "mi" : "mid");
    auto direct = collection.getIndexWriter()->snapshots.readers.getReader();
    field_parts::Slice docs;
    {
      TestReadScope read;
      MemPool pool;
      auto& leaf = direct->segments().front().postingsReader();
      TermsEnum terms(pool, leaf, *leaf.fieldInfo("body_w"));
      ASSERT_TRUE(terms.seek("alpha"));
      TermsEnum::PostingsFacts facts;
      terms.postingsFacts(facts);
      docs = facts.docs;
      ASSERT_GT(docs.bytes, 0u);
    }
    {
      OperationReadScope read;
      ReadFrameBinding binding(ReadFrame::independent(&read.scope));
      MemPool pool;
      TermFactsCache main(pool, index.reader);
      TermFactsCache sourceFacts(pool, source);
      Similarity::TermStats stats;
      if (mode != 4) {
        ASSERT_TRUE(main.lookupTermStats("body_w", "alpha", stats));
      }
      EXPECT_EQ(!prebuilt, sourceFacts.lookupTermStats(field, witness.getTerm(), stats));
      auto& leaf = index.reader.segments().front().segmentCore();
      ASSERT_FALSE(read.scope.tryPin(leaf.part(docs, PartKind::DOCS).whole()));
    }
    int docsAsks = 0;
    auto& dead = index.reader.segments().front().segmentCore();
    auto deadFile = Postings::getIndexFileName(dead.segmentName(), docs.location.filenum());
    counts->observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
      if (file == deadFile && kind == PartKind::DOCS && extent.offset() == docs.location.offset()) ++docsAsks;
    });
    auto clear = scope_guard([&] { counts->observeChecks({}); });
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader);
    Query::PlanningContext childPlanning(pool, source);
    std::optional<OwnershipRelation> relation;
    std::optional<ToParentQuery> join;
    if (nested) {
      relation.emplace(source, index.reader, context.planningContext().memoryTracker);
      relation->bindMappers();
      join.emplace(&witness, childPlanning, *relation, RowReduction{});
    }
    ForcePrepareQuery prepared(&common);
    NumericPredicateQuery first("price_i", 0, 0);
    Query* must[] = {nested ? (Query*)&common : (Query*)&prepared};
    Query* filters[] = {&first, nested ? (Query*)&*join : (Query*)&witness};
    BooleanQuery query(must, {}, {}, filters);
    auto& planning = context.planningContext();
    query.validateLogical(planning);
    ReadVerification verification(false);
    if (prebuilt) {
      verification.root(witness, planning, 0);
      // Also reuse an intrinsic proof whose dictionary facts were private to another Context.
      auto* childContext = mode >= 3 ? Query::Context::create(&context.arena(), planning) : &context;
      auto* childWeight = childContext->createRootWeight(witness, 0);
      for (auto& segment : index.reader.segments()) EXPECT_TRUE(childWeight->provenEmpty(segment));
    }
    verification.root(query, planning, 0);
    auto* weight = context.createRootWeight(query, 0);
    EXPECT_TRUE(weight->provenEmpty(index.reader.segments().front()));
    EXPECT_EQ(0, docsAsks);
    auto* info = context.getCachedFieldInfo("body_w");
    ASSERT_NE(nullptr, info);
    EXPECT_EQ(expected.docFreq, info->termInfos.at("alpha").termStats.docFreq);
    EXPECT_EQ(expected.totalTermFreq, info->termInfos.at("alpha").termStats.totalTermFreq);
  }
}

TEST_P(StagedTermLookupTest, ColdProjectionLeavesPrivateToParentProofOpen) {
  CollectionHelper collection;
  Similarity::TermStats expected;
  ASSERT_NO_FATAL_FAILURE(witnessCorpus(collection, true, expected));
  for (int mode : {0, 1, 2, 3}) {
    SCOPED_TRACE(mode);
    bool prebuilt = mode != 0;
    bool liveOr = mode == 3;
    auto counts = counters();
    CachedIndex index(collection, counts);
    auto source = index.reader.view("child_nested");
    ASSERT_TRUE(source);
    if (prebuilt) {
      OperationReadScope read;
      ReadFrameBinding binding(ReadFrame::independent(&read.scope));
      MemPool pool;
      TermFactsCache parentFacts(pool, index.reader), childFacts(pool, *source);
      Similarity::TermStats stats;
      ASSERT_TRUE(parentFacts.lookupTermStats("body_w", "alpha", stats));
      ASSERT_TRUE(childFacts.lookupTermStats("child_nested.witness_w", "alpha", stats));
      ASSERT_FALSE(childFacts.lookupTermStats("child_nested.witness_w", "mi", stats));
    }
    TestReadScope read;
    ProjectedWeight request(index.reader);
    auto& planning = request.planning;
    Query::PlanningContext privatePlanning(request.pool, *source);
    OwnershipRelation relation(*source, index.reader, planning.memoryTracker);
    relation.bindMappers();
    std::string_view words[] = {"alpha", "mi"};
    int32_t offsets[] = {0, 1};
    PhraseQuery child("child_nested.witness_w", words, offsets);
    ToParentQuery join(&child, privatePlanning, relation, RowReduction{});
    TermQuery common("body_w", "alpha"), live("body_w", "zeta");
    Query* must[] = {&common, &join};
    if (mode >= 2) std::swap(must[0], must[1]);
    BooleanQuery required(must, {}, {}, {});
    Query* alternatives[] = {&required, &live};
    BooleanQuery either({}, alternatives, {}, {});
    Query& root = liveOr ? (Query&)either : (Query&)required;
    root.validateLogical(planning);
    ReadVerification verification(false);
    if (prebuilt) {
      verification.root(child, privatePlanning, 0);
      auto* childContext = Query::Context::create(&request.arena, privatePlanning);
      auto* childWeight = childContext->createRootWeight(child, 0);
      for (auto& segment : source->segments()) EXPECT_TRUE(childWeight->provenEmpty(segment));
    }
    verification.root(root, planning, 0);
    request.projection.root(root, planning, 0);
    request.arm();
    auto* context = Query::Context::create(&request.arena, planning);
    auto* weight = context->createRootWeight(root, 0);
    EXPECT_EQ(mode == 1 || mode == 2 ? 0 : 1, request.handoffs);
    auto& term = request.cache->getCachedFieldInfo("body_w")->termInfos.at("alpha");
    for (auto& segment : index.reader.segments()) {
      EXPECT_EQ(!liveOr, weight->provenEmpty(segment));
      EXPECT_EQ(TERM_STATS, term.available((size_t)segment.ord));
      EXPECT_FALSE(asked(*counts, segment.segmentCore(), term.cold->segments[(size_t)segment.ord].facts.docs));
      if (liveOr) {
        auto* scorer = weight->createScorer(request.pool, segment);
        ASSERT_NE(nullptr, scorer);
        for (int32_t doc = 0; doc < segment.maxDoc(); ++doc) ASSERT_EQ(doc, scorer->next());
        EXPECT_EQ(PostingsReader::END, scorer->next());
      }
    }
    EXPECT_EQ(expected.docFreq, term.termStats.docFreq);
    EXPECT_EQ(expected.totalTermFreq, term.termStats.totalTermFreq);
  }
}

#ifndef NDEBUG
TEST_P(StagedTermLookupTest, IndependentRootDeclarationBelongsToItsEnclosingMode) {
  CollectionHelper collection;
  SchemaBuilder schema;
  schema.field("items").type = api::FieldDef::FieldClass::NESTED;
  schema.field("items.text").type = api::FieldDef::FieldClass::TEXT;
  schema.set(collection.collection());
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"one","items":{"text":"alpha"}})", mr));
  });
  ASSERT_TRUE(collection.submit(input.commit()).success);
  CachedIndex index(collection, counters());
  auto source = index.reader.view("items");
  ASSERT_TRUE(source);
  TestReadScope read;
  MemPool pool;
  Query::Context context(pool, index.reader);
  auto& planning = context.planningContext();
  Query::PlanningContext privatePlanning(pool, *source);
  OwnershipRelation relation(*source, index.reader, planning.memoryTracker);
  relation.bindMappers();
  TermQuery child("items.text", "alpha");
  RowReduction reduction;
  reduction.kind = RowReduction::NONE;
  ToParentQuery root(&child, privatePlanning, relation, reduction);
  root.validateLogical(planning);
  auto previous = std::exchange(Query::verifyReadDeclarationsForTests, true);
  auto restore = scope_guard([&] { Query::verifyReadDeclarationsForTests = previous; });
  ReadVerification verification(false);
  verification.root(root, planning, 0);
  ASSERT_NE(nullptr, context.createRootWeight(root, 0));
  ReadVerification::suppressForTests(QueryKind::TERM, 0);
  verification.root(root, planning, Query::NEED_SCORES);
  try {
    context.createRootWeight(root, Query::NEED_SCORES);
    FAIL() << "the independent root borrowed the other mode's declaration";
  } catch (const std::logic_error& error) {
    EXPECT_TRUE(std::string_view(error.what()).starts_with("undeclared lookup")) << error.what();
    EXPECT_NE(std::string_view(error.what()).find("field items.text"), std::string_view::npos);
  }
}

TEST_P(StagedTermLookupTest, DeclaredProductCannotBorrowSiblingSegments) {
  CollectionHelper collection;
  for (int segment : {0, 1}) {
    ASSERT_TRUE(collection.indexAll({
        flatdoc("id", std::to_string(segment), "price_i", segment, "body_w", "alpha beta gamma")
    }, UpdateMessage::COMMIT).success);
  }
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    bool widen = mode != 0;
    CachedIndex index(collection, counters());
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader);
    auto& planning = context.planningContext();
    std::string_view words[] = {"alpha", "beta"};
    int32_t offsets[] = {0, 1};
    PhraseQuery phrase("body_w", words, offsets);
    NumericPredicateQuery first("price_i", 0, 0);
    TermQuery peer("body_w", "gamma");
    Query* leftTerms[] = {&phrase, &first};
    Query* rightTerms[] = {&phrase, &peer};
    BooleanQuery left(leftTerms, {}, {}, {}), right(rightTerms, {}, {}, {});
    Query* alternatives[] = {&left, &right};
    BooleanQuery root({}, alternatives, {}, {});
    root.validateLogical(planning);
    auto previous = std::exchange(Query::verifyReadDeclarationsForTests, true);
    auto restore = scope_guard([&] { Query::verifyReadDeclarationsForTests = previous; });
    ReadVerification verification(false);
    if (widen) {
      verification.root(phrase, planning, Query::NEED_SCORES);
      context.createRootWeight(phrase, Query::NEED_SCORES);
      if (mode == 2) {
        verification.root(root, planning, 0);
        auto* first = context.createRootWeight(root, 0);
        EXPECT_FALSE(first->provenEmpty(index.reader.segments()[1]));
        ASSERT_TRUE(planning.pruning->findMask(root, planning)->proofFinal());
        ASSERT_TRUE(planning.pruning->findMask(left, planning)->proofFinal());
      }
      verification.widenFirstOptionalPositionsForTests();
    }
    verification.root(root, planning, Query::NEED_SCORES);
    if (!widen) {
      auto* weight = context.createRootWeight(root, Query::NEED_SCORES);
      for (auto& segment : index.reader.segments()) {
        auto* scorer = weight->createScorer(pool, segment);
        ASSERT_NE(nullptr, scorer);
        EXPECT_EQ(0, scorer->next());
      }
    } else {
      try {
        context.createRootWeight(root, Query::NEED_SCORES);
        FAIL() << "a widened occurrence used its sibling's declared products";
      } catch (const std::logic_error& error) {
        std::string_view message = error.what();
        EXPECT_TRUE(message.starts_with("undeclared product use in segment 1, path root/optional[0]/")) << message;
        EXPECT_TRUE(message.ends_with("product positions")) << message;
      }
    }
  }
}

TEST_P(StagedTermLookupTest, SuppliedProductIsStillCheckedAgainstItsDeclaration) {
  CollectionHelper collection;
  for (int segment : {0, 1}) {
    ASSERT_TRUE(collection.indexAll({
        flatdoc("id", std::to_string(segment), "price_i", segment, "body_w", "alpha beta gamma")
    }, UpdateMessage::COMMIT).success);
  }
  for (bool widen : {false, true}) {
    SCOPED_TRACE(widen);
    auto counts = counters();
    CachedIndex index(collection, counts);
    TestReadScope read;
    ProjectedWeight request(index.reader);
    auto& planning = request.planning;
    std::string_view words[] = {"alpha", "beta"};
    int32_t offsets[] = {0, 1};
    PhraseQuery phrase("body_w", words, offsets);
    NumericPredicateQuery first("price_i", 0, 0);
    TermQuery peer("body_w", "gamma");
    Query* leftTerms[] = {&phrase, &first};
    Query* rightTerms[] = {&phrase, &peer};
    BooleanQuery left(leftTerms, {}, {}, {}), right(rightTerms, {}, {}, {});
    Query* alternatives[] = {&left, &right};
    BooleanQuery root({}, alternatives, {}, {});
    root.validateLogical(planning);
    auto previous = std::exchange(Query::verifyReadDeclarationsForTests, true);
    auto restore = scope_guard([&] { Query::verifyReadDeclarationsForTests = previous; });
    ReadVerification verification(false);
    // Declare and resolve only the phrase, over both segments.
    ReadDeclarer reads;
    verification.root(phrase, planning, Query::NEED_SCORES);
    reads.root(phrase, planning, Query::NEED_SCORES);
    TermFactsCache* caches[] = {&request.cache.value()};
    TermReadResolver::resolveDeclared(*currentReadScope(), caches);
    for (auto word : words) {
      auto& term = request.cache->getCachedFieldInfo("body_w")->termInfos.at(word);
      ASSERT_TRUE(term.cold->requestedReady);
      ASSERT_TRUE(term.cold->requested->covers(TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, SegmentSet()));
    }
    if (widen) verification.widenFirstOptionalPositionsForTests();
    verification.root(root, planning, Query::NEED_SCORES);
    auto* context = Query::Context::create(&request.arena, planning);
    auto positions = counts->checksOf(PartKind::POSITIONS);
    if (!widen) {
      context->createRootWeight(root, Query::NEED_SCORES);
      EXPECT_EQ(positions, counts->checksOf(PartKind::POSITIONS));
      continue;
    }
    try {
      context->createRootWeight(root, Query::NEED_SCORES);
      FAIL() << "a supplied product skipped its declaration";
    } catch (const std::logic_error& error) {
      std::string_view message = error.what();
      EXPECT_TRUE(message.starts_with("undeclared product use in segment 1, path root/optional[0]/")) << message;
      EXPECT_TRUE(message.ends_with("product positions")) << message;
    }
  }
}
#endif

TEST_P(StagedTermLookupTest, StoredPhraseReadsOnlyTheCandidateChunk) {
  CollectionHelper collection("stored_phrase_ranged");
  collection.clear();
  SchemaBuilder schema;
  auto& body = schema.field("body");
  body.type = api::FieldDef::FieldClass::TEXT;
  body.index_options = api::FieldDef::IndexOptions::FREQS;
  body.stored_phrases = true;
  schema.storedResource(Postings::STORED_DEFAULT_RESOURCE).max_docs_per_chunk = 1;
  schema.set(collection.collection());
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "body", "disk full"),
                                   flatdoc("id", "b", "body", "disk"),
                                   flatdoc("id", "c", "body", "other")}, UpdateMessage::COMMIT).success);

  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope reads;
  MemPool pool;
  Query::Context context(pool, index.reader);
  auto& segment = index.reader.segments().front();
  auto& reader = segment.postingsReader();
  auto* resource = reader.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
  ASSERT_TRUE(resource && resource->stored());
  const auto& stored = *resource->stored();
  ASSERT_EQ(3, stored.numChunks);
  TermQuery disk("body", "disk"), full("body", "full");
  Query* required[] = {&disk, &full};
  BooleanQuery conjunction(required, {}, {}, {});
  std::string_view terms[] = {"disk", "full"};
  int32_t positions[] = {0, 1};
  const auto& type = (const TextFieldType&)*index.reader.schema()->physical("body");
  PhraseQuery query("body", terms, positions, 0,
                    PhraseQuery::StoredSource{type, "body", Postings::STORED_DEFAULT_RESOURCE, conjunction});

  auto& planning = context.planningContext();
  query.validateLogical(planning);
  auto verify = std::exchange(Query::verifyReadDeclarationsForTests, true);
  auto restore = scope_guard([&] { Query::verifyReadDeclarationsForTests = verify; });
  ReadVerification declarations(false);
  declarations.root(query, planning, 0);
  auto* scorer = context.createRootWeight(query, 0)->createScorer(pool, segment);
  ASSERT_NE(nullptr, scorer);
  EXPECT_EQ(0, scorer->next());
  EXPECT_EQ(PostingsReader::END, scorer->next());
  auto& core = segment.segmentCore();
  MonoReader offsets(core, stored.chunkOffsets, (int64_t)stored.numChunks + 1, PartKind::STORED_INDEX);
  EXPECT_TRUE(asked(*counts, core, stored.chunks().subSlice(0, offsets.valueAt(1))));
  EXPECT_FALSE(asked(*counts, core, stored.chunks()));
}

TEST_P(StagedTermLookupTest, RepeatedPhraseTermsUnderPartialMask) {
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(4);
  for (int seg = 0; seg < 2; ++seg) {
    ASSERT_TRUE(collection.indexAll({flatdoc("id", std::to_string(seg),
        "body_w", "alpha beta gamma pi zeta", "price_i", (int64_t)seg)}, UpdateMessage::COMMIT).success);
  }
  CachedIndex index(collection, counters());
  TestReadScope read;
  for (bool distinct : {false, true}) {
    MemPool pool;
    google::protobuf::Arena arena;
    Query::PlanningContext planning(pool, index.reader);
    auto& context = *Query::Context::create(&arena, planning);
    std::array<std::string_view, 64> words;
    std::array<int32_t, 64> positions;
    words.fill("alpha");
    std::iota(positions.begin(), positions.end(), 0);
    if (distinct) {
      std::array<std::string_view, 4> other = {"beta", "gamma", "pi", "zeta"};
      std::ranges::copy(other, words.end() - other.size());
    }
    PhraseQuery phrase("body_w", words, positions);
    NumericPredicateQuery price("price_i", 0, 0);
    Query* must[] = {&phrase};
    Query* filters[] = {&price};
    BooleanQuery root(must, {}, {}, filters);
    root.validateLogical(planning);
    ReadVerification verification(false);
    verification.root(root, planning, 0);
    auto* weight = context.createRootWeight(root, 0);
    EXPECT_TRUE(weight->provenEmpty(index.reader.segments()[1]));
    EXPECT_FALSE(weight->provenEmpty(index.reader.segments()[0]));
  }
}

TEST_P(StagedTermLookupTest, EmptyOuterRootStillBindsIndependentPreparationFilters) {
  CollectionHelper collection;
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(collection.indexAll({flatdoc("id", std::format("{}a", i), "body_w", "alpha beta", "price_i", (int64_t)i),
                                     flatdoc("id", std::format("{}b", i), "body_w", "alpha beta", "price_i", (int64_t)i)},
                                    UpdateMessage::COMMIT).success);
  }
  auto counts = counters();
  CachedIndex index(collection, counts);
  TestReadScope scope;
  MemPool pool;
  Query::Context context(pool, index.reader);
  TermQuery alpha("body_w", "alpha"), beta("body_w", "beta");
  ForcePrepareQuery prepared(&beta), excluded(&alpha);
  NumericPredicateQuery absent("price_i", 100, 200);
  Query* required[] = {&prepared, &absent};
  Query* filters[] = {&alpha};
  Query* prohibited[] = {&excluded};
  BooleanQuery query(required, {}, prohibited, filters);
  auto& planning = context.planningContext();
  query.validateLogical(planning);
  auto verify = std::exchange(Query::verifyReadDeclarationsForTests, true);
  auto restore = scope_guard([&] { Query::verifyReadDeclarationsForTests = verify; });
  ReadVerification declarations(false);
  declarations.root(query, planning, 0, 2);
  auto* weight = context.createRootWeight(query, 0, 2);
  auto* field = context.getCachedFieldInfo("body_w");
  auto* term = context.getCachedTerminfo(*field, "alpha", TERM_STATS);
  for (auto& segment : index.reader.segments()) {
    EXPECT_TRUE(weight->provenEmpty(segment));
    EXPECT_EQ(TERM_STATS | TERM_DOCS, term->available((size_t)segment.ord));
  }
  Query::Weight::PrepareContext prepare(index.reader, {}, nullptr, nullptr);
  ASSERT_NE(nullptr, weight->prepare(prepare));
}

TEST_P(StagedTermLookupTest, WarmPreparationReusesFiltersAcrossExactRootMasks) {
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(4);
  for (int seg = 0; seg < 2; ++seg) {
    ASSERT_TRUE(collection.indexAll({
        flatdoc("id", std::format("{}a", seg), "body_w", seg ? "alpha zeta" : "alpha mid zeta"),
        flatdoc("id", std::format("{}b", seg), "body_w", "alpha zeta skip"),
        flatdoc("id", std::format("{}c", seg), "body_w", "alpha")}, UpdateMessage::COMMIT).success);
  }
  auto counts = counters();
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  CachedIndex index(collection, counts, cache);
  ASSERT_TRUE(cache->onReaderPublished(index.reader));
  auto run = [&](bool rare) {
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader);
    TermQuery positive("body_w", rare ? "mid" : "alpha"), keep("body_w", "zeta"), drop("body_w", "skip");
    ForcePrepareQuery prepared(&positive);
    Query* mandatory[] = {&prepared};
    Query* filters[] = {&keep};
    Query* excluded[] = {&drop};
    BooleanQuery query(mandatory, {}, excluded, filters);
    auto& planning = context.planningContext();
    planning.pruning = std::make_shared<QueryPruning>();
    query.validateLogical(planning);
    EXPECT_FALSE(planning.pruning->membership(query, planning).mask.prunesAny());
    ReadVerification declarations(false);
    auto verify = std::exchange(Query::verifyReadDeclarationsForTests, true);
    auto restore = scope_guard([&] { Query::verifyReadDeclarationsForTests = verify; });
    declarations.root(query, planning, 0);
    auto* weight = context.createRootWeight(query, 0);
    auto* second = context.createRootWeight(query, 0);
    EXPECT_EQ(rare, second->provenEmpty(index.reader.segments()[1]));
    EXPECT_EQ(0u, declarations.countsFor(QueryKind::TERM).rootsChecked);
    EXPECT_EQ(rare, weight->provenEmpty(index.reader.segments()[1]));
    Query::Weight::PrepareContext prep(index.reader, {}, nullptr, nullptr);
    auto result = weight->prepare(prep);
    ASSERT_NE(nullptr, result);
    for (auto& segment : index.reader.segments()) {
      auto* scorer = result->createScorer(pool, segment);
      if (rare && segment.ord == 1) {
        EXPECT_EQ(nullptr, scorer);
      } else {
        ASSERT_NE(nullptr, scorer);
        EXPECT_EQ(0, scorer->next());
        EXPECT_EQ(DocsEnumMeta::END, scorer->next());
      }
    }
  };
  run(false);
  auto first = cache->counters();
  ASSERT_GT(first.builds, 0u);
  auto reads = counts->sourceReads();
  run(true);
  EXPECT_EQ(reads, counts->sourceReads());
  EXPECT_EQ(first.builds, cache->counters().builds);
  EXPECT_GT(cache->counters().hits, first.hits);
}

TEST_P(StagedTermLookupTest, ExactDeadParentPublishesTheColdChildFilter) {
  CollectionHelper collection;
  collection.getIndexWriter()->setMergeFactor(4);
  for (int seg = 0; seg < 2; ++seg) {
    ASSERT_TRUE(collection.indexAll({
        flatdoc("id", std::format("{}a", seg), "body_w", "alpha zeta"),
        flatdoc("id", std::format("{}b", seg), "body_w", "alpha")}, UpdateMessage::COMMIT).success);
  }
  auto cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  CachedIndex index(collection, counters(), cache);
  ASSERT_TRUE(cache->onReaderPublished(index.reader));
  ReadVerification verification(false);
  TermQuery absent("body_w", "mid"), child("body_w", "zeta");
  {
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader);
    ForcePrepareQuery prepared(&absent);
    Query* must[] = {&prepared};
    Query* filters[] = {&child};
    BooleanQuery parent(must, {}, {}, filters);
    auto& planning = context.planningContext();
    parent.validateLogical(planning);
    verification.root(parent, planning, 0);
    auto* weight = context.createRootWeight(parent, 0);
    for (const auto& segment : index.reader.segments()) EXPECT_TRUE(weight->provenEmpty(segment));
    Query::Weight::PrepareContext prep(index.reader, {}, nullptr, nullptr);
    ASSERT_NE(nullptr, weight->prepare(prep));
  }
  const auto before = cache->counters();
  ASSERT_GT(before.builds, 0u);
  {
    TestReadScope read;
    MemPool pool;
    Query::Context context(pool, index.reader);
    auto& planning = context.planningContext();
    child.validateLogical(planning);
    verification.root(child, planning, 0);
    auto* weight = context.createRootWeight(child, 0);
    auto* use = context.getFilterUse(child);
    ASSERT_NE(nullptr, use);
    for (auto& segment : index.reader.segments()) {
      auto result = QueryPrep::materializeEffectiveFilter(*weight, use, index.reader, segment, nullptr);
      ASSERT_NE(nullptr, result.get());
      EXPECT_EQ(1, result.get()->card());
      EXPECT_TRUE(result.get()->get(0));
    }
  }
  EXPECT_EQ(before.builds, cache->counters().builds);
  EXPECT_GT(cache->counters().hits, before.hits);
}

TEST_P(StagedTermLookupTest, ParentAndDomainViewsDoNotInheritTheTopDocsMask) {
  auto previous = std::exchange(StrictStorageCounters::productionEngine, GetParam());
  auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = previous; });
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode node(config);
  CollectionHelper collection(node);
  for (int i = 0; i < 2; ++i) {
    CollectionHelper::UpdateBuilder input;
    auto json = std::format(R"({{"id":"{}","price_i":{},"child_nested":[{{"body_w":"alpha alpha beta"}},{{"body_w":"alpha alpha beta"}}]}})", i, i);
    input.addRaw([&](auto& doc, auto& mr) { ASSERT_TRUE(api::read_json(doc, json, mr)); });
    ASSERT_TRUE(collection.submit(input.commit()).success);
  }
  auto counts = node.collections().storage().find<StrictLayer>()->counters;
  for (bool domain : {false, true}) {
    auto req = localReq(collection.getSearchEngine());
    req->topDocs().countLimit().limit(1).getScores().rawQuery() = qb::boolean(req->mr, {
        qb::toParent(req->mr, "child_nested", qb::phraseWords(req->mr, "body_w", {"alpha", "beta"}))}, {}, {}, {
        qb::range(req->mr, "price_i", qb::valI64(req->mr, 0), nullptr, qb::valI64(req->mr, 0), nullptr)});
    if (domain) {
      auto& source = req->topDocs("source").countLimit().limit(1).getScores();
      source.rawOp().domain.emplace().to = "child_nested";
      source.rawQuery() = qb::phraseWords(req->mr, "body_w", {"alpha", "beta"});
    }
    req->execute(1);
    EXPECT_OK(req);
    EXPECT_EQ(1, req->getMatchCount());
    if (domain) { EXPECT_EQ(4, req->getMatchCount("source")); }
    auto reader = collection.getIndexWriter()->snapshots.readers.getReader()->view("child_nested");
    ASSERT_EQ(2u, reader->segments().size());
    for (auto& segment : reader->segments()) {
      auto& postings = segment.postingsReader();
      EXPECT_TRUE(asked(*counts, postings.core(), postings.fieldInfo("child_nested.body_w")->normsValues(2)));
    }
  }
}

// On cached storage a term set binds its terms as term queries do, in one
// batch of rounds; a set past MAX_DECLARED_TERMS walks the dictionary. Either
// way, roots and filters match the resident reader, misses and repeats
// included.
TEST_P(StagedTermLookupTest, TermSetsMatchResidentResults) {
  auto verify = std::exchange(Query::verifyReadDeclarationsForTests, true);
  auto restoreVerify = scope_guard([&] { Query::verifyReadDeclarationsForTests = verify; });
  CollectionHelper collection;
  for (int seg = 0; seg < 3; ++seg) {
    std::vector<Doc> docs;
    for (int n = seg * 400; n < seg * 400 + 400; ++n) {
      docs.push_back(flatdoc("id", std::to_string(n), "tag_s", std::format("tag{:05d}", n % 700),
                             "body_w", n % 2 ? "odd" : "even"));
    }
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto counts = counters();
  CachedIndex index(collection, counts);
  std::shared_ptr<IndexReader> cached(std::shared_ptr<IndexReader>(), &index.reader);
  auto resident = collection.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_TRUE(cached->hasCachedBaseImages());
  std::vector<std::string> large;
  for (size_t i = 0; i <= TermInSetQuery::MAX_DECLARED_TERMS; ++i) large.push_back(std::format("tag{:05d}", i * 7));
  // Each set with the term batches its root makes: none for terms the
  // dictionary bounds exclude, nor for a set that walks the dictionary.
  std::vector<std::pair<std::vector<std::string>, int>> sets = {
      {{"tag00001", "tag00007", "nope", "tag00699", "tag00007"}, 1}, {{"tag00450", "tag00650"}, 1}, {{"none", "zzz"}, 0}, {large, 0}};
  for (const auto& [set, batches] : sets) {
    for (bool filter : {false, true}) {
      SCOPED_TRACE(std::format("{} terms, filter {}", set.size(), filter));
      auto run = [&](const std::shared_ptr<IndexReader>& reader) {
        auto req = localReq(collection.getSearchEngine());
        req->reader = reader;
        auto anyOf = qb::anyOf(req->mr, "tag_s", set);
        req->topDocs().countLimit().limit(2000).rawQuery() = filter
            ? qb::boolean(req->mr, {qb::match(req->mr, "body_w", "odd")}, {}, {}, {anyOf}) : anyOf;
        req->execute(1);
        EXPECT_OK(req);
        std::vector<std::string> ids;
        for (const auto& doc : req->getDocs()) ids.push_back(std::get<std::string>(*find(doc, "id")));
        std::ranges::sort(ids);
        return std::pair(req->getMatchCount(), ids);
      };
      counts->discardUnpinned();
      SkipStatsScope stats;
      auto actual = run(cached);
      if (!filter) { EXPECT_EQ(batches, SkipStats::termReadBatches); }
      EXPECT_EQ(run(resident), actual);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Engines, StagedTermLookupTest, ::testing::Bool(), [](const auto& info) {
  return info.param ? "Production" : "Reference";
});

} // namespace
