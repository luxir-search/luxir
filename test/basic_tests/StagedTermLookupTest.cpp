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
#include "luxir/query/TermQuery.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/ApiError.h"
#include "test/CacheTestUtils.h"
#include <future>

using namespace luxir;
using namespace luxir::test;

namespace {

class StagedTermLookupTest : public ::testing::TestWithParam<bool> {
protected:
  std::shared_ptr<StrictStorageCounters> counters() {
    auto previous = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = previous; });
    return std::make_shared<StrictStorageCounters>(4096);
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
        ReadScopeBinding binding(&reads.scope);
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
          EXPECT_EQ(before.ledgers + 1, counts->readCounts().ledgers);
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
    ReadScopeBinding binding(&reads.scope);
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
    ReadScopeBinding binding(&reads.scope);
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

TEST_P(StagedTermLookupTest, WarmBlockIsBorrowedWithNoRoundAndOneRoutingPin) {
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
  ReadScopeBinding binding(&reads.scope);
  TermFactsCache cache(pool, reader);
  auto& cachedField = *cache.getCachedFieldInfo("f");
  auto* state = resolveTerm(cache, cachedField, terms[2].name);
  ASSERT_TRUE(state);
  auto after = counts->readCounts();
  EXPECT_EQ(GetParam() ? 0u : 4u, after.virtualPins - before.virtualPins);
  EXPECT_EQ(5u, counts->totalChecks() - checks); // Two routing kinds share one pin; block, docs and positions each pin.
  EXPECT_EQ(0u, after.rounds - before.rounds);
  EXPECT_EQ(1u, after.ledgers - before.ledgers);
  EXPECT_EQ(sources, counts->sourceReads());
  counts->discardUnpinned();
  TermsEnum exact(pool, core.rootReader(), *field, TermsEnum::Exact{});
  exact.bindRouting(core.slice(field->termBlockOffsets(), PartKind::TERM_OFFSETS),
                    core.slice(field->termTrie(), PartKind::TERM_TRIE));
  auto part = exact.blockPart(exact.routeBlock(terms[2].name));
  auto block = reads.scope.tryPin(core.part(part.slice, PartKind::TERM_BLOCKS).whole());
  ASSERT_TRUE(block);
  EXPECT_GE(state->termImpactFrontier.ptr, block->data());
  EXPECT_LE(state->termImpactFrontier.ptr + state->termImpactFrontier.len, block->data() + block->size());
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
    ReadScopeBinding binding(&reads.scope);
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
    ReadScopeBinding binding(&reads.scope);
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

TEST_P(StagedTermLookupTest, SparseCostHonorsTheRootAndUnboundMaterializationCannotPublish) {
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
  EXPECT_EQ(0, weight->sparseFilteredTopKCost(pool, excluded));
  auto* use = context.getFilterUse(b);
  ASSERT_NE(nullptr, use);
  EXPECT_FALSE(use->look(1));
  // Deliberately bypass the root entry to prove an unbound child cannot publish an empty filter.
  auto before = cache->counters();
  try {
    weight->sparseFilteredTopKCostImpl(pool, excluded);
    FAIL() << "unbound filter materialization succeeded";
  } catch (const ApiError& e) {
    EXPECT_EQ(ErrorKind::INTERNAL, classifyException(e, ErrorKind::INVALID_REQUEST).kind);
    EXPECT_EQ("unbound_term_stream", e.code);
  }
  EXPECT_GT(cache->counters().buildAttempts, before.buildAttempts);
  EXPECT_EQ(before.builds, cache->counters().builds);
  EXPECT_FALSE(use->look(1));
  auto probe = use->probe(1);
  EXPECT_EQ(FilterCache::Probe::Kind::BUILD, probe.kind()); // The failed materialization abandoned its claim.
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
  auto checks = counts->totalChecks();
  TermQuery term("body_w", "alpha");
  term.validateLogical(context.planningContext());
  weight = context.createRootWeight(term, Query::NEED_SCORES);
  EXPECT_EQ(checks, counts->totalChecks());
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

INSTANTIATE_TEST_SUITE_P(Engines, StagedTermLookupTest, ::testing::Bool(), [](const auto& info) {
  return info.param ? "Production" : "Reference";
});

} // namespace
