// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <atomic>
#include <latch>
#include <thread>

#include "luxir/query/PrefixPair.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

// Values with "left" and words that begin with "ri". Some of those are in many documents,
// some in one, there also more than once, and in some windows there are few of either.
class PrefixPairTest : public LuxirTest {
protected:
  static constexpr int32_t END = PostingsReader::END;

  CollectionHelper helper{"main"};
  std::mt19937 rng{(uint32_t)rng_seed};
  std::shared_ptr<IndexReader> reader;
  std::vector<std::vector<int32_t>> expected;  // documents with the pair, by segment

  void index(size_t segments) {
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(100);
    expected.assign(segments, {});
    size_t id = 0, endings = 1 + rng() % (rng() % 2 ? 4000 : 10);
    for (auto& having : expected) {
      std::vector<Doc> docs(1 + rng() % 9000);
      unsigned dense = 1 + rng() % 60;
      for (size_t i = 0; i < docs.size(); i++) {
        if (i % 1024 == 0) dense = 1 + rng() % 60;
        std::string text;
        bool left = false, pair = false;
        for (size_t n = 1 + rng() % 12; n > 0; n--) {
          std::string word = "other";
          if (rng() % dense == 0) {
            auto kind = rng() % 8;
            word = kind < 4 ? "left" : kind == 4 ? "right" : kind == 5 ? "ri" : kind == 6 ? "ri" + std::to_string(rng() % endings)
                : "ri" + std::to_string(i) + "once";
          }
          pair |= left && word.starts_with("ri");
          left = word == "left";
          text += word + " ";
        }
        if (pair) having.push_back((int32_t)i);
        docs[i] = flatdoc("id", std::to_string(id++), "body_w", text);
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(segments, reader->segments().size());
  }

  // One segment, where two of three documents have the pair.
  void indexDense() {
    std::vector<Doc> docs(20000);
    for (size_t i = 0; i < docs.size(); i++) docs[i] = flatdoc("id", std::to_string(i), "body_w", i % 3 ? "left right" : "left");
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT, 1).success);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
  }
};

TEST_F(PrefixPairTest, ranges) {
  SearchOverridesGuard guard(PrefixPair::mostPositions);
  for (int round = 0; round < 8; round++) {
    // In the odd rounds the positions are read in many parts.
    PrefixPair::mostPositions = round % 2 ? 1 + rng() % 100 : 1 << 18;
    index(1 + rng() % 2);
    if (HasFatalFailure()) return;
    MemPool pool;
    Query::Context context(pool, *reader);
    auto& field = *context.getCachedFieldInfo("body_w");
    for (auto& segment : reader->segments()) {
      const auto& having = expected[(size_t)segment.ord];
      for (size_t most : {1, 20, 200}) {
        std::vector<int32_t> cuts{0, segment.maxDoc()};
        while (cuts.size() < most) cuts.push_back((int32_t)(rng() % (uint32_t)segment.maxDoc()));
        std::ranges::sort(cuts);
        std::vector<PrefixPair::Range> ranges;
        std::vector<int32_t> within, found;
        for (size_t i = 1; i < cuts.size(); i += most > 1 ? 2 : 1) {
          ranges.push_back({cuts[i - 1], cuts[i]});
          std::ranges::copy_if(having, std::back_inserter(within), [&](int32_t doc) { return cuts[i - 1] <= doc && doc < cuts[i]; });
        }
        // Positions are read first, or after the endings that are said to be few or many.
        for (auto [positions, ends] : {std::pair(0LL, 0LL), {1LL << 30, 1LL << 40}, {1LL << 40, 0}, {1LL << 40, 1 << 20}}) {
          found.clear();
          PrefixPair::read(segment, *field.segInfos.at(segment), "left", "ri", ranges, {.ends = {.sum = ends}, .leftPositions = positions})
              ->forEach([&](int32_t doc) { found.push_back(doc); });
          EXPECT_EQ(within, found) << "round " << round << ", ranges " << ranges.size() << ", positions " << positions << ", ends " << ends;
        }
      }
    }
  }
}

TEST_F(PrefixPairTest, windowsAndWhole) {
  using Docs = PrefixPair::Docs;
  SearchOverridesGuard guard(PrefixPair::docsForTests);
  for (int round = 0; round < 6; round++) {
    index(1 + rng() % 2);
    if (HasFatalFailure()) return;
    for (auto docs : {Docs::WINDOWS, Docs::WHOLE}) {
      PrefixPair::docsForTests = docs;
      for (bool suffixFirst : {false, true}) {
        SCOPED_TRACE(std::format("round {}, whole {}, suffix first {}", round, docs == Docs::WHOLE, suffixFirst));
        MemPool pool;
        Query::Context context(pool, *reader);
        PrefixQuery owner("body_w", "ri");
        std::vector<int32_t> upper;
        for (auto& segment : reader->segments()) upper.push_back(segment.maxDoc());
        auto pairs = std::make_unique<CountedSplit::Segment[]>(upper.size());
        for (size_t s = 0; s < upper.size(); s++) pairs[s].size.leftPositions = suffixFirst ? 1LL << 40 : 0;
        auto* weight = PrefixPair::weight(context, owner, *context.getCachedFieldInfo("body_w"), "left", "ri",
                                          {upper, {pairs.get(), upper.size()}});
        for (auto& segment : reader->segments()) {
          const auto& having = expected[(size_t)segment.ord];
          DocSet* shared = nullptr;
          for (int32_t step : {1, 50, 5000}) {
            auto* supplier = weight->scorerSupplier(pool, segment);
            ASSERT_NE(nullptr, supplier);
            auto* plan = supplier->resolve(pool, supplier->makePlanContext({}));
            auto* scorer = plan->build(pool);
            auto* set = supplier->exactDocSet() ? supplier->exactDocSet() : plan->exactDocSet();
            EXPECT_EQ(docs == Docs::WHOLE, set != nullptr);
            EXPECT_TRUE(shared == nullptr || shared == set);
            shared = set;
            for (int32_t target = 0; target < segment.maxDoc();) {
              auto at = std::ranges::lower_bound(having, target);
              int32_t wanted = at == having.end() ? END : *at;
              int32_t doc = scorer ? scorer->advance(target) : END;
              ASSERT_EQ(wanted, doc) << "from " << target;
              if (doc == END) break;
              target = doc + 1 + (int32_t)(rng() % (uint32_t)step);
            }
          }
        }
      }
    }
  }
}

TEST_F(PrefixPairTest, sharedDocuments) {
  constexpr int32_t MAX_DOC = 100000;
  auto make = [] {
    DocSetBuilder docs(MAX_DOC);
    for (int32_t doc : {3, 70, 90000}) docs.add(doc);
    return docs.build();
  };
  // Of many readers at the same time one makes them.
  for (int round = 0; round < 20; round++) {
    RequestMemTracker memory(0);
    {
      PairDocs shared;
      std::atomic<int32_t> made = 0;
      std::array<DocSet*, 8> got = {};
      std::latch start((ptrdiff_t)got.size());
      {
        std::vector<std::jthread> readers;
        for (auto& docs : got) {
          readers.emplace_back([&] {
            start.arrive_and_wait();
            docs = shared.getOrMake(memory, MAX_DOC, [&] { made++; return make(); });
          });
        }
      }
      EXPECT_EQ(1, made);
      ASSERT_NE(nullptr, shared.get());
      EXPECT_EQ(3, shared.get()->card());
      for (auto* docs : got) EXPECT_EQ(shared.get(), docs);
      EXPECT_EQ(shared.get()->ramBytesUsed(), memory.bytes());
    }
    EXPECT_EQ(0u, memory.bytes());
  }
  // A few documents that somebody has do not need the memory of a bitset. Making them may.
  RequestMemTracker memory(RAMBitDocSet::ramBytesForSize(MAX_DOC) / 2);
  PairDocs shared;
  EXPECT_EQ(nullptr, shared.getOrMake(memory, MAX_DOC, [&] { ADD_FAILURE(); return make(); }));
  EXPECT_EQ(0u, memory.bytes());
  auto* kept = shared.keep(memory, make());
  ASSERT_NE(nullptr, kept);
  EXPECT_EQ(kept, shared.getOrMake(memory, MAX_DOC, make));
  RequestMemTracker full(1);
  PairDocs refused;
  EXPECT_EQ(nullptr, refused.keep(full, make()));
  EXPECT_EQ(nullptr, refused.get());
  EXPECT_EQ(0u, full.bytes());
}

// All documents are read at once only by a reader who is to see most of the windows, and
// the next one has them too.
TEST_F(PrefixPairTest, price) {
  ASSERT_NO_FATAL_FAILURE(indexDense());
  auto& segment = reader->segments().front();
  MemPool pool;
  Query::Context context(pool, *reader);
  PrefixQuery owner("body_w", "ri");
  std::array upper{segment.maxDoc()};
  auto pairs = std::make_unique<CountedSplit::Segment[]>(1);
  pairs[0].size = {.ends = {.sum = 13333, .largest = 13333, .terms = 1}, .leftDocs = 20000, .leftPositions = 20000};
  auto* weight = PrefixPair::weight(context, owner, *context.getCachedFieldInfo("body_w"), "left", "ri", {upper, {pairs.get(), 1}});
  auto read = [&](Query::Demand demand) {
    auto* supplier = weight->scorerSupplier(pool, segment);
    auto* plan = supplier->resolve(pool, supplier->makePlanContext(demand));
    plan->build(pool);
    return pairs[0].docs.get();
  };
  EXPECT_EQ(nullptr, read({.candidates = 2}));
  EXPECT_EQ(nullptr, read({.expectedWindows = 1}));
  auto* all = read({.drains = true});
  ASSERT_NE(nullptr, all);
  EXPECT_EQ(13333, all->card());
  EXPECT_EQ(all, read({.candidates = 2}));
}

// A pull tells what its lead costs, and beside that how far its consumer expects to get.
TEST_F(PrefixPairTest, readsWhatIsReached) {
  ASSERT_NO_FATAL_FAILURE(indexDense());
  auto& segment = reader->segments().front();
  bool all = false;
  Signal::listen("begunSplitDocs", [&](void*, void*, void*) -> void* { all = true; return nullptr; });
  auto clear = scope_guard([] { Signal::unlisten("begunSplitDocs"); });
  std::vector<TypedWords::Place> places(1);
  std::vector<TypedWords::Field> fields{{"body_w"}};
  std::vector<TypedWords::Word> words{{.form = "leftri", .unfinished = true}};
  for (int64_t reach : {(int64_t)64, std::numeric_limits<int64_t>::max()}) {
    TypoQuery query({places, fields, words, {.splitSample = 2048}}, 0.0f, 0);
    MemPool pool;
    Query::Context context(pool, *reader);
    query.validateLogical(context.planningContext());
    auto* supplier = query.createWeight(context, 0)->scorerSupplier(pool, segment);
    ASSERT_NE(nullptr, supplier);
    auto plan = supplier->makePlanContext(Query::Demand::fromLeadCost(100));
    plan.expectedSpan = reach;
    all = false;
    EXPECT_EQ(1, supplier->resolve(pool, plan)->build(pool)->next());
    EXPECT_EQ(reach > segment.maxDoc(), all);
  }
}
