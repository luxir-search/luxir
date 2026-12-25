// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <format>

#include "luxir/search/OwnershipRelation.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/MembershipAsks.h"
#include "test/NumericVerification.h"
#include "test/QueryBuild.h"

using namespace luxir;
using namespace luxir::test;

class JoinProbeTest : public LuxirTest {
protected:
  CollectionHelper helper;

  // One segment of owners with one item for each letter: r is red, b is blue.
  std::shared_ptr<IndexReader> indexOwners(const std::vector<std::string>& owners) {
    helper.clear();
    CollectionHelper::UpdateBuilder input;
    for (size_t owner = 0; owner < owners.size(); owner++) {
      std::string json = std::format(R"({{"id":"{}","items_nested":[)", owner);
      for (char item : owners[owner]) {
        json += std::format(R"({}{{"color_s":"{}"}})", json.back() == '[' ? "" : ",", item == 'r' ? "red" : "blue");
      }
      json += "]}";
      input.addRaw([&](auto& doc, auto& arena) { EXPECT_TRUE(api::read_json(doc, json, arena)); });
    }
    input.commit();
    EXPECT_TRUE(helper.submit(input).success);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    EXPECT_EQ(1u, reader->segments().size());
    return reader;
  }

  // An unscored join over the red items, alone in its pool.
  struct RedJoin {
    MemPool pool;
    std::shared_ptr<IndexReader> root;
    std::shared_ptr<IndexReader> items;
    Query::Context context;
    OwnershipRelation relation;
    TermQuery red{"items_nested.color_s", "red"};
    Query::Scorer* scorer;

    RedJoin(std::shared_ptr<IndexReader> reader, int32_t least, int32_t most, Query::MembershipConsumption consumption)
        : root(std::move(reader)), items(root->view("items_nested")), context(pool, *items),
          relation(*items, *root, context.planningContext().memoryTracker) {
      relation.bindMappers();
      auto* source = red.createWeight(context, 0)->scorerSupplier(pool, items->segments()[0]);
      auto* supplier = relation.reduce(pool, 0, *source, nullptr, RowReduction{RowReduction::FIXED, least, most}, 1.0f);
      auto plan = Query::PlanContext::fromLeadCost(root->maxDoc(), Query::ExecutionUse::COUNT_WINDOWS);
      plan.membershipConsumption = consumption;
      scorer = supplier->resolve(pool, plan)->build(pool);
    }
  };
  static constexpr auto CONSUMPTIONS = {Query::MembershipConsumption::WINDOWS, Query::MembershipConsumption::CANDIDATES};
};

TEST_F(JoinProbeTest, emptyFamiliesDoNotVerifyInACompoundChild) {
  CollectionHelper::UpdateBuilder input;
  for (auto json : {
      R"({"id":"no","items_nested":[{"color_s":"red"},{"color_s":"blue","parts_nested":{"color_s":"blue"}}]})",
      R"({"id":"yes","items_nested":{"color_s":"red","parts_nested":{"color_s":"blue"}}})"}) {
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit(); ASSERT_TRUE(helper.submit(input).success);
  auto req = localReq(helper.getSearchEngine());
  req->topDocs().countLimit().limit(-1).fields({"id"}).rawQuery() = qb::toParent(req->mr, "items_nested",
      qb::boolean(req->mr, {qb::match(req->mr, "color_s", "red"),
          qb::toParent(req->mr, "parts_nested", qb::match(req->mr, "color_s", "blue"))}), "none");
  req->execute(1); ASSERT_OK(req);
  EXPECT_EQ(1, req->getMatchCount());
}

TEST_F(JoinProbeTest, membershipAsksFollowTheLastOwner) {
  constexpr int32_t N = 3000;
  std::vector<std::string> owners(N);
  for (int32_t owner = 0; owner < N; owner++) {
    for (int row = 0; row < owner % 6; row++) owners[(size_t)owner] += owner % 700 < 400 && (owner * 31 + row) % 3 != 0 ? 'r' : 'b';
  }
  auto reader = indexOwners(owners);
  for (auto [least, most] : {std::pair{1, INT32_MAX}, {2, INT32_MAX}, {1, 1}, {1, 2}}) {
    std::vector<int32_t> matches;
    for (int32_t owner = 0; owner < N; owner++) {
      auto red = std::ranges::count(owners[(size_t)owner], 'r');
      if (red >= least && red <= most) matches.push_back(owner);
    }
    for (auto consumption : CONSUMPTIONS) for (uint32_t seed = 0; seed < 8; seed++) {
      SCOPED_TRACE(::testing::Message() << least << ".." << most << " consumption " << (int)consumption << " seed " << seed);
      checkMembershipAsks(*RedJoin(reader, least, most, consumption).scorer, matches, N, seed);
    }
  }
}

// Counting the children of an owner consumes them, and so does a mask of its rows.
TEST_F(JoinProbeTest, anOwnerIsDecidedOnce) {
  std::vector<std::string> owners(200, "b");
  owners[3] = "rrrr";
  owners[5] = owners[7] = owners[68] = "rbbbb";
  owners[20] = "rr";
  auto reader = indexOwners(owners);
  std::vector<uint64_t> words;
  auto fill = [&](Query::Scorer& scorer, int32_t start, int32_t end) {
    words.assign((size_t)(end - start + 63) / 64, 0);
    scorer.fillWindowBits(words, start, end);
    return words[0];
  };
  auto check = [&](Query::Scorer& scorer, int32_t start, uint64_t candidates) {
    words.assign(1, candidates);
    scorer.intersectCandidateBits(words, start);
    return words[0];
  };
  for (auto consumption : CONSUMPTIONS) for (bool window : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "consumption " << (int)consumption << " window " << window);
    {  // rejected in the second phase, for too many children
      RedJoin join(reader, 1, 2, consumption);
      if (join.scorer->approximationAdvance(3) == 3) {
        EXPECT_FALSE(join.scorer->matches());
        join.scorer->prepareMembership();
        EXPECT_EQ(0u, (window ? fill(*join.scorer, 3, 67) : check(*join.scorer, 3, 1)) & 1);
      }
    }
    {  // rejected by a window, then a window or mask that begins before the position
      RedJoin join(reader, 1, 2, consumption);
      EXPECT_EQ(4, join.scorer->advanceWindow(3, 4));
      EXPECT_EQ(0u, (window ? fill(*join.scorer, 3, 67) : check(*join.scorer, 3, 1)) & 1);
    }
    {  // accepted, then a window or mask that ends before the position
      RedJoin join(reader, 2, INT32_MAX, consumption);
      EXPECT_EQ(20, join.scorer->advanceWindow(4, 200));
      EXPECT_EQ(0u, window ? fill(*join.scorer, 5, 15) : check(*join.scorer, 5, 0b10001));
      EXPECT_EQ(20, join.scorer->advanceWindow(16, 200));
    }
    // Accepted as the last candidate, then asked about again. The join checks a
    // few candidates one by one, and many by their rows.
    for (auto [candidates, matches, last] : {std::tuple{0b111ull, 0b101ull, 7}, {~0ull, 1ull << 63 | 0b1000000000000101ull, 68}}) {
      RedJoin join(reader, 1, INT32_MAX, consumption);
      EXPECT_EQ(matches, check(*join.scorer, 5, candidates));
      if (window) {
        EXPECT_EQ(last, join.scorer->advanceWindow(last, last + 1));
      }
      EXPECT_EQ(1u, fill(*join.scorer, last, last + 64) & 1) << last;
    }
  }
}

// The other clauses ask a join by window and for single owners in turn. Counting
// the children of an owner consumes them.
TEST_F(JoinProbeTest, boundsOnTheChildrenHoldBesideOtherClauses) {
  constexpr int32_t N = 9000;
  helper.clear();
  CollectionHelper::UpdateBuilder input;
  // Items by owner: red ones, those with parts, and those that are red or have several parts.
  std::vector<int> red(N), filled(N), either(N);
  auto even = [](int32_t owner) { return owner * 7 % 10 < 6; };
  for (int32_t owner = 0; owner < N; owner++) {
    std::string json = std::format(R"({{"id":"{}","t_s":"{}","items_nested":[)", owner, even(owner) ? "even" : "odd");
    for (int row = 0; row < owner % 6; row++) {
      bool isRed = (owner * 31 + row) % 3 != 0;
      int parts = (owner * 13 + row) % 5 % 4;
      red[(size_t)owner] += isRed;
      filled[(size_t)owner] += parts > 0;
      either[(size_t)owner] += isRed || parts > 1;
      json += std::format(R"({}{{"color_s":"{}","parts_nested":[{{}})", row ? "," : "", isRed ? "red" : "blue");
      for (int i = 0; i < parts; i++) json += R"(,{"color_s":"red"})";
      json += "]}";
    }
    json += "]}";
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit(); ASSERT_TRUE(helper.submit(input).success);
  for (auto [least, most] : {std::pair{1, INT32_MAX}, {2, INT32_MAX}, {1, 1}, {1, 2}, {2, 3}}) {
    SCOPED_TRACE(::testing::Message() << least << ".." << most);
    auto req = localReq(helper.getSearchEngine());
    auto bounded = [&](const char* path, const api::Query& child, int32_t min, int32_t max) {
      auto query = qb::toParent(req->mr, path, child, "none");
      auto& spec = std::get<api::ToParentQuery>(query.kind);
      spec.min_children = min; spec.max_children = max;
      return query;
    };
    auto join = [&](const api::Query& child) { return bounded("items_nested", child, least, most); };
    auto isRed = qb::match(req->mr, "color_s", "red");
    auto reds = join(isRed);
    auto withParts = join(bounded("parts_nested", isRed, 1, INT32_MAX));
    auto redOrParts = join(qb::boolean(req->mr, {}, {isRed, bounded("parts_nested", isRed, 2, INT32_MAX)}));
    auto word = qb::match(req->mr, "t_s", "even");
    auto within = [&](int count) { return count >= least && count <= most; };
    std::vector<int64_t> expected(10);
    for (int32_t owner = 0; owner < N; owner++) {
      bool r = within(red[(size_t)owner]), p = within(filled[(size_t)owner]), e = within(either[(size_t)owner]), w = even(owner);
      int i = 0;
      for (bool match : {w && r, w && p, r && !w, p && !w, w && !r, r && p && !w, r || p, r || w, w && (r || p), e && !w}) expected[(size_t)i++] += match;
    }
    int i = 0;
    for (const auto& query : {qb::boolean(req->mr, {word, reds}), qb::boolean(req->mr, {word, withParts}),
                              qb::boolean(req->mr, {reds}, {}, {word}), qb::boolean(req->mr, {withParts}, {}, {word}),
                              qb::boolean(req->mr, {word}, {}, {reds}), qb::boolean(req->mr, {reds, withParts}, {}, {word}),
                              qb::boolean(req->mr, {}, {reds, withParts}), qb::boolean(req->mr, {}, {reds, word}),
                              qb::boolean(req->mr, {word, qb::boolean(req->mr, {}, {reds, withParts})}),
                              qb::boolean(req->mr, {redOrParts}, {}, {word})}) {
      req->topDocs("q" + std::to_string(i++)).countLimit().limit(0).rawQuery() = query;
    }
    req->execute(1); ASSERT_OK(req);
    for (int q = 0; q < i; q++) EXPECT_EQ(expected[(size_t)q], req->getMatchCount("q" + std::to_string(q))) << q;
  }
}

TEST_F(JoinProbeTest, sparseFamiliesUsePointChecksAndBoundedCandidateMasks) {
  constexpr int32_t N = 2048, LARGE = 1020;
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  CollectionHelper::UpdateBuilder input;
  std::vector<int32_t> rootOfItem, rootOfPart;
  for (int32_t owner = 0; owner < N; owner++) {
    int32_t count = owner == LARGE ? 20000 : owner % 11 == 0 ? 0 : owner % 7 == 0 ? 31 : 2;
    std::string json = "{\"id\":\"" + std::to_string(owner) + "\",\"tag_s\":\""
        + (owner % 17 == 0 ? "lead" : "other") + "\",\"items_nested\":[";
    for (int32_t row = 0; row < count; row++) {
      if (row) json += ',';
      int value = owner % 5 && row == count - 1 ? 1 : 100;
      json += "{\"n_i\":" + std::to_string(value) + ",\"parts_nested\":[{}, {\"n_i\":"
          + std::to_string(value) + "}]}";
      rootOfItem.push_back(owner);
      rootOfPart.push_back(owner); rootOfPart.push_back(owner);
    }
    json += "]}";
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit(); ASSERT_TRUE(helper.submit(input).success);
  ASSERT_TRUE(helper.deleteById("17", UpdateMessage::COMMIT).success);
  auto root = helper.getIndexWriter()->snapshots.readers.getReader();
  for (auto path : {"items_nested", "items_nested.parts_nested"}) for (int high : {1, 101}) {
    SCOPED_TRACE(::testing::Message() << path << '/' << high);
    auto many = root->view(path);
    const auto& rootOfRow = many->path() == "items_nested" ? rootOfItem : rootOfPart;
    MemPool pool;
    Query::Context context(pool, *many);
    OwnershipRelation relation(*many, *root, context.planningContext().memoryTracker);
    relation.bindMappers();
    std::string field = std::string(path) + ".n_i";
    NumericPredicateQuery numeric(field, 0, high);
    auto* source = numeric.createWeight(context, 0)->scorerSupplier(pool, many->segments()[0]);
    auto* supplier = relation.reduce(pool, 0, *source, root->segments()[0].liveDocSet(), RowReduction{RowReduction::FIXED}, 1.0f);
    auto planContext = Query::PlanContext::fromLeadCost(N / 17 + 1, Query::ExecutionUse::COUNT_WINDOWS);
    planContext.demand.span = N;
    planContext.membershipConsumption = Query::MembershipConsumption::CANDIDATES;
    SkipStatsScope stats;
    auto* scorer = supplier->resolve(pool, planContext)->build(pool);
    // 101 covers the values 1 and 100: the rows with a value match unverified.
    bool covered = high == 101;
    EXPECT_EQ(!covered, SkipStats::numericPredicateSparseVerifyArms > 0);
    EXPECT_EQ(0, SkipStats::numericPredicateScanArms);
    int32_t verified = 0;
    bool sparse = true;
    NumericVerificationObserver observer([&](int32_t row) {
      ASSERT_GE(row, 0); ASSERT_LT((size_t)row, rootOfRow.size());
      if (sparse) { EXPECT_EQ(0, rootOfRow[(size_t)row] % 17); }
      EXPECT_NE(17, rootOfRow[(size_t)row]);
      verified++;
    });
    std::array<uint64_t, N / 64> bits{};
    for (int32_t owner = 0; owner < N; owner += 17) bits[(size_t)owner >> 6] |= 1ULL << (owner & 63);
    scorer->intersectCandidateBits(bits, 0);
    EXPECT_EQ(0, SkipStats::joinBoundaryRuns);
    EXPECT_GT(SkipStats::joinBoundaryPointFamilies, 0);
    for (int32_t owner = 0; owner < N; owner++) {
      bool expected = owner % 17 == 0 && owner != 17 && owner % 11 != 0 && (high == 101 || owner % 5);
      EXPECT_EQ(expected, (bits[(size_t)owner >> 6] & (1ULL << (owner & 63))) != 0) << owner;
    }
    auto* probe = supplier->resolve(pool, planContext)->build(pool);
    for (int32_t owner = 0; owner < N; owner += 17) {
      bool expected = owner != 17 && owner % 11 != 0 && (high == 101 || owner % 5);
      EXPECT_EQ(expected, probe->advanceWindow(owner, owner + 1) == owner) << owner;
      if (expected) {
        int32_t before = verified;
        EXPECT_TRUE(probe->matches()); EXPECT_TRUE(probe->matches());
        EXPECT_EQ(owner, probe->docId()); EXPECT_FLOAT_EQ(1.0f, probe->score());
        if constexpr (NumericVerificationObserver::enabled) { EXPECT_EQ(before, verified); }
      }
    }
    for (int32_t owner : {17, LARGE}) {
      auto* single = supplier->resolve(pool, planContext)->build(pool);
      std::array<uint64_t, N / 64> one{};
      one[(size_t)owner >> 6] = 1ULL << (owner & 63);
      single->intersectCandidateBits(one, 0);
      EXPECT_EQ(owner == LARGE && high == 101,
          (one[(size_t)owner >> 6] & (1ULL << (owner & 63))) != 0);
    }
    if constexpr (NumericVerificationObserver::enabled) {
      EXPECT_EQ(!covered, verified > 0);
      EXPECT_LE(verified, 2 * (int32_t)rootOfRow.size());
    }
    sparse = false;
    SkipStats::reset();
    auto* dense = supplier->resolve(pool, planContext)->build(pool);
    std::fill(bits.begin(), bits.end(), ~0ULL);
    dense->intersectCandidateBits(bits, 0);
    EXPECT_GT(SkipStats::joinBoundaryRuns, 0);
    EXPECT_EQ(0, SkipStats::joinBoundaryPointFamilies);
    for (int32_t owner = 0; owner < N; owner++) {
      bool expected = owner != 17 && owner % 11 != 0 && (high == 101 || owner % 5);
      EXPECT_EQ(expected, (bits[(size_t)owner >> 6] & (1ULL << (owner & 63))) != 0) << owner;
    }
  }
}

TEST_F(JoinProbeTest, firstPageDoesNotVerifyAWholePostingWindow) {
  constexpr int32_t N = 8192;
  SearchOverridesGuard ranges(TopDocsReq::boundedCountRangeDocsForTests);
  TopDocsReq::boundedCountRangeDocsForTests = 64;
  helper.getIndexWriter()->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  CollectionHelper::UpdateBuilder input;
  for (int32_t owner = 0; owner < N; owner++) {
    std::string json = "{\"id\":\"" + std::to_string(owner) + "\",\"tag_s\":\""
        + (owner % 4 == 0 ? "lead" : "other")
        + "\",\"items_nested\":[{\"n_i\":0},{\"n_i\":100}]}";
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit(); ASSERT_TRUE(helper.submit(input).success);
  for (int count : {0, 10, 100, -1}) {
    SCOPED_TRACE(count);
    int checked = 0;
    NumericVerificationObserver observer([&](int32_t row) { EXPECT_EQ(0, (row / 2) % 4); checked++; });
    SkipStatsScope stats;
    auto req = localReq(helper.getSearchEngine());
    auto& op = req->topDocs().exprQuery("tag_s:lead AND items_nested.n_i:[0 TO 10]").limit(10).fields({"id"});
    if (count) op.countLimit(count);
    req->execute(1); ASSERT_OK(req);
    if (count >= 0) {
      if constexpr (NumericVerificationObserver::enabled) { EXPECT_LT(checked, count ? 600 : 20); }
      EXPECT_GT(SkipStats::numericPredicateSparseVerifyArms, 0);
      EXPECT_EQ(0, SkipStats::numericPredicateScanArms);
    } else { EXPECT_EQ(N / 4, req->getMatchCount()); }
    if (!count) { EXPECT_EQ(0, SkipStats::conjDenseScoredWindows); }
  }
}

TEST_F(JoinProbeTest, childProofProjectsEmptyZonesWithoutRejectingPossibleOwners) {
  constexpr int32_t N = 5000;
  CollectionHelper::UpdateBuilder input;
  for (int32_t owner = 0; owner < N; owner++) {
    std::string json = "{\"id\":\"" + std::to_string(owner) + "\",\"items_nested\":["
        + (owner % 11 ? "{\"n_i\":" + std::to_string(owner < N / 2 ? 0 : 100) + "}" : "") + "]}";
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit(); ASSERT_TRUE(helper.submit(input).success);
  auto root = helper.getIndexWriter()->snapshots.readers.getReader();
  auto many = root->view("items_nested");
  MemPool pool;
  Query::Context context(pool, *many);
  OwnershipRelation relation(*many, *root, context.planningContext().memoryTracker);
  relation.bindMappers();
  NumericPredicateQuery numeric("items_nested.n_i", 0, 1);
  auto* source = numeric.createWeight(context, 0)->scorerSupplier(pool, many->segments()[0]);
  auto* supplier = relation.reduce(pool, 0, *source, nullptr, RowReduction{RowReduction::FIXED}, 1.0f);
  auto planContext = Query::PlanContext::fromLeadCost(N, Query::ExecutionUse::COUNT_WINDOWS);
  planContext.membershipConsumption = Query::MembershipConsumption::CANDIDATES;
  auto* plan = supplier->resolve(pool, planContext);
  auto* proof = plan->buildMembershipProof(pool);
  ASSERT_NE(nullptr, proof);
  for (int32_t owner = 0; owner < N; owner++) {
    int32_t possible = proof->nextPossible(owner);
    if (owner < N / 2 && owner % 11) { EXPECT_EQ(owner, possible); }
    if (owner > N * 3 / 4) { EXPECT_EQ(PostingsReader::END, possible); }
  }
  EXPECT_EQ(1, proof->nextPossible(1));
  proof->reset();
  EXPECT_EQ(1, proof->nextPossible(1));
}
