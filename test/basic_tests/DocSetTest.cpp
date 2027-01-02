// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <array>
#include <atomic>
#include <thread>

#include "test/LuxirTest.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/DomainVariantPlan.h"

namespace luxir::test {

class DocSetTest : public LuxirTest {
public:
  static std::vector<int32_t> collect(DocSet& d, int32_t maxDoc) {
    std::vector<int32_t> out;
    for (int32_t i = 0; i < maxDoc; i++) {
      if (d.get(i)) out.push_back(i);
    }
    return out;
  }
};

class TrackingArrDocSet : public ArrDocSet {
  bool& destroyed;

public:
  explicit TrackingArrDocSet(bool& destroyed)
    : ArrDocSet(std::vector<int32_t>{2, 5}), destroyed(destroyed) {}

  ~TrackingArrDocSet() override {
    destroyed = true;
  }
};

TEST_F(DocSetTest, domainHandleCopiesOwnTheirDocSet) {
  bool destroyed = false;
  DomainHandle copy;
  {
    DomainHandle original(
        std::make_unique<TrackingArrDocSet>(destroyed));
    ASSERT_TRUE(original.isDeliverable());
    ASSERT_TRUE(original.get()->get(5));

    copy = original;
    original = {};
    EXPECT_FALSE(destroyed);
    EXPECT_TRUE(copy.get()->get(2));
  }

  EXPECT_FALSE(destroyed);
  copy = {};
  EXPECT_TRUE(destroyed);
}

TEST_F(DocSetTest, borrowedDomainRequiresPinBeforeDelivery) {
  auto docs = std::make_shared<ArrDocSet>(std::vector<int32_t>{3});
  std::weak_ptr<ArrDocSet> weak = docs;
  auto borrowed = DomainHandle::borrowed(docs.get());
  EXPECT_FALSE(borrowed.isDeliverable());

  auto pinned = std::move(borrowed).pinnedWith(docs);
  docs.reset();
  EXPECT_TRUE(pinned.isDeliverable());
  EXPECT_FALSE(weak.expired());
  EXPECT_TRUE(pinned.get()->get(3));

  pinned = {};
  EXPECT_TRUE(weak.expired());
}

TEST_F(DocSetTest, retentionDoesNotInventBorrowedStorageOwnership) {
  auto docs = std::make_shared<ArrDocSet>(std::vector<int32_t>{3});
  auto retained = std::make_shared<int>(7);
  EXPECT_THROW(
      unused(std::move(DomainHandle::borrowed(docs.get()))
                 .retainedWith(retained)),
      std::invalid_argument);
}

TEST_F(DocSetTest, domainVariantOffersCostRankingAndProductionTogether) {
  DomainVariantPlan plan;
  plan.begin(2);
  plan.addChild("sideways", [](size_t filter) { return filter == 0; });

  auto dense = [](int32_t maxDoc, int32_t card) {
    auto docs = std::make_unique<RAMBitDocSet>(maxDoc);
    for (int32_t doc = 0; doc < card; doc++) {
      docs->mutableBits().set(doc);
    }
    return DomainHandle(std::move(docs));
  };
  std::array<DomainHandle, 2> filters{
      dense(10000, 4000), dense(10000, 5000)};

  auto exactParent = plan.selectOffer(
      10000, 10000, {}, filters, false, false, true);
  EXPECT_EQ(DomainVariantPlan::Offer::INDEPENDENT,
            exactParent.offers[0].offer);

  auto rankedParent = plan.selectOffer(
      10000, 10000, {}, filters, false, false, false);
  EXPECT_EQ(DomainVariantPlan::Offer::SHARED_M,
            rankedParent.offers[0].offer);
  EXPECT_FALSE(rankedParent.offers[0].materializeSharedMatches);

  auto separate = plan.selectOffer(
      10000, 10000, {}, filters, false, false, false, 10000);
  EXPECT_EQ(DomainVariantPlan::Offer::INDEPENDENT, separate.offers[0].offer);
  EXPECT_EQ(4000 + 5000 + 4000, separate.offers[0].cpuCost);  // "sideways" leaves out the first filter
  EXPECT_EQ(DomainVariantPlan::Offer::SHARED_M, separate.offers[1].offer);
  EXPECT_EQ(10000 + 4000, separate.offers[1].cpuCost);
  EXPECT_TRUE(separate.offers[1].materializeSharedMatches);
}

TEST_F(DocSetTest, unionTwoArrays) {
  ArrDocSet a({1, 3, 5, 7});
  ArrDocSet b({2, 3, 6, 7, 9});
  std::array<DocSet*, 2> sets{&a, &b};
  auto u = DocSet::union_(sets);
  ASSERT_EQ(u->type, DocSet::ARRAY);
  EXPECT_EQ(((ArrDocSet*)u.get())->docs().size(), 7u);
  EXPECT_EQ(collect(*u, 10), (std::vector<int32_t>{1, 2, 3, 5, 6, 7, 9}));
}

TEST_F(DocSetTest, unionThreeArrays) {
  ArrDocSet a({1, 4});
  ArrDocSet b({2, 4, 8});
  ArrDocSet c({3, 4, 9});
  std::array<DocSet*, 3> sets{&a, &b, &c};
  auto u = DocSet::union_(sets);
  ASSERT_EQ(u->type, DocSet::ARRAY);
  EXPECT_EQ(collect(*u, 10), (std::vector<int32_t>{1, 2, 3, 4, 8, 9}));
}

TEST_F(DocSetTest, unionTwoBitsets) {
  RAMBitDocSet a(64);
  a.mutableBits().set(2);
  a.mutableBits().set(5);
  RAMBitDocSet b(64);
  b.mutableBits().set(5);
  b.mutableBits().set(7);
  std::array<DocSet*, 2> sets{&a, &b};
  auto u = DocSet::union_(sets);
  ASSERT_EQ(u->type, DocSet::BITSET);
  EXPECT_EQ(collect(*u, 64), (std::vector<int32_t>{2, 5, 7}));
}

TEST_F(DocSetTest, unionMixed) {
  ArrDocSet a({1, 3, 10});
  RAMBitDocSet b(64);
  b.mutableBits().set(3);
  b.mutableBits().set(20);
  std::array<DocSet*, 2> sets{&a, &b};
  auto u = DocSet::union_(sets);
  ASSERT_EQ(u->type, DocSet::BITSET);
  EXPECT_EQ(collect(*u, 64), (std::vector<int32_t>{1, 3, 10, 20}));
}

TEST_F(DocSetTest, intersectTwoBitsets) {
  RAMBitDocSet a(64);
  a.mutableBits().set(2);
  a.mutableBits().set(5);
  a.mutableBits().set(7);
  RAMBitDocSet b(64);
  b.mutableBits().set(5);
  b.mutableBits().set(7);
  b.mutableBits().set(9);
  std::array<DocSet*, 2> sets{&a, &b};
  auto u = DocSet::intersect(sets);
  ASSERT_EQ(u->type, DocSet::BITSET);
  EXPECT_EQ(collect(*u, 64), (std::vector<int32_t>{5, 7}));
}

TEST_F(DocSetTest, intersectThreeBitsets) {
  RAMBitDocSet a(64);
  for (int d : {1, 3, 5, 7}) a.mutableBits().set(d);
  RAMBitDocSet b(64);
  for (int d : {3, 5, 9}) b.mutableBits().set(d);
  RAMBitDocSet c(64);
  for (int d : {5, 7, 9}) c.mutableBits().set(d);
  std::array<DocSet*, 3> sets{&a, &b, &c};
  auto u = DocSet::intersect(sets);
  ASSERT_EQ(u->type, DocSet::BITSET);
  EXPECT_EQ(collect(*u, 64), (std::vector<int32_t>{5}));
}

TEST_F(DocSetTest, intersectArrayLeadWithBitset) {
  ArrDocSet array({3, 7, 11});
  RAMBitDocSet bits(64);
  for (int32_t doc : {1, 3, 5, 7, 9, 13}) bits.mutableBits().set(doc);
  std::array<DocSet*, 2> sets{&bits, &array};

  auto result = DocSet::intersect(sets);

  ASSERT_EQ(result->type, DocSet::ARRAY);
  EXPECT_EQ(collect(*result, 64), (std::vector<int32_t>{3, 7}));
}

TEST_F(DocSetTest, intersectBitsetLeadWithArray) {
  RAMBitDocSet bits(100000);
  for (int32_t doc = 0; doc < 500; doc++) bits.mutableBits().set(doc * 2);
  std::vector<int32_t> arrayDocs;
  for (int32_t doc = 0; doc < 2000; doc++) arrayDocs.emplace_back(doc * 3);
  ArrDocSet array(std::move(arrayDocs));
  std::array<DocSet*, 2> sets{&array, &bits};

  auto result = DocSet::intersect(sets);

  ASSERT_EQ(result->type, DocSet::ARRAY);
  auto matches = collect(*result, 100000);
  EXPECT_EQ(result->card(), 167);
  EXPECT_EQ(matches.front(), 0);
  EXPECT_EQ(matches.back(), 996);
}

TEST_F(DocSetTest, intersectMixedThreeWay) {
  ArrDocSet small({4, 8, 12, 16, 20});
  RAMBitDocSet bits(64);
  for (int32_t doc : {2, 4, 8, 10, 16, 20, 30}) bits.mutableBits().set(doc);
  ArrDocSet large({1, 4, 7, 8, 11, 16, 19, 20, 25});
  std::array<DocSet*, 3> sets{&bits, &large, &small};

  auto result = DocSet::intersect(sets);

  ASSERT_EQ(result->type, DocSet::ARRAY);
  EXPECT_EQ(collect(*result, 64), (std::vector<int32_t>{4, 8, 16, 20}));
}

TEST_F(DocSetTest, bitsetResultsHaveCardinality) {
  RAMBitDocSet a(64);
  for (int d : {1, 3, 5, 7}) a.mutableBits().set(d);
  RAMBitDocSet b(64);
  for (int d : {3, 5, 9}) b.mutableBits().set(d);
  std::array<DocSet*, 2> sets{&a, &b};
  EXPECT_EQ(DocSet::union_(sets)->card(), 5);
  EXPECT_EQ(DocSet::intersect(sets)->card(), 2);
}

TEST_F(DocSetTest, andNotRepresentations) {
  constexpr int32_t maxDoc = 130;
  ArrDocSet baseArray({1, 3, 64, 65, 99});
  ArrDocSet excludedArray({3, 64, 99, 120});
  ArrDocSet emptyArray({});
  RAMBitDocSet baseBits(maxDoc), excludedBits(maxDoc), emptyBits(maxDoc);
  for (int32_t doc : baseArray.docs()) baseBits.mutableBits().set(doc);
  for (int32_t doc : excludedArray.docs()) excludedBits.mutableBits().set(doc);
  for (DocSet* base : std::array<DocSet*, 2>{&baseArray, &baseBits}) {
    for (DocSet* excluded : std::array<DocSet*, 2>{&excludedArray, &excludedBits}) {
      std::array<DocSet*, 1> exclusions{excluded};
      auto result = DocSet::andNot(base, exclusions, maxDoc);
      EXPECT_EQ(result->type, base->type);
      EXPECT_EQ(result->card(), 2);
      EXPECT_EQ(collect(*result, maxDoc), (std::vector<int32_t>{1, 65}));
    }
    for (DocSet* empty : std::array<DocSet*, 2>{&emptyArray, &emptyBits}) {
      std::array<DocSet*, 1> exclusions{empty};
      EXPECT_EQ(collect(*DocSet::andNot(base, exclusions, maxDoc), maxDoc),
                collect(*base, maxDoc));
    }
    EXPECT_EQ(collect(*DocSet::andNot(base, {}, maxDoc), maxDoc),
              collect(*base, maxDoc));
    for (DocSet* all : std::array<DocSet*, 2>{&baseArray, &baseBits}) {
      std::array<DocSet*, 1> exclusions{all};
      EXPECT_EQ(DocSet::andNot(base, exclusions, maxDoc)->card(), 0);
    }
    ArrDocSet rest({1, 65});
    std::array<DocSet*, 2> exclusions{&excludedBits, &rest};
    EXPECT_EQ(DocSet::andNot(base, exclusions, maxDoc)->card(), 0);
    EXPECT_EQ(base->card(), 5);  // Inputs remain unchanged.
  }
  std::array<DocSet*, 1> exclusions{&excludedBits};
  EXPECT_EQ(DocSet::andNot(&emptyArray, exclusions, maxDoc)->card(), 0);
}

TEST_F(DocSetTest, andNotArrayDensityRule) {
  ArrDocSet base({1, 2, 3, 4});
  ArrDocSet excluded({4});
  std::array<DocSet*, 1> exclusions{&excluded};
  // At maxDoc 96 the array limit is three docs.
  auto sparse = DocSet::andNot(&base, exclusions, 96);
  EXPECT_EQ(sparse->type, DocSet::ARRAY);
  EXPECT_EQ(collect(*sparse, 96), (std::vector<int32_t>{1, 2, 3}));
  auto dense = DocSet::andNot(&base, {}, 96);
  EXPECT_EQ(dense->type, DocSet::BITSET);
  EXPECT_EQ(collect(*dense, 96), (std::vector<int32_t>{1, 2, 3, 4}));
}

TEST_F(DocSetTest, andNotNullBaseAndRanges) {
  for (int32_t maxDoc : {0, 64, 130}) {
    auto all = DocSet::andNot(nullptr, {}, maxDoc);
    EXPECT_EQ(all->type, DocSet::BITSET);
    EXPECT_EQ(all->card(), maxDoc);  // Includes masking the final partial word.
    std::array<DocSet*, 1> exclusions{all.get()};
    EXPECT_EQ(DocSet::andNot(nullptr, exclusions, maxDoc)->card(), 0);
  }
  ArrDocSet excluded({0, 64, 129});
  std::array<DocSet*, 1> exclusions{&excluded};
  auto result = DocSet::andNot(nullptr, exclusions, 130);
  EXPECT_EQ(result->card(), 127);
  for (int32_t doc = 0; doc < 130; doc++) {
    EXPECT_EQ(result->get(doc), !excluded.get(doc));
  }
  RAMBitDocSet wrongSize(64);
  EXPECT_THROW(DocSet::andNot(&wrongSize, exclusions, 130), std::invalid_argument);
  EXPECT_THROW(DocSet::andNot(nullptr, exclusions, 64), std::invalid_argument);
}

// Windows that follow a filter keep exactly its docs, start at one of them if it
// is an array, and leave no doc behind.
TEST_F(DocSetTest, domainWindowsKeepTheDocsOfTheFilter) {
  constexpr int32_t kMaxDoc = 2000, kWidth = 256;
  for (int round = 0; round < 50; round++) {
    std::vector<int32_t> docs;
    RAMBitDocSet bits(kMaxDoc);
    int32_t gap = (int32_t) rng.rint(1, 400);
    for (int32_t doc = (int32_t) rng.rint(gap); doc < kMaxDoc; doc += (int32_t) rng.rint(1, gap + 1)) {
      docs.push_back(doc);
      bits.mutableBits().set(doc);
    }
    ArrDocSet array(std::vector<int32_t>{docs});
    for (DocSet* filter : {(DocSet*) &array, (DocSet*) &bits, (DocSet*) nullptr}) {
      DomainWindow domain;
      std::vector<int32_t> kept;
      int32_t start = 0;
      while ((start = domain.next(filter, start)) < kMaxDoc) {
        int32_t end = domain.end(filter, start, std::min(start + kWidth, kMaxDoc));
        ASSERT_GT(end, start);
        std::array<uint64_t, kWidth / 64> words;
        words.fill(~0ULL);
        domain.intersect(filter, words, start, end);
        for (int32_t doc = start; doc < end; doc++) {
          if ((words[(size_t) (doc - start) >> 6] >> ((doc - start) & 63)) & 1) kept.push_back(doc);
        }
        if (filter == &array) {
          ASSERT_EQ(start, domain.arrayDocs().front());
          ASSERT_EQ(end - 1, domain.arrayDocs().back());
        }
        start = end;
      }
      if (filter != nullptr) ASSERT_EQ(docs, kept);
      else ASSERT_EQ((size_t) kMaxDoc, kept.size());
    }
  }
}

TEST_F(DocSetTest, builderAddWindowWordsMasksFinalPartialWord) {
  DocSetBuilder builder(130);
  std::array<uint64_t, 2> words{};
  words[0] = (1ULL << 0) | (1ULL << 1) | (1ULL << 63);
  words[1] = (1ULL << 0) | (1ULL << 4) | (1ULL << 10);

  builder.addWindowWords(words.data(), 3, 72, 5);
  auto set = builder.build();

  ASSERT_EQ(set->type, DocSet::ARRAY);
  EXPECT_EQ(set->card(), 5);
  EXPECT_EQ(collect(*set, 130), (std::vector<int32_t>{3, 4, 66, 67, 71}));
}

TEST_F(DocSetTest, builderAddWindowWordsPassesOverEmptyWords) {
  constexpr int32_t maxDoc = 64 * 50 + 3;
  std::vector<int32_t> expected{0, 1023, 1024, 2048 + 64 * 15 + 63, 64 * 48, maxDoc - 1};
  std::vector<uint64_t> words((maxDoc + 63) / 64);
  for (int32_t doc : expected) words[(size_t) doc / 64] |= 1ULL << (doc % 64);
  words.back() |= 1ULL << 40;  // Beyond the window.

  DocSetBuilder builder(maxDoc);
  builder.addWindowWords(words.data(), 0, maxDoc, 90);
  auto set = builder.build();
  ASSERT_EQ(set->type, DocSet::ARRAY);
  EXPECT_EQ(collect(*set, maxDoc), expected);
}

TEST_F(DocSetTest, builderAddWindowWordsPromotesAtAddBoundary) {
  DocSetBuilder builder(96);
  builder.add(1);
  builder.add(2);

  std::array<uint64_t, 1> words{};
  words[0] = (1ULL << 0) | (1ULL << 10);
  builder.addWindowWords(words.data(), 10, 21, 2);
  auto set = builder.build();

  ASSERT_EQ(set->type, DocSet::BITSET);
  EXPECT_EQ(set->card(), 4);
  EXPECT_EQ(collect(*set, 96), (std::vector<int32_t>{1, 2, 10, 20}));
}

TEST_F(DocSetTest, builderSizeEstimateMatchesPublishedStorage) {
  for (int32_t maxDoc : {0, 1, 31, 32, 33, 64, 65, 96, 1024}) {
    int32_t limit = DocSetBuilder::arrayLimitFor(maxDoc);
    for (int32_t card : {0, std::min(1, maxDoc), limit, std::min(limit + 1, maxDoc), maxDoc}) {
      SCOPED_TRACE(::testing::Message() << maxDoc << '/' << card);
      for (int mode = 0; mode < 4; mode++) {
        DocSetBuilder builder(maxDoc);
        if (mode == 0) {
          for (int32_t doc = 0; doc < card; doc++) builder.add(doc);
        } else if (mode == 1) {
          std::vector<int32_t> docs((size_t)card);
          for (int32_t doc = 0; doc < card; doc++) docs[(size_t)doc] = doc;
          builder.addSorted(docs);
        } else if (mode == 2) {
          builder.addRange(0, card);
        } else if (card > 0) {
          std::vector<uint64_t> words((size_t)FixedBitSet::sizeInWords(maxDoc));
          FixedBitSet bits(words.data(), maxDoc);
          for (int32_t doc = 0; doc < card; doc++) bits.set(doc);
          builder.addWindowWords(words.data(), 0, maxDoc, card);
        }
        auto docs = builder.build();
        EXPECT_EQ(card, docs->card());
        EXPECT_EQ(DocSetBuilder::estimateBytes(maxDoc, card), docs->ramBytesUsed());
      }
    }
  }
}

TEST_F(DocSetTest, builderAddSortedPromotesOnSpanOverflow) {
  DocSetBuilder builder(96);
  std::array<int32_t, 2> first{1, 2};
  std::array<int32_t, 3> second{10, 20, 95};

  builder.addSorted(first);
  builder.addSorted(second);
  auto set = builder.build();

  ASSERT_EQ(set->type, DocSet::BITSET);
  EXPECT_EQ(set->card(), 5);
  EXPECT_EQ(collect(*set, 96),
            (std::vector<int32_t>{1, 2, 10, 20, 95}));
}

TEST_F(DocSetTest, builderAddRangeAcrossPromotion) {
  // arrayLimit(200) is 7: five docs stay an array, the next range promotes.
  DocSetBuilder array(200);
  array.addRange(1, 3);
  array.addRange(5, 5);
  array.addRange(7, 10);
  auto arr = array.build();
  ASSERT_EQ(arr->type, DocSet::ARRAY);
  EXPECT_EQ(collect(*arr, 200), (std::vector<int32_t>{1, 2, 7, 8, 9}));

  DocSetBuilder builder(200);
  builder.addRange(1, 3);
  builder.addRange(7, 10);
  builder.addRange(60, 130);
  builder.add(140);
  builder.addRange(192, 200);
  auto set = builder.build();

  ASSERT_EQ(set->type, DocSet::BITSET);
  std::vector<int32_t> expected{1, 2, 7, 8, 9};
  for (int32_t doc = 60; doc < 130; doc++) expected.push_back(doc);
  expected.push_back(140);
  for (int32_t doc = 192; doc < 200; doc++) expected.push_back(doc);
  EXPECT_EQ(set->card(), (int32_t)expected.size());
  EXPECT_EQ(collect(*set, 200), expected);
}

// A thread takes the words that it released, cleared, for a set of about the
// same size. A set in use keeps its own.
TEST_F(DocSetTest, releasedWordsAreUsedAgain) {
  auto set = std::make_unique<RAMBitDocSet>(300000);
  uint64_t* words = set->mutableBits().words;
  std::fill_n(words, FixedBitSet::sizeInWords(300000), ~0ULL);
  set.reset();
  RAMBitDocSet next(299000), other(299000);
#ifndef __SANITIZE_ADDRESS__
  EXPECT_EQ(words, next.bits().words);
#endif
  EXPECT_EQ(0, next.card());
  EXPECT_NE(next.bits().words, other.bits().words);
}

TEST_F(DocSetTest, lazyCardinalityIsSafeForConcurrentReaders) {
  RAMBitDocSet docs(100'000);
  for (int i = 0; i < 100'000; i += 3) docs.mutableBits().set(i);
  EXPECT_EQ(-1, docs.cachedCard());
  std::vector<std::thread> readers;
  for (int i = 0; i < 8; i++) {
    readers.emplace_back([&] { for (int j = 0; j < 100; j++) EXPECT_EQ(33'334, docs.card()); });
  }
  for (auto& reader : readers) reader.join();
  EXPECT_EQ(33'334, docs.cachedCard());
  DocSetBuilder builder(1'000);
  for (int i = 0; i < 500; i++) builder.add(i);
  EXPECT_EQ(500, builder.card());
  auto built = builder.build();
  EXPECT_EQ(500, built->cachedCard());
}

TEST_F(DocSetTest, rangesBuildTheSameSetAsOnePass) {
  constexpr int32_t maxDoc = 30001;
  for (int32_t step : {1, 3, 400, maxDoc}) {
    SCOPED_TRACE(step);
    DocSetBuilder serial(maxDoc), split(maxDoc);
    for (int32_t doc = 0; doc < maxDoc; doc += step) serial.add(doc);
    int32_t prefixEnd = DomainPart{0, 4}.docs(maxDoc).second;
    for (int32_t doc = 0; doc < prefixEnd; doc += step) split.add(doc);
    split.beginRanges();
    std::atomic<int32_t> card = 0;
    {
      std::vector<std::jthread> threads;
      for (int32_t i = 1; i < 4; i++) {
        threads.emplace_back([&, i] {
          auto part = DocSetBuilder::range(split);
          auto [begin, end] = DomainPart{i, 4}.docs(maxDoc);
          for (int32_t doc = (begin + step - 1) / step * step; doc < end; doc += step) {
            part.add(doc);
            card++;
          }
        });
      }
    }
    split.finishRanges(card);
    auto expected = serial.build(), actual = split.build();
    EXPECT_EQ(expected->type, actual->type);
    EXPECT_EQ(expected->card(), actual->card());
    EXPECT_EQ(collect(*expected, maxDoc), collect(*actual, maxDoc));
  }
}

TEST_F(DocSetTest, domainPartsCoverEveryDocOnce) {
  for (int32_t size : {0, 1, 4096, 4097, 30001}) {
    for (int32_t count : {1, 3, 7, 20}) {
      int64_t next = 0;
      for (int32_t i = 0; i < count; i++) {
        auto [begin, end] = DomainPart{i, count}.of(size);
        EXPECT_EQ(next, begin);
        next = end;
      }
      EXPECT_EQ(size, next);
    }
  }
}

}  // namespace luxir::test
