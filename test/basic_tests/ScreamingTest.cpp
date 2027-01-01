// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <gtest/gtest.h>
#include <array>
#include <iostream>
#include <vector>
#include <random>
#include "test/LuxirTest.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/util/screaming.h"
#include "luxir/index/ScreamingBuilder.h"

using namespace luxir;

namespace {
class ScratchResource : public std::pmr::memory_resource {
public:
  size_t live = 0;
  int remaining = -1;

private:
  void* do_allocate(size_t bytes, size_t alignment) override {
    if (remaining == 0) throw std::bad_alloc();
    if (remaining > 0) --remaining;
    auto* ptr = std::pmr::new_delete_resource()->allocate(bytes, alignment);
    live += bytes;
    return ptr;
  }
  void do_deallocate(void* ptr, size_t bytes, size_t alignment) override {
    live -= bytes;
    std::pmr::new_delete_resource()->deallocate(ptr, bytes, alignment);
  }
  bool do_is_equal(const memory_resource& other) const noexcept override { return this == &other; }

};
} // namespace

class ScreamingTest : public luxir::LuxirTest {
public:

  // Utility class to make it easier to test screaming bitset
  class BldBase {
  public:
    Rng rng;

    size_t numBytes{};
    std::string resultStr;
    const char* ptrToEnd{};
    std::vector<screaming::BitSet::Bits::word_type> buf;  // used by obs
    screaming::BitSet::Bits obs{};  // 64K small bit set
    std::unique_ptr<screaming::BitSet> bitset;
    uint64_t addHash = 1;
    int base = 0; // the base of the current bucket
    int curr = -1;  // the current value added
    int nAdds = 0;

    explicit BldBase(const Rng& rng = LuxirTest::rng) : rng(rng) {
      buf.resize(screaming::BitSet::Bits::fixedNumWords);
      obs = screaming::BitSet::Bits(&buf[0]);
    }

    virtual ~BldBase() = default;

    virtual void virtAdd(int val) = 0;

    virtual void finishBuild() = 0;


    void add(int val) {
      if (val <= curr || val == 0x7fffffff) return;
      curr = val;
      addHash = addHash * 31 + val;
      virtAdd(val);
      nAdds++;
    }

    bool nextBucket(int nbuckets = 1) {
      int64_t newBase = base + 0x00010000 * (int64_t)nbuckets;
      if (newBase > INT_MAX) {
        return false;
      }
      base = (int)newBase;
      return true;
    }

    int bucketMax() const {
      return base | 0x0ffff;
    }

    /*
    int leftInBucket() const {
      return bucketMax() - curr;
    }
     */


/*
    void addInBucket() {
      if (leftInBucket() > 0) {
        add(curr + 1 + rng.rint(leftInBucket()));
      }
    }
*/
    void addSmallBucket() {
      // either small or big type of sparse buckets to better test boundaries
      int card = rng.rbool() ? rng.rint(1,5) : (int)(screaming::BitSet::BUCKET_SPARSE_MAX - rng.rint(3));
      addSmallBucket(card);
    }

    // This also works for buckets that are slightly bigger than a sparse bucket (to test that boundary)
    void addSmallBucket(int cardinality) {
      if (base < 0) return;
      auto card = cardinality;
      int r = rng.rint(100);
      if (r<5) {  // 5% of the time, start near first value
        add(base + rng.rint(1,3));
        --card;
        if (r<10) --card;  // account for last value
      }

      for (int i=0; i<card; i++) {
        auto gap = rng.rint(1, 65536/cardinality);
        add(curr + gap);
      }

      if (r>=5 && r < 10) { // 5% of the time, end around highest value
        add(bucketMax() - rng.rint(3));
      }

      nextBucket();
    }


    // TODO: add a mostly full bucket...
    void addBucket() {
      int r = rng.rint(100);
      if (r<50) {
        addSmallBucket();
      } else {
        if (r < 60) {
          // just over the number of entries to transition to a bitmap
          int card = (int) (screaming::BitSet::BUCKET_SPARSE_MAX + 1 + rng.rint(3));
          addSmallBucket(card);
        } else {
          // random bucket
          addMidBucket();
        }
      }
    }

    void addMidBucket() {
      if (base < 0) return;
      // fill bitset word at a time
      for (auto& elem : buf) {
        elem = rng() & rng() & rng();   // ~12.5% of the bits set, to speed up processing
      }

      // since zero words have special handling in bitsets, zero out a random word or two (esp near beginning or end)
      if (rng.rbool()) {
        buf[rng.rint(2)] = 0;
      }
      if (rng.rbool()) {
        buf[buf.size() - 1 - rng.rint(2)] = 0;
      }

      // now iterate over bits and add to our builder
      int val = -1;
      for(;val < (int)screaming::BitSet::Bits::fixedSize - 1;) {
        val = (int)obs.nextSetBit(val + 1);
        if (val == (int)screaming::BitSet::Bits::MAX_INDEX) break;
        add(base + val);
      }

      nextBucket();
    }




    bool verifyIterator() const {
      int card = 0;
      uint64_t itHash = 1;
      screaming::BitSet::Iterator it(*bitset);
      for(;;) {
        auto val = it.next();
        if (val == screaming::BitSet::END) break;
        itHash = itHash * 31 + val;
        card++;
      }
      EXPECT_EQ(card, nAdds);
      // std::cout << "nAdds=" << nAdds << std::endl;
      EXPECT_EQ(addHash, itHash);
      return addHash == itHash;
    }

    bool verifyIteratorSkips() {
      int card = 0;
      uint64_t itHash = 1;
      screaming::BitSet::Iterator it(*bitset);
      std::vector<screaming::BitSet::Iterator> iters;
      for (int i=0; i<8; i++) {
        iters.emplace_back(*bitset);
      }
      // select() is the inverse of rank(), so we verify it as we walk: after each
      // rank() below, select(rank) must return the value we are sitting on.  This
      // covers both the stateless select() and the amortized Selector without
      // recording the values separately.  (Only used on modest bucket counts;
      // stateless select()'s linear bucket scan would be quadratic otherwise.)
      std::vector<int32_t> selScratch((size_t)bitset->nBuckets + 1);
      screaming::BitSet::Selector selector(*bitset, selScratch);
      int last = it.val();
      for(;;) {
        int val = it.next();

        auto gap = (int64_t)val - last;  // this can exceed signed int
        int seekTarget = last + 1 + (int)rng.rint(gap);
        assert(seekTarget > last && seekTarget <= val);
        auto& skipIter = iters[rng.rint(iters.size())];
        if (skipIter.val() < last && rng.rbool()) {
          // mix in some calls to next()
          int n = skipIter.next();
          EXPECT_TRUE(n <= last);
        }
        // std::cout << "\tseeking target=" << seekTarget << " expected val=" << val << " last=" << last << std::endl;

        last = val;

        int seekResult = skipIter.advance(seekTarget);
        if (val != seekResult) {
          EXPECT_EQ(val, seekResult);
        }

        if (val == screaming::BitSet::END) break;

        int rank = it.rank();
        if (card != rank) {
          rank = it.rank(); // breakpoint here
          EXPECT_EQ(card, rank);
        }
        int rankResult = skipIter.rank();
        if (rankResult != rank) {
          rankResult = skipIter.rank(); // breakpoint here
          EXPECT_EQ(rank, rankResult);
        }

        // Inverse check: select(rank) must round-trip back to the current value.
        EXPECT_EQ(val, bitset->select(rank));
        EXPECT_EQ(val, selector.select(rank));
        EXPECT_EQ(rank, selector.rankOf(val));
        if (seekTarget < val) { EXPECT_EQ(-1, selector.rankOf(seekTarget)); }

        itHash = itHash * 31 + val;
        card++;
      }
      EXPECT_EQ(card, nAdds);
      EXPECT_EQ(bitset->cardinality(), nAdds);
      EXPECT_EQ(selector.cardinality(), nAdds);
      // std::cout << "nAdds=" << nAdds << std::endl;
      EXPECT_EQ(addHash, itHash);
      return addHash == itHash;
    }
  };


  class OutputStreamBuilder : public BldBase {
  public:

    MemPool pool;
    RAMFile ramFile = {""};
    OutputStream os{&ramFile};
    // Junk written before the builder exists misaligns the stream start; the
    // builder must pad back to the format's 8-aligned set start.
    int prefixBytes;
    ScreamingBuilder builder;

    explicit OutputStreamBuilder(const Rng& rng = LuxirTest::rng, int prefix = 0)
        : BldBase(rng),
          prefixBytes([&] {
            for (int i = 0; i < prefix; i++) os.write((char)0x5A);
            return prefix;
          }()),
          builder(pool, os) {
    }

    void virtAdd(int val) override {
      builder.add(val);
    }

    void finishBuild() override {
      numBytes = builder.flush();
      auto card = builder.cardinality();
      EXPECT_EQ(nAdds, card);
      os.close();
      numBytes = ramFile.size();
      resultStr.resize(numBytes);
      ramFile.copyTo(&resultStr[0]);
      EXPECT_EQ(numBytes, resultStr.size());
      ptrToEnd = resultStr.c_str() + resultStr.size();
      bitset = std::make_unique<screaming::BitSet>(ptrToEnd);
    }

    ~OutputStreamBuilder() override = default;
  };

  class SStreamBuilder : public BldBase {
  public:
    std::ostringstream out;
    screaming::StringStreamBuilder builder{out};
    std::string resultStr;

    explicit SStreamBuilder(const Rng& rng = LuxirTest::rng) : BldBase(rng) {
    }

    void virtAdd(int val) override {
      builder.add(val);
    }

    void finishBuild() override {
      numBytes = builder.flush();
      auto card = builder.cardinality();
      EXPECT_EQ(nAdds, card);
      resultStr = out.str();
      // ASSERT_EQ(numBytes, resultStr.size());   // can't use ASSERT_EQ in this context
      EXPECT_EQ(numBytes, resultStr.size());
      ptrToEnd = resultStr.c_str() + resultStr.size();
      bitset = std::make_unique<screaming::BitSet>(ptrToEnd);
    }

    ~SStreamBuilder() override = default;
  };


};

TEST_F(ScreamingTest, stringBuilderReclaimsUnflushedScratch) {
  ScratchResource resource;
  std::ostringstream out;
  {
    screaming::StringStreamBuilder builder(out, &resource);
    // More descriptors than fit in the first scratch block.
    for (int i = 0; i < 300; ++i) builder.add(i << 16);
    EXPECT_GT(resource.live, 0u);
  }
  EXPECT_EQ(0u, resource.live);
}

TEST_F(ScreamingTest, stringBuilderReclaimsScratchAfterFailedFlush) {
  ScratchResource resource;
  std::ostringstream out;
  {
    screaming::StringStreamBuilder builder(out, &resource);
    for (int i = 0; i < 300; ++i) builder.add(i << 16);
    out.setstate(std::ios::badbit);
    EXPECT_THROW(out.exceptions(std::ios::badbit), std::ios_base::failure);
    EXPECT_THROW(builder.flush(), std::ios_base::failure);
  }
  EXPECT_EQ(0u, resource.live);
}

TEST_F(ScreamingTest, stringBuilderAllocationFailureUnwinds) {
  bool succeeded = false;
  for (int failAt = 0; failAt < 32 && !succeeded; ++failAt) {
    ScratchResource resource;
    resource.remaining = failAt;
    std::ostringstream out;
    try {
      screaming::StringStreamBuilder builder(out, &resource);
      for (int i = 0; i < 300; ++i) builder.add(i << 16);
      builder.flush();
      succeeded = true;
    } catch (const std::bad_alloc&) {}
    EXPECT_EQ(0u, resource.live) << "failure at allocation " << failAt;
  }
  EXPECT_TRUE(succeeded);
}

TEST_F(ScreamingTest, fixedRangeOr) {
  std::mt19937_64 random(0x5b83);
  for (int32_t size : {1, 63, 64, 65, 137, 4099}) {
    int32_t words = (int32_t) screaming::FixedBitSet::sizeInWords(size);
    for (int32_t sourceOffset = 0; sourceOffset < 8; sourceOffset++) {
      std::vector<uint64_t> source((size_t) (words + sourceOffset));
      for (auto& word : source) word = random();
      screaming::FixedBitSet bits(source.data() + sourceOffset, size);
      for (int32_t destinationOffset = 0; destinationOffset < 8; destinationOffset++) {
        for (int32_t trial = 0; trial < 20; trial++) {
          int32_t from = trial == 0 ? 0 : (int32_t) (random() % (uint32_t) (size + 1));
          int32_t to = trial < 2 ? size : from + (int32_t) (random() % (uint32_t) (size - from + 1));
          if (trial == 2 && size >= 65) {
            from = 1;
            to = 65;
          }
          std::vector<uint64_t> actual((size_t) (words + destinationOffset + 1));
          for (auto& word : actual) word = random();
          auto expected = actual;
          for (int32_t bit = from; bit < to; bit++) {
            if (bits.get(bit)) {
              expected[(size_t) (destinationOffset + ((bit - from) >> 6))]
                  |= 1ULL << ((bit - from) & 63);
            }
          }
          bits.orRange(std::span<uint64_t>(actual).subspan((size_t) destinationOffset), from, to);
          EXPECT_EQ(expected, actual);
        }
      }
    }
  }
}

TEST_F(ScreamingTest, fillWordsMatchesIteration) {
  std::mt19937 random(0x3f11);
  for (int trial = 0; trial < 4; trial++) {
    SStreamBuilder set;
    for (int bucket = 0; bucket < 5; bucket++) {
      // Empty, sparse, and dense with a fifth or half of the docs.
      uint32_t gap = std::array<uint32_t, 4>{0, 97, 5, 2}[(size_t)(bucket + trial) % 4];
      for (int doc = bucket << 16; gap != 0 && doc < (bucket + 1) << 16; doc++) {
        if (random() % gap == 0) set.add(doc);
        // Sparse buckets hold runs too, some shorter than a word.
        if (gap == 97 && random() % 2000 == 0) {
          for (int n = (int)(random() % 200); n > 0 && doc + 1 < (bucket + 1) << 16; n--) set.add(++doc);
        }
      }
    }
    set.finishBuild();
    int32_t limit = 5 * 65536 + 100;
    for (int32_t longest : {70, 4096, 3 * 65536}) {
      screaming::BitSet::Iterator actual(*set.bitset), expected(*set.bitset);
      for (int32_t min = 0; min < limit;) {
        // Before a window: skipped docs, or a cursor inside or behind it.
        int32_t ahead = min + (int32_t)(random() % 100);
        if (random() % 4 == 0 && expected.val() < ahead) {
          ASSERT_EQ(expected.advance(ahead), actual.advance(ahead));
        }
        int32_t max = min + (random() % 2 ? longest : (int32_t)(random() % (uint32_t)longest));
        std::vector<uint64_t> want((size_t)(max - min + 63) / 64, 1ULL << 40);
        auto got = want;
        if (min < max) {
          int32_t doc = expected.val();
          if (doc < min) doc = expected.advance(min);
          for (; doc < max; doc = expected.next()) want[(size_t)(doc - min) >> 6] |= 1ULL << ((doc - min) & 63);
        }
        actual.fillWords(got, min, max);
        ASSERT_EQ(want, got) << min << ':' << max;
        ASSERT_EQ(expected.val(), actual.val()) << min << ':' << max;
        if (actual.val() >= 0 && actual.val() != screaming::BitSet::END) {
          ASSERT_EQ(expected.rank(), actual.rank());
        }
        min = max + (random() % 3 == 0 ? (int32_t)(random() % 9000) : 0);
      }
      // The last skip can pass the end of the set without a window there.
      uint64_t past = 0;
      actual.fillWords(std::span(&past, 1), limit + 9000, limit + 9064);
      EXPECT_EQ(0u, past);
      EXPECT_EQ(screaming::BitSet::END, actual.val());
    }
  }
}

TEST_F(ScreamingTest, nonzeroWords) {
  std::mt19937_64 random(0x71);
  for (int32_t trial = 0; trial < 2000; trial++) {
    int32_t size = 1 + (int32_t) (random() % 40);
    auto density = random() % 8;
    // Exactly as long as the words, so that a read past them is seen.
    auto words = std::make_unique<uint64_t[]>((size_t) size);
    for (int32_t i = 0; i < size; i++) words[(size_t) i] = random() % 8 < density ? 1ULL << random() % 64 : 0;
    int32_t from = (int32_t) (random() % (uint32_t) (size + 1));
    int32_t to = from + (int32_t) (random() % (uint32_t) (size - from + 1));
    int32_t first = from;
    while (first < to && words[(size_t) first] == 0) first++;
    EXPECT_EQ(first, screaming::nextNonzeroWord(words.get(), from, to));
    int32_t count = std::min(8, to - from);
    if (count == 0) continue;
    uint32_t mask = 0;
    for (int32_t i = 0; i < count; i++) mask |= (uint32_t) (words[(size_t) (from + i)] != 0) << i;
    EXPECT_EQ(mask, screaming::nonzeroWords(words.get() + from, count));
  }
}

TEST_F(ScreamingTest, intersectionCardinalityAcrossBuckets) {
  SStreamBuilder set;
  std::vector<int32_t> members;
  for (int doc = 0; doc < 4 * 65536; doc++) {
    if ((doc / 65536 == 0 && doc % 97 == 0) || (doc / 65536 == 2 && doc % 3 != 0)
        || doc == 3 * 65536 + 17) {
      set.add(doc);
      members.push_back(doc);
    }
  }
  set.finishBuild();
  for (int size : {0, 13, 65536, 2 * 65536 + 101, 4 * 65536 + 3}) {
    screaming::RAMFixedBitSet bits(size);
    for (int doc = 0; doc < size; doc += 7) bits.set(doc);
    int expected = 0;
    for (int doc : members) if (doc < size && bits.get(doc)) expected++;
    EXPECT_EQ(expected, set.bitset->intersectionCardinality(bits));
  }
}

TEST_F(ScreamingTest, debug) {
}

TEST_F(ScreamingTest, DetachedBitmapRanks) {
  constexpr int bucket = screaming::BitSet::BUCKET_SIZE;
  constexpr int maxDoc = 4 * bucket + 4112;
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  std::vector<int32_t> members;
  for (auto [base, count] : {std::pair(0, 4096), std::pair(2 * bucket, 4097),
                            std::pair(3 * bucket, bucket), std::pair(4 * bucket, 4097)}) {
    for (int i = 0; i < count; ++i) {
      auto doc = base + i + (base == 4 * bucket && i >= 511 ? 3 : 0);
      builder.add(doc);
      members.push_back(doc);
    }
  }
  builder.flush();
  auto bytes = out.str();
  ReadView view(bytes);
  auto cardinality = (uint32_t)members.size();
  BitmapLocator locator(view.size(), maxDoc, cardinality, {});
  auto tail = locator.tail();
  auto detached = std::string(tail.in(view).data(), tail.bytes);
  // The upper bound includes the absent bucket and hence starts in a container.
  EXPECT_LT(tail.offset, view.size() - 4 * sizeof(screaming::BitSet::BucketDescriptor) - 2);
  std::array docs = {0, 0, 4095, 4096, bucket, bucket + 1, 2 * bucket + 511, 2 * bucket + 512,
                     2 * bucket + 4096, 3 * bucket + 63, 3 * bucket + 64, 4 * bucket - 1,
                     4 * bucket + 510, 4 * bucket + 511, 4 * bucket + 512, 4 * bucket + 514, maxDoc - 1};
  auto doc = [&](size_t i) { return docs[i]; };
  std::array<int32_t, docs.size()> expected;
  expected.fill(-1);
  screaming::BitSet bitmap;
  ASSERT_TRUE(bitmap.set(view));
  screaming::BitSet::Iterator it(bitmap);
  size_t from = 0;
  for (size_t i = 0; i < docs.size(); ++i) {
    from = (size_t)screaming::gallopLowerBound((int64_t)from, (int64_t)members.size(), docs[i],
        [&](int64_t at) { return members[at]; });
    if (from < members.size() && members[from] == docs[i]) expected[i] = (int32_t)from;
    if (it.val() < docs[i]) it.advance(docs[i]);
    EXPECT_EQ(expected[i], it.val() == docs[i] ? it.rank() : -1);
  }
  for (bool narrow : {false, true}) {
    std::array<int32_t, docs.size()> actual;
    actual.fill(-1);
    auto emit = [&](size_t row, uint32_t rank) { actual[row] = (int32_t)rank; };
    BitmapLocator::RankOrder order;
    locator.visitBuckets(ReadView(detached), docs.size(), doc, [&](auto bucket, size_t first, size_t end) {
      if (!narrow || bucket.sparse()) {
        locator.visitContainer(bucket, bucket.extent.in(view), first, end, order, doc, emit);
      } else {
        locator.visitGroups(bucket, first, end, doc, [&](auto group, size_t from, size_t to) {
          locator.visitDense(bucket, group, group.checkpoint.in(view), group.words.in(view), from, to, order, doc, emit);
        });
      }
    });
    EXPECT_EQ(expected, actual);
  }
}

TEST_F(ScreamingTest, RejectsMalformedDetachedBitmap) {
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  builder.add(1);
  builder.add(3);
  for (int i = 0; i < 4097; ++i) builder.add(65536 + i);
  builder.flush();
  auto bytes = out.str();
  size_t directory = bytes.size() - 2 - 2 * sizeof(screaming::BitSet::BucketDescriptor);
  BitmapLocator locator(bytes.size(), 65536 + 4112, 4099, {});
  std::array docs = {1, 65536 + 512};
  for (auto [offset, value] : {std::pair(bytes.size() - 2, 3), std::pair(directory + 4, 4),
                              std::pair(directory + 10, 65535), std::pair(2uL, 1),
                              std::pair(8uL + screaming::BitSet::RANK_INDEX_OFFSET + 2, 0)}) {
    SCOPED_TRACE(offset);
    auto damaged = bytes;
    auto written = (uint16_t)value;
    std::memcpy(damaged.data() + offset, &written, sizeof(written));
    ReadView view(damaged);
    BitmapLocator::RankOrder order;
    auto doc = [&](size_t row) { return docs[row]; };
    auto read = [&] {
      // Directory entries after the last requested doc are still checked.
      auto rows = offset >= directory ? 1u : docs.size();
      locator.visitBuckets(locator.tail().in(view), rows, doc, [&](auto bucket, size_t first, size_t end) {
        locator.visitContainer(bucket, bucket.extent.in(view), first, end, order, doc, [](auto, auto) {});
      });
    };
    EXPECT_THROW(read(), SegmentCorruptError);
  }
}

TEST_F(ScreamingTest, RejectsRowsThatRouteBackwards) {
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  for (int bucket = 0; bucket < 3; ++bucket) builder.add(bucket * 65536 + 7);
  builder.flush();
  auto bytes = out.str();
  ReadView view(bytes);
  BitmapLocator locator(bytes.size(), 3 * 65536, 3, {});
  for (auto docs : {std::array{2 * 65536 + 7, 7}, std::array{65536 + 7, 65536 - 1}}) {
    auto doc = [&](size_t row) { return docs[row]; };
    EXPECT_THROW(locator.visitBuckets(locator.tail().in(view), docs.size(), doc, [](auto, size_t, size_t) {}),
                 SegmentCorruptError);
  }
}

TEST_F(ScreamingTest, RejectsCorruptionInUnvisitedBitmapDescriptors) {
  using Bitmap = screaming::BitSet;
  using Descriptor = Bitmap::BucketDescriptor;
  constexpr uint32_t maxDoc = 100'000'000;
  constexpr uint32_t width = Bitmap::BUCKET_SIZE;
  constexpr uint32_t lastId = maxDoc / width;
  constexpr uint32_t lastSize = maxDoc % width;
  constexpr uint32_t lastEntry = lastId - 5;
  constexpr uint32_t members = lastEntry * 5 + lastSize;
  static_assert(lastEntry % 16 == 0);
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  for (uint32_t id = 0; id <= lastId; ++id) {
    if (id && id <= 5) continue;
    for (uint32_t i = 0; i < (id == lastId ? lastSize : 5); ++i) builder.add(id * width + i);
  }
  builder.flush();
  auto bytes = out.str();
  size_t directory = bytes.size() - sizeof(uint16_t) - (lastEntry + 1) * sizeof(Descriptor);
  std::array docs = {1u, 2 * width, 6 * width + 4};
  auto read = [&](ReadView view, uint32_t cardinality) {
    BitmapLocator locator(view.size(), maxDoc, cardinality, {});
    BitmapLocator::RankOrder order;
    std::array ranks = {-1, -1, -1};
    auto doc = [&](size_t row) { return docs[row]; };
    locator.visitBuckets(locator.tail().in(view), docs.size(), doc, [&](auto bucket, size_t first, size_t end) {
      locator.visitContainer(bucket, bucket.extent.in(view), first, end, order, doc,
                             [&](size_t row, uint32_t rank) { ranks[row] = (int)rank; });
    });
    return ranks;
  };
  EXPECT_EQ((std::array{1, -1, 9}), read(bytes, members));
  enum { ORDER, CHAIN, END, DOC_DOMAIN, TOTAL };
  for (auto check : {ORDER, CHAIN, END, DOC_DOMAIN, TOTAL}) {
    SCOPED_TRACE(check);
    auto damaged = bytes;
    auto index = check == END || check == DOC_DOMAIN ? lastEntry : 64;
    char* address = damaged.data() + directory + index * sizeof(Descriptor);
    auto entry = loadUnaligned<Descriptor>(address);
    uint32_t cardinality = members;
    switch (check) {
      case ORDER: --entry.upperBits; break;
      case CHAIN: entry.offset += Bitmap::BLOCK_ALIGN; break;
      case END: entry.size = 4095; cardinality -= lastSize - 4096; break;
      case DOC_DOMAIN: ++entry.size; ++cardinality; break;
      case TOTAL: ++entry.size; break; // Five and six IDs have the same padded size.
    }
    std::memcpy(address, &entry, sizeof(entry));
    EXPECT_THROW(read(damaged, cardinality), SegmentCorruptError);
  }
}

TEST_F(ScreamingTest, ChecksUnvisitedSparseIds) {
  constexpr int count = 131;
  constexpr int maxDoc = 512;
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  for (int i = 0; i < count; ++i) builder.add(i * 2);
  builder.flush();
  auto bytes = out.str();
  BitmapLocator locator(bytes.size(), maxDoc, count, {});
  auto ranks = [&](ReadView view, int target) {
    BitmapLocator::RankOrder order;
    std::array actual = {-1, -1};
    auto doc = [&](size_t) { return target; };
    locator.visitBuckets(locator.tail().in(view), actual.size(), doc, [&](auto bucket, size_t first, size_t end) {
      locator.visitIds(bucket, bucket.ids().in(view), first, end, order, doc,
                       [&](size_t row, uint32_t rank) { actual[row] = (int)rank; });
    });
    return actual;
  };
  for (auto [target, expected] : {std::pair(0, 0), {2, 1}, {3, -1}, {258, 129}, {260, 130}, {261, -1}}) {
    SCOPED_TRACE(target);
    EXPECT_EQ((std::array{expected, expected}), ranks(bytes, target));
  }
  for (auto [position, value] : {std::pair(32, 62), {64, 125}, {count - 1, maxDoc}}) {
    SCOPED_TRACE(position);
    auto damaged = bytes;
    auto id = (uint16_t)value;
    std::memcpy(damaged.data() + position * sizeof(id), &id, sizeof(id));
    EXPECT_THROW(ranks(damaged, 2), SegmentCorruptError);
    EXPECT_THROW(ranks(damaged, 3), SegmentCorruptError);
  }
}

TEST_F(ScreamingTest, DenseLastWordChecksDomainAndCardinality) {
  constexpr int count = 4097;
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  for (int i = 0; i < count; ++i) builder.add(i);
  builder.flush();
  auto bytes = out.str();
  BitmapLocator locator(bytes.size(), 4112, count, {});
  auto read = [&](ReadView view) {
    BitmapLocator::RankOrder order;
    auto doc = [](size_t) { return 4096; };
    locator.visitBuckets(locator.tail().in(view), 1, doc, [&](auto bucket, size_t first, size_t end) {
      locator.visitContainer(bucket, bucket.extent.in(view), first, end, order, doc, [](auto, auto) {});
    });
  };
  EXPECT_NO_THROW(read(bytes));
  for (auto word : {uint64_t(1) | (uint64_t(1) << 8), uint64_t(1) | (uint64_t(1) << 16)}) {
    auto damaged = bytes;
    std::memcpy(damaged.data() + 4096 / 8, &word, sizeof(word));
    EXPECT_THROW(read(damaged), SegmentCorruptError);
  }
}

TEST_F(ScreamingTest, DenseCheckpointMustAgreeWithConsumedWords) {
  constexpr int count = 8192;
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  builder.add(511);
  builder.add(512);
  for (int i = 0; i < count - 2; ++i) builder.add(1024 + i);
  builder.flush();
  auto bytes = out.str();
  BitmapLocator locator(bytes.size(), screaming::BitSet::BUCKET_SIZE, count, {});

  for (bool narrow : {false, true}) {
    for (int firstDoc : {510, 511}) {
      SCOPED_TRACE(firstDoc);
      SCOPED_TRACE(narrow);
      auto read = [&](ReadView view) {
        BitmapLocator::RankOrder order;
        std::array ranks = {-1, -1};
        auto doc = [&](size_t at) { return at == 0 ? firstDoc : 512; };
        auto emit = [&](size_t row, uint32_t rank) { ranks[row] = (int)rank; };
        locator.visitBuckets(locator.tail().in(view), ranks.size(), doc, [&](auto bucket, size_t first, size_t end) {
          if (narrow) {
            locator.visitGroups(bucket, first, end, doc, [&](auto group, size_t from, size_t to) {
              locator.visitDense(bucket, group, group.checkpoint.in(view), group.words.in(view),
                                 from, to, order, doc, emit);
            });
          } else {
            locator.visitContainer(bucket, bucket.extent.in(view), first, end, order, doc, emit);
          }
        });
        return ranks;
      };
      EXPECT_EQ((std::array{firstDoc == 511 ? 0 : -1, 1}), read(ReadView(bytes)));
      auto damaged = bytes;
      uint16_t wrong = 2;
      std::memcpy(damaged.data() + screaming::BitSet::RANK_INDEX_OFFSET + sizeof(wrong), &wrong, sizeof(wrong));
      EXPECT_THROW(read(ReadView(damaged)), SegmentCorruptError);
    }
  }
}

TEST_F(ScreamingTest, basic) {
  std::ostringstream ss;
  screaming::StringStreamBuilder builder(ss);
  builder.add(0xabcdef);
  auto nbytes = builder.flush();
  std::string result = ss.str();
  // std::cout << "Screaming bitset size = " << nbytes << std::endl;
  ASSERT_EQ(result.size(), nbytes);

  void* ptrToEnd = (void*)(result.c_str() + result.size());
  screaming::BitSet bs(ptrToEnd);

  screaming::BitSet::Iterator iter(bs);
  ASSERT_EQ(iter.val(), -1); // start off at -1
  ASSERT_EQ(iter.next(), 0xabcdef);
  ASSERT_EQ(iter.val(), 0xabcdef);
  ASSERT_EQ(iter.rank(), 0);
  ASSERT_EQ(iter.next(), screaming::BitSet::END);
  ASSERT_EQ(iter.val(), screaming::BitSet::END);

  screaming::BitSet::Iterator iter2(bs);
  ASSERT_EQ(iter2.advance(0x01cdef), 0xabcdef);
  ASSERT_EQ(iter2.val(), 0xabcdef);
  ASSERT_EQ(iter2.rank(), 0);
  ASSERT_EQ(iter2.advance(0xabcfff), screaming::BitSet::END);

  // every other bit set for a dense test
  std::ostringstream buf;
  screaming::StringStreamBuilder bld(buf);
  for (int i=0; i<65536; i+= 2) {
    bld.add(i);
  }
  nbytes = bld.flush();
  result = buf.str();
  ptrToEnd = (void*)(result.c_str() + result.size());
  bs = screaming::BitSet(ptrToEnd);
  iter = screaming::BitSet::Iterator(bs);
  ASSERT_EQ(result.size(), nbytes);
  for (int i=0; i<65536; i+=2) {
    ASSERT_EQ(iter.next(), i);
    ASSERT_EQ(iter.val(), i);
    ASSERT_EQ(iter.rank(), i>>1);
  }
  ASSERT_EQ(iter.next(), screaming::BitSet::END);
  ASSERT_EQ(iter.val(), screaming::BitSet::END);

  // code good at finding easily debuggable errors when something else fails.
  {
    for (int i=0; i<10; i++) {
      Rng rng(i);
      int sz = 1;
      // int sz = 4097;
      // std::cout << "trying seed " << i << " size " << sz << std::endl;
      SStreamBuilder set(rng);
      set.addSmallBucket(sz);
      set.addSmallBucket(4097);
      set.finishBuild();
      set.verifyIteratorSkips();
    }
  }


  {
    SStreamBuilder set;
    set.addMidBucket();
    set.addMidBucket();
    set.addMidBucket();
    set.finishBuild();
    set.verifyIterator();
    ASSERT_GT(set.nAdds, 0); // make sure the random bucket logic is actually working to add docs.
  }

  {
    OutputStreamBuilder set;
    set.addMidBucket();
    set.addSmallBucket();
    set.addMidBucket();
    set.addSmallBucket();
    set.nextBucket(1000);
    set.addMidBucket();
    set.addSmallBucket();
    set.finishBuild();
    set.verifyIterator();
  }
}

// Serialized sets must keep dense-bucket words 8-aligned (BLOCK_ALIGN): the
// word scans compile with alignment assumptions, so a byte-misaligned words
// pointer is a fault, not a slow path (this was the 5M-corpus norms-merge
// segfault).  Interleave odd-cardinality sparse buckets (which force block
// padding) with dense buckets, over stream starts at every misalignment
// residue (which force the builder's leading stream pad), and verify both the
// explicit alignment of every dense block and full iterate/rank/select parity.
TEST_F(ScreamingTest, denseBucketAlignment) {
  for (int prefix = 0; prefix < 8; prefix++) {
    OutputStreamBuilder set(LuxirTest::rng, prefix);
    set.addSmallBucket(3);
    set.addMidBucket();
    set.addSmallBucket(5);
    set.addMidBucket();
    set.addSmallBucket(1);
    set.finishBuild();

    const screaming::BitSet& bs = *set.bitset;
    ASSERT_GT((int)bs.nBuckets, 0);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(bs.start)
                  & (screaming::BitSet::BLOCK_ALIGN - 1), 0u);
    int denseSeen = 0;
    for (int i = 0; i < bs.nBuckets; i++) {
      const auto& desc = bs.descriptors[i];
      if ((uint32_t)desc.size + 1 > screaming::BitSet::BUCKET_SPARSE_MAX) {
        denseSeen++;
        ASSERT_EQ(reinterpret_cast<uintptr_t>(bs.start + desc.offset)
                      & (screaming::BitSet::BLOCK_ALIGN - 1), 0u);
      }
    }
    ASSERT_GE(denseSeen, 2);
    set.verifyIteratorSkips();
  }
}

TEST_F(ScreamingTest, manyBuckets) {
  // This is to test that handling many bucket descriptors works
  SStreamBuilder set;
  set.addSmallBucket();
  set.addMidBucket();
  for (int i=0; i<32000; i++) {
    if ((i&0x0ff) == 0) {
      // skip a bucket once in a while
      set.nextBucket();
    } else {
      set.addSmallBucket(1 + rng.rint(3));
    }
  }
  set.addSmallBucket();
  set.addMidBucket();

  set.finishBuild();
  set.verifyIterator();
}

TEST_F(ScreamingTest, allBuckets) {
  // This is to test handling the maximum number of buckets
  OutputStreamBuilder set;
  for (int i=0; i<32768; i++) {
    if ((i&0x0ff) == 0) {
      // skip a bucket once in a while
      set.nextBucket();
    } else {
      set.addSmallBucket(1 + rng.rint(3));
    }
  }
  set.finishBuild();
  set.verifyIterator();
}


TEST_F(ScreamingTest, randomSets) {
  int iter=20;  // pump this up for more thorough testing
  for (int i=0; i<iter; i++) {
    int nBuckets = rng.rint(1,5);
    std::unique_ptr<BldBase> bldBase;
    if (rng.rbool()) {
      bldBase = std::make_unique<SStreamBuilder>();
    } else {
      bldBase = std::make_unique<OutputStreamBuilder>();
    }
    BldBase& set = *bldBase;

    for (int j=0; j<nBuckets; j++) {
      if (set.base < 0) break;  // base wrapped around... no more buckets

      // sometimes skip a few buckets
      if (rng.rbool()) {
        set.nextBucket(rng.rint(1000));
        if (set.base < 0) break;
      }

      set.addBucket();
    }

    // sometimes fill the last bucket
    if (rng.rbool() && set.base >= 0 && set.base < 0x7fff0000) {
      set.base = 0x7fff0000;
      set.addBucket();
    }

    set.finishBuild();
    // set.verifyIterator();
    set.verifyIteratorSkips();  // also round-trips select() against rank()
  }
}

TEST_F(ScreamingTest, advancePastLastBucketLeavesEnd) {
  SStreamBuilder set;
  set.add(7);
  set.finishBuild();
  screaming::BitSet::Iterator iter(*set.bitset);
  EXPECT_EQ(7, iter.next());
  EXPECT_EQ(screaming::BitSet::END, iter.advance(1 << 16));
  EXPECT_EQ(screaming::BitSet::END, iter.val());
}

TEST_F(ScreamingTest, select) {
  // Focused select() coverage: a sparse bucket, a dense (bitset) bucket, and a
  // gap, across multiple bucket bases.  verifyIteratorSkips() round-trips both the
  // stateless select() and the Selector against rank() for every value.
  OutputStreamBuilder set;
  set.addSmallBucket(1 + rng.rint(3));     // tiny sparse
  set.addSmallBucket();                     // near-max sparse
  set.nextBucket(3);                        // skip a few buckets (gap)
  set.addMidBucket();                       // dense bitset bucket
  set.addSmallBucket((int)(screaming::BitSet::BUCKET_SPARSE_MAX + 1 + rng.rint(3))); // just-dense
  set.finishBuild();
  ASSERT_TRUE(set.verifyIteratorSkips());
}

TEST_F(ScreamingTest, rankCursorPlacesBitsOnMembers) {
  // Sparse and dense buckets, with a gap, crossed in groups of any size.
  OutputStreamBuilder set;
  set.addSmallBucket(1 + rng.rint(3));
  set.addMidBucket();
  set.nextBucket(3);
  set.addSmallBucket();
  set.addMidBucket();
  set.finishBuild();
  const auto& bits = *set.bitset;
  std::vector<int32_t> members;
  screaming::BitSet::Iterator iter(bits);
  while (iter.next() != screaming::BitSet::END) members.push_back(iter.val());

  screaming::BitSet::RankCursor cursor(bits);  // seeks go backward too
  for (int i = 0; i < 200; i++) {
    size_t rank = (size_t)rng.rint((int)members.size());
    size_t last = std::min(members.size() - 1, rank + (size_t)rng.rint(6000));
    int32_t max = members[last] + rng.rint(2);
    std::vector<int32_t> expected, got;
    cursor.seek(members[rank]);
    bool room = members[rank] < max;
    while (room && rank < members.size()) {
      uint32_t n = (uint32_t)std::min<size_t>(1 + (size_t)rng.rint(64), members.size() - rank);
      int kind = rng.rint(4);
      uint64_t group = kind == 0 ? ~0ULL : kind == 1 ? 0 : (uint64_t)rng.rlong();
      if (kind == 1) n = (uint32_t)std::min<size_t>((size_t)n * 100, members.size() - rank);
      bool fits = members[rank + n - 1] < max;
      for (uint32_t j = 0; j < n; j++, rank++) {
        if (members[rank] < max && kind != 1 && (group >> j & 1) != 0) expected.push_back(members[rank]);
      }
      auto collect = [&](int32_t start, uint64_t found) {
        ASSERT_EQ(0, start % 64);
        for (; found != 0; found &= found - 1) got.push_back(start + std::countr_zero(found));
      };
      room = group == 0 ? cursor.skip(n, max) : cursor.place(group, n, max, collect);
      ASSERT_TRUE(room || !fits);
      if (!fits) break;
    }
    ASSERT_EQ(expected, got);
  }
}

TEST_F(ScreamingTest, selectSingleValue) {
  // Boundary: a one-element set.
  std::ostringstream ss;
  screaming::StringStreamBuilder builder(ss);
  builder.add(0xabcdef);
  builder.flush();
  std::string result = ss.str();
  screaming::BitSet bs((void*)(result.c_str() + result.size()));
  ASSERT_EQ(bs.cardinality(), 1);
  ASSERT_EQ(bs.select(0), 0xabcdef);
}

TEST_F(ScreamingTest, openBitSetFlipStopsAtWordCount) {
  using Bits = screaming::OpenBitSet<128, uint64_t, int32_t>;
  uint64_t words[2] = {0, 5};
  Bits bits(words);
  bits.flip(0);
  EXPECT_EQ(words[0], 0ULL);
  EXPECT_EQ(words[1], 5ULL);
  bits.flip(1);
  EXPECT_EQ(words[0], ~0ULL);
  EXPECT_EQ(words[1], 5ULL);
  bits.flip();
  EXPECT_EQ(words[0], 0ULL);
  EXPECT_EQ(words[1], ~5ULL);
}

TEST_F(ScreamingTest, fixedBitSetFlip) {
  constexpr uint64_t guard = 0x123456789abcdef0ULL;
  uint64_t words[3] = {0, 0, guard};
  screaming::FixedBitSet bits(words, 100);
  uint64_t used = (1ULL << 36) - 1;
  bits.flip(0);
  EXPECT_EQ(words[0], 0ULL);
  EXPECT_EQ(words[1], 0ULL);
  bits.flip(1);
  EXPECT_EQ(words[0], ~0ULL);
  EXPECT_EQ(words[1], 0ULL);
  bits.flip();
  EXPECT_EQ(words[0], 0ULL);
  EXPECT_EQ(words[1], used);
  bits.flip(2);
  EXPECT_EQ(words[0], ~0ULL);
  EXPECT_EQ(words[1], 0ULL);
  bits.flip();
  EXPECT_EQ(bits.card(), 36);
  EXPECT_EQ(words[2], guard);

  uint64_t full = 5;
  screaming::FixedBitSet(&full, 64).flip();
  EXPECT_EQ(full, ~5ULL);
  screaming::FixedBitSet(nullptr, 0).flip();
}

TEST_F(ScreamingTest, ramFixedBitSet) {
  // Test with all bits initially false
  {
    screaming::RAMFixedBitSet bitset(129);
    EXPECT_EQ(bitset.size(), 129);
    
    // Check all bits are initially false
    for (int i = 0; i < 129; i++) {
      EXPECT_FALSE(bitset.get(i));
    }
    
    // Set some bits
    bitset.set(0);
    bitset.set(7);
    bitset.set(64);
    bitset.set(127);
    
    // Check set bits
    EXPECT_TRUE(bitset.get(0));
    EXPECT_TRUE(bitset.get(7));
    EXPECT_TRUE(bitset.get(64));
    EXPECT_TRUE(bitset.get(127));
    
    // Check unset bits
    EXPECT_FALSE(bitset.get(1));
    EXPECT_FALSE(bitset.get(63));
    EXPECT_FALSE(bitset.get(65));
    
    // Test nextSetBit
    EXPECT_EQ(bitset.nextSetBit(0), 0);
    EXPECT_EQ(bitset.nextSetBit(1), 7);
    EXPECT_EQ(bitset.nextSetBit(7), 7);
    EXPECT_EQ(bitset.nextSetBit(8), 64);
    EXPECT_EQ(bitset.nextSetBit(64), 64);
    EXPECT_EQ(bitset.nextSetBit(65), 127);
    EXPECT_EQ(bitset.nextSetBit(128), screaming::FixedBitSet::MAX_INDEX);
  }
  
  // Test with all bits initially true
  {
    screaming::RAMFixedBitSet bitset(100, true);
    EXPECT_EQ(bitset.size(), 100);
    
    // Check all bits are initially true
    for (int i = 0; i < 100; i++) {
      EXPECT_TRUE(bitset.get(i));
    }

    // Check that high bits in the last word are not set
    // 100 bits = 1 full word (64 bits) + 36 bits in the second word
    // The remaining 28 bits in the second word should not be set
    auto* words = bitset.ownedWords.get();
    int numWords = screaming::FixedBitSet::sizeInWords(100);
    EXPECT_EQ(numWords, 2);
    
    // First word should have all bits set
    EXPECT_EQ(words[0], ~uint64_t(0));
    
    // Second word should only have the lower 36 bits set
    // Create a mask with 36 bits set
    uint64_t expectedMask = (uint64_t(1) << 36) - 1;
    EXPECT_EQ(words[1], expectedMask);

    // All bits are set, so no clear bits
    EXPECT_EQ(bitset.nextClearBit(0), screaming::FixedBitSet::MAX_INDEX);
    EXPECT_EQ(bitset.nextClearBit(50), screaming::FixedBitSet::MAX_INDEX);
    EXPECT_EQ(bitset.nextClearBit(99), screaming::FixedBitSet::MAX_INDEX);
    
    // Clear a bit and test
    bitset.clear(50);
    EXPECT_EQ(bitset.get(50), false);
    bitset.clear(50); // test clearing again
    EXPECT_EQ(bitset.get(50), false);
    EXPECT_EQ(bitset.nextClearBit(0), 50);
    EXPECT_EQ(bitset.nextClearBit(50), 50);
    EXPECT_EQ(bitset.nextClearBit(51), screaming::FixedBitSet::MAX_INDEX);
    
    // Clear another bit
    bitset.clear(99);
    EXPECT_EQ(bitset.nextClearBit(51), 99);
    EXPECT_EQ(bitset.nextClearBit(99), 99);
  }
}

TEST_F(ScreamingTest, ramFixedBitSetRandom) {
  // pump this up after changes to the bitset code
  // there aren't many edge cases compared to screaming bitset though.
  const int numIterations = 10;
  
  for (int iter = 0; iter < numIterations; iter++) {
    // Random bitset size between 1 and 1000
    int32_t nbits = 1 + rng.rint(64 * 4);  // use up to 4 words should be enough for all edge cases
    bool initialVal = rng.rbool();
    
    screaming::RAMFixedBitSet bitset(nbits, initialVal);
    std::vector<bool> reference(nbits, initialVal);
    
    // Perform random operations
    int numOps = 50 + rng.rint(100);
    for (int op = 0; op < numOps; op++) {
      int32_t index = rng.rint(nbits);
      
      if (rng.rbool()) {
        // Set operation
        bitset.set(index);
        reference[index] = true;
      } else {
        // Clear operation
        bitset.clear(index);
        reference[index] = false;
      }
      
      // Verify the bit was set/cleared correctly
      EXPECT_EQ(bitset.get(index), reference[index]);
    }
    
    // Verify all bits match reference
    for (int32_t i = 0; i < nbits; i++) {
      EXPECT_EQ(bitset.get(i), reference[i]);
    }
    
    // Test nextSetBit against reference
    for (int32_t startIdx = 0; startIdx < nbits; startIdx += rng.rint(1, 20)) {
      int32_t expected = screaming::FixedBitSet::MAX_INDEX;
      for (int32_t j = startIdx; j < nbits; j++) {
        if (reference[j]) {
          expected = j;
          break;
        }
      }
      EXPECT_EQ(bitset.nextSetBit(startIdx), expected);
    }
    
    // Test nextClearBit against reference
    for (int32_t startIdx = 0; startIdx < nbits; startIdx += rng.rint(1, 20)) {
      int32_t expected = screaming::FixedBitSet::MAX_INDEX;
      for (int32_t j = startIdx; j < nbits; j++) {
        if (!reference[j]) {
          expected = j;
          break;
        }
      }
      EXPECT_EQ(bitset.nextClearBit(startIdx), expected);
    }
  }
}

// A size that is a multiple of 64 has no word to read at index == size().
TEST_F(ScreamingTest, nextClearBitAtSize) {
  screaming::FixedBitSet empty(nullptr, 0);
  EXPECT_EQ(empty.nextClearBit(0), screaming::FixedBitSet::MAX_INDEX);
}

// visitZeroes/visitOnes word-walkers: edge bits 0 and 63, all-zero and
// all-one words, and exact complementarity over a multi-word array.
TEST_F(ScreamingTest, visitZeroesAndOnes) {
  std::vector<uint64_t> words(4, ~0ULL);
  words[0] &= ~((1ULL << 0) | (1ULL << 3) | (1ULL << 5) | (1ULL << 63));
  words[1] = 0;
  words[3] = rng.rlong();
  int32_t nbits = (int32_t)(words.size() * 64);
  std::vector<bool> reference(nbits);
  for (int32_t b = 0; b < nbits; b++) {
    reference[b] = (words[b >> 6] >> (b & 63)) & 1;
  }

  std::vector<int32_t> got;
  screaming::FixedBitSet::visitZeroes(words.data(), (int32_t)words.size(),
                                      [&](int32_t b) { got.push_back(b); });
  std::vector<int32_t> expected;
  for (int32_t b = 0; b < nbits; b++) {
    if (!reference[b]) expected.push_back(b);
  }
  EXPECT_EQ(got, expected);

  got.clear();
  expected.clear();
  screaming::FixedBitSet::visitOnes(words.data(), (int32_t)words.size(),
                                    [&](int32_t b) { got.push_back(b); });
  for (int32_t b = 0; b < nbits; b++) {
    if (reference[b]) expected.push_back(b);
  }
  EXPECT_EQ(got, expected);
}
