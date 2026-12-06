// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <gtest/gtest.h>
#include <algorithm>
#include <iterator>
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
    std::vector<int32_t> added;  // every value, in order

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
      added.push_back(val);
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
        } else if (r < 75) {
          // random bucket
          addMidBucket();
        } else if (r < 90) {
          addRunBucket(1 + rng.rint(3000));
        } else {
          addFullBucket(rng.rint(3));
        }
      }
    }

    // nRuns runs of random length at random spots, one per equal slice of the bucket.
    void addRunBucket(int nRuns) {
      if (base < 0) return;
      int64_t slice = 65536 / nRuns;
      for (int64_t r = 0; r < nRuns; r++) {
        int64_t first = base + r * slice + rng.rint(slice / 2 + 1);
        int64_t len = 1 + rng.rint(slice / 2 + 1);
        for (int64_t v = first; v < first + len && v <= bucketMax(); v++) add((int)v);
      }
      nextBucket();
    }

    // The whole bucket, minus a few random holes.
    void addFullBucket(int holes = 0) {
      if (base < 0) return;
      std::vector<int> skip;
      for (int i = 0; i < holes; i++) skip.push_back(base + rng.rint(65536));
      for (int64_t v = base; v <= bucketMax(); v++) {
        if (std::find(skip.begin(), skip.end(), (int)v) == skip.end()) add((int)v);
      }
      nextBucket();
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
  BitmapLocator locator(view.size(), maxDoc, cardinality, cardinality, {});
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
  BitmapLocator locator(bytes.size(), 65536 + 4112, 4099, 4099, {});
  std::array docs = {1, 65536 + 512};
  for (auto [offset, value] : {std::pair(bytes.size() - 2, 3), std::pair(directory + 4, 8),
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
      locator.visitBuckets(locator.tail().in(view), docs.size(), doc, [&](auto bucket, size_t first, size_t end) {
        locator.visitContainer(bucket, bucket.extent.in(view), first, end, order, doc, [](auto, auto) {});
      });
    };
    EXPECT_THROW(read(), SegmentCorruptError);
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
  BitmapLocator locator(bytes.size(), maxDoc, count, count, {});
  auto rank = [&](ReadView view) {
    BitmapLocator::RankOrder order;
    int actual = -1;
    auto doc = [](size_t) { return 2; };
    locator.visitBuckets(locator.tail().in(view), 1, doc, [&](auto bucket, size_t first, size_t end) {
      locator.visitIds(bucket, bucket.ids().in(view), first, end, order, doc,
                       [&](size_t, uint32_t rank) { actual = (int)rank; });
    });
    return actual;
  };
  EXPECT_EQ(1, rank(bytes));
  for (auto [position, value] : {std::pair(32, 62), {64, 125}, {count - 1, maxDoc}}) {
    SCOPED_TRACE(position);
    auto damaged = bytes;
    auto id = (uint16_t)value;
    std::memcpy(damaged.data() + position * sizeof(id), &id, sizeof(id));
    EXPECT_THROW(rank(damaged), SegmentCorruptError);
  }
}

TEST_F(ScreamingTest, DenseLastWordChecksDomainAndCardinality) {
  constexpr int count = 4097;
  std::ostringstream out;
  screaming::StringStreamBuilder builder(out);
  for (int i = 0; i < count; ++i) builder.add(i);
  builder.flush();
  auto bytes = out.str();
  BitmapLocator locator(bytes.size(), 4112, count, count, {});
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
  BitmapLocator locator(bytes.size(), screaming::BitSet::BUCKET_SIZE, count, count, {});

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
      if (bs.bucketKind(i) == screaming::BitSet::DENSE) {
        denseSeen++;
        ASSERT_EQ(reinterpret_cast<uintptr_t>(bs.container(bs.descriptors[i]))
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

// Each bucket gets the smallest container: array, bitmap, runs, or nothing
// for a full bucket. Ties keep the array/bitmap, and a bitmap with more than
// RUN_MAX runs stays a bitmap.
TEST_F(ScreamingTest, containerKinds) {
  using BS = screaming::BitSet;
  auto addRange = [](BldBase& set, int first, int len) {
    for (int v = first; v < first + len; v++) set.add(v);
  };
  SStreamBuilder set;
  std::vector<BS::Kind> expected;
  auto bucket = [&](BS::Kind kind, auto fill) {
    fill();
    set.nextBucket();
    expected.push_back(kind);
  };
  bucket(BS::SPARSE, [&] { for (int i = 0; i < 100; i++) set.add(set.base + i * 7); });
  bucket(BS::SPARSE, [&] { addRange(set, set.base, 4); });                // run 8 bytes == array 8
  bucket(BS::RUN, [&] { addRange(set, set.base + 9, 5); });               // run 8 < array 16
  bucket(BS::SPARSE, [&] { addRange(set, set.base, 2); addRange(set, set.base + 9, 2); }); // 16 vs 8
  bucket(BS::RUN, [&] { addRange(set, set.base + 100, 3000); addRange(set, set.base + 5000, 1000); });
  bucket(BS::DENSE, [&] { for (int i = 0; i < 65536; i += 2) set.add(set.base + i); });
  bucket(BS::RUN, [&] { for (int i = 0; i < (int)BS::RUN_MAX; i++) addRange(set, set.base + i * 31, 5); });
  bucket(BS::DENSE, [&] { for (int i = 0; i <= (int)BS::RUN_MAX; i++) addRange(set, set.base + i * 31, 5); });
  // an array-sized bucket is not capped at RUN_MAX runs
  bucket(BS::RUN, [&] { for (int i = 0; i < 1300; i++) addRange(set, set.base + i * 31, 3); });
  bucket(BS::ALL_ONES, [&] { addRange(set, set.base, 65536); });
  bucket(BS::RUN, [&] { addRange(set, set.base, 65535); });               // full but the last value
  bucket(BS::RUN, [&] { addRange(set, set.base + 1, 65535); });           // full but the first value
  bucket(BS::RUN, [&] { addRange(set, set.base, 300); addRange(set, set.base + 301, 65235); });
  bucket(BS::ALL_ONES, [&] { addRange(set, set.base, 65536); });          // last bucket has no payload
  set.finishBuild();

  ASSERT_EQ((int)set.bitset->nBuckets, (int)expected.size());
  for (int i = 0; i < (int)expected.size(); i++) {
    EXPECT_EQ(expected[i], set.bitset->bucketKind(i)) << "bucket " << i;
  }
  ASSERT_TRUE(set.verifyIteratorSkips());

  // Values of a run bucket and their neighbors, via advance from a fresh iterator.
  for (int32_t target : {(4 << 16) + 99, (4 << 16) + 100, (4 << 16) + 3100, (4 << 16) + 4999,
                         (4 << 16) + 5999, (4 << 16) + 6000, (12 << 16) + 300}) {
    BS::Iterator it(*set.bitset);
    auto lb = std::lower_bound(set.added.begin(), set.added.end(), target);
    ASSERT_EQ(*lb, it.advance(target));
    EXPECT_EQ((int32_t)(lb - set.added.begin()), it.rank());
  }
}

namespace {

using BS = screaming::BitSet;

// Sorted values of one bucket at base whose container is `kind`.
std::vector<int32_t> bucketOfKind(BS::Kind kind, int32_t base, Rng& rng) {
  std::vector<int32_t> values;
  switch (kind) {
    case BS::SPARSE:
      // isolated values: runs would cost twice the array
      for (int32_t v = rng.rint(3); v < 65536; v += 2 + rng.rint(300)) values.push_back(base + v);
      break;
    case BS::DENSE:
      // about half the bits, so thousands of runs
      for (int32_t v = 0; v < 65536; v++) {
        if (rng.rbool()) values.push_back(base + v);
      }
      break;
    case BS::RUN: {
      // a few long runs, one touching each end of the bucket some of the time
      int32_t v = rng.rbool() ? 0 : rng.rint(500);
      while (v < 65536) {
        int32_t len = 1 + rng.rint(5000);
        for (int32_t i = v; i < std::min(v + len, 65536); i++) values.push_back(base + i);
        v += len + 1 + rng.rint(5000);
      }
      if (rng.rbool() && values.back() != base + 65535) {
        for (int32_t i = 65000; i < 65536; i++) {
          if (i > values.back() - base) values.push_back(base + i);
        }
      }
      if (values.size() == 65536) values.pop_back();
      break;
    }
    case BS::ALL_ONES:
      for (int32_t v = 0; v < 65536; v++) values.push_back(base + v);
      break;
  }
  return values;
}

struct KindSet {
  std::string bytes;
  BS set;
  std::vector<int32_t> values;
  std::vector<bool> member;  // reference, over [0, maxDoc)

  KindSet(const std::vector<BS::Kind>& kinds, int32_t maxDoc, Rng& rng) : member((size_t)maxDoc) {
    std::ostringstream out;
    screaming::StringStreamBuilder builder(out);
    for (size_t b = 0; b < kinds.size(); b++) {
      for (int32_t v : bucketOfKind(kinds[b], (int32_t)b << 16, rng)) {
        builder.add(v);
        values.push_back(v);
        member[(size_t)v] = true;
      }
    }
    builder.flush();
    bytes = out.str();
    EXPECT_TRUE(set.set(std::span<const char>(bytes)));
    EXPECT_TRUE(BS::validSize(0, bytes.size(), (uint32_t)values.size(), (uint32_t)maxDoc));
    for (size_t b = 0; b < kinds.size(); b++) EXPECT_EQ(kinds[b], set.bucketKind((int32_t)b)) << b;
  }
};

} // namespace

// Every operation on every pair of container kinds (array, bitmap, runs,
// full), against a std::vector<bool> reference: two sets whose bucket i holds
// kinds (X, Y) for each pair.
TEST_F(ScreamingTest, operationsAcrossContainerKinds) {
  const std::vector<BS::Kind> all = {BS::SPARSE, BS::DENSE, BS::RUN, BS::ALL_ONES};
  std::vector<BS::Kind> kindsA, kindsB;
  for (BS::Kind a : all) {
    for (BS::Kind b : all) {
      kindsA.push_back(a);
      kindsB.push_back(b);
    }
  }
  int32_t maxDoc = (int32_t)kindsA.size() << 16;
  Rng rng(17);
  KindSet a(kindsA, maxDoc, rng), b(kindsB, maxDoc, rng);

  // b as a FixedBitSet, filled through orWindow over odd-sized windows
  screaming::RAMFixedBitSet bBits(maxDoc);
  for (int32_t from = 0; from < maxDoc;) {
    int32_t to = std::min(maxDoc, from + 1 + rng.rint(20000));
    std::vector<uint64_t> window((size_t)(to - from + 63) / 64);
    b.set.orWindow(window, from, to);
    for (int32_t doc = from; doc < to; doc++) {
      bool bit = (window[(size_t)(doc - from) >> 6] >> ((doc - from) & 63)) & 1;
      ASSERT_EQ((bool)b.member[(size_t)doc], bit) << doc;
      if (bit) bBits.set(doc);
    }
    from = to;
  }

  // Iterator::fillWindow over consecutive and gapped windows
  for (KindSet* s : {&a, &b}) {
    BS::Iterator it(s->set);
    for (int32_t from = 0; from < maxDoc;) {
      int32_t to = std::min(maxDoc, from + 1 + (int32_t)rng.rint(20000));
      std::vector<uint64_t> window((size_t)(to - from + 63) / 64);
      it.fillWindow(window, from, to);
      for (int32_t doc = from; doc < to; doc++) {
        bool bit = (window[(size_t)(doc - from) >> 6] >> ((doc - from) & 63)) & 1;
        ASSERT_EQ((bool)s->member[(size_t)doc], bit) << doc;
      }
      auto next = std::lower_bound(s->values.begin(), s->values.end(), to);
      ASSERT_EQ(next == s->values.end() ? BS::END : *next, it.val()) << to;
      if (it.val() != BS::END) {
        ASSERT_EQ((int32_t)(next - s->values.begin()), it.rank());
      }
      from = to + (rng.rbool() ? 0 : (int32_t)rng.rint(3000));
    }
  }

  // iteration, rank, select and rangeEnd
  for (KindSet* s : {&a, &b}) {
    BS::Iterator it(s->set);
    for (size_t i = 0; i < s->values.size(); i++) {
      ASSERT_EQ(s->values[i], it.next());
      ASSERT_EQ((int32_t)i, it.rank());
      ASSERT_EQ(s->values[i], s->set.select((int32_t)i));
      int32_t end = it.rangeEnd();
      ASSERT_GT(end, s->values[i]);
      ASSERT_LE(end - s->values[i], (int32_t)(s->values.size() - i));
      ASSERT_EQ(s->values[i + (size_t)(end - s->values[i]) - 1], end - 1);
    }
    ASSERT_EQ(BS::END, it.next());
    ASSERT_EQ((int32_t)s->values.size(), s->set.cardinality());
  }

  // advance to random targets, from a fresh and a walking iterator
  for (KindSet* s : {&a, &b}) {
    BS::Iterator walk(s->set);
    int32_t target = 0;
    while (true) {
      target += 1 + rng.rint(rng.rbool() ? 40 : 9000);
      if (target >= maxDoc) break;
      auto lb = std::lower_bound(s->values.begin(), s->values.end(), target);
      int32_t expected = lb == s->values.end() ? BS::END : *lb;
      BS::Iterator fresh(s->set);
      ASSERT_EQ(expected, fresh.advance(target)) << target;
      if (walk.val() < target) {
        ASSERT_EQ(expected, walk.advance(target)) << target;
      }
      if (expected == BS::END) break;
      ASSERT_EQ((int32_t)(lb - s->values.begin()), fresh.rank());
      ASSERT_EQ((int32_t)(lb - s->values.begin()), walk.rank());
      target = walk.val();
    }
  }

  // forEachRange: whole set and random windows, maximal ranges
  for (KindSet* s : {&a, &b}) {
    for (int trial = 0; trial < 40; trial++) {
      int32_t min = trial == 0 ? 0 : rng.rint(maxDoc);
      int32_t max = trial == 0 ? maxDoc : min + rng.rint(maxDoc - min + 1);
      std::vector<bool> got((size_t)maxDoc);
      int32_t lastEnd = -1;
      s->set.forEachRange(min, max, [&](int32_t begin, int32_t end) {
        ASSERT_LT(lastEnd, begin);  // maximal: never touching the previous range
        ASSERT_LT(begin, end);
        ASSERT_LE(min, begin);
        ASSERT_LE(end, max);
        for (int32_t d = begin; d < end; d++) got[(size_t)d] = true;
        lastEnd = end;
      });
      for (int32_t d = min; d < max; d++) ASSERT_EQ((bool)s->member[(size_t)d], (bool)got[(size_t)d]) << d;
    }
  }

  // intersections: leapfrog, union, and intersectionCardinality, whole and truncated
  std::vector<int32_t> expected;
  std::set_intersection(a.values.begin(), a.values.end(), b.values.begin(), b.values.end(),
                        std::back_inserter(expected));
  std::vector<int32_t> got;
  BS::Iterator ia(a.set), ib(b.set);
  int32_t x = ia.next(), y = ib.next();
  while (x != BS::END && y != BS::END) {
    if (x < y) {
      x = ia.advance(y);
    } else if (y < x) {
      y = ib.advance(x);
    } else {
      got.push_back(x);
      x = ia.next();
      y = ib.next();
    }
  }
  EXPECT_EQ(expected, got);
  EXPECT_EQ((int32_t)expected.size(), a.set.intersectionCardinality(bBits));
  for (int32_t size : {1, 65536, 65537, 5 * 65536 + 77, maxDoc - 1}) {
    screaming::RAMFixedBitSet prefix(size);
    for (int32_t doc = 0; doc < size; doc++) {
      if (bBits.get(doc)) prefix.set(doc);
    }
    int32_t count = (int32_t)(std::lower_bound(expected.begin(), expected.end(), size) - expected.begin());
    EXPECT_EQ(count, a.set.intersectionCardinality(prefix)) << size;
  }

  std::vector<int32_t> expectedUnion;
  std::set_union(a.values.begin(), a.values.end(), b.values.begin(), b.values.end(),
                 std::back_inserter(expectedUnion));
  got.clear();
  BS::Iterator ua(a.set), ub(b.set);
  x = ua.next();
  y = ub.next();
  while (x != BS::END || y != BS::END) {
    int32_t v = std::min(x, y);
    got.push_back(v);
    if (x == v) x = ua.next();
    if (y == v) y = ub.next();
  }
  EXPECT_EQ(expectedUnion, got);
}

// A run container's count trailer is validated when the set is opened.
TEST_F(ScreamingTest, runTrailerValidation) {
  SStreamBuilder set;
  for (int v = 10; v < 5000; v++) set.add(v);
  set.finishBuild();
  ASSERT_EQ(BS::RUN, set.bitset->bucketKind(0));
  std::string bytes = set.resultStr;
  BS bits;
  EXPECT_TRUE(bits.set(std::span<const char>(bytes)));
  size_t trailer = bytes.size() - sizeof(uint16_t) - sizeof(BS::BucketDescriptor) - sizeof(uint16_t);
  for (uint16_t nRuns : {0, 2, 9}) {
    std::string bad = bytes;
    memcpy(&bad[trailer], &nRuns, sizeof(nRuns));
    EXPECT_FALSE(bits.set(std::span<const char>(bad))) << nRuns;
  }
  // full buckets carry no payload
  SStreamBuilder full;
  for (int v = 0; v < 2 * 65536; v++) full.add(v);
  full.finishBuild();
  EXPECT_EQ(2 + 2 * sizeof(BS::BucketDescriptor), full.resultStr.size());
  EXPECT_TRUE(BS::validSize(0, full.resultStr.size(), 2 * 65536, 3 * 65536));
  EXPECT_TRUE(bits.set(std::span<const char>(full.resultStr)));
  EXPECT_TRUE(full.verifyIteratorSkips());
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
