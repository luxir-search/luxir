// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <iterator>
#include <ranges>

#include "test/LuxirTest.h"
#include "test/TestUtils.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/DocsGroupEntries.h"
#include "luxir/reader/SegmentCore.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr int32_t GROUP_DOCS = 4096;
constexpr int32_t BLOCK_DOCS = 128;
using Range = DocsGroupEntries::Range;

auto firstBlockGaps(int32_t gap, int32_t largeGap = 0, int32_t exceptions = 0) {
  std::array<int32_t, BLOCK_DOCS> gaps;
  gaps.fill(gap);
  std::fill_n(gaps.begin() + 1, exceptions, largeGap);
  return gaps;
}

class DocsGroupEntriesTest : public LuxirTest {
protected:
  RAMDir dir;
  MemPool pool;
  std::unique_ptr<SegmentCore> core;
  TermsEnum::PostingsFacts facts;
  std::vector<int32_t> ids;
  std::vector<Range> bodies;
  std::vector<size_t> blocks;
  std::vector<Range> blockHeaders; // L0 length prefix through the payload start.
  ReadView bytes;
  int32_t maxDoc;
  size_t rowsStart;

  void write(int32_t count, FieldType::flag_type flags, std::span<const int32_t> firstGaps = {},
             int32_t firstDoc = 0, int32_t trailing = 1023) {
    core.reset();
    dir = RAMDir();
    ids.clear();
    bodies.clear();
    blocks.clear();
    blockHeaders.clear();
    int32_t doc = firstDoc;
    for (int32_t i = 0; i < count; ++i) {
      int32_t step = std::array{1, 2, 12}[(i / BLOCK_DOCS) % 3];
      if ((size_t) i < firstGaps.size()) step = firstGaps[i];
      if (i != 0) doc += step;
      if (i != 0 && i % GROUP_DOCS == 0) doc += 173;
      if (i % (3 * BLOCK_DOCS) == 3 * BLOCK_DOCS - 1) doc += 1031;
      ids.push_back(doc);
    }
    maxDoc = ids.back() + 1 + trailing;
    PostingsWriter postings(dir, 0, 1, maxDoc);
    std::vector<uint8_t> norms(maxDoc, 1);
    {
      TextWriter writer(postings);
      auto& field = postings.addField(SpaceOrdinal::ROOT, "f");
      field.header.type = FieldType::TEXT;
      field.header.flags = flags;
      writer.startField(field.space, field);
      writer.setNorms(TextNormsView(norms, nullptr));
      TermRef term(pool, "term");
      writer.startTerm(term);
      for (int32_t id : ids) {
        int32_t tf = id == ids.back() ? 257 : 1 + id % 3;
        if (FieldType::hasPositions(flags)) {
          writer.startDoc(id);
          for (int32_t j = 0; j < tf; ++j) writer.addPositionDelta(1);
          writer.endDoc(id, tf);
        } else {
          writer.addDoc(id, tf);
        }
      }
      writer.endTerm(term);
      field.setPostings(writer.endField());
      writeTextFieldPresence(postings, field, ids, norms);
    }
    writeUnversionedRuns(postings);
    postings.finish();
    core = std::make_unique<SegmentCore>(dir, 0, 1);
    auto& reader = core->rootReader();
    TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
    ASSERT_TRUE(terms.seek("term"));
    terms.postingsFacts(facts);
    if (count == 1) {
      bytes = {};
    } else {
      auto state = terms.postingsState();
      bytes = {state.docIS.ptr(state.docsStart), (size_t) facts.docs.bytes};
    }

    int32_t groups = count < BLOCK_DOCS ? 0 : (count + GROUP_DOCS - 1) / GROUP_DOCS;
    size_t width = FieldType::hasPositions(flags) ? 19 : FieldType::hasFreqs(flags) ? 13 : 9;
    rowsStart = bytes.size() - groups * width;
    if (groups == 0) {
      bodies.push_back({0, bytes.size()});
      return;
    }
    // Walk the writer's prefixes and L0 lengths without reading a fixed row.
    auto read15 = [](InputStream& in) {
      uint64_t low = (uint8_t) in.readByte();
      low |= (uint64_t) (uint8_t) in.readByte() << 8;
      return (low & 0x8000) ? (low & 0x7fff) | (in.readVlong() << 15) : low;
    };
    size_t bodyEnd = bytes.size() - terms.groupMetadataBytes();
    InputStream input(bytes.data(), bytes.data() + bodyEnd);
    for (int32_t g = 0; g < groups; ++g) {
      uint64_t start = input.offset();
      input.skip((uint8_t) input.readByte() * 8);
      int32_t groupDocs = std::min(GROUP_DOCS, count - g * GROUP_DOCS);
      for (int32_t i = 0; i < groupDocs; i += BLOCK_DOCS) {
        uint64_t headerStart = input.offset();
        auto headerLength = input.readVint();
        auto payload = input.offset() + headerLength;
        read15(input);
        auto length = read15(input);
        blocks.push_back(payload);
        blockHeaders.push_back({headerStart, (uint64_t) payload - headerStart});
        input.seek(payload + length);
      }
      bodies.push_back({start, (uint64_t) input.offset() - start});
    }
    ASSERT_EQ(0, input.left());
  }

  // Exactly the logical bytes plus declared readable slack with unrelated contents.
  static std::vector<char> copy(ReadView view) {
    std::vector<char> data(view.size() + kReadViewSlack, (char) 0xd7);
    std::copy(view.begin(), view.end(), data.begin());
    return data;
  }

  DocsGroupEntries entries() const {
    auto suffix = bytes.subspan(rowsStart);
    auto detached = copy(suffix);
    auto range = DocsGroupEntries::entryRange(facts, maxDoc);
    EXPECT_EQ(range.has_value(), !suffix.empty());
    if (range) {
      EXPECT_EQ(rowsStart, range->offset);
      EXPECT_EQ(suffix.size(), range->length);
    }
    return DocsGroupEntries(facts, maxDoc, ReadView(detached).first(suffix.size()));
  }

  void check(std::span<const int32_t> targets, std::initializer_list<int32_t> groups, size_t cut = 0) {
    std::vector<int32_t> expected;
    std::set_intersection(ids.begin(), ids.end(), targets.begin(), targets.end(), std::back_inserter(expected));
    std::vector<int32_t> seen, matches;
    std::vector<DocsGroupEntries::Landing> landings;
    {
      auto table = entries();
      int32_t from = 0;
      for (auto tile : {targets.first(cut), targets.subspan(cut)}) {
        while (auto landing = table.next(tile, from)) {
          seen.push_back(from);
          ASSERT_LT((size_t) from, bodies.size());
          auto range = landing->group.bodyRange();
          ASSERT_EQ(bodies[from].offset, range.offset);
          ASSERT_EQ(bodies[from].length, range.length);
          landings.push_back(*landing);
        }
        EXPECT_TRUE(tile.empty());
      }
    }
    for (const auto& landing : landings | std::views::reverse) {
      auto range = landing.group.bodyRange();
      auto borrowed = copy(bytes.subspan(range.offset, range.length));
      std::vector<int32_t> result(landing.targets.size());
      size_t found = landing.group.visit(ReadView(borrowed).first(range.length), landing.targets, result);
      ASSERT_LE(found, result.size());
      // Prepend each landing to restore the original tile and group order.
      std::reverse(result.begin(), result.begin() + found);
      matches.insert(matches.end(), result.begin(), result.begin() + found);
    }
    std::ranges::reverse(matches);
    EXPECT_EQ(std::vector<int32_t>(groups), seen);
    EXPECT_EQ(expected, matches);

    auto& reader = core->rootReader();
    TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
    ASSERT_TRUE(terms.seek("term"));
    DocsOnlyEnum direct(terms);
    std::vector<int32_t> directMatches;
    for (int32_t target : targets) {
      int32_t doc = direct.docId();
      if (doc < target) doc = direct.advance(target);
      if (doc == target && (directMatches.empty() || directMatches.back() != doc)) directMatches.push_back(doc);
    }
    EXPECT_EQ(expected, directMatches);
  }
};

TEST_F(DocsGroupEntriesTest, DetachedRowsSelectOnlyWriterBodyRanges) {
  for (auto flags : {FieldType::INDEX_DOCS, FieldType::INDEX_DOCS_FREQS, FieldType::INDEX_DOCS_FREQS_POSITIONS}) {
    SCOPED_TRACE(flags);
    ASSERT_NO_FATAL_FAILURE(write(3 * GROUP_DOCS + BLOCK_DOCS + 1, flags));
    EXPECT_EQ(0, (int8_t) bytes[blocks[0]]);
    EXPECT_LT((int8_t) bytes[blocks[1]], 0);
    EXPECT_EQ(1, (int8_t) bytes[blocks[2]]);
    EXPECT_NE(0, (uint8_t) bytes[blocks[2] + 2]); // The packed block has an exception.
    int32_t gap = ids[GROUP_DOCS - 1] + 1;
    int32_t targets[] = {0, ids[127], ids[128], ids[128], ids[128] + 1, ids[383],
                         gap, ids[GROUP_DOCS], ids.back() - 1, ids.back(), maxDoc};
    check(targets, {0, 0, 1, 3}, 2);
    int32_t misses[] = {ids[128] + 1, gap, maxDoc};
    check(misses, {0, 1});
    check(std::span(misses).last(1), {});
  }
}

TEST_F(DocsGroupEntriesTest, OneFullBlockAndTailOnlyFinalGroup) {
  for (int32_t count : {BLOCK_DOCS, GROUP_DOCS + 1}) {
    ASSERT_NO_FATAL_FAILURE(write(count, FieldType::INDEX_DOCS_FREQS_POSITIONS));
    int32_t targets[] = {ids.back(), ids.back() + 1};
    check(targets, {count / GROUP_DOCS});
  }
}

TEST_F(DocsGroupEntriesTest, HeaderlessAndPulsedTerms) {
  for (int32_t count : {1, 9, BLOCK_DOCS - 1}) {
    ASSERT_NO_FATAL_FAILURE(write(count, FieldType::INDEX_DOCS_FREQS_POSITIONS));
    int32_t targets[] = {0, ids.back(), maxDoc};
    check(targets, {0});
  }
}

TEST_F(DocsGroupEntriesTest, NoncontiguousFirstBlocksAndExactGroupCount) {
  auto bitmap = firstBlockGaps(2);
  auto wideLane = firstBlockGaps(12, 300, 33);
  for (int32_t start : {0, 7}) {
    ASSERT_NO_FATAL_FAILURE(write(BLOCK_DOCS, FieldType::INDEX_DOCS, bitmap, start));
    EXPECT_LT((int8_t) bytes[blocks.front()], 0);
    check(ids, {0});

    ASSERT_NO_FATAL_FAILURE(write(BLOCK_DOCS, FieldType::INDEX_DOCS, wideLane, start));
    auto packed = bytes.subspan(blocks.front());
    ASSERT_EQ(Postings::DOC_BLOCK_PACKED, (int8_t) packed[0]);
    EXPECT_EQ(33, (uint8_t) packed[2]);
    EXPECT_GT((uint8_t) packed[3] - (uint8_t) packed[1], 1);
    check(ids, {0});
  }
  auto oneBit = firstBlockGaps(12, 24, 8);
  ASSERT_NO_FATAL_FAILURE(write(2 * GROUP_DOCS, FieldType::INDEX_DOCS_FREQS_POSITIONS, oneBit, 0, 0));
  auto packed = bytes.subspan(blocks.front());
  ASSERT_EQ(Postings::DOC_BLOCK_PACKED, (int8_t) packed[0]);
  EXPECT_EQ(8, (uint8_t) packed[2]);
  EXPECT_EQ(1, (uint8_t) packed[3] - (uint8_t) packed[1]);
  EXPECT_EQ(maxDoc - 1, ids.back());
  check(ids, {0, 1});
}

TEST_F(DocsGroupEntriesTest, RejectsDamagedRowsAndGroupBodies) {
  ASSERT_NO_FATAL_FAILURE(write(GROUP_DOCS + 1, FieldType::INDEX_DOCS));
  constexpr size_t width = 9;
  auto suffix = bytes.subspan(rowsStart);
  EXPECT_THROW(DocsGroupEntries(facts, maxDoc, suffix.first(suffix.size() - 1)), SegmentCorruptError);
  auto swapped = copy(suffix);
  std::swap_ranges(swapped.begin(), swapped.begin() + width, swapped.begin() + width);
  EXPECT_THROW(DocsGroupEntries(facts, maxDoc, ReadView(swapped).first(suffix.size())), SegmentCorruptError);
  auto outside = copy(suffix);
  std::fill_n(outside.data() + width + 4, 5, (char) 0xff);
  EXPECT_THROW(DocsGroupEntries(facts, maxDoc, ReadView(outside).first(suffix.size())), SegmentCorruptError);

  auto table = entries();
  int32_t from = 0;
  int32_t targets[] = {ids[128], ids.back()};
  std::span<const int32_t> pending(targets);
  auto first = table.next(pending, from);
  auto last = table.next(pending, from);
  ASSERT_TRUE(first && last);
  auto body = bytes.first(bodies[0].length);
  auto shortBody = copy(body.first(body.size() - 1));
  int32_t output[2];
  EXPECT_THROW(first->group.visit(ReadView(shortBody).first(body.size() - 1), targets, output), SegmentCorruptError);

  auto truncatedHeader = copy(body);
  // A truncated checked header-length vint at the first L0 record.
  size_t firstHeader = 1 + (uint8_t) body.front() * 8;
  std::fill_n(truncatedHeader.data() + firstHeader, 5, (char) 0x80);
  EXPECT_THROW(first->group.visit(ReadView(truncatedHeader).first(body.size()), targets, output), SegmentCorruptError);

  auto wrongCount = copy(body);
  size_t bitmap = blocks[1] + 1;
  wrongCount[bitmap] ^= 2; // Remove the bitmap's first set bit.
  EXPECT_THROW(first->group.visit(ReadView(wrongCount).first(body.size()), targets, output), SegmentCorruptError);

  auto badException = copy(body);
  ASSERT_EQ(1, (int8_t) body[blocks[2]]);
  ASSERT_NE(0, (uint8_t) body[blocks[2] + 2]);
  badException[blocks[2] + 4] = (char) 128;
  EXPECT_THROW(first->group.visit(ReadView(badException).first(body.size()), targets, output), SegmentCorruptError);

  auto badTail = copy(bytes.subspan(bodies[1].offset, bodies[1].length));
  size_t tail = blocks.back() - bodies[1].offset;
  badTail[tail + 1] = (char) 0xff; // Its single decoded doc now exceeds the entry key.
  EXPECT_THROW(last->group.visit(ReadView(badTail).first(bodies[1].length), targets, output), SegmentCorruptError);

  auto badFacts = facts;
  ++badFacts.state.docFreq;
  DocsGroupEntries wrongDf(badFacts, maxDoc, suffix);
  from = 0;
  pending = std::span(targets).last(1);
  auto wrong = wrongDf.next(pending, from);
  ASSERT_TRUE(wrong);
  auto wrongBody = copy(bytes.subspan(bodies[1].offset, bodies[1].length));
  EXPECT_THROW(wrong->group.visit(ReadView(wrongBody).first(bodies[1].length), targets, output), SegmentCorruptError);
}

// Any bytes give a sorted subset of the targets or a corrupt segment error. Each case has its own
// allocation of the view plus its slack, so a sanitizer build also sees an overread.
TEST_F(DocsGroupEntriesTest, EveryDamagedByteIsRejectedOrHarmless) {
  auto visit = [&](const DocsGroupEntries::Group& group, ReadView body) {
    auto data = copy(body);
    std::vector<int32_t> matches(std::min((size_t) group.docCount(), ids.size()));
    try {
      auto found = group.visit(ReadView(data).first(body.size()), ids, matches);
      ASSERT_LE(found, matches.size());
      auto result = std::span(matches).first(found);
      EXPECT_TRUE(std::ranges::is_sorted(result, std::less_equal<>()) || found < 2);
      EXPECT_TRUE(std::ranges::includes(ids, result));
    } catch (const SegmentCorruptError&) {}
  };
  auto damage = [](std::vector<char>& data, size_t at, bool every, auto&& use) {
    auto original = (uint8_t) data[at];
    auto set = [&](int value) {
      data[at] = (char) value;
      use();
    };
    if (every) {
      for (int value = 0; value < 256; ++value) set(value);
    } else {
      for (int value : {0, 1, 0x7f, 0x80, 0xff, original ^ 1, original ^ 0x80, original + 1}) set(value);
    }
    data[at] = (char) original;
  };
  auto bitmap = firstBlockGaps(2);
  auto packed = firstBlockGaps(12, 300, 33);
  for (auto flags : {FieldType::INDEX_DOCS, FieldType::INDEX_DOCS_FREQS, FieldType::INDEX_DOCS_FREQS_POSITIONS}) {
    for (auto gaps : {std::span<const int32_t>(), std::span<const int32_t>(bitmap), std::span<const int32_t>(packed)}) {
      SCOPED_TRACE(std::format("flags {}, first gap {}", (uint64_t) flags, gaps.empty() ? 1 : gaps[0]));
      // Two full blocks and a tail.
      ASSERT_NO_FATAL_FAILURE(write(2 * BLOCK_DOCS + 5, flags, gaps));
      auto table = entries();
      std::span<const int32_t> targets = ids;
      int32_t from = 0;
      auto landing = table.next(targets, from);
      ASSERT_TRUE(landing);
      std::vector<char> body(bytes.begin(), bytes.begin() + bodies[0].length);
      for (size_t at = 0; at < body.size(); ++at) {
        bool header = std::ranges::any_of(blockHeaders, [&](const Range& range) {
          return at >= range.offset && at < range.offset + range.length + 4;
        });
        damage(body, at, header, [&] { visit(landing->group, body); });
        auto cut = copy(ReadView(body).first(at));
        std::vector<int32_t> matches(ids.size());
        EXPECT_THROW(landing->group.visit(ReadView(cut).first(at), ids, matches), SegmentCorruptError);
      }
    }

    ASSERT_NO_FATAL_FAILURE(write(GROUP_DOCS + 1, flags));
    std::vector<char> rows(bytes.begin() + rowsStart, bytes.end());
    for (size_t at = 0; at < rows.size(); ++at) {
      auto cut = copy(ReadView(rows).first(at));
      EXPECT_THROW(DocsGroupEntries(facts, maxDoc, ReadView(cut).first(at)), SegmentCorruptError);
      damage(rows, at, false, [&] {
        auto data = copy(rows);
        try {
          DocsGroupEntries table(facts, maxDoc, ReadView(data).first(rows.size()));
          std::span<const int32_t> targets = ids;
          int32_t from = 0;
          while (auto landing = table.next(targets, from)) {
            auto range = landing->group.bodyRange();
            ASSERT_LE(range.offset, rowsStart);
            ASSERT_LE(range.length, rowsStart - range.offset);
            visit(landing->group, bytes.subspan(range.offset, range.length));
          }
        } catch (const SegmentCorruptError&) {}
      });
    }
  }
}

} // namespace
