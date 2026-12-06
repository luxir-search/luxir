// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/reader/SegmentCore.h"
#include "PostingsReader.h"
#include "ReaderErrors.h"
#include "luxir/util/screaming.h"

namespace luxir {
// Maps doc IDs to ranks among the docs that have a field.
class DocsReader {
  screaming::BitSet bits;  // The docs bitmap for a sparse field.
  int32_t count;  // Number of docs that have the field.
  bool every;  // Every doc has the field, so its rank is its ID.

public:
  DocsReader(PostingsReader& reader, const DecodedFieldRecord& fieldInfo)
      : count(fieldInfo.docsWithField), every(count == reader.maxDoc()) {
    if (every) return;
    auto bitmap = fieldInfo.docsBitmap();
    assert(bitmap);
    if (!bits.set(reader.core().slice(bitmap, PartKind::DOCS_BITMAP)) || bits.empty()) {
      segmentReadContext(reader.core(), fieldInfo, bitmap.location.filenum()).invalid("invalid docs bitmap");
    }
  }

  // Standalone columns have one value per doc and no docs bitmap.
  explicit DocsReader(int32_t docsWithField) : count(docsWithField), every(docsWithField != 0) {}

  // A bound DOC_ID column carries presence in its values.
  DocsReader(int32_t docsWithField, int32_t maxDoc) : count(docsWithField), every(count == maxDoc) {}

  int32_t docsWithField() const noexcept { return count; }
  bool noRows() const noexcept { return count == 0; }
  bool allRows() const noexcept { return every; }

  const screaming::BitSet* bitset() const noexcept {
    return bits.empty() ? nullptr : &bits;
  }

  // Walks the compressed docs bitmap. The iterator is empty for either
  // count-only state. Dense column walks handle allRows() directly.
  screaming::BitSet::Iterator bitmapIterator() const noexcept {
    return screaming::BitSet::Iterator(bits);
  }

  // Rank among docs with this field, or -1 when the doc is missing.
  // Per-doc callers test allRows() first: then the rank is the doc id and
  // this is never reached on their dense path.
  int32_t rankOf(int32_t doc) const {
    assert(doc >= 0);
    if (every) return doc;
    if (bits.empty()) return -1;
    auto iter = bitmapIterator();
    return iter.advance(doc) == doc ? iter.rank() : -1;
  }
};

// Interprets a persisted BitSet using a detached tail and checked container views.
class BitmapLocator {
  using Bitmap = screaming::BitSet;
  using Word = Bitmap::Bits::word_type;
  static constexpr uint32_t wordBits = sizeof(Word) * 8;
  static constexpr uint32_t groupWords = 1 << Bitmap::RANK_INDEX_SHIFT;
  static constexpr uint32_t groupBits = groupWords * wordBits;

  uint64_t bytes; // Extent of the entire bitmap, including its directory.
  uint32_t maxDoc;
  uint32_t cardinality;
  SegmentReadContext context;

  uint32_t maxEntries() const { return std::min(cardinality, (maxDoc + Bitmap::BUCKET_SIZE - 1) >> Bitmap::BUCKET_BITS); }

  static size_t lower(size_t first, size_t end, uint32_t doc, auto&& at) {
    return (size_t)screaming::gallopLowerBound((int64_t)first, (int64_t)end, doc,
        [&](int64_t i) { return (uint32_t)at((size_t)i); });
  }

public:
  struct Range {
    uint64_t offset, bytes; // Relative to the bitmap part.
    ReadView in(ReadView whole) const { return whole.subspan(offset, bytes); }
  };

  struct Bucket {
    uint32_t base, domain; // Doc ID origin and actual width, including the short final bucket.
    uint32_t prefix, count; // Global rank at the start and the local cardinality.
    Range extent; // Entire padded container.
    bool sparse() const { return count <= Bitmap::BUCKET_SPARSE_MAX; }
    Range ids() const { return {extent.offset, count * sizeof(uint16_t)}; }
  };

  struct Group {
    uint32_t firstWord; // Word index in the bucket.
    Range checkpoint, words;
  };

  struct RankOrder {
    uint32_t doc = 0;
    uint32_t rank = UINT32_MAX; // Sentinel until the first present doc.
    struct DensePrefix {
      uint32_t bucket = UINT32_MAX; // Bucket of the last consumed dense group.
      uint32_t end = 0; // First unobserved bit after that group's words.
      uint32_t count = 0; // Cumulative cardinality at end.
    } dense;
  };

  BitmapLocator(uint64_t bytes, uint32_t maxDoc, uint32_t docsWithField, uint64_t values, SegmentReadContext context)
      : bytes(bytes), maxDoc(maxDoc), cardinality(docsWithField), context(context) {
    if (!cardinality || cardinality >= maxDoc || maxDoc > INT32_MAX || cardinality != values ||
        bytes < sizeof(uint16_t)) context.invalid("invalid sparse bitmap dimensions");
  }

  Range tail() const {
    auto length = std::min(bytes, maxEntries() * sizeof(Bitmap::BucketDescriptor) + sizeof(uint16_t));
    return {bytes - length, length};
  }

  // Copy just the buckets intersecting the sorted rows. Gaps leave rows missing.
  void visitBuckets(ReadView tailView, size_t rows, auto&& doc, auto&& visit) const {
    static_assert(sizeof(Bitmap::BucketDescriptor) == 8);
    if (tailView.size() != tail().bytes) context.invalid("short sparse bitmap tail");
    const char* footer = tailView.data() + tailView.size() - sizeof(uint16_t);
    auto count = loadUnaligned<uint16_t>(footer);
    uint64_t length = count * sizeof(Bitmap::BucketDescriptor);
    if (!count || count > maxEntries() || length > tailView.size() - sizeof(uint16_t)) {
      context.invalid("invalid sparse bitmap bucket count");
    }
    uint64_t payloadEnd = bytes - length - sizeof(uint16_t);
    const char* directory = footer - length;
    uint64_t offset = 0;
    uint32_t prefix = 0;
    int previous = -1;
    size_t at = 0;
    if (rows && (uint32_t)doc(rows - 1) >= maxDoc) context.invalid("doc outside sparse bitmap");
    for (uint32_t i = 0; i < count; ++i) {
      auto entry = loadUnaligned<Bitmap::BucketDescriptor>(directory + i * sizeof(Bitmap::BucketDescriptor));
      uint32_t base = (uint32_t)entry.upperBits << Bitmap::BUCKET_BITS;
      if (entry.upperBits <= previous || base >= maxDoc) context.invalid("invalid sparse bitmap bucket order");
      uint32_t domain = std::min(Bitmap::BUCKET_SIZE, maxDoc - base);
      uint32_t card = (uint32_t)entry.size + 1;
      if (card > domain || card > cardinality - prefix) context.invalid("invalid sparse bitmap cardinality");
      auto padded = (uint64_t)Bitmap::blockBytes(entry);
      if (entry.offset != offset || offset % Bitmap::BLOCK_ALIGN || padded > payloadEnd - offset) {
        context.invalid("invalid sparse bitmap container extent");
      }
      if (at < rows && (uint32_t)doc(at) < base + domain) {
        auto first = lower(at, rows, base, doc);
        auto end = lower(first, rows, base + domain, doc);
        if (first < end) visit(Bucket{base, domain, prefix, card, {offset, padded}}, first, end);
        at = end;
      }
      offset += padded;
      prefix += card;
      previous = entry.upperBits;
    }
    if (offset != payloadEnd || prefix != cardinality) context.invalid("invalid sparse bitmap totals");
  }

  void visitGroups(const Bucket& bucket, size_t first, size_t end, auto&& doc, auto&& visit) const {
    assert(!bucket.sparse());
    while (first < end) {
      uint32_t group = ((uint32_t)doc(first) - bucket.base) / groupBits;
      uint32_t word = group * groupWords;
      auto next = lower(first + 1, end, bucket.base + (group + 1) * groupBits, doc);
      auto words = ((uint32_t)doc(next - 1) - bucket.base) / wordBits - word + 1;
      visit(Group{word,
                  {bucket.extent.offset + Bitmap::RANK_INDEX_OFFSET + group * sizeof(uint16_t), sizeof(uint16_t)},
                  {bucket.extent.offset + word * sizeof(Word), words * sizeof(Word)}}, first, next);
      first = next;
    }
  }

  void emitRank(const Bucket& bucket, RankOrder& order, uint32_t doc, uint32_t local, size_t row, auto&& emit) const {
    uint32_t rank = bucket.prefix + local;
    if (local >= bucket.count || rank >= cardinality ||
        (order.rank != UINT32_MAX && (doc == order.doc ? rank != order.rank : doc < order.doc || rank <= order.rank))) {
      context.invalid("invalid sparse bitmap rank");
    }
    order.doc = doc;
    order.rank = rank;
    emit(row, rank);
  }

  void visitIds(const Bucket& bucket, ReadView ids, size_t first, size_t end, RankOrder& order,
                auto&& doc, auto&& emit) const {
    if (ids.size() != bucket.ids().bytes) context.invalid("short sparse bitmap ID array");
    auto id = [&](size_t i) { return loadUnaligned<uint16_t>(ids.data() + i * sizeof(uint16_t)); };
    int previous = -1;
    for (size_t i = 0; i < bucket.count; ++i) {
      auto next = id(i);
      if (next <= previous || next >= bucket.domain) context.invalid("invalid sparse bitmap ID array");
      previous = next;
    }
    size_t at = 0;
    while (first < end) {
      uint32_t target = doc(first);
      auto next = lower(first + 1, end, target + 1, doc);
      uint32_t low = target - bucket.base;
      at = lower(at, bucket.count, low, id);
      if (at == bucket.count) return;
      if (id(at) == low) {
        for (size_t row = first; row < next; ++row) emitRank(bucket, order, target, (uint32_t)at, row, emit);
      }
      first = next;
    }
  }

  void visitDense(const Bucket& bucket, const Group& group, ReadView checkpoint, ReadView words, size_t first,
                  size_t end, RankOrder& order, auto&& doc, auto&& emit) const {
    if (checkpoint.size() != sizeof(uint16_t) || words.size() != group.words.bytes ||
        words.empty() || words.size() % sizeof(Word) || words.size() > groupWords * sizeof(Word) ||
        group.firstWord % groupWords || group.firstWord >= Bitmap::Bits::fixedNumWords ||
        group.firstWord * wordBits >= bucket.domain) context.invalid("invalid sparse bitmap rank group");
    uint32_t prefix = loadUnaligned<uint16_t>(checkpoint.data());
    uint32_t start = group.firstWord * wordBits;
    auto possible = [&](uint32_t rank, uint32_t bits) {
      return rank <= std::min(bits, bucket.count) && bucket.count - rank <= bucket.domain - bits;
    };
    if (!possible(prefix, start)) context.invalid("invalid sparse bitmap checkpoint");
    const auto& observed = order.dense;
    if (observed.bucket == bucket.base &&
        (start < observed.end || prefix < observed.count || prefix - observed.count > start - observed.end)) {
      context.invalid("sparse bitmap checkpoint contradicts observed words");
    }
    uint32_t wordIndex = group.firstWord;
    uint32_t wordCount = (uint32_t)(words.size() / sizeof(Word));
    for (uint32_t i = 0; i < wordCount; ++i, ++wordIndex) {
      uint32_t base = wordIndex * wordBits;
      if (base >= bucket.domain) context.invalid("sparse bitmap word outside bucket");
      Word word = loadUnaligned<Word>(words.data() + i * sizeof(Word));
      uint32_t used = std::min(wordBits, bucket.domain - base);
      uint32_t after = prefix + std::popcount(word);
      if ((used < wordBits && (word >> used)) || !possible(after, base + used)) {
        context.invalid("invalid sparse bitmap rank group cardinality");
      }
      for (; first < end; ++first) {
        uint32_t target = doc(first);
        uint32_t low = target - bucket.base - base;
        if (low >= wordBits) break;
        Word bit = Word(1) << low;
        if (word & bit) emitRank(bucket, order, target, prefix + std::popcount(word & (bit - 1)), first, emit);
      }
      prefix = after;
    }
    if (first != end) context.invalid("sparse bitmap rank group does not cover docs");
    order.dense = {bucket.base, std::min(wordIndex * wordBits, bucket.domain), prefix};
  }

  void visitContainer(const Bucket& bucket, ReadView container, size_t first, size_t end,
                      RankOrder& order, auto&& doc, auto&& emit) const {
    if (container.size() != bucket.extent.bytes) context.invalid("short sparse bitmap container");
    if (bucket.sparse()) {
      visitIds(bucket, container.first(bucket.ids().bytes), first, end, order, doc, emit);
      return;
    }
    auto view = [&](Range range) { return container.subspan(range.offset - bucket.extent.offset, range.bytes); };
    visitGroups(bucket, first, end, doc, [&](Group group, size_t from, size_t to) {
      visitDense(bucket, group, view(group.checkpoint), view(group.words), from, to, order, doc, emit);
    });
  }
};

} // namespace luxir
