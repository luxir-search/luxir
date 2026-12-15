// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "Collector.h"
#include "RetrievalBatch.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/MonotonicPoints.h"
#include "luxir/store/RequestControl.h"
#include "luxir/store/StorageReadError.h"

namespace luxir {

// Keep the whole reader's row loop independent of exact-read planning.
template<class Writer>
[[gnu::noinline]] void projectNumericArrayRows(IntColReader& column, std::span<const uint32_t> rows,
                                              std::span<const segdoc> docs, const Writer& writer) {
  auto sortedDocs = rows | std::views::transform([docs](auto row) { return docs[row].docId(); });
  column.projectValues(sortedDocs, [rows, writer](size_t i, int32_t, int64_t value, int64_t offset, int64_t n) {
    writer.writeDirect(rows[i], value, offset, n);
  });
}

struct RetrievalBatch::NumericArrayPlan {
  ArrayNumericInput& input;
  SegmentCore& core;
  SegmentReadContext context; // Number-column corruption context.
  ReadPart values;
  ReadPart table;
  std::optional<MonotonicPoints> ends;
  std::pmr::vector<ArrayInterval>& intervals;
  std::pmr::vector<uint32_t> endpointRanks;
  std::pmr::vector<int64_t> endpoints;
  ReadView valueTable; // Live only while its stage is held.

  static ReadPart valueDescriptors(SegmentCore& core, const DecodedFieldRecord& field, SegmentReadContext context) {
    auto slice = field.numberColumn()->index();
    uint64_t bytes = NumColumnFormat::descriptorBytes(field.numValues);
    if (bytes > slice.bytes || slice.location.offset() % alignof(NumBlockInfo)) {
      context.invalid("invalid numeric descriptor table");
    }
    return core.part(slice.subSlice(0, bytes), PartKind::COLUMN_INDEX);
  }

  static constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;
  static constexpr uint32_t copySize = NumColumnFormat::BULK_SIZE;

  NumericArrayPlan(ArrayNumericInput& input, std::pmr::memory_resource& memory)
      : input(input), core(input.reader.core()),
        context(segmentReadContext(core, input.field, input.field.numberColumn()->location.filenum())),
        values(core.part(input.field.numberColumn()->blocks(), PartKind::COLUMN)),
        table(valueDescriptors(core, input.field, context)),
        intervals(input.intervals), endpointRanks(&memory), endpoints(&memory) {
    const auto& field = input.field;
    if (!intervals.empty()) return;
    if (field.docsWithField <= 0 || field.numValues < field.docsWithField) context.invalid("invalid array dimensions");
    if (field.endValueRanks()) {
      auto slice = field.endValueRanks();
      ends.emplace(slice, field.docsWithField, segmentReadContext(core, field, slice.location.filenum()));
    } else if (field.docsWithField != field.numValues) {
      context.invalid("missing end-value ranks for an array column");
    }
    auto collect = [&](size_t size, const auto& rankAt) {
      intervals.reserve(size);
      for (size_t at = 0; at < size; ++at) {
        uint32_t rank = rankAt(at);
        if (rank >= (uint32_t)field.docsWithField || (!intervals.empty() && rank < intervals.back().docRank)) {
          context.invalid("array document rank outside column or out of order");
        }
        if (!intervals.empty() && rank == intervals.back().docRank) intervals.back().last = at + 1;
        else intervals.push_back({at, at + 1, rank});
      }
    };
    if (field.docsBitmap()) {
      collect(input.ranked.size(), [&](size_t i) { return input.ranked[i].index; });
    } else {
      if (field.docsWithField != input.reader.maxDoc()) context.invalid("missing array docs bitmap");
      collect(input.rows.size(), [&](size_t i) { return (uint32_t)input.docs[input.rows[i]].docId(); });
    }
    if (ends) {
      endpointRanks.reserve(2 * intervals.size() + 1);
      ends->endpointRanks(intervals.size(), [&](size_t i) { return intervals[i].docRank; },
                         [&](uint32_t rank) { endpointRanks.push_back(rank); });
      endpoints.resize(endpointRanks.size());
    }
  }

  void validateIntervals(size_t& totalBytes) {
    bool ready = endpointsReady();
    if (!ready && ends) {
      MonotonicPoints::Check check(*ends, input.field.numValues);
      for (size_t i = 0; i < endpoints.size(); ++i) check.observe(endpointRanks[i], endpoints[i]);
      check.finish();
    }
    size_t current = 0;
    auto endpoint = [&](uint32_t rank) -> uint64_t {
      if (endpointRanks[current] != rank) ++current;
      assert(endpointRanks[current] == rank);
      return endpoints[current];
    };
    for (auto& interval : intervals) {
      if (!ready) {
        auto rank = interval.docRank;
        interval.begin = !ends ? rank : rank ? endpoint(rank - 1) : 0;
        interval.end = !ends ? (uint64_t)rank + 1 : endpoint(rank);
      }
      uint64_t n = interval.end - interval.begin;
      auto elementBytes = input.output.elementBytes;
      auto copies = interval.last - interval.first;
      if (n > (SIZE_MAX - totalBytes) / elementBytes / copies) throw std::bad_array_new_length();
      totalBytes += (size_t)n * elementBytes * copies;
    }
  }

  bool endpointsReady() const { return !intervals.empty() && intervals.back().end; }

  uint32_t row(size_t i) const { return input.field.docsBitmap() ? input.ranked[i].row : input.rows[i]; }

  NumBlockInfo descriptor(ReadView view, uint64_t offset) const {
    if (offset > view.size() || sizeof(NumBlockInfo) > view.size() - offset ||
        (uintptr_t)(view.data() + offset) % alignof(NumBlockInfo)) {
      context.invalid("invalid numeric descriptor view");
    }
    return loadUnaligned<NumBlockInfo>(view.data() + offset);
  }

  NumericPointBlock block(uint64_t base, const NumBlockInfo& info) const {
    auto total = (uint64_t)input.field.numValues;
    if (base >= total) context.invalid("numeric rank outside column");
    auto size = (uint32_t)std::min<uint64_t>(blockSize, total - base);
    return NumericPointBlock(info, size, values.whole().extent().length(), context);
  }

  ReadRange endTable() const { return core.part(ends->descriptors(), PartKind::COLUMN_INDEX).whole(); }

  void allocate(const auto& writer) {
    if (!input.destinations.empty()) return;
    input.destinations.resize(intervals.back().last);
    for (const auto& interval : intervals) {
      for (size_t i = interval.first; i < interval.last; ++i) {
        input.destinations[i] = writer.allocate((size_t)(interval.end - interval.begin));
      }
    }
  }

  void publish(const auto& writer) const {
    for (const auto& interval : intervals) {
      for (size_t i = interval.first; i < interval.last; ++i) {
        writer.publish(row(i), input.destinations[i], (size_t)(interval.end - interval.begin));
      }
    }
  }

  // Decode a piece once, then copy it to each destination with a bounded
  // cancellation interval, even when several hits select the same document.
  void copy(const ArrayInterval& interval, uint64_t begin, uint64_t end, auto&& read,
            const auto& writer, auto&& check) {
    std::array<int64_t, copySize> decoded;
    while (begin < end) {
      size_t n = (size_t)std::min<uint64_t>(decoded.size(), end - begin);
      for (size_t i = 0; i < n; ++i) decoded[i] = read(begin + i);
      for (size_t row = interval.first; row < interval.last; ++row) {
        check();
        writer.write(input.destinations[row], (size_t)(begin - interval.begin), std::span(decoded).first(n));
      }
      begin += n;
    }
  }

  struct Window {
    NumericArrayPlan* plan;
    NumBlockInfo descriptor;
    uint64_t base, begin, end; // Block base and exact enclosing window in global ranks.
    size_t first; // First interval intersecting the window.
    LinearPack::Window extent; // Exact checked payload bytes and bit phase.

    NumericPointBlock block() const { return plan->block(base, descriptor); }
    void narrow() { extent = block().window((uint32_t)(begin - base), (uint32_t)(end - base)); }
    ReadRange range() const {
      return plan->values.subrange(descriptor.payloadOffset() + extent.offset, extent.bytes);
    }

    void copy(ReadView bytes, const auto& writer, auto&& check) const {
      NumericPointBlock::decode(descriptor, bytes, extent, [&](auto value) {
        for (size_t i = first; i < plan->intervals.size() && plan->intervals[i].begin < end; ++i) {
          const auto& interval = plan->intervals[i];
          plan->copy(interval, std::max(begin, interval.begin), std::min(end, interval.end),
                     [&](uint64_t rank) { return value((uint32_t)(rank - base)); }, writer, check);
        }
      });
    }

    std::array<Window, 2> split() const {
      uint64_t mid = begin + (end - begin) / 2;
      auto left = *this;
      auto right = *this;
      for (size_t i = first; i < plan->intervals.size(); ++i) {
        const auto& interval = plan->intervals[i];
        if (interval.begin < mid) left.end = std::min(mid, interval.end);
        if (interval.end > mid) {
          right.begin = std::max(mid, interval.begin);
          right.first = i;
          break;
        }
      }
      assert(left.end > left.begin && right.end > right.begin);
      left.narrow();
      right.narrow();
      return {left, right};
    }
  };

  struct Cursor {
    size_t interval = 0;
    uint64_t next = 0; // Zero at the start of a run, otherwise next selected rank.
  };

  Window nextWindow(Cursor& cursor, uint32_t& remaining, const NumBlockInfo& info);
};

struct RetrievalBatch::NumericArrayLocal {
  struct Ordinary {
    ReadScope scope; // Retains successful fallback pins until this stage finishes.
    ReadScopeAccess pins;
    explicit Ordinary(SearchRequest& req);
  };
  struct Whole {
    ReadView endpoints;
    ReadView directory;
    ReadView values;
    ReadView bitmap;
  };

  RetrievalBatch& batch;
  ArrayNumericInput& input;
  const RequestControl& control; // Polled while copying the decoded frames.
  ReadScopeAccess requestPins;
  std::optional<Ordinary> ordinary; // Created only for the first ordinary value or descriptor pin.
  std::optional<ReadScopeAccess::ItemRead> loan;
  InputFile* loanFile = nullptr; // Allows reuse across adjacent stages of one file.
  std::optional<NumericArrayPlan> plan;
  std::optional<Whole> whole; // Protected by the request's headroom tickets or direct mappings.

  NumericArrayLocal(RetrievalBatch& batch, ArrayNumericInput& input);
  bool prepare();
  // No result for a recording part. A checked miss hands the run to exact demand.
  std::optional<bool> prepareWhole(const ReadPart* bitmap = nullptr);
  void switchFile(InputFile& file);
  void select(InputFile& file);
  bool usesWhole(const ReadPart& part);
  std::optional<ReadView> probeWhole(const ReadPart& part);
  bool readEnds();
  const char* pin(ReadRange range, std::optional<Ordinary>& fallback);
  std::optional<ReadView> bindTable(const ReadPart& part, std::optional<Ordinary>& fallback);
  std::optional<ReadView> bindScratch(const ReadPart& part, uint64_t start, uint64_t bytes,
                                      std::optional<Ordinary>& fallback);

  void check() const {
    if (control.stopRequested()) [[unlikely]] batch.checkCancelled();
  }

  template<class Writer>
  void projectWhole(const Writer& writer) {
    check();
    IntColReader column(input.reader, input.field, whole->bitmap, whole->endpoints, whole->directory, whole->values);
    struct Output {
      Writer writer;
      const NumericArrayLocal& projection;
      mutable size_t written = 0; // Counts values across rows and duplicate destinations.

      void writeDirect(size_t row, int64_t value, int64_t offset, int64_t n) const {
        if (++written % NumColumnFormat::BULK_SIZE == 0) projection.check();
        writer.writeDirect(row, value, offset, n);
      }
    };
    if (control.stopToken().stop_possible()) {
      projectNumericArrayRows(column, input.rows, input.docs, Output{writer, *this});
    } else {
      projectNumericArrayRows(column, input.rows, input.docs, writer);
    }
    check();
  }

  template<class Writer>
  bool project(const Writer& writer) {
    if (!prepare()) return false;
    if (whole) {
      projectWhole(writer);
      return true;
    }
    if (!plan) return true; // Every row is missing.
    struct PointWriter {
      const Writer& writer;
      using Element = typename Writer::Element;
      void* allocate(size_t n) const { return writer.allocate(n); }
      void write(void* data, size_t offset, std::span<const int64_t> values) const {
        writer.write((Element*)data, offset, values);
      }
      void publish(uint32_t row, const void* data, size_t n) const { writer.publish(row, (const Element*)data, n); }
    } output{writer};
    auto poll = [&] { check(); };
    check();
    plan->allocate(output);
    NumericArrayPlan::Cursor cursor;
    uint64_t lastBlock = UINT64_MAX;
    NumBlockInfo info;
    while (cursor.interval < plan->intervals.size()) {
      check();
      uint64_t rank = std::max(cursor.next, plan->intervals[cursor.interval].begin);
      uint64_t block = rank / NumericArrayPlan::blockSize;
      if (block != lastBlock) {
        info = plan->descriptor(plan->valueTable, block * sizeof(info));
        lastBlock = block;
      }
      uint32_t remaining = NumericArrayPlan::blockSize;
      auto window = plan->nextWindow(cursor, remaining, info);
      auto bytes = bindScratch(plan->values, info.payloadOffset() + window.extent.offset, window.extent.bytes, ordinary);
      if (!bytes) return false;
      window.copy(*bytes, output, poll);
      input.filledInterval = cursor.interval;
      input.filledThrough = cursor.next;
    }
    check();
    plan->publish(output);
    return true;
  }
};

template<class Writer>
void RetrievalBatch::loadNumericArrays(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, Writer writer) try {
  checkCancelled();
  if (rows.empty()) return;
  using Element = typename Writer::Element;
  ArrayNumericInput input{reader, field, rows, docs, {.state = {}, .elementBytes = sizeof(Element),
      .allocate = nullptr, .write = nullptr, .publish = nullptr}, RankedRows(&scratch),
      std::pmr::vector<ArrayInterval>(&scratch), std::pmr::vector<void*>(&scratch)};
  if (NumericArrayLocal(*this, input).project(writer)) return;
  input.output = {
      std::allocate_shared<Writer>(std::pmr::polymorphic_allocator<Writer>(&scratch), std::move(writer)), sizeof(Element),
      [](const void* s, size_t n) { return (void*)static_cast<const Writer*>(s)->allocate(n); },
      [](const void* s, void* data, size_t i, std::span<const int64_t> values) {
        static_cast<const Writer*>(s)->write((Element*)data, i, values);
      },
      [](const void* s, uint32_t row, const void* data, size_t n) {
        static_cast<const Writer*>(s)->publish(row, (const Element*)data, n);
      }};
  enqueueArrayNumeric(std::move(input));
} catch (...) { rethrowStorageReadError(); }

} // namespace luxir
