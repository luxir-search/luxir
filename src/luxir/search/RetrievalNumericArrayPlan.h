// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "RetrievalValueIntervals.h"
#include "luxir/reader/IntColReader.h"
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

struct RetrievalBatch::NumericArrayPlan : ValueIntervals {
  ReadPart values;
  ReadPart table;
  ReadView valueTable; // Live only while its stage is held.

  static ReadPart valueDescriptors(SegmentCore& core, const DecodedFieldRecord& field, SegmentReadContext context) {
    auto slice = field.numberColumn()->index();
    uint64_t bytes = NumColumnFormat::descriptorBytes(field.numValues);
    if (bytes > slice.bytes || slice.location.offset() % alignof(NumBlockInfo)) {
      context.invalid("invalid numeric descriptor table");
    }
    return core.part(slice.subSlice(0, bytes), PartKind::COLUMN_INDEX);
  }

  static constexpr uint32_t copySize = NumColumnFormat::BULK_SIZE;

  NumericArrayPlan(ArrayNumericInput& input, std::pmr::memory_resource& memory)
      : ValueIntervals(input, memory,
            segmentReadContext(input.reader.core(), input.field, input.field.numberColumn()->location.filenum())),
        values(core.part(input.field.numberColumn()->blocks(), PartKind::COLUMN)),
        table(valueDescriptors(core, input.field, context)) {}

  ArrayNumericInput& numericInput() const { return static_cast<ArrayNumericInput&>(selection); }

  NumericPointBlock block(uint64_t base, const NumBlockInfo& info) const {
    auto total = (uint64_t)selection.field.numValues;
    if (base >= total) context.invalid("numeric rank outside column");
    auto size = (uint32_t)std::min<uint64_t>(blockSize, total - base);
    return NumericPointBlock(info, size, values.whole().extent().length(), context);
  }

  void allocate(const auto& writer) {
    if (!numericInput().destinations.empty()) return;
    numericInput().destinations.resize(intervals.back().pastOccurrence);
    for (const auto& interval : intervals) {
      for (size_t i = interval.firstOccurrence; i < interval.pastOccurrence; ++i) {
        numericInput().destinations[i] = writer.allocate((size_t)(interval.end - interval.begin));
      }
    }
  }

  void publish(const auto& writer) const {
    for (const auto& interval : intervals) {
      for (size_t i = interval.firstOccurrence; i < interval.pastOccurrence; ++i) {
        writer.publish(row(i), numericInput().destinations[i], (size_t)(interval.end - interval.begin));
      }
    }
  }

  // Decode a piece once, then copy it to each destination with a bounded
  // cancellation interval, even when several hits select the same document.
  void copy(const ValueInterval& interval, uint64_t begin, uint64_t end, auto&& read,
            const auto& writer, auto&& check) {
    std::array<int64_t, copySize> decoded;
    while (begin < end) {
      size_t n = (size_t)std::min<uint64_t>(decoded.size(), end - begin);
      for (size_t i = 0; i < n; ++i) decoded[i] = read(begin + i);
      for (size_t row = interval.firstOccurrence; row < interval.pastOccurrence; ++row) {
        check();
        writer.write(numericInput().destinations[row], (size_t)(begin - interval.begin), std::span(decoded).first(n));
      }
      begin += n;
    }
  }

  struct Window {
    NumericArrayPlan* plan;
    NumBlockInfo descriptor;
    uint64_t base, begin, end; // Block base and exact enclosing window in global ranks.
    uint64_t first; // First interval intersecting the window.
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
      auto [leftEnd, rightStart] = Cursor{first, begin}.split(plan->intervals, end);
      auto left = *this;
      auto right = left;
      left.end = leftEnd;
      right.first = rightStart.interval;
      right.begin = rightStart.next;
      left.narrow();
      right.narrow();
      return {left, right};
    }
  };

  void validateLengths(size_t& totalBytes) {
    validateIntervals(totalBytes, numericInput().output.elementBytes, [](const ValueInterval& interval) {
      return interval.pastOccurrence - interval.firstOccurrence;
    });
  }

  Window nextWindow(Cursor& cursor, uint32_t& remaining, const NumBlockInfo& info);
};

struct RetrievalBatch::NumericArrayLocal : ValueIntervals::LocalRead {
  struct Whole {
    ReadView endpoints;
    ReadView directory;
    ReadView values;
    ReadView bitmap;
  };

  ArrayNumericInput& input;
  const RequestControl& control; // Polled while copying the decoded frames.
  std::optional<NumericArrayPlan> plan;
  std::optional<Whole> whole; // Protected by the request's headroom tickets or direct mappings.

  NumericArrayLocal(RetrievalBatch& batch, ArrayNumericInput& input);
  bool prepare();
  // No result for a recording part. A checked miss hands the run to exact demand.
  std::optional<bool> prepareWhole(const ReadPart* bitmap = nullptr);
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
      uint64_t rank = cursor.begin(plan->intervals);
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
  ArrayNumericInput input{{reader, field, rows, docs, RankedRows(&scratch),
      std::pmr::vector<ValueInterval>(&scratch)},
      {.state = {}, .elementBytes = sizeof(Element), .allocate = nullptr, .write = nullptr, .publish = nullptr},
      std::pmr::vector<void*>(&scratch)};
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
