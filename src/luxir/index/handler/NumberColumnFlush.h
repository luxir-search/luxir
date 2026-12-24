// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/index/DocStream.h"
#include "luxir/index/Inverter.h"
#include "luxir/index/IntColWriter.h"
#include "luxir/util/geo.h"

namespace luxir::handler {

// The value stream and its populated-row counts. Callers finish a row only
// after coercing or analyzing every value.
struct NumberColumnRows {
  LongStream values;
  IntStream lengths;
  int64_t numValues = 0;

  explicit NumberColumnRows(MemPool& pool) : values(pool), lengths(pool) {}

  LUXIR_INLINE void append(MemPool& pool, std::span<const int64_t> row, bool count = true) {
    assert(!row.empty());
    for (int64_t value : row) values.addVal(pool, value);
    numValues += (int64_t)row.size();
    if (count) lengths.addVal(pool, (int32_t)row.size());
  }

  bool needsRanks(int32_t docsWithField, FieldType::Type type) const {
    return type == FieldType::INTERVAL || numValues != docsWithField;
  }
};

inline LUXIR_NOINLINE WrittenNumberColumn writeNumberColumn(Inverter& inverter, LongStream& values,
                                              PostingsWriter::IndexFieldInfo& fieldInfo, int64_t count,
                                              bool hasEndValueRanks) {
  inverter.noteFlushWorkspace(IntColWriter::workspaceBytes(fieldInfo.header, count, hasEndValueRanks));
  auto& postingsWriter = inverter.getPostingsWriter();
  auto out = postingsWriter.getOutputStream();
  bool numeric = FieldType::isNumericColumn(fieldInfo.header.type);
  bool writesPoints = (fieldInfo.header.flags & FieldType::INDEX_RANGE) != 0;
  IntColWriter writer(*out, fieldInfo.header, hasEndValueRanks);
  auto writeAndFold = [&](auto& bounds, auto fold) {
    values.visitValues(inverter.pool, [&](int64_t value) {
      writer.addInt64(value);
      fold(value);
    });
    fieldInfo.setBounds(bounds);
  };
  if (!writesPoints && fieldInfo.header.type == FieldType::GEO_POINT) {
    field_parts::GeoBounds bounds;
    writeAndFold(bounds, [&](int64_t value) {
      bounds.include(geo::unpackLatitude(value), geo::unpackLongitude(value));
    });
  } else if (!writesPoints && fieldInfo.header.type == FieldType::INTERVAL) {
    field_parts::IntervalBounds bounds;
    bool low = true;
    writeAndFold(bounds, [&](int64_t value) {
      auto& axis = low ? bounds.low : bounds.high;
      axis.include(value, value);
      low = !low;
    });
    assert(low);
  } else {
    values.pushValues(inverter.pool, writer);
  }

  auto written = writer.finish(postingsWriter, std::move(out));
  assert(written.numValues == count);
  // Packed geo and interval values have axis bounds, supplied by the fold or BKD writer.
  if (numeric && !written.bounds.empty()) fieldInfo.setBounds(written.bounds);
  return written;
}

inline LUXIR_NOINLINE field_parts::Slice writeEndValueRanks(Inverter& inverter, IntStream& lengths,
                                                            int32_t docsWithField) {
  inverter.noteFlushWorkspace(MonoWriter::workspaceBytes(docsWithField));
  auto& pool = MemPool::threadLocal();
  auto guard = pool.rewindScopeGuard();
  auto& postingsWriter = inverter.getPostingsWriter();
  auto out = postingsWriter.getOutputStream();
  MonoWriter writer(pool, *out);
  int64_t end = 0;
  lengths.visitValues(inverter.pool, [&](int32_t length) {
    end += length;
    writer.addInt64(end);
  });
  return writer.finish(postingsWriter, std::move(out));
}

} // namespace luxir::handler
