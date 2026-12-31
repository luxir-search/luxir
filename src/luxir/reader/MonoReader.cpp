// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "MonoReader.h"
#include "SegmentCore.h"
#include "luxir/codec/NumColumnPoints.h"

namespace luxir {

MonoReader::MonoReader(SegmentCore& core, field_parts::Slice slice, int64_t numValues, PartKind kind, PackedTerm field) {
  if (!slice) return;
  auto split = field_parts::monotonicBlocksBytes(slice, numValues);
  if (!split) SegmentReadContext{&core, field, slice.location.filenum()}.invalid("invalid monotonic index layout");
  auto bytes = core.slice(slice, kind);
  values = MonoColumn(bytes.data(), bytes.data() + *split, numValues);
}

MonoReader::MonoReader(ReadView bytes, int64_t numValues, SegmentReadContext context) {
  if (bytes.empty()) {
    if (numValues) context.invalid("missing monotonic index");
    return;
  }
  auto split = NumColumnFormat::monotonicSplit((uintptr_t)bytes.data() % MAX_ALIGN, bytes.size(), numValues);
  if (!split) context.invalid("invalid monotonic index layout");
  values = MonoColumn(bytes.data(), bytes.data() + *split, numValues);
}

MonoReader MonoReader::openEndValueRanks(PostingsReader& reader, const DecodedFieldRecord& fieldInfo) {
  auto slice = fieldInfo.endValueRanks();
  if (!slice) return MonoReader();
  auto context = segmentReadContext(reader.core(), fieldInfo, slice.location.filenum());
  MonoReader ranks(reader.core(), slice, fieldInfo.docsWithField, PartKind::COLUMN_INDEX, context.field);
  ranks.requireLast(fieldInfo.numValues, context, "last end-value rank differs from the number of values");
  return ranks;
}

// Monotonic columns are FOR only: NumericPointBlock::monotonic rejects the
// other block kinds before the extent check reads the descriptor as a FOR
// frame.
void MonoReader::checkBlock(int64_t block, SegmentReadContext context) const {
  NumericPointBlock::monotonic(values.blockInfo(block), values.valuesInBlock(block), values.payloadBytes(), context);
}

int64_t MonoReader::checkedValueAt(int64_t rank, SegmentReadContext context) const {
  checkBlock(rank / BLOCK_SIZE, context);
  return valueAt(rank);
}

void MonoReader::requireLast(int64_t expected, SegmentReadContext context, const char* reason) const {
  if (checkedValueAt(numValues() - 1, context) != expected) context.invalid(reason);
}

} // namespace luxir
