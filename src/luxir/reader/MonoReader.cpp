// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "MonoReader.h"
#include "SegmentCore.h"
#include "luxir/codec/NumColumnPoints.h"

#include <cstring>
#include <vector>
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadRound.h"

namespace luxir {

namespace {

// The payload bytes of a block of `count` values, checked against the payload
// extent before anything reads them.
uint64_t checkedPayloadBytes(const NumBlockInfo& info, uint64_t count, uint64_t limit, SegmentReadContext context) {
  auto bits = info.bits();
  if (info.gcd != 1 || (bits > NumBlockInfo::MAX_PACKED_BITS && bits != NumBlockInfo::RAW_BITS)) {
    context.invalid("invalid monotonic endpoint block encoding");
  }
  auto bytes = bits == NumBlockInfo::RAW_BITS ? count * sizeof(int64_t) : LinearPack::packedByteSize(count, bits);
  if (info.payloadOffset() > limit || bytes > limit - info.payloadOffset()) {
    context.invalid("monotonic endpoint block payload exceeds its index");
  }
  return bytes;
}

// Pins `ranges` in one round on `scope` and returns their views in order.
std::vector<ReadView> pinAll(ReadScope& scope, std::span<const ReadRange> ranges) {
  std::vector<ReadView> views;
  if (ranges.empty()) return views;
  ReadRound round(scope);
  std::vector<size_t> slots;
  slots.reserve(ranges.size());
  for (const auto& range : ranges) slots.push_back(round.require(range));
  round.submit();
  round.wait();
  views.reserve(ranges.size());
  for (size_t slot : slots) {
    if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
    views.push_back(round.view(slot));
  }
  round.adopt();
  return views;
}

} // namespace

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

int64_t MonoReader::checkedValueAt(int64_t rank, SegmentReadContext context) const {
  auto block = rank / BLOCK_SIZE;
  NumericPointBlock::monotonic(values.blockInfo(block), values.valuesInBlock(block), values.payloadBytes(), context);
  return valueAt(rank);
}

void MonoReader::readRanks(SegmentCore& core, field_parts::Slice slice, int64_t numValues, SegmentReadContext context,
                           std::span<const int64_t> ranks, std::span<int64_t> out) {
  assert(ranks.size() == out.size());
  if (ranks.empty()) return;
  auto split = field_parts::monotonicBlocksBytes(slice, numValues);
  if (!split) context.invalid("invalid monotonic index layout");
  std::vector<int64_t> blocks;  // distinct, ascending
  for (int64_t rank : ranks) {
    assert(rank >= 0 && rank < numValues);
    int64_t block = rank / BLOCK_SIZE;
    assert(blocks.empty() || blocks.back() <= block);
    if (blocks.empty() || blocks.back() != block) blocks.push_back(block);
  }
  // Descriptors and payloads are both parts of the index, as the resident path pins it.
  auto part = core.part(slice, PartKind::COLUMN_INDEX);
  OperationReadScope pins;

  std::vector<ReadRange> ranges;
  for (int64_t block : blocks) {
    ranges.push_back(part.subrange(*split + (uint64_t)block * sizeof(NumBlockInfo), sizeof(NumBlockInfo)));
  }
  std::vector<NumBlockInfo> infos(blocks.size());
  {
    auto views = pinAll(pins.scope, ranges);
    for (size_t i = 0; i < blocks.size(); i++) memcpy(&infos[i], views[i].data(), sizeof(NumBlockInfo));
  }

  // Each block decodes as a one-block column over its payload's view, so its
  // descriptor's payload offset becomes 0. A packed point load reads 8 bytes
  // at its value's first byte, at most 7 past the payload; those bytes are in
  // the index (the descriptors follow the payloads) and in the readable slack
  // a view keeps after its range.
  ranges.clear();
  std::vector<size_t> viewOf(blocks.size(), SIZE_MAX);  // SIZE_MAX: no payload bytes
  std::vector<int64_t> counts(blocks.size());
  for (size_t i = 0; i < blocks.size(); i++) {
    counts[i] = std::min<int64_t>(BLOCK_SIZE, numValues - blocks[i] * (int64_t)BLOCK_SIZE);
    auto bytes = checkedPayloadBytes(infos[i], (uint64_t)counts[i], *split, context);
    if (bytes > 0) {
      viewOf[i] = ranges.size();
      ranges.push_back(part.subrange(infos[i].payloadOffset(), bytes));
    }
    infos[i].offsetAndBits &= ~NumBlockInfo::OFFSET_MASK;
  }
  auto payloads = pinAll(pins.scope, ranges);
  static constexpr char noPayload[sizeof(int64_t)] = {};
  size_t b = 0;
  for (size_t i = 0; i < ranks.size(); i++) {
    while (blocks[b] != ranks[i] / BLOCK_SIZE) b++;
    const char* payload = viewOf[b] == SIZE_MAX ? noPayload : payloads[viewOf[b]].data();
    MonoColumn column(payload, (const char*)&infos[b], counts[b]);
    out[i] = column.valueAt(ranks[i] % BLOCK_SIZE);
  }
}

void MonoReader::requireLast(int64_t expected, SegmentReadContext context, const char* reason) const {
  if (checkedValueAt(numValues() - 1, context) != expected) context.invalid(reason);
}

} // namespace luxir
