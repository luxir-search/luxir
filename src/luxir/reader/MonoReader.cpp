// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "MonoReader.h"
#include "SegmentCore.h"

#include <cstring>
#include <vector>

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

} // namespace

MonoReader::MonoReader(SegmentCore& core, field_parts::Slice slice, int64_t numValues, PackedTerm field,
                       ReadClass readClass) {
  if (!slice) return;
  auto split = field_parts::monotonicBlocksBytes(slice, numValues);
  if (!split) SegmentReadContext{&core, field, slice.location.filenum()}.invalid("invalid monotonic index layout");
  auto bytes = core.slice(slice, readClass);
  values = MonoColumn(bytes.data(), bytes.data() + *split, numValues);
}

MonoReader MonoReader::openEndValueRanks(PostingsReader& reader, const DecodedFieldRecord& fieldInfo) {
  auto slice = fieldInfo.endValueRanks();
  if (!slice) return MonoReader();
  auto context = segmentReadContext(reader.core(), fieldInfo, slice.location.filenum());
  MonoReader ranks(reader.core(), slice, fieldInfo.docsWithField, context.field);
  ranks.requireLast(fieldInfo.numValues, context, "last end-value rank differs from the number of values");
  return ranks;
}

int64_t MonoReader::checkedValueAt(int64_t rank, SegmentReadContext context) const {
  auto block = rank / BLOCK_SIZE;
  checkedPayloadBytes(values.blockInfo(block), (uint64_t)values.valuesInBlock(block), values.payloadBytes(), context);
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
  auto* file = core.getFile(slice.location.filenum());
  uint64_t base = slice.location.offset();

  std::vector<ByteRange> ranges;
  for (int64_t block : blocks) {
    ranges.push_back({base + *split + (uint64_t)block * sizeof(NumBlockInfo), sizeof(NumBlockInfo), ReadClass::METADATA});
  }
  std::vector<NumBlockInfo> infos(blocks.size());
  {
    auto holds = file->acquireAll(ranges);
    for (size_t i = 0; i < blocks.size(); i++) memcpy(&infos[i], holds[i].getData(), sizeof(NumBlockInfo));
  }

  // Each block decodes as a one-block column over its payload's hold, so its
  // descriptor's payload offset becomes 0. A packed point load reads 8 bytes
  // at its value's first byte, at most 7 past the payload; those bytes are in
  // the index (the descriptors follow the payloads) and in the kReadSlack bytes
  // a hold keeps readable after its range.
  ranges.clear();
  std::vector<size_t> holdOf(blocks.size(), SIZE_MAX);  // SIZE_MAX: no payload bytes
  std::vector<int64_t> counts(blocks.size());
  for (size_t i = 0; i < blocks.size(); i++) {
    counts[i] = std::min<int64_t>(BLOCK_SIZE, numValues - blocks[i] * (int64_t)BLOCK_SIZE);
    auto bytes = checkedPayloadBytes(infos[i], (uint64_t)counts[i], *split, context);
    if (bytes > 0) {
      holdOf[i] = ranges.size();
      ranges.push_back({base + infos[i].payloadOffset(), bytes, ReadClass::DATA});
    }
    infos[i].offsetAndBits &= ~NumBlockInfo::OFFSET_MASK;
  }
  std::vector<HeldRange> holds;
  if (!ranges.empty()) holds = file->acquireAll(ranges);
  static constexpr char noPayload[sizeof(int64_t)] = {};
  size_t b = 0;
  for (size_t i = 0; i < ranks.size(); i++) {
    while (blocks[b] != ranks[i] / BLOCK_SIZE) b++;
    const char* payload = holdOf[b] == SIZE_MAX ? noPayload : holds[holdOf[b]].getData();
    MonoColumn column(payload, (const char*)&infos[b], counts[b]);
    out[i] = column.valueAt(ranks[i] % BLOCK_SIZE);
  }
}

void MonoReader::requireLast(int64_t expected, SegmentReadContext context, const char* reason) const {
  if (checkedValueAt(numValues() - 1, context) != expected) context.invalid(reason);
}

} // namespace luxir
