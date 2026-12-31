// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <memory>

#include "luxir/codec/NumBlockCodec.h"
#include "luxir/codec/StreamVByte.h"
#include "luxir/reader/FieldStats.h"
#include "luxir/util/NumericUtils.h"

namespace luxir {

static_assert(SVB_OVERREAD_PAD >= LinearPack::TAIL_PAD);

// Shared physical writer for generic and monotonic numeric columns. Callers
// choose whether to persist zone metadata. The finish result carries extrema.
class NumColumnWriter {
public:
  struct FinishData {
    int64_t columnLoc;
    int64_t columnMetaOff;
    int64_t numValues;
    uint64_t blocksBytes;
    uint64_t indexBytes;
    field_parts::ScalarBounds bounds;
  };

private:
  OutputStream& out;
  size_t colStart;
  int64_t nAdded = 0;
  int64_t overallMin = std::numeric_limits<int64_t>::max();
  int64_t overallMax = std::numeric_limits<int64_t>::min();
  bool finished = false;
  std::vector<NumBlockInfo> blockInfo;
  std::vector<NumBlockZone> blockZones;
  std::vector<NumBlockZone> leafZones;
  std::vector<NumColumnFormat::LeafSum> leafSums;
  NumColumnFormat::ValueSketcher sketcher;
  std::unique_ptr<int64_t[]> values =
      std::make_unique_for_overwrite<int64_t[]>(NumColumnFormat::BLOCK_SIZE);
  size_t buffered = 0;
  std::vector<uint64_t> quotients;
  NumBlockPlanner::Payload payload;
  NumColumnFormat::BlockCodecs codecs;
  bool useGcd = true;
  bool zonesEnabled = true;
  bool sketchEnabled = false;
  bool sumsEnabled = false;

  // Share the encoding and sketch loops across all the append paths.
  LUXIR_NOINLINE void addBlock(std::span<const int64_t> block) {
    NumColumnFormat::BlockPlan plan =
        NumColumnFormat::planBlock(block, quotients, useGcd, zonesEnabled, codecs.linear);
    if (codecs.enabled) {
      NumBlockPlanner::plan(block, plan, codecs.domain, payload);
    }
    overallMin = std::min(overallMin, plan.zone.min);
    overallMax = std::max(overallMax, plan.zone.max);

    NumBlockCodec::write(out, colStart, block, plan, quotients, &payload);
    blockInfo.push_back(plan.info);
    if (zonesEnabled) {
      blockZones.push_back(plan.zone);
      leafZones.insert(leafZones.end(), plan.leafZones, plan.leafZones + plan.leafCount);
    }
    if (sumsEnabled) {
      for (uint32_t leaf = 0; leaf < plan.leafCount; leaf++) {
        size_t start = (size_t)leaf * NumColumnFormat::LEAF_ZONE_SIZE;
        size_t size = std::min<size_t>(NumColumnFormat::LEAF_ZONE_SIZE, block.size() - start);
        leafSums.emplace_back(sumInt64(block.subspan(start, size)));
      }
    }
    if (sketchEnabled) sketcher.add(block);
  }

public:
  // Peak heap for the index vectors, apart from fixed codec/sketch scratch.
  // They grow geometrically. At reallocation the old and new buffers of
  // one vector coexist; at finish the visit-order scratch coexists with all
  // the completed vectors. A monotonic sidecar accumulates no leaf metadata.
  static int64_t indexBufferBytes(int64_t numValues, bool zones, bool sums) {
    int64_t blocks = NumColumnFormat::blockCount(numValues);
    int64_t leaves = zones ? NumColumnFormat::LeafMeta::leafCount(numValues) : 0;
    auto capacity = [](int64_t count) -> int64_t {
      return count == 0 ? 0 : (int64_t)std::bit_ceil((uint64_t)count);
    };
    int64_t blockCapacity = capacity(blocks);
    int64_t leafCapacity = capacity(leaves);
    int64_t descriptors = blockCapacity * sizeof(NumBlockInfo);
    int64_t bounds = leafCapacity * sizeof(NumBlockZone);
    int64_t totals = sums ? leafCapacity * (int64_t)sizeof(NumColumnFormat::LeafSum) : 0;
    int64_t blockBounds = zones ? blockCapacity * sizeof(NumBlockZone) : 0;
    int64_t retained = descriptors + blockBounds + bounds + totals;
    int64_t previousBuffer = std::max({descriptors, blockBounds, bounds, totals}) / 2;
    int64_t visitOrder = leaves * sizeof(uint32_t);
    return retained + std::max(previousBuffer, visitOrder);
  }

  static size_t workspaceBytes(int64_t count, bool zones, bool sketch, bool sums,
                               NumColumnFormat::BlockCodecs codecs = {}) {
    size_t scratch = 2 * NumColumnFormat::BLOCK_SIZE * sizeof(int64_t)
        + sizeof(NumColumnWriter) + sizeof(NumColumnFormat::BlockPlan);
    if (codecs.enabled) {
      scratch += NumBlockPlanner::workspaceBytes((size_t)std::min<int64_t>(count, NumColumnFormat::BLOCK_SIZE),
                                                  codecs.domain);
    }
    if (sketch) scratch += NumColumnFormat::ValueSketcher::workspaceBytes(count);
    return scratch + (size_t)indexBufferBytes(count, zones, sums);
  }

  // useGcd == false is the monotonic contract: gcd stays 1 so readers can drop
  // the field load and the multiply.  It also skips the write-side gcd scan.
  // writeZones == false declares at construction that finish() will not
  // persist zones, so planning skips the per-leaf extrema pass and nothing
  // accumulates (monotonic sidecars are the large writers on this path).
  // writeSketch persists a value sketch with the zones; it is for the
  // columns field-sort planning reads (FieldType::isNumericColumn, single
  // valued). Every other zone-bearing column (geo points, multi-valued
  // columns, a query-time OrdMap's internal columns) writes an empty one
  // and skips the sketcher: two tail-buffer passes per value and up to
  // 512 KB while writing. writeSums appends exact integer sums after the sketch.
  // `codecs` lets blocks take the kinds other than FOR (NumBlockPlanner):
  // field value columns enable it, and only with useGcd, since monotonic
  // columns are read through NumColumnT<false>, which decodes FOR only.
  explicit NumColumnWriter(OutputStream& out, bool useGcd = true,
                           bool writeZones = true, bool writeSketch = false,
                           bool writeSums = false,
                           NumColumnFormat::BlockCodecs codecs = {})
      : out(out), colStart(out.size()), codecs(codecs), useGcd(useGcd),
        zonesEnabled(writeZones), sketchEnabled(writeSketch), sumsEnabled(writeSums) {
    assert(!writeSketch || writeZones);
    assert(!writeSums || writeZones);
    assert(!codecs.enabled || useGcd);
    quotients.reserve(NumColumnFormat::BLOCK_SIZE);
  }

  size_t monoRamBytes() const {
    assert(!zonesEnabled);
    return (NumColumnFormat::BLOCK_SIZE + quotients.capacity()) * sizeof(int64_t)
        + blockInfo.capacity() * sizeof(NumBlockInfo);
  }

  LUXIR_INLINE void addInt64(int64_t val) {
    assert(!finished);
    nAdded++;
    values[buffered++] = val;
    if (buffered == NumColumnFormat::BLOCK_SIZE) {
      addBlock({values.get(), buffered});
      buffered = 0;
    }
  }

  template<class Read>
  LUXIR_INLINE void append(int64_t first, size_t count, Read read) {
    assert(!finished);
    nAdded += (int64_t)count;
    while (count != 0) {
      size_t length = std::min(count, NumColumnFormat::BLOCK_SIZE - buffered);
      read(first, std::span<int64_t>(values.get() + buffered, length));
      buffered += length;
      if (buffered == NumColumnFormat::BLOCK_SIZE) {
        addBlock({values.get(), buffered});
        buffered = 0;
      }
      first += (int64_t)length;
      count -= length;
    }
  }

  // The caller has proved that the complete aligned input block survives in order.
  // Only offsets and the output-wide sketch depend on the destination.
  template<class Column>
  LUXIR_NOINLINE void copyBlock(const Column& column, int64_t block) {
    assert(buffered == 0 && zonesEnabled && !finished);
    assert(column.valuesInBlock(block) == NumColumnFormat::BLOCK_SIZE);
    auto info = column.blockInfo(block);
    auto bytes = column.encodedBlock(block);
    // Aligned as NumBlockCodec::write places it: raw FOR blocks only.
    if (info.raw()) out.align(MAX_ALIGN);
    info.setPayload(out.size() - colStart, info.bits(), info.kind());
    if (!bytes.empty()) out.write(bytes.data(), bytes.size());
    blockInfo.push_back(info);
    auto zone = column.blockZone(block);
    blockZones.push_back(zone);
    overallMin = std::min(overallMin, zone.min);
    overallMax = std::max(overallMax, zone.max);
    auto first = block * NumColumnFormat::LEAVES_PER_BLOCK;
    for (uint32_t i = 0; i < NumColumnFormat::LEAVES_PER_BLOCK; ++i)
      leafZones.push_back(column.leafMeta().leafZone(first + i));
    if (sumsEnabled) {
      for (uint32_t i = 0; i < NumColumnFormat::LEAVES_PER_BLOCK; ++i) {
        auto sum = column.leafMeta().leafSum(first + i);
        if (!sum) throw std::logic_error("missing leaf sum on block copy");
        leafSums.emplace_back(*sum);
      }
    }
    if (sketchEnabled) {
      std::span<int64_t> frame(values.get(), NumColumnFormat::BULK_SIZE);
      int64_t rank = block * NumColumnFormat::BLOCK_SIZE;
      for (size_t i = 0; i < NumColumnFormat::BLOCK_SIZE; i += frame.size()) {
        uint32_t count;
        column.decodeValueSubBlock(rank + (int64_t)i, frame.data(), count);
        assert(count == frame.size());
        sketcher.add(frame);
      }
    }
    nAdded += NumColumnFormat::BLOCK_SIZE;
  }

  FinishData finish(bool writeZones) {
    assert(!finished);
    assert(!writeZones || zonesEnabled);
    if (buffered != 0) {
      addBlock({values.get(), buffered});
      buffered = 0;
    }

    uint64_t blocksBytes = out.size() - colStart;
    auto indexOffset = NumColumnFormat::indexOffset(out.size());
    out.align(MAX_ALIGN);
    int64_t metaOff = indexOffset - colStart;
    if (!blockInfo.empty()) {
      out.write(blockInfo.data(), blockInfo.size() * sizeof(NumBlockInfo));
    }
    if (writeZones) {
      out.align(MAX_ALIGN);
      if (!blockZones.empty()) {
        out.write(blockZones.data(), blockZones.size() * sizeof(NumBlockZone));
      }
      // Leaf zones directly follow the block zones (both 16-byte entries, so
      // alignment is preserved), then the two leaf visit orders as uint32
      // leaf ids (NumColumnFormat::leafVisitOrder): by min ascending, then by
      // max descending, then the value sketch (NumColumnFormat::
      // ValueSketcher) as a uint32 count (0 for a column written without
      // one) and that many (rank, value) int64 pairs. Readers locate all of
      // them from the block count and ceil(numValues / LEAF_ZONE_SIZE).
      if (!leafZones.empty()) {
        assert((int64_t)leafZones.size()
               == (nAdded + NumColumnFormat::LEAF_ZONE_SIZE - 1)
                   / NumColumnFormat::LEAF_ZONE_SIZE);
        out.write(leafZones.data(), leafZones.size() * sizeof(NumBlockZone));
        std::vector<uint32_t> order(leafZones.size());
        for (bool byMaxDescending : {false, true}) {
          NumColumnFormat::leafVisitOrder(leafZones, byMaxDescending, order);
          out.write(order.data(), order.size() * sizeof(uint32_t));
        }
        std::vector<NumColumnFormat::SketchPoint> sketch;
        if (sketchEnabled) sketch = sketcher.finish();
        assert(sketch.empty() != sketchEnabled
               && (int64_t)sketch.size() <= nAdded);
        uint32_t sketchCount = (uint32_t)sketch.size();
        out.write(&sketchCount, sizeof(sketchCount));
        out.write(sketch.data(),
                  sketch.size() * sizeof(NumColumnFormat::SketchPoint));
        if (sumsEnabled) {
          assert(leafSums.size() == leafZones.size());
          out.write(leafSums.data(), leafSums.size() * sizeof(NumColumnFormat::LeafSum));
        }
      }
    }
    uint64_t indexBytes = out.size() - colStart - metaOff;
    finished = true;
    return {(int64_t)colStart, metaOff, nAdded, blocksBytes, indexBytes, {overallMin, overallMax}};
  }
};


} // namespace luxir
