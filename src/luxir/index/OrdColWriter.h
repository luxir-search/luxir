// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "ColumnIndexing.h"
#include "IntColWriter.h"
#include "OrdCollector.h"
#include "PostingsWriter.h"
#include "luxir/codec/LinearPack.h"
#include "luxir/codec/OrdColumnFormat.h"

namespace luxir {

// Ord columns write no LinearPack tail pad (finish(false)); a column at a data
// file's tail relies on the SVB_OVERREAD_PAD every data file reserves. Enforce
// that the shared file pad covers LinearPack's wider bulk-decode overread.
static_assert(SVB_OVERREAD_PAD >= LinearPack::TAIL_PAD);

class OrdColWriterSettings {
public:
  enum class FormatOverride : uint8_t {
    AUTO,
    DIRECT,
    PREDICTED,
    RUNS
  };

protected:
  inline static std::atomic<FormatOverride> formatOverride = FormatOverride::AUTO;
public:
  static FormatOverride setFormatOverrideForTests(FormatOverride value) {
    return formatOverride.exchange(value);
  }
};

// Streams ordinals as OrdColumnFormat PREDICTED blocks: every block's packed
// residuals, then one descriptor per block. Ord columns and string
// dictionary columns share it. Given `plans`, the descriptors of blocks
// already planned over the same ordinals, it plans none itself.
class PredictedOrdsWriter {
  OutputStream& out;
  uint64_t start;
  std::span<const OrdColumnFormat::PredictedBlockInfo> plans;
  std::array<uint32_t, OrdColumnFormat::BLOCK_SIZE> block;
  uint32_t count = 0;
  std::vector<OrdColumnFormat::PredictedBlockInfo> infos;

  void flush() {
    if (count == 0) return;
    assert(plans.empty() || infos.size() < plans.size());
    auto info = plans.empty() ? OrdColumnFormat::planBlock(std::span<const uint32_t>(block.data(), count)).info
                              : plans[infos.size()];
    info.payloadOffset = out.size() - start;
    if (info.bits != 0) {
      LinearPack::Writer writer(out, info.bits);
      for (uint32_t i = 0; i < count; i++) {
        uint64_t residual = OrdColumnFormat::residual(info, i, block[i]);
        assert(residual <= LinearPack::mask32(info.bits));
        writer.append(residual);
      }
      writer.finish(false);  // blocks are contiguous; segment files reserve the pad
    }
    infos.push_back(info);
    count = 0;
  }

public:
  explicit PredictedOrdsWriter(OutputStream& out, std::span<const OrdColumnFormat::PredictedBlockInfo> plans = {})
      : out(out), start(out.size()), plans(plans) {}

  // Memory the writer holds for `values` ordinals beyond its fixed block.
  static uint64_t workspaceBytes(uint64_t values) { return OrdColumnFormat::metadataBytes(values); }

  void add(uint32_t ord) {
    block[count++] = ord;
    if (count == OrdColumnFormat::BLOCK_SIZE) flush();
  }

  // Writes the descriptors and returns the payload's length, where they start.
  uint64_t finish() {
    flush();
    assert(plans.empty() || infos.size() == plans.size());
    uint64_t payloadBytes = out.size() - start;
    for (const auto& info : infos) out.write(&info, sizeof(info));
    return payloadBytes;
  }
};

// Streams ordinals as OrdColumnFormat RUNS blocks: every block's run layout
// and packed run residuals, then one descriptor per block.
class RunOrdsWriter {
  OutputStream& out;
  uint64_t start;
  std::array<uint32_t, OrdColumnFormat::BLOCK_SIZE> block;
  uint32_t count = 0;
  std::vector<OrdColumnFormat::PredictedBlockInfo> infos;
  std::vector<char> layout;
  std::vector<uint32_t> runValues;

  void flush() {
    if (count == 0) return;
    std::span<const uint32_t> values(block.data(), count);
    auto info = OrdColumnFormat::planRuns(values);
    info.payloadOffset = out.size() - start;
    if (info.runs > 1) {
      layout.clear();
      BlockRuns::encode(values, layout, runValues);
      assert(runValues.size() == info.runs);
      out.write(layout.data(), layout.size());
      LinearPack::Writer writer(out, info.bits);
      for (uint32_t value : runValues) writer.append(value - (uint32_t)info.intercept);
      writer.finish(false);  // blocks are contiguous; segment files reserve the pad
    }
    infos.push_back(info);
    count = 0;
  }

public:
  explicit RunOrdsWriter(OutputStream& out) : out(out), start(out.size()) {}

  void add(uint32_t ord) {
    block[count++] = ord;
    if (count == OrdColumnFormat::BLOCK_SIZE) flush();
  }

  // Writes the descriptors and returns the payload's length, where they start.
  uint64_t finish() {
    flush();
    uint64_t payloadBytes = out.size() - start;
    out.write(infos.data(), infos.size() * sizeof(infos[0]));
    return payloadBytes;
  }
};

// The collector supplies doc runs; the disk codec supports arbitrary ord order.
template <class Collector>
class BasicOrdColWriter : public OrdColWriterSettings {
  MemPool& pool;
  PostingsWriter& postingsWriter;
  SpaceOrdinal space;
  int32_t flags;
  Collector& ords;
  u_ptr<MonoWriter> endValueRankWriter;
  PostingsWriter::OutputStreamPtr endValueRankOutput;

  bool declaredMultiValued() const {
    return (flags & FieldType::MULTI_VALUED) != 0;
  }

  template <class Acceptor>
  void forEachRankValue(Acceptor&& acceptor) const {
    for (int32_t slot = 0; slot < ords.size(); slot++) {
      ords.pushValues(slot, acceptor);
    }
  }

  template <class Acceptor>
  void forEachEncodedValue(field_parts::OrdIndexing indexing, std::span<const int32_t> rankToDoc,
                           Acceptor&& acceptor) const {
    if (indexing == field_parts::OrdIndexing::RANK) {
      forEachRankValue(acceptor);
      return;
    }

    assert(indexing == field_parts::OrdIndexing::DOC_ID);
    int32_t maxDoc = postingsWriter.getMaxDoc(space);
    if (rankToDoc.empty()) {
      assert(ords.size() == maxDoc);
      for (int32_t doc = 0; doc < maxDoc; doc++) {
        uint32_t ord = 0;
        int32_t count = 0;
        ords.pushValues(doc, [&](uint32_t value) {
          ord = value;
          count++;
        });
        assert(count <= 1);
        acceptor(ord);
      }
      return;
    }

    assert((int32_t)rankToDoc.size() == ords.size());
    int32_t slot = 0;
    for (int32_t doc = 0; doc < maxDoc; doc++) {
      if (slot < ords.size() && rankToDoc[slot] == doc) {
        uint32_t ord = 0;
        int32_t count = 0;
        ords.pushValues(slot, [&](uint32_t value) {
          ord = value;
          count++;
        });
        assert(count == 1);
        acceptor(ord);
        slot++;
      } else {
        acceptor(0);
      }
    }
    assert(slot == ords.size());
  }

  // The column's size in each block layout, descriptors included.
  struct BlockSizes {
    uint64_t predicted = 0;
    uint64_t runs = 0;
    uint64_t runCount = 0;
  };

  // Sizes both block layouts in one pass; `plans` gets every PREDICTED
  // descriptor, for writePredicted.
  BlockSizes blockSizes(field_parts::OrdIndexing indexing, std::span<const int32_t> rankToDoc,
                        std::vector<OrdColumnFormat::PredictedBlockInfo>& plans) const {
    BlockSizes sizes;
    std::array<uint32_t, OrdColumnFormat::BLOCK_SIZE> block;
    uint32_t count = 0;
    auto flush = [&]() {
      if (count == 0) return;
      std::span<const uint32_t> values(block.data(), count);
      auto plan = OrdColumnFormat::planBlock(values);
      sizes.predicted += sizeof(plan.info) + OrdColumnFormat::blockBytes(plan.info, count);
      plans.push_back(plan.info);
      auto runs = OrdColumnFormat::planRuns(values);
      sizes.runs += sizeof(runs) + OrdColumnFormat::blockBytes(runs, count);
      sizes.runCount += runs.runs;
      count = 0;
    };
    forEachEncodedValue(indexing, rankToDoc, [&](uint32_t ord) {
      block[count++] = ord;
      if (count == OrdColumnFormat::BLOCK_SIZE) flush();
    });
    flush();
    return sizes;
  }

  void writeDirect(OutputStream& out, field_parts::OrdIndexing indexing,
                   std::span<const int32_t> rankToDoc, uint8_t bits, uint32_t minOrdinal) const {
    LinearPack::Writer writer(out, bits);
    forEachEncodedValue(indexing, rankToDoc,
                        [&](uint32_t ord) { writer.append(ord - minOrdinal); });
    writer.finish(false);  // segment data files reserve SVB_OVERREAD_PAD
  }

  uint64_t writePredicted(OutputStream& out, field_parts::OrdIndexing indexing,
                          std::span<const int32_t> rankToDoc,
                          std::span<const OrdColumnFormat::PredictedBlockInfo> plans) const {
    PredictedOrdsWriter writer(out, plans);
    forEachEncodedValue(indexing, rankToDoc, [&](uint32_t ord) { writer.add(ord); });
    return writer.finish();
  }

public:
  BasicOrdColWriter(MemPool& pool, PostingsWriter& postingsWriter,
                    SpaceOrdinal space, int32_t flags, Collector& ords)
      : pool(pool), postingsWriter(postingsWriter), space(space), flags(flags), ords(ords) {
    assert(!ords.multiValued() || declaredMultiValued());
    if (ords.multiValued()) {
      endValueRankOutput = postingsWriter.getOutputStream();
      endValueRankWriter = pool.make_unique<MonoWriter>(pool, *endValueRankOutput);
    }
  }

  [[nodiscard]] WrittenColumn<field_parts::OrdColumn> finish(int64_t numTerms, std::span<const int32_t> rankToDoc = {}) {
    int32_t maxDoc = postingsWriter.getMaxDoc(space);
    int32_t nSlots = ords.size();
    assert(rankToDoc.empty() || (int32_t)rankToDoc.size() == nSlots);
    assert(numTerms >= 0 && numTerms <= INT32_MAX);
    bool multi = ords.multiValued();
    assert(!multi || declaredMultiValued());
    assert(multi == (endValueRankWriter != nullptr));
    int32_t docsWithField = ords.docsWithField();
    if (!docsWithField) return {};

    int64_t numValues = 0;
    for (int32_t slot = 0; slot < nSlots; slot++) {
      int64_t before = numValues;
      ords.pushValues(slot, [&](uint32_t ord) {
        assert(ord <= INT32_MAX);
        numValues++;
      });
      if (numValues != before && endValueRankWriter) {
        endValueRankWriter->addInt64(numValues);
      }
    }

    field_parts::OrdIndexing indexing = !multi && useDocIdIndexing(docsWithField, maxDoc)
        ? field_parts::OrdIndexing::DOC_ID : field_parts::OrdIndexing::RANK;
    uint32_t minOrdinal = field_parts::OrdColumn::minOrdinal(indexing, docsWithField == maxDoc);
    uint8_t bits = OrdColumnFormat::directWidth(numTerms, minOrdinal);
    auto encodedValues = field_parts::OrdColumn::encodedCount(indexing, maxDoc, numValues);
    uint64_t directSize = (uint64_t)OrdColumnFormat::directBytes(encodedValues, bits);
    std::vector<OrdColumnFormat::PredictedBlockInfo> plans;
    BlockSizes sizes = blockSizes(indexing, rankToDoc, plans);

    FormatOverride override = formatOverride.load();
    bool predicted = override == FormatOverride::PREDICTED ||
        (override == FormatOverride::AUTO && sizes.predicted <= directSize / 2 &&
         directSize >= sizes.predicted + 4096);
    bool runs = override == FormatOverride::RUNS ||
        (override == FormatOverride::AUTO &&
         OrdColumnFormat::preferRuns(encodedValues, sizes.runCount, sizes.runs,
                                     predicted ? sizes.predicted : directSize));
    if (runs) predicted = false;

    auto output = postingsWriter.getOutputStream();
    OutputStream& out = *output;
    uint64_t start = out.size();
    std::optional<uint64_t> payloadBytes;
    if (runs) {
      RunOrdsWriter writer(out);
      forEachEncodedValue(indexing, rankToDoc, [&](uint32_t ord) { writer.add(ord); });
      payloadBytes = writer.finish();
    } else if (predicted) {
      payloadBytes = writePredicted(out, indexing, rankToDoc, plans);
    } else {
      writeDirect(out, indexing, rankToDoc, bits, minOrdinal);
    }

    field_parts::Slice endValueRanks;
    if (endValueRankWriter) {
      endValueRanks = endValueRankWriter->finish(postingsWriter, std::move(endValueRankOutput));
      endValueRankWriter.reset();
    }

    WrittenPresence presence{docsWithField, {}};
    if (docsWithField != maxDoc) {
      auto guard = pool.rewindScopeGuard();
      PresenceWriter docsWriter(pool, postingsWriter, space);
      for (int32_t slot = 0; slot < nSlots; slot++) {
        if (ords.hasValues(slot)) {
          docsWriter.startDoc(rankToDoc.empty() ? slot : rankToDoc[slot]);
        }
      }
      presence = docsWriter.finish();
    }
    auto slice = postingsWriter.finishStream(std::move(output));
    auto mode = runs ? field_parts::OrdMode::RUNS
        : predicted ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT;
    auto valuesBytes = payloadBytes.value_or(directSize);
    if (payloadBytes) {
      assert(slice.bytes - start - valuesBytes == OrdColumnFormat::metadataBytes(encodedValues));
    }
    return {field_parts::OrdColumn{slice.location.addOffset(start), valuesBytes, mode, indexing},
            numValues, presence, endValueRanks, {}, {}};
  }
};

using OrdColWriter = BasicOrdColWriter<OrdCollector>;

} // namespace luxir
