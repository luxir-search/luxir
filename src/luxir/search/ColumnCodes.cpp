// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ColumnCodes.h"

#include <algorithm>
#include <cmath>

#include "luxir/reader/IntColReader.h"
#include "luxir/search/SegmentTableCache.inl"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/Signal.h"

namespace luxir {

namespace {

// So many values at even distances tell where the codes begin.
constexpr int32_t SAMPLE = 1 << 17;

using Context = SegmentTableCache<ColumnCodesPolicy>::BuildContext;

// Calls fn(doc, least, largest) for each document that has a value. False if
// the build was cancelled.
template <class Fn>
bool forValues(Context& context, IntColReader& column, Fn&& fn) {
  IntColReader::BulkIterator docs(column);
  auto& values = docs.values();
  const bool many = column.multiValued();
  for (int32_t doc; (doc = docs.next()) != IntColReader::ENDDOC;) {
    if (docs.rank() % 65536 == 0 && context.cancelled()) return false;
    if (!many) {
      int64_t value = values.valueAt(docs.rank());
      fn(doc, value, value);
      continue;
    }
    auto [from, to] = column.getStartEndValueRank(docs.rank());
    if (from == to) continue;
    int64_t least = values.valueAt(from), largest = least;
    for (int64_t rank = from + 1; rank < to; rank++) {
      int64_t value = values.valueAt(rank);
      least = std::min(least, value);
      largest = std::max(largest, value);
    }
    fn(doc, least, largest);
  }
  return true;
}

// The first value of each code but the lowest. Counted from the nearer end,
// the next code begins a constant factor further on. So for any limit of an
// ascending or a descending function there are only by a small share more
// documents whose code may pass it than there are that do.
std::vector<int64_t> firstValues(std::vector<int64_t>& sample) {
  std::ranges::sort(sample);
  constexpr int HALF = (int)(ColumnCodes::MOST - 2) / 2;
  size_t half = sample.size() / 2;
  double octaves = std::log2(std::max(2.0, (double)half));
  std::vector<int64_t> firsts;
  for (int i = 0; i < HALF; i++) {
    auto at = (size_t)std::exp2(octaves * i / HALF);
    if (at > half) break;
    firsts.push_back(sample[std::min(at, sample.size() - 1)]);
    firsts.push_back(sample[sample.size() - at]);
  }
  std::ranges::sort(firsts);
  firsts.erase(std::ranges::unique(firsts).begin(), firsts.end());
  return firsts;
}

} // namespace

SegmentTableSize ColumnCodesPolicy::estimatedBytes(const DecodedFieldRecord& field, int32_t maxDoc) {
  uint64_t ready = Context::tableOverhead + (uint64_t)maxDoc + ColumnCodes::MOST * sizeof(ColumnCodes::Values);
  uint64_t sample = (uint64_t)std::min(field.docsWithField, 2 * SAMPLE);
  return {ready, ready + sample * sizeof(int64_t)};
}

auto ColumnCodesPolicy::build(Context& context, PostingsReader& postings, const DecodedFieldRecord& field, int64_t)
    -> Context::Result {
  if (context.cancelled()) return {};
  auto size = estimatedBytes(field, postings.maxDoc());
  auto bytes = context.reserve(size);
  if (!bytes) return {};
  Signal::emit("columnCodesBuild");
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  IntColReader column(postings, field);

  std::vector<int64_t> sample;
  int32_t step = std::max(1, field.docsWithField / SAMPLE);
  sample.reserve((size_t)field.docsWithField / (size_t)step + 1);
  int32_t seen = 0;
  if (!forValues(context, column, [&](int32_t, int64_t, int64_t largest) {
        if (seen++ % step == 0) sample.push_back(largest);
      })) return {};
  if (sample.empty()) return {};
  auto firsts = firstValues(sample);
  sample = {};

  ColumnCodes made;
  made.values.resize(firsts.size() + 1);
  made.codes.resize((size_t)postings.maxDoc(), (uint8_t)made.values.size());
  if (!forValues(context, column, [&](int32_t doc, int64_t least, int64_t largest) {
        auto code = (size_t)(std::ranges::upper_bound(firsts, largest) - firsts.begin());
        made.codes[(size_t)doc] = (uint8_t)code;
        auto& values = made.values[code];
        values.min = std::min(values.min, least);
        values.max = std::max(values.max, largest);
      })) return {};
  context.shrink(*bytes, size.ready);
  return context.finish(std::move(made), std::move(*bytes));
}

const ColumnCodes* ColumnCodesSearch::find(const IndexReader& reader, const Segment& segment,
                                           const DecodedFieldRecord& field, double scored) {
  auto* fields = reader.columnCodes();
  if (fields == nullptr || fields->settings().limit() == 0 || !fields->settings().eligible(field)) return nullptr;
  return search.find(*fields, reader, segment, field, scored);
}

template class SegmentTableCache<ColumnCodesPolicy>;
template class SegmentTableFields<ColumnCodesPolicy>;
template class SegmentTableSearch<ColumnCodesPolicy>;

} // namespace luxir
