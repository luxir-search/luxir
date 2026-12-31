// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The retrieved value of a plugin-typed field: its type's project() over the
// column values of the outputs it reads.

#include "luxir/search/EmitDocs.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/StrColReader.h"

namespace luxir {

namespace {

// One output's values for a run of ascending documents, into column `c` of
// the run's OutputValues rows.
void readOutput(IndexReader& reader, IndexReader::Segment& segment, std::string_view name,
                FieldType& type, std::span<const int32_t> docids, std::span<api::Val> values, size_t stride,
                size_t c, std::pmr::memory_resource& mr) {
  auto* found = reader.field(name).at(segment);
  if (!found) return;
  const auto& info = *found;
  if (FieldType::isNumericColumn(type.type())) {
    if (!info.numberColumn()) return;
    IntColReader column(segment.postingsReader(), info);
    IntColReader::Iterator iter(column);
    for (size_t k = 0; k < docids.size(); k++) {
      // advance() takes only a target past the current doc.
      if (iter.docId() < docids[k]) iter.advance(docids[k]);
      if (iter.docId() != docids[k]) continue;
      auto& out = values[k * stride + c];
      if (!column.multiValued()) {
        out.kind = iter.value<false>();
        continue;
      }
      auto [start, end] = column.getStartEndValueRank(iter.rank());
      api::ArrInt arr;
      auto* ints = api::build::allocArray(arr.v, (size_t)(end - start), mr);
      for (int64_t r = start; r < end; r++) ints[r - start] = iter.values().valueAt(r);
      out.kind = arr;
    }
    return;
  }
  if (!info.bytesColumn()) return;
  // Over a cached file only the pages of the documents asked for are pinned:
  // the column of a large value type outgrows the cache.
  ColumnRange window;
  bool cached = segment.postingsReader().core().isCached(info.bytesColumn()->values);
  StrColReader column(segment.postingsReader(), info, cached ? &window : nullptr);
  StrColReader::DocIterator iter(column);
  // The view lasts until the next read, so each value is copied as it is read.
  auto value = [&](int64_t rank) { return api::build::arenaStr(mr, column.stringAt(column.entryOf(rank))); };
  for (size_t k = 0; k < docids.size(); k++) {
    if (iter.docId() < docids[k]) iter.advance(docids[k]);
    if (iter.docId() != docids[k]) continue;
    auto& out = values[k * stride + c];
    if (!column.multiValued()) {
      out.kind = value(iter.rank());
      continue;
    }
    auto [start, end] = iter.valueRange();
    api::ArrStr arr;
    auto* strs = api::build::allocArray(arr.v, (size_t)(end - start), mr);
    for (int64_t r = start; r < end; r++) strs[r - start] = value(r);
    out.kind = arr;
  }
}

}  // namespace

ExtraColumn pluginProjectionColumn(std::string_view outputKey, const ResolvedFieldHandle& field, IndexReader& reader) {
  // The schema, and so the type, outlive the request's emission.
  auto plugin = field.owner->plugin;
  std::vector<std::pair<std::string, FieldType*>> outputs;
  for (const auto& label : plugin->registered->type->projects) {
    outputs.emplace_back(field.physicalName + "__" + label, field.owner->variants.at(label).get());
  }
  return {outputKey, {}, [plugin, outputs = std::move(outputs), &reader](SearchResponse&,
      std::span<const segdoc> docs, std::span<const uint32_t> rows, std::span<const float>,
      std::span<api::Val> values, RequestMemResource& mr) {
    if (rows.empty()) return;
    const auto& type = *plugin->registered->type;
    auto& segment = reader.segments()[(size_t)docs[rows[0]].segment()];
    std::vector<int32_t> docids;
    docids.reserve(rows.size());
    for (auto row : rows) docids.push_back(docs[row].docId());
    size_t stride = outputs.size();
    std::vector<api::Val> read(rows.size() * stride);
    for (size_t c = 0; c < stride; c++) {
      readOutput(reader, segment, outputs[c].first, *outputs[c].second, docids, read, stride, c, mr);
    }
    for (size_t k = 0; k < rows.size(); k++) {
      std::span<const api::Val> doc(read.data() + k * stride, stride);
      if (std::ranges::all_of(doc, [](const api::Val& v) { return v.isNull(); })) continue;
      type.project(OutputValues{doc}, values[rows[k]], mr);
    }
  }};
}

}  // namespace luxir
