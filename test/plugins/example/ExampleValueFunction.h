// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "luxir/reader/IntColReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/schema/Schema.h"
#include "luxir/value/PluginValueFunction.h"

namespace example {

// What the abs_diff pruner did, for the tests.
struct AbsDiffStats {
  // Docs competitiveDocs proved could not enter the heap.
  static inline std::atomic<int64_t> skippedDocs{0};
  // Candidate sets read from a points index.
  static inline std::atomic<int64_t> builds{0};
  // Test-only: what competitiveDocs answers instead of its own answer.
  // MALFORMED is a run that starts before `from` and holds no doc; NO_HINT
  // is an empty run at `from`; LATER asks again 7 docs on; UNSUPPORTED has
  // nothing for the segment.
  enum class Answer { OWN, MALFORMED, NO_HINT, LATER, UNSUPPORTED };
  static inline std::atomic<Answer> answer{Answer::OWN};
  // Segments seedWindows answered with windows in round 0, the later rounds
  // it answered, and the windows it offered in all rounds.
  static inline std::atomic<int64_t> seededSegments{0};
  static inline std::atomic<int64_t> seedRounds{0};
  static inline std::atomic<int64_t> seedWindows{0};
  // Test-only: what seedWindows answers. NONE offers none; MALFORMED adds
  // unsorted, overlapping, empty and out-of-range windows to its own;
  // OVERLAP offers, in a later round, the earlier rounds' leaves again with
  // the new ring.
  enum class SeedAnswer { OWN, NONE, MALFORMED, OVERLAP };
  static inline std::atomic<SeedAnswer> seedAnswer{SeedAnswer::OWN};
};

inline int64_t absDiff(int64_t value, int64_t center) {
  __int128 d = (__int128)value - center;
  if (d < 0) d = -d;
  return d > std::numeric_limits<int64_t>::max() ? std::numeric_limits<int64_t>::max() : (int64_t)d;
}

// abs_diff over one segment: |x - center| of an INT column, the nearest of a
// multi-valued doc's values under MIN, the farthest under MAX. Lives in the
// segment's pool, so it holds only trivially destructible state.
class AbsDiffBinding final : public luxir::PluginValueBinding {
  int64_t center;
  luxir::ValueCallMode mode;
  std::optional<luxir::IntColReader> column;
  std::optional<luxir::IntColReader::SparseIterator> iter;

public:
  AbsDiffBinding(int64_t center, luxir::ValueCallMode mode, luxir::IndexReader::Segment& segment,
                 const luxir::DecodedFieldRecord* info)
      : center(center), mode(mode) {
    if (info == nullptr || info->numberColumn() == nullptr) return;
    column.emplace(segment.postingsReader(), *info);
    iter.emplace(*column);
  }

  luxir::ValueResult evalPoint(int32_t doc) override {
    auto missing = luxir::ValueResult::missing(luxir::ValueType::INT64);
    if (!iter) return missing;
    if (iter->docId() >= doc) iter->reset();
    if (iter->advance(doc) != doc) return missing;
    if (!column->multiValued()) return luxir::ValueResult::integer(absDiff(iter->value(), center));
    auto [start, end] = column->getStartEndValueRank(iter->rank());
    int64_t out = absDiff(iter->values().valueAt(start), center);
    for (int64_t rank = start + 1; rank < end; rank++) {
      int64_t next = absDiff(iter->values().valueAt(rank), center);
      out = mode == luxir::ValueCallMode::MAX ? std::max(out, next) : std::min(out, next);
    }
    return luxir::ValueResult::integer(out);
  }

  std::optional<luxir::ValueBounds> bounds() const override {
    return luxir::ValueBounds::integerRange(0, std::numeric_limits<int64_t>::max(), true);
  }
};

// Where an ascending sort on the nearest value finds its competitive docs:
// within the bottom's distance of the center, which the field's points index
// lists. It offers them through competitiveDocs once the leaves holding them
// are few against the docs the query would still produce, and reads them again each time the
// bottom distance halves. Before the sweep it offers the docs of the points
// nearest the center as seed windows, so the bottom is near its final
// distance from the first consult whatever the doc order.
class AbsDiffPruner final : public luxir::SortKeyPruner {
  luxir::IndexReader::FieldSegments fields;
  int64_t center;
  std::optional<luxir::PointsReader> points;
  int32_t maxDoc = 0;
  // The segment's docs within builtRadius of the center, ascending.
  std::vector<int32_t> candidates;
  int64_t builtRadius = -1;
  // The points index leaves seedWindows offered in this segment so far.
  int64_t seedFirstLeaf = 0;
  int64_t seedPastLeaf = 0;

  static int64_t saturatingAdd(int64_t a, int64_t b) {
    __int128 sum = (__int128)a + b;
    return (int64_t)std::clamp<__int128>(sum, std::numeric_limits<int64_t>::min(),
                                         std::numeric_limits<int64_t>::max());
  }

  // The first leaf whose largest value reaches the center.
  int64_t centerLeaf() const {
    int64_t lo = 0;
    int64_t hi = points->leafCount();
    while (lo < hi) {
      int64_t mid = lo + (hi - lo) / 2;
      if (points->leafMax((uint32_t)mid) < center) lo = mid + 1;
      else hi = mid;
    }
    return std::min<int64_t>(lo, (int64_t)points->leafCount() - 1);
  }

public:
  AbsDiffPruner(luxir::IndexReader::FieldSegments fields, int64_t center) : fields(fields), center(center) {}

  void setSegment(const luxir::IndexReader::Segment& segment) override {
    const auto* info = fields.at(segment);
    points.reset();
    candidates.clear();
    builtRadius = -1;
    seedFirstLeaf = seedPastLeaf = 0;
    maxDoc = segment.maxDoc();
    if (info != nullptr && info->points() != nullptr) points.emplace(segment.postingsReader(), *info);
    if (points && points->leafCount() == 0) points.reset();
  }

  std::optional<luxir::DocIdRun> competitiveDocs(const luxir::ValueResult& bottom, int32_t from,
                                               int64_t sourceDocs) override {
    if (!points) return std::nullopt;
    switch (AbsDiffStats::answer.load()) {
      case AbsDiffStats::Answer::OWN: break;
      case AbsDiffStats::Answer::MALFORMED: {
        int32_t before = std::max(0, from - 3);
        return luxir::DocIdRun{before, before};
      }
      case AbsDiffStats::Answer::NO_HINT: return luxir::DocIdRun{from, from};
      case AbsDiffStats::Answer::LATER: return luxir::DocIdRun{from, std::min(from + 7, maxDoc)};
      case AbsDiffStats::Answer::UNSUPPORTED: return std::nullopt;
    }
    int64_t radius = bottom.intValue;
    if (builtRadius < 0 || (radius < builtRadius && radius <= builtRadius / 2)) {
      int64_t lo = saturatingAdd(center, -radius);
      int64_t hi = saturatingAdd(center, radius);
      auto fence = points->fenceRange(lo, hi);
      int64_t inFence = fence.empty ? 0 : (int64_t)(fence.endOrdinal - fence.firstOrdinal);
      // The fence counts whole leaves, so this is the leaves' share.
      if (inFence * 2 <= sourceDocs) {
        candidates.clear();
        points->forEachRangeDoc(lo, hi, [&](int32_t doc) { candidates.push_back(doc); });
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        builtRadius = radius;
        AbsDiffStats::builds++;
      } else if (builtRadius < 0) {
        // Ask again once a few hundred more docs have tightened the bottom.
        return luxir::DocIdRun{from, (int32_t)std::min<int64_t>((int64_t)from + 256, maxDoc)};
      }
    }
    auto it = std::lower_bound(candidates.begin(), candidates.end(), from);
    if (it == candidates.end()) {
      AbsDiffStats::skippedDocs += std::max(0, maxDoc - from);
      return luxir::DocIdRun{luxir::PostingsReader::END, luxir::PostingsReader::END};
    }
    AbsDiffStats::skippedDocs += *it - from;
    luxir::DocIdRun run{*it, *it + 1};
    while (++it != candidates.end() && *it == run.end) run.end++;
    return run;
  }

  bool offersSeedWindows() const override { return points.has_value(); }

  // The docs of the points index leaves holding the points nearest the
  // center: in round 0, enough points for the heap's matches at the query's
  // density. When those left the heap short (the query is sparser near the
  // center than overall), each later round widens the leaves offered so far
  // by matches / collected, at least doubling them, and offers the new ring.
  void seedWindows(const SeedRequest& request, std::vector<luxir::DocIdRun>& out) override {
    if (!points || AbsDiffStats::seedAnswer.load() == AbsDiffStats::SeedAnswer::NONE) return;
    int64_t perLeaf = points->maxPointsPerLeaf();
    int64_t leaves = points->leafCount();
    int64_t firstLeaf = 0;
    int64_t pastLeaf = 0;
    if (request.round == 0) {
      int64_t density = std::max<int64_t>(1, request.sourceDocs);
      int64_t want = (int64_t)std::min<__int128>(
          (__int128)points->pointCount(), std::max<__int128>(1, (__int128)request.matches * maxDoc / density));
      int64_t half = want / perLeaf + 1;
      int64_t mid = centerLeaf();
      firstLeaf = std::max<int64_t>(0, mid - half);
      pastLeaf = std::min(leaves, mid + half + 1);
    } else {
      int64_t width = seedPastLeaf - seedFirstLeaf;
      int64_t grown = (int64_t)std::min<__int128>(
          leaves, std::max<__int128>(2 * (__int128)width,
                                     (__int128)width * request.matches / std::max<int64_t>(1, request.collected)));
      // Split the growth around the leaves offered so far, the rest of it to
      // one side where the other ends.
      int64_t add = grown - width;
      int64_t left = std::min(seedFirstLeaf, add / 2);
      int64_t right = std::min(leaves - seedPastLeaf, add - left);
      left = std::min(seedFirstLeaf, add - right);
      firstLeaf = seedFirstLeaf - left;
      pastLeaf = seedPastLeaf + right;
      if (left == 0 && right == 0) return;
    }
    std::vector<int32_t> docs;
    auto addLeaves = [&](int64_t from, int64_t past) {
      for (int64_t leaf = from; leaf < past; leaf++) {
        for (const auto& point : points->decodeLeaf((uint32_t)leaf)) docs.push_back(point.docid);
      }
    };
    if (request.round == 0 || AbsDiffStats::seedAnswer.load() == AbsDiffStats::SeedAnswer::OVERLAP) {
      addLeaves(firstLeaf, pastLeaf);
    } else {
      addLeaves(firstLeaf, seedFirstLeaf);
      addLeaves(seedPastLeaf, pastLeaf);
    }
    seedFirstLeaf = firstLeaf;
    seedPastLeaf = pastLeaf;
    std::sort(docs.begin(), docs.end());
    docs.erase(std::unique(docs.begin(), docs.end()), docs.end());
    size_t first = out.size();
    for (int32_t doc : docs) {
      if (out.size() > first && out.back().end == doc) out.back().end++;
      else out.push_back({doc, doc + 1});
    }
    if (AbsDiffStats::seedAnswer.load() == AbsDiffStats::SeedAnswer::MALFORMED) {
      std::reverse(out.begin(), out.end());
      size_t own = out.size();
      for (size_t i = 0; i < own; i++) out.push_back({out[i].begin - 2, out[i].end + 1});
      out.push_back({-5, 3});
      out.push_back({maxDoc - 2, maxDoc + 100});
      out.push_back({std::numeric_limits<int32_t>::max() - 1, std::numeric_limits<int32_t>::max()});
      out.push_back({7, 7});
      out.push_back({20, 10});
    }
    if (request.round == 0) AbsDiffStats::seededSegments++;
    else AbsDiffStats::seedRounds++;
    AbsDiffStats::seedWindows += (int64_t)out.size();
  }
};

class AbsDiffCall final : public luxir::PluginValueCall {
  std::string field;
  int64_t center;
  luxir::ValueCallMode mode;

public:
  AbsDiffCall(std::string field, int64_t center, luxir::ValueCallMode mode)
      : field(std::move(field)), center(center), mode(mode) {}

  luxir::ValueType resolve() const override { return luxir::ValueType::INT64; }

  luxir::PluginValueBinding* bind(luxir::IndexReader::Segment& segment, luxir::MemPool& pool) const override {
    return pool.make<AbsDiffBinding>(center, mode, segment, segment.postingsReader().fieldInfo(field));
  }

  // Only the nearest value ascending prunes: the points within the bottom's
  // distance of the center hold every doc that can still enter.
  std::unique_ptr<luxir::SortKeyPruner> createPruner(luxir::IndexReader& reader,
                                                     const luxir::SortKeyPruneRequest& request) const override {
    if (request.descending || mode == luxir::ValueCallMode::MAX) return nullptr;
    return std::make_unique<AbsDiffPruner>(reader.field(field), center);
  }
};

// abs_diff(field, center): the distance of an INT field from an integer (a
// literal or an integer $variable); min() and max() (or a sort's mode) select
// the nearest or farthest value of a multi-valued field.
class AbsDiffFunction final : public luxir::PluginValueFunction {
public:
  const luxir::PluginValueCall* make(luxir::ValueCallContext& ctx) const override {
    ctx.arity(2, 2);
    const auto& field = ctx.field(0);
    auto& type = *field.fieldType;
    if (type.type() != luxir::FieldType::INT || !type.hasColumn()) {
      ctx.fail(fmt::format("abs_diff() field '{}' must be an INT field with column values", field.logicalName));
    }
    if (type.multiValued() && ctx.mode == luxir::ValueCallMode::SINGLE) {
      ctx.fail(fmt::format("abs_diff() over multi-valued field '{}' needs min() or max()", field.logicalName));
    }
    int64_t center = ctx.integer(1);
    ctx.note(fmt::format("value: abs_diff({}, {})", field.physicalName, center));
    return ctx.create<AbsDiffCall>(field.physicalName, center, ctx.mode);
  }
};

// label_len(field, "label"): the length of a string label passed as an
// argument plus the field's INT value, to exercise string arguments.
class LabelLenCall final : public luxir::PluginValueCall {
  std::string field;
  int64_t length;

  class Binding final : public luxir::PluginValueBinding {
    int64_t length;
    std::optional<luxir::IntColReader> column;
    std::optional<luxir::IntColReader::SparseIterator> iter;

  public:
    Binding(int64_t length, luxir::IndexReader::Segment& segment, const luxir::DecodedFieldRecord* info)
        : length(length) {
      if (info == nullptr || info->numberColumn() == nullptr) return;
      column.emplace(segment.postingsReader(), *info);
      iter.emplace(*column);
    }
    luxir::ValueResult evalPoint(int32_t doc) override {
      if (!iter) return luxir::ValueResult::missing(luxir::ValueType::INT64);
      if (iter->docId() >= doc) iter->reset();
      if (iter->advance(doc) != doc) return luxir::ValueResult::missing(luxir::ValueType::INT64);
      return luxir::ValueResult::integer(iter->value() + length);
    }
  };

public:
  LabelLenCall(std::string field, int64_t length) : field(std::move(field)), length(length) {}
  luxir::ValueType resolve() const override { return luxir::ValueType::INT64; }
  luxir::PluginValueBinding* bind(luxir::IndexReader::Segment& segment, luxir::MemPool& pool) const override {
    return pool.make<Binding>(length, segment, segment.postingsReader().fieldInfo(field));
  }
};

class LabelLenFunction final : public luxir::PluginValueFunction {
public:
  const luxir::PluginValueCall* make(luxir::ValueCallContext& ctx) const override {
    ctx.arity(2, 2);
    const auto& field = ctx.field(0);
    if (field.fieldType->type() != luxir::FieldType::INT || field.fieldType->multiValued()) {
      ctx.fail("label_len() field must be a single-valued INT field");
    }
    return ctx.create<LabelLenCall>(field.physicalName, (int64_t)ctx.string(1).size());
  }
};

}  // namespace example
