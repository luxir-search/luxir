// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "luxir/search/IndexReader.h"

namespace luxir {

class SearchRequest;

// What execution is about to read of the numeric fields of an index's
// segments, read together before the per-segment work starts, so that the
// per-segment readers find it held instead of waiting on one segment after
// another. Best effort: whatever is left out or fails here is read, and
// reported, on demand. Parts that are resident or addressed directly cost no
// read.
class NumericReadAhead {
public:
  using Edge = std::function_ref<bool(int64_t)>;
  // Calls its argument with ascending values until it returns false.
  using Edges = std::function<void(Edge)>;

private:
  struct Column {
    size_t segment;
    const DecodedFieldRecord* info;
    bool operator==(const Column&) const = default;
  };
  struct Cuts {
    Column column;
    Edges edges;
  };
  IndexReader& reader;
  std::vector<Column> columns;
  std::vector<Cuts> cuts;
  const bool enabled;

  // Edges looked at in one segment. A finer grid cuts most leaves anyway: past
  // this many, all the leaves that follow are read.
  static constexpr int64_t MAX_EDGES = 4096;

  void readCutLeaves(ReadScope& scope);

public:
  NumericReadAhead(SearchRequest& req, IndexReader& reader);

  // Whether adding anything can lead to a read. False for direct images, and
  // under a request pin limit, where holding every segment's parts at once
  // could refuse a read that would fit on its own.
  explicit operator bool() const { return enabled; }

  // A column read whole in a segment. A null record is a segment without it.
  void column(size_t segment, const DecodedFieldRecord* info);
  // The points a segment's values are counted from between `edges`: the
  // directory, and the leaves an edge cuts. `edges` is called later, within read().
  void pointsBetween(size_t segment, const DecodedFieldRecord& info, Edges edges);
  void read();
};

} // namespace luxir
