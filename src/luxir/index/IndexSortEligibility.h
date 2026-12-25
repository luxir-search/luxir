// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <functional>
#include <stdexcept>
#include "luxir/schema/IndexSort.h"

namespace luxir {
class SegmentCore;
class LiveDocs;
class PostingsReader;
class DecodedFieldRecord;

// Propagate inspection failures through private output cleanup without losing
// their original error kind or treating the source generations as unmergeable.
enum class MergeReadOrigin { NONE, INPUT, PRIVATE_OUTPUT };

struct MergeInspectionFailure {
  MergeReadOrigin origin;
  std::exception_ptr cause;
};

template<class Read>
decltype(auto) inspectMergeRead(MergeReadOrigin origin, Read&& read) {
  try {
    return read();
  } catch (...) {
    throw MergeInspectionFailure{origin, std::current_exception()};
  }
}

class IndexSortViolation : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

bool hasLiveFieldValue(PostingsReader& reader, const DecodedFieldRecord& field, int32_t numLive,
                       std::function_ref<bool(int32_t)> isLive);

// Captured physical rows only. Bit k records a surviving value of key k.
struct IndexSortEligibility {
  size_t prefix = 0;
  unsigned populated = 0;
  bool survivingChildren = false;
};

IndexSortEligibility classifyIndexSort(SegmentCore& core, int32_t numLive, const IndexSortSpec& spec,
                                      std::function_ref<const LiveDocs&()> live);

} // namespace luxir
