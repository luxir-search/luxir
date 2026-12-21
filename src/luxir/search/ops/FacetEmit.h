// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <boost/unordered/unordered_flat_map.hpp>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/search/ValueOutput.h"
#include "SearchOp.h"  // build:: alias + luxir::api types (via SearchRequest.h)

namespace luxir {

template<typename Key, typename Payload = std::monostate>
struct FacetCandidate {
  Key key;
  int64_t count;
  // A count-only facet carries no payload, and the empty member must not cost
  // it anything: with monostate padded to a member the candidate is 24 bytes,
  // which makes every `regular.size()` in the selection loop a division.
  [[no_unique_address]] Payload payload;
};

template<typename Key, typename Payload = std::monostate>
struct FinalizedFacetBucket {
  std::optional<Key> key;
  int64_t count = 0;
  std::optional<Payload> payload;
  size_t pinIndex = std::numeric_limits<size_t>::max();
  // A selected value appended after the ordinary page.
  bool appended = false;

  bool pinned() const {
    return pinIndex != std::numeric_limits<size_t>::max();
  }
};

// Bounded selection of a facet's ordinary page. The finalizer knows nothing
// about selected values: it sees every counted key exactly once and spends one
// comparison on it. Pins are reconciled against the finished page by
// mergePinnedBuckets below, which costs the caller nothing when none are set.
template<typename Key, typename Payload, typename Better>
class FieldBucketFinalizer {
  using Candidate = FacetCandidate<Key, Payload>;
  using Final = FinalizedFacetBucket<Key, Payload>;

  std::vector<Candidate> regular;
  [[no_unique_address]] Better better;
  int64_t minCount;
  size_t offset;
  size_t retain;
  bool bounded;

public:
  FieldBucketFinalizer(int64_t minCount, int64_t offset, int64_t limit,
                       Better better) :
      better(std::move(better)), minCount(minCount),
      offset(offset < 0 ? 0 : (size_t)offset), retain(0),
      bounded(limit >= 0) {
    if (bounded) {
      uint64_t requested = (uint64_t)this->offset + (uint64_t)limit;
      retain = requested > std::numeric_limits<size_t>::max()
          ? std::numeric_limits<size_t>::max() : (size_t)requested;
      regular.reserve(std::min<size_t>(retain, 64));
    }
  }

  void add(Candidate candidate) {
    if (minCount != -1 && candidate.count < minCount) return;
    if (!bounded) {
      regular.push_back(std::move(candidate));
    } else if (regular.size() < retain) {
      regular.push_back(std::move(candidate));
      std::push_heap(regular.begin(), regular.end(), better);
    } else if (retain != 0 && better(candidate, regular.front())) {
      std::pop_heap(regular.begin(), regular.end(), better);
      regular.back() = std::move(candidate);
      std::push_heap(regular.begin(), regular.end(), better);
    }
  }

  // Selection over a whole range, for a caller that produces its candidates one
  // at a time. mincount and the retained page size are fixed for the request,
  // but a per-candidate add() cannot hold them in registers - push_heap writes
  // through the same vector those members sit beside, so each key reloads them.
  template<typename It, typename ToCandidate>
  void addRange(It first, It last, ToCandidate toCandidate) {
    const int64_t min = minCount;
    const size_t keep = retain;
    if (!bounded || keep == 0) {
      for (It it = first; it != last; ++it) add(toCandidate(*it));
      return;
    }
    for (It it = first; it != last; ++it) {
      Candidate candidate = toCandidate(*it);
      if (min != -1 && candidate.count < min) continue;
      if (regular.size() < keep) {
        regular.push_back(candidate);
        std::push_heap(regular.begin(), regular.end(), better);
      } else if (better(candidate, regular.front())) {
        std::pop_heap(regular.begin(), regular.end(), better);
        regular.back() = candidate;
        std::push_heap(regular.begin(), regular.end(), better);
      }
    }
  }

  bool needsCandidates() const {
    return !bounded || retain != 0;
  }

  // Once the bounded page is full, the retained candidate a newcomer must be
  // better than to enter it; null while the page can still grow or when it is
  // unbounded.
  const Candidate* worst() const {
    return bounded && retain != 0 && regular.size() == retain
        ? &regular.front() : nullptr;
  }

  std::vector<Final> finish() {
    std::sort(regular.begin(), regular.end(), better);
    size_t begin = std::min(offset, regular.size());
    std::vector<Final> out;
    out.reserve(regular.size() - begin);
    for (size_t i = begin; i < regular.size(); i++) {
      auto& bucket = regular[i];
      out.push_back({
          .key = std::move(bucket.key),
          .count = bucket.count,
          .payload = std::move(bucket.payload),
      });
    }
    return out;
  }
};

// What a selected value is worth once the page is known: the count (and
// payload) the caller recovered for it by point lookup, for the pins the page
// does not already hold.
template<typename Payload = std::monostate>
struct PinnedBucketValue {
  int64_t count = 0;
  std::optional<Payload> payload;
};

// Selected values merge into the natural page: one the page already holds is
// marked in place, one it does not hold is appended with the value looked up
// for it. The page is at most `limit` buckets and pins are few, so this is a
// scan over the result rather than anything the selection loop has to carry.
template<typename Key, typename Payload>
void mergePinnedBuckets(
    std::vector<FinalizedFacetBucket<Key, Payload>>& page,
    std::span<const std::optional<Key>> pinKeys,
    std::span<const PinnedBucketValue<Payload>> pinValues) {
  if (pinKeys.empty()) return;
  assert(pinKeys.size() == pinValues.size());
  for (size_t i = 0; i < pinKeys.size(); i++) {
    bool covered = false;
    if (pinKeys[i].has_value()) {
      for (auto& bucket : page) {
        if (bucket.key.has_value() && *bucket.key == *pinKeys[i]) {
          bucket.pinIndex = i;
          covered = true;
          break;
        }
      }
    }
    if (covered) continue;
    page.push_back({
        .key = pinKeys[i],
        .count = pinValues[i].count,
        .payload = pinValues[i].payload,
        .pinIndex = i,
        .appended = true,
    });
  }
}

// TODO: the non-ordinal string facet in FacetOp.h still builds one candidate
// per counted value, which on a high-cardinality field is tens of MB per
// request to return one page. Stream its counter into FieldBucketFinalizer
// as StrFacetOp::OrdCountSink does, then delete both wrappers.
template<typename Key, typename Payload, typename Better>
std::vector<FinalizedFacetBucket<Key, Payload>> finalizeFieldBuckets(
    std::vector<FacetCandidate<Key, Payload>> candidates,
    int64_t minCount, int64_t offset, int64_t limit, Better better) {
  FieldBucketFinalizer<Key, Payload, Better> finalizer(
      minCount, offset, limit, std::move(better));
  for (auto& candidate : candidates) finalizer.add(std::move(candidate));
  return finalizer.finish();
}

// Default field-facet order: count desc, key asc. Named so a caller that
// streams into FieldBucketFinalizer orders its page the same way the
// vector-taking wrapper below does.
inline constexpr auto countFieldBucketOrder =
    [](const auto& a, const auto& b) {
      if (a.count != b.count) return a.count > b.count;
      return a.key < b.key;
    };

// A field facet order made of count and bucket-value keys only (FieldFacet.sort
// with `_count` and `_key`). Keys are unique, so a value key ends the order.
struct FacetCountOrder {
  int8_t count = -1;          // -1 descending, 1 ascending, 0 value only
  bool keyDescending = false;

  // The default: count descending, then value ascending.
  bool countDescending() const { return count < 0 && !keyDescending; }
};

// FacetCountOrder over candidates; keyLess orders two keys ascending.
template<typename KeyLess = std::less<>>
struct CountKeyBucketOrder {
  FacetCountOrder order;
  [[no_unique_address]] KeyLess keyLess;

  bool operator()(const auto& a, const auto& b) const {
    if (order.count != 0 && a.count != b.count) {
      return order.count < 0 ? a.count > b.count : a.count < b.count;
    }
    return order.keyDescending ? keyLess(b.key, a.key) : keyLess(a.key, b.key);
  }
};

template<typename Key, typename Payload = std::monostate>
std::vector<FinalizedFacetBucket<Key, Payload>> finalizeCountFieldBuckets(
    std::vector<FacetCandidate<Key, Payload>> candidates,
    int64_t minCount, int64_t offset, int64_t limit) {
  return finalizeFieldBuckets(
      std::move(candidates), minCount, offset, limit, countFieldBucketOrder);
}

// Output columns for a decoder's value type, for bucket ids and range
// bounds. Undefined for other types, so a new decoder must add its columns.
template <typename T> struct FacetOutputTypes;

template <> struct FacetOutputTypes<int64_t> {
  using Column = api::ColInt;
  using ArrayColumn = api::ArrArrInt;
};

template <> struct FacetOutputTypes<float> {
  using Column = api::ColFloat;
  using ArrayColumn = api::ArrArrFloat;
};

template <> struct FacetOutputTypes<double> {
  using Column = api::ColDouble;
  using ArrayColumn = api::ArrArrDouble;
};

template <> struct FacetOutputTypes<bool> {
  using Column = api::ColVal;
  using ArrayColumn = api::ColVal;
};

template <> struct FacetOutputTypes<std::string_view> {
  using Column = api::ColStr;
  using ArrayColumn = api::ArrArrStr;
};

// Build bucket_ids (a Column) + counts (an int64 span) into the NON-OWNING
// FacetResult.  The bucket count is known up front (buckets.size()), so each
// span is allocArray'd once into the response arena `mr` and index-filled.
template <typename Output = NativeValueOutput>
inline void emitBuckets(luxir::api::FacetResult& facetResultProto,
                        const std::vector<std::pair<int64_t, int64_t>>& buckets,
                        std::pmr::memory_resource& mr, Output output = {}) {
  using Column = typename FacetOutputTypes<decltype(output(int64_t{}))>::Column;
  auto& bucketIds = facetResultProto.bucket_ids.emplace().kind.emplace<Column>();
  size_t n = buckets.size();
  auto* ids = build::allocArray(bucketIds.v, n, mr);
  int64_t* counts = build::allocArray(facetResultProto.counts, n, mr);
  for (size_t i = 0; i < n; i++) {
    if constexpr (std::is_same_v<Column, api::ColVal>) ids[i].kind = output(buckets[i].first);
    else ids[i] = output(buckets[i].first);
    counts[i] = buckets[i].second;
  }
}

template <typename Output = NativeValueOutput>
inline void emitBuckets(luxir::api::FacetResult& facetResultProto,
                        const std::vector<std::pair<std::string, int64_t>>& buckets,
                        std::pmr::memory_resource& mr, Output output = {}) {
  auto& bucketIds = facetResultProto.bucket_ids.emplace().kind.emplace<luxir::api::ColStr>();
  size_t n = buckets.size();
  std::string_view* ids = build::allocArray(bucketIds.v, n, mr);
  int64_t* counts = build::allocArray(facetResultProto.counts, n, mr);
  for (size_t i = 0; i < n; i++) {
    // bucket strings live in the transient countVec; copy into the arena.
    ids[i] = outputTerm(buckets[i].first, mr, output);
    counts[i] = buckets[i].second;
  }
}

}
