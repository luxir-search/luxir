// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/util/HyperLogLog.h"
#include "luxir/util/TDigest.h"

namespace luxir::sketch_state {

// Serialized percentile and distinct-count states (percentile_state,
// cardinality_state). Both layouts are little-endian without padding and
// describe the sketch's contents and parameters only, never in-memory buffer
// capacities. docs/guide/faceting.md documents them for external readers.
//
// Digest (kind 1), 32-byte header:
//   u8 version, u8 kind, u8 domain, u8 form, f64 compression, f64 min,
//   f64 max, u32 n; form 0: n x f64 values ascending;
//   form 1: n x {f64 mean, f64 weight} ascending by mean.
// Distinct count (kind 2), 10-byte header:
//   u8 version, u8 kind, u8 lane, u8 nature, u8 form, u8 precision,
//   u32 threshold; form 0: u32 n, n x u64 hashes strictly ascending;
//   form 1: 2^precision x u8 registers.
//
// Readers validate everything and throw StateError; nothing in a state can
// make a reader or a merge read or write out of bounds.
constexpr uint8_t VERSION = 1;
constexpr uint8_t KIND_DIGEST = 1;
constexpr uint8_t KIND_DISTINCT = 2;
constexpr uint8_t FORM_VALUES = 0;
constexpr uint8_t FORM_SKETCH = 1;
constexpr size_t DIGEST_HEADER_BYTES = 32;
constexpr size_t DISTINCT_HEADER_BYTES = 10;

// Digest domains: values are plain numbers or dates in one unit.
constexpr uint8_t DIGEST_NUMBER = 0;
constexpr uint8_t DIGEST_DATE_MS = 1;
constexpr uint8_t DIGEST_DATE_NS = 2;

// Distinct-count lanes: how a value is hashed. Natures (date unit, decimal
// scale, boolean, IP, ...) further separate values with equal hashes.
constexpr uint8_t LANE_INTEGER = 1;
constexpr uint8_t LANE_DOUBLE = 2;
constexpr uint8_t LANE_TERM = 3;

// Natures of distinct-count values: 0 number, 1 date ms, 2 date ns,
// 3 geo point, 4 boolean, 5 IP, 16 + s decimal of scale s (s <= 18).
constexpr uint8_t NATURE_NUMBER = 0;
constexpr uint8_t NATURE_DATE_MS = 1;
constexpr uint8_t NATURE_DATE_NS = 2;
constexpr uint8_t NATURE_GEO_POINT = 3;
constexpr uint8_t NATURE_BOOLEAN = 4;
constexpr uint8_t NATURE_IP = 5;
constexpr uint8_t NATURE_DECIMAL = 16;

inline bool validNature(uint8_t nature) {
  return nature <= NATURE_IP || (nature >= NATURE_DECIMAL && nature <= NATURE_DECIMAL + 18);
}

struct DistinctDomain {
  uint8_t lane = 0;
  uint8_t nature = 0;

  bool operator==(const DistinctDomain&) const = default;
};

class StateError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

namespace detail {

class Reader {
  std::string_view bytes;
  size_t at = 0;

public:
  explicit Reader(std::string_view bytes) : bytes(bytes) {}

  size_t remaining() const { return bytes.size() - at; }

  template <class T>
  T get() {
    static_assert(std::endian::native == std::endian::little);
    T value;
    if (remaining() < sizeof value) throw StateError("state is truncated");
    std::memcpy(&value, bytes.data() + at, sizeof value);
    at += sizeof value;
    return value;
  }

  const char* data() const { return bytes.data() + at; }
};

template <class Bytes, class T>
void put(Bytes& out, T value) {
  static_assert(std::endian::native == std::endian::little);
  size_t at = out.size();
  out.resize(at + sizeof value);
  std::memcpy(out.data() + at, &value, sizeof value);
}

inline void addDenseHash(std::span<uint8_t> registers, int precision, uint64_t hash) {
  const int q = 64 - precision;
  size_t index = (size_t)(hash >> q);
  uint64_t rest = hash << precision;
  int rank = rest == 0 ? q + 1 : std::min(std::countl_zero(rest) + 1, q + 1);
  if (registers[index] < rank) registers[index] = (uint8_t)rank;
}

// Max-merges registers of precision `from` into registers of precision
// `to` <= from. Folding gives exactly the registers that adding the same
// hashes at the lower precision would.
inline void foldRegisters(std::span<const uint8_t> source, int from,
                          std::span<uint8_t> target, int to) {
  const int shift = from - to;
  for (size_t index = 0; index < source.size(); index++) {
    uint8_t rank = source[index];
    if (rank == 0) continue;
    uint64_t low = shift == 0 ? 0 : index & (((size_t)1 << shift) - 1);
    int folded = low != 0 ? shift - (int)std::bit_width(low) + 1 : rank + shift;
    size_t slot = index >> shift;
    if (target[slot] < folded) target[slot] = (uint8_t)folded;
  }
}

inline std::string_view natureName(uint8_t domain) {
  switch (domain) {
    case DIGEST_DATE_MS: return "date_ms";
    case DIGEST_DATE_NS: return "date_ns";
    default: return "number";
  }
}

} // namespace detail

// Writes `digest` (after finish()) as a digest state. An exact digest
// writes its raw values, so reading it back keeps every value.
template <class Bytes>
void writeDigest(Bytes& out, TDigest& digest, uint8_t domain) {
  digest.finish();
  const bool raw = digest.exact();
  const size_t n = raw ? digest.buffer.size() : digest.centroids.size();
  if (n > UINT32_MAX) throw std::length_error("percentile state is too large");
  out.reserve(out.size() + DIGEST_HEADER_BYTES + n * (raw ? 8 : 16));
  detail::put(out, VERSION);
  detail::put(out, KIND_DIGEST);
  detail::put(out, domain);
  detail::put(out, raw ? FORM_VALUES : FORM_SKETCH);
  detail::put(out, digest.compression);
  detail::put(out, digest.min);
  detail::put(out, digest.max);
  detail::put(out, (uint32_t)n);
  for (size_t i = 0; i < n; i++) {
    if (raw) {
      detail::put(out, digest.buffer[i]);
    } else {
      detail::put(out, digest.centroids[i].mean);
      detail::put(out, digest.centroids[i].weight);
    }
  }
}

template <class Bytes>
void writeDistinct(Bytes& out, const HyperLogLog& sketch, DistinctDomain domain) {
  detail::put(out, VERSION);
  detail::put(out, KIND_DISTINCT);
  detail::put(out, domain.lane);
  detail::put(out, domain.nature);
  detail::put(out, sketch.dense() ? FORM_SKETCH : FORM_VALUES);
  detail::put(out, (uint8_t)sketch.precision);
  detail::put(out, (uint32_t)sketch.threshold);
  if (sketch.dense()) {
    size_t at = out.size();
    out.resize(at + sketch.registers.size());
    std::memcpy(out.data() + at, sketch.registers.data(), sketch.registers.size());
    return;
  }
  // Ascending order keeps the bytes independent of the set's iteration order.
  std::pmr::vector<uint64_t> hashes(sketch.exact.begin(), sketch.exact.end(),
                                    sketch.exact.get_allocator().resource());
  std::sort(hashes.begin(), hashes.end());
  detail::put(out, (uint32_t)hashes.size());
  size_t at = out.size();
  out.resize(at + hashes.size() * sizeof(uint64_t));
  if (!hashes.empty()) std::memcpy(out.data() + at, hashes.data(), hashes.size() * sizeof(uint64_t));
}

// Merges digest states. The result uses the smallest compression among the
// inputs, and is a function of the set of inputs alone: every value and
// centroid is collected and folded once in a canonical order, so input order
// does not change it. Exact inputs whose values together stay below the
// exact limit (5 x compression) give an exact digest of all their values.
class DigestMerger {
  std::pmr::vector<double> values;
  std::pmr::vector<TDigest::Centroid> centroids;
  double compression = std::numeric_limits<double>::infinity();
  double min = std::numeric_limits<double>::infinity();
  double max = -std::numeric_limits<double>::infinity();
  double weight = 0.0;

public:
  std::optional<uint8_t> domain;

  explicit DigestMerger(std::pmr::memory_resource* resource = std::pmr::get_default_resource())
      : values(resource), centroids(resource) {}

  bool empty() const { return !domain.has_value(); }

  void add(std::string_view bytes) {
    detail::Reader in(bytes);
    uint8_t version = in.get<uint8_t>();
    uint8_t kind = in.get<uint8_t>();
    if (version != VERSION) {
      throw StateError("unsupported percentile state version " + std::to_string(version));
    }
    if (kind != KIND_DIGEST) throw StateError("not a percentile state");
    if (bytes.size() < DIGEST_HEADER_BYTES) throw StateError("percentile state is truncated");
    uint8_t stateDomain = in.get<uint8_t>();
    uint8_t form = in.get<uint8_t>();
    double stateCompression = in.get<double>();
    double stateMin = in.get<double>();
    double stateMax = in.get<double>();
    uint32_t n = in.get<uint32_t>();
    if (stateDomain > DIGEST_DATE_NS) throw StateError("unknown percentile state domain");
    if (form != FORM_VALUES && form != FORM_SKETCH) throw StateError("unknown percentile state form");
    if (!(stateCompression >= TDigest::MIN_COMPRESSION
          && stateCompression <= TDigest::MAX_COMPRESSION)) {
      throw StateError("percentile state compression is outside [20, 1000]");
    }
    if (!std::isfinite(stateMin) || !std::isfinite(stateMax) || stateMin > stateMax) {
      throw StateError("percentile state bounds are not finite and ordered");
    }
    size_t entry = form == FORM_VALUES ? sizeof(double) : 2 * sizeof(double);
    if (n == 0 || in.remaining() != (size_t)n * entry) {
      throw StateError("percentile state length does not match its count");
    }
    if (domain && *domain != stateDomain) {
      throw StateError("cannot merge percentile states of different domains ("
          + std::string(detail::natureName(*domain)) + " and "
          + std::string(detail::natureName(stateDomain)) + ")");
    }
    // Validate fully before changing anything, so a bad state leaves no trace.
    double previous = -std::numeric_limits<double>::infinity();
    double stateWeight = 0.0;
    for (uint32_t i = 0; i < n; i++) {
      double mean = in.get<double>() + 0.0;
      double w = form == FORM_VALUES ? 1.0 : in.get<double>();
      if (!std::isfinite(mean) || mean < previous || mean < stateMin || mean > stateMax) {
        throw StateError("percentile state values are not finite, ordered, and within bounds");
      }
      if (!(w >= 1.0) || w > 0x1p53 || w != std::floor(w)) {
        throw StateError("percentile state weights must be positive integers");
      }
      previous = mean;
      stateWeight += w;
    }
    if (stateWeight > 0x1p53 || weight + stateWeight > 0x1p53) {
      throw StateError("percentile state count is too large");
    }
    detail::Reader body(bytes.substr(DIGEST_HEADER_BYTES));
    if (form == FORM_VALUES) {
      for (uint32_t i = 0; i < n; i++) values.push_back(body.get<double>() + 0.0);
    } else {
      for (uint32_t i = 0; i < n; i++) {
        double mean = body.get<double>() + 0.0;
        centroids.push_back({mean, body.get<double>()});
      }
    }
    domain = stateDomain;
    compression = std::min(compression, stateCompression);
    min = std::min(min, stateMin + 0.0);
    max = std::max(max, stateMax + 0.0);
    weight += stateWeight;
  }

  // Requires !empty().
  TDigest finish(std::pmr::memory_resource* resource = std::pmr::get_default_resource()) {
    TDigest digest(compression, resource);
    // sortFiniteDoubles keeps per-thread scratch as large as its input for
    // the life of the thread, outside request accounting. That suits one
    // digest's buffers; a merge of any number of states sorts in place.
    if (values.size() <= 2 * TDigest::bufferLimitFor(TDigest::MAX_COMPRESSION)) {
      sortFiniteDoubles(values);
    } else {
      boost::sort::pdqsort_branchless(values.begin(), values.end());
    }
    digest.min = min;
    digest.max = max;
    digest.buffer.assign(values.begin(), values.end());
    digest.sortedBuffer = true;
    if (centroids.empty() && values.size() < digest.bufferLimit()) return digest;
    std::sort(centroids.begin(), centroids.end(), [](const auto& a, const auto& b) {
      return a.mean < b.mean || (a.mean == b.mean && a.weight < b.weight);
    });
    digest.mergeSorted(centroids);
    return digest;
  }
};

// Merges distinct-count states of one domain. The result uses the smallest
// threshold (hence precision) among the inputs: exact hash sets are unioned
// and stay exact while the union fits that threshold; otherwise registers of
// a higher precision fold down to it. Union, register maximum, and folding
// are each commutative and associative, so merged states are identical for
// any input order or grouping.
class DistinctMerger {
  std::pmr::memory_resource* resource;
  int64_t threshold = HyperLogLog::MAX_PRECISION_THRESHOLD;
  int precision = 0;
  HyperLogLog::ExactSet exact;
  std::pmr::vector<uint8_t> registers; // nonempty once dense

  void densify(int target) {
    if (registers.empty()) {
      registers.assign((size_t)1 << target, 0);
      for (uint64_t hash : exact) detail::addDenseHash(registers, target, hash);
      HyperLogLog::ExactSet(exact.get_allocator()).swap(exact);
    } else if (target < precision) {
      std::pmr::vector<uint8_t> folded((size_t)1 << target, 0, registers.get_allocator());
      detail::foldRegisters(registers, precision, folded, target);
      registers.swap(folded);
    }
    precision = target;
  }

public:
  std::optional<DistinctDomain> domain;

  explicit DistinctMerger(std::pmr::memory_resource* resource = std::pmr::get_default_resource())
      : resource(resource), exact(resource), registers(resource) {}

  bool empty() const { return !domain.has_value(); }

  void add(std::string_view bytes) {
    detail::Reader in(bytes);
    uint8_t version = in.get<uint8_t>();
    uint8_t kind = in.get<uint8_t>();
    if (version != VERSION) {
      throw StateError("unsupported cardinality state version " + std::to_string(version));
    }
    if (kind != KIND_DISTINCT) throw StateError("not a cardinality state");
    if (bytes.size() < DISTINCT_HEADER_BYTES) throw StateError("cardinality state is truncated");
    DistinctDomain stateDomain{in.get<uint8_t>(), in.get<uint8_t>()};
    uint8_t form = in.get<uint8_t>();
    int statePrecision = in.get<uint8_t>();
    uint32_t stateThreshold = in.get<uint32_t>();
    if (stateDomain.lane < LANE_INTEGER || stateDomain.lane > LANE_TERM
        || !validNature(stateDomain.nature)) {
      throw StateError("unknown cardinality state value domain");
    }
    if (form != FORM_VALUES && form != FORM_SKETCH) throw StateError("unknown cardinality state form");
    if (stateThreshold > HyperLogLog::MAX_PRECISION_THRESHOLD
        || statePrecision != HyperLogLog::precisionForThreshold(stateThreshold)) {
      throw StateError("cardinality state threshold and precision do not match");
    }
    if (domain && !(*domain == stateDomain)) {
      throw StateError("cannot merge cardinality states of different value domains");
    }
    const char* body = in.data();
    uint32_t n = 0;
    if (form == FORM_VALUES) {
      n = in.get<uint32_t>();
      body = in.data();
      if (n > stateThreshold || in.remaining() != (size_t)n * sizeof(uint64_t)) {
        throw StateError("cardinality state length does not match its count");
      }
      uint64_t previous = 0;
      for (uint32_t i = 0; i < n; i++) {
        uint64_t hash = in.get<uint64_t>();
        if (i != 0 && hash <= previous) throw StateError("cardinality state hashes are not strictly ascending");
        previous = hash;
      }
    } else {
      if (in.remaining() != (size_t)1 << statePrecision) {
        throw StateError("cardinality state length does not match its precision");
      }
      bool any = false;
      for (size_t i = 0; i < in.remaining(); i++) {
        uint8_t rank = (uint8_t)body[i];
        if (rank > 64 - statePrecision + 1) throw StateError("cardinality state register is out of range");
        any |= rank != 0;
      }
      if (!any) throw StateError("cardinality state registers are empty");
    }

    // Valid: fold it in.
    domain = stateDomain;
    threshold = std::min<int64_t>(threshold, stateThreshold);
    int target = HyperLogLog::precisionForThreshold(threshold);
    if (!registers.empty()) densify(target);
    if (form == FORM_VALUES) {
      for (uint32_t i = 0; i < n; i++) {
        uint64_t hash;
        std::memcpy(&hash, body + (size_t)i * sizeof hash, sizeof hash);
        if (registers.empty()) exact.insert(hash);
        else detail::addDenseHash(registers, precision, hash);
      }
    } else {
      densify(target);
      std::span<const uint8_t> source((const uint8_t*)body, (size_t)1 << statePrecision);
      detail::foldRegisters(source, statePrecision, registers, precision);
    }
    if (registers.empty() && (int64_t)exact.size() > threshold) densify(target);
    if (registers.empty()) precision = target;
  }

  // Requires !empty().
  HyperLogLog finish() {
    HyperLogLog sketch(threshold, resource);
    if (!registers.empty()) sketch.registers.assign(registers.begin(), registers.end());
    else sketch.exact = exact;
    return sketch;
  }
};

} // namespace luxir::sketch_state
