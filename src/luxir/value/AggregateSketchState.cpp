// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/value/AggregateSketchState.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include <xxhash.h>

#include "luxir/api/luxir_types.hpp"
#include "luxir/search/OrdMapStr.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/util/HyperLogLog.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/SketchState.h"
#include "luxir/util/TDigest.h"

namespace luxir {
namespace {

using sketch_state::DistinctDomain;

double constantDouble(const AggregateConstant& value) {
  return value.type == ValueType::INT64 ? (double)value.intValue : value.doubleValue;
}

double percentileCompression(std::span<const AggregateConstant> arguments) {
  return arguments.empty() ? TDigest::DEFAULT_COMPRESSION : constantDouble(arguments[0]);
}

int64_t cardinalityThreshold(std::span<const AggregateConstant> arguments) {
  if (arguments.empty()) return HyperLogLog::DEFAULT_PRECISION_THRESHOLD;
  return arguments[0].type == ValueType::INT64 ? arguments[0].intValue
                                              : (int64_t)arguments[0].doubleValue;
}

uint8_t digestDomain(ValueNature nature) {
  switch (nature) {
    case ValueNature::NUMBER: return sketch_state::DIGEST_NUMBER;
    case ValueNature::DATE_MS: return sketch_state::DIGEST_DATE_MS;
    case ValueNature::DATE_NS: return sketch_state::DIGEST_DATE_NS;
    default: throw std::runtime_error("percentile_state() requires numeric or date values");
  }
}

ValueNature digestNature(uint8_t domain) {
  switch (domain) {
    case sketch_state::DIGEST_DATE_MS: return ValueNature::DATE_MS;
    case sketch_state::DIGEST_DATE_NS: return ValueNature::DATE_NS;
    default: return ValueNature::NUMBER;
  }
}

// How a value is hashed (lane) and what it means (nature): states merge only
// within one domain, so an integer 5, a double 5.0, a date, and the term "5"
// never fold into one count.
DistinctDomain distinctDomain(const ValueNode& input) {
  uint8_t lane = input.type == ValueType::COLUMN_ONLY ? sketch_state::LANE_TERM
      : valueDouble(input.type) ? sketch_state::LANE_DOUBLE : sketch_state::LANE_INTEGER;
  uint8_t nature = sketch_state::NATURE_NUMBER;
  switch (input.nature) {
    case ValueNature::NUMBER: break;
    case ValueNature::DATE_MS: nature = sketch_state::NATURE_DATE_MS; break;
    case ValueNature::DATE_NS: nature = sketch_state::NATURE_DATE_NS; break;
    case ValueNature::GEO_POINT: nature = sketch_state::NATURE_GEO_POINT; break;
    case ValueNature::BOOLEAN: nature = sketch_state::NATURE_BOOLEAN; break;
    case ValueNature::IP: nature = sketch_state::NATURE_IP; break;
    default:
      assert(valueDecimal(input.nature));
      nature = (uint8_t)(sketch_state::NATURE_DECIMAL + valueDecimalScale(input.nature));
  }
  return {lane, nature};
}

// Hashing and filtering match the registry's cardinality and percentile
// accumulators, so a state agrees with the scalar aggregate.
class DigestState : public TDigest {
public:
  uint8_t domain;
  std::pmr::string encoded;

  DigestState(const AggregateProducer& producer, std::pmr::memory_resource* resource)
      : TDigest(percentileCompression(producer.arguments), resource),
        domain(digestDomain(producer.input->root().nature)), encoded(resource) {}

  void addValue(int64_t value) { add((double)value); }

  void addValue(double value) {
    if (std::isfinite(value)) add(value);
  }

  void mergeFrom(const DigestState& other) { merge(other); }

  BucketScalar finishState() {
    if (empty()) return BucketScalar::missing(BucketValueType::BYTES, ValueNature::NUMBER);
    encoded.clear();
    sketch_state::writeDigest(encoded, *this, domain);
    return BucketScalar::serialized(encoded);
  }
};

class NumberDistinctState : public HyperLogLog {
public:
  DistinctDomain domain;
  std::pmr::string encoded;

  NumberDistinctState(const AggregateProducer& producer, std::pmr::memory_resource* resource)
      : HyperLogLog(cardinalityThreshold(producer.arguments), resource),
        domain(distinctDomain(producer.input->root())), encoded(resource) {}

  void addValue(int64_t value) { add(HyperLogLog::mix((uint64_t)value)); }

  void addValue(double value) {
    if (!std::isfinite(value)) return;
    add(HyperLogLog::mix(value == 0.0 ? 0 : std::bit_cast<uint64_t>(value)));
  }

  void mergeFrom(const NumberDistinctState& other) { merge(other); }

  BucketScalar finishState() {
    if (!dense() && exact.empty()) {
      return BucketScalar::missing(BucketValueType::BYTES, ValueNature::NUMBER);
    }
    encoded.clear();
    sketch_state::writeDistinct(encoded, *this, domain);
    return BucketScalar::serialized(encoded);
  }
};

// A conversion of at least numOrds / FULL_PASS_FRACTION ordinals fills the
// whole table in one sequential pass: per term, reading a dictionary in
// order costs a fraction of seeking an ordinal.
constexpr int64_t FULL_PASS_FRACTION = 32;

} // namespace

struct AggregateTermHashCache::Table {
  RequestMemTracker& tracker;
  const OrdMap* ords;
  int64_t numOrds;
  size_t bytes;
  std::unique_ptr<std::atomic<uint64_t>[]> hashes;
  std::atomic<bool> complete{false};
  std::mutex fill;

  Table(RequestMemTracker& tracker, const OrdMap* ords, int64_t numOrds, size_t bytes)
      : tracker(tracker), ords(ords), numOrds(numOrds), bytes(bytes),
        hashes(std::make_unique<std::atomic<uint64_t>[]>((size_t)numOrds)) {}

  ~Table() { tracker.release(bytes); }

  // Hashes every term once: each segment's dictionary in order, skipping
  // ordinals an earlier segment supplied. Sequential reads cost far less
  // per term than seeking each ordinal.
  void fillAll(const AggregateOrdinalSource& source) {
    std::lock_guard lock(fill);
    if (complete.load(std::memory_order_acquire)) return;
    auto poolGuard = MemPool::threadLocalPoolGuard();
    OrdMapStr terms(poolGuard.pool(), source.ords, *source.reader,
                    source.reader->field(source.field));
    int64_t remaining = numOrds;
    for (int32_t segment = 0; segment < (int32_t)source.reader->segments().size() && remaining > 0;
         segment++) {
      OrdMap::SegToGlobal mapping = source.ords->getSegToGlobal(segment);
      if (mapping.numOrds == 0) continue;
      TermsEnum* tenum = terms.getTermsEnum(segment);
      OrdMap::SegToGlobal::BulkGlobalOrds globals(mapping);
      tenum->seekOrd(0);
      do {
        int64_t global = globals.globalOrd(tenum->ord());
        std::atomic<uint64_t>& slot = hashes[(size_t)global];
        if (slot.load(std::memory_order_relaxed) == 0) {
          std::string_view term = (std::string_view)tenum->term();
          slot.store(XXH3_64bits(term.data(), term.size()), std::memory_order_relaxed);
          remaining--;
        }
      } while (tenum->nextTerm());
    }
    complete.store(true, std::memory_order_release);
  }
};

AggregateTermHashCache::AggregateTermHashCache(RequestMemTracker& tracker, std::string detail)
    : tracker(tracker), detail(std::move(detail)) {}

AggregateTermHashCache::~AggregateTermHashCache() = default;

std::shared_ptr<AggregateTermHashCache::Table> AggregateTermHashCache::table(
    const AggregateOrdinalSource& source) {
  std::lock_guard lock(mutex);
  if (current != nullptr) return current->ords == source.ords ? current : nullptr;
  if (unavailable || source.ords == nullptr) return nullptr;
  int64_t numOrds = source.ords->numOrds();
  size_t bytes = (size_t)numOrds * sizeof(uint64_t);
  if (numOrds <= 0 || !tracker.tryCharge(bytes)) {
    unavailable = true;
    return nullptr;
  }
  try {
    current = std::make_shared<Table>(tracker, source.ords, numOrds, bytes);
  } catch (...) {
    tracker.release(bytes);
    throw;
  }
  return current;
}

namespace {

// Distinct terms of a STRING/ID/IP column. Global ordinals are private to a
// reader, so the state hashes each term's bytes (XXH3) and merges across
// collections. Up to the threshold it keeps the distinct ordinals. Past it,
// like cardinality, it marks ordinals in a bitset over the field's ordinal
// space when that fits the exact-set cap (256 KB); otherwise it buffers
// ordinals and hashes each deduplicated batch into the dense sketch. Each
// distinct term in a batch, or in the bitset, is looked up and hashed once.
// Memory per state is therefore bounded by the threshold and the cap, never
// by the dictionary size.
class TermDistinctState {
  static constexpr size_t PENDING_ORDS = 4096;
  // As ExprStatsOp::MAX_ORD_SET_BYTES: an L2-sized ordinal bitset.
  static constexpr size_t MAX_ORD_SET_BYTES = 256 * 1024;

  std::pmr::vector<int64_t> ords;  // distinct below the threshold, else pending
  std::pmr::vector<uint64_t> bits; // seen ordinals past the threshold
  const AggregateOrdinalSource* source;
  int64_t numOrds = 0;
  size_t maxSetBytes = 0;
  size_t compactAt = 64;

  void sortUnique() {
    std::sort(ords.begin(), ords.end());
    ords.erase(std::unique(ords.begin(), ords.end()), ords.end());
  }

  void compact() {
    if (numOrds == 0 && source->ords != nullptr) {
      // Per-value accumulation (facet buckets) passes no ordinal count: use
      // the bound dictionary's, with the same cap the batch path gets.
      numOrds = source->ords->numOrds();
      maxSetBytes = MAX_ORD_SET_BYTES;
    }
    size_t words = ((size_t)numOrds + 63) / 64;
    if (numOrds > 0 && words * sizeof(uint64_t) <= maxSetBytes) {
      // As cardinality: an unsorted buffer up to numOrds >> 9 ordinals, then
      // an exact bitset. Neither sorts.
      size_t promoteAt = std::max<size_t>(64, (size_t)numOrds >> 9);
      if (ords.size() < promoteAt) {
        compactAt = promoteAt;
        return;
      }
      bits.assign(words, 0);
      for (int64_t ord : ords) mark(ord);
      std::pmr::vector<int64_t>(ords.get_allocator()).swap(ords);
      return;
    }
    sortUnique();
    if (!sketch.dense() && (int64_t)ords.size() <= sketch.threshold) {
      compactAt = std::max<size_t>(64, ords.size() * 2);
      return;
    }
    hashTerms([&](auto&& consume) { for (int64_t ord : ords) consume(ord); }, ords.size());
    ords.clear();
    compactAt = PENDING_ORDS;
  }

  void mark(int64_t ord) {
    assert(ord >= 0 && ord < numOrds);
    bits[(uint64_t)ord >> 6] |= uint64_t{1} << ((uint64_t)ord & 63);
  }

  template <class Each>
  void forEachMarked(const std::pmr::vector<uint64_t>& words, Each&& each) const {
    for (size_t word = 0; word < words.size(); word++) {
      for (uint64_t pending = words[word]; pending != 0; pending &= pending - 1) {
        each((int64_t)(word * 64 + (size_t)std::countr_zero(pending)));
      }
    }
  }

  // Hashes the terms of `count` ascending ordinals into the sketch, through
  // the request's term hash table when there is one.
  template <class Ordinals>
  void hashTerms(Ordinals&& ordinals, size_t count) {
    if (source->reader == nullptr || source->ords == nullptr) {
      throw std::logic_error("cardinality_state() ordinals were not bound");
    }
    // More distinct terms than the threshold: the sketch ends dense, so skip
    // its exact phase. Distinct ordinals are distinct terms.
    if (!sketch.dense() && sketch.exact.empty() && (int64_t)count > sketch.threshold) {
      sketch.registers.assign((size_t)1 << sketch.precision, 0);
    }
    std::shared_ptr<AggregateTermHashCache::Table> table =
        source->hashes ? source->hashes->table(*source) : nullptr;
    if (table != nullptr && !table->complete.load(std::memory_order_acquire)
        && (int64_t)count * FULL_PASS_FRACTION >= table->numOrds) {
      table->fillAll(*source);
    }
    if (table != nullptr && table->complete.load(std::memory_order_acquire)) {
      ordinals([&](int64_t ord) {
        sketch.add(table->hashes[(size_t)ord].load(std::memory_order_relaxed));
      });
      return;
    }
    auto poolGuard = MemPool::threadLocalPoolGuard();
    std::optional<OrdMapStr> terms;
    auto lookup = [&](int64_t ord) {
      if (!terms) {
        terms.emplace(poolGuard.pool(), source->ords, *source->reader,
                      source->reader->field(source->field));
      }
      std::string_view term = terms->ordToStr(ord);
      return XXH3_64bits(term.data(), term.size());
    };
    ordinals([&](int64_t ord) {
      if (table == nullptr) {
        sketch.add(lookup(ord));
        return;
      }
      std::atomic<uint64_t>& slot = table->hashes[(size_t)ord];
      uint64_t hash = slot.load(std::memory_order_relaxed);
      if (hash == 0) {
        hash = lookup(ord);
        slot.store(hash, std::memory_order_relaxed);
      }
      sketch.add(hash);
    });
  }

public:
  HyperLogLog sketch;
  DistinctDomain domain;
  std::pmr::string encoded;

  TermDistinctState(const AggregateProducer& producer, std::pmr::memory_resource* resource)
      : ords(resource), bits(resource), source(&producer.ordinalSource),
        sketch(cardinalityThreshold(producer.arguments), resource),
        domain(distinctDomain(producer.input->root())), encoded(resource) {}

  void addValue(int64_t ord) {
    if (!bits.empty()) {
      mark(ord);
      return;
    }
    ords.push_back(ord);
    if (ords.size() >= compactAt) compact();
  }

  void addValue(double value) {
    unused(value);
    assert(false && "string ordinals are integers");
  }

  void addOrds(std::span<const int64_t> values, int64_t count, size_t maxBytes) {
    if (numOrds == 0) {
      numOrds = count;
      maxSetBytes = maxBytes;
    }
    assert(numOrds == count);
    for (int64_t ord : values) addValue(ord);
  }

  void mergeFrom(const TermDistinctState& other) {
    if (numOrds == 0) {
      numOrds = other.numOrds;
      maxSetBytes = other.maxSetBytes;
    }
    sketch.merge(other.sketch);
    if (sketch.dense() && bits.empty()) compactAt = PENDING_ORDS;
    if (!other.bits.empty() && bits.empty()) {
      // Both bitsets cover the same ordinal space: adopt the layout.
      bits.assign(other.bits.size(), 0);
      for (int64_t ord : ords) mark(ord);
      std::pmr::vector<int64_t>(ords.get_allocator()).swap(ords);
    }
    if (!other.bits.empty()) {
      for (size_t word = 0; word < bits.size(); word++) bits[word] |= other.bits[word];
    }
    for (int64_t ord : other.ords) addValue(ord);
  }

  BucketScalar finishState() {
    if (!bits.empty()) {
      size_t marked = 0;
      for (uint64_t word : bits) marked += (size_t)std::popcount(word);
      hashTerms([&](auto&& consume) { forEachMarked(bits, consume); }, marked);
      bits.clear();
    }
    if (!ords.empty()) {
      sortUnique();
      hashTerms([&](auto&& consume) { for (int64_t ord : ords) consume(ord); }, ords.size());
      ords.clear();
    }
    if (!sketch.dense() && sketch.exact.empty()) {
      return BucketScalar::missing(BucketValueType::BYTES, ValueNature::NUMBER);
    }
    encoded.clear();
    sketch_state::writeDistinct(encoded, sketch, domain);
    return BucketScalar::serialized(encoded);
  }
};

template <class State>
struct Slot {
  std::pmr::memory_resource* resource;
  State* sketch;
  const AggregateProducer* producer;
};

template <class State>
Slot<State> loadSlot(const void* source) {
  return loadUnaligned<Slot<State>>(source);
}

void unboundInit(void* target, std::span<const AggregateConstant> arguments,
                 std::pmr::memory_resource* resource) {
  unused(target, arguments, resource);
  throw std::logic_error("sketch states are initialized through their producer");
}

template <class State>
void initSlot(void* target, const AggregateProducer& producer,
              std::pmr::memory_resource* resource) {
  storeUnaligned(target, Slot<State>{
      resource != nullptr ? resource : std::pmr::get_default_resource(), nullptr, &producer});
}

template <class State>
State& getState(void* target) {
  auto slot = loadSlot<State>(target);
  if (slot.sketch == nullptr) {
    slot.sketch = std::pmr::polymorphic_allocator<>(slot.resource).new_object<State>(
        *slot.producer, slot.resource);
    storeUnaligned(target, slot);
  }
  return *slot.sketch;
}

template <class State>
void destroySlot(void* target) noexcept {
  auto slot = loadSlot<State>(target);
  if (slot.sketch != nullptr) {
    std::pmr::polymorphic_allocator<>(slot.resource).delete_object(slot.sketch);
  }
}

template <class State>
void mergeSlot(void* target, const void* source, std::span<const AggregateConstant> arguments) {
  unused(arguments);
  auto slot = loadSlot<State>(source);
  if (slot.sketch != nullptr) getState<State>(target).mergeFrom(*slot.sketch);
}

template <class State>
BucketScalar finishSlot(const void* source, std::span<const AggregateConstant> arguments) {
  unused(arguments);
  auto slot = loadSlot<State>(source);
  if (slot.sketch == nullptr) return BucketScalar::missing(BucketValueType::BYTES, ValueNature::NUMBER);
  return slot.sketch->finishState();
}

template <class State>
void addPoint(void* target, const ValueResult& value, std::span<const AggregateConstant> arguments) {
  unused(arguments);
  if (!value.valid) return;
  auto& state = getState<State>(target);
  if (value.type == ValueType::DOUBLE) state.addValue(value.doubleValue);
  else state.addValue(value.intValue);
}

template <class State, bool Floating>
void addBatch(void* target, std::span<const ScalarValueResult> values,
              std::span<const AggregateConstant> arguments) {
  unused(arguments);
  if (values.empty()) return;
  auto& state = getState<State>(target);
  for (const auto& value : values) {
    if (!value.valid) continue;
    if constexpr (Floating) state.addValue(value.doubleValue);
    else state.addValue(value.intValue);
  }
}

template <class State>
void addRawValue(State& state, int64_t raw, FieldType::Type columnType) {
  if (columnType == FieldType::FLOAT) {
    state.addValue((double)sortableInt32ToFloat((int32_t)raw));
  } else if (columnType == FieldType::DOUBLE) {
    state.addValue(sortableInt64ToDouble(raw));
  } else {
    state.addValue(raw);
  }
}

template <class State>
void addRaw(void* target, int64_t raw, FieldType::Type columnType,
            std::span<const AggregateConstant> arguments) {
  unused(arguments);
  addRawValue(getState<State>(target), raw, columnType);
}

template <class State>
void addRawBatch(void* target, std::span<const int64_t> values, FieldType::Type columnType,
                 std::span<const AggregateConstant> arguments) {
  unused(arguments);
  if (values.empty()) return;
  auto& state = getState<State>(target);
  for (int64_t raw : values) addRawValue(state, raw, columnType);
}

void addTermOrds(void* target, std::span<const int64_t> ords, int64_t numOrds,
                 size_t maxSetBytes, std::span<const AggregateConstant> arguments) {
  unused(arguments);
  if (ords.empty()) return;
  getState<TermDistinctState>(target).addOrds(ords, numOrds, maxSetBytes);
}

template <class State>
AggregateStateOps stateOps(bool floating) {
  AggregateStateOps ops{sizeof(Slot<State>), unboundInit, addPoint<State>,
      floating ? addBatch<State, true> : addBatch<State, false>,
      addRaw<State>, addRawBatch<State>, mergeSlot<State>, finishSlot<State>};
  ops.initProducer = initSlot<State>;
  ops.destroy = destroySlot<State>;
  ops.inlineCapable = false;
  return ops;
}

// Standard base64 (RFC 4648), padding optional: JSON carries state bytes so.
std::string_view decodeBase64(std::string_view text, std::pmr::memory_resource& arena) {
  static constexpr auto TABLE = [] {
    std::array<int8_t, 256> table{};
    table.fill(-1);
    constexpr std::string_view ALPHABET =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < ALPHABET.size(); i++) table[(uint8_t)ALPHABET[i]] = (int8_t)i;
    return table;
  }();
  while (!text.empty() && text.back() == '=') text.remove_suffix(1);
  if (text.size() % 4 == 1) throw std::runtime_error("a state string is not valid base64");
  size_t size = text.size() / 4 * 3 + (text.size() % 4 == 0 ? 0 : text.size() % 4 - 1);
  char* out = (char*)arena.allocate(std::max<size_t>(size, 1), 1);
  uint32_t bits = 0;
  int pending = 0;
  size_t written = 0;
  for (char c : text) {
    int8_t digit = TABLE[(uint8_t)c];
    if (digit < 0) throw std::runtime_error("a state string is not valid base64");
    bits = (bits << 6) | (uint32_t)digit;
    pending += 6;
    if (pending >= 8) {
      pending -= 8;
      out[written++] = (char)((bits >> pending) & 0xff);
    }
  }
  assert(written == size);
  return {out, written};
}

std::string_view copyToArena(std::string_view bytes, std::pmr::memory_resource& arena) {
  char* out = (char*)arena.allocate(std::max<size_t>(bytes.size(), 1), 1);
  std::copy(bytes.begin(), bytes.end(), out);
  return {out, bytes.size()};
}

constexpr std::array<StateMergeFunction, 4> STATE_MERGES{{
    {"percentile_merge", 2, 2, StateMergeFunction::Kind::PERCENTILE},
    {"cardinality_merge", 1, 1, StateMergeFunction::Kind::CARDINALITY},
    {"percentile_merge_state", 1, 1, StateMergeFunction::Kind::PERCENTILE_STATE},
    {"cardinality_merge_state", 1, 1, StateMergeFunction::Kind::CARDINALITY_STATE},
}};

} // namespace

void requireNumericInput(const ValueNode* input, std::string_view function) {
  if (input->type == ValueType::COLUMN_ONLY) {
    throw std::runtime_error(std::string(function) + "() requires a numeric expression");
  }
}

void validateCardinality(const ValueNode* input, std::span<const AggregateConstant> arguments,
                         std::string_view function) {
  if (input->type == ValueType::COLUMN_ONLY && !input->columnIndexed) {
    throw std::runtime_error(std::string(function) + "() requires an indexed STRING or ID column");
  }
  if (!arguments.empty()) {
    double threshold = constantDouble(arguments[0]);
    if (!std::isfinite(threshold) || threshold < 0
        || threshold > HyperLogLog::MAX_PRECISION_THRESHOLD
        || threshold != std::floor(threshold)) {
      throw std::runtime_error(std::string(function)
          + "() threshold must be an integer in [0, 40000]");
    }
  }
}

ResolvedAggregate resolvePercentileState(
    const ValueNode* input, std::span<AggregateConstant> arguments) {
  requireNumericInput(input, "percentile_state");
  double compression = percentileCompression(arguments);
  if (!std::isfinite(compression) || compression < TDigest::MIN_COMPRESSION
      || compression > TDigest::MAX_COMPRESSION) {
    throw std::runtime_error("percentile_state() compression must be finite and in [20, 1000]");
  }
  digestDomain(input->nature);
  AggregateStateOps ops = stateOps<DigestState>(valueDouble(input->type));
  ops.orderSensitive = true;
  return {BucketValueType::BYTES, ValueNature::NUMBER, ops};
}

ResolvedAggregate resolveCardinalityState(
    const ValueNode* input, std::span<AggregateConstant> arguments) {
  validateCardinality(input, arguments, "cardinality_state");
  if (input->type != ValueType::COLUMN_ONLY) {
    return {BucketValueType::BYTES, ValueNature::NUMBER,
            stateOps<NumberDistinctState>(valueDouble(input->type))};
  }
  AggregateStateOps ops = stateOps<TermDistinctState>(false);
  ops.accumulateOrdBatch = addTermOrds;
  return {BucketValueType::BYTES, ValueNature::NUMBER, ops};
}

AggregateConstant canonicalPercentileStateArgument(
    std::span<const AggregateConstant> arguments, uint8_t index) {
  assert(index == 0);
  unused(index);
  return {ValueType::DOUBLE, 0, percentileCompression(arguments)};
}

const StateMergeFunction* findStateMerge(std::string_view name) {
  for (const auto& function : STATE_MERGES) {
    if (function.name == name) return &function;
  }
  return nullptr;
}

void collectStates(const api::Val& value, std::pmr::memory_resource& arena,
                   std::vector<std::string_view>& states) {
  auto scalar = [&](const api::Val& element) {
    if (const auto* bytes = std::get_if<::hpp_proto::bytes_view>(&element.kind)) {
      states.push_back(std::string_view((const char*)bytes->data(), bytes->size()));
    } else if (const auto* text = std::get_if<std::string_view>(&element.kind)) {
      states.push_back(decodeBase64(*text, arena));
    } else if (!std::holds_alternative<google::protobuf::NullValue>(element.kind)) {
      throw std::runtime_error(
          "states must be bytes, base64 strings, nulls, or an array of them");
    }
  };
  if (const auto* array = std::get_if<api::ArrVal>(&value.kind)) {
    for (const api::Val& element : array->v) scalar(element);
  } else if (const auto* strings = std::get_if<api::ArrStr>(&value.kind)) {
    for (std::string_view text : strings->v) states.push_back(decodeBase64(text, arena));
  } else if (const auto* binaries = std::get_if<api::ArrBin>(&value.kind)) {
    for (const auto& bytes : binaries->v) {
      states.push_back(std::string_view((const char*)bytes.data(), bytes.size()));
    }
  } else {
    scalar(value);
  }
}

BucketScalar mergeStates(const StateMergeFunction& function,
                         std::span<const std::string_view> states,
                         std::span<const AggregateConstant> arguments,
                         std::pmr::memory_resource& arena,
                         std::pmr::memory_resource& scratch) {
  using Kind = StateMergeFunction::Kind;
  auto resource = &scratch;
  try {
    if (function.kind == Kind::PERCENTILE || function.kind == Kind::PERCENTILE_STATE) {
      double percent = 0.0;
      if (function.kind == Kind::PERCENTILE) {
        percent = constantDouble(arguments[0]);
        if (!std::isfinite(percent) || percent < 0 || percent > 100) {
          throw std::runtime_error("percentile_merge() percent must be finite and in [0, 100]");
        }
      }
      sketch_state::DigestMerger merger(resource);
      for (std::string_view state : states) merger.add(state);
      if (merger.empty()) {
        return BucketScalar::missing(
            function.kind == Kind::PERCENTILE ? BucketValueType::DOUBLE : BucketValueType::BYTES,
            ValueNature::NUMBER);
      }
      TDigest digest = merger.finish(resource);
      if (function.kind == Kind::PERCENTILE_STATE) {
        std::pmr::string bytes(resource);
        sketch_state::writeDigest(bytes, digest, *merger.domain);
        return BucketScalar::serialized(copyToArena(bytes, arena));
      }
      digest.finish();
      return BucketScalar::floating(digest.quantile(percent / 100.0), digestNature(*merger.domain));
    }
    sketch_state::DistinctMerger merger(resource);
    for (std::string_view state : states) merger.add(state);
    if (function.kind == Kind::CARDINALITY) {
      return BucketScalar::integer(merger.empty() ? 0 : merger.finish().estimate());
    }
    if (merger.empty()) return BucketScalar::missing(BucketValueType::BYTES, ValueNature::NUMBER);
    std::pmr::string bytes(resource);
    sketch_state::writeDistinct(bytes, merger.finish(), *merger.domain);
    return BucketScalar::serialized(copyToArena(bytes, arena));
  } catch (const sketch_state::StateError& error) {
    throw std::runtime_error(std::string(function.name) + "(): " + error.what());
  }
}

} // namespace luxir
