// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/value/AggregateExpr.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "luxir/api/build.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/util/NumericUtils.h"
#include "luxir/value/AggregateFunctionRegistry.h"

namespace luxir {
bool AggregateProducer::sameState(const AggregateProducer& other) const {
  return function == other.function
      && resolved.type == other.resolved.type && resolved.nature == other.resolved.nature
      && function->sameStateArguments(arguments, other.arguments)
      && input->structurallyEqual(*other.input);
}

uint32_t AggregateProgram::addProducer(AggregateProducer producer, bool sharing) {
  if (sharing) {
    for (uint32_t i = 0; i < producers.size(); i++) {
      if (producers[i].sameState(producer)) return i;
    }
  }
  producer.stateOffset = stateBytes;
  stateBytes += producer.resolved.state.bytes;
  hasIndirectStates = hasIndirectStates || producer.resolved.state.destroy != nullptr;
  producers.push_back(producer);
  return (uint32_t)producers.size() - 1;
}

bool AggregateProgram::adoptProducers(const AggregateProgram& source, bool subset) {
  if (this == &source) return true;
  if (subset ? producers.size() > source.producers.size()
             : producers.size() != source.producers.size()) {
    return false;
  }
  std::vector<uint32_t> remap;
  std::vector<bool> used(source.producers.size());
  remap.reserve(producers.size());
  for (const AggregateProducer& producer : producers) {
    uint32_t match = 0;
    for (; match < source.producers.size(); match++) {
      if (!used[match] && producer.sameState(source.producers[match])) break;
    }
    if (match == source.producers.size()) return false;
    used[match] = true;
    remap.push_back(match);
  }
  producers.assign(source.producers.begin(), source.producers.end());
  for (AggregateLeaf& leaf : leaves) leaf.producer = remap[leaf.producer];
  stateBytes = source.stateBytes;
  hasIndirectStates = source.hasIndirectStates;
  return true;
}

void AggregateProgram::absorbProducers(const AggregateProgram& other) {
  if (this == &other) return;
  for (const AggregateProducer& producer : other.producers) addProducer(producer, true);
}

std::string_view aggregateFailureReason(AggregateFailure failure) {
  switch (failure) {
    case AggregateFailure::NONE: return {};
    case AggregateFailure::VALUE_EVALUATION:
      return "per-document expression produced an invalid numeric value";
    case AggregateFailure::INT128_OVERFLOW:
      return "integer aggregation overflowed int128";
    case AggregateFailure::COUNT_OVERFLOW:
      return "aggregate value count overflowed uint64";
    case AggregateFailure::NON_FINITE_SUM:
      return "floating-point sum produced NaN or infinity";
    case AggregateFailure::NON_FINITE_AVERAGE:
      return "average produced NaN or infinity";
    case AggregateFailure::NON_FINITE_EXPRESSION:
      return "bucket expression produced NaN or infinity";
    case AggregateFailure::INT64_OUTPUT_OVERFLOW:
      return "integer result does not fit the int64 response type";
  }
  return "aggregate evaluation failed";
}

AggregateFailure AggregateStateView::failure() const {
  return loadUnaligned<AggregateFailure>(storage);
}

void AggregateStateView::setFailure(AggregateFailure reason) {
  storeUnaligned<AggregateFailure>(storage, reason);
}

void* AggregateStateView::producerState(const AggregateProducer& producer) const {
  return storage + sizeof(AggregateFailure) + producer.stateOffset;
}

void AggregateStateView::init(std::pmr::memory_resource* resource) {
  setFailure(AggregateFailure::NONE);
  size_t initialized = 0;
  try {
    for (const AggregateProducer& producer : program->producers) {
      if (producer.resolved.state.initProducer) {
        producer.resolved.state.initProducer(producerState(producer), producer, resource);
      } else {
        producer.resolved.state.init(producerState(producer), producer.arguments, resource);
      }
      initialized++;
    }
  } catch (...) {
    while (initialized != 0) {
      const auto& producer = program->producers[--initialized];
      if (producer.resolved.state.destroy) producer.resolved.state.destroy(producerState(producer));
    }
    throw;
  }
}

void AggregateStateView::destroy() noexcept {
  for (const AggregateProducer& producer : program->producers) {
    if (producer.resolved.state.destroy) producer.resolved.state.destroy(producerState(producer));
  }
}

void AggregateStateView::add(uint32_t producerIndex, const ValueResult& value) {
  if (!value.valid || failed()) return;
  const AggregateProducer& producer = program->producers[producerIndex];
  producer.resolved.state.accumulate(producerState(producer), value, producer.arguments);
}

void AggregateStateView::addBatch(
    uint32_t producerIndex, std::span<const ScalarValueResult> values) {
  if (failed()) return;
  const AggregateProducer& producer = program->producers[producerIndex];
  producer.resolved.state.accumulateBatch(
      producerState(producer), values, producer.arguments);
}

void AggregateStateView::addRawBatch(
    uint32_t producerIndex, std::span<const int64_t> values,
    FieldType::Type columnType) {
  if (failed()) return;
  const AggregateProducer& producer = program->producers[producerIndex];
  producer.resolved.state.accumulateRawBatch(
      producerState(producer), values, columnType, producer.arguments);
}

void AggregateStateView::addOrdBatch(
    uint32_t producerIndex, std::span<const int64_t> ords,
    int64_t numOrds, size_t maxSetBytes) {
  if (failed() || ords.empty()) return;
  const AggregateProducer& producer = program->producers[producerIndex];
  if (auto add = producer.resolved.state.accumulateOrdBatch) {
    add(producerState(producer), ords, numOrds, maxSetBytes, producer.arguments);
  } else {
    producer.resolved.state.accumulateRawBatch(
        producerState(producer), ords, FieldType::INT, producer.arguments);
  }
}

bool AggregateStateView::addColumnRange(
    uint32_t producerIndex, FieldType::Type columnType, NumBlockZone bounds, uint64_t count,
    std::optional<__int128> sum) {
  const AggregateProducer& producer = program->producers[producerIndex];
  return failed() || producer.resolved.state.accumulateColumnRange(
      producerState(producer), columnType, bounds, count, sum);
}

void AggregateStateView::fail(AggregateFailure reason) {
  if (!failed()) setFailure(reason);
}

void AggregateStateView::merge(const AggregateStateView& source) {
  if (source.failed()) fail(source.failure());
  for (const AggregateProducer& producer : program->producers) {
    producer.resolved.state.merge(
        producerState(producer), source.producerState(producer), producer.arguments);
  }
}

BucketScalar AggregateStateView::evaluate(AggregateEvalScratch& scratch) const {
  scratch.nodes.resize(program->nodes.size());
  for (size_t i = 0; i < program->nodes.size(); i++) {
    const AggregateNode& node = program->nodes[i];
    switch (node.kind) {
      case AggregateNodeKind::CONSTANT:
        scratch.nodes[i] = node.value != nullptr ? *node.value
            : node.type == BucketValueType::DOUBLE
            ? BucketScalar::floating(node.doubleValue, node.nature)
            : BucketScalar::integer(node.intValue, node.nature);
        break;
      case AggregateNodeKind::AGGREGATE:
        scratch.nodes[i] = scratch.aggregates[node.aggregate];
        break;
      case AggregateNodeKind::FUNCTION: {
        assert(node.function != nullptr);
        std::array<BucketScalar, VALUE_MAX_ARITY> args;
        assert(node.childCount <= args.size());
        for (size_t child = 0; child < args.size(); child++) {
          if (child == node.childCount) break;
          args[child] = scratch.nodes[node.children[child]];
        }
        scratch.nodes[i] = node.function->bucket(
            {args.data(), node.childCount},
            node.type == BucketValueType::DOUBLE ? ValueType::DOUBLE : ValueType::INT64,
            node.nature);
        break;
      }
    }
  }
  return scratch.nodes[program->rootNode];
}

BucketScalar AggregateStateView::finish(AggregateEvalScratch& scratch) const {
  const AggregateNode& root = program->root();
  AggregateFailure stateFailure = failure();
  if (stateFailure != AggregateFailure::NONE) {
    return BucketScalar::failed(root.type, root.nature, stateFailure);
  }
  auto validateOutput = [](BucketScalar result) {
    return valueDecimal(result.nature) ? result : integerAggregateOutput(result);
  };
  if (root.kind == AggregateNodeKind::AGGREGATE) {
    const AggregateLeaf& leaf = program->leaves[root.aggregate];
    const AggregateProducer& producer = program->producers[leaf.producer];
    BucketScalar result = producer.resolved.state.finish(
        producerState(producer), leaf.arguments);
    result.nature = producer.resolved.nature;
    return validateOutput(result);
  }
  scratch.aggregates.resize(program->leaves.size());
  for (size_t i = 0; i < program->leaves.size(); i++) {
    const AggregateLeaf& leaf = program->leaves[i];
    const AggregateProducer& producer = program->producers[leaf.producer];
    BucketScalar value = producer.resolved.state.finish(
        producerState(producer), leaf.arguments);
    value.nature = producer.resolved.nature;
    scratch.aggregates[i] = value;
  }
  BucketScalar result = evaluate(scratch);
  return validateOutput(result);
}

BucketScalar AggregateStateView::finish() const {
  AggregateEvalScratch scratch;
  return finish(scratch);
}

AggregateAccumulator::AggregateAccumulator(const AggregateProgram& program,
                                           std::pmr::memory_resource* resource)
    : program(&program), states(AggregateStateView::bytes(program)) {
  AggregateStateView(program, states.data()).init(resource);
}

AggregateAccumulator::~AggregateAccumulator() {
  if (program != nullptr && program->hasIndirectStates) {
    AggregateStateView(*program, states.data()).destroy();
  }
}

void AggregateAccumulator::add(uint32_t producerIndex, const ValueResult& value) {
  AggregateStateView(*program, states.data()).add(producerIndex, value);
}

void AggregateAccumulator::addBatch(
    uint32_t producerIndex, std::span<const ScalarValueResult> values) {
  AggregateStateView(*program, states.data()).addBatch(producerIndex, values);
}

void AggregateAccumulator::addRawBatch(
    uint32_t producerIndex, std::span<const int64_t> values,
    FieldType::Type columnType) {
  AggregateStateView(*program, states.data()).addRawBatch(
      producerIndex, values, columnType);
}

bool AggregateAccumulator::addColumnRange(
    uint32_t producerIndex, FieldType::Type columnType, NumBlockZone bounds, uint64_t count,
    std::optional<__int128> sum) {
  return AggregateStateView(*program, states.data()).addColumnRange(
      producerIndex, columnType, bounds, count, sum);
}

void AggregateAccumulator::addOrdBatch(
    uint32_t producerIndex, std::span<const int64_t> ords,
    int64_t numOrds, size_t maxSetBytes) {
  AggregateStateView(*program, states.data()).addOrdBatch(
      producerIndex, ords, numOrds, maxSetBytes);
}

void AggregateAccumulator::fail(AggregateFailure reason) {
  AggregateStateView(*program, states.data()).fail(reason);
}

bool AggregateAccumulator::failed() const {
  return AggregateStateView(
      *program, const_cast<std::byte*>(states.data())).failed();
}

BucketScalar AggregateAccumulator::finish(AggregateEvalScratch& scratch) const {
  return AggregateStateView(
      *program, const_cast<std::byte*>(states.data())).finish(scratch);
}

BucketScalar AggregateAccumulator::finish() const {
  AggregateEvalScratch scratch;
  return finish(scratch);
}

BucketScalar AggregateAccumulator::finish(
    const AggregateProgram& readout, AggregateEvalScratch& scratch) const {
  assert(readout.stateBytes == program->stateBytes);
  return AggregateStateView(readout, const_cast<std::byte*>(states.data())).finish(scratch);
}

AggregateAccumulator* AggregateAccumulator::merge(
    AggregateAccumulator* target, AggregateAccumulator* source) {
  if (target->program != source->program) {
    throw std::runtime_error("cannot merge different aggregate programs");
  }
  AggregateStateView targetView(*target->program, target->states.data());
  AggregateStateView sourceView(*source->program, source->states.data());
  targetView.merge(sourceView);
  return target;
}

void writeAggregateValue(api::Val& target, const BucketScalar& value,
                         std::pmr::memory_resource& mr) {
  if (value.valid && value.type == BucketValueType::BYTES) {
    target.kind.emplace<::hpp_proto::bytes_view>(api::build::arenaBytes(
        mr, std::as_bytes(std::span<const char>(value.bytes.data(), value.bytes.size()))));
    return;
  }
  writeAggregateValue(target, value);
}

void writeAggregateValue(api::Val& target, const BucketScalar& value) {
  assert(!value.valid || value.type != BucketValueType::BYTES);
  if (!value.valid) {
    target.kind.emplace<google::protobuf::NullValue>(
        google::protobuf::NullValue::NULL_VALUE);
    return;
  }
  if (value.type == BucketValueType::DOUBLE) {
    target.kind.emplace<double>(value.doubleValue);
    return;
  }
  assert(value.intValue >= std::numeric_limits<int64_t>::min()
         && value.intValue <= std::numeric_limits<int64_t>::max());
  target.kind.emplace<int64_t>((int64_t)value.intValue);
}

std::span<AggregateFieldInfos> resolveAggregateFields(
    const AggregateProgram& program, MemPool& pool, IndexReader& reader) {
  auto fields = pool.make_span<AggregateFieldInfos>(program.producers.size());
  for (size_t i = 0; i < fields.size(); i++) {
    fields[i].values = program.producers[i].input->resolveFields(pool, reader);
  }
  return fields;
}

void bindAggregateOrdinals(AggregateProgram& program, IndexReader& reader,
    std::span<AggregateFieldInfos> fields) {
  assert(fields.size() == program.producers.size());
  for (size_t i = 0; i < fields.size(); i++) {
    AggregateProducer& producer = program.producers[i];
    const ValueProgram& input = *producer.input;
    // A value count reads only the column shape, never an ordinal.
    if (input.root().type == ValueType::COLUMN_ONLY && !producer.countsColumnValues()) {
      IndexReader& source = input.root().source ? *input.root().source : reader;
      OrdMap* ords = source.getOrdMap(input.root().text).get();
      fields[i].ords = ords;
      producer.ordinalSource = {&source, ords, input.root().text};
    }
  }
}

namespace {

// Whether the producer's input, a reducer over a column holding one value per
// document in this segment, may feed the aggregate the raw column value: the
// raw path then folds exactly what the reducer would have produced. min and
// max of one value are that value. A sum is too for integers; for floating
// values it also drops a non-finite value and reads -0.0 as 0.0, which a
// floating sum or average cannot tell apart from adding the value itself once
// the column's bounds rule out non-finite values.
bool rawSingleValue(const AggregateProducer& producer, const BoundValueProgram& values) {
  uint32_t column = values.nodes[producer.input->rootNode].singleValueColumn;
  // A counting state (countsValues, such as value_count) reads every raw
  // input as a value count, never as a value.
  if (column == UINT32_MAX || producer.resolved.state.countsValues
      || producer.resolved.state.accumulateRawPoint == nullptr
      || producer.resolved.state.accumulateRawBatch == nullptr) {
    return false;
  }
  const ValueNode& root = producer.input->root();
  if (root.opcode == ValueOpcode::MIN || root.opcode == ValueOpcode::MAX) return true;
  if (root.opcode != ValueOpcode::NONE) return false;  // avg yields a double over integers
  FieldType::Type type = producer.input->nodes[column].columnType;
  if (type != FieldType::FLOAT && type != FieldType::DOUBLE) return true;
  const ValueBounds& bounds = values.nodes[column].bounds;
  std::string_view aggregate = producer.function->name;
  return (aggregate == "sum" || aggregate == "avg")
      && bounds.certainty == BoundsCertainty::BOUNDED
      && std::isfinite(bounds.doubleMin) && std::isfinite(bounds.doubleMax);
}

} // namespace

BoundAggregateInput bindAggregateInput(const AggregateProducer& producer, uint32_t index,
    MemPool& pool, IndexReader::Segment& segment, const AggregateFieldInfos& fields) {
  const ValueNode& root = producer.input->root();
  BoundValueProgram* values = producer.input->bind(pool, segment, fields.values);
  BoundValueNode& rootBinding = values->nodes[producer.input->rootNode];
  // A string column root yields its global ords (cardinality). Raw point
  // reads remain numeric-only.
  bool strings = root.type == ValueType::COLUMN_ONLY;
  OrdMap::SegToGlobal ordMapping;
  auto* stringColumn = rootBinding.stringColumn;
  const auto* ord = stringColumn ? stringColumn->fieldInfo.ordColumn() : nullptr;
  if (strings && ord && fields.ords != nullptr) {
    assert(root.columnIndexed);
    auto& source = root.source ? root.source->segments()[(size_t)segment.ord] : segment;
    stringColumn->attachOrds(pool, source.postingsReader());
    ordMapping = fields.ords->getSegToGlobal(segment.ord);
  }
  bool columnScan = root.kind == ValueNodeKind::COLUMN && !root.source && (!strings || root.columnIndexed);
  bool bareColumn = columnScan && !strings && !valueArray(root.type);
  uint32_t columnNode = producer.input->rootNode;
  FieldType::Type columnType = root.columnType;
  if (rawSingleValue(producer, *values)) {
    columnNode = rootBinding.singleValueColumn;
    columnType = producer.input->nodes[columnNode].columnType;
    columnScan = bareColumn = true;
  }

  BoundValueCounts* valueCounts = nullptr;
  if (producer.countsColumnValues()) {
    valueCounts = bindValueCounts(pool, *producer.input, *values, segment, fields.values);
    bareColumn = true;
  }
  BoundValueNode& columnBinding = values->nodes[columnNode];
  bool rankedScalar = bareColumn && columnBinding.column && columnBinding.column->multiValued();
  return {
      .values = values,
      .producer = &producer,
      .ordMapping = ordMapping,
      .columnIterator = bareColumn && !valueCounts && !rankedScalar && columnBinding.bulkIterator
          ? &*columnBinding.bulkIterator : nullptr,
      .valueCounts = valueCounts,
      .accumulateRawPoint = producer.resolved.state.accumulateRawPoint,
      .arguments = producer.arguments,
      .producerStateOffset = (uint32_t)sizeof(AggregateFailure)
          + producer.stateOffset,
      .producerIndex = index,
      .columnNode = columnNode,
      .columnType = columnType,
      .columnScan = columnScan && !rankedScalar,
      .bareColumn = bareColumn
  };
}

std::vector<BoundAggregateInput> bindAggregateInputs(
    const AggregateProgram& program, MemPool& pool,
    IndexReader::Segment& segment, std::span<const AggregateFieldInfos> fields) {
  std::vector<BoundAggregateInput> bindings;
  bindings.reserve(program.producers.size());
  for (uint32_t index = 0; index < program.producers.size(); index++) {
    bindings.push_back(bindAggregateInput(program.producers[index], index, pool, segment, fields[index]));
  }
  return bindings;
}

} // namespace luxir
