// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ValueOutput.h"
#include "luxir/search/ops/SearchOp.h"
#include "luxir/search/ops/DomainIter.h"
#include "luxir/search/ops/FacetExecution.h"
#include "luxir/search/ops/StrFacetReplay.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/SegmentMergeDriver.h"
#include "luxir/value/AggregateExpr.h"
#include "luxir/value/AggregateFunctionRegistry.h"
#include "luxir/value/AggregateSketchState.h"

namespace luxir {

// Expression aggregate over an incoming domain, with ordinary bucket-domain,
// inline string-facet, and selected-column replay execution bindings.
class ExprStatsOp : public SearchOp {
  friend class MetricGroupData;
  static constexpr std::string_view FACET_STATE_BREAKER =
      "facet aggregate state";
  // Cap on an optional exact ordinal set per state: an L2-sized working set
  // (2M ords); larger dictionaries use the sketch.
  static constexpr size_t MAX_ORD_SET_BYTES = 256 * 1024;

  AggregateProgram& aggregate;
  // Catalog handles during parsing, with runtime ordinals filled at binding.
  std::span<AggregateFieldInfos> fields;
  // True after this op has received its final producer field span.
  bool fieldsBound = false;
  const DenseFacetStateOps* denseFacetState = nullptr;
  // Some state merges to a result that depends on the merge order: fold a state
  // per segment in segment order (Calc<true>), so that no schedule shows.
  bool orderSensitive = false;
  // Followers use the producer set and bound fields of this leader.
  ExprStatsOp* producerLeader = nullptr;
  std::vector<ExprStatsOp*> members;
  // Term hashes shared by this op's string sketch states. Destroyed with the
  // op, before the request and its memory tracker.
  std::optional<AggregateTermHashCache> termHashes;

  // Producers that read one bare numeric column, fed from a single walk of it
  // per segment instead of one walk (or one count() per document) each.
  struct ColumnWalk {
    struct Reader {
      uint32_t producer = 0;
      // The column node of the producer's input.
      uint32_t node = 0;
    };
    std::string_view column;
    FieldType::Type columnType = FieldType::NONE;
    bool multiValued = false;
    // Fed the column's raw values, as accumulateColumn feeds them.
    std::vector<Reader> values;
    // sum(count(column)): fed the domain's count of non-NaN values.
    std::vector<Reader> counts;
  };
  std::vector<ColumnWalk> columnWalks;

  const DenseFacetStateOps* resolveDenseFacetState() {
    if (disableDenseFacetStateForTests) return nullptr;
    if (aggregate.root().kind != AggregateNodeKind::AGGREGATE
        || aggregate.leaves.size() != 1) {
      return nullptr;
    }
    const AggregateProducer& producer = aggregate.producers[aggregate.leaves.front().producer];
    const ValueNode& input = producer.input->root();
    if (producer.resolved.denseFacetState == nullptr
        || input.kind != ValueNodeKind::COLUMN
        || input.type != ValueType::INT64
        || input.columnMultiValued) {
      return nullptr;
    }
    auto infos = fields[aggregate.leaves.front().producer].values[producer.input->rootNode];
    for (auto& segment : view->segments()) {
      if (segment.maxDoc() == 0) continue;
      auto* field = infos.at((size_t)segment.ord);
      if (!field) return nullptr;
      const auto& info = *field;
      if (info.docsWithField != segment.maxDoc() || info.endValueRanks()) return nullptr;
    }
    return producer.resolved.denseFacetState;
  }

  size_t chargeFacetState(size_t preferredBytes, size_t minimumBytes,
                          std::string_view detail) {
    size_t charged = req.memoryTracker.chargeUpTo(
        preferredBytes, minimumBytes, FACET_STATE_BREAKER, detail);
    if (facetAggregateStateReservationCounterForTests != nullptr) {
      facetAggregateStateReservationCounterForTests->fetch_add(
          1, std::memory_order_relaxed);
    }
    return charged;
  }

  template <typename Output>
  static void writeOutputValue(api::Val& target, const BucketScalar& value, const Output& output,
                               std::pmr::memory_resource& mr) {
    if (value.type == BucketValueType::BYTES) {
      writeAggregateValue(target, value, mr);
    } else if constexpr (std::is_same_v<Output, NativeValueOutput>) {
      writeAggregateValue(target, integerAggregateOutput(value));
    } else if (!value.valid) {
      if constexpr (std::is_same_v<Output, IsoValueOutput>) {
        if (value.failure == AggregateFailure::NON_FINITE_SUM
            || value.failure == AggregateFailure::NON_FINITE_AVERAGE
            || value.failure == AggregateFailure::NON_FINITE_EXPRESSION) {
          throw RequestError("date_iso output for " + output.context.source + " is non-finite");
        }
      }
      target.kind = google::protobuf::NullValue::NULL_VALUE;
    } else if (value.type == BucketValueType::DOUBLE) {
      target.kind = output(value.doubleValue);
    } else {
      if constexpr (std::is_invocable_v<Output, __int128>) target.kind = output(value.intValue);
      else target.kind = output((int64_t)value.intValue);
    }
  }

  void warnFailure(BucketScalar result, uint64_t outputFlags) const {
    if (nativeOutput(outputFlags)) result = integerAggregateOutput(result);
    if (result.failure == AggregateFailure::NONE) return;
    record.warnOnce("aggregate_eval_failed", fmt::format(
        "aggregate op '{}' emitted null: {}", name,
        aggregateFailureReason(result.failure)));
  }

  void warnFailure(const BucketScalar& result) const { warnFailure(result, flags); }

public:
  ExprStatsOp(SearchRequest& req, const std::shared_ptr<IndexReader>& view, std::string_view name,
              AggregateProgram& aggregate, std::span<AggregateFieldInfos> fields)
      : SearchOp(req, view, name), aggregate(aggregate), fields(fields) {}

  // Bind the final producer set and publish its field span to the whole group.
  void bindFields() {
    auto& leader = producerLeader ? *producerLeader : *this;
    if (leader.fieldsBound) return;
    // The first recorded step in the group may belong to a follower.
    bindAggregateOrdinals(leader.aggregate, *leader.view, leader.fields);
    leader.fieldsBound = true;
    for (AggregateProducer& producer : leader.aggregate.producers) {
      if (producer.ordinalSource.ords == nullptr || producer.resolved.state.initProducer == nullptr) {
        continue;
      }
      if (!leader.termHashes) {
        leader.termHashes.emplace(req.memoryTracker, fmt::format("metric '{}' term hashes", leader.name));
      }
      producer.ordinalSource.hashes = &*leader.termHashes;
    }
    for (auto* member : leader.members) {
      member->fields = leader.fields;
      member->fieldsBound = true;
    }
  }

  bool nativeOutput(uint64_t outputFlags) const {
    return nativeValueOutput(aggregate.root().nature, outputFlags);
  }

  template <typename Emit>
  void withOutput(uint64_t outputFlags, std::pmr::memory_resource& mr, Emit emit) const {
    withNatureOutput<int64_t>(aggregate.root().nature, outputFlags, mr, [this] {
      std::string sources;
      for (const auto& producer : aggregate.producers) {
        auto description = producer.input->describeDateSources(producer.input->rootNode);
        if (description.empty()) continue;
        if (!sources.empty()) sources += ", ";
        sources += description;
      }
      return sources;
    }, emit);
  }

  bool hasOnlyIndirectProducers() const {
    return aggregate.hasIndirectStates
        && std::ranges::all_of(aggregate.producers, [](const AggregateProducer& producer) {
          return producer.resolved.state.destroy != nullptr;
        });
  }

  enum class ColumnRead : uint8_t { NONE, VALUES, COUNT };

  static bool numericColumn(const ValueNode& column) {
    if (column.kind != ValueNodeKind::COLUMN || column.type == ValueType::COLUMN_ONLY
        || column.source != nullptr) {
      return false;
    }
    switch (column.columnType) {
      case FieldType::INT: case FieldType::FLOAT: case FieldType::DOUBLE:
      case FieldType::DATE: case FieldType::BOOLEAN: case FieldType::DECIMAL:
        return true;
      default:
        return false;
    }
  }

  // How a producer reads a bare numeric column of the request's row space:
  // its raw values (a bare column input), or, for a value count
  // (countsColumnValues: value_count, and sum(count(column)) as the parser
  // lowers it), only how many non-NaN values each document holds. Sets node to
  // the column node.
  static ColumnRead columnRead(const AggregateProducer& producer, uint32_t& node) {
    const ValueProgram& input = *producer.input;
    if (!numericColumn(input.root())) return ColumnRead::NONE;
    node = input.rootNode;
    return producer.countsColumnValues() ? ColumnRead::COUNT : ColumnRead::VALUES;
  }

  // columnRead over one value per document: a read InlineColumnBatch serves.
  static ColumnRead sharedRead(const AggregateProducer& producer) {
    uint32_t node = 0;
    ColumnRead how = columnRead(producer, node);
    if (how == ColumnRead::NONE) return how;
    const ValueNode& column = producer.input->nodes[node];
    return column.columnMultiValued || valueArray(column.type) ? ColumnRead::NONE : how;
  }

  // Every producer reads a bare numeric column (columnRead). Such an op never
  // evaluates an expression per document, so nothing it accumulates can fail
  // the shared state of a fused group (only per-producer failures, which each
  // op reads from its own producers).
  bool readsOnlyColumns() const {
    return std::ranges::all_of(aggregate.producers, [](const AggregateProducer& producer) {
      uint32_t node;
      return columnRead(producer, node) != ColumnRead::NONE;
    });
  }

  // A one-argument sum, min or max over a multi-valued numeric column of the
  // request's row space, into a raw-capable state: in a segment where the
  // column holds one value per document, the producer binds to the raw
  // column (bindAggregateInput). Sets node to the column node.
  static bool singleValueReducerRead(const AggregateProducer& producer, uint32_t& node) {
    const AggregateStateOps& state = producer.resolved.state;
    if (state.countsValues || state.accumulateRawPoint == nullptr
        || state.accumulateRawBatch == nullptr) {
      return false;
    }
    const ValueProgram& input = *producer.input;
    const ValueNode& root = input.root();
    if (root.kind != ValueNodeKind::FUNCTION || root.childCount != 1 || valueArray(root.type)) {
      return false;
    }
    bool sum = root.opcode == ValueOpcode::NONE && root.function != nullptr
        && root.function->name == "sum";
    if (!sum && root.opcode != ValueOpcode::MIN && root.opcode != ValueOpcode::MAX) return false;
    const ValueNode& column = input.nodes[root.children[0]];
    if (!numericColumn(column) || !valueArray(column.type)) return false;
    node = root.children[0];
    return true;
  }

  bool readsColumnOf(const ExprStatsOp& other) const {
    for (const AggregateProducer& mine : aggregate.producers) {
      uint32_t node;
      if (columnRead(mine, node) == ColumnRead::NONE) continue;
      std::string_view column = mine.input->nodes[node].text;
      for (const AggregateProducer& theirs : other.aggregate.producers) {
        uint32_t otherNode;
        if (columnRead(theirs, otherNode) != ColumnRead::NONE
            && theirs.input->nodes[otherNode].text == column) {
          return true;
        }
      }
    }
    return false;
  }

  // Sibling ops that read only bare columns and share one with this op run as
  // this op: it takes the union of their producers (absorbColumnReader), then
  // each joins (joinColumnReader) and reads its result from the shared state.
  bool canAbsorbColumnReader(const ExprStatsOp& other) const {
    return &other != this && !producerLeader && !other.producerLeader
        && other.members.empty() && view == other.view
        && inputDomain == other.inputDomain && readsColumnOf(other);
  }

  void absorbColumnReader(const ExprStatsOp& other) {
    assert(canAbsorbColumnReader(other));
    aggregate.absorbProducers(other.aggregate);
  }

  // After the leader absorbed every follower; refreshes the leader's fields.
  void joinColumnReader(ExprStatsOp& leader) {
    if (leader.members.empty()) {
      leader.fields = resolveAggregateFields(leader.aggregate, req.requestPool, *leader.view);
    }
    bool adopted = aggregate.adoptProducers(leader.aggregate, true);
    assert(adopted);
    unused(adopted);
    fields = {};
    if (leader.members.empty()) leader.members.push_back(&leader);
    leader.members.push_back(this);
    producerLeader = &leader;
    if (aggregateExecutionStatsForTests != nullptr) {
      aggregateExecutionStatsForTests->followers.fetch_add(1, std::memory_order_relaxed);
    }
  }

  // Whether per-segment states of the producer merge to the same result in
  // any order: extremes, cardinality, and integer (or decimal)
  // sums and averages. A floating sum rounds by the order of its merges.
  static bool mergesExactly(const AggregateProducer& producer) {
    if (producer.countsColumnValues()) return true;
    if (producer.function == nullptr) return false;
    std::string_view name = producer.function->name;
    if (name == "min" || name == "max" || name == "cardinality") return true;
    return (name == "sum" || name == "avg") && producer.input->root().type != ValueType::DOUBLE;
  }

  bool shareProducersFrom(ExprStatsOp& leader) {
    assert(!producerLeader && members.empty() && !leader.producerLeader && &leader != this);
    if (view != leader.view || inputDomain != leader.inputDomain) return false;
    if (!aggregate.adoptProducers(leader.aggregate)) return false;
    fields = {};
    if (leader.members.empty()) leader.members.push_back(&leader);
    leader.members.push_back(this);
    producerLeader = &leader;
    if (aggregateExecutionStatsForTests != nullptr) {
      aggregateExecutionStatsForTests->followers.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  }

  void init() override {
    assert(fieldsBound);
    SearchOp::init();
    denseFacetState = resolveDenseFacetState();
    orderSensitive = std::ranges::any_of(aggregate.producers, [](const AggregateProducer& producer) {
      return producer.resolved.state.orderSensitive || !mergesExactly(producer);
    });
    planColumnWalks();
  }

  // Groups the producers that read one column. A column read by a single
  // producer keeps its own path (accumulateColumn, or count() per document).
  void planColumnWalks() {
    columnWalks.clear();
    if (producerLeader) return;
    for (uint32_t index = 0; index < aggregate.producers.size(); index++) {
      const AggregateProducer& producer = aggregate.producers[index];
      uint32_t node;
      ColumnRead read = columnRead(producer, node);
      if (read == ColumnRead::NONE) continue;
      const ValueNode& column = producer.input->nodes[node];
      auto walk = std::ranges::find_if(columnWalks, [&](const ColumnWalk& candidate) {
        return candidate.column == column.text && candidate.columnType == column.columnType
            && candidate.multiValued == column.columnMultiValued;
      });
      if (walk == columnWalks.end()) {
        walk = columnWalks.insert(columnWalks.end(),
            ColumnWalk{column.text, column.columnType, column.columnMultiValued, {}, {}});
      }
      (read == ColumnRead::VALUES ? walk->values : walk->counts).push_back({index, node});
    }
    std::erase_if(columnWalks, [](const ColumnWalk& walk) {
      return walk.values.empty() || walk.values.size() + walk.counts.size() < 2;
    });
  }

  bool canEmitAsBucketChild() const override { return true; }

  // An array domain can cover a leaf only with a leaf's worth of docs, or
  // with every doc of the last, partial leaf.
  static bool arrayCoversLeaf(DocSet* domain, int32_t maxDoc) {
    auto docs = ((ArrDocSet*)domain)->docs();
    if (docs.size() >= NumColumnFormat::LEAF_ZONE_SIZE) return true;
    // Only the last partial leaf can fit in this array. Its consecutive
    // docs must occupy the suffix of the sorted, unique domain.
    int32_t tail = maxDoc % NumColumnFormat::LEAF_ZONE_SIZE;
    return tail != 0 && docs.size() >= (size_t)tail
        && docs[docs.size() - tail] == maxDoc - tail && docs.back() == maxDoc - 1;
  }

  // A binding owns its accumulators and binds immutable columns per call, so
  // bindings may run side by side, and one binding may take its segments at
  // once: its states merge exactly in any order, or the merge driver folds a
  // state per segment in segment order, as a serial pass does too
  // (orderSensitive).
  // Input-domain variants hold per-segment query state, so they stay serial.
  FacetBucketConcurrency facetBucketConcurrency() const override {
    return facetBucketSegmentLocal() && inputDomain == nullptr
        ? FacetBucketConcurrency::ANY : FacetBucketConcurrency::SERIAL;
  }

  // Whether folding the column's values answers a producer whose input is a
  // one-argument reducer over that column (singleValueReducerRead) in this
  // segment. With one value per document the reducer is that value, except
  // that a floating sum drops non-finite values and -0.0 (rawSingleValue).
  // With several, only the least of the documents' least values, or the
  // greatest of the greatest, is the column's own extreme, and only over every
  // document. A floating array reduces equal zeros in array order, which the
  // column's bounds do not record.
  static bool foldsColumnValues(const AggregateProducer& producer, const ValueNode& column,
                                const DecodedFieldRecord& info, DocSet* domain) {
    const ValueNode& root = producer.input->root();
    bool floating = column.columnType == FieldType::FLOAT || column.columnType == FieldType::DOUBLE;
    bool extreme = root.opcode == ValueOpcode::MIN || root.opcode == ValueOpcode::MAX;
    if (!info.endValueRanks()) return extreme || !floating;
    if (domain || !extreme || producer.function == nullptr
        || (floating && (info.flags & FieldType::MULTI_ARRAY))) return false;
    return producer.function->name == (root.opcode == ValueOpcode::MIN ? "min" : "max");
  }

  // The numeric column whose min or max a producer is, bare or through a
  // one-argument reducer (singleValueReducerRead), or null. Floating columns
  // are left out: their least value is not always their first point (-0.0).
  const ValueNode* extremeColumn(uint32_t index) const {
    const AggregateProducer& producer = aggregate.producers[index];
    if (producer.function == nullptr || producer.countsColumnValues()
        || (producer.function->name != "min" && producer.function->name != "max")) return nullptr;
    const ValueNode& root = producer.input->root();
    uint32_t node = producer.input->rootNode;
    if (root.kind != ValueNodeKind::COLUMN) {
      if (!singleValueReducerRead(producer, node)) return nullptr;
    } else if (root.source || root.columnMultiValued) return nullptr;
    const ValueNode& column = producer.input->nodes[node];
    if (!numericColumn(column) || column.columnType == FieldType::FLOAT
        || column.columnType == FieldType::DOUBLE) return nullptr;
    return &column;
  }

  // The record of `field` in a segment when every producer is the min or max
  // of that column and its points answer for a range of it: one value per
  // document that has the field. Null otherwise.
  const DecodedFieldRecord* rangeExtremesInfo(size_t segment, std::string_view field) const {
    if (inputDomain != nullptr || aggregate.producers.empty() || disableColumnSummaryAggregatesForTests) return nullptr;
    const DecodedFieldRecord* found = nullptr;
    for (uint32_t i = 0; i < aggregate.producers.size(); i++) {
      const ValueNode* column = extremeColumn(i);
      if (column == nullptr || column->text != field) return nullptr;
      found = fields[i].values[(size_t)(column - aggregate.producers[i].input->nodes.data())].at(segment);
      if (found == nullptr || !found->points() || found->numValues != found->docsWithField) return nullptr;
    }
    return found;
  }

  // How many parts (DomainPart) a segment's domain is folded in, each into a
  // state of its own, merged in document order. It depends only on the domain,
  // never on the schedule: a floating sum rounds by its parts.
  int32_t domainParts(IndexReader::Segment& segment, DocSet* domain) const {
    if (aggregate.hasIndirectStates || segment.maxDoc() / 3 < segmentPartDocs) return 1;
    int32_t parts = (domain ? domain->card() : segment.maxDoc()) / segmentPartDocs;
    return parts < 3 ? 1 : parts;
  }

  // Try the field record first, then the column index. Only a contributing
  // partial leaf or inconclusive bound needs the value payload. A filtered
  // rank walk requires a dense scalar column, where ranks equal doc ids.
  // With recordOnly, only the field record. A part of a null domain leaves the
  // record to such a call, which answers for the whole segment.
  bool accumulateColumnRanges(AggregateAccumulator& accumulator, uint32_t index,
                              IndexReader::Segment& segment, DocSet* domain,
                              DomainPart part = {}, bool recordOnly = false) {
    const AggregateProducer& producer = aggregate.producers[index];
    const ValueNode& root = producer.input->root();
    // A value count takes the column shape route (accumulateValueCounts).
    if (!producer.resolved.state.accumulateColumnRange || producer.countsColumnValues()
        || disableColumnSummaryAggregatesForTests || disableColumnBatchWalkForTests) return false;
    uint32_t node = producer.input->rootNode;
    bool reducer = root.kind != ValueNodeKind::COLUMN;
    if (reducer) {
      if (BoundValueProgram::disableSingleValueColumnsForTests
          || !singleValueReducerRead(producer, node)) return false;
    } else if (root.source || root.columnMultiValued) return false;
    const ValueNode& column = producer.input->nodes[node];
    const auto* info = fields[index].values[node].at(segment);
    const auto* number = info ? info->numberColumn() : nullptr;
    if (!number || !info->numValues) return true;
    if (reducer && !foldsColumnValues(producer, column, *info, domain)) return false;
    if (info->endValueRanks() && (domain || !reducer)) return false;
    if (domain && info->docsWithField != segment.maxDoc()) return false;
    if (sparseIntColWalk(domain) && !arrayCoversLeaf(domain, segment.maxDoc())) return false;

    size_t summarized = 0;
    const auto* bounds = info->scalarBounds();
    if (!domain && bounds && part.whole() && accumulator.addColumnRange(
            index, column.columnType, {bounds->min, bounds->max}, info->numValues, std::nullopt)) {
      summarized = NumColumnFormat::LeafMeta::leafCount(info->numValues);
    } else if (recordOnly) {
      return false;
    } else {
      IntColReader::Index reader(segment.postingsReader(), *info);
      const auto& leaves = reader.leafMeta();
      auto consume = [&](std::span<const int64_t> batch) {
        accumulator.addRawBatch(index, batch, column.columnType);
      };
      using Batch = IntColBatchVisitor<decltype(consume)>;
      struct Visitor : Batch {
        AggregateAccumulator& accumulator;
        uint32_t index;
        FieldType::Type columnType;
        const NumColumnFormat::LeafMeta& leaves;
        size_t& summarized;

        bool coveredLeaf(int64_t begin, int64_t end) {
          if (this->count) this->flush();
          int64_t leaf = begin / NumColumnFormat::LEAF_ZONE_SIZE;
          bool used = accumulator.addColumnRange(index, columnType, leaves.leafZone(leaf), end - begin,
                                                 leaves.leafSum(leaf));
          summarized += used;
          return used;
        }

        // A run of one value (NumColumn::forEachRun: a RUNS block's runs, a
        // constant block) and a DICT code's values fold like a range whose
        // bounds are that value, without decoding.
        void valueRun(const IntZoneRun& run, int64_t value) {
          if (!accumulator.addColumnRange(index, columnType, {value, value}, (uint64_t)run.count,
                                          (__int128)value * run.count)) {
            Batch::valueRun(run, value);
          }
        }
        void valueCount(int64_t value, int64_t count) {
          valueRun(IntZoneRun{0, count, count, IntZoneRun::Kind::ALL, nullptr, {}}, value);
        }
      };
      int64_t buffer[Batch::BATCH];
      Visitor visitor{{buffer, consume}, accumulator, index, column.columnType, leaves, summarized};
      walkIntColZones(domain, leaves, [&]() -> const NumColumn& { return reader.openValues(); }, visitor, part);
      if (visitor.count) visitor.flush();
    }
    if (aggregateExecutionStatsForTests) {
      aggregateExecutionStatsForTests->summaryLeaves.fetch_add(summarized, std::memory_order_relaxed);
    }
    return true;
  }

  template <bool Ordered>
  class Calc : public Calculator {
    static constexpr size_t BATCH_SIZE = 1024;

    AggregateEvalScratch scratch;
    // The driver destroys every accumulator before this resource is released.
    std::optional<RequestMemResource> stateResource;
    size_t observedStateBytes = 0;
    SegmentMergeDriver<AggregateAccumulator> driver;

    ExprStatsOp& thisOp() { return (ExprStatsOp&)getOp(); }

    void emitResult(const AggregateAccumulator& accumulator) {
      // Completion frees the accumulator before the bucket sizing hook runs.
      auto& mr = op.req.lastResponse->mr;
      auto emit = [&](ExprStatsOp& member, const BucketScalar& result) {
        member.warnFailure(result);
        member.withOutput(member.flags, mr, [&](auto output) {
          getTarget(nullptr, member, [&](api::Val& val) {
            routeTarget<api::ArrVal>(val, mr, [&](api::Val& target) {
              writeOutputValue(target, result, output, mr);
            });
          });
        });
      };
      if (thisOp().members.empty()) emit(thisOp(), accumulator.finish(scratch));
      else for (ExprStatsOp* member : thisOp().members) {
        emit(*member, accumulator.finish(member->aggregate, scratch));
      }
      if (stateResource) observedStateBytes = stateResource->bytes();
      if (aggregateExecutionStatsForTests != nullptr) {
        aggregateExecutionStatsForTests->finishedStateBytes.fetch_add(
            stateResource ? stateResource->bytes() : 0, std::memory_order_relaxed);
      }
    }

    void accumulateColumn(AggregateAccumulator& accumulator,
                          BoundAggregateInput& binding, DocSet* domain,
                          int32_t maxDoc, DomainPart part) {
      // The root column, or the column a single-value reducer reads.
      const ValueNode& root = binding.producer->input->nodes[binding.columnNode];
      BoundValueNode& bound = binding.values->nodes[binding.columnNode];
      int64_t missing = 0;
      if (root.type != ValueType::COLUMN_ONLY) {
        if (bound.column) {
          forEachIntColBatch(domain, *bound.column, maxDoc, missing, [&](std::span<const int64_t> batch) {
            accumulator.addRawBatch(binding.producerIndex, batch, binding.columnType);
          }, part);
        }
        return;
      }

      assert(part.whole());  // a distinct count's state is indirect
      if (bound.stringColumn == nullptr || bound.stringColumn->ords == nullptr) return;
      int64_t numOrds = thisOp().fields[binding.producerIndex].ords->numOrds();
      size_t maxSetBytes = disableCardinalityOrdSetsForTests ? 0 : MAX_ORD_SET_BYTES;
      // A distinct count sees each value once per run: every doc of a run
      // holds the same ord.
      if (binding.producer->resolved.state.accumulateOrdBatch != nullptr
          && ordRunWalk(*bound.stringColumn->ords)) {
        accumulateOrdRuns(accumulator, binding, *bound.stringColumn->ords, domain, maxDoc, numOrds,
                          maxSetBytes);
        return;
      }
      std::array<int64_t, BATCH_SIZE> values;
      size_t count = 0;
      auto flush = [&] {
        accumulator.addOrdBatch(binding.producerIndex, {values.data(), count}, numOrds, maxSetBytes);
        count = 0;
      };
      forEachOrdValue(domain, *bound.stringColumn->ords, binding.ordMapping, maxDoc, missing,
          [&](int32_t, int64_t value) LUXIR_INLINE {
            values[count++] = value;
            if (count == values.size()) flush();
          });
      if (count != 0) flush();
    }

    // A value count over the domain, mostly from the column shape (see
    // BoundValueCounts::countDomain). A domain holding a document adds its
    // total even when that is 0; an empty one leaves the state unseen.
    void accumulateValueCounts(AggregateAccumulator& accumulator,
                               BoundAggregateInput& binding, DocSet* domain,
                               int32_t maxDoc) {
      if ((domain == nullptr ? maxDoc : domain->card()) == 0) return;
      int64_t total = binding.valueCounts->countDomain(domain, maxDoc);
      accumulator.addRawBatch(binding.producerIndex,
                              std::span<const int64_t>(&total, 1), FieldType::INT);
    }

    // The column walks of one segment. Over a null domain a producer the
    // column summary or leaf sums answer (accumulateColumnRanges) takes that
    // route first; the producers left in a walk, if they are two or more or
    // include a count, share one walk of the column. Marks what it fed.
    void accumulateColumnWalks(AggregateAccumulator& accumulator, MemPool& pool,
                               IndexReader::Segment& segment, DocSet* domain,
                               std::vector<char>& done, DomainPart part) {
      std::vector<ColumnWalk::Reader> values;
      for (const ColumnWalk& walk : thisOp().columnWalks) {
        values.clear();
        for (const ColumnWalk::Reader& reader : walk.values) {
          if (done[reader.producer]) continue;
          if (domain == nullptr
              && thisOp().accumulateColumnRanges(accumulator, reader.producer, segment, nullptr, part)) {
            done[reader.producer] = 1;
          } else {
            values.push_back(reader);
          }
        }
        // With no value reader left, the value counts answer from the column
        // shape (accumulateValueCounts).
        if (values.empty() || (walk.counts.empty() && values.size() < 2)) continue;
        accumulateColumnWalk(accumulator, walk.columnType, values, walk.counts,
                             pool, segment, domain, done, part);
      }
    }

    // One walk of a column for the producers in `values`, fed the raw values
    // in the batches accumulateColumn sends, and in `counts`, sum(count(column))
    // fed the domain's non-NaN value count, added once when the domain holds a
    // document, which is what count() evaluated per document sums to. Over a
    // filtered domain, a leaf wholly in it goes from its metadata to each
    // producer that takes column ranges, and is decoded once for the others.
    // Leaves every producer to its own path when a count reads through a
    // nested mapping.
    void accumulateColumnWalk(AggregateAccumulator& accumulator, FieldType::Type columnType,
                              std::span<const ColumnWalk::Reader> values,
                              std::span<const ColumnWalk::Reader> counts, MemPool& pool,
                              IndexReader::Segment& segment, DocSet* domain,
                              std::vector<char>& done, DomainPart part) {
      const ExprStatsOp& op = thisOp();
      auto bind = [&](const ColumnWalk::Reader& reader) -> BoundValueNode& {
        return op.aggregate.producers[reader.producer].input->bind(
            pool, segment, op.fields[reader.producer].values)->nodes[reader.node];
      };
      BoundValueNode* node = nullptr;
      for (const ColumnWalk::Reader& reader : counts) {
        BoundValueNode& bound = bind(reader);
        if (bound.mapping != nullptr) return;
        if (node == nullptr) node = &bound;
      }
      if (!values.empty()) {
        const auto& first = values.front();
        node = &bind(first);
        if (node->column && node->column->multiValued()
            && !op.aggregate.producers[first.producer].input->nodes[first.node].columnMultiValued) return;
      }
      for (const ColumnWalk::Reader& reader : values) done[reader.producer] = 1;
      for (const ColumnWalk::Reader& reader : counts) done[reader.producer] = 1;

      int32_t maxDoc = segment.maxDoc();
      int64_t present = 0;
      if (node->column) {
        bool floating = columnType == FieldType::FLOAT || columnType == FieldType::DOUBLE;
        auto feed = [&](std::span<const int64_t> batch) {
          for (const ColumnWalk::Reader& reader : values) {
            accumulator.addRawBatch(reader.producer, batch, columnType);
          }
          if (!counts.empty()) {
            present += floating ? countNonNaN(batch, columnType) : (int64_t)batch.size();
          }
        };
        using Batch = IntColBatchVisitor<decltype(feed)>;
        struct Visitor : Batch {
          AggregateAccumulator& accumulator;
          const AggregateProgram& program;
          const IntColReader& column;
          std::span<const ColumnWalk::Reader> values;
          std::span<const ColumnWalk::Reader> counts;
          FieldType::Type columnType;
          bool floating;
          // Filtered domains only: a null domain's ranged producers took
          // accumulateColumnRanges.
          bool ranges;
          int64_t& present;
          size_t summarized = 0;
          std::vector<uint32_t> rest;

          bool coveredLeaf(int64_t begin, int64_t end) {
            if (!ranges) return false;
            if (this->count) this->flush();
            const auto& leaves = column.leafMeta();
            int64_t leaf = begin / NumColumnFormat::LEAF_ZONE_SIZE;
            rest.clear();
            for (const ColumnWalk::Reader& reader : values) {
              if (program.producers[reader.producer].resolved.state.accumulateColumnRange
                  && accumulator.addColumnRange(reader.producer, columnType, leaves.leafZone(leaf),
                                                end - begin, leaves.leafSum(leaf))) {
                summarized++;
              } else {
                rest.push_back(reader.producer);
              }
            }
            if (rest.size() == values.size()) return false;
            bool decodeCounts = !counts.empty() && floating;
            if (!counts.empty() && !floating) present += end - begin;
            if (rest.empty() && !decodeCounts) return true;
            int64_t decoded[NumColumnFormat::LEAF_ZONE_SIZE];
            for (int64_t start = begin; start < end;) {
              uint32_t frame;
              column.valueColumn().decodeFrame(start, decoded + (start - begin), frame);
              start += frame;
            }
            auto batch = std::span<const int64_t>(decoded, (size_t)(end - begin));
            for (uint32_t producer : rest) accumulator.addRawBatch(producer, batch, columnType);
            if (decodeCounts) present += countNonNaN(batch, columnType);
            return true;
          }
        };
        bool ranges = domain != nullptr && !disableColumnSummaryAggregatesForTests
            && std::ranges::any_of(values, [&](const ColumnWalk::Reader& reader) {
          return op.aggregate.producers[reader.producer].resolved.state.accumulateColumnRange;
        });
        int64_t buffer[Batch::BATCH];
        Visitor visitor{{buffer, feed}, accumulator, op.aggregate, *node->column, values, counts, columnType,
                        floating, ranges, present, 0, {}};
        IntColReader& column = *node->column;
        if (ranges && sparseIntColWalk(domain) && column.leafBounded()
            && !disableColumnBatchWalkForTests && arrayCoversLeaf(domain, maxDoc)) {
          // A batch walk takes array domains doc by doc, past covered leaves.
          walkIntColZones(domain, column.leafMeta(),
                          [&]() -> const NumColumn& { return column.valueColumn(); }, visitor, part);
          if (visitor.count) visitor.flush();
        } else {
          int64_t missing = 0;
          forEachIntColBatches(domain, column, maxDoc, missing, visitor, part);
        }
        if (aggregateExecutionStatsForTests && visitor.summarized) {
          aggregateExecutionStatsForTests->summaryLeaves.fetch_add(
              visitor.summarized, std::memory_order_relaxed);
        }
      }
      if ((domain == nullptr ? maxDoc : domain->card()) == 0) return;
      for (const ColumnWalk::Reader& reader : counts) {
        accumulator.addRawBatch(reader.producer, std::span<const int64_t>(&present, 1),
                                FieldType::INT);
      }
    }

    static int64_t countNonNaN(std::span<const int64_t> raw, FieldType::Type columnType) {
      int64_t present = 0;
      if (columnType == FieldType::DOUBLE) {
        for (int64_t value : raw) present += !std::isnan(sortableInt64ToDouble(value));
      } else {
        for (int64_t value : raw) present += !std::isnan(sortableInt32ToFloat((int32_t)value));
      }
      return present;
    }

    // accumulateColumn's distinct ord batches, one ord per run of a
    // run-encoded column.
    LUXIR_NOINLINE void accumulateOrdRuns(AggregateAccumulator& accumulator,
                                          BoundAggregateInput& binding, OrdColReader& column,
                                          DocSet* domain, int32_t maxDoc, int64_t numOrds,
                                          size_t maxSetBytes) {
      std::array<int64_t, BATCH_SIZE> values;
      size_t count = 0;
      int64_t missing = 0;
      auto push = [&](int64_t value) LUXIR_INLINE {
        values[count++] = value;
        if (count == values.size()) {
          accumulator.addOrdBatch(binding.producerIndex, {values.data(), count}, numOrds,
                                  maxSetBytes);
          count = 0;
        }
      };
      if (!forEachOrdRun(domain, column, binding.ordMapping, maxDoc, missing,
                         [&](int64_t value, const OrdRun&) { push(value); })) {
        // A sparse array domain is walked by value (forEachOrdRun).
        forEachOrdValue(domain, column, binding.ordMapping, maxDoc, missing,
                        [&](int32_t, int64_t value) LUXIR_INLINE { push(value); });
      }
      if (count != 0) {
        accumulator.addOrdBatch(binding.producerIndex, {values.data(), count}, numOrds, maxSetBytes);
      }
    }

    void accumulateExpression(AggregateAccumulator& accumulator,
                              BoundAggregateInput& binding, DocSet* domain,
                              int32_t maxDoc, DomainPart part) {
      if (!binding.scalar()) {
        forEachDomainDoc(domain, maxDoc, [&](int32_t doc) {
          binding.forEachValue(doc, [&](const ValueResult& value) {
            accumulator.add(binding.producerIndex, value);
          });
        }, part);
        return;
      }
      std::array<int32_t, BATCH_SIZE> docs;
      std::array<ScalarValueResult, BATCH_SIZE> results;
      size_t count = 0;
      auto flush = [&] {
        std::span<const int32_t> docBatch(docs.data(), count);
        binding.evalBatch(docBatch,
                          std::span<ScalarValueResult>(results.data(), count));
        accumulator.addBatch(
            binding.producerIndex,
            std::span<const ScalarValueResult>(results.data(), count));
        count = 0;
      };
      if (domain == nullptr) {
        for (auto [doc, end] = part.docs(maxDoc); doc < end;) {
          count = (size_t)std::min(end - doc, (int32_t)docs.size());
          for (size_t i = 0; i < count; i++) docs[i] = doc++;
          flush();
        }
        return;
      }
      forEachDomainDoc(domain, maxDoc, [&](int32_t doc) {
        docs[count++] = doc;
        if (count == docs.size()) flush();
      }, part);
      if (count != 0) flush();
    }

    // One thread's walks over a segment's domain: its bindings serve several
    // parts, taken in document order.
    class SegmentWalk {
      Calc& calc;
      IndexReader::Segment& segment;
      DocSet* domain;
      decltype(MemPool::threadLocalPoolGuard()) poolGuard = MemPool::threadLocalPoolGuard();
      std::vector<std::optional<BoundAggregateInput>> bindings;

    public:
      SegmentWalk(Calc& calc, IndexReader::Segment& segment, DocSet* domain)
          : calc(calc), segment(segment), domain(domain),
            bindings(calc.thisOp().aggregate.producers.size()) {}

      // Feeds a part of the domain to every producer but those in `done`.
      void accumulate(AggregateAccumulator& accumulator, DomainPart part, std::vector<char> done) {
        try {
          auto& op = calc.thisOp();
          MemPool& pool = poolGuard.pool();
          int32_t maxDoc = segment.maxDoc();
          if (!op.columnWalks.empty()) {
            done.resize(op.aggregate.producers.size());
            calc.accumulateColumnWalks(accumulator, pool, segment, domain, done, part);
          }
          for (uint32_t i = 0; i < op.aggregate.producers.size(); i++) {
            if (!done.empty() && done[i]) continue;
            if (op.accumulateColumnRanges(accumulator, i, segment, domain, part)) continue;
            auto& binding = bindings[i];
            if (!binding) binding = bindAggregateInput(op.aggregate.producers[i], i, pool, segment, op.fields[i]);
            if (binding->valueCounts != nullptr) {
              // Mostly from the column shape, so the first part counts it all.
              if (part.index == 0) calc.accumulateValueCounts(accumulator, *binding, domain, maxDoc);
            } else if (binding->columnScan
                && !(disableOrdinalAggregateBatchesForTests
                     && binding->producer->input->root().type == ValueType::COLUMN_ONLY)) {
              calc.accumulateColumn(accumulator, *binding, domain, maxDoc, part);
            } else {
              calc.accumulateExpression(accumulator, *binding, domain, maxDoc, part);
            }
          }
        } catch (const ValueEvaluationError&) {
          accumulator.fail(AggregateFailure::VALUE_EVALUATION);
        }
      }
    };

    // Folds a large domain in parts, on several threads where the request's
    // fan-out finds that worthwhile.
    void accumulateParts(FanoutScope* tg, AggregateAccumulator& accumulator,
                         IndexReader::Segment& segment, DocSet* domain, int32_t parts) {
      const AggregateProgram& program = thisOp().aggregate;
      std::vector<char> done(program.producers.size());
      if (domain == nullptr) {
        for (uint32_t i = 0; i < done.size(); i++) {
          done[i] = thisOp().accumulateColumnRanges(accumulator, i, segment, nullptr, {}, true);
        }
      }
      std::deque<AggregateAccumulator> states;
      for (int32_t i = 0; i < parts; i++) states.emplace_back(program);
      SegmentWalk own(*this, segment, domain);
      if (!fanoutCallerStartsAtBack(tg)) {
        for (int32_t i = 0; i < parts; i++) own.accumulate(states[(size_t)i], {i, parts}, done);
      } else {
        // The caller starts at the last child: list the parts last first, so
        // that every thread walks forward.
        struct Parts {
          Calc& calc;
          IndexReader::Segment& segment;
          DocSet* domain;
          SegmentWalk& own;
          std::deque<AggregateAccumulator>& states;
          const std::vector<char>& done;
          FanoutScope& scope;

          DomainPart part(size_t child) const {
            return {(int32_t)(states.size() - 1 - child), (int32_t)states.size()};
          }
          void run(SegmentWalk& walk, size_t child) const {
            walk.accumulate(states[(size_t)part(child).index], part(child), done);
          }
          auto operator()(size_t child) {
            return [this, child] { run(own, child); };
          }
          auto share(size_t begin, size_t end) {
            return [*this, begin, end] {
              SegmentWalk walk(calc, segment, domain);
              for (size_t child = end; child-- > begin && !scope.canceled();) run(walk, child);
            };
          }
        };
        FanoutScope scope = tg->child();
        Parts makeTask{*this, segment, domain, own, states, done, scope};
        task_group_fanout(&scope, (size_t)parts, FanoutKind::EXHAUSTIVE,
            [&](size_t) { return FanoutSize{1, 0}; }, makeTask);
        scope.join();
      }
      for (auto& state : states) AggregateAccumulator::merge(&accumulator, &state);
    }

  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
        : Calculator(op, parent, slot, numSlots, structural),
          driver(op.view->segments().size(),
                 [this](std::unique_ptr<AggregateAccumulator> accumulator) {
                   emitResult(*accumulator);
                   if (aggregateExecutionStatsForTests != nullptr) {
                     accumulator.reset();
                     aggregateExecutionStatsForTests->retainedStateBytes.fetch_add(
                         stateResource ? stateResource->bytes() : 0, std::memory_order_relaxed);
                   }
                 }) {
      if (thisOp().aggregate.hasIndirectStates) {
        stateResource.emplace(op.req.memoryTracker, fmt::format("metric '{}'", op.name),
                              FACET_STATE_BREAKER);
      }
      driver.setCreator([this]() {
        if (aggregateExecutionStatsForTests != nullptr) {
          aggregateExecutionStatsForTests->producerStates.fetch_add(
              thisOp().aggregate.producers.size(), std::memory_order_relaxed);
        }
        return new AggregateAccumulator(thisOp().aggregate,
            stateResource ? &*stateResource : nullptr);
      });
      if constexpr (Ordered) {
        driver.setOrdered(stateResource ? &*stateResource : std::pmr::get_default_resource());
      }
    }

    size_t facetBucketObservedBytes() const override {
      return saturatingAdd(op.facetBucketResidentBytes(),
          stateResource ? std::max(observedStateBytes, stateResource->bytes()) : 0);
    }

    api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) override {
      unused(resp);
      unused(sub);
      return nullptr;
    }

    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domainHandle) override {
      assert(domainHandle.isDeliverable());
      if (segnum == -1) {
        driver.completeEmpty();
        return;
      }

      auto& segment = thisOp().view->segments()[(size_t)segnum];
      DocSet* domain = domainHandle.get(segment);
      int32_t parts = thisOp().domainParts(segment, domain);
      auto accumulate = [&](AggregateAccumulator& accumulator) {
        if (parts == 1) SegmentWalk(*this, segment, domain).accumulate(accumulator, {}, {});
        else accumulateParts(tg, accumulator, segment, domain, parts);
      };
      if constexpr (Ordered) driver.contribute((size_t)segnum, accumulate);
      else driver.contribute(accumulate);
    }

    void addReadAhead(NumericReadAhead& ahead, int32_t segnum, const SegmentInput& input) override {
      if (!input.range || !takesColumnRange(segnum, *input.range)) return;
      ahead.pointsBetween((size_t)segnum, *thisOp().rangeExtremesInfo((size_t)segnum, input.range->field),
          [range = input.range->values](NumericReadAhead::Edge edge) {
            if (edge(range.lo) && range.hi != std::numeric_limits<int64_t>::max()) edge(range.hi + 1);
          });
    }

    // min and max of the column a range filters: the range's first and last
    // points in a segment where each document holds one value.
    bool takesColumnRange(int32_t segnum, const ColumnRange& range) override {
      return thisOp().rangeExtremesInfo((size_t)segnum, range.field) != nullptr;
    }

    void calcColumnRange(int32_t segnum, const ColumnRange& range) override {
      auto accumulate = [&](AggregateAccumulator& accumulator) {
        auto& segment = thisOp().view->segments()[(size_t)segnum];
        auto pool = MemPool::threadLocalPoolGuard();
        const auto& info = *thisOp().rangeExtremesInfo((size_t)segnum, range.field);
        luxir::ColumnRange window;
        PointsReader points(segment.postingsReader(), info,
                            PointsReader::windowIfCached(segment.postingsReader(), info, window));
        auto found = points.extremesIn(range.values, pool.pool().make_span<uint32_t>(points.maxPointsPerLeaf()),
                                       pool.pool().make_span<int64_t>(points.maxPointsPerLeaf()));
        skipCount(SkipStats::rangeExtremePointsArms);
        if (!found) return;
        std::array values{found->lo, found->hi};
        for (uint32_t i = 0; i < thisOp().aggregate.producers.size(); i++) {
          accumulator.addRawBatch(i, values, thisOp().extremeColumn(i)->columnType);
        }
      };
      if constexpr (Ordered) driver.contribute((size_t)segnum, accumulate);
      else driver.contribute(accumulate);
    }
  };

  class InlineCalc final : public InlineCalculator {
    // A producer's column read in keyed batches (columnRead): its raw values,
    // or, for a value count, whether each doc has a non-NaN value. A value
    // count of any other column takes each doc's count from valueCounts.
    struct KeyedRead {
      std::string_view column;
      FieldType::Type columnType = FieldType::NONE;
      BoundValueNode* node = nullptr;
      const AggregateStateOps* ops = nullptr;
      std::span<const AggregateConstant> arguments;
      uint32_t stateOffset = 0;
      bool count = false;
      BoundValueCounts* valueCounts = nullptr;

      IntColReader::BulkIterator* iterator() const {
        return node->bulkIterator ? &*node->bulkIterator : nullptr;
      }
    };
    std::vector<BoundAggregateInput> bindings;
    std::vector<KeyedRead> keyedReads;
    RequestMemResource finalizedResource;
    std::pmr::vector<__int128> finalizedValues;
    std::pmr::vector<double> finalizedDoubles;
    std::pmr::vector<uint64_t> finalizedValid;
    AggregateEvalScratch scratch;
    AggregateFailure segmentFailure = AggregateFailure::NONE;
    size_t trackedFinalizedBytes = 0;
    const DenseFacetStateOps* denseFacetState;
    BucketValueType resultType;
    uint32_t entryBytes;
    bool keyedBatches;
    // keyedBatches, or every input of this segment a bare column with a keyed
    // raw batch (a reducer over a column holding one value per document).
    bool segmentKeyedBatches;

    ExprStatsOp& thisOp() { return (ExprStatsOp&)getOp(); }

    AggregateStateView state(void* entry) {
      assert(denseFacetState == nullptr);
      return AggregateStateView(thisOp().aggregate, entry);
    }

    BucketScalar finishState(void* entry, int64_t count) {
      BucketScalar result;
      if (denseFacetState != nullptr) {
        result = denseFacetState->finish(entry, count);
        result.nature = thisOp().aggregate.root().nature;
      } else {
        result = state(entry).finish(scratch);
      }
      return result;
    }

    void addGenericDoc(void* entry, int32_t docid) {
      if (segmentFailure != AggregateFailure::NONE) {
        state(entry).fail(segmentFailure);
        return;
      }
      try {
        if (bindings.size() == 1) {
          bindings.front().accumulatePoint(entry, docid);
        } else {
          for (BoundAggregateInput& binding : bindings) {
            binding.accumulatePoint(entry, docid);
          }
        }
      } catch (const ValueEvaluationError&) {
        state(entry).fail(AggregateFailure::VALUE_EVALUATION);
      }
    }

    void addDenseDoc(void* entry, int32_t docid) {
      if (segmentFailure != AggregateFailure::NONE) {
        denseFacetState->fail(entry, segmentFailure);
        return;
      }
      // resolveDenseFacetState proved a scalar column present on every doc.
      // Its value rank is therefore the doc id: skip the generic iterator's
      // missing checks and feed the raw column value straight to packed state.
      assert(bindings.size() == 1);
      auto* iterator = bindings.front().columnIterator;
      assert(iterator != nullptr);
      denseFacetState->accumulateRawPoint(
          entry, iterator->values().valueAt(docid));
    }

    bool valid(size_t slot) const {
      return (finalizedValid[slot / 64] & (uint64_t{1} << (slot % 64))) != 0;
    }

    int compareResults(size_t a, size_t b) const {
      bool aValid = valid(a);
      bool bValid = valid(b);
      if (!aValid || !bValid) return (int)aValid - (int)bValid;
      if (resultType == BucketValueType::DOUBLE) {
        double aValue = finalizedDoubles[a];
        double bValue = finalizedDoubles[b];
        return aValue < bValue ? -1 : (aValue > bValue ? 1 : 0);
      }
      __int128 aValue = finalizedValues[a];
      __int128 bValue = finalizedValues[b];
      return aValue < bValue ? -1 : (aValue > bValue ? 1 : 0);
    }

    size_t finalizedCapacityBytes() const {
      return finalizedValues.capacity() * sizeof(__int128)
          + finalizedDoubles.capacity() * sizeof(double) + finalizedValid.capacity() * sizeof(uint64_t);
    }

    void trackFinalizedCapacity() {
      size_t bytes = finalizedCapacityBytes();
      if (bytes == trackedFinalizedBytes
          || inlineAggregateStatsForTests == nullptr) {
        trackedFinalizedBytes = bytes;
        return;
      }
      auto& stats = *inlineAggregateStatsForTests;
      size_t current = bytes > trackedFinalizedBytes
          ? stats.finalizedBytes.fetch_add(
                bytes - trackedFinalizedBytes, std::memory_order_relaxed)
                + bytes - trackedFinalizedBytes
          : stats.finalizedBytes.fetch_sub(
                trackedFinalizedBytes - bytes, std::memory_order_relaxed)
                - (trackedFinalizedBytes - bytes);
      size_t peak = stats.peakFinalizedBytes.load(std::memory_order_relaxed);
      while (peak < current
             && !stats.peakFinalizedBytes.compare_exchange_weak(
                 peak, current, std::memory_order_relaxed)) {}
      trackedFinalizedBytes = bytes;
    }

  public:
    InlineCalc(SearchOp& op, Calculator* parent, int64_t slot,
               int64_t numSlots)
        : InlineCalculator(op, parent, slot, numSlots),
          finalizedResource(op.req.memoryTracker, "finalized values", "group aggregate state"),
          finalizedValues(&finalizedResource), finalizedDoubles(&finalizedResource), finalizedValid(&finalizedResource),
          denseFacetState(static_cast<ExprStatsOp&>(op).denseFacetState),
          resultType(static_cast<ExprStatsOp&>(op).aggregate.root().type),
          entryBytes(op.inlineEntryBytes()),
          keyedBatches(static_cast<ExprStatsOp&>(op).inlinesAsColumnBatch()
              && (denseFacetState == nullptr
                  || denseFacetState->accumulateKeyedRawBatch != nullptr)),
          segmentKeyedBatches(keyedBatches) {
      if (inlineAggregateStatsForTests != nullptr) {
        inlineAggregateStatsForTests->stateBytesPerBucket.store(
            entryBytes, std::memory_order_relaxed);
      }
    }

    ~InlineCalc() override {
      if (trackedFinalizedBytes != 0
          && inlineAggregateStatsForTests != nullptr) {
        inlineAggregateStatsForTests->finalizedBytes.fetch_sub(
            trackedFinalizedBytes, std::memory_order_relaxed);
      }
    }

    void insert(void* entry, int32_t docid) override {
      if (denseFacetState != nullptr) {
        denseFacetState->init(entry);
      } else {
        state(entry).init();
      }
      if (denseFacetState != nullptr) addDenseDoc(entry, docid);
      else addGenericDoc(entry, docid);
    }

    void update(void* entry, int32_t docid) override {
      if (denseFacetState != nullptr) addDenseDoc(entry, docid);
      else addGenericDoc(entry, docid);
    }

    bool acceptsKeyedBatches() const override { return segmentKeyedBatches; }

    void initEntry(void* entry) override {
      if (denseFacetState != nullptr) {
        denseFacetState->init(entry);
      } else {
        state(entry).init();
      }
    }

    void failState(void* entry) {
      if (denseFacetState != nullptr) {
        denseFacetState->fail(entry, segmentFailure);
      } else {
        state(entry).fail(segmentFailure);
      }
    }

    // The value count of each batch doc, from the column shape.
    static void countDocValues(const KeyedRead& keyed, std::span<const int32_t> docs,
                               int64_t* counts) {
      for (size_t i = 0; i < docs.size(); i++) counts[i] = keyed.valueCounts->count(docs[i]);
    }

    static bool rawIsNaN(int64_t raw, FieldType::Type columnType) {
      if (columnType == FieldType::DOUBLE) return std::isnan(sortableInt64ToDouble(raw));
      if (columnType == FieldType::FLOAT) return std::isnan(sortableInt32ToFloat((int32_t)raw));
      return false;
    }

    // count(column) of each batch doc: 1 for a non-NaN value, else 0, as
    // count() evaluated per document gives.
    static void countValues(const InlineColumnBatch::Column& column, size_t docs,
                            FieldType::Type columnType, int64_t* counts) {
      std::fill(counts, counts + docs, 0);
      for (uint32_t j = 0; j < column.size; j++) {
        counts[column.position(j)] = !rawIsNaN(column.raw[j], columnType);
      }
    }

    const InlineColumnBatch::Column& read(const KeyedRead& keyed, InlineColumnBatch& columns) {
      return columns.read(keyed.column, keyed.columnType,
                          keyed.node->column ? &*keyed.node->column : nullptr, keyed.iterator());
    }

    void updateKeyedBatch(char* states, size_t stride,
                          std::span<const int64_t> keys,
                          InlineColumnBatch& columns) override {
      assert(segmentKeyedBatches);
      if (segmentFailure != AggregateFailure::NONE) {
        for (int64_t key : keys) failState(states + (size_t)key * stride);
        return;
      }
      for (const KeyedRead& keyed : keyedReads) {
        if (keyed.count || keyed.valueCounts != nullptr) {
          int64_t counts[InlineColumnBatch::MAX_DOCS];
          if (keyed.count) {
            countValues(read(keyed, columns), keys.size(), keyed.columnType, counts);
          } else {
            countDocValues(keyed, columns.docs(), counts);
          }
          keyed.ops->accumulateKeyedRawBatch(states + keyed.stateOffset, stride, keys,
              std::span<const int64_t>(counts, keys.size()), FieldType::INT, keyed.arguments);
          continue;
        }
        const auto& column = read(keyed, columns);
        if (column.size == 0) continue;
        std::span<const int64_t> keySpan(column.dense ? keys.data() : column.keys.data(),
                                          column.size);
        std::span<const int64_t> valueSpan(column.raw.data(), column.size);
        if (denseFacetState != nullptr) {
          denseFacetState->accumulateKeyedRawBatch(states, stride, keySpan, valueSpan);
        } else {
          keyed.ops->accumulateKeyedRawBatch(states + keyed.stateOffset, stride, keySpan,
              valueSpan, keyed.columnType, keyed.arguments);
        }
      }
    }

    void updateEntryBatch(std::span<char* const> entries, size_t offset,
                          InlineColumnBatch& columns) override {
      assert(segmentKeyedBatches);
      if (segmentFailure != AggregateFailure::NONE) {
        for (char* entry : entries) failState(entry + offset);
        return;
      }
      for (const KeyedRead& keyed : keyedReads) {
        if (keyed.count || keyed.valueCounts != nullptr) {
          int64_t counts[InlineColumnBatch::MAX_DOCS];
          if (keyed.count) {
            countValues(read(keyed, columns), entries.size(), keyed.columnType, counts);
          } else {
            countDocValues(keyed, columns.docs(), counts);
          }
          size_t at = offset + keyed.stateOffset;
          for (size_t i = 0; i < entries.size(); i++) {
            keyed.ops->accumulateRawPoint(entries[i] + at, counts[i], FieldType::INT,
                                          keyed.arguments);
          }
          continue;
        }
        const auto& column = read(keyed, columns);
        if (denseFacetState != nullptr) {
          for (uint32_t j = 0; j < column.size; j++) {
            denseFacetState->accumulateRawPoint(entries[column.position(j)] + offset,
                                                column.raw[j]);
          }
          continue;
        }
        size_t at = offset + keyed.stateOffset;
        for (uint32_t j = 0; j < column.size; j++) {
          keyed.ops->accumulateRawPoint(entries[column.position(j)] + at, column.raw[j],
                                        keyed.columnType, keyed.arguments);
        }
      }
    }

    void updateRun(char* entry, InlineColumnBatch& columns) override {
      assert(segmentKeyedBatches);
      if (segmentFailure != AggregateFailure::NONE) {
        failState(entry);
        return;
      }
      static constexpr std::array<int64_t, InlineColumnBatch::MAX_DOCS> ZERO_KEYS{};
      for (const KeyedRead& keyed : keyedReads) {
        if (keyed.count || keyed.valueCounts != nullptr) {
          // A value count over the run: its total, once.
          int64_t present = 0;
          if (keyed.count) {
            const auto& column = read(keyed, columns);
            for (uint32_t j = 0; j < column.size; j++) {
              present += !rawIsNaN(column.raw[j], keyed.columnType);
            }
          } else {
            for (int32_t doc : columns.docs()) present += keyed.valueCounts->count(doc);
          }
          keyed.ops->accumulateRawPoint(entry + keyed.stateOffset, present, FieldType::INT,
                                        keyed.arguments);
          continue;
        }
        const auto& column = read(keyed, columns);
        if (column.size == 0) continue;
        std::span<const int64_t> valueSpan(column.raw.data(), column.size);
        std::span<const int64_t> zeroKeys(ZERO_KEYS.data(), column.size);
        if (denseFacetState != nullptr) {
          denseFacetState->accumulateKeyedRawBatch(entry, 0, zeroKeys, valueSpan);
        } else if (keyed.ops->accumulateRawBatch != nullptr) {
          keyed.ops->accumulateRawBatch(entry + keyed.stateOffset, valueSpan,
                                        keyed.columnType, keyed.arguments);
        } else {
          keyed.ops->accumulateKeyedRawBatch(entry + keyed.stateOffset, 0, zeroKeys,
              valueSpan, keyed.columnType, keyed.arguments);
        }
      }
    }

    void merge(void* target, void* from) override {
      if (denseFacetState != nullptr) {
        denseFacetState->merge(target, from);
      } else {
        state(target).merge(state(from));
      }
    }

    void mergeNew(void* target, void* from) override {
      if (denseFacetState != nullptr) {
        denseFacetState->init(target);
        denseFacetState->merge(target, from);
      } else {
        state(target).init();
        state(target).merge(state(from));
      }
    }

    void beginFinalize(size_t entries) override {
      finalizedValues.clear();
      finalizedDoubles.clear();
      if (resultType == BucketValueType::DOUBLE) finalizedDoubles.reserve(entries);
      else finalizedValues.reserve(entries);
      finalizedValid.assign((entries + 63) / 64, 0);
      trackFinalizedCapacity();
    }

    // The value of a bucket no document reached: an initialized state
    // finished, as an empty domain outside the count pass gives (value_count
    // gives 0). A dense average state only exists for non-empty buckets.
    BucketScalar emptyValue() {
      if (denseFacetState != nullptr) {
        return BucketScalar::missing(resultType, thisOp().aggregate.root().nature);
      }
      std::vector<std::max_align_t> emptyState(
          (entryBytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
      initEntry(emptyState.data());
      return finishState(emptyState.data(), 0);
    }

    void finalize(void* entry, int64_t count) override {
      pushFinalized(finishState(entry, count));
    }

    void finalizeEmpty() override {
      pushFinalized(emptyValue());
    }

    void pushFinalized(const BucketScalar& result) {
      size_t slot = resultType == BucketValueType::DOUBLE ? finalizedDoubles.size() : finalizedValues.size();
      if (result.valid) {
        finalizedValid[slot / 64] |= uint64_t{1} << (slot % 64);
      }
      if (resultType == BucketValueType::DOUBLE) finalizedDoubles.push_back(result.doubleValue);
      else finalizedValues.push_back(result.intValue);
    }

    BucketScalar finalizedValue(size_t slot);

    int compare(size_t a, size_t b) override {
      return compareResults(a, b);
    }

    bool isMissing(size_t entry) override {
      return !valid(entry);
    }

    void startSeg(int32_t segnum) override {
      bindings.clear();
      keyedReads.clear();
      segmentFailure = AggregateFailure::NONE;
      try {
        MemPool& pool = MemPool::threadLocal();
        auto& segment = thisOp().view->segments()[(size_t)segnum];
        bindings = bindAggregateInputs(thisOp().aggregate, pool, segment, thisOp().fields);
      } catch (const ValueEvaluationError&) {
        bindings.clear();
        segmentFailure = AggregateFailure::VALUE_EVALUATION;
      }
      segmentKeyedBatches = keyedBatches || (denseFacetState == nullptr
          && !thisOp().aggregate.hasIndirectStates && !bindings.empty()
          && std::ranges::all_of(bindings, [](const BoundAggregateInput& binding) {
               const auto& state = binding.producer->resolved.state;
               return binding.bareColumn && state.inlineCapable
                   && state.accumulateKeyedRawBatch != nullptr
                    && state.accumulateRawPoint != nullptr;
             }));
      if (!segmentKeyedBatches) return;
      keyedReads.reserve(bindings.size());
      for (BoundAggregateInput& binding : bindings) {
        // A reducer over a single-valued column reads that column's values.
        uint32_t node = binding.columnNode;
        ColumnRead how = ColumnRead::VALUES;
        BoundValueCounts* valueCounts = nullptr;
        if (binding.valueCounts != nullptr) {
          how = sharedRead(*binding.producer);
          if (how == ColumnRead::NONE) valueCounts = binding.valueCounts;
        } else if (keyedBatches) {
          how = columnRead(*binding.producer, node);
          assert(how != ColumnRead::NONE);
        }
        const ValueNode& column = binding.producer->input->nodes[node];
        keyedReads.push_back({column.text, column.columnType, &binding.values->nodes[node],
                              &binding.producer->resolved.state, binding.arguments,
                              binding.producerStateOffset, how == ColumnRead::COUNT, valueCounts});
      }
    }

    void LUXIR_NOINLINE rewind() override {
      // Bare-column inputs bypass the expression reader's restart detection.
      // Rebuild only those iterators when the driver starts another doc walk.
      for (KeyedRead& keyed : keyedReads) {
        if (!keyed.node->column) continue;
        keyed.node->bulkIterator.reset();
        keyed.node->bulkIterator.emplace(*keyed.node->column);
      }
      for (BoundAggregateInput& binding : bindings) {
        if (binding.columnIterator == nullptr) continue;
        auto& node = binding.values->nodes[binding.columnNode];
        node.bulkIterator.reset();
        node.bulkIterator.emplace(*node.column);
        binding.columnIterator = &*node.bulkIterator;
      }
    }

    void endSeg(int32_t segnum) override {
      unused(segnum);
      bindings.clear();
      keyedReads.clear();
      segmentFailure = AggregateFailure::NONE;
      segmentKeyedBatches = keyedBatches;
    }

    void fillResult(std::span<char*> entries,
                    std::span<const int64_t> counts) override {
      assert(entries.size() == counts.size());

      auto& mr = op.req.lastResponse->mr;
      auto* value = getTarget(nullptr, [&](api::Val& target) {
        auto& arr = oneofMut<api::ArrVal>(target);
        if (arr.v.empty()) build::allocArray(arr.v, entries.size(), mr);
      });
      auto& arr = oneofMut<api::ArrVal>(*value);
      std::optional<BucketScalar> empty;
      thisOp().withOutput(thisOp().flags, mr, [&](auto output) {
        for (size_t i = 0; i < entries.size(); i++) {
          if (entries[i] == nullptr && !empty) empty = emptyValue();
          BucketScalar result = entries[i] == nullptr ? *empty : finishState(entries[i], counts[i]);
          thisOp().warnFailure(result);
          writeOutputValue(const_cast<api::Val&>(arr.v[i]), result, output, mr);
          if (entries[i] != nullptr) entries[i] += entryBytes;
        }
      });
    }
  };

  class ColumnReplayExecutor final : public FacetChildExecutor {
    ExprStatsOp& child;
    SearchOp::Calculator& parent;
    StringFacetColumnSource source;
    StrFacetSelectedOrdMap::Selected selectedBuckets;
    std::string chargeDetail;
    std::optional<RequestMemResource> stateResource;
    std::vector<std::byte> states;
    std::vector<std::byte> mergedStates;
    AggregateEvalScratch scratch;
    size_t chargedBytes = 0;
    size_t initializedStates = 0;
    size_t initializedMergedStates = 0;
    uint32_t stride;

    void releaseStates() {
      if (stateResource) {
        while (initializedStates != 0) state((int32_t)--initializedStates).destroy();
        while (initializedMergedStates != 0) {
          AggregateStateView(child.aggregate,
              mergedStates.data() + --initializedMergedStates * stride).destroy();
        }
      }
      initializedStates = 0;
      initializedMergedStates = 0;
      std::vector<std::byte>().swap(states);
      std::vector<std::byte>().swap(mergedStates);
      if (chargedBytes != 0) child.req.memoryTracker.release(chargedBytes);
      chargedBytes = 0;
    }

    AggregateStateView state(int32_t owner) {
      assert(owner >= 0 && owner < (int32_t)source.buckets.size());
      return AggregateStateView(
          child.aggregate, states.data() + (size_t)owner * stride);
    }

    void* stateStorage(int32_t owner) {
      assert(owner >= 0 && owner < (int32_t)source.buckets.size());
      return states.data() + (size_t)owner * stride;
    }

    void failOwners(std::span<const int32_t> owners) {
      for (int32_t owner : owners) {
        state(owner).fail(AggregateFailure::VALUE_EVALUATION);
      }
    }

    void replaySegment(int32_t segnum) {
      static constexpr size_t BATCH_SIZE = 256;
      auto poolGuard = MemPool::threadLocalPoolGuard();
      auto& segment = child.view->segments()[(size_t)segnum];
      int32_t maxDoc = segment.maxDoc();

      auto* info = source.segInfos.at((size_t)segnum);
      const auto* ord = info ? info->ordColumn() : nullptr;
      if (!ord) return;
      OrdColReader parentColumn(segment.postingsReader(), *info);
      auto mapping = source.ordMap.getSegToGlobal(segnum);
      StrFacetSelectedOrdMap selected(mapping, selectedBuckets);

      std::vector<BoundAggregateInput> bindings;
      bool bindingFailed = false;
      try {
        bindings = bindAggregateInputs(
            child.aggregate, poolGuard.pool(), segment, child.fields);
      } catch (const ValueEvaluationError&) {
        bindings.clear();
        bindingFailed = true;
      }
      std::array<int32_t, BATCH_SIZE> docs;
      std::array<size_t, BATCH_SIZE + 1> ownerOffsets;
      std::vector<int32_t> ownerIds;
      std::array<ScalarValueResult, BATCH_SIZE> values;
      std::vector<std::vector<ScalarValueResult>> ownerValues(
          source.buckets.size());
      ownerIds.reserve(BATCH_SIZE);
      size_t docCount = 0;

      auto flush = [&] {
        if (docCount == 0) return;
        std::span<const int32_t> docBatch(docs.data(), docCount);
        for (BoundAggregateInput& binding : bindings) {
          if (binding.valueCounts != nullptr) {
            for (size_t i = 0; i < docCount; i++) {
              for (size_t owner = ownerOffsets[i]; owner < ownerOffsets[i + 1]; owner++) {
                binding.accumulatePoint(stateStorage(ownerIds[owner]), docs[i]);
              }
            }
            continue;
          }
          if (!binding.scalar()) {
            for (size_t i = 0; i < docCount; i++) {
              auto owners = std::span<const int32_t>(ownerIds).subspan(
                  ownerOffsets[i], ownerOffsets[i + 1] - ownerOffsets[i]);
              try {
                binding.forEachValue(docs[i], [&](const ValueResult& value) {
                  for (int32_t owner : owners) state(owner).add(binding.producerIndex, value);
                });
              } catch (const ValueEvaluationError&) {
                failOwners(owners);
              }
            }
            continue;
          }
          try {
            binding.evalBatch(docBatch,
                              std::span<ScalarValueResult>(values.data(),
                                                           docCount));
          } catch (const ValueEvaluationError&) {
            for (size_t i = 0; i < docCount; i++) {
              try {
                ValueResult value = binding.evalPoint(docs[i]);
                if (!value.valid) {
                  values[i] = ScalarValueResult{};
                } else if (binding.producer->input->root().type
                           == ValueType::DOUBLE) {
                  values[i] = ScalarValueResult::floating(value.doubleValue);
                } else {
                  values[i] = ScalarValueResult::integer(value.intValue);
                }
              } catch (const ValueEvaluationError&) {
                values[i] = ScalarValueResult{};
                failOwners(std::span<const int32_t>(
                    ownerIds.data() + ownerOffsets[i],
                    ownerOffsets[i + 1] - ownerOffsets[i]));
              }
            }
          }
          for (std::vector<ScalarValueResult>& routed : ownerValues) {
            routed.clear();
          }
          for (size_t i = 0; i < docCount; i++) {
            for (size_t owner = ownerOffsets[i];
                 owner < ownerOffsets[i + 1]; owner++) {
              ownerValues[(size_t)ownerIds[owner]].push_back(values[i]);
            }
          }
          for (size_t owner = 0; owner < ownerValues.size(); owner++) {
            if (!ownerValues[owner].empty()) {
              binding.accumulateBatch(
                  stateStorage((int32_t)owner), ownerValues[owner]);
            }
          }
        }
        docCount = 0;
        ownerIds.clear();
      };

      selected.visit([&](const auto& selectedMap) {
        DocSet* domain = source.domains[(size_t)segnum].get();
        forEachSelectedBucketDoc(
            domain, parentColumn, maxDoc, selectedMap, child.req.memoryTracker, child.name,
            [&](int32_t docid,
                std::span<const int32_t> owners) LUXIR_INLINE {
              if (bindingFailed) {
                failOwners(owners);
              } else {
                if (docCount == docs.size()) flush();
                docs[docCount] = docid;
                ownerOffsets[docCount] = ownerIds.size();
                ownerIds.insert(ownerIds.end(), owners.begin(), owners.end());
                docCount++;
                ownerOffsets[docCount] = ownerIds.size();
              }
            });
      });
      flush();
    }

    class ResultWriter final : public SearchOp::Calculator {
      ExprStatsOp& child;

    public:
      ResultWriter(ExprStatsOp& child, SearchOp::Calculator& parent,
                   int64_t numSlots)
          : Calculator(child, &parent, -1, numSlots), child(child) {}

      api::Val* getTargetForSub(SearchResponse* resp,
                                SearchOp& sub) override {
        unused(resp);
        unused(sub);
        return nullptr;
      }

      void calc(FanoutScope* tg, int32_t segnum,
                DomainHandle domain) override {
        unused(tg);
        unused(segnum);
        unused(domain);
        assert(false);
      }

      void write(std::span<const BucketScalar> results,
                 std::span<const SelectedFacetBucket<std::string_view>> buckets) {
        for (const BucketScalar& result : results) child.warnFailure(result);
        auto& mr = child.req.lastResponse->mr;
        auto* value = getTarget(nullptr, [&](api::Val& target) {
          auto& arr = oneofMut<api::ArrVal>(target);
          if (arr.v.empty()) build::allocArray(arr.v, buckets.size(), mr);
        });
        auto& arr = oneofMut<api::ArrVal>(*value);
        child.withOutput(child.flags, mr, [&](auto output) {
          for (const auto& bucket : buckets) {
            assert(bucket.owner.value >= 0);
            assert(bucket.output.value >= 0);
            writeOutputValue(const_cast<api::Val&>(arr.v[(size_t)bucket.output.value]),
                             results[(size_t)bucket.owner.value], output, mr);
          }
        });
      }
    };

  public:
    ColumnReplayExecutor(ExprStatsOp& child, SearchOp::Calculator& parent,
                         const StringFacetColumnSource& source)
        : child(child), parent(parent), source(source),
          selectedBuckets(StrFacetSelectedOrdMap::selectedBuckets(source.buckets)),
          chargeDetail(fmt::format("facet '{}' metric '{}'",
                                   parent.getOp().name, child.name)),
          stride(AggregateStateView::bytes(child.aggregate)) {
      if (child.aggregate.hasIndirectStates) {
        stateResource.emplace(child.req.memoryTracker, chargeDetail, FACET_STATE_BREAKER);
      }
    }

    ~ColumnReplayExecutor() override {
      releaseStates();
    }

    FacetFeedKind feedKind() const override {
      return FacetFeedKind::STRING_COLUMN_REPLAY;
    }

    // Capability only. AUTO stays on bucket domains until the aggregate replay
    // benchmark establishes a crossover rule.
    bool dominatesBucketDomains() const override { return false; }

    void execute() override {
      size_t numOwners = source.buckets.size();
      bool ordered = child.orderSensitive && source.domains.size() > 1;
      size_t arrays = ordered ? 2 : 1;
      if (numOwners > std::numeric_limits<size_t>::max() / stride / arrays) {
        child.req.memoryTracker.chargeOverflow(
            FACET_STATE_BREAKER, chargeDetail);
      }
      size_t bytes = numOwners * stride;
      if (bytes != 0) {
        chargedBytes = child.chargeFacetState(bytes * arrays, bytes * arrays, chargeDetail);
      }
      states.resize(bytes);
      if (ordered) mergedStates.resize(bytes);
      for (size_t owner = 0; owner < numOwners; owner++) {
        state((int32_t)owner).init(stateResource ? &*stateResource : nullptr);
        initializedStates++;
      }
      if (aggregateExecutionStatsForTests != nullptr) {
        aggregateExecutionStatsForTests->producerStates.fetch_add(
            numOwners * child.aggregate.producers.size(), std::memory_order_relaxed);
      }

      for (int32_t segnum = 0; segnum < (int32_t)source.domains.size();
           segnum++) {
        replaySegment(segnum);
        if (ordered) {
          if (segnum == 0) {
            states.swap(mergedStates);
            std::swap(initializedStates, initializedMergedStates);
          } else {
            for (size_t owner = 0; owner < numOwners; owner++) {
              AggregateStateView(child.aggregate, mergedStates.data() + owner * stride)
                  .merge(state((int32_t)owner));
            }
          }
          while (initializedStates != 0) state((int32_t)--initializedStates).destroy();
          if (segnum + 1 < (int32_t)source.domains.size()) {
            for (size_t owner = 0; owner < numOwners; owner++) {
              state((int32_t)owner).init(stateResource ? &*stateResource : nullptr);
              initializedStates++;
            }
            if (aggregateExecutionStatsForTests != nullptr) {
              aggregateExecutionStatsForTests->producerStates.fetch_add(
                  numOwners * child.aggregate.producers.size(), std::memory_order_relaxed);
            }
          }
        }
      }
      if (ordered) {
        states.swap(mergedStates);
        std::swap(initializedStates, initializedMergedStates);
      }

      std::vector<BucketScalar> results;
      results.reserve(numOwners);
      for (size_t owner = 0; owner < numOwners; owner++) {
        results.push_back(state((int32_t)owner).finish(scratch));
      }
      if (aggregateExecutionStatsForTests != nullptr) {
        aggregateExecutionStatsForTests->finishedStateBytes.fetch_add(
            stateResource ? stateResource->bytes() : 0, std::memory_order_relaxed);
      }
      ResultWriter(child, parent, (int64_t)numOwners)
          .write(results, source.buckets);
      releaseStates();
      if (aggregateExecutionStatsForTests != nullptr) {
        aggregateExecutionStatsForTests->retainedStateBytes.fetch_add(
            stateResource ? stateResource->bytes() : 0, std::memory_order_relaxed);
      }
    }
  };

  class PassiveCalc final : public Calculator {
  public:
    using Calculator::Calculator;
    api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) override { return nullptr; }
    void calc(FanoutScope* tg, int32_t segnum, DomainHandle domain) override {}
    void calcAll(FanoutScope* tg, std::span<const DomainHandle> domains) override {}
    // Reads nothing, so it leaves the choice to its leader, a sibling.
    bool takesColumnRange(int32_t segnum, const ColumnRange& range) override { return true; }
    void calcColumnRange(int32_t segnum, const ColumnRange& range) override {}
    size_t facetBucketObservedBytes() const override { return 0; }
  };

  Calculator* createCalculator(
      Calculator* parent, int64_t slot = -1, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) override {
    if (producerLeader) return new PassiveCalc(*this, parent, slot, numSlots, structural);
    if (orderSensitive) return new Calc<true>(*this, parent, slot, numSlots, structural);
    return new Calc<false>(*this, parent, slot, numSlots, structural);
  }

  InlineCalculator* createInlineCalculator(
      Calculator* parent, int64_t slot = -1,
      int64_t numSlots = -1) override {
    assert(canInline());
    return new InlineCalc(*this, parent, slot, numSlots);
  }

  bool canInline() override {
    // An inline leader would not write its followers' results. A serialized
    // state (a merge of $var states) is never inline: it is neither a sort key
    // nor a fixed-size entry.
    return !producerLeader && members.empty() && !aggregate.hasIndirectStates
        && aggregate.root().type != BucketValueType::BYTES
        && std::ranges::all_of(aggregate.producers, [](const AggregateProducer& producer) {
      return producer.resolved.state.inlineCapable
          && (producer.countsColumnValues()
              || (producer.input->root().type != ValueType::COLUMN_ONLY
                  && !valueArray(producer.input->root().type)));
    });
  }

  // Every producer reads a single-valued numeric column (columnRead: its
  // values, or a value count) or is the value count of any bare column, into
  // keyed raw states: the inline calculator then takes values per batch from
  // the facet's shared column reads (InlineColumnBatch), and other value
  // counts per document from the column shape.
  bool inlinesAsColumnBatch() const override {
    return !producerLeader && members.empty() && !aggregate.hasIndirectStates
        && std::ranges::all_of(aggregate.producers, [](const AggregateProducer& producer) {
      if (!producer.resolved.state.inlineCapable
          || producer.resolved.state.accumulateKeyedRawBatch == nullptr
          || producer.resolved.state.accumulateRawPoint == nullptr) return false;
      return producer.countsColumnValues() || sharedRead(producer) != ColumnRead::NONE;
    });
  }

  // Every producer reads a numeric column that may hold one value per
  // document in a segment though the field is multi-valued: a reducer over
  // it (singleValueReducerRead), its value count, or a single-valued column.
  // The inline calculator takes keyed batches in the segments where that
  // holds and folds per document in the others (InlineCalc::startSeg), so a
  // count pass may fold the op whatever the segments hold. Only states that
  // merge exactly qualify: the count pass merges segments in schedule order,
  // while a result-stage binding folds them in segment order.
  bool inlinesAsSegmentColumnBatch() const override {
    return !producerLeader && members.empty() && !aggregate.hasIndirectStates
        && std::ranges::all_of(aggregate.producers, [](const AggregateProducer& producer) {
      const AggregateStateOps& state = producer.resolved.state;
      if (!state.inlineCapable || state.accumulateKeyedRawBatch == nullptr
          || state.accumulateRawPoint == nullptr || !mergesExactly(producer)) {
        return false;
      }
      uint32_t node = 0;
      switch (columnRead(producer, node)) {
        case ColumnRead::VALUES: return !producer.input->nodes[node].columnMultiValued;
        case ColumnRead::COUNT: return true;
        case ColumnRead::NONE: return singleValueReducerRead(producer, node);
      }
      return false;
    });
  }

  uint32_t inlineEntryBytes() const override {
    return denseFacetState != nullptr ? denseFacetState->bytes
                                     : AggregateStateView::bytes(aggregate);
  }

  size_t facetBucketResidentBytes() const override {
    return producerLeader ? 0 : AggregateStateView::bytes(aggregate);
  }

  bool facetBucketGrows() const override { return !producerLeader && aggregate.hasIndirectStates; }

  FacetChildExecutor* bindFacetChild(
      const FacetChildContext& context) override {
    if (producerLeader || !members.empty()) return nullptr;
    if (inputDomain != nullptr || bucketDomain != nullptr || needsStructuralScope) return nullptr;
    if (context.stringColumn == nullptr) return nullptr;
    if (!std::ranges::all_of(aggregate.producers, [](const AggregateProducer& producer) {
          return producer.resolved.state.replayCapable;
        })) return nullptr;
    for (const auto& bucket : context.stringColumn->buckets) {
      if (!bucket.id.has_value()) return nullptr;
    }
    return new ColumnReplayExecutor(*this, context.parent,
                                    *context.stringColumn);
  }
};

} // namespace luxir
