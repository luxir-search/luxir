// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <google/protobuf/arena.h>

#include "luxir/search/DocIdRun.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/proto.h"
#include "luxir/value/ValueFunctionRegistry.h"
#include "luxir/value/ValueTypes.h"

namespace luxir {

class FieldResolver;
class Schema;
enum class OpClass;
struct ResolvedFieldHandle;

// Plugin value functions: a call such as distance(location, 3, 4) that reads
// the document through plugin code. A call is a value like any other: it can be
// sorted on, returned in _sort_, faceted on and used inside a larger
// expression. A sort on the bare call may also prune with a SortKeyPruner.
//
// Its arguments are literals, read once when the expression is parsed: a field
// name (resolved as a bare name in the same expression resolves it), a number, a quoted string,
// or a $variable holding a number or a string. They are not expressions.

// Which value of a multi-valued input the call reduces to. A sort's `mode`
// (min or max), or min(f(...)) and max(f(...)) around the call, pick MIN or
// MAX; what they mean is the function's (for a distance, usually the nearest
// or the farthest value).
enum class ValueCallMode : uint8_t { SINGLE, MIN, MAX };

// One argument of a call.
struct ValueCallArg {
  enum class Kind : uint8_t { NAME, NUMBER, STRING };
  Kind kind = Kind::NAME;
  // NAME: the identifier; STRING: the unescaped string; NUMBER: the literal
  // as written (empty for a variable).
  std::string_view text;
  // NUMBER: an int64 literal or variable (intValue holds it exactly).
  bool integer = false;
  int64_t intValue = 0;
  double doubleValue = 0;  // NUMBER: the value, integers included
  // The $variable the value came from, without the '$'; empty for a literal.
  std::string_view variable;
};

// A ValueCallContext failure: the parser reports it at the call's position.
class ValueCallError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The per-segment form of a call, made by PluginValueCall::bind for one bound
// value program (one thread). It lives in the segment's MemPool and is never
// destroyed, so it must be trivially destructible: keep column readers and
// iterators (they are) and allocate scratch from the pool.
class PluginValueBinding {
public:
  // The call's value for `doc`; ValueResult::missing(type) when it has none.
  // Docs arrive in any order. The value must be finite.
  virtual ValueResult evalPoint(int32_t doc) = 0;
  // The values of ascending `docs`; the default reads each with evalPoint.
  virtual void evalBatch(std::span<const int32_t> docs, std::span<ValueResult> out) {
    for (size_t i = 0; i < docs.size(); i++) out[i] = evalPoint(docs[i]);
  }
  // Bounds on every value in this segment (mayBeMissing set if a doc may have
  // none). nullopt: unbounded and possibly missing.
  virtual std::optional<ValueBounds> bounds() const { return std::nullopt; }

protected:
  ~PluginValueBinding() = default;
};

// What a pruner is made for: the primary clause of a sort on the bare call.
struct SortKeyPruneRequest {
  bool descending = false;
  ValueCallMode mode = ValueCallMode::SINGLE;
};

// Optional pruning for a sort whose primary clause is the bare call. The
// collector keeps the heap, the slots, the direction and the missing values;
// the pruner only says where in a segment docs that may still enter the heap
// lie. It is consulted only when the sort's missing values sort last with no
// literal and the heap's bottom has a value, so it never sees a missing key.
// One per collector (thread); setSegment comes first in each segment.
class SortKeyPruner {
public:
  virtual ~SortKeyPruner() = default;

  virtual void setSegment(const IndexReader::Segment& segment) = 0;

  // The competitive-doc contract of FieldComparator::competitiveBlocks, for a
  // full heap whose bottom key is `bottom` (its value only: a doc that ties
  // the bottom may still enter, on a later clause or doc order, so a run must
  // hold it): the first run [begin, end) at or after `from` that may hold a
  // doc beating or tying the bottom; docs between from and begin cannot.
  // begin == PostingsReader::END: no later doc of the segment can. The end is
  // where to be asked again; a run starting at `from` with a far end means
  // "no bound worth using yet". nullopt: none in this segment (asked no more
  // until the next one). The collector clamps the answer (begin to at least
  // from, end past begin), so a wrong answer never stalls the collector or
  // repeats a doc; a run that starts too early only costs time, but one that
  // starts too late loses docs. `sourceDocs` estimates the docs the query still produces
  // in the segment from `from` on: the work a candidate set must undercut.
  virtual std::optional<DocIdRun> competitiveDocs(const ValueResult& bottom, int32_t from,
                                                int64_t sourceDocs) = 0;

  // Optional seed windows: doc runs likely to hold the segment's best keys,
  // which the collector runs the query over before its sweep, so the heap
  // fills with real matches near the best keys and competitiveDocs prunes from
  // its first consult. Seeding changes only the visit order, so any answer is
  // sound: the collector sorts and merges the runs, clamps them to the segment,
  // drops empty ones and those already visited, and each doc is collected
  // once. `matches` is the heap's depth and `sourceDocs` estimates the docs
  // the query produces in the segment, so about matches * maxDoc / sourceDocs
  // docs hold the matches the heap needs. When a round leaves the heap short
  // (the query may be sparser near the best keys than overall), the collector
  // asks again, up to four more rounds, with `round` counting from 0 and
  // `collected` the docs the heap holds; a later round should offer the next
  // ring beyond the earlier ones. `bottom` is the heap's bottom key when
  // earlier segments filled the heap with a value there. Leave `out` empty to
  // sweep unseeded. offersSeedWindows is asked after setSegment.
  struct SeedRequest {
    int64_t matches = 0;
    int64_t sourceDocs = 0;
    std::optional<ValueResult> bottom;
    int32_t round = 0;
    int64_t collected = 0;
  };
  virtual bool offersSeedWindows() const { return false; }
  virtual void seedWindows(const SeedRequest& request, std::vector<DocIdRun>& out) {
    (void)request;
    (void)out;
  }
};

// One parsed call: immutable after make and shared by every thread of the
// request, so per-segment and per-collector state lives in what it makes.
class PluginValueCall {
public:
  virtual ~PluginValueCall() = default;

  // The result type, ValueType::INT64 or ValueType::DOUBLE. Asked once, when
  // the call is parsed.
  virtual ValueType resolve() const = 0;

  // The call over one segment, allocated from `pool` (pool.make<T>, which
  // checks that T is trivially destructible). Never null.
  virtual PluginValueBinding* bind(IndexReader::Segment& segment, MemPool& pool) const = 0;

  // A pruner for a sort whose primary clause is this call over `reader`, or
  // null (the default) to sort without one.
  virtual std::unique_ptr<SortKeyPruner> createPruner(IndexReader& reader,
                                                      const SortKeyPruneRequest& request) const {
    (void)reader;
    (void)request;
    return nullptr;
  }
};

// The row of a node that has its call from elsewhere: a name that stands for a value which
// the engine finds in its own way (see ValueExprOptions::matchKey).
const ValueFunction& engineValueFunction();

// What a function's make receives, valid for the duration of the call. The
// accessors throw ValueCallError naming the function and the argument.
class ValueCallContext {
  google::protobuf::Arena& arena;
  FieldResolver& fields;
  std::string_view opName;
  OpClass fieldOp;

  const ValueCallArg& arg(size_t i) const;

public:
  std::string_view name;  // the function's name
  ValueCallMode mode = ValueCallMode::SINGLE;
  std::span<const ValueCallArg> args;
  const Schema& schema;

  ValueCallContext(std::string_view name, ValueCallMode mode, std::span<const ValueCallArg> args,
                   const Schema& schema, FieldResolver& fields, std::string_view opName, OpClass fieldOp,
                   google::protobuf::Arena& arena)
      : arena(arena), fields(fields), opName(opName), fieldOp(fieldOp), name(name), mode(mode), args(args),
        schema(schema) {}

  // Throws unless the call has between min and max arguments.
  void arity(size_t min, size_t max) const;
  // Argument i as a field (a NAME or a STRING), resolved as a bare name in the
  // same expression resolves it: the field's sort variant in a sort
  // expression, its value variant elsewhere (see schema.md). Relative names
  // resolve within the current nested view; a descendant field is refused.
  const ResolvedFieldHandle& field(size_t i) const;
  // Argument i as a number (a double, also for an integer).
  double number(size_t i) const;
  // Argument i as an int64; a double argument is an error.
  int64_t integer(size_t i) const;
  // Argument i as a quoted string or a string $variable. The view lives as
  // long as the request.
  std::string_view string(size_t i) const;
  // Throws ValueCallError(message).
  [[noreturn]] void fail(std::string_view message) const;
  // Adds a line to ?explain=resolved, for example what the call resolved to.
  void note(std::string text) const;

  // The call object, on the request's arena: it is destroyed with the
  // request.
  template <class T, class... Args>
  const T* create(Args&&... args) const {
    return arenaCreate<T>(arena, std::forward<Args>(args)...);
  }
};

class PluginValueFunction {
public:
  virtual ~PluginValueFunction() = default;
  // The call `ctx` describes; throws (through ctx.fail) for bad arguments.
  // Never null.
  virtual const PluginValueCall* make(ValueCallContext& ctx) const = 0;
};

// Value functions registered by plugins. ValueFunctionRegistry::find falls
// through to this one, so a registered name reads as a function wherever a
// value expression is parsed. Filled during startup (initPlugins), then frozen.
class PluginValueFunctionRegistry {
  struct Row {
    std::unique_ptr<const PluginValueFunction> function;
    ValueFunction row;
  };
  // std::map: a row's ValueFunction (which a parsed node points at) and its
  // name (which the row's name views) never move.
  std::map<std::string, Row, std::less<>> rows;
  bool isFrozen = false;

public:
  static PluginValueFunctionRegistry& global();

  // The name is [a-z0-9_]+, does not start with a digit, and is not a value
  // or aggregate function of the language or one of its reserved names.
  // Throws std::invalid_argument on a bad, reserved or duplicate name or a
  // null function, std::logic_error after the freeze.
  void add(std::string name, std::unique_ptr<const PluginValueFunction> function);
  // The function's row in the value language, or null.
  const ValueFunction* find(std::string_view name) const;
  // Sorted.
  std::vector<std::string> names() const;
  bool frozen() const { return isFrozen; }
  void freeze() { isFrozen = true; }
};

}  // namespace luxir
