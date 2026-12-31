// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/schema/FieldType.h"
#include "luxir/util/ParamReader.h"
#include "luxir/util/geo.h"

// Plugin field types (FieldDef.plugin_type). The contract is in
// docs/dev/plugins.md#field-types. In short: a type splits each submitted
// value into outputs, which are representations of the field named
// <field>__<label> and compiled from ordinary FieldDefs, like variants.

namespace luxir {

struct ResolvedFieldHandle;
class Schema;

// What a definition of a plugin-typed field wrote: the type's name, its
// canonical params (a sorted JSON object) and its version. Part of each
// output's signature and persisted with the schema.
struct FieldTypeIdentity {
  std::string type;
  std::string params = "{}";
  uint32_t version = 1;

  bool operator==(const FieldTypeIdentity&) const = default;
  // {"name": type, "params": params, "version": version}, sorted.
  std::string json() const;
  static std::optional<FieldTypeIdentity> parse(std::string_view json);
};

// Who can name an output in a request.
enum class OutputAccess : uint8_t {
  PUBLIC,    // exact names, patterns and catalogs
  EXPLICIT,  // exact names only
  PRIVATE,   // only the owning type, through Schema::resolveOutput
};

// One output a type declares when the schema compiles.
struct PluginOutput {
  // [A-Za-z0-9_]+, as a variant label; shares the field's label space with
  // its authored variants, so a collision is a schema error.
  std::string label;
  // The output's FieldDef as JSON, e.g. {"type": "string", "index": "none",
  // "multi": true}: any built-in leaf type with its physical settings
  // (index, column, multi, analyzer, normalizer, dims, ...), compiled and
  // validated as a field's would be. parent, stored, stored_copy,
  // stored_resource, variants, defaults, plugin_type, ignore_malformed and
  // ignore_z_value are refused, as are the types id, nested, flattened and
  // sparse_vector.
  std::string def;
  OutputAccess access = OutputAccess::PRIVATE;
  // Whether a request may retrieve its values by name. PRIVATE outputs are
  // never retrievable.
  bool retrievable = false;
};

// The outputs a bare field name means, per operation class (output labels;
// empty leaves the class on the field itself, which supports nothing). Used
// for a plugin-typed field when its defaults do not override them, never for
// a field with a built-in type. A binding may name a private output.
struct PluginBindings {
  std::string search;   // match, phrase, prefix, fuzzy, wildcard, regex
  std::string value;    // term sets, ranges, facets, expressions
  std::string sort;     // sorts; empty uses value
  std::string exists;   // exists queries
  std::string primary;  // kNN and geo queries
};

// One pre-analyzed token for a TEXT output. Positions are >= 0 and
// non-decreasing within one document.
struct PluginToken {
  std::string_view term;
  int32_t position = 0;
};

class OutputSink;

// A document's values of the outputs a type's project() reads, in the order
// of PluginFieldType::projects: an int64 (or ArrInt) for integer outputs, a
// string (or ArrStr) for column-only string outputs, null when the document has
// none. A multi output gives arrays from the segments where some document has
// several values, and scalars from the others.
class OutputValues {
public:
  std::span<const api::Val> values;

  const api::Val* get(size_t i) const { return values[i].isNull() ? nullptr : &values[i]; }
};

// A field type a plugin registers. Immutable once its maker returns, and
// shared by every field, segment and thread using it.
class PluginFieldType {
public:
  // Declared by the maker, from the params. Sink calls address an output by
  // its index here (slot()).
  std::vector<PluginOutput> outputs;
  PluginBindings bindings;
  // The labels project() reads, each a column-only string or an integer
  // output with a column. Empty: the field itself is not retrievable.
  std::vector<std::string> projects;

  virtual ~PluginFieldType() = default;

  // Splits one submitted value (an object, array, string, number; never null)
  // into outputs. A plugin-typed field passes each value it receives, which a
  // multi field may receive as an array; a field with a built-in type passes
  // its value as its other branches receive it, after its shape and multi
  // checks. Nothing reaches the index unless this returns normally. Throw
  // std::invalid_argument (or DocumentError) for a value the type cannot
  // read: the document is rejected naming the field, or with
  // ignore_malformed the outputs are skipped. Any other exception is a fault
  // of the type and fails the document even with ignore_malformed.
  virtual void index(const api::Val& value, OutputSink& sink) const = 0;

  // The retrieved value of the field, from the outputs in `projects`; leave
  // `out` unset for none. Called only for a document with some value. `mr`
  // backs whatever `out` points at.
  virtual void project(const OutputValues& values, api::Val& out, std::pmr::memory_resource& mr) const {
    (void)values, (void)out, (void)mr;
  }

  // The params that decide what index() writes, as a JSON object with
  // defaults filled in, so spelling a default out changes nothing. Empty
  // uses the authored params.
  virtual std::string canonicalParams() const { return {}; }

  // Part of the identity: bump it when index() writes something an earlier
  // version's queries or project() cannot read.
  virtual uint32_t version() const { return 1; }

  // Whether this definition reads the data an earlier definition of the same
  // type wrote: `stored` is that definition's identity (canonical params and
  // version as written), which differs from this one's. Called on a schema
  // change and on every reopen, for each definition whose data a segment may
  // still hold. Must hold per value: merges combine an output's values from
  // several definitions without calling the type. False (the default) makes
  // a schema change fail while published segments hold the field's data,
  // and a reopen leaves the field unavailable, as a missing type does.
  virtual bool readsDataOf(const FieldTypeIdentity& stored) const {
    (void)stored;
    return false;
  }

  // The index of `label` in outputs; throws std::logic_error when absent.
  size_t slot(std::string_view label) const;
};

// A type as a schema definition made it: the registry name, its identity and
// the instance.
class RegisteredFieldType {
public:
  const std::string name;
  const FieldTypeIdentity identity;
  const std::unique_ptr<const PluginFieldType> type;

  RegisteredFieldType(std::string name, FieldTypeIdentity identity, std::unique_ptr<const PluginFieldType> type)
      : name(std::move(name)), identity(std::move(identity)), type(std::move(type)) {}

  // Whether this definition reads data written under `stored`.
  bool accepts(const FieldTypeIdentity& stored) const {
    return stored == identity || (stored.type == identity.type && type->readsDataOf(stored));
  }
};

// The FieldType of a plugin-typed field: no physical structures of its own.
// Its values live in its outputs; a bare name reaches them through the
// field's bindings, and nothing else on it supports an operation.
class PluginTypedFieldType final : public FieldType {
public:
  const std::string typeName;
  const std::string remedy;

  PluginTypedFieldType(std::string_view name, std::string typeName, std::string_view unavailable, int flags)
      : FieldType(name, FieldType::NONE, flags), typeName(std::move(typeName)),
        remedy(unavailable.empty() ? std::string("name one of its type's outputs, <field>__<label>")
                                   : "its field type is unavailable: " + std::string(unavailable)) {}

  uint32_t capabilities() const override { return 0; }
  std::string_view capabilityRemedy(uint32_t) const override { return remedy; }
  std::string_view typeLabel() const override { return typeName; }
  KeyProjection keyProjection() const override { return KeyProjection::NONE; }
  void signatureProps(SignatureProps& out) const override { out["type"] = "\"plugin\""; }
};

// Collects what PluginFieldType::index emits for one value, per output. The
// engine indexes it only once index() returns. Not thread-safe; one per field
// per inverter.
class OutputSink {
public:
  struct Slot {
    std::vector<api::Val> values;
    std::vector<GeoPoint> points;
    std::vector<PluginToken> tokens;
    bool empty() const { return values.empty() && points.empty() && tokens.empty(); }
  };

  // The compiled outputs, in declaration order.
  OutputSink(const RegisteredFieldType& owner, std::span<FieldType* const> outputs);

  // Backs strings, arrays and maps of values added with add(slot, Val). It is
  // released after each value.
  std::pmr::memory_resource& arena() { return memory; }

  // One value of any shape the output's type takes from a document (a vector
  // or a range object included). The value is kept as given: what it points
  // at must live until index() returns (the submitted value or arena()).
  void add(size_t slot, const api::Val& value);
  void add(size_t slot, std::string_view value);  // copied into the arena
  void add(size_t slot, int64_t value);
  void add(size_t slot, double value);
  // GEO_POINT outputs: a point in degrees; out of range throws
  // std::invalid_argument.
  void point(size_t slot, double latitude, double longitude);
  // TEXT outputs with positions: tokens that bypass the output's analyzer.
  // An output takes tokens or values in one document, not both. Terms are
  // copied into the arena.
  void tokens(size_t slot, std::span<const PluginToken> tokens);

  // Engine side.
  std::span<const Slot> slots() const { return entries; }
  void clear();
  size_t retainedBytes() const;
  const RegisteredFieldType& type() const { return owner; }

private:
  const RegisteredFieldType& owner;
  std::span<FieldType* const> outputs;
  std::vector<Slot> entries;
  std::pmr::monotonic_buffer_resource memory;

  Slot& take(size_t slot, std::string_view call, bool one);
};

// What a maker may read. Valid for the duration of the call.
struct FieldTypeContext {
  const ParamReader& params;  // the field's params; a param no read asked for is refused
};

// The field type registry: name -> maker. Filled during initPlugins(), then
// frozen; lookups after the freeze read an immutable table without locking.
class FieldTypeRegistry {
public:
  using Maker = std::function<std::unique_ptr<const PluginFieldType>(const FieldTypeContext&)>;

  static FieldTypeRegistry& global();

  // Names are [a-z0-9_]+ and not a built-in type name. A duplicate throws
  // std::invalid_argument; an add after freeze() throws std::logic_error.
  void add(std::string name, Maker maker);

  // Runs the maker over the definition's params and checks what it
  // declared. Throws std::invalid_argument (ParamError for params), naming
  // the registered types for an unknown one.
  std::shared_ptr<const RegisteredFieldType> make(const api::AnalyzerComponent& def) const;

  bool contains(std::string_view name) const { return makers.contains(name); }
  std::vector<std::string> names() const;  // sorted
  bool frozen() const { return isFrozen; }
  void freeze() { isFrozen = true; }

private:
  std::map<std::string, Maker, std::less<>> makers;
  bool isFrozen = false;
};

// Whether `name` is a built-in FieldDef type name ("string", "sparse_vector",
// ...), as the JSON dialect reads it.
bool builtinFieldTypeName(std::string_view name);

// The type of the plugin field a handle resolves (its owner), or null.
const PluginFieldType* pluginTypeOf(const ResolvedFieldHandle& field);

// The handle's plugin type as the plugin's own class, or null. Resolve once
// per weight or op, not per document.
template <class T>
const T* pluginType(const ResolvedFieldHandle& field) {
  return dynamic_cast<const T*>(pluginTypeOf(field));
}

}  // namespace luxir
