// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "luxir/api/luxir_index.hpp"

#include <boost/unordered/unordered_flat_map.hpp>
#include <memory>
#include <memory_resource>
#include <map>
#include <functional>
#include <optional>
#include <stdexcept>
#include "luxir/api/luxir_types.hpp"
#include "luxir/util/ApiError.h"
#include "luxir/util/StrRef.h"
#include "FieldType.h"
#include "FieldTypeRegistry.h"
#include "FieldSignature.h"
#include "SchemaBinding.h"
#include "SourceSettings.h"
#include "IndexSort.h"
#include "luxir/store/OutputStream.h"

namespace luxir {

class SynonymSet;

class MergePolicySpec;
class SegmentOverlaySpec;

// A user error in a schema definition (unknown parent, bad analyzer name,
// reserved-field violation, ...): INVALID_REQUEST / invalid_schema.
class SchemaError : public ApiError {
public:
  explicit SchemaError(const std::string& message)
    : ApiError(ErrorKind::INVALID_REQUEST, "invalid_schema", message) {}
};

using PhysicalFieldMap = boost::unordered_flat_map<std::string, std::shared_ptr<FieldType>,
                                                    PackedTermHash, PackedTermEqual>;

// SORT resolves the names of a sort expression (defaults.sort, falling back to value).
enum class OpClass { SEARCH, VALUE, EXISTS, RETRIEVE, SORT, PRIMARY };  // PRIMARY stays last: memos are sized by it
enum class FieldRole { PRIMARY, VARIANT };

// The plugin field type (FieldDef.plugin_type) of a logical field. Its outputs
// are among the field's variants, flagged FieldType::PLUGIN_OUTPUT.
struct PluginField {
  std::string typeName;
  // Null when the type is not registered, or refuses data the field may hold:
  // the field then has no outputs, and indexing a value fails the document.
  std::shared_ptr<const RegisteredFieldType> registered;
  std::string unavailable;  // why registered is null
  // The field also has a built-in type: its own value and representations stay.
  bool builtinPrimary = false;
  bool ignoreMalformed = false;
  std::vector<std::string> outputs;  // labels, in the type's declaration order
};

// One input shape, with source storage on the primary and independent physical bundles.
// Dynamic roots use the template's prototypes; their actual names live in handles.
struct LogicalField {
  enum class Shape { SCALAR, VECTOR, GEO, NESTED, RANGE };
  std::string name;
  std::shared_ptr<FieldType> primary;
  std::map<std::string, std::shared_ptr<FieldType>, std::less<>> variants;
  std::string search = "self";
  std::string value = "self";
  std::string sort = "self";
  // A plugin-typed field's type may bind these; other fields use self.
  std::string exists = "self";
  std::string primaryOp = "self";
  Shape shape = Shape::SCALAR;
  bool multi = false;
  size_t maxRootLength = 127;
  size_t maxPhysicalRootLength = 127;
  // Null unless the field names a plugin field type.
  std::shared_ptr<const PluginField> plugin;

  // The label a bare name means for `op`.
  const std::string& binding(OpClass op) const {
    switch (op) {
      case OpClass::SEARCH: return search;
      case OpClass::VALUE: return value;
      case OpClass::SORT: return sort;
      case OpClass::EXISTS: return exists;
      case OpClass::PRIMARY: return primaryOp;
      case OpClass::RETRIEVE: break;
    }
    static const std::string self = "self";
    return self;
  }
};

// Names are owned by the handle; pointers remain valid for the Schema lifetime.
// A dynamic root uses its template's FieldTypes and LogicalField. For hand-built
// schemas, owner == nullptr means a single representation with both bindings self.
// Consumers carry the handle through lowering instead of resolving its name again.
struct ResolvedFieldHandle {
  std::string logicalName;
  std::string physicalName;
  FieldType* fieldType;
  FieldRole role;
  const LogicalField* owner;
  std::string path;
  // A FLATTENED field's term operations see only the terms with this prefix:
  // "<key path>\0" for "field.key.path", "\0" (the bare leaf values) for the
  // root under SEARCH and VALUE. Empty otherwise.
  std::string flatPrefix = {};
};

// Schema lookup is immutable and never retains names supplied by a request.
class Schema {
public:
  using map_type = PhysicalFieldMap;

  map_type fieldTypeMap;
  SchemaBinding binding;
  FileDescriptor file;
  uint64_t gen_ = 0;          // schema generation, set when persisted
  std::string sourceDef_;     // serialized authored SchemaDef, before inheritance
  SourceSettings source;      // the document source store, from stored_resources._source_
  // SchemaDef.index_sort: the order merges write their documents in (see
  // SegmentMerger). Null keeps arrival order.
  IndexSortPtr indexSort;
  // Introduction generations for declared concrete and template representations, and for names
  // that are no longer declared and have a template's definition since another version.
  std::map<std::string, api::SchemaVersion, std::less<>> introducedGen;
  // SchemaDef.id_mode: what a document without an id does.
  api::SchemaDef::IdMode idMode = api::SchemaDef::IdMode::ALLOW_MISSING;
  // The authored merge_policy selection. Null selects the default policy.
  // The writer builds its policy from this spec.
  std::shared_ptr<const MergePolicySpec> mergePolicy;
  // SchemaDef.segment_overlays whose kind is registered, by name. Merges build
  // them for their outputs.
  std::vector<std::shared_ptr<const SegmentOverlaySpec>> segmentOverlays;
  std::map<std::string, std::shared_ptr<const SynonymSet>, std::less<>> synonymSets;
  // Encoded TopDocs with api::PADDED_PROTO_INPUT_BYTES trailing zeros.
  std::map<std::string, std::vector<std::byte>, std::less<>> searchSettings;
  // Manifest names ("<kind>.<name>") of stored overlays whose kind is not
  // registered: nothing builds them, and commits keep the ones already built.
  std::vector<std::string> unavailableOverlays;
  // Nonfatal notes from the schema update that produced this schema, for its
  // response (code, message); not persisted.
  std::vector<std::pair<std::string, std::string>> updateWarnings;
  std::span<const api::Warning> responseWarnings(std::pmr::memory_resource& arena) const;
  // SchemaDef.append_only: update requests carry no delete_ids, and documents
  // no ids (rejected or dropped, per appendOnlyDropIds).
  bool appendOnly = false;
  bool appendOnlyDropIds = false;
  // The definitions whose data each plugin-typed field (by field or template
  // name) may hold: the current one first, then earlier ones it accepted.
  // Persisted with the schema (SchemaInfo.plugin_fields).
  std::map<std::string, std::vector<FieldTypeIdentity>, std::less<>> pluginIdentities;

private:
  using logical_map = boost::unordered_flat_map<std::string, std::shared_ptr<const LogicalField>,
                                               PackedTermHash, PackedTermEqual>;
  logical_map logicalFields;
  struct RootField {
    const std::shared_ptr<FieldType>* primary = nullptr;
    const LogicalField* owner = nullptr;
  };

  // Leaves a plugin field without its type: no outputs, and its values fail.
  void disablePluginField(std::string_view name, std::string reason);
  RootField findComponent(std::string_view name) const;
  RootField findRoot(std::string_view root) const;
  const std::shared_ptr<FieldType>* findPhysical(std::string_view name) const;
  static std::shared_ptr<Schema> compile(const api::SchemaDef& def, const Schema* base,
                                         InvalidStopWords invalidStopWords);

public:
  Schema() = default;
  std::shared_ptr<Schema> withHistory(SchemaBinding binding, const Schema* previous) const;

  // Ingest accepts logical document keys only. The returned primary handle
  // exposes the owner and its variants for the later ingest dispatcher.
  ResolvedFieldHandle resolveInput(std::string_view docKey,
      std::function_ref<bool(std::string_view)> existing = [](std::string_view) { return false; }) const;
  ResolvedFieldHandle resolveFor(std::string_view name, OpClass op) const;
  // A key path inside a FLATTENED field ("field.key.path"), else nullopt.
  std::optional<ResolvedFieldHandle> resolveKeyPath(std::string_view name, OpClass op) const;
  bool isNestedPath(std::string_view path) const;
  void requirePath(std::string_view path) const;
  static std::string qualify(std::string_view path, std::string_view name);
  // Already-resolved physical access: no defaults or __self aliases.
  FieldType* physical(std::string_view name) const;
  // A plugin type's output of the field `field` resolves to, by label,
  // whatever its access: the route by which the type's own code (queries,
  // search ops, decorators, overlays) reaches its outputs.
  ResolvedFieldHandle resolveOutput(const ResolvedFieldHandle& field, std::string_view label) const;
  // The plugin field type of a field or template, or null.
  const PluginField* pluginField(std::string_view name) const;
  // The logical field (or template) a root name belongs to, or null.
  const LogicalField* logicalOwner(std::string_view root) const;

  // Concrete declarations plus roots observed in reader metadata. Search
  // bindings and variants must be indexed term-match fields. Names are sorted;
  // absent declared fields and variants of observed roots are included.
  std::vector<std::string> searchableFields(std::span<const std::string_view> physicalNames = {},
                                             std::string_view path = {}) const;
  FieldSignatures signatures(bool includeTemplates = false) const;
  void inheritIntroductions(const Schema* previous);
  // Keeps each plugin field's earlier definitions that its current one accepts.
  void inheritPluginIdentities(const Schema* previous);
  api::SchemaVersion introductionVersion(std::string_view physicalName) const;
  uint64_t introduction(std::string_view physicalName) const { return introductionVersion(physicalName).generation(); }
  size_t estimatedBytes() const;
  api::SchemaInfo storedInfo(std::pmr::memory_resource& arena) const;
  static std::shared_ptr<Schema> fromStored(const api::SchemaInfo& info, SchemaBinding binding);

  // Physical lookup includes suffix-template prototypes, never bindings or
  // __self aliases. Copy a shared_ptr before the Schema's lifetime ends.
  const std::shared_ptr<FieldType>& getFieldTypeEx(std::string_view name) const {
    auto* type = findPhysical(name);
    if (!type) throw RequestError("Field not found: " + std::string(name), "unknown_field");
    return *type;
  }

  std::shared_ptr<FieldType> getFieldTypeOrNull(std::string_view name) const {
    auto* type = findPhysical(name);
    return type ? *type : std::shared_ptr<FieldType>{};
  }

  FieldType* getFieldTypePtr(std::string_view name) const {
    auto* type = findPhysical(name);
    return type ? type->get() : nullptr;
  }

  // Build a Schema from a SchemaDef proto (fields + templates maps).
  // If base is provided (SET mode), the def is unioned into the base's
  // AUTHORED source def by name (a name in the def replaces the base entry
  // wherever it lived) and the whole merged graph is re-resolved, so replacing
  // a template also rebuilds fields that inherit from it.  The reserved "id"
  // and "_version_" fields are materialized when absent and validated when
  // present.  Throws SchemaError on definition errors.
  static std::shared_ptr<Schema> fromProto(const luxir::api::SchemaDef& def, const Schema* base = nullptr);

  // Emit the AUTHORED source def (parents and sparse presence preserved,
  // deterministic order: fields = id, _version_, then alpha; templates alpha).
  // This is what GET /_schema and gRPC SchemaResponse return; it is a valid
  // fromProto input that reproduces this schema exactly.
  void toProto(luxir::api::SchemaDef* def, std::pmr::memory_resource& arena) const;

  // Name rules.  A concrete field name is id-like: an ASCII letter followed by
  // ASCII letters, digits, or underscores. Dots separate nested path components.
  // The full name is at most 127 bytes (field names
  // land in filenames).  The leading-underscore namespace is reserved for the
  // engine; "_version_" is the one reserved name accepted here.  A template
  // name is '_' followed by ASCII letters, digits, or underscores: a suffix
  // pattern ("_s") or an abstract parent type ("_body_"; anything with a
  // second underscore can never suffix-match, since matching anchors on the
  // LAST underscore of a field name).
  static bool validFieldName(std::string_view name);
  static bool validTemplateName(std::string_view name);
  static bool validVariantLabel(std::string_view label);
  static bool validDeclaredVariantLabel(std::string_view label);

  // Create the default schema with built-in fields.
  static std::shared_ptr<Schema> createDefaultSchema(bool newCollection = false);

  // Legacy alias
  static std::shared_ptr<Schema> createSchema() {
    return createDefaultSchema();
  }
};

} // namespace luxir
