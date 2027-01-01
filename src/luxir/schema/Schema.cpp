// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "Schema.h"
#include "GeneratedFieldName.h"
#include "luxir/api/settings_merge.h"
#include "luxir/query/Synonyms.h"
#include "luxir/reader/Space.h"
#include "luxir/util/log.h"
#include <algorithm>
#include <cmath>
#include <memory_resource>
#include "luxir/api/build.h"
#include "luxir/api/padded_input.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/api/luxir_index.hpp"
#include "luxir/index/MergePolicyRegistry.h"
#include "luxir/index/SegmentOverlayRegistry.h"
#include "luxir/util/log.h"

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <cstddef>
#include <span>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace luxir {

using FieldClass = luxir::api::FieldDef_::FieldClass;
using IndexMode = luxir::api::FieldDef_::IndexMode;
using LongTerms = luxir::api::FieldDef_::LongTerms;
using IndexOptions = luxir::api::FieldDef_::IndexOptions;
using ApiDateUnit = luxir::api::FieldDef_::DateUnit;
using StoredCodec = luxir::api::StoredResourceDef_::Codec;
using VectorMetric = luxir::api::VectorMetric;

// One authored (source) entry: a name plus its FieldDef view and which map it
// came from.  Views are backed by the request / the decoded base source, both
// of which outlive fromProto.
struct SourceEntry {
  std::string_view name;
  luxir::api::FieldDef def;
  bool isTemplate = false;
  std::optional<bool> retainedEndpos{};
};

// Resolved state for a single FieldDef during fromProto processing
struct ResolvedField {
  bool isTemplate = false;
  bool hasType = false;
  FieldClass type = FieldClass::STRING;
  bool hasIndex = false;
  IndexMode index = IndexMode::NONE;
  std::optional<LongTerms> longTerms;
  std::optional<IndexOptions> indexOptions;
  std::optional<bool> norms;
  std::optional<bool> offsets;
  std::optional<bool> endpos;
  std::optional<int32_t> commonGrams;
  std::optional<bool> storedPhrases;
  std::optional<ApiDateUnit> dateUnit;
  std::optional<int32_t> scale;
  bool hasColumn = false;
  bool column = false;
  // The effective analyzer, backed by source entries or AnalyzerDefinitions;
  // null = the type default. Char-filter-only definitions keep the parent chain.
  const luxir::api::AnalyzerDef* analyzer = nullptr;
  const luxir::api::NormalizerDef* normalizer = nullptr;
  // 0 means "not set / infer from first indexed value"; > 0 means strict.
  int32_t vectorDims = 0;
  bool hasVectorDims = false;
  // 0 means no truncation; > 0 keeps that many leading components.
  int32_t vectorTruncateDims = 0;
  bool hasVectorMetric = false;
  VectorFieldType::Metric vectorMetric = VectorFieldType::METRIC_NONE;
  bool hasVectorNormalized = false;
  bool vectorNormalized = false;
  bool hasVectorNormalizeOnWrite = false;
  bool vectorNormalizeOnWrite = false;
  bool hasVectorEncoding = false;
  VectorEncoding vectorEncoding = VectorEncoding::F32;
  // Atomic: the nearest authored ann in the parent chain.
  const luxir::api::VectorAnnDef* ann = nullptr;
  std::optional<bool> geoIgnoreMalformed;
  std::optional<bool> geoIgnoreZValue;
  std::optional<float> bm25K1;
  std::optional<float> bm25B;
  bool reverseMap = true;
  std::optional<int32_t> depthLimit;
  std::optional<int32_t> ignoreAbove;
  std::optional<bool> numericCoerce;
  // FieldDef.plugin_type, inherited; null when none.
  const api::AnalyzerComponent* pluginType = nullptr;
};

struct ResolvedOwnership {
  bool hasMulti = false;
  api::FieldDef::MultiMode multi = api::FieldDef::MultiMode::SINGLE;
  bool hasStored = false;
  bool stored = false;
  std::optional<bool> storedCopy;
  // storedResource: empty string means "inherit from parent or use the
  // default".  hasStoredResource tracks whether any field in the chain set
  // it explicitly (even to a value that equals the default).
  bool hasStoredResource = false;
  std::string storedResource;
  const api::FieldVariants* variants = nullptr;
  const api::FieldDefaults* defaults = nullptr;
};
using ownership_map = boost::unordered_flat_map<std::string_view, ResolvedOwnership,
                                                PackedTermHash, PackedTermEqual>;

using sv_entry_map =
  boost::unordered_flat_map<std::string_view, const SourceEntry*, PackedTermHash, PackedTermEqual>;
using sv_resolved_map = boost::unordered_flat_map<std::string_view, ResolvedField, PackedTermHash, PackedTermEqual>;
using sv_flat_set = boost::unordered_flat_set<std::string_view, PackedTermHash, PackedTermEqual>;

static bool isIdChar(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

static constexpr size_t MAX_FIELD_NAME_BYTES = 127;

bool Schema::validFieldName(std::string_view name) {
  // Field names land in filenames (block-bounds, vector overlays), so bound
  // them well under the 255-byte filesystem component limit.
  if (name == "_version_") return true;
  if (name.empty() || name.size() > MAX_FIELD_NAME_BYTES || name.contains("__")) return false;
  bool first = true;
  for (char c : name) {
    if (c == '.') {
      if (first) return false;
      first = true;
    } else {
      if (first && !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return false;
      if (!isIdChar(c)) return false;
      first = false;
    }
  }
  if (first) return false;
  return true;
}

bool Schema::validTemplateName(std::string_view name) {
  if (name.size() < 2 || name.front() != '_' || name.contains("__")) return false;
  for (char c : name.substr(1)) {
    if (!isIdChar(c)) return false;
  }
  return true;
}

static std::string foldName(std::string_view name) {
  std::string folded(name);
  for (char& c : folded) {
    if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
  }
  return folded;
}

static bool validSingleLabel(std::string_view label) {
  if (label.empty() || label.contains("__") || foldName(label) == "self") return false;
  char c = label.front();
  if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return false;
  return std::ranges::all_of(label, isIdChar);
}

bool Schema::validDeclaredVariantLabel(std::string_view label) {
  return !isGeneratedLabel(label) && validSingleLabel(label);
}

bool Schema::validVariantLabel(std::string_view label) {
  auto split = labelSplit(label);
  if (split == label.npos) return validSingleLabel(label);
  auto generated = label.substr(split + 2);
  return validDeclaredVariantLabel(label.substr(0, split)) && isGeneratedLabel(generated) && validSingleLabel(generated);
}

IndexSortPtr indexSortFromManifest(std::span<const api::IndexSortKey> wire, const IndexSortPtr& previous) {
  if (wire.empty() || wire.size() > IndexSortSpec::MAX_KEYS) return {};
  if (previous && std::ranges::equal(wire, previous->keys, [](const auto& raw, const auto& key) {
    return raw.field == key.field && raw.order == (uint32_t)key.order && raw.missing_first == key.missingFirst
        && raw.type == (uint32_t)key.type && raw.type_parameters == key.typeParameters;
  })) return previous;

  auto spec = std::make_shared<IndexSortSpec>();
  for (const auto& raw : wire) {
    if (raw.order > (uint32_t)IndexSortKey::Order::HILBERT || raw.type > FieldType::LAST_TYPE) return {};
    auto type = (FieldType::Type)raw.type;
    auto order = (IndexSortKey::Order)raw.order;
    if (FieldType::typeParametersError(type, raw.type_parameters)) return {};
    if (order == IndexSortKey::Order::HILBERT) {
      if (type != FieldType::GEO_POINT || &raw != &wire.back()) return {};
    } else if (type != FieldType::STRING && !FieldType::isNumericColumn(type)) return {};

    auto name = raw.field;
    auto split = labelSplit(name);
    auto root = name.substr(0, split);
    if (name.size() > 127 || name.contains('.') || root == "id" || root == "_version_" ||
        !Schema::validFieldName(root) || (split != name.npos && !Schema::validVariantLabel(name.substr(split + 2)))) return {};
    if (std::ranges::contains(spec->keys, name, &IndexSortKey::field)) return {};
    spec->keys.push_back({std::string(name), order, raw.missing_first, type, raw.type_parameters});
  }
  return spec;
}

static std::string serializeSchemaDef(const luxir::api::SchemaDef& def) {
  std::vector<std::byte> serialized;
  if (!luxir::api::encode(def, serialized)) {
    throw std::runtime_error("Failed to serialize SchemaDef protobuf");
  }
  return std::string((const char*)serialized.data(), serialized.size());
}

// Decode into `def`, whose non-owning views are backed by `arena`; the input bytes are
// copied there with the padding required by luxir::api::decode().
static void parseSchemaDef(std::string_view bytes, luxir::api::SchemaDef& def,
                           std::pmr::memory_resource& arena) {
  auto padded =
    luxir::api::copyToPaddedInput(std::as_bytes(std::span<const char>(bytes.data(), bytes.size())), arena);
  if (!luxir::api::decode(def, padded, arena)) {
    throw std::runtime_error("Failed to parse SchemaDef protobuf");
  }
}

// An authored analyzer that says something: a tokenizer component (which must
// then name a tokenizer - params-only input is an error, not a silent default)
// or any filter, or a named analyzer. {} inherits; token filters alone replace
// the whole parent analyzer and get the whitespace tokenizer; char filters alone
// keep its chain.
static bool analyzerSet(const luxir::api::FieldDef& def) {
  return def.analyzer.has_value() &&
         (def.analyzer->tokenizer.has_value() || !def.analyzer->filters.empty() ||
          !def.analyzer->char_filters.empty() || !def.analyzer->name.empty());
}

// Intern merged views until all physical fields have been compiled. Their
// component arrays/strings remain backed by the request or decoded base source.
// Inherited variant definitions can request the same merge more than once.
struct AnalyzerDefinitions {
  std::map<std::pair<const api::AnalyzerDef*, const api::AnalyzerDef*>, api::AnalyzerDef> merged;

  const api::AnalyzerDef* resolve(const api::FieldDef& def, const api::AnalyzerDef* parent) {
    if (!analyzerSet(def)) return parent;
    const auto& own = *def.analyzer;
    if (own.tokenizer || !own.filters.empty() || !own.name.empty() || !parent) return &own;
    auto [it, inserted] = merged.try_emplace({parent, &own}, *parent);
    if (inserted) it->second.char_filters = own.char_filters;
    return &it->second;
  }
};

// Pass 1: physical settings only. Variant parent edges consult this completed
// graph, never the logical graph, so borrowing one's owner's settings is safe.
static ResolvedField physicalSettings(std::string_view name, const api::FieldDef& def,
                                      const ResolvedField& parentResolved, AnalyzerDefinitions& analyzers) {
  ResolvedField r;

  // type: use this field's if set, else parent's
  if (def.type.has_value()) {
    r.hasType = true;
    r.type = *def.type;
  } else {
    r.hasType = parentResolved.hasType;
    r.type = parentResolved.type;
  }

  // index mode.  Enum reads accept bare integers (JSON) and unknown values
  // (gRPC), so range-check before the value can be persisted or drive flags.
  if (def.index.has_value()) {
    if (*def.index != IndexMode::NONE && *def.index != IndexMode::MATCH &&
        *def.index != IndexMode::RANGE) {
      throw SchemaError("unknown index mode value " + std::to_string((int)*def.index) +
                        " (field: " + std::string(name) + "); valid: none, match, range");
    }
    r.hasIndex = true;
    r.index = *def.index;
  } else {
    r.hasIndex = parentResolved.hasIndex;
    r.index = parentResolved.index;
  }

  r.longTerms = def.long_terms ? def.long_terms : parentResolved.longTerms;
  if (r.longTerms && *r.longTerms != LongTerms::TRUNCATE && *r.longTerms != LongTerms::REJECT
      && *r.longTerms != LongTerms::HASH128) {
    throw SchemaError("unknown long_terms value " + std::to_string((int)*r.longTerms) +
                      " (field: " + std::string(name) + "); valid: hash128, truncate, reject");
  }

  r.scale = def.scale ? def.scale : parentResolved.scale;
  r.indexOptions = def.index_options ? def.index_options : parentResolved.indexOptions;
  if (r.indexOptions && *r.indexOptions != IndexOptions::DOCS && *r.indexOptions != IndexOptions::FREQS
      && *r.indexOptions != IndexOptions::POSITIONS) {
    throw SchemaError("unknown index_options value " + std::to_string((int)*r.indexOptions) +
                      " (field: " + std::string(name) + "); valid: docs, freqs, positions");
  }
  r.norms = def.norms ? def.norms : parentResolved.norms;
  r.offsets = def.offsets ? def.offsets : parentResolved.offsets;
  if (r.type == FieldClass::TEXT) {
    r.endpos = def.endpos ? def.endpos : parentResolved.endpos;
    r.commonGrams = def.common_grams ? def.common_grams : parentResolved.commonGrams;
  }
  r.storedPhrases = def.stored_phrases ? def.stored_phrases : parentResolved.storedPhrases;
  r.dateUnit = def.unit ? def.unit : parentResolved.dateUnit;
  if (r.dateUnit && *r.dateUnit != ApiDateUnit::MS && *r.dateUnit != ApiDateUnit::NS) {
    throw SchemaError("unknown unit value " + std::to_string((int)*r.dateUnit) +
                      " (field: " + std::string(name) + "); valid: ms, ns");
  }

  // column
  if (def.column.has_value()) {
    r.hasColumn = true;
    r.column = *def.column;
  } else {
    r.hasColumn = parentResolved.hasColumn;
    r.column = parentResolved.column;
  }

  // A tokenizer or token filter replaces the chain; char filters alone replace
  // just the inherited char filters, retaining the tokenizer and token filters.
  r.analyzer = analyzers.resolve(def, parentResolved.analyzer);
  r.normalizer = def.normalizer ? &*def.normalizer : parentResolved.normalizer;

  // dims: explicit set on this field overrides (0 = infer from first value);
  // otherwise inherit.
  if (def.dims.has_value()) {
    if (*def.dims < 0) {
      throw SchemaError("dims must be >= 0 (field: " + std::string(name) + ")");
    }
    r.hasVectorDims = true;
    r.vectorDims = *def.dims;
  } else {
    r.hasVectorDims = parentResolved.hasVectorDims;
    r.vectorDims = parentResolved.vectorDims;
  }

  // truncate_dims: explicit set on this field overrides (0 = no truncation);
  // otherwise inherit.
  if (def.truncate_dims.has_value()) {
    if (*def.truncate_dims < 0) {
      throw SchemaError("truncate_dims must be >= 0 (field: " + std::string(name) + ")");
    }
    r.vectorTruncateDims = *def.truncate_dims;
  } else {
    r.vectorTruncateDims = parentResolved.vectorTruncateDims;
  }

  // metric: explicit set on this field overrides (including an explicit
  // "none" = storage-only); otherwise inherit.  Range-checked like index.
  if (def.metric.has_value()) {
    if (*def.metric != VectorMetric::NONE && *def.metric != VectorMetric::L2 &&
        *def.metric != VectorMetric::IP && *def.metric != VectorMetric::COSINE &&
        *def.metric != VectorMetric::HAMMING) {
      throw SchemaError("unknown metric value " + std::to_string((int)*def.metric) +
                        " (field: " + std::string(name) + "); valid: none, l2, ip, cosine, hamming");
    }
    r.hasVectorMetric = true;
    r.vectorMetric = (VectorFieldType::Metric)*def.metric;
  } else {
    r.hasVectorMetric = parentResolved.hasVectorMetric;
    r.vectorMetric = parentResolved.vectorMetric;
  }

  // normalized: explicit set on this field overrides; otherwise inherit.
  if (def.normalized.has_value()) {
    r.hasVectorNormalized = true;
    r.vectorNormalized = *def.normalized;
  } else {
    r.hasVectorNormalized = parentResolved.hasVectorNormalized;
    r.vectorNormalized = parentResolved.vectorNormalized;
  }

  // normalize_on_write: explicit set on this field overrides; otherwise inherit.
  if (def.normalize_on_write.has_value()) {
    r.hasVectorNormalizeOnWrite = true;
    r.vectorNormalizeOnWrite = *def.normalize_on_write;
  } else {
    r.hasVectorNormalizeOnWrite = parentResolved.hasVectorNormalizeOnWrite;
    r.vectorNormalizeOnWrite = parentResolved.vectorNormalizeOnWrite;
  }

  // encoding: explicit set on this field overrides; otherwise inherit.
  if (def.encoding.has_value()) {
    if (!vcodec::valid((int32_t)*def.encoding)) {
      throw SchemaError("unknown encoding value " + std::to_string((int)*def.encoding) +
                        " (field: " + std::string(name) + "); valid: f32, f16, bf16, sq8, bit");
    }
    r.hasVectorEncoding = true;
    r.vectorEncoding = (VectorEncoding)*def.encoding;
  } else {
    r.hasVectorEncoding = parentResolved.hasVectorEncoding;
    r.vectorEncoding = parentResolved.vectorEncoding;
  }

  r.reverseMap = def.reverse_map.value_or(parentResolved.reverseMap);
  r.ann = def.ann ? &*def.ann : parentResolved.ann;
  r.geoIgnoreMalformed = def.ignore_malformed ? def.ignore_malformed
                                              : parentResolved.geoIgnoreMalformed;
  r.geoIgnoreZValue = def.ignore_z_value ? def.ignore_z_value
                                         : parentResolved.geoIgnoreZValue;
  r.bm25K1 = def.k1 ? def.k1 : parentResolved.bm25K1;
  r.bm25B = def.b ? def.b : parentResolved.bm25B;
  r.depthLimit = def.depth_limit ? def.depth_limit : parentResolved.depthLimit;
  if (r.depthLimit && *r.depthLimit < 1) {
    throw SchemaError("depth_limit must be >= 1 (field: " + std::string(name) + ")");
  }
  r.ignoreAbove = def.ignore_above ? def.ignore_above : parentResolved.ignoreAbove;
  if (r.ignoreAbove && *r.ignoreAbove < 0) {
    throw SchemaError("ignore_above must be >= 0 (field: " + std::string(name) + ")");
  }
  r.numericCoerce = def.coerce ? def.coerce : parentResolved.numericCoerce;
  // An empty name clears an inherited plugin type.
  if (def.plugin_type) {
    r.pluginType = def.plugin_type->name.empty() ? nullptr : &*def.plugin_type;
  } else {
    r.pluginType = parentResolved.pluginType;
  }
  return r;
}

// Apply defaults to an authored ann definition and validate it against the
// effective dims. Positive PQ m requires pinned dims; automatic m also works
// with dims inferred per segment.
// dims is the stored dimension the overlay is built over; dimsName names the
// schema property it came from.
static VectorAnnConfig resolveAnnConfig(const api::VectorAnnDef* def, int32_t dims,
                                        std::string_view dimsName, std::string_view name) {
  VectorAnnConfig cfg;
  if (def == nullptr) return cfg;
  auto fail = [&](const std::string& msg) {
    throw SchemaError("ann: " + msg + " (field: " + std::string(name) + ")");
  };
  using Codec = api::VectorAnnDef_::Codec;
  if (def->codec) {
    Codec codec = *def->codec;
    if (codec != Codec::RABITQ && codec != Codec::PQ) {
      fail("unknown codec " + std::to_string((int)codec) + "; valid: rabitq, pq");
    }
    cfg.codec = codec == Codec::PQ ? VectorAnnConfig::PQ : VectorAnnConfig::RABITQ;
  }
  if (def->nlist) {
    if (*def->nlist < 0 || *def->nlist > 65536) fail("nlist must be in [0, 65536]");
    cfg.nlist = *def->nlist;
  }
  if (def->rabitq && cfg.codec != VectorAnnConfig::RABITQ) {
    fail("rabitq settings require codec \"rabitq\"");
  }
  if (def->pq && cfg.codec != VectorAnnConfig::PQ) fail("pq settings require codec pq");
  if (def->rabitq) {
    if (def->rabitq->bits) {
      if (*def->rabitq->bits < 0 || *def->rabitq->bits > 9) fail("rabitq.bits must be in [0, 9]");
      cfg.rabitqBits = *def->rabitq->bits;
    }
    if (def->rabitq->query_bits) {
      if (*def->rabitq->query_bits < 0 || *def->rabitq->query_bits > 8) {
        fail("rabitq.query_bits must be in [0, 8]");
      }
      cfg.rabitqQueryBits = *def->rabitq->query_bits;
    }
  }
  if (def->pq) {
    if (def->pq->m) {
      if (*def->pq->m < 0) fail("pq.m must be >= 0");
      if (*def->pq->m > 0) {
        if (dims <= 0) fail("positive pq.m requires positive dims");
        if (dims % *def->pq->m != 0) {
          fail("pq.m=" + std::to_string(*def->pq->m) + " does not divide " + std::string(dimsName) + "=" +
               std::to_string(dims));
        }
      }
      cfg.pqM = *def->pq->m;
    }
    if (def->pq->bits) {
      if (*def->pq->bits < 1 || *def->pq->bits > 8) fail("pq.bits must be in [1, 8]");
      cfg.pqBits = *def->pq->bits;
    }
  }
  return cfg;
}

static void resolveField(std::string_view name, const sv_entry_map& defMap,
                         sv_resolved_map& resolved, sv_flat_set& visiting, AnalyzerDefinitions& analyzers) {
  if (resolved.contains(name)) return;
  if (!visiting.insert(name).second) {
    throw SchemaError("Circular schema inheritance detected involving field: " + std::string(name));
  }
  auto it = defMap.find(name);
  if (it == defMap.end()) {
    throw SchemaError("Parent must name an authored field or template: " + std::string(name));
  }
  const auto& entry = *it->second;
  ResolvedField parent;
  if (!entry.def.parent.empty()) {
    resolveField(entry.def.parent, defMap, resolved, visiting, analyzers);
    parent = resolved.at(entry.def.parent);
  }
  auto r = physicalSettings(name, entry.def, parent, analyzers);
  if (r.type == FieldClass::TEXT && entry.retainedEndpos) r.endpos = entry.retainedEndpos;
  r.isTemplate = entry.isTemplate;
  resolved.emplace(name, std::move(r));
  visiting.erase(name);
}

// Pass 2: primary shape/storage and atomic variants/defaults inheritance.
static void resolveOwnership(std::string_view name, const sv_entry_map& defMap,
                             ownership_map& resolved) {
  if (resolved.contains(name)) return;
  const auto& def = defMap.at(name)->def;
  ResolvedOwnership parentResolved;
  if (!def.parent.empty()) {
    resolveOwnership(def.parent, defMap, resolved);
    parentResolved = resolved.at(def.parent);
  }
  ResolvedOwnership r;
  // multi
  if (def.multi.has_value()) {
    r.hasMulti = true;
    r.multi = *def.multi;
  } else {
    r.hasMulti = parentResolved.hasMulti;
    r.multi = parentResolved.multi;
  }

  // stored
  if (def.stored.has_value()) {
    r.hasStored = true;
    r.stored = *def.stored;
  } else {
    r.hasStored = parentResolved.hasStored;
    r.stored = parentResolved.stored;
  }

  r.storedCopy = def.stored_copy ? def.stored_copy : parentResolved.storedCopy;

  // stored_resource
  if (def.stored_resource && !def.stored_resource->empty()) {
    r.hasStoredResource = true;
    r.storedResource = *def.stored_resource;
  } else {
    r.hasStoredResource = parentResolved.hasStoredResource;
    r.storedResource = parentResolved.storedResource;
  }

  r.variants = def.variants ? &*def.variants : parentResolved.variants;
  r.defaults = def.defaults ? &*def.defaults : parentResolved.defaults;
  resolved.emplace(name, std::move(r));
}

// Direct (non-inherited) property/type consistency: catches an authored def
// that sets properties its resolved type cannot use.  Inherited values are
// exempt (a child that overrides a text parent's type does not have to fight
// the parent's analyzer).
static void validateDirectProps(const SourceEntry& entry, const ResolvedField& r) {
  const auto& def = entry.def;
  std::string name(entry.name);
  if (def.endpos && (!r.hasType || r.type != FieldClass::TEXT))
    throw SchemaError("endpos is only valid for text fields (field: " + name + ")");
  if (def.common_grams && (!r.hasType || r.type != FieldClass::TEXT))
    throw SchemaError("common_grams is only valid for text fields (field: " + name + ")");
  if (def.common_grams && *def.common_grams <= 0)
    throw SchemaError("common_grams must be a positive integer (field: " + name + ")");
  if (r.pluginType && !r.hasType) {
    // A plugin-typed field's physical settings belong to its type's outputs.
    if (def.index || def.column || def.stored || def.stored_copy || def.stored_resource
        || (def.variants && !def.variants->entries.empty()) || analyzerSet(def) || def.normalizer
        || def.long_terms || def.index_options || def.norms || def.offsets || def.stored_phrases || def.unit || def.scale
        || def.dims || def.truncate_dims || def.metric || def.normalized || def.normalize_on_write
        || def.encoding || def.ann || def.ignore_z_value || def.k1 || def.b || def.reverse_map
        || def.depth_limit || def.ignore_above || def.coerce) {
      throw SchemaError("a field with plugin type '" + std::string(r.pluginType->name) +
                        "' takes only parent, multi, ignore_malformed and defaults; its type declares its "
                        "outputs (field: " + name + ")");
    }
    return;
  }
  if (r.type == FieldClass::NESTED && (def.index || def.column || def.multi || def.stored || def.stored_copy
      || def.stored_resource || def.variants || def.defaults || def.analyzer || def.normalizer
      || def.long_terms || def.unit || def.scale || def.dims || def.truncate_dims || def.metric
      || def.normalized || def.normalize_on_write || def.encoding || def.ann || def.ignore_malformed
      || def.ignore_z_value || def.depth_limit || def.ignore_above || def.coerce)) {
    throw SchemaError("Nested path cannot have value settings: " + name);
  }
  if (def.reverse_map && r.type != FieldClass::NESTED) {
    throw SchemaError("reverse_map is only valid for nested fields (field: " + name + ")");
  }
  if (analyzerSet(def) && r.type != FieldClass::TEXT) {
    throw SchemaError("analyzer is only valid for text fields (field: " + name + ")");
  }
  if (def.normalizer && r.type != FieldClass::STRING) {
    throw SchemaError("normalizer is only valid for string fields (field: " + name + ")");
  }
  if (def.scale && r.type != FieldClass::DECIMAL) {
    throw SchemaError("scale is only valid for decimal fields (field: " + name + ")");
  }
  if (def.unit && r.type != FieldClass::DATE) {
    throw SchemaError("unit is only valid for date fields (field: " + name + ")");
  }
  bool vectorProp = def.dims.has_value() || def.truncate_dims.has_value() || def.metric.has_value() ||
                    def.normalized.has_value() || def.normalize_on_write.has_value() ||
                    def.encoding.has_value() || def.ann.has_value();
  if (vectorProp && r.type != FieldClass::VECTOR) {
    throw SchemaError(
      "dims/truncate_dims/metric/normalized/normalize_on_write/encoding/ann are only valid for "
      "vector fields (field: " + name + ")");
  }
  if ((def.depth_limit || def.ignore_above) && r.type != FieldClass::FLATTENED) {
    throw SchemaError("depth_limit/ignore_above are only valid for flattened fields (field: " + name + ")");
  }
  if (((def.ignore_malformed && !r.pluginType) || def.ignore_z_value) && r.type != FieldClass::GEO_POINT) {
    throw SchemaError("ignore_malformed/ignore_z_value are only valid for geo_point fields (field: " +
                      name + ")");
  }
  bool scored = r.type == FieldClass::TEXT || r.type == FieldClass::STRING || r.type == FieldClass::ID;
  if (def.k1 && !scored) {
    throw SchemaError("k1 is only valid for text, string or id fields (field: " + name + ")");
  }
  if (def.b && r.type != FieldClass::TEXT) {
    throw SchemaError("b is only valid for text fields; other fields have no length norms (field: " +
                      name + ")");
  }
  if (def.k1 && !(std::isfinite(*def.k1) && *def.k1 >= 0.0f)) {
    throw SchemaError("k1 must be finite and >= 0 (field: " + name + ")");
  }
  if (def.b && !(*def.b >= 0.0f && *def.b <= 1.0f)) {
    throw SchemaError("b must be in [0, 1] (field: " + name + ")");
  }
  if (def.coerce && r.type != FieldClass::INT && r.type != FieldClass::FLOAT && r.type != FieldClass::DOUBLE
      && r.type != FieldClass::DECIMAL) {
    throw SchemaError("coerce is only valid for int, float, double and decimal fields (field: " + name + ")");
  }
}

// Reserved-field invariants.  "id" and "_version_" are operationally hard-coded
// (document-id extraction, delete-by-id, overwrite versioning), so their shapes
// are enforced rather than trusted.
static void validateReservedFields(const sv_resolved_map& resolved, const ownership_map& ownership) {
  for (const auto& [name, r] : resolved) {
    const auto& logical = ownership.at(name);
    if ((name == "id" || name == "_version_") && logical.variants && !logical.variants->entries.empty()) {
      throw SchemaError("reserved field cannot have variants: " + std::string(name));
    }
    if (name == "id") {
      if (r.isTemplate) throw SchemaError("reserved field 'id' cannot be a template");
      if (!r.hasType || r.type != FieldClass::ID) {
        throw SchemaError("reserved field 'id' must have type 'id'");
      }
      if (logical.hasMulti && logical.multi != api::FieldDef::MultiMode::SINGLE) throw SchemaError("reserved field 'id' cannot be multi-valued");
      if (r.hasIndex && r.index != IndexMode::MATCH) {
        throw SchemaError("reserved field 'id' must be match-indexed (overwrite and delete-by-id use it)");
      }
      if (r.hasColumn && !r.column) {
        throw SchemaError("reserved field 'id' requires column=true");
      }
    } else if (name == "_version_") {
      if (r.isTemplate) throw SchemaError("reserved field '_version_' cannot be a template");
      if (!r.hasType || r.type != FieldClass::INT) {
        throw SchemaError("reserved field '_version_' must have type 'int'");
      }
      if (logical.hasMulti && logical.multi != api::FieldDef::MultiMode::SINGLE) throw SchemaError("reserved field '_version_' cannot be multi-valued");
      if ((r.hasColumn && r.column) || (r.hasIndex && r.index != IndexMode::NONE)
          || logical.stored || logical.storedCopy || logical.hasStoredResource || r.analyzer || r.normalizer
          || r.longTerms || r.bm25K1 || r.bm25B || logical.defaults) {
        throw SchemaError("reserved field '_version_' is retrieval-only and cannot be configured");
      }
    } else if (r.hasType && r.type == FieldClass::ID) {
      throw SchemaError("type 'id' is reserved for the 'id' field (field: " + std::string(name) +
                        "); the engine keys overwrite/delete on 'id' alone");
    }
  }
}

// Pass 3 caches compiled analysis by authored definition and creates physical
// bundles with the logical owner's shape. Storage can only belong to the primary.
static api::FieldDef::MultiMode resolveMultiMode(api::FieldDef::MultiMode declared,
    FieldClass type, bool isPrimary, std::string_view name) {
  using Mode = api::FieldDef::MultiMode;
  bool arrayOnly = type == FieldClass::TEXT || type == FieldClass::VECTOR
      || type == FieldClass::GEO_POINT;
  switch (declared) {
    case Mode::SINGLE: return Mode::SINGLE;
    case Mode::DEFAULT: return arrayOnly ? Mode::ARRAY : Mode::SET;
    case Mode::ARRAY: return Mode::ARRAY;
    case Mode::SET:
      if (!arrayOnly) return Mode::SET;
      if (!isPrimary) return Mode::ARRAY;
      throw SchemaError("multi=set is not supported for array-only field: " + std::string(name));
    default: throw SchemaError("invalid multi mode for field: " + std::string(name));
  }
}

struct FieldCompiler {
  InvalidStopWords invalidStopWords;
  boost::unordered_flat_map<const api::AnalyzerDef*, std::shared_ptr<const Analyzer>> analyzers;
  boost::unordered_flat_map<const api::NormalizerDef*, std::shared_ptr<const Analyzer>> normalizers;

  std::shared_ptr<FieldType> create(std::string_view name, const ResolvedField& r,
                                   const ResolvedOwnership& logical, bool derived = false) {
    if (!r.hasType) {
      throw SchemaError("Field '" + std::string(name) + "' has no type and no parent to inherit from");
    }

    if (r.type == FieldClass::NESTED) {
      if (r.hasIndex || r.hasColumn || logical.hasMulti || logical.hasStored || logical.storedCopy
          || logical.hasStoredResource || logical.variants || logical.defaults
          || r.analyzer || r.normalizer || r.longTerms || r.scale || r.dateUnit
          || r.hasVectorDims || r.vectorTruncateDims || r.hasVectorMetric
          || r.hasVectorNormalized || r.hasVectorNormalizeOnWrite || r.hasVectorEncoding || r.ann
          || r.geoIgnoreMalformed || r.geoIgnoreZValue || r.depthLimit || r.ignoreAbove || derived) {
        throw SchemaError("Nested path cannot have value settings: " + std::string(name));
      }
      auto type = std::make_shared<NestedFieldType>(name, r.reverseMap);
      if (r.isTemplate) type->flags_ |= FieldType::ABSTRACT;
      return type;
    }

    // Apply defaults based on type if properties were not explicitly set
    IndexMode index = r.index;
    if (name == "_version_") return std::make_shared<IntFieldType>(name, 0);
    bool column = r.column;
    if (r.type == FieldClass::SPARSE_VECTOR) {
      auto reject = [&](std::string_view option) {
        throw SchemaError(std::format("{} is not supported for sparse_vector fields (field: {})", option, name));
      };
      if (column) reject("column=true");
      if (logical.stored) reject("stored=true");
      if (logical.hasMulti) reject("multi");
      if (r.hasIndex && index != IndexMode::MATCH) reject("index other than match");
      if (logical.variants) reject("variants");
    }
    using MultiMode = api::FieldDef::MultiMode;
    MultiMode mode = resolveMultiMode(logical.multi, r.type, !derived, name);
    bool stored = logical.stored;

    if (!r.hasIndex) {
      // defaults by type
      switch (r.type) {
        case FieldClass::ID:     index = IndexMode::MATCH; break;
        case FieldClass::STRING: case FieldClass::IP: index = IndexMode::MATCH; break;
        case FieldClass::FLATTENED: index = IndexMode::MATCH; break;
        case FieldClass::TEXT:   index = IndexMode::MATCH; break;
        case FieldClass::INT:    index = IndexMode::NONE; break;
        default: index = IndexMode::NONE; break;
      }
    }

    if (!r.hasColumn) {
      switch (r.type) {
        case FieldClass::ID:     column = true; break;
        case FieldClass::STRING: column = true; break;
        case FieldClass::TEXT:   column = false; break;
        case FieldClass::INT:    column = true; break;
        default: column = true; break;
      }
    }

    if (r.type == FieldClass::TEXT && column) {
      throw SchemaError(
        "column=true is not supported for analyzed text fields; use string for a sortable/facetable lexical value "
        "(field: " + std::string(name) + ")");
    }

    if (r.longTerms) {
      if (r.type != FieldClass::STRING && r.type != FieldClass::TEXT && r.type != FieldClass::ID
          && r.type != FieldClass::FLATTENED) {
        throw SchemaError("long_terms is only valid for string, text, id or flattened fields (field: " +
                          std::string(name) + ")");
      }
      if (r.type == FieldClass::STRING && index == IndexMode::NONE) {
        throw SchemaError("long_terms is not valid for a string field with index=none; "
                          "there is no term space (field: " + std::string(name) + ")");
      }
    }

    // Postings shape for analyzed text. Like long_terms, TEXT accepts these
    // independently of its index mode so templates can carry them.
    if ((r.indexOptions || r.norms || r.offsets || r.storedPhrases) && r.type != FieldClass::TEXT) {
      const char* option = r.indexOptions ? "index_options" : r.norms ? "norms" : r.offsets ? "offsets" : "stored_phrases";
      throw SchemaError(std::string(option) + " is only valid for text fields (field: " + std::string(name) + ")");
    }
    IndexOptions indexOptions = r.indexOptions.value_or(IndexOptions::POSITIONS);
    if (r.endpos.value_or(false) && (index != IndexMode::MATCH || indexOptions != IndexOptions::POSITIONS))
      throw SchemaError("endpos requires indexed positions (field: " + std::string(name) + ")");
    if (r.commonGrams && (index != IndexMode::MATCH || indexOptions != IndexOptions::POSITIONS))
      throw SchemaError("common_grams requires indexed positions (field: " + std::string(name) + ")");
    if (indexOptions == IndexOptions::DOCS && r.norms.value_or(false)) {
      throw SchemaError("norms: true is unsupported at index_options docs (field: " + std::string(name) + ")");
    }

    // Reject index modes the engine cannot honor. RANGE covers 1-D numeric
    // ranges and 2-D GEO_POINT boxes; both require a column in this phase.
    bool numericClass = r.type == FieldClass::INT || r.type == FieldClass::FLOAT ||
                        r.type == FieldClass::DOUBLE || r.type == FieldClass::DATE ||
                        r.type == FieldClass::BOOLEAN || r.type == FieldClass::DECIMAL ||
                        r.type == FieldClass::LOCAL_DATE;
    bool geoClass = r.type == FieldClass::GEO_POINT;
    bool rangeClass = r.type == FieldClass::LONG_RANGE || r.type == FieldClass::DOUBLE_RANGE ||
                      r.type == FieldClass::DATE_RANGE;
    if (index == IndexMode::RANGE) {
      if (!numericClass && !geoClass && !rangeClass) {
        throw SchemaError(
          "index=range is not supported for this type (field: " + std::string(name) +
          "); MATCH-indexed string/id fields answer range queries through the terms dictionary");
      }
      if (!column) {
        throw SchemaError("index=range requires column=true for field: " + std::string(name));
      }
    }
    if (index == IndexMode::MATCH) {
      if (numericClass && !column) {
        throw SchemaError("index=match requires column=true for field: " + std::string(name));
      }
      if (geoClass || rangeClass || r.type == FieldClass::VECTOR) {
        throw SchemaError("index=match is not supported for this type (field: " + std::string(name) + ")");
      }
    }
    if (!logical.hasStored) {
      // TEXT fields are stored by default so the raw (pre-analysis) value can
      // be returned in search results.  Other types default to false;
      // STRING/ID already expose their value via the column store.
      stored = (r.type == FieldClass::TEXT);
    }
    if (rangeClass) {
      if (!column) {
        throw SchemaError("range fields require column=true (field: " + std::string(name) + ")");
      }
      if (mode != MultiMode::SINGLE) {
        throw SchemaError("multi-valued range fields are not supported yet (field: " +
                          std::string(name) + ")");
      }
      if (stored) {
        throw SchemaError("stored is not supported for range fields; values are retrieved "
                          "from the column (field: " + std::string(name) + ")");
      }
    }

    if (r.type == FieldClass::FLATTENED) {
      // Every key-path query and facet is a term operation, facets read the
      // ord column, and the column rebuilds an object that was not stored.
      if (index != IndexMode::MATCH) {
        throw SchemaError("flattened requires index=match (field: " + std::string(name) + ")");
      }
      if (!column) throw SchemaError("flattened requires column=true (field: " + std::string(name) + ")");
      // One object holds many leaves, so the field is a set of terms.
      if (logical.hasMulti && mode != MultiMode::SET) {
        throw SchemaError("flattened fields are always multi=set (field: " + std::string(name) + ")");
      }
      mode = MultiMode::SET;
    }
    if (r.type == FieldClass::IP) {
      if (index != IndexMode::MATCH) throw SchemaError("ip requires index=match (field: " + std::string(name) + ")");
      if (stored && !derived) throw SchemaError("stored=true is not supported for ip fields (field: " + std::string(name) + ")");
    }
    if (geoClass && stored) {
      throw SchemaError("stored=true is not supported for geo_point fields (field: " +
                        std::string(name) + ")");
    }

    // Build flags
    FieldType::flag_type flags = 0;
    if (index == IndexMode::MATCH) {
      if (r.type == FieldClass::TEXT) {
        switch (indexOptions) {
          case IndexOptions::DOCS: flags |= FieldType::INDEX_DOCS; break;
          case IndexOptions::FREQS: flags |= FieldType::INDEX_DOCS_FREQS; break;
          case IndexOptions::POSITIONS: flags |= FieldType::INDEX_DOCS_FREQS_POSITIONS; break;
        }
        if (indexOptions != IndexOptions::DOCS && !r.norms.value_or(true)) flags |= FieldType::OMIT_NORMS;
      } else {
        flags |= FieldType::INDEX_DOCS;
      }
    }
    if (index == IndexMode::RANGE) flags |= FieldType::INDEX_RANGE;
    if (column) flags |= FieldType::COLUMN_STORED;
    if (mode != MultiMode::SINGLE) flags |= FieldType::MULTI_VALUED;
    if (mode == MultiMode::ARRAY) flags |= FieldType::MULTI_ARRAY;
    if (stored && !derived) flags |= FieldType::STORED;
    if (derived) flags |= FieldType::DERIVED;

    std::shared_ptr<FieldType> ft;

    switch (r.type) {
      case FieldClass::ID:
        ft = std::make_shared<IdFieldType>(name, flags);
        break;
      case FieldClass::STRING: {
        auto& normalizer = normalizers[r.normalizer];
        if (r.normalizer && !normalizer) {
          api::AnalyzerDef def;
          def.tokenizer.emplace().name = "keyword";
          def.filters = r.normalizer->filters;
          try {
            normalizer = Analyzer::compile(def);
            for (const auto& filter : normalizer->filters) {
              if (!filter->normalizing) {
                throw std::invalid_argument("filter '" + filter->name + "' cannot be used in a normalizer");
              }
            }
          } catch (const std::invalid_argument& e) {
            throw SchemaError(std::string(e.what()) + " (normalizer on field: " + std::string(name) + ")");
          }
        }
        ft = std::make_shared<StrFieldType>(name, flags, normalizer);
        break;
      }
      case FieldClass::TEXT: {
        auto& analyzer = analyzers[r.analyzer];
        if (!analyzer) {
          // The registry's teaching error (unknown component, unexpected
          // parameter) plus the field it was found on.
          try {
            analyzer = Analyzer::compile(r.analyzer ? *r.analyzer : luxir::api::AnalyzerDef{}, invalidStopWords);
          } catch (const std::invalid_argument& e) {
            throw SchemaError(std::string(e.what()) + " (field: " + std::string(name) + ")");
          }
        }
        auto text = std::make_shared<TextFieldType>(name, flags, analyzer);
        text->storedPhrases = r.storedPhrases.value_or(false);
        text->offsets = r.offsets.value_or(true);
        text->endpos = r.endpos.value_or(false);
        text->commonGrams = r.commonGrams.value_or(0);
        ft = std::move(text);
        break;
      }
      case FieldClass::INT:
        ft = std::make_shared<IntFieldType>(name, flags);
        ft->emptyStringIsMissing = r.numericCoerce.value_or(true);
        break;
      case FieldClass::IP:
        ft = std::make_shared<IpFieldType>(name, flags);
        break;
      case FieldClass::FLATTENED:
        ft = std::make_shared<FlattenedFieldType>(name, flags,
            r.depthLimit.value_or(FlattenedFieldType::DEFAULT_DEPTH_LIMIT), r.ignoreAbove.value_or(0));
        break;
      case FieldClass::DECIMAL:
        if (!r.scale || *r.scale < 0 || *r.scale > DecimalFieldType::MAX_SCALE) {
          throw SchemaError("decimal requires scale 0..18 (field: " + std::string(name) + ")");
        }
        ft = std::make_shared<DecimalFieldType>(name, *r.scale, flags);
        ft->emptyStringIsMissing = r.numericCoerce.value_or(true);
        break;
      case FieldClass::BOOLEAN:
        ft = std::make_shared<BoolFieldType>(name, flags);
        break;
      case FieldClass::FLOAT:
        ft = std::make_shared<FloatFieldType>(name, flags);
        ft->emptyStringIsMissing = r.numericCoerce.value_or(true);
        break;
      case FieldClass::DOUBLE:
        ft = std::make_shared<DoubleFieldType>(name, flags);
        ft->emptyStringIsMissing = r.numericCoerce.value_or(true);
        break;
      case FieldClass::DATE:
        ft = std::make_shared<DateFieldType>(name, flags,
            r.dateUnit.value_or(ApiDateUnit::MS) == ApiDateUnit::NS ? DateUnit::NANOS : DateUnit::MILLIS);
        break;
      case FieldClass::LOCAL_DATE:
        ft = std::make_shared<DateFieldType>(name, flags, DateUnit::MILLIS, true);
        break;
      case FieldClass::GEO_POINT:
        ft = std::make_shared<GeoPointFieldType>(name, flags, r.geoIgnoreMalformed.value_or(false),
                                                 r.geoIgnoreZValue.value_or(true));
        break;
      case FieldClass::LONG_RANGE:
        ft = std::make_shared<RangeFieldType>(name, FieldType::INT, flags);
        break;
      case FieldClass::DOUBLE_RANGE:
        ft = std::make_shared<RangeFieldType>(name, FieldType::DOUBLE, flags);
        break;
      case FieldClass::DATE_RANGE:
        ft = std::make_shared<RangeFieldType>(name, FieldType::DATE, flags);
        break;
      case FieldClass::SPARSE_VECTOR:
        ft = std::make_shared<SparseVectorFieldType>(name);
        break;
      case FieldClass::VECTOR: {
        // VECTOR is always fixed-size (every value in a segment must share dims).
        // dims may be 0, meaning "infer from first indexed value".
        if (r.vectorTruncateDims > 0) {
          // Every truncated input stores the same size, so the declared full
          // dims is the only check that catches vectors from another model.
          if (r.vectorDims == 0) {
            throw SchemaError("truncate_dims requires dims (field: " + std::string(name) + ")");
          }
          if (r.vectorTruncateDims >= r.vectorDims) {
            throw SchemaError("truncate_dims (" + std::to_string(r.vectorTruncateDims) +
                              ") must be < dims (" + std::to_string(r.vectorDims) +
                              ") (field: " + std::string(name) + ")");
          }
          // Matryoshka models compare renormalized prefixes.  Under cosine a
          // prefix cut here and one the provider renormalized score the same;
          // l2 and ip would score the raw prefix's shrunken length.  hamming
          // compares the prefix's signs, which renormalizing would not change.
          if (r.vectorMetric != VectorFieldType::METRIC_COSINE
              && r.vectorMetric != VectorFieldType::METRIC_HAMMING) {
            throw SchemaError("truncate_dims requires metric cosine or hamming (field: " +
                              std::string(name) + ")");
          }
          // normalized asserts unit-length input, but a truncated prefix of a
          // unit vector is shorter than 1.
          if (r.vectorNormalized) {
            throw SchemaError("normalized=true cannot be combined with truncate_dims "
                              "(a truncated prefix is not unit length; it is renormalized on write) (field: " +
                              std::string(name) + ")");
          }
        }
        // Binary vectors: hamming defaults to the bit encoding, and the two
        // only go together (bit also allows metric none, storage only).
        bool hamming = r.vectorMetric == VectorFieldType::METRIC_HAMMING;
        VectorEncoding encoding = hamming && !r.hasVectorEncoding ? VectorEncoding::BIT : r.vectorEncoding;
        if (hamming && encoding != VectorEncoding::BIT) {
          throw SchemaError("metric hamming requires encoding bit (field: " + std::string(name) + ")");
        }
        if (encoding == VectorEncoding::BIT) {
          if (!hamming && r.vectorMetric != VectorFieldType::METRIC_NONE) {
            throw SchemaError("encoding bit requires metric hamming or none (field: " +
                              std::string(name) + ")");
          }
          // The stored dimension packs into whole bytes.  dims 0 (inferred
          // from the first vector) is checked when vectors are written.
          bool truncatedBits = r.vectorTruncateDims > 0;
          int32_t storedDims = truncatedBits ? r.vectorTruncateDims : r.vectorDims;
          if (storedDims % 8 != 0) {
            throw SchemaError(std::string(truncatedBits ? "truncate_dims" : "dims") +
                              " must be a multiple of 8 for encoding bit (field: " + std::string(name) + ")");
          }
        }
        bool normalizeOnWrite;
        normalizeOnWrite = !r.vectorNormalized && (r.hasVectorNormalizeOnWrite
          ? r.vectorNormalizeOnWrite
          : (r.vectorMetric == VectorFieldType::METRIC_COSINE));
        // ANN overlays are built over the stored (truncated) column.
        bool truncated = r.vectorTruncateDims > 0;
        VectorAnnConfig ann = resolveAnnConfig(r.ann, truncated ? r.vectorTruncateDims : r.vectorDims,
                                               truncated ? "truncate_dims" : "dims", name);
        ft = std::make_shared<VectorFieldType>(name, r.vectorDims, flags,
                                               r.vectorMetric, r.vectorNormalized, normalizeOnWrite,
                                               encoding, ann, r.vectorTruncateDims);
        break;
      }
      default:
        throw SchemaError("Unsupported type for field: " + std::string(name));
    }

    if (r.longTerms) switch (*r.longTerms) {
      case LongTerms::HASH128: ft->longTerms = TermPolicy::HASH128; break;
      case LongTerms::TRUNCATE: ft->longTerms = TermPolicy::TRUNCATE; break;
      case LongTerms::REJECT: ft->longTerms = TermPolicy::REJECT; break;
    }
    if (r.bm25K1) ft->bm25.k1 = *r.bm25K1;
    if (r.bm25B) ft->bm25.b = *r.bm25B;
    if (r.isTemplate) ft->flags_ |= FieldType::ABSTRACT;
    // Apply any resolved storedResource_ override; empty means "keep default".
    if (!derived && !logical.storedResource.empty()) ft->storedResource_ = logical.storedResource;
    return ft;
  }
};

static LogicalField::Shape shapeFamily(FieldClass type) {
  if (type == FieldClass::NESTED) return LogicalField::Shape::NESTED;
  if (type == FieldClass::VECTOR) return LogicalField::Shape::VECTOR;
  if (type == FieldClass::GEO_POINT) return LogicalField::Shape::GEO;
  if (type == FieldClass::LONG_RANGE || type == FieldClass::DOUBLE_RANGE ||
      type == FieldClass::DATE_RANGE) {
    return LogicalField::Shape::RANGE;
  }
  return LogicalField::Shape::SCALAR;
}

static std::string resolveBinding(std::optional<std::string_view> label,
                           const LogicalField& logical, OpClass op) {
  if (label) {
    if (foldName(*label) == "self") return "self";
    if (!logical.variants.contains(*label)) {
      throw SchemaError("dangling defaults label '" + std::string(*label) + "' on field: " + logical.name);
    }
    return std::string(*label);
  }

  // Infer only the complementary text/string representation, after resolving
  // inheritance. Operations still check the chosen representation's capabilities.
  FieldType::Type preferred;
  if (op == OpClass::VALUE && logical.primary->type() == FieldType::TEXT) {
    preferred = FieldType::STRING;
  } else if (op == OpClass::SEARCH && logical.primary->type() == FieldType::STRING) {
    preferred = FieldType::TEXT;
  } else {
    return "self";
  }
  std::string selected;
  for (const auto& [name, type] : logical.variants) {
    if (type->type() != preferred || type->isPluginOutput()) continue;
    if (!selected.empty()) {
      auto key = op == OpClass::SEARCH ? "search" : "value";
      throw SchemaError(std::format(
          "ambiguous defaults.{} on field '{}': variants '{}' and '{}'; "
          "set defaults.{} to a variant label or 'self'",
          key, logical.name, selected, name, key));
    }
    selected = name;
  }
  return selected.empty() ? "self" : selected;
}

// A plugin type's outputs, as variants of the field: each declared FieldDef
// compiles like a field's, with only its physical settings.
static void compilePluginOutputs(LogicalField& logical, PluginField& plugin, bool isTemplate,
                                 FieldCompiler& compiler, AnalyzerDefinitions& analyzers,
                                 std::pmr::memory_resource& arena) {
  const auto& type = *plugin.registered->type;
  for (const auto& output : type.outputs) {
    std::string name = logical.name + "__" + output.label;
    auto fail = [&](const std::string& what) {
      throw SchemaError("field type '" + plugin.typeName + "' output '" + output.label + "': " + what +
                        " (field: " + logical.name + ")");
    };
    for (const auto& [label, variant] : logical.variants) {
      if (foldName(label) == foldName(output.label)) fail("collides with variant '" + label + "'");
    }
    if (output.label.size() > 124) fail("label cannot fit in a physical name");
    logical.maxRootLength = std::min(logical.maxRootLength, 127 - 2 - output.label.size());
    if (!isTemplate && name.size() > 127) fail("generated physical field name exceeds 127 bytes: " + name);
    // In the compile's arena: analysis caches key on the definition's address.
    auto* def = api::build::allocMessage<api::FieldDef>(arena);
    std::string error;
    if (!api::read_json(*def, output.def, arena, &error)) fail("invalid definition " + output.def + ": " + error);
    if (!def->parent.empty() || def->stored || def->stored_copy || def->stored_resource || def->variants
        || def->defaults || def->plugin_type || def->ignore_malformed || def->ignore_z_value) {
      fail("an output takes physical settings only");
    }
    if (!def->type) fail("names no type");
    switch (*def->type) {
      case FieldClass::ID: case FieldClass::NESTED: case FieldClass::FLATTENED: case FieldClass::SPARSE_VECTOR:
        fail("an output cannot have this type");
      default:
        break;
    }
    auto branch = physicalSettings(name, *def, ResolvedField{}, analyzers);
    validateDirectProps({name, *def, false}, branch);
    branch.isTemplate = isTemplate;
    ResolvedOwnership owned;
    owned.hasMulti = def->multi.has_value();
    owned.multi = def->multi.value_or(api::FieldDef::MultiMode::SINGLE);
    auto ft = compiler.create(name, branch, owned, true);
    bool storage = ft->indexed() || ft->rangeIndexed() || ft->hasColumn() || ft->type() == FieldType::VECTOR;
    if (!storage) fail("has neither an index nor a column");
    ft->flags_ |= FieldType::PLUGIN_OUTPUT;
    if (output.access == OutputAccess::EXPLICIT) ft->flags_ |= FieldType::OUTPUT_EXPLICIT;
    if (output.access == OutputAccess::PRIVATE) ft->flags_ |= FieldType::OUTPUT_PRIVATE;
    if (!output.retrievable) ft->flags_ |= FieldType::NOT_RETRIEVABLE;
    logical.variants.emplace(output.label, std::move(ft));
    plugin.outputs.push_back(output.label);
  }
  // project() reads what a document's columns give back exactly.
  for (const auto& label : type.projects) {
    auto& ft = *logical.variants.at(label);
    bool integer = FieldType::isNumericColumn(ft.type()) && ft.type() != FieldType::FLOAT
                   && ft.type() != FieldType::DOUBLE && ft.hasColumn();
    bool bytes = ft.type() == FieldType::STRING && !ft.indexed() && ft.hasColumn();
    if (!integer && !bytes) {
      throw SchemaError("field type '" + plugin.typeName + "': project() reads output '" + label +
                        "', which is neither a column-only string nor an integer with a column (field: " +
                        logical.name + ")");
    }
  }
}

// Validate one stored_resources entry and build its StoredFieldType.
static std::shared_ptr<StoredFieldType> storedResourceType(std::string_view name,
                                                           const api::StoredResourceDef& def) {
  auto fail = [&](const std::string& msg) {
    throw SchemaError(msg + " (stored resource: " + std::string(name) + ")");
  };
  // '_' + name + '_' can be neither a document field nor a suffix template
  // (suffix matching anchors on a field name's last underscore).
  if (name.size() < 3 || name.back() != '_' || !Schema::validTemplateName(name)) {
    fail("invalid stored resource name: '_', ASCII letters, digits, or underscores, and a closing '_'");
  }
  if (def.layout.value_or(api::StoredResourceDef_::Layout::INLINE) != api::StoredResourceDef_::Layout::INLINE) {
    fail("the separated layout is only available to " + std::string(Postings::SOURCE_RESOURCE) + " in this release");
  }
  if (def.enabled || def.min_live_ratio || def.min_file_bytes || def.max_files || !def.includes.empty() ||
      !def.excludes.empty()) {
    fail("enabled, min_live_ratio, min_file_bytes, max_files, includes and excludes apply only to " +
         std::string(Postings::SOURCE_RESOURCE));
  }
  StoredCodec codec = def.codec.value_or(StoredCodec::LZ4);
  if (codec != StoredCodec::LZ4 && codec != StoredCodec::ZSTD) {
    fail("unknown codec value " + std::to_string((int)codec) + "; valid: lz4, zstd");
  }
  auto format = StoredChunkFormat::defaults(codec == StoredCodec::ZSTD ? StoredChunkFormat::ZSTD
                                                                       : StoredChunkFormat::LZ4);
  if (def.zstd_level) {
    if (codec != StoredCodec::ZSTD) fail("zstd_level requires codec zstd");
    if (*def.zstd_level < 1 || *def.zstd_level > 22) fail("zstd_level must be 1 to 22");
    format.zstdLevel = *def.zstd_level;
  }
  if (def.chunk_size_bytes) {
    if (*def.chunk_size_bytes < 1024 || *def.chunk_size_bytes > 4 * 1024 * 1024) {
      fail("chunk_size_bytes must be 1024 to 4194304");
    }
    format.chunkTarget = (uint32_t)*def.chunk_size_bytes;
  }
  if (def.max_docs_per_chunk) {
    if (*def.max_docs_per_chunk < 1 || *def.max_docs_per_chunk > 65536) {
      fail("max_docs_per_chunk must be 1 to 65536");
    }
    format.maxDocsPerChunk = (uint32_t)*def.max_docs_per_chunk;
  }
  if (def.zstd_dictionary.value_or(false)) {
    if (codec != StoredCodec::ZSTD) fail("zstd_dictionary requires codec zstd");
    format.dictionaryBytes = StoredChunkFormat::DEFAULT_DICTIONARY_BYTES;
  }
  if (def.zstd_dictionary_bytes) {
    if (!format.dictionaryBytes) fail("zstd_dictionary_bytes requires zstd_dictionary: true");
    if (*def.zstd_dictionary_bytes < 1024 || *def.zstd_dictionary_bytes > 262144) {
      fail("zstd_dictionary_bytes must be 1024 to 262144");
    }
    format.dictionaryBytes = (uint32_t)*def.zstd_dictionary_bytes;
  }
  return std::make_shared<StoredFieldType>(name, format);
}

// The "_source_" entry: the separated layout with the source format's codecs.
SourceSettings SourceSettings::resolve(const api::StoredResourceDef& def) {
  auto fail = [](const std::string& msg) {
    throw SchemaError(msg + " (stored resource: " + std::string(Postings::SOURCE_RESOURCE) + ")");
  };
  SourceSettings out;
  if (def.stored_copy) fail("stored_copy applies only to inline stored resources");
  out.enabled = def.enabled.value_or(true);
  if (def.layout.value_or(api::StoredResourceDef_::Layout::SEPARATED) != api::StoredResourceDef_::Layout::SEPARATED) {
    fail("layout must be separated");
  }
  StoredCodec codec = def.codec.value_or(StoredCodec::ZSTD);
  switch (codec) {
    case StoredCodec::ZSTD: out.codec = source::Codec::ZSTD; break;
    case StoredCodec::LZ4: out.codec = source::Codec::LZ4; break;
    default: fail("unknown codec value " + std::to_string((int)codec) + "; valid: lz4, zstd");
  }
  if (def.zstd_level) {
    if (codec != StoredCodec::ZSTD) fail("zstd_level requires codec zstd");
    if (*def.zstd_level < 1 || *def.zstd_level > 22) fail("zstd_level must be 1 to 22");
    out.zstdLevel = out.mergeZstdLevel = *def.zstd_level;
  }
  if (def.chunk_size_bytes) {
    if (*def.chunk_size_bytes < 1024 || *def.chunk_size_bytes > 4 * 1024 * 1024) {
      fail("chunk_size_bytes must be 1024 to 4194304");
    }
    out.blockBytes = (uint32_t)*def.chunk_size_bytes;
  }
  if (def.max_docs_per_chunk) {
    if (*def.max_docs_per_chunk < 1 || *def.max_docs_per_chunk > 65536) {
      fail("max_docs_per_chunk must be 1 to 65536");
    }
    out.maxDocsPerBlock = (uint32_t)*def.max_docs_per_chunk;
  }
  if (codec != StoredCodec::ZSTD) out.dictionaryBytes = 0;
  if (def.zstd_dictionary) {
    if (*def.zstd_dictionary && codec != StoredCodec::ZSTD) fail("zstd_dictionary requires codec zstd");
    if (!*def.zstd_dictionary) out.dictionaryBytes = 0;
  }
  if (def.zstd_dictionary_bytes) {
    if (!out.dictionaryBytes) fail("zstd_dictionary_bytes requires codec zstd with zstd_dictionary on");
    if (*def.zstd_dictionary_bytes < 1024 || *def.zstd_dictionary_bytes > 262144) {
      fail("zstd_dictionary_bytes must be 1024 to 262144");
    }
    out.dictionaryBytes = (uint32_t)*def.zstd_dictionary_bytes;
  }
  if (def.min_live_ratio) {
    if (!(*def.min_live_ratio > 0.0 && *def.min_live_ratio <= 1.0)) fail("min_live_ratio must be above 0 and at most 1");
    out.minLiveRatio = *def.min_live_ratio;
  }
  if (def.min_file_bytes) {
    if (*def.min_file_bytes < 0) fail("min_file_bytes must not be negative");
    out.minFileBytes = (uint64_t)*def.min_file_bytes;
  }
  if (def.max_files) {
    if (*def.max_files < 1) fail("max_files must be at least 1");
    out.maxFiles = (uint32_t)*def.max_files;
  }
  try {
    out.filter = source::SourceFilter(def.includes, def.excludes);
  } catch (const std::invalid_argument& e) {
    fail(e.what());
  }
  return out;
}

std::span<const api::Warning> Schema::responseWarnings(std::pmr::memory_resource& arena) const {
  std::span<const api::Warning> out;
  auto* warnings = api::build::allocArray(out, updateWarnings.size(), arena);
  for (size_t i = 0; i < updateWarnings.size(); i++) {
    warnings[i].code = api::build::arenaStr(arena, updateWarnings[i].first);
    warnings[i].message = api::build::arenaStr(arena, updateWarnings[i].second);
  }
  return out;
}

std::shared_ptr<Schema> Schema::fromProto(const luxir::api::SchemaDef& def, const Schema* base) {
  return compile(def, base, InvalidStopWords::REJECT);
}

std::shared_ptr<Schema> Schema::compile(const api::SchemaDef& def, const Schema* base, InvalidStopWords invalidStopWords) {
  auto schema = std::make_shared<Schema>();

  // ---- assemble the authored source entries (merge or replace) ----
  // All FieldDef views are backed by the request or by baseArena; both live
  // until the entries have been serialized AND resolved below.
  std::pmr::monotonic_buffer_resource baseArena;
  luxir::api::SchemaDef baseSrc;
  if (base != nullptr && !base->sourceDef_.empty()) {
    parseSchemaDef(base->sourceDef_, baseSrc, baseArena);
  }

  using SynonymPair = std::pair<std::string_view, api::Synonyms>;
  std::vector<SynonymPair> synonymPairs;
  for (const auto& [name, entries] : baseSrc.synonyms) {
    if (!def.synonyms.contains(name)) {
      synonymPairs.emplace_back(name, entries);
      schema->synonymSets.emplace(name, base->synonymSets.at(std::string(name)));
    }
  }
  for (const auto& [name, wire] : def.synonyms) {
    try {
      if (invalidStopWords == InvalidStopWords::REJECT && !api::validSearchName(name)) {
        throw RequestError("Names are restricted to [A-Za-z0-9_-]+.");
      }
      std::vector<SynonymEntry> entries;
      entries.reserve(wire.entries.size());
      for (const auto& entry : wire.entries) entries.push_back(SynonymSet::readEntry(entry, entries.size() + 1));
      if (!schema->synonymSets.emplace(name, std::make_shared<SynonymSet>(std::move(entries))).second) {
        throw RequestError("Duplicate set name");
      }
      synonymPairs.emplace_back(name, wire);
    } catch (const RequestError& e) {
      throw SchemaError(std::format("Synonym set '{}': {}", name, e.what()));
    }
  }
  std::ranges::sort(synonymPairs, {}, &SynonymPair::first);

  using SettingsPair = std::pair<std::string_view, api::TopDocs>;
  std::vector<SettingsPair> settingsPairs;
  for (const auto& [name, list] : baseSrc.search_settings) {
    if (!def.search_settings.contains(name)) {
      settingsPairs.emplace_back(name, list);
      schema->searchSettings.emplace(name, base->searchSettings.find(name)->second);
    }
  }
  for (const auto& [name, list] : def.search_settings) {
    try {
      if (invalidStopWords == InvalidStopWords::REJECT && !api::validSearchName(name)) {
        throw RequestError("Names are restricted to [A-Za-z0-9_-]+.");
      }
      if (invalidStopWords == InvalidStopWords::REJECT) api::checkStoredSettings(list);
      auto [it, inserted] = schema->searchSettings.try_emplace(std::string(name));
      if (!inserted) throw RequestError("Duplicate settings name.");
      auto& bytes = it->second;
      if (!api::encode(list, bytes)) throw RequestError("Cannot encode the list.");
      bytes.resize(bytes.size() + api::PADDED_PROTO_INPUT_BYTES);
      settingsPairs.emplace_back(name, list);
    } catch (const RequestError& e) {
      throw SchemaError(std::format("Search settings '{}': {}", name, e.what()));
    }
  }
  std::ranges::sort(settingsPairs, {}, &SettingsPair::first);

  sv_flat_set newNames;
  for (const auto& [name, fd] : def.fields) newNames.insert(name);
  for (const auto& [name, fd] : def.templates) {
    if (!newNames.insert(name).second) {
      throw SchemaError("'" + std::string(name) + "' appears in both fields and templates");
    }
  }

  std::vector<SourceEntry> entries;
  entries.reserve(baseSrc.fields.size() + baseSrc.templates.size() +
                  def.fields.size() + def.templates.size() + 2);
  // Base entries not overridden by the new def (a new name replaces the base
  // entry wherever it lived, so a field can be re-declared as a template and
  // vice versa).
  for (const auto& [name, fd] : baseSrc.fields) {
    if (!newNames.contains(name)) entries.push_back({name, *fd, false});
  }
  for (const auto& [name, fd] : baseSrc.templates) {
    if (!newNames.contains(name)) entries.push_back({name, *fd, true});
  }
  auto addEntry = [&](std::string_view name, const api::FieldDef& fd, bool isTemplate) {
    auto& entry = entries.emplace_back(SourceEntry{name, fd, isTemplate});
    // Replacing variants or analysis leaves the primary's authored switch
    // in place. Resolution discards it if the primary changes type.
    if (!fd.endpos) {
      const auto& prior = isTemplate ? baseSrc.templates : baseSrc.fields;
      if (auto old = prior.find(name)) entry.retainedEndpos = (*old)->endpos;
    }
  };
  for (const auto& [name, fd] : def.fields) addEntry(name, *fd, false);
  for (const auto& [name, fd] : def.templates) addEntry(name, *fd, true);

  // Stored resources merge the same way: a named entry replaces the base one.
  using ResourcePair = std::pair<std::string_view, api::StoredResourceDef>;
  std::vector<ResourcePair> resources;
  for (const auto& [name, rd] : baseSrc.stored_resources) {
    if (!def.stored_resources.contains(name)) resources.push_back({name, rd});
  }
  for (const auto& [name, rd] : def.stored_resources) {
    std::erase_if(resources, [&](const ResourcePair& r) { return r.first == name; });  // last wins
    resources.push_back({name, rd});
  }
  std::ranges::sort(resources, {}, &ResourcePair::first);

  // The document source store is a reserved resource with its own layout; it is
  // resolved here and never registered as a stored-fields type.
  for (const auto& [name, rd] : resources) {
    if (name == Postings::SOURCE_RESOURCE) schema->source = SourceSettings::resolve(rd);
  }

  // Validate an explicit policy selection. An invalid stored selection is
  // kept with a warning, and the writer falls back to the default policy.
  // An update that omits the policy shares the base spec without rechecking
  // it, so the writer can keep its current policy instance.
  if (def.merge_policy) {
    const auto& mergePolicy = *def.merge_policy;
    try {
      validateMergeLimits(mergePolicy);
      MergePolicyRegistry::global().validate(mergePolicy.name, mergePolicy.params);
    } catch (const std::invalid_argument& e) {
      if (invalidStopWords == InvalidStopWords::REJECT) throw SchemaError(std::string("merge_policy: ") + e.what());
      LOG_WARN("Stored merge_policy is invalid, merging with the default policy: {}", e.what());
    }
    schema->mergePolicy = std::make_shared<const MergePolicySpec>(mergePolicy);
  } else if (base) {
    schema->mergePolicy = base->mergePolicy;
  }

  // Overlays merge by name: a named overlay is set, the others are kept, and a
  // named overlay with no kind removes it. Kept entries reuse the base's
  // compiled specs without rechecking them, as an omitted merge_policy does.
  // An invalid requested entry fails the request; an invalid stored one (its
  // kind's plugin is gone) loads with a warning and is not built.
  std::vector<api::SegmentOverlayDef> segmentOverlays(baseSrc.segment_overlays.begin(), baseSrc.segment_overlays.end());
  {
    sv_flat_set requested;
    for (const auto& overlay : def.segment_overlays) {
      if (!requested.insert(overlay.name).second) {
        throw SchemaError("segment_overlays: duplicate overlay '" + std::string(overlay.name) + "'");
      }
      auto existing = std::ranges::find(segmentOverlays, overlay.name, &api::SegmentOverlayDef::name);
      if (overlay.kind.empty()) {
        if (existing != segmentOverlays.end()) segmentOverlays.erase(existing);
      } else if (existing != segmentOverlays.end()) {
        *existing = overlay;
      } else {
        segmentOverlays.push_back(overlay);
      }
    }
    std::ranges::sort(segmentOverlays, {}, &api::SegmentOverlayDef::name);
    for (const auto& overlay : segmentOverlays) {
      std::string overlayName = segmentOverlayName(overlay);
      if (base && !requested.contains(overlay.name)) {
        auto kept = std::ranges::find(base->segmentOverlays, overlayName, &SegmentOverlaySpec::overlayName);
        if (kept != base->segmentOverlays.end()) {
          schema->segmentOverlays.push_back(*kept);
          continue;
        }
        if (std::ranges::find(base->unavailableOverlays, overlayName) != base->unavailableOverlays.end()) {
          schema->unavailableOverlays.push_back(std::move(overlayName));
          continue;
        }
      }
      try {
        schema->segmentOverlays.push_back(SegmentOverlayRegistry::global().make(overlay));
      } catch (const std::invalid_argument& e) {
        if (invalidStopWords == InvalidStopWords::REJECT) throw SchemaError(std::string("segment_overlays: ") + e.what());
        LOG_WARN("Stored segment overlay '{}' is not built and its existing overlays are kept: {}", overlay.name, e.what());
        schema->unavailableOverlays.push_back(std::move(overlayName));
      }
    }
  }

  // Materialize the reserved fields when absent: a REPLACE_ALL that omits them gets
  // working defaults instead of a silently broken collection.
  auto hasEntry = [&](std::string_view name) {
    return std::ranges::any_of(entries, [&](const SourceEntry& e) { return e.name == name; });
  };
  if (!hasEntry("id")) {
    SourceEntry e{"id", {}, false};
    e.def.type = FieldClass::ID;
    entries.push_back(e);
  }
  if (!hasEntry("_version_")) {
    SourceEntry e{"_version_", {}, false};
    e.def.type = FieldClass::INT;
    entries.push_back(e);
  }

  // Deterministic authored order: fields = id, _version_, then alpha; templates alpha.
  auto rank = [](const SourceEntry& e) -> int {
    if (e.isTemplate) return 3;
    if (e.name == "id") return 0;
    if (e.name == "_version_") return 1;
    return 2;
  };
  std::ranges::sort(entries, [&](const SourceEntry& a, const SourceEntry& b) {
    int ra = rank(a), rb = rank(b);
    if (ra != rb) return ra < rb;
    return a.name < b.name;
  });

  for (auto& e : entries) {
    // Empty wrappers retain presence; there is no backing array to copy/sort.
    if (!e.def.variants || e.def.variants->entries.empty()) continue;
    auto& map = e.def.variants->entries;
    using Pair = std::pair<std::string_view, hpp_proto::indirect_view<api::FieldDef>>;
    std::span<const Pair> sorted;
    auto* pairs = api::build::allocArray(sorted, map.size(), baseArena);
    std::copy(map.begin(), map.end(), pairs);
    std::sort(pairs, pairs + map.size(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });
    map = api::map_view<std::string_view, hpp_proto::indirect_view<api::FieldDef>>(sorted);
  }

  // ---- resolve the whole merged graph ----
  sv_entry_map defMap;
  defMap.reserve(entries.size());
  // folded(name) -> authored name: two names differing only by ASCII case are
  // almost certainly a typo, so reject at authoring time.
  boost::unordered_flat_map<std::string, std::string_view> folded;
  folded.reserve(entries.size());
  for (const auto& e : entries) {
    if (e.isTemplate) {
      if (!validTemplateName(e.name)) {
        throw SchemaError("invalid template name '" + std::string(e.name) +
                          "': must be '_' followed by ASCII letters, digits, or underscores");
      }
    } else if (!validFieldName(e.name)) {
      throw SchemaError("invalid field name '" + std::string(e.name) +
                        "': ASCII letters, digits, and underscores, starting with a letter");
    }
    if (!defMap.emplace(e.name, &e).second) {
      throw SchemaError("duplicate definition of '" + std::string(e.name) + "'");
    }
    auto [it, inserted] = folded.emplace(foldName(e.name), e.name);
    if (!inserted) {
      throw SchemaError("'" + std::string(e.name) + "' differs only by case from '" +
                        std::string(it->second) + "'");
    }
  }

  AnalyzerDefinitions analyzers;
  sv_resolved_map resolved;
  sv_flat_set visiting;
  for (const auto& e : entries) {
    resolveField(e.name, defMap, resolved, visiting, analyzers);
    validateDirectProps(e, resolved.find(e.name)->second);
  }
  for (auto& e : entries) {
    if (resolved.at(e.name).type == FieldClass::TEXT && e.retainedEndpos) e.def.endpos = e.retainedEndpos;
  }

  // ---- serialize the authored source (this is what GET echoes and what persists) ----
  auto authoredSort = def.index_sort ? def.index_sort : baseSrc.index_sort;
  {
    std::vector<std::pair<std::string_view, hpp_proto::indirect_view<api::FieldDef>>> fieldPairs;
    std::vector<std::pair<std::string_view, hpp_proto::indirect_view<api::FieldDef>>> templatePairs;
    for (auto& e : entries) {
      (e.isTemplate ? templatePairs : fieldPairs).push_back({e.name, &e.def});
    }
    luxir::api::SchemaDef src;
    src.search_settings = std::span<const SettingsPair>(settingsPairs);
    src.synonyms = api::map_view<std::string_view, api::Synonyms>(std::span<const SynonymPair>(synonymPairs));
    // A SET without index_sort keeps the base setting; one without keys clears it.
    if (authoredSort && !authoredSort->keys.empty()) src.index_sort = authoredSort;
    src.fields = luxir::api::map_view<std::string_view, hpp_proto::indirect_view<api::FieldDef>>(
      std::span<const std::pair<std::string_view, hpp_proto::indirect_view<api::FieldDef>>>(fieldPairs.data(), fieldPairs.size()));
    src.templates = luxir::api::map_view<std::string_view, hpp_proto::indirect_view<api::FieldDef>>(
      std::span<const std::pair<std::string_view, hpp_proto::indirect_view<api::FieldDef>>>(templatePairs.data(), templatePairs.size()));
    src.stored_resources = luxir::api::map_view<std::string_view, api::StoredResourceDef>(
      std::span<const ResourcePair>(resources.data(), resources.size()));
    // A SET without id_mode keeps the base setting.
    src.id_mode = def.id_mode ? def.id_mode : baseSrc.id_mode;
    if (src.id_mode && (int)*src.id_mode > (int)api::SchemaDef::IdMode::REQUIRE) {
      throw SchemaError("unknown id_mode " + std::to_string((int)*src.id_mode));
    }
    schema->idMode = src.id_mode.value_or(api::SchemaDef::IdMode::ALLOW_MISSING);
    src.merge_policy = def.merge_policy ? def.merge_policy : baseSrc.merge_policy;
    src.segment_overlays = segmentOverlays;
    // A SET without append_only keeps the base setting; enabled=false clears it.
    auto appendOnly = def.append_only ? def.append_only : baseSrc.append_only;
    if (appendOnly && appendOnly->enabled) {
      src.append_only = appendOnly;
      schema->appendOnly = true;
      schema->appendOnlyDropIds = appendOnly->ids == api::SchemaDef::AppendOnly::IdPolicy::DROP_IDS;
      if (schema->idMode == api::SchemaDef::IdMode::REQUIRE) {
        throw SchemaError("append_only takes no ids, so it cannot be combined with id_mode REQUIRE");
      }
    }
    schema->sourceDef_ = serializeSchemaDef(src);
  }

  ownership_map ownership;
  for (const auto& e : entries) resolveOwnership(e.name, defMap, ownership);
  validateReservedFields(resolved, ownership);
  FieldCompiler compiler{invalidStopWords, {}, {}};
  for (const auto& e : entries) {
    const auto& r = resolved.at(e.name);
    const auto& owned = ownership.at(e.name);
    auto logical = std::make_unique<LogicalField>();
    logical->name = e.name;
    std::shared_ptr<PluginField> plugin;
    if (r.pluginType) {
      plugin = std::make_shared<PluginField>();
      plugin->typeName = r.pluginType->name;
      plugin->builtinPrimary = r.hasType;
      plugin->ignoreMalformed = r.geoIgnoreMalformed.value_or(false);
      try {
        plugin->registered = FieldTypeRegistry::global().make(*r.pluginType);
      } catch (const std::invalid_argument& error) {
        // A request naming the field fails. A stored definition, or one an
        // update keeps without naming it, loads without its type.
        bool requested = !base || newNames.contains(e.name);
        if (invalidStopWords == InvalidStopWords::REJECT && requested) {
          throw SchemaError(std::string(error.what()) + " (field: " + std::string(e.name) + ")");
        }
        LOG_WARN("Field '{}' is unavailable until its plugin field type is: {}", e.name, error.what());
        plugin->unavailable = error.what();
      }
    }
    if (plugin && !plugin->builtinPrimary) {
      FieldType::flag_type flags = owned.multi != api::FieldDef::MultiMode::SINGLE ? FieldType::MULTI_VALUED : 0;
      if (r.isTemplate) flags |= FieldType::ABSTRACT;
      logical->primary = std::make_shared<PluginTypedFieldType>(e.name, plugin->typeName, plugin->unavailable, flags);
    } else {
      logical->primary = compiler.create(e.name, r, owned);
    }
    auto validateStoredPhrases = [&](FieldType& field) {
      if (field.type() == FieldType::TEXT && ((const TextFieldType&) field).storedPhrases
          && !logical->primary->hasStoredPhraseSource()) {
        throw SchemaError("stored_phrases requires a stored source for field: " + std::string(field.name()));
      }
    };
    validateStoredPhrases(*logical->primary);
    const auto& resourceName = logical->primary->storedResource_;
    if (resourceName == Postings::SOURCE_RESOURCE) {
      throw SchemaError("stored_resource '" + resourceName + "' is the document source store (field: " +
                        std::string(e.name) + ")");
    }
    auto resource = std::ranges::lower_bound(resources, std::string_view(resourceName), {}, &ResourcePair::first);
    bool resourceDeclared = resource != resources.end() && resource->first == resourceName;
    if (!resourceDeclared && resourceName != Postings::STORED_DEFAULT_RESOURCE) {
      throw SchemaError("stored_resource '" + resourceName + "' is not declared in stored_resources (field: " +
                        std::string(e.name) + ")");
    }
    logical->primary->storedCopy_ = owned.storedCopy.value_or(!resourceDeclared || resource->second.stored_copy.value_or(true));
    logical->multi = logical->primary->multiValued();
    logical->shape = plugin && !plugin->builtinPrimary ? LogicalField::Shape::SCALAR : shapeFamily(r.type);
    if (r.type == FieldClass::FLATTENED && owned.variants && !owned.variants->entries.empty()) {
      throw SchemaError("flattened fields cannot have variants: " + logical->name);
    }
    if (owned.variants) {
      boost::unordered_flat_set<std::string> labels;
      for (const auto& [label, view] : owned.variants->entries) {
        std::string name = logical->name + "__" + std::string(label);
        if (!validDeclaredVariantLabel(label)) {
          throw SchemaError("invalid variant label '" + std::string(label) + "' on field: " + logical->name
              + (label.ends_with('_') ? ". Trailing underscores are reserved for generated fields" : ""));
        }
        if (!labels.insert(foldName(label)).second) {
          throw SchemaError("duplicate or case-colliding variant label: " + name);
        }
        if (label.size() > 124) throw SchemaError("variant label cannot fit in a physical name: " + name);
        logical->maxRootLength = std::min(logical->maxRootLength, 127 - 2 - label.size());
        if (!e.isTemplate && name.size() > 127) {
          throw SchemaError("generated physical field name exceeds 127 bytes: " + name);
        }
        const auto& def = *view;
        if (def.multi || def.stored || def.stored_copy || def.stored_resource || def.ignore_malformed || def.ignore_z_value) {
          throw SchemaError("multi/stored/stored_copy/stored_resource/ignore_malformed/ignore_z_value belong to the "
                            "logical field, not variant: " + name);
        }
        if (def.variants || def.defaults) {
          throw SchemaError("variant cannot declare variants or defaults: " + name);
        }
        if (def.plugin_type) {
          throw SchemaError("variant cannot name a plugin type; name it on the field: " + name);
        }
        ResolvedField parent;
        if (!def.parent.empty()) {
          auto it = resolved.find(def.parent);
          if (it == resolved.end()) {
            throw SchemaError("Variant parent must name an authored field or template: " + std::string(def.parent));
          }
          parent = it->second;
        }
        auto branch = physicalSettings(name, def, parent, analyzers);
        validateDirectProps({name, def, false}, branch);
        if (branch.type == FieldClass::SPARSE_VECTOR) {
          throw SchemaError("variants cannot have type sparse_vector: " + name);
        }
        if (branch.type == FieldClass::ID) throw SchemaError("variant cannot have type id: " + name);
        if (branch.type == FieldClass::FLATTENED) throw SchemaError("variant cannot have type flattened: " + name);
        if (shapeFamily(branch.type) != logical->shape) {
          throw SchemaError("variant must have the primary's shape family: " + name);
        }
        if (logical->shape == LogicalField::Shape::VECTOR &&
            (r.vectorDims <= 0 || branch.vectorDims != r.vectorDims)) {
          throw SchemaError("vector variants require the same positive dims as the primary: " + name);
        }
        branch.isTemplate = e.isTemplate;
        auto ft = compiler.create(name, branch, owned, true);
        validateStoredPhrases(*ft);
        logical->variants.emplace(label, std::move(ft));
      }
    }
    if (plugin && plugin->registered) {
      compilePluginOutputs(*logical, *plugin, e.isTemplate, compiler, analyzers, baseArena);
      schema->pluginIdentities[std::string(e.name)] = {plugin->registered->identity};
    }
    // A plugin-typed field's own bindings stand unless its defaults override
    // them; they never apply to a field with a built-in type.
    const PluginBindings* typeBindings = plugin && plugin->registered && !plugin->builtinPrimary
        ? &plugin->registered->type->bindings : nullptr;
    auto bind = [&](std::optional<std::string_view> authored, OpClass op, std::string_view key,
                    const std::string* typeLabel) -> std::string {
      if (authored) {
        // Without its type, the field has no outputs to bind.
        if (plugin && !plugin->registered && !logical->variants.contains(*authored)) return "self";
        auto label = resolveBinding(authored, *logical, op);
        auto output = logical->variants.find(label);
        if (output != logical->variants.end() && (output->second->flags_ & FieldType::OUTPUT_PRIVATE)) {
          throw SchemaError(std::format("defaults.{} names private output '{}' of field '{}'", key, label,
                                        logical->name));
        }
        return label;
      }
      if (typeLabel && !typeLabel->empty()) return *typeLabel;
      return resolveBinding(std::nullopt, *logical, op);
    };
    const auto* defaults = owned.defaults;
    logical->search = bind(defaults ? defaults->search : std::nullopt, OpClass::SEARCH, "search",
                           typeBindings ? &typeBindings->search : nullptr);
    logical->value = bind(defaults ? defaults->value : std::nullopt, OpClass::VALUE, "value",
                          typeBindings ? &typeBindings->value : nullptr);
    if (defaults && defaults->sort) {
      logical->sort = bind(defaults->sort, OpClass::SORT, "sort", nullptr);
    } else {
      logical->sort = typeBindings && !typeBindings->sort.empty() ? typeBindings->sort : logical->value;
    }
    if (typeBindings) {
      if (!typeBindings->exists.empty()) logical->exists = typeBindings->exists;
      if (!typeBindings->primary.empty()) logical->primaryOp = typeBindings->primary;
    }
    logical->maxPhysicalRootLength = logical->maxRootLength;
    auto project = [&](std::string name, auto makeType) {
      auto label = name.substr(logical->name.size() + 2);
      if (name.size() > PackedTerm::MAX_LEN)
        throw SchemaError("generated field name exceeds its name limit: " + name);
      if (e.isTemplate) {
        if (label.size() > 124)
          throw SchemaError("generated variant label cannot fit a template instance: " + name);
        logical->maxRootLength = std::min(logical->maxRootLength, MAX_FIELD_NAME_BYTES - 2 - label.size());
      }
      logical->variants.emplace(std::move(label), makeType(name));
    };
    auto projectText = [&](FieldType& type) {
      if (type.type() != FieldType::TEXT || type.isPluginOutput()) return;
      auto& text = static_cast<const TextFieldType&>(type);
      if (text.endpos) project(valueEndsName(type.name()), [&](std::string_view name) {
        auto flags = FieldType::COLUMN_STORED | FieldType::DERIVED
            | (type.flags_ & (FieldType::MULTI_VALUED | FieldType::MULTI_ARRAY));
        return std::make_shared<ValueEndsFieldType>(name, flags);
      });
      if (text.commonGrams) project(commonGramName(type.name()), [](std::string_view name) {
        auto flags = FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::OMIT_NORMS
            | FieldType::DERIVED | FieldType::OUTPUT_EXPLICIT;
        return std::make_shared<TextFieldType>(name, flags, "keyword");
      });
    };
    projectText(*logical->primary);
    for (const auto& [label, type] : logical->variants)
      if (!isGeneratedLabel(label)) projectText(*type);

    logical->plugin = std::move(plugin);
    // Abstract variant prototypes are kept only in their logical template.
    // Concrete physical entries are also exposed through the legacy registry.
    schema->fieldTypeMap.emplace(e.name, logical->primary);
    if (!e.isTemplate) {
      for (const auto& [label, ft] : logical->variants) schema->fieldTypeMap.emplace(ft->name(), ft);
    }
    schema->logicalFields.emplace(e.name, std::move(logical));
  }

  if (authoredSort && !authoredSort->keys.empty()) {
    auto resolved = std::make_shared<IndexSortSpec>();
    auto invalidIndexSort = [&]() -> std::string {
      using WireSort = api::SchemaDef::IndexSort;
      const auto& keys = authoredSort->keys;
      if (keys.size() > IndexSortSpec::MAX_KEYS) {
        return "index_sort takes at most " + std::to_string(IndexSortSpec::MAX_KEYS) + " keys";
      }
      for (size_t i = 0; i < keys.size(); i++) {
        const auto& key = keys[i];
        std::string field(key.field);
        if (field.empty()) return "index_sort key " + std::to_string(i) + " names no field";
        if (std::ranges::find(resolved->keys, field, &IndexSortKey::field) != resolved->keys.end()) {
          return "index_sort names field '" + field + "' twice";
        }
        if (key.order != WireSort::Order::ASC && key.order != WireSort::Order::DESC && key.order != WireSort::Order::HILBERT) {
          return "unknown index_sort order " + std::to_string((int)key.order);
        }
        if (key.missing != WireSort::Missing::LAST && key.missing != WireSort::Missing::FIRST) {
          return "unknown index_sort missing placement " + std::to_string((int)key.missing);
        }
        if (!spaceParentPath(field).empty()) return "index_sort needs a root field: " + field;
        auto* ft = schema->findPhysical(field);
        if (!ft) return "index_sort field is not defined by a field or template: " + field;
        auto projection = (*ft)->keyProjection();
        bool hilbert = key.order == WireSort::Order::HILBERT;
        if (projection == FieldType::KeyProjection::NONE || (projection == FieldType::KeyProjection::HILBERT) != hilbert) {
          return "field has no column supporting the requested index_sort order: " + field;
        }
        if (hilbert && i + 1 != keys.size()) return "index_sort order hilbert is only allowed on the last key: " + field;
        resolved->keys.push_back({std::move(field), (IndexSortKey::Order)key.order,
                                  key.missing == WireSort::Missing::FIRST, (*ft)->type(), (*ft)->segmentTypeParameters()});
      }
      // A reorder moves root docs only; child rows would have to follow
      // their owners as blocks. Declared nested fields are refused. A nested
      // template alone is not: only a segment that holds child rows keeps
      // arrival order (and is not recorded as sorted).
      bool nested = std::ranges::any_of(schema->fieldTypeMap, [](const auto& e) {
        return e.second->type() == FieldType::NESTED && !e.second->isAbstract();
      });
      if (nested) return "index_sort is not supported on a schema with nested fields";
      return {};
    };
    if (std::string error = invalidIndexSort(); !error.empty()) {
      if (invalidStopWords == InvalidStopWords::REJECT) throw SchemaError(error);
      // A persisted schema must still load when its sort no longer resolves:
      // merges go back to arrival order, and the setting leaves the authored
      // source too, so the next SET does not trip over it.
      LOG_WARN("Clearing the stored index_sort: {}", error);
      schema->indexSort.reset();
      std::pmr::monotonic_buffer_resource arena;
      luxir::api::SchemaDef src;
      parseSchemaDef(schema->sourceDef_, src, arena);
      src.index_sort.reset();
      schema->sourceDef_ = serializeSchemaDef(src);
    } else {
      schema->indexSort = std::move(resolved);
    }
  }

  // Stored-fields resources share the field registry (a segment registers
  // each under its own name), so they cannot reuse a field or template name.
  // The source store is not a stored-fields type (its settings were resolved
  // above), but its name is reserved all the same.
  for (const auto& [name, rd] : resources) {
    if (name == Postings::SOURCE_RESOURCE) {
      if (schema->fieldTypeMap.contains(std::string(name))) {
        throw SchemaError("stored resource '" + std::string(name) + "' collides with a field or template name");
      }
      continue;
    }
    auto type = storedResourceType(name, rd);
    if (!schema->fieldTypeMap.emplace(std::string(name), std::move(type)).second) {
      throw SchemaError("stored resource '" + std::string(name) + "' collides with a field or template name");
    }
  }
  // The default resource is always available; without an entry it uses the
  // default format.
  std::string defaultName(Postings::STORED_DEFAULT_RESOURCE);
  if (schema->fieldTypeMap.find(defaultName) == schema->fieldTypeMap.end()) {
    schema->fieldTypeMap[defaultName] = std::make_shared<StoredFieldType>(defaultName);
  }

  for (const auto& e : entries) {
    if (!e.isTemplate && !schema->findRoot(e.name).primary) {
      throw SchemaError("Field path requires nested components: " + std::string(e.name));
    }
  }
  return schema;
}


Schema::RootField Schema::findComponent(std::string_view root) const {
  auto entry = fieldTypeMap.find(root);
  if (entry != fieldTypeMap.end()) {
    if (entry->second->isAbstract() || entry->second->isDerived()) return {};
  } else {
    auto split = root.find_last_of('_');
    auto dot = root.rfind('.');
    if (split == std::string_view::npos || split == 0
        || (dot != std::string_view::npos && split <= dot + 1)) return {};
    entry = fieldTypeMap.find(root.substr(split));
    if (entry == fieldTypeMap.end() || !entry->second->isAbstract()) return {};
  }
  const LogicalField* owner = nullptr;
  auto logical = logicalFields.find(entry->first);
  // Tests can insert or replace FieldTypes directly without a logical definition.
  if (logical != logicalFields.end() && logical->second->primary == entry->second) {
    owner = logical->second.get();
  }
  return {&entry->second, owner};
}

Schema::RootField Schema::findRoot(std::string_view root) const {
  if (!validFieldName(root)) return {};
  size_t end = root.find('.');
  while (end != std::string_view::npos) {
    auto parent = findComponent(root.substr(0, end));
    if (!parent.primary || (*parent.primary)->type() != FieldType::NESTED) return {};
    end = root.find('.', end + 1);
  }
  return findComponent(root);
}

bool Schema::isNestedPath(std::string_view path) const {
  auto root = findRoot(path);
  return root.primary && (*root.primary)->type() == FieldType::NESTED;
}

void Schema::requirePath(std::string_view path) const {
  if (path.empty()) return;
  auto root = findRoot(path);
  if (!root.primary || (*root.primary)->type() != FieldType::NESTED) {
    throw RequestError("Nested path not found: " + std::string(path), "unknown_field");
  }
}

std::string Schema::qualify(std::string_view path, std::string_view name) {
  if (path.empty()) return std::string(name);
  return std::string(path).append(".").append(name);
}

const std::shared_ptr<FieldType>* Schema::findPhysical(std::string_view name) const {
  // Stored resources occupy the reserved namespace, outside logical paths.
  if (name.starts_with('_') && name != "_version_") {
    auto exact = fieldTypeMap.find(name);
    return exact != fieldTypeMap.end() && dynamic_cast<StoredFieldType*>(exact->second.get())
        ? &exact->second : nullptr;
  }
  // Generated names are resolved root-first. Never suffix-match their tails.
  if (name.size() > PackedTerm::MAX_LEN) return nullptr;
  auto split = labelSplit(name);
  if (split == std::string_view::npos) return findRoot(name).primary;
  auto label = name.substr(split + 2);
  if (!validVariantLabel(label)) return nullptr;
  auto root = findRoot(name.substr(0, split));
  if (!root.owner) return nullptr;
  auto variant = root.owner->variants.find(label);
  if (variant == root.owner->variants.end()) return nullptr;
  if (name.size() > MAX_FIELD_NAME_BYTES && !isGeneratedLabel(label))
    return nullptr;
  return &variant->second;
}

static ResolvedFieldHandle handle(std::string_view root, std::string_view label,
                                   FieldType& type, const LogicalField* owner) {
  std::string physicalName(root);
  if (label != "self") {
    size_t limit = isGeneratedLabel(label) ? (size_t)PackedTerm::MAX_LEN : MAX_FIELD_NAME_BYTES;
    if (root.size() + 2 + label.size() > limit) {
      throw RequestError("Generated field name exceeds " + std::to_string(limit) + " bytes: "
                         + physicalName + "__" + std::string(label), "invalid_field_name");
    }
    physicalName.append("__").append(label);
  }
  return {std::string(root), std::move(physicalName), &type,
          label == "self" ? FieldRole::PRIMARY : FieldRole::VARIANT, owner,
          std::string(spaceParentPath(root))};
}

ResolvedFieldHandle Schema::resolveInput(std::string_view docKey,
    std::function_ref<bool(std::string_view)> existing) const {
  if (!validFieldName(docKey)) {
    throw RequestError("Invalid logical document key (derived selectors are not input fields): " +
                       std::string(docKey), "invalid_field_name");
  }
  auto root = findRoot(docKey);
  if (!root.primary) throw RequestError("Field not found: " + std::string(docKey), "unknown_field");
  if (root.owner && docKey.size() > root.owner->maxRootLength
      && (docKey.size() > root.owner->maxPhysicalRootLength || !existing(docKey))) {
    throw RequestError("Template instance root exceeds " + std::to_string(root.owner->maxRootLength) +
                       " bytes needed to fit its variants: " + std::string(docKey), "invalid_field_name");
  }
  return handle(docKey, "self", **root.primary, root.owner);
}

// "field.key.path" names a key path inside a FLATTENED field. A flattened
// field cannot be a path component of a declared field, so the first prefix
// that resolves to one (after any nested path components) is the field, and
// the rest is the key path, which may hold any bytes except NUL.
std::optional<ResolvedFieldHandle> Schema::resolveKeyPath(std::string_view name, OpClass op) const {
  for (size_t dot = name.find('.'); dot != std::string_view::npos; dot = name.find('.', dot + 1)) {
    auto prefix = name.substr(0, dot);
    auto root = findRoot(prefix);
    if (!root.primary) return std::nullopt;
    if ((*root.primary)->type() == FieldType::NESTED) continue;
    if (!flattenedType(root.primary->get())) return std::nullopt;
    auto key = name.substr(dot + 1);
    if (key.empty() || key.find('\0') != std::string_view::npos) {
      throw RequestError("Invalid flattened key path: " + std::string(name), "invalid_field_name");
    }
    if (op == OpClass::RETRIEVE || op == OpClass::PRIMARY) {
      throw RequestError("Field '" + std::string(name) + "' is a key path of flattened field '" +
                         std::string(prefix) + "'; retrieve '" + std::string(prefix) + "' instead",
                         "invalid_field");
    }
    auto target = handle(prefix, "self", **root.primary, root.owner);
    target.flatPrefix.assign(key).push_back('\0');
    return target;
  }
  return std::nullopt;
}

ResolvedFieldHandle Schema::resolveFor(std::string_view name, OpClass op) const {
  if (auto keyPath = resolveKeyPath(name, op)) return std::move(*keyPath);
  auto split = labelSplit(name);
  auto rootName = split == std::string_view::npos ? name : name.substr(0, split);
  if (!validFieldName(rootName)) {
    throw RequestError("Invalid field or selector root: " + std::string(name), "invalid_field_name");
  }
  if (rootName == "_version_" && op != OpClass::RETRIEVE) {
    throw RequestError("Field '_version_' is retrieval-only", "retrieval_only");
  }
  auto root = findRoot(rootName);
  if (!root.primary) throw RequestError("Field not found: " + std::string(rootName), "unknown_field");
  if ((*root.primary)->type() == FieldType::NESTED
      && op != OpClass::PRIMARY && op != OpClass::SEARCH && op != OpClass::EXISTS
      && op != OpClass::RETRIEVE) {
    throw RequestError("Nested path has no scalar value: " + std::string(rootName), "invalid_field");
  }
  std::string_view label = "self";
  if (split != std::string_view::npos) {
    label = name.substr(split + 2);
    if (foldName(label) == "self") {
      label = "self";
    } else if (!validVariantLabel(label)) {
      throw RequestError("Invalid variant selector: " + std::string(name), "invalid_field_name");
    }
  } else if (root.owner) {
    label = root.owner->binding(op);
  }
  if (label == "self") {
    auto target = handle(rootName, label, **root.primary, root.owner);
    // A bare flattened root matches and facets leaf values under any key.
    if ((op == OpClass::SEARCH || op == OpClass::VALUE || op == OpClass::SORT) && flattenedType(target.fieldType)) {
      target.flatPrefix.push_back('\0');
    }
    return target;
  }
  if (root.owner) {
    auto variant = root.owner->variants.find(label);
    if (variant != root.owner->variants.end()) {
      // A binding may lead to any output; a name only to one the type exposes.
      auto& type = *variant->second;
      if (split != std::string_view::npos && type.isPluginOutput()) {
        if (type.flags_ & FieldType::OUTPUT_PRIVATE) {
          throw RequestError("Unknown variant label '" + std::string(label) + "' on field: " +
                             std::string(rootName), "unknown_field");
        }
        if (op == OpClass::RETRIEVE && (type.flags_ & FieldType::NOT_RETRIEVABLE)) {
          throw RequestError("Field '" + std::string(name) + "' is not retrievable", "invalid_field");
        }
      }
      return handle(rootName, label, type, root.owner);
    }
  }
  throw RequestError("Unknown variant label '" + std::string(label) + "' on field: " +
                     std::string(rootName), "unknown_field");
}

ResolvedFieldHandle Schema::resolveOutput(const ResolvedFieldHandle& field, std::string_view label) const {
  const auto* plugin = field.owner ? field.owner->plugin.get() : nullptr;
  if (!plugin || !plugin->registered) {
    throw RequestError("Field '" + field.logicalName + "' has no plugin field type", "invalid_field");
  }
  auto output = field.owner->variants.find(label);
  if (output == field.owner->variants.end() || !output->second->isPluginOutput()) {
    throw RequestError("Field type '" + plugin->typeName + "' of field '" + field.logicalName +
                       "' has no output '" + std::string(label) + "'", "unknown_field");
  }
  return handle(field.logicalName, label, *output->second, field.owner);
}

const PluginField* Schema::pluginField(std::string_view name) const {
  auto logical = logicalFields.find(name);
  return logical == logicalFields.end() ? nullptr : logical->second->plugin.get();
}

const LogicalField* Schema::logicalOwner(std::string_view root) const { return findRoot(root).owner; }

void Schema::disablePluginField(std::string_view name, std::string reason) {
  auto entry = logicalFields.find(name);
  if (entry == logicalFields.end() || !entry->second->plugin) return;
  auto logical = std::make_shared<LogicalField>(*entry->second);
  auto plugin = std::make_shared<PluginField>(*logical->plugin);
  bool concrete = !logical->primary->isAbstract();
  for (const auto& label : plugin->outputs) {
    logical->variants.erase(label);
    if (concrete) fieldTypeMap.erase(logical->name + "__" + label);
  }
  for (auto* binding : {&logical->search, &logical->value, &logical->sort, &logical->exists, &logical->primaryOp}) {
    if (!logical->variants.contains(*binding)) *binding = "self";
  }
  if (!plugin->builtinPrimary) {
    auto primary = std::make_shared<PluginTypedFieldType>(logical->name, plugin->typeName, reason,
                                                          logical->primary->flags_);
    fieldTypeMap[logical->name] = primary;
    logical->primary = std::move(primary);
  }
  plugin->registered.reset();
  plugin->outputs.clear();
  plugin->unavailable = std::move(reason);
  logical->plugin = std::move(plugin);
  entry->second = std::move(logical);
}

FieldType* Schema::physical(std::string_view name) const {
  auto* type = findPhysical(name);
  if (!type) throw RequestError("Physical field not found: " + std::string(name), "unknown_field");
  return type->get();
}

std::vector<std::string> Schema::searchableFields(
    std::span<const std::string_view> physicalNames, std::string_view path) const {
  std::set<std::string_view> roots;
  auto addRoot = [&](std::string_view name) {
    if (name.empty() || name[0] == '_' || spaceParentPath(name.substr(0, labelSplit(name))) != path) return;
    roots.insert(name.substr(0, labelSplit(name)));
  };
  for (const auto& [name, type] : fieldTypeMap) addRoot(name);
  for (auto name : physicalNames) addRoot(name);
  auto termTarget = [](FieldType& type) {
    auto storage = FieldType::storage(type.type());
    return type.indexed() && type.supports(FieldType::MATCH)
        && (storage == FieldType::Storage::TERMS || type.type() == FieldType::TEXT);
  };
  std::vector<std::string> names;
  for (auto root : roots) {
    ResolvedFieldHandle target;
    try {
      if (!getFieldTypePtr(root)) continue;
      target = resolveFor(root, OpClass::SEARCH);
    } catch (const RequestError&) {
      // The selected search representation can outgrow an existing template instance.
      continue;
    }
    auto relative = path.empty() ? root : root.substr(path.size() + 1);
    if (termTarget(*target.fieldType)) names.emplace_back(relative);
    if (target.owner) {
      for (const auto& [label, type] : target.owner->variants) {
        if (root.size() + 2 + label.size() <= MAX_FIELD_NAME_BYTES && termTarget(*type) && !type->hiddenOutput()) {
          names.push_back(std::string(relative) + "__" + label);
        }
      }
    }
  }
  std::sort(names.begin(), names.end());
  return names;
}

void Schema::toProto(luxir::api::SchemaDef* def, std::pmr::memory_resource& arena) const {
  // The authored source def IS the external representation; decode it into the
  // caller's arena.  fromProto already normalized order and materialized the
  // reserved fields, so this is deterministic and round-trippable as-is.
  if (sourceDef_.empty()) return;
  parseSchemaDef(sourceDef_, *def, arena);
}


std::shared_ptr<Schema> Schema::createDefaultSchema(bool newCollection) {
  // Authored-source build: sparse defs that lean on the per-type defaults, so
  // the persisted/echoed schema reads the way a person would have written it.
  // All strings are literals; the pair vectors + arena outlive the fromProto call.
  std::pmr::monotonic_buffer_resource arena;
  using Pair = std::pair<std::string_view, hpp_proto::indirect_view<api::FieldDef>>;
  std::vector<Pair> fields;
  std::vector<Pair> templates;

  auto add = [&](std::vector<Pair>& out, const char* name,
                 std::optional<FieldClass> fc = std::nullopt) -> luxir::api::FieldDef& {
    auto* def = api::build::allocMessage<api::FieldDef>(arena);
    def->type = fc;
    out.push_back({name, def});
    return *def;
  };
  auto setAnalyzer = [&](luxir::api::FieldDef& f, const char* tokenizer,
                         std::vector<std::string_view> filters = {}) {
    auto& a = f.analyzer.emplace();
    a.tokenizer.emplace().name = tokenizer;
    auto* fl = luxir::api::build::allocArray(a.filters, filters.size(), arena);
    for (size_t i = 0; i < filters.size(); i++) fl[i].name = filters[i];
  };

  // Concrete fields (id defaults to MATCH+column, _version_ is virtual retrieval).
  add(fields, "id", FieldClass::ID);
  add(fields, "_version_", FieldClass::INT);

  // Dynamic suffix templates.  Type defaults cover index/column/stored; only
  // deviations are spelled out.  Multi-valued variants use the trailing "s".
  add(templates, "_nested", FieldClass::NESTED);
  add(templates, "_s", FieldClass::STRING);
  add(templates, "_sc", FieldClass::STRING).index = IndexMode::NONE;
  add(templates, "_ss", FieldClass::STRING).multi = api::FieldDef::MultiMode::DEFAULT;
  {
    auto& f = add(templates, "_ssc", FieldClass::STRING);
    f.index = IndexMode::NONE;
    f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  add(templates, "_i", FieldClass::INT);
  add(templates, "_is", FieldClass::INT).multi = api::FieldDef::MultiMode::DEFAULT;
  add(templates, "_ip", FieldClass::IP);
  add(templates, "_ips", FieldClass::IP).multi = api::FieldDef::MultiMode::DEFAULT;
  // Booleans build the points index: their bitset leaves make the fastest
  // matches and filters of any index mode.
  add(templates, "_b", FieldClass::BOOLEAN).index = IndexMode::RANGE;
  {
    auto& f = add(templates, "_bs", FieldClass::BOOLEAN);
    f.index = IndexMode::RANGE;
    f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  add(templates, "_f", FieldClass::FLOAT);
  add(templates, "_fs", FieldClass::FLOAT).multi = api::FieldDef::MultiMode::DEFAULT;
  add(templates, "_d", FieldClass::DOUBLE);
  add(templates, "_ds", FieldClass::DOUBLE).multi = api::FieldDef::MultiMode::DEFAULT;
  // Dates build the points index: range filters are their common use, and
  // timestamps not in ingest order leave column zones nothing to prune.
  add(templates, "_dt", FieldClass::DATE).index = IndexMode::RANGE;
  {
    auto& f = add(templates, "_dts", FieldClass::DATE);
    f.index = IndexMode::RANGE;
    f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  // Local dates build it for the same reason as dates.
  add(templates, "_ld", FieldClass::LOCAL_DATE).index = IndexMode::RANGE;
  {
    auto& f = add(templates, "_lds", FieldClass::LOCAL_DATE);
    f.index = IndexMode::RANGE;
    f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  // Geo points also build the points index, since geo queries are their
  // only use.
  add(templates, "_p", FieldClass::GEO_POINT).index = IndexMode::RANGE;
  {
    auto& f = add(templates, "_ps", FieldClass::GEO_POINT);
    f.index = IndexMode::RANGE;
    f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  // Text suffixes, from raw to folded and stemmed. In the whitespace
  // family a trailing `l` means "plus lowercase"; the unicode family uses `n`
  // for NFKC_CF ("normalize": casefold + compatibility forms + canonical
  // equivalence + default-ignorable removal), because bare lowercase on
  // unicode-segmented text leaves equal-looking strings unequal (NFC vs NFD,
  // final sigma) and is a trap.
  //   _w   raw whitespace tokens (case- and accent-sensitive)
  //   _wl  whitespace + Unicode lowercase: touch nothing but case (for
  //        identifier-ish or pre-normalized content)
  //   _u   Unicode word segmentation, raw (case- and accent-sensitive)
  //   _un  Unicode word segmentation + NFKC_CF, accents PRESERVED (the opt-out
  //        for accent-sensitive languages: Swedish a-ring, Spanish n-tilde, ...)
  //   _t   the general default: _un + accent fold + English possessive removal
  //        and KStem. winter matches Winter's; ponies matches pony. Use _un
  //        to preserve accents and skip possessive removal and stemming.
  setAnalyzer(add(templates, "_w", FieldClass::TEXT), "whitespace");
  setAnalyzer(add(templates, "_wl", FieldClass::TEXT), "whitespace", {"lowercase"});
  setAnalyzer(add(templates, "_u", FieldClass::TEXT), "unicode_word");
  setAnalyzer(add(templates, "_un", FieldClass::TEXT), "unicode_word", {"nfkc_cf"});
  setAnalyzer(add(templates, "_t", FieldClass::TEXT), "unicode_word", {"nfkc_cf", "fold", "kstem"});

  // Names search as folded words and use the original whole value for facets/sort.
  auto& name = add(templates, "_name", FieldClass::TEXT);
  if (newCollection) name.endpos = true;
  setAnalyzer(name, "unicode_word", {"nfkc_cf", "fold"});
  auto* wholeName = api::build::allocMessage<api::FieldDef>(arena);
  wholeName->parent = "_s";
  auto* variants = api::build::allocArray(name.variants.emplace().entries, 1, arena);
  variants[0] = {"s", wholeName};
  name.defaults.emplace().value = "s";
  auto& names = add(templates, "_names");
  names.parent = "_name";
  names.multi = api::FieldDef::MultiMode::DEFAULT;

  // VECTOR suffixes: single-valued (_v) and multi-valued (_vs).  dims is left
  // unset on the template; concrete fields may pin it.
  add(templates, "_v", FieldClass::VECTOR);
  add(templates, "_vs", FieldClass::VECTOR).multi = api::FieldDef::MultiMode::DEFAULT;

  luxir::api::SchemaDef def;
  def.fields = luxir::api::map_view<std::string_view, hpp_proto::indirect_view<api::FieldDef>>(
    std::span<const Pair>(fields.data(), fields.size()));
  def.templates = luxir::api::map_view<std::string_view, hpp_proto::indirect_view<api::FieldDef>>(
    std::span<const Pair>(templates.data(), templates.size()));
  return fromProto(def);
}

} // namespace luxir
