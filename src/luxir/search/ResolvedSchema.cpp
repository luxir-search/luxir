// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/ReaderManager.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/schema/GeneratedFieldName.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include <glaze/glaze.hpp>
#include <array>
#include <format>

namespace luxir {
namespace {

using Json = glz::generic_sorted_u64;

int32_t liveFieldDocuments(IndexReader::Segment& segment, int32_t ordinal, const FieldRecordHeader& field, int32_t live) {
  if (field.docsWithField == segment.maxDoc()) return live;
  if (live == segment.maxDoc()) return field.docsWithField;
  auto& postings = segment.postingsReader();
  DocsReader docs(postings, *postings.fieldInfo(ordinal));
  return docs.bitset()->intersectionCardinality(segment.liveDocSet()->bits());
}

Json analysisCoverage(IndexReader& reader, std::string_view name, const TextFieldType& type) {
  enum Comparison { SAME, OTHER, UNKNOWN };
  struct Counts {
    uint64_t segments = 0;
    uint64_t documents = 0;
  };
  constexpr std::string_view names[] = {"same", "other", "unknown"};
  std::array<Counts, std::size(names)> counts;
  const auto current = type.analysisFingerprint();
  for (auto& segment : reader.segments()) {
    if (!segment.hasSpace()) continue;
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    auto& postings = segment.postingsReader();
    int32_t ordinal = postings.findOrdinal(name);
    if (ordinal < 0) continue;
    auto field = postings.fieldHeader(ordinal);
    int32_t live = segment.numLive();
    if (!live) continue;
    int32_t documents = liveFieldDocuments(segment, ordinal, field, live);
    if (!documents) continue;
    auto fingerprint = field.analysisFingerprint;
    auto comparison = !current || !fingerprint ? UNKNOWN : current == fingerprint ? SAME : OTHER;
    counts[comparison].segments++;
    counts[comparison].documents += documents;
  }
  Json result;
  std::string_view status = "empty";
  for (size_t i = 0; i < counts.size(); ++i) {
    auto name = names[i];
    result[name]["segments"] = counts[i].segments;
    result[name]["documents"] = counts[i].documents;
    if (counts[i].segments) status = status == "empty" ? name : "mixed";
  }
  result["status"] = status;
  return result;
}

} // namespace

std::string ReaderManager::resolvedSchema() {
  auto reader = getReader();
  auto schema = reader->schema();
  std::optional<api::SchemaVersion> oldest;
  for (const auto& seg : reader->segments()) {
    if (seg.segInfo.live_docs <= 0) continue;
    oldest = oldest ? std::min(*oldest, seg.segInfo.schema) : seg.segInfo.schema;
  }
  auto fields = schema->signatures();
  Json result;
  result["generation"] = schema->gen_;
  if (!schema->synonymSets.empty() || !schema->searchSettings.empty()) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef authored;
    schema->toProto(&authored, arena);
    api::SchemaDef view;
    view.synonyms = authored.synonyms;
    view.search_settings = authored.search_settings;
    std::string json;
    Json sets;
    if (!api::write_json(view, json) || glz::read_json(sets, json)) {
      throw std::runtime_error("Cannot render synonym sets and search settings");
    }
    if (!view.synonyms.empty()) result["synonyms"] = std::move(sets["synonyms"]);
    if (!view.search_settings.empty()) result["search_settings"] = std::move(sets["search_settings"]);
  }
  result["fields"] = Json::object_t{};
  for (const auto& [name, signature] : fields) {
    auto& logical = result["fields"][signature.logicalName];
    auto* structural = schema->physical(name);
    if (structural->type() == FieldType::NESTED) {
      logical["type"] = "nested";
      logical["reverse_map"] = ((const NestedFieldType*)structural)->reverseMap;
      logical["introduced_generation"] = schema->introduction(name);
      continue;
    }
    for (auto [name, op] : {std::pair{"search", OpClass::SEARCH}, {"value", OpClass::VALUE}}) {
      try {
        logical["bindings"][name] = schema->resolveFor(signature.logicalName, op).physicalName;
      } catch (const RequestError& e) {
        if (e.code != "retrieval_only") throw;
        logical["bindings"][name] = nullptr;
      }
    }
    // A sort binding is shown only where it differs from the value binding.
    try {
      auto sort = schema->resolveFor(signature.logicalName, OpClass::SORT).physicalName;
      if (!logical["bindings"]["value"].is_string() || logical["bindings"]["value"].get_string() != sort) {
        logical["bindings"]["sort"] = sort;
      }
    } catch (const RequestError& e) {
      if (e.code != "retrieval_only") throw;
    }
    auto& rep = logical["representations"][signature.label];
    rep["name"] = name;
    for (const auto& [property, value] : signature.properties) {
      if (property == "posting_flags") continue;
      if (glz::read_json(rep[property], value)) throw std::runtime_error("Invalid signature JSON");
    }
    auto* type = schema->physical(name);
    rep["stored"] = type->isStored();
    if (type->isStored()) rep["stored_resource"] = type->storedResource_;
    // Query-time scoring options, kept out of the signature for the same
    // reason as the ingest-time options below. Written as the shortest decimal
    // of the float, so 1.2 does not read back as 1.2000000476837158.
    auto number = [](float value) { return std::stod(std::format("{}", value)); };
    if (type->type() == FieldType::TEXT || type->type() == FieldType::STRING || type->type() == FieldType::ID) {
      rep["k1"] = number(type->bm25.k1);
    }
    if (type->type() == FieldType::TEXT) rep["b"] = number(type->bm25.b);
    // Ingest-time options: kept out of the signature, since changing them does
    // not change what existing segments hold.
    if (auto* geo = dynamic_cast<const GeoPointFieldType*>(type)) {
      rep["ignore_malformed"] = geo->ignoreMalformed;
      rep["ignore_z_value"] = geo->ignoreZValue;
    }
    if (auto* flat = flattenedType(type)) {
      rep["depth_limit"] = flat->depthLimit;
      rep["ignore_above"] = flat->ignoreAbove;
    }
    // _version_ is an int the engine writes itself, so the option does not apply.
    if (name != "_version_" && (type->type() == FieldType::INT || type->type() == FieldType::FLOAT
        || type->type() == FieldType::DOUBLE || type->type() == FieldType::DECIMAL)) {
      rep["coerce"] = type->emptyStringIsMissing;
    }
    // The analyzer property is always the expanded definition; a named analyzer
    // additionally reports the name it came from.
    if (auto* text = dynamic_cast<const TextFieldType*>(type)) {
      if (!text->analyzer_->presetName.empty()) rep["analyzer_preset"] = text->analyzer_->presetName;
      // The words of a generated field come from its parent, which reports their analysis.
      if (text->indexed() && !isGeneratedLabel(signature.label)) {
        auto path = spaceParentPath(name);
        rep["analysis_coverage"] = analysisCoverage(*(path.empty() ? reader : reader->view(path)), name, *text);
      }
    }
    if (auto* vector = dynamic_cast<const VectorFieldType*>(type)) {
      const auto& config = vector->ann();
      auto& ann = rep["ann"];
      ann["codec"] = config.codec == VectorAnnConfig::PQ ? "pq" : "rabitq";
      ann["nlist"] = config.nlist;
      if (config.codec == VectorAnnConfig::PQ) {
        ann["pq"]["m"] = config.pqM;
        ann["pq"]["bits"] = config.pqBits;
      } else {
        ann["rabitq"]["bits"] = config.rabitqBits;
        ann["rabitq"]["query_bits"] = config.rabitqQueryBits;
      }
    }
    if (!signature.properties.contains("analyzer")) rep["analyzer"] = nullptr;
    if (!signature.properties.contains("normalizer")) rep["normalizer"] = nullptr;
    auto introduced = schema->introductionVersion(name);
    rep["introduced_generation"] = introduced.generation();
    // Include segments that LACK this physical name. Looking only at segments
    // containing it would hide exactly the coverage gap this view describes.
    if (oldest) rep["oldest_generation"] = oldest->generation();
    else rep["oldest_generation"] = nullptr;
    rep["coverage_complete"] = !oldest || *oldest >= introduced;
  }
  std::string json;
  if (glz::write_json(result, json)) throw std::runtime_error("Cannot serialize resolved schema");
  return json;
}

} // namespace luxir
