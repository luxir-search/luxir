// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/schema/FieldType.h"

#include "luxir/api/luxir_types.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <glaze/glaze.hpp>

namespace luxir {

void FieldType::signatureProps(SignatureProps& out) const {
  out["type"] = "\"" + std::string(typeName(type_)) + "\"";
}

static void termSignatureProps(const FieldType& type, FieldType::SignatureProps& out) {
  switch (type.longTerms) {
    case TermPolicy::HASH128: out["long_terms"] = "\"hash128\""; break;
    case TermPolicy::TRUNCATE: out["long_terms"] = "\"truncate\""; break;
    case TermPolicy::REJECT: out["long_terms"] = "\"reject\""; break;
  }
}

void TextFieldType::signatureProps(SignatureProps& out) const {
  FieldType::signatureProps(out);
  termSignatureProps(*this, out);
  if (flags_ & INDEX_DOCS) {
    out["index_options"] = hasPositions(flags_) ? "\"positions\"" : hasFreqs(flags_) ? "\"freqs\"" : "\"docs\"";
    out["norms"] = hasNorms() ? "true" : "false";
  }
  out["offsets"] = offsets ? "true" : "false";
  if (endpos) out["endpos"] = "true";
  out["stored_phrases"] = storedPhrases ? "true" : "false";
  out["analyzer"] = analyzer_->canonical;
}

void ValueEndsFieldType::signatureProps(SignatureProps& out) const {
  IntFieldType::signatureProps(out);
  out["value_ends_source"] = "\"" + sourceLabel + "\"";
}

void StrFieldType::signatureProps(SignatureProps& out) const {
  FieldType::signatureProps(out);
  if (flags_ & INDEX_DOCS) termSignatureProps(*this, out);
  out["normalizer"] = "[]";
  if (normalizer) {
    glz::generic_sorted_u64 analyzer;
    if (glz::read_json(analyzer, normalizer->canonical) || glz::write_json(analyzer["filters"], out["normalizer"])) {
      throw std::runtime_error("Cannot serialize normalizer signature");
    }
  }
}

// A string field and a flattened one hold different terms, so the type
// differs; depth_limit and ignore_above are ingest-time options.
void FlattenedFieldType::signatureProps(SignatureProps& out) const {
  StrFieldType::signatureProps(out);
  out["type"] = "\"flattened\"";
}

void IdFieldType::signatureProps(SignatureProps& out) const {
  FieldType::signatureProps(out);
  termSignatureProps(*this, out);
}

void DateFieldType::signatureProps(SignatureProps& out) const {
  FieldType::signatureProps(out);
  out["unit"] = "\"" + std::string(dateUnitName(unit)) + "\"";
  if (local) out["type"] = "\"local_date\"";
}

void DecimalFieldType::signatureProps(SignatureProps& out) const {
  FieldType::signatureProps(out);
  out["scale"] = std::to_string(scale);
}

void VectorFieldType::signatureProps(SignatureProps& out) const {
  FieldType::signatureProps(out);
  out["dims"] = std::to_string(inputDims());
  if (truncateDims() > 0) out["truncate_dims"] = std::to_string(truncateDims());
  static constexpr const char* metrics[] = {"none", "l2", "ip", "cosine", "hamming"};
  out["metric"] = "\"" + std::string(metrics[metric()]) + "\"";
  out["normalize_on_write"] = normalizeOnWrite() ? "true" : "false";
  out["normalized"] = metric() == METRIC_COSINE && normalized() ? "true" : "false";
}

std::string_view FieldType::typeName(Type type) {
  static constexpr std::string_view names[] = {
    "none", "string", "text", "bin", "int", "float", "double", "id", "vector", "date", "geo_point", "boolean", "decimal", "ip", "nested", "interval", "sparse_vector"
  };
  return (unsigned)type < std::size(names) ? names[(unsigned)type] : "unknown";
}

uint32_t FieldType::capabilities() const {
  switch (storage(type_)) {
    case Storage::TERMS:
      return MATCH | ANY_OF | PREFIX | PATTERN | FUZZY | FREE_TEXT | TERM_FILTER
          | RANGE | SORT | FIELD_FACET | COLLAPSE | VALUE_EXPR;
    case Storage::TEXT:
      return MATCH | ANY_OF | PREFIX | PATTERN | FUZZY | FREE_TEXT | RANGE | FIELD_FACET;
    case Storage::INT64:
      return MATCH | ANY_OF | RANGE | SORT | FIELD_FACET | RANGE_FACET | COLLAPSE | VALUE_EXPR;
    default: return 0;
  }
}

void FieldType::requireCapability(uint32_t required, std::string_view operation,
                                   std::string_view fieldName) const {
  if (!supports(required)) {
    auto message = std::format("{} is not supported on {} field '{}'", operation, typeLabel(), fieldName);
    auto remedy = capabilityRemedy(required);
    if (!remedy.empty()) message.append("; ").append(remedy);
    throw RequestError(message);
  }
}

const char* FieldType::typeParametersError(Type type, uint32_t parameters) noexcept {
  switch (type) {
    case DECIMAL:
      return parameters <= DecimalFieldType::MAX_SCALE ? nullptr : "unknown decimal scale";
    case DATE:
      return parameters <= 1 ? nullptr : "unknown date unit";
    case NESTED:
      return "nested paths cannot be persisted as fields";
    case INTERVAL: {
      auto element = RangeFieldType::tryElementTypeFromParameters(parameters);
      return element == NONE ? "unknown range element kind"
          : typeParametersError(element, parameters >> RangeFieldType::ELEMENT_PARAMETERS_SHIFT);
    }
    case NONE: case STRING: case TEXT: case BIN: case INT: case FLOAT:
    case DOUBLE: case ID: case VECTOR: case GEO_POINT: case BOOLEAN: case IP: case SPARSE_VECTOR:
      return parameters == 0 ? nullptr : "unexpected parameters for persisted field type";
  }
  return "unknown persisted field type";
}

uint32_t FieldType::typeParameters(Type type, uint32_t parameters) {
  if (auto* reason = typeParametersError(type, parameters)) {
    throw std::runtime_error(std::format("{}: type '{}', parameters 0x{:x}", reason, typeName(type), parameters));
  }
  return parameters;
}

std::string FieldType::describeType(Type type, uint32_t parameters) {
  if (type == DATE) {
    return std::format("type 'date' unit '{}'", dateUnitName(DateFieldType::unitFromTypeParameters(parameters)));
  }
  typeParameters(type, parameters);
  if (type == DECIMAL) return std::format("type 'decimal' scale {}", parameters);
  if (type == INTERVAL) {
    static constexpr std::string_view names[] = {"long_range", "double_range", "date_range"};
    std::string description = std::format("type '{}'", names[parameters & RangeFieldType::ELEMENT_KIND_MASK]);
    uint32_t elementParameters = parameters >> RangeFieldType::ELEMENT_PARAMETERS_SHIFT;
    if (elementParameters != 0) {
      description += " with element " + describeType(RangeFieldType::elementTypeFromParameters(parameters), elementParameters);
    }
    return description;
  }
  return std::format("type '{}'", typeName(type));
}

uint32_t DateFieldType::typeParametersForUnit(DateUnit unit) {
  switch (unit) {
    case DateUnit::MILLIS: return 0;
    case DateUnit::NANOS: return 1;
  }
  throw std::invalid_argument("Unknown date unit");
}

DateUnit DateFieldType::unitFromTypeParameters(uint32_t parameters) {
  FieldType::typeParameters(FieldType::DATE, parameters);
  return parameters & 1u ? DateUnit::NANOS : DateUnit::MILLIS;
}

void StrFieldType::normalize(std::string& value) const {
  if (normalizer) normalizer->createChain()->normalizeTerm(value);
}

TextFieldType::TextFieldType(std::string_view name, int flags, std::string_view tokenizer,
                             std::vector<std::string> filters)
    : FieldType(name, FieldType::TEXT, flags, true) {
  api::AnalyzerDef def;
  def.tokenizer.emplace().name = tokenizer;
  std::vector<api::AnalyzerComponent> components(filters.size());
  for (size_t i = 0; i < filters.size(); i++) components[i].name = filters[i];
  def.filters = std::span<const api::AnalyzerComponent>(components);
  analyzer_ = Analyzer::compile(def);  // copies what it keeps; the views die here
}

std::string VectorFieldType::inputError(std::span<const float> vec) const {
  size_t n = vec.size();
  if (inputDims_ != 0 && n != (size_t)inputDims_ && (truncateDims_ == 0 || n != (size_t)truncateDims_)) {
    return truncateDims_ == 0
        ? std::format("expected dims={}, got {}", inputDims_, n)
        : std::format("expected dims={} or truncate_dims={}, got {}", inputDims_, truncateDims_, n);
  }
  // Every element, including a tail truncation drops, must be finite and at
  // most MAX_ELEMENT_MAGNITUDE in magnitude. Without the sign bit, float bits
  // order like magnitudes, with infinity and NaN above every finite value, so
  // one branch-free max checks both; only a failure goes back for the first
  // bad index.
  constexpr uint32_t limitBits = std::bit_cast<uint32_t>(MAX_ELEMENT_MAGNITUDE);
  uint32_t maxBits = 0;
  for (float x : vec) maxBits = std::max(maxBits, std::bit_cast<uint32_t>(x) & 0x7fffffffu);
  if (maxBits > limitBits) [[unlikely]] {
    for (size_t i = 0; i < n; i++) {
      if (!std::isfinite(vec[i])) return std::format("element {} is not a finite float32", i);
      if (std::fabs(vec[i]) > MAX_ELEMENT_MAGNITUDE) {
        return std::format("element {} ({}) exceeds the magnitude limit 2^{}", i, vec[i],
                           std::ilogb(MAX_ELEMENT_MAGNITUDE));
      }
    }
  }
  return {};
}

}  // namespace luxir
