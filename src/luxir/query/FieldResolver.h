// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <memory>
#include <map>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_node_map.hpp>
#include "luxir/schema/Schema.h"
#include "luxir/util/StrRef.h"

namespace luxir {

class IndexReader;

// Which fields the field: syntax of the string dialects can reach.
//
// Indexed term fields.  FREE_TEXT controls bare expansion; fields without it
// take only exact-match literals, like numerics.
inline bool termQueryable(FieldType& type) {
  auto storage = FieldType::storage(type.type());
  return type.supports(FieldType::MATCH) && type.indexed()
      && (storage == FieldType::Storage::TERMS || storage == FieldType::Storage::TEXT);
}

// Column-numeric fields and range fields take exact-match field: syntax
// (field:value or a quoted value). Wildcard/fuzzy syntax has no endpoint
// meaning. Requires column storage: the match scan reads the column, so a
// field without it is not targetable.
inline bool columnMatchQueryable(FieldType& type) {
  return type.supports(FieldType::MATCH) && type.hasColumn()
      && (FieldType::isNumericColumn(type.type()) || type.supports(FieldType::RANGE_RELATION));
}

// Parse-local handles bridge schema-aware syntax and query lowering without
// changing request spellings. Neither names nor mutable chains enter Schema.
// A request resolves the same few names clause after clause, so a hit must
// not allocate: the memos find by string_view, and the node map keeps the
// returned handles at stable addresses while later clauses add entries.
class FieldResolver {
  friend class ParseView;
  using Handles = boost::unordered_node_map<std::string, ResolvedFieldHandle,
                                            PackedTermHash, PackedTermEqual>;
  Schema& schema;
  IndexReader* reader;
  void requireProjection(std::string_view name);
  std::vector<std::string>* explanations;
  using Memos = std::array<Handles, (size_t)OpClass::PRIMARY + 1>;
  Memos fields;  // one memo per OpClass
  std::map<std::string, Memos, std::less<>> scopedFields;
  Memos* current = nullptr;
  std::string_view viewPath;
  boost::unordered_flat_map<FieldType*, std::unique_ptr<TokenChain>> chains;
  boost::unordered_flat_map<const Analyzer*, std::unique_ptr<TokenChain>> analyzerChains;

  // Names the view in errors raised below the root.
  std::string where() const {
    return viewPath.empty() ? std::string() : " in view '" + std::string(viewPath) + "'";
  }

  void setPath(std::string_view path) {
    if (path.empty()) {
      current = nullptr;
      viewPath = {};
    } else {
      auto entry = scopedFields.find(path);
      if (entry == scopedFields.end()) entry = scopedFields.try_emplace(std::string(path)).first;
      current = &entry->second;
      viewPath = entry->first;
    }
  }

public:
  explicit FieldResolver(Schema& schema, std::vector<std::string>* explanations = nullptr,
                         std::string_view path = {}, IndexReader* reader = nullptr)
      : schema(schema), reader(reader), explanations(explanations) { setPath(path); }

  std::string_view path() const { return viewPath; }

  const ResolvedFieldHandle& resolvePath(std::string_view name) {
    const auto& target = resolve(name, OpClass::PRIMARY);
    if (target.fieldType->type() != FieldType::NESTED) {
      throw RequestError("Field '" + std::string(name) + "' is not a nested path" + where());
    }
    return target;
  }

  const ResolvedFieldHandle& resolve(std::string_view name, OpClass op,
                                     std::string_view context = {}) {
    auto& memo = (current ? *current : fields)[(size_t)op];
    auto found = memo.find(name);
    if (found == memo.end()) {
      ResolvedFieldHandle target;
      // Birth versions are virtual metadata of every view.
      if (!current || (name == "_version_" && op == OpClass::RETRIEVE)) {
        target = schema.resolveFor(name, op);
      } else {
        try {
          target = schema.resolveFor(Schema::qualify(viewPath, name), op);
        } catch (const RequestError& e) {
          throw RequestError("Field '" + std::string(name) + "'" + where() + ": " + e.what(), e.code);
        }
      }
      if (reader && target.path == viewPath && target.fieldType->isDerived()
          && dynamic_cast<ValueEndsFieldType*>(target.fieldType)) {
        requireProjection(target.physicalName);
      }
      found = memo.emplace(std::string(name), std::move(target)).first;
    }
    const auto& target = found->second;
    if (explanations && !context.empty() && name != target.physicalName) {
      auto note = std::format("{}: {} -> {}", context, name, target.physicalName);
      if (!std::ranges::contains(*explanations, note)) explanations->push_back(std::move(note));
    }
    return target;
  }

  const ResolvedFieldHandle& resolveLocal(std::string_view name, OpClass op,
                                          std::string_view context = {}) {
    const auto& target = resolve(name, op, context);
    if (target.path != viewPath && target.physicalName != "_version_") {
      throw RequestError("Field '" + std::string(name) + "'" + where()
          + " belongs to nested path '" + target.path
          + "'; the operation must run in that view through Domain 'to'");
    }
    return target;
  }

  void requireLocalPattern(std::string_view pattern) {
    auto dot = pattern.rfind('.');
    if (dot == std::string_view::npos) return;
    auto prefix = pattern.substr(0, dot);
    if (prefix.find_first_of("*?") != std::string_view::npos) {
      throw RequestError("Wildcard nested paths are not supported: " + std::string(pattern));
    }
    const auto& path = resolvePath(prefix);
    throw RequestError("Field pattern '" + std::string(pattern) + "'" + where()
        + " names nested path '" + path.physicalName
        + "'; the operation must run in that view through Domain 'to'");
  }

  bool explains() const { return explanations != nullptr; }

  // Adds a line to ?explain=resolved (a no-op outside explain), e.g. what a
  // plugin query resolved its parameters to. Repeats are dropped.
  void note(std::string text) {
    if (explanations && !std::ranges::contains(*explanations, text)) explanations->push_back(std::move(text));
  }

  TokenChain* chain(const ResolvedFieldHandle& target) {
    auto* type = target.fieldType;
    auto [entry, added] = chains.try_emplace(type);
    if (added) {
      if (type->type() == FieldType::TEXT) {
        entry->second = ((TextFieldType*)type)->createAnalyzer(target.physicalName);
      } else if (type->type() == FieldType::STRING) {
        auto& normalizer = ((StrFieldType*)type)->normalizer;
        if (normalizer) entry->second = normalizer->createChain();
      }
    }
    return entry->second.get();
  }

  TokenChain& analyzerChain(const Analyzer& analyzer) {
    auto found = analyzerChains.find(&analyzer);
    if (found == analyzerChains.end()) {
      found = analyzerChains.emplace(&analyzer, analyzer.createChain()).first;
    }
    return *found->second;
  }

  // What analyzes text for a text field: the analyzer that the request names, or
  // its own.
  TokenChain& textChain(const ResolvedFieldHandle& target, const Analyzer* named) {
    return named ? analyzerChain(*named) : *chain(target);
  }
};

struct ResolvedWeightedField {
  std::string_view name;  // the spelling that led to the target first
  const ResolvedFieldHandle* target;
  float weight = 1.0f;
  bool prefix = true;
  const api::FieldProximity* proximity = nullptr;
  const api::Typos* typos = nullptr;
  std::optional<bool> spacing = {};
  std::optional<api::PrefixLengthWeight> prefixLengthWeight = {};
  std::optional<bool> synonyms = {};

  FieldType& type() const { return *target->fieldType; }

  bool valueWord() const { return type().type() == FieldType::STRING || type().type() == FieldType::ID; }
  bool synonymValue() const { return valueWord() && synonyms.value_or(true); }

  std::optional<float> fixedPrefixLengthWeight() const {
    if (prefixLengthWeight) {
      if (const auto* weight = std::get_if<double>(&prefixLengthWeight->kind)) return (float)*weight;
    }
    return std::nullopt;
  }
};

// Fields in groups that one analysis of a text can serve.
struct FieldGroups {
  std::vector<int32_t> group;  // of each field
  std::vector<size_t> first;   // the first field of each group, in the order of the fields
};

// alike(a, b) tells whether two field types belong into one group.
template <typename Alike>
FieldGroups groupFields(std::span<const ResolvedWeightedField> fields, Alike&& alike, bool splitByPrefix = false) {
  FieldGroups out;
  out.group.reserve(fields.size());
  for (size_t i = 0; i < fields.size(); i++) {
    auto found = std::ranges::find_if(out.first, [&](size_t j) {
      return (!splitByPrefix || fields[j].prefix == fields[i].prefix) && alike(fields[j].type(), fields[i].type());
    });
    out.group.push_back((int32_t)(found - out.first.begin()));
    if (found == out.first.end()) out.first.push_back(i);
  }
  return out;
}

// The weighted fields of `query`, one per physical target. One named twice
// keeps its first place and its largest weight. resolve(name, add) calls
// add(spelling, target) for each target of one entry; add returns how many
// distinct targets there are so far.
template <typename Field, typename Resolve>
std::vector<ResolvedWeightedField> resolveWeightedFields(
    std::span<const Field> requested, std::string_view query, Resolve&& resolve) {
  for (const auto& field : requested) {
    if (field.field.empty()) throw std::runtime_error(std::format("{}: empty field name", query));
    float weight = field.weight.value_or(1.0f);
    if (!std::isfinite(weight) || weight <= 0.0f) {
      throw std::runtime_error(std::format(
          "{}: weight of field '{}' must be finite and > 0 (got {})", query, field.field, weight));
    }
  }
  std::vector<ResolvedWeightedField> resolved;
  boost::unordered_flat_map<std::string_view, size_t, PackedTermHash, PackedTermEqual> seen;
  for (const auto& field : requested) {
    float weight = field.weight.value_or(1.0f);
    bool prefix = true;
    std::optional<api::PrefixLengthWeight> prefixLengthWeight;
    if constexpr (std::is_same_v<Field, api::InstantField>) {
      if (const auto& settings = field.prefix) {
        if (settings->typos) {
          throw RequestError("Set 'prefix.typos' on instant_query. A field's 'prefix' takes true, false, or 'length_weight'.");
        }
        prefix = !settings->off;
        prefixLengthWeight = settings->length_weight;
        if (prefixLengthWeight) {
          const auto& kind = prefixLengthWeight->kind;
          const auto* weight = std::get_if<double>(&kind);
          const auto* adaptive = std::get_if<bool>(&kind);
          if (weight ? !(*weight >= 0.0 && *weight <= 1.0) : !(adaptive && *adaptive)) {
            throw RequestError(std::format("{} field '{}' prefix.length_weight requires a finite number from 0 to 1 or 'adaptive'",
                                           query, field.field));
          }
        }
      }
    }
    resolve(field.field, [&](std::string_view name, const ResolvedFieldHandle& target) {
      auto [entry, inserted] = seen.try_emplace(target.physicalName, resolved.size());
      if (inserted) {
        resolved.push_back({name, &target, weight, prefix});
      } else {
        auto& first = resolved[entry->second];
        first.weight = std::max(first.weight, weight);
        if constexpr (std::is_same_v<Field, api::InstantField>) first.prefix &= prefix;
      }
      if (prefixLengthWeight) {
        auto& first = resolved[entry->second];
        if (first.prefixLengthWeight && first.prefixLengthWeight->kind != prefixLengthWeight->kind) {
          throw RequestError(std::format("{}: conflicting 'prefix.length_weight' settings for field '{}'",
                                         query, target.physicalName));
        }
        first.prefixLengthWeight = prefixLengthWeight;
      }
      if constexpr (requires { field.proximity; }) {
        if (field.proximity) {
          auto& first = resolved[entry->second];
          if (first.proximity && *first.proximity != *field.proximity) {
            throw RequestError(std::format("{}: conflicting 'proximity' settings for field '{}'",
                                           query, target.physicalName));
          }
          first.proximity = &*field.proximity;
        }
      }
      if constexpr (requires { field.typos; }) {
        if (field.typos) {
          auto& first = resolved[entry->second];
          if (first.typos && (first.typos->off != field.typos->off
              || first.typos->no_edits.has_value() != field.typos->no_edits.has_value()
              || (field.typos->no_edits && !std::ranges::is_permutation(first.typos->no_edits->v, field.typos->no_edits->v))
              || first.typos->lengths.has_value() != field.typos->lengths.has_value()
              || (field.typos->lengths && !std::ranges::equal(first.typos->lengths->v, field.typos->lengths->v))
              || first.typos->no_edit_words.has_value() != field.typos->no_edit_words.has_value()
              || (field.typos->no_edit_words &&
                  !std::ranges::is_permutation(first.typos->no_edit_words->v, field.typos->no_edit_words->v)))) {
            throw RequestError(std::format("{}: conflicting 'typos' settings for field '{}'",
                                           query, target.physicalName));
          }
          first.typos = &*field.typos;
        }
      }
      if constexpr (requires { field.spacing; }) {
        if (field.spacing) {
          auto& first = resolved[entry->second];
          if (first.spacing && first.spacing != field.spacing) {
            throw RequestError(std::format("{}: use one 'spacing' setting for field '{}'", query, target.physicalName));
          }
          first.spacing = field.spacing;
        }
      }
      if constexpr (requires { field.synonyms; }) {
        if (field.synonyms) {
          auto& first = resolved[entry->second];
          if (first.synonyms && first.synonyms != field.synonyms) {
            throw RequestError(std::format("{}: use one 'synonyms' setting for field '{}'", query, target.physicalName));
          }
          first.synonyms = field.synonyms;
        }
      }
      return resolved.size();
    });
  }
  return resolved;
}

} // namespace luxir
