// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/QueryBuilder.h"
#include "luxir/schema/GeneratedFieldName.h"

namespace luxir {

QueryBuilder::MarkedPhraseInput QueryBuilder::analyzeMarkedPhrase(const ResolvedFieldHandle& target,
    std::span<const std::string_view> values, std::span<const int32_t> valuePositions,
    int32_t slop, PhraseInput input) {
  if (slop < 0) throw RequestError("Phrase query slop must be nonnegative");
  validatePositions(valuePositions, values.size(), input == PhraseInput::TERMS ? "terms" : "words");
  bool text = input == PhraseInput::TEXT || input == PhraseInput::PREFIX;
  bool start = text ? values.front().starts_with(VALUE_START) : values.front() == "\x02";
  bool end = text ? values.back().ends_with(VALUE_END) : values.back() == "\x03";
  size_t first = !text && start ? 1 : 0;
  size_t past = values.size() - (!text && end ? 1 : 0);
  auto valueAt = [&](size_t i) {
    auto value = values[i];
    if (text) {
      if (start) value.remove_prefix(1);
      if (end) value.remove_suffix(1);
    }
    return value;
  };

  for (size_t i = first; i < past; ++i) {
    if (hasValueMarks(valueAt(i))) {
      throw RequestError("Value start and end marks must appear once at the corresponding outer edge of a phrase");
    }
  }
  if (!start && !end) throw RequestError("Value marks must appear at the outer edges of a phrase");

  int64_t left = start && !valuePositions.empty() ? valuePositions.front() : 0;
  int64_t right = end && !valuePositions.empty() ? valuePositions.back() : 0;
  bool marksOnly = text ? valueAt(0).empty() : first == past;
  if (marksOnly && (slop != 0 || (start && end && left != right))) {
    throw RequestError("A marks-only phrase requires zero slop and coincident boundary positions");
  }

  if (target.fieldType->type() != FieldType::TEXT) {
    throw RequestError("Value marks require a positional TEXT field with endpos enabled", "value_ends_disabled");
  }
  auto& type = textFieldType(target);
  if (!type.hasPositions() || !type.endpos || type.isPluginOutput()) {
    throw RequestError(std::format("Field '{}': value marks require positional TEXT with endpos enabled",
                                   target.physicalName), "value_ends_disabled");
  }

  std::vector<std::string_view> terms;
  std::vector<int64_t> positions;
  if (!marksOnly) {
    auto coords = valuePositions.empty() ? valuePositions : valuePositions.subspan(first, past - first);
    if (input == PhraseInput::TERMS) {
      for (size_t i = first; i < past; ++i) {
        terms.push_back(poolCopy(fitTerm(target, values[i])));
        positions.push_back(coords.empty() ? (int64_t)(i - first) : valuePositions[i]);
      }
      if (coords.empty()) right = (int64_t)terms.size();
    } else {
      auto innerText = valueAt(first);
      auto words = text ? std::span<const std::string_view>(&innerText, 1) : values.subspan(first, past - first);
      auto span = input == PhraseInput::PREFIX
          ? analyzePhraseWords<false>(target, words, coords, terms, positions)
          : analyzePhraseWords(target, words, coords, terms, positions);
      if (coords.empty()) right = span;
      else right += span;
    }
  }
  if (!marksOnly && terms.empty()) return {};
  if (!positions.empty() && ((start && positions.front() < left) ||
                             (end && right <= positions.back()))) {
    throw RequestError("Phrase positions must place the start at or before the first word and the end after the last word");
  }

  int64_t base = start ? left : positions.empty() ? right : positions.front();
  auto coordinate = [&](int64_t position) {
    int64_t offset = position - base;
    if (offset < 0 || offset > INT32_MAX) {
      throw RequestError("Phrase boundary coordinates must be in [0, INT_MAX]");
    }
    return (int32_t)offset;
  };
  for (auto& position : positions) position = coordinate(position);
  PhraseAnchors anchors{start ? coordinate(left) : -1, end ? coordinate(right) : -1};
  fields.note(std::format("marked phrase on '{}' with {} and slop {}", target.physicalName,
      anchors.whole() ? "both boundaries" : anchors.hasStart() ? "the value start" : "the value end", slop));
  return {std::move(terms), std::move(positions), anchors, poolCopy(valueEndsName(target.physicalName)), marksOnly};
}

Query* QueryBuilder::createMarkedPhrase(const ResolvedFieldHandle& target,
    std::span<const std::string_view> values, std::span<const int32_t> valuePositions,
    int32_t slop, PhraseInput input, float boost) {
  auto marked = analyzeMarkedPhrase(target, values, valuePositions, slop, input);
  if (reader) reader->requireValueEnds(target.physicalName);
  if (!marked.anchors.any()) return matchNoDocs();
  return buildPhrase(target, marked.terms, marked.positions, slop, boost, marked.anchors, marked.endColumn);
}

Query* QueryBuilder::buildPhrasePrefix(const ResolvedFieldHandle& target, std::span<const std::string_view> tokens,
    std::span<const int64_t> tokenPositions, int32_t slop, int32_t maxExpansions,
    PhraseAnchors anchors, std::string_view endColumn, Query* limitFallback, std::optional<float> prefixLengthWeight) {
  if (tokens.empty()) return matchNoDocs();
  auto prefix = tokens.back();
  if (maxExpansions > PhrasePrefixQuery::DEFAULT_MAX_EXPANSIONS) {
    checkLiteralPrefix("match_phrase_prefix", target.physicalName, prefix, prefix.size());
  }
  auto terms = pool.make_span<std::string_view>(tokens.size() - 1);
  auto positions = pool.make_span<int32_t>(tokens.size());
  int64_t base = anchors.any() ? 0 : tokenPositions.front();
  for (size_t i = 0; i < tokens.size(); ++i) {
    int64_t normalized = tokenPositions[i] - base;
    if (normalized < 0 || normalized > INT32_MAX) {
      throw RequestError("match_phrase_prefix normalized positions must be in [0, INT_MAX]");
    }
    positions[i] = (int32_t)normalized;
    if (i < terms.size()) terms[i] = fitTerm(target, tokens[i]);
  }
  if (anchors.any() && reader) reader->requireValueEnds(target.physicalName);
  // Fitting the prefix could hash it into bytes absent from those terms.
  return pool.make<PhrasePrefixQuery>(poolCopy(target.physicalName), terms, positions,
      prefix, slop, maxExpansions, anchors, endColumn, limitFallback, prefixLengthWeight);
}

Query* QueryBuilder::createOpenPhrasePrefix(std::string_view field, std::string_view text,
                                           std::optional<float> prefixLengthWeight) {
  const auto& target = fields.resolveLocal(field, OpClass::SEARCH, opName);
  auto values = std::span<const std::string_view>(&text, 1);
  std::vector<std::string_view> tokens;
  std::vector<int64_t> positions;
  bool endsInWord = false;
  analyzePhraseWords<false>(target, values, {}, tokens, positions, &endsInWord);
  auto* exact = createPhraseQuery(target, values);
  if (!endsInWord) return exact;
  return buildPhrasePrefix(target, tokens, positions, 0, 0, {}, {}, exact,
                           tokens.size() == 1 ? prefixLengthWeight : std::nullopt);
}

} // namespace luxir
