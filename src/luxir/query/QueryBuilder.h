// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <charconv>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <variant>
#include <vector>

#include <boost/unordered/unordered_flat_set.hpp>

#include "luxir/analysis/Analyzer.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/DisMaxQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ExistsQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/MatchNoDocsQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PhrasePrefixQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/Query.h"
#include "luxir/query/RangeFieldQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/TermPattern.h"
#include "luxir/query/TermRangeQuery.h"
#include "luxir/query/ValueSequence.h"
#include "luxir/query/FieldResolver.h"
#include "luxir/query/ParseView.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/schema/RangeBounds.h"
#include "luxir/schema/FieldPattern.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/Clock.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/StrRef.h"
#include "luxir/util/automaton/WildcardCompiler.h"
#include "luxir/util/automaton/CaseAlternates.h"
#include "luxir/util/automaton/RegExpParser.h"

namespace luxir {

// Pool-backed, sorted, unique field-native values. Canonicalization is kept
// separate from query shape selection so facet pins and their derived filter
// can consume the same bytes instead of independently reproducing the rules.
class CanonicalValueSet {
  friend class QueryBuilder;

  using Terms = std::span<const std::string_view>;
  using Numerics = std::span<const int64_t>;
  ResolvedFieldHandle target{};
  std::variant<std::monostate, Terms, Numerics> values;
  std::variant<std::monostate, Terms, Numerics> inputOrder;

  explicit CanonicalValueSet(const ResolvedFieldHandle& target) : target(target) {}
  CanonicalValueSet(const ResolvedFieldHandle& target, Terms terms)
      : target(target), values(terms) {}
  CanonicalValueSet(const ResolvedFieldHandle& target, Numerics numerics)
      : target(target), values(numerics) {}
  CanonicalValueSet(const ResolvedFieldHandle& target, Terms terms, Terms inputOrder)
      : target(target), values(terms), inputOrder(inputOrder) {}
  CanonicalValueSet(const ResolvedFieldHandle& target, Numerics numerics,
                    Numerics inputOrder)
      : target(target), values(numerics), inputOrder(inputOrder) {}

public:
  CanonicalValueSet() = default;

  bool empty() const {
    return std::visit([](const auto& viewed) -> bool {
      using Viewed = std::decay_t<decltype(viewed)>;
      if constexpr (std::is_same_v<Viewed, std::monostate>) return true;
      else return viewed.empty();
    }, values);
  }

  size_t size() const {
    return std::visit([](const auto& viewed) -> size_t {
      using Viewed = std::decay_t<decltype(viewed)>;
      if constexpr (std::is_same_v<Viewed, std::monostate>) return 0;
      else return viewed.size();
    }, values);
  }

  bool termBacked() const { return std::holds_alternative<Terms>(values); }
  bool numeric() const { return std::holds_alternative<Numerics>(values); }

  Terms terms() const { return std::get<Terms>(values); }
  Numerics numerics() const { return std::get<Numerics>(values); }
  Terms termsInInputOrder() const {
    if (auto* ordered = std::get_if<Terms>(&inputOrder)) return *ordered;
    return terms();
  }
  Numerics numericsInInputOrder() const {
    if (auto* ordered = std::get_if<Numerics>(&inputOrder)) return *ordered;
    return numerics();
  }

  CanonicalValueSet element(size_t index) const {
    if (termBacked()) {
      return CanonicalValueSet(target, terms().subspan(index, 1));
    }
    return CanonicalValueSet(target, numerics().subspan(index, 1));
  }
};

// Builds Query objects from primitives. Independent of JSON / Protobuf so both
// can use it.
// This is the single place where query-time text analysis is applied.
//
// Query nodes and any analyzed term bytes are allocated in the pool, which
// (with the caller's source bytes for pass-through terms) must outlive the
// returned query tree.
class QueryBuilder {
  MemPool& pool;
  Schema& schema;
  IndexReader* reader;
  FieldResolver localFields;
  FieldResolver& fields;
  CoerceContext coerceContext;
  std::string_view opName;
  std::vector<api::Warning>* warnings;
  int32_t minLiteralPrefix;
  // Analyzer override for TEXT match/phrase input (null = the field's).
  const Analyzer* analyzer = nullptr;

  // Per-codepoint approximation of field folding for automaton literals.
  // Combining-sequence patterns may not compose exactly like whole terms.
  class FieldCodepointFolder final : public automaton::CodepointFolder {
    TokenChain* chain;

    static void appendUtf8(std::string& out, int32_t codepoint) {
      if (codepoint < 0x80) out.push_back((char)codepoint);
      else if (codepoint < 0x800) {
        out.push_back((char)(0xc0 | (codepoint >> 6)));
        out.push_back((char)(0x80 | (codepoint & 0x3f)));
      } else if (codepoint < 0x10000) {
        out.push_back((char)(0xe0 | (codepoint >> 12)));
        out.push_back((char)(0x80 | ((codepoint >> 6) & 0x3f)));
        out.push_back((char)(0x80 | (codepoint & 0x3f)));
      } else {
        out.push_back((char)(0xf0 | (codepoint >> 18)));
        out.push_back((char)(0x80 | ((codepoint >> 12) & 0x3f)));
        out.push_back((char)(0x80 | ((codepoint >> 6) & 0x3f)));
        out.push_back((char)(0x80 | (codepoint & 0x3f)));
      }
    }

  public:
    explicit FieldCodepointFolder(TokenChain* chain) : chain(chain) {}

    int32_t fold(int32_t codepoint, int32_t* out, int32_t maxOut) const override {
      std::string bytes;
      appendUtf8(bytes, codepoint);
      chain->normalizeTerm(bytes);
      int32_t count = 0;
      for (size_t position = 0; position < bytes.size();) {
        unsigned char first = bytes[position++];
        int32_t width = first < 0x80 ? 1 : (first & 0xe0) == 0xc0 ? 2
            : (first & 0xf0) == 0xe0 ? 3 : (first & 0xf8) == 0xf0 ? 4 : 0;
        if (width == 0 || position + (size_t)width - 1 > bytes.size()) {
          throw std::runtime_error("field normalizer returned invalid UTF-8");
        }
        int32_t folded = width == 1 ? first : first & ((1 << (7 - width)) - 1);
        for (int32_t i = 1; i < width; i++) {
          unsigned char byte = bytes[position++];
          if ((byte & 0xc0) != 0x80) throw std::runtime_error("field normalizer returned invalid UTF-8");
          folded = (folded << 6) | (byte & 0x3f);
        }
        if ((width == 2 && folded < 0x80) || (width == 3 && folded < 0x800)
            || (width == 4 && (folded < 0x10000 || folded > 0x10ffff))
            || (folded >= 0xd800 && folded <= 0xdfff)) {
          throw std::runtime_error("field normalizer returned invalid UTF-8");
        }
        if (count == maxOut) throw std::runtime_error("field normalizer expanded a literal too far");
        out[count++] = folded;
      }
      return count;
    }
  };

private:
  static void requireNumericColumn(const ResolvedFieldHandle& target) {
    if (!target.fieldType->hasColumn()) {
      throw std::runtime_error(std::format(
          "Range query field '{}' is not column-stored", target.physicalName));
    }
  }

  void warnSkippedGranule(const ResolvedFieldHandle& target, const api::Val& value,
                           const FieldType::IntWindow& window) {
    if (window.granuleSkipped && warnings != nullptr) {
      std::string_view text = std::get<std::string_view>(value.kind);
      std::string message = opName.empty()
          ? std::format(
                "DATE field '{}': date granule '{}' skipped: no such local granule in {}",
                target.physicalName, text, coerceContext.timeZone.name())
          : std::format(
                "op '{}', DATE field '{}': date granule '{}' skipped: "
                "no such local granule in {}",
                opName, target.physicalName, text, coerceContext.timeZone.name());
      addWarning(*warnings, pool, "date_granule_skipped", message);
    }
  }

  FieldType::IntWindow coerceIntWindow(const ResolvedFieldHandle& target,
                                      const api::Val& value, FieldType::LiteralUse use) {
    auto window = target.fieldType->coerceIntWindow(value, use, target.physicalName, coerceContext);
    warnSkippedGranule(target, value, window);
    return window;
  }

  Query* createNumericPredicate(std::string_view field, const FieldType::IntWindow& window,
                                 float boost = 1.0f) {
    Query* query = window.empty() ? matchNoDocs()
        : pool.make<NumericPredicateQuery>(field, window.lo, window.hi,
            window.unroundedNow ? FilterKeyScope::REQUEST_STABLE
                                : FilterKeyScope::SEGMENT_STABLE);
    return boost == 1.0f ? query : pool.make<BoostQuery>(query, boost);
  }

  Query* createRangeFieldPredicate(std::string_view field, const FieldType::IntWindow& window,
      RangeFieldQuery::Relation relation = RangeFieldQuery::Relation::INTERSECTS, float boost = 1.0f) {
    Query* query = window.empty() ? matchNoDocs()
        : pool.make<RangeFieldQuery>(field, relation, window.lo, window.hi,
            window.unroundedNow ? FilterKeyScope::REQUEST_STABLE : FilterKeyScope::SEGMENT_STABLE);
    return boost == 1.0f ? query : pool.make<BoostQuery>(query, boost);
  }

  template<typename T>
  std::optional<int64_t> coerceMember(FieldType& fieldType, std::string_view field,
                                      const T& value) {
    auto window = [&] {
      if constexpr (std::is_same_v<T, api::Val>) {
        return fieldType.coerceIntWindow(value, FieldType::LiteralUse::MEMBER, field, coerceContext);
      } else {
        return fieldType.coerceIntWindow(coerce::scalarVal(value), FieldType::LiteralUse::MEMBER,
                                         field, coerceContext);
      }
    }();
    if (window.empty()) return std::nullopt;
    if (window.lo != window.hi) {
      throw std::logic_error(std::format("Field '{}': MEMBER coercion must return a point or empty", field));
    }
    return window.lo;
  }

  template<typename T>
  std::string_view coerceAnyOfTerm(FieldType& fieldType,
                                   std::string_view field, const T& value,
                                   std::span<char> buf) {
    if constexpr (std::is_same_v<T, api::Val>) {
      return fieldType.coerceTerm(value, field, buf);
    } else {
      return fieldType.coerceTerm(coerce::scalarVal(value), field, buf);
    }
  }

  // Resolve a field to its TextFieldType, throwing if it is not a text field:
  // phrase / analyzed queries only make sense over analyzed text.
  TextFieldType& textFieldType(const ResolvedFieldHandle& target) {
    const auto& field = target.physicalName;
    FieldType& fieldType = *target.fieldType;
    if (fieldType.type() != FieldType::Type::TEXT) {
      throw RequestError(std::format("Phrase query on non-text field: {}", field));
    }
    return (TextFieldType&)fieldType;
  }

  // The distinct terms provide both candidates and scores for stored verification.
  Query& buildPhraseConjunction(std::string_view field, std::span<std::string_view> terms) {
    std::vector<Query*> clauses;
    for (size_t i = 0; i < terms.size(); i++) {
      auto before = terms.first(i);
      if (std::ranges::find(before, terms[i]) == before.end()) {
        clauses.push_back(pool.make<TermQuery>(field, terms[i]));
      }
    }
    if (clauses.size() == 1) return *clauses[0];
    return *pool.make<BooleanQuery>(pool.copy_span(std::span<Query*>(clauses)),
                                    std::span<Query*>{}, std::span<Query*>{}, std::span<Query*>{});
  }

  static void validatePositions(std::span<const int32_t> positions,
                                size_t valueCount, std::string_view inputName) {
    if (!positions.empty() && positions.size() != valueCount) {
      throw std::runtime_error(std::format(
          "Phrase query positions size {} does not match {} size {}",
          positions.size(), inputName, valueCount));
    }
    int32_t previous = -1;
    for (int32_t position : positions) {
      if (position < 0) {
        throw std::runtime_error("Phrase query positions must be nonnegative");
      }
      if (position < previous) {
        throw std::runtime_error("Phrase query positions must be nondecreasing");
      }
      previous = position;
    }
  }

  // Return the exclusive end for continuous analysis, or the extra positions
  // that explicit coordinates must carry through to the end mark.
  template<bool Fit = true>
  int64_t analyzePhraseWords(const ResolvedFieldHandle& target, std::span<const std::string_view> values,
                             std::span<const int32_t> valuePositions,
                             std::vector<std::string_view>& terms, std::vector<int64_t>& positions,
                             bool* endsInWord = nullptr) {
    TokenChain& tc = textChain(target);
    Token& tok = tc.getToken();
    TokenStream& tail = *tc.tail;

    auto emit = [&](int64_t position) {
      if constexpr (Fit) terms.push_back(poolCopy(fitTerm(target, tok.text)));
      else terms.push_back(poolCopy(tok.text));
      positions.push_back(position);
    };

    if (valuePositions.empty()) {
      int64_t pos = -1;  // first token's positionIncrement (>= 1) lands it at >= 0
      for (std::string_view value : values) {
        auto read = [&] {
          tc.reset();
          while (tail.incrementToken()) {
            pos += (int64_t) tok.positionIncrement;
            emit(pos);
            if (endsInWord) *endsInWord = tc.sourceOffset(tok.endOffset, true) == (int)value.size();
          }
          pos += (int64_t) tc.end();
        };
        if (endsInWord) {
          auto keepStop = tc.keepStopWord(value, value.size());
          read();
        } else {
          tc.setValue(value);
          read();
        }
      }
      return pos + 1;
    } else {
      int64_t carry = 0;  // extra positions consumed by prior values' expansion
      for (size_t i = 0; i < values.size(); i++) {
        int64_t base = (int64_t) valuePositions[i] + carry;
        int64_t relPos = -1;  // position within this value, relative to base
        tc.setValue(values[i]);
        tc.reset();
        while (tail.incrementToken()) {
          relPos += (int64_t) tok.positionIncrement;
          emit(base + relPos);
        }
        relPos += (int64_t) tc.end();
        // A single-token value spans relPos 0 (no overflow); a value spanning
        // relPos slots pushes the rest by relPos, including trailing holes.
        // An empty value (relPos < 0) leaves following positions untouched.
        if (relPos > 0) {
          carry += relPos;
        }
      }
      return carry;
    }
  }

  // The chain that analyzes TEXT match/phrase input.
  TokenChain& textChain(const ResolvedFieldHandle& target) { return fields.textChain(target, analyzer); }

  void requireTextForAnalyzer(const ResolvedFieldHandle& target) {
    if (analyzer && target.fieldType->type() != FieldType::TEXT) {
      throw RequestError(std::format(
          "Match 'analyzer' applies only to text fields; field '{}' is not text",
          target.physicalName), "invalid_analyzer");
    }
  }

  std::string_view normalizeMultiterm(TokenChain& chain,
                                      std::string_view text) {
    std::string norm(text);
    chain.normalizeTerm(norm);
    if (norm == text) return text;
    return poolCopy(norm);
  }

  std::string_view fitTerm(const ResolvedFieldHandle& target, std::string_view text) {
    PackedTerm::TermBuffer scratch;
    auto term = PackedTerm::fitTerm(target.fieldType->longTerms, text, scratch);
    if (!term) {
      throw std::runtime_error(std::format(
          "Field '{}': exact value is {} bytes after normalization; maximum is {}. "
          "Use match/phrase with shorter analyzed tokens or a shorter whole-value string variant",
          target.physicalName, text.size(), PackedTerm::MAX_LEN));
    }
    return term->data() == scratch.data() ? poolCopy(*term) : *term;
  }

  // Analyzer buffers are borrowed until the next pull. Copied term bytes
  // belong to the pool; the returned vector only owns their views. Case
  // expansion needs Unicode bytes before fitting, which can introduce hashes.
  template<bool fit = true>
  std::vector<std::string_view> analyzeText(const ResolvedFieldHandle& target,
                                           std::string_view text) {
    TokenChain& tc = textChain(target);
    Token& tok = tc.getToken();
    TokenStream& tail = *tc.tail;
    std::vector<std::string_view> terms;
    tc.setValue(text);
    tc.reset();
    while (tail.incrementToken()) {
      if constexpr (fit) terms.push_back(poolCopy(fitTerm(target, tok.text)));
      else terms.push_back(poolCopy(tok.text));
    }
    return terms;
  }

  // Collapse a term list into the right query type:
  //   0 terms -> match nothing (a phrase with no terms cannot match, and
  //              PhraseQuery itself requires >= 2 terms)
  //   1 term  -> TermQuery (a one-term phrase is just a term match)
  //   N terms -> PhraseQuery
  // terms and positions must already live in storage that outlives the query
  // tree (the pool, or the caller's source bytes for pass-through terms).
  Query* buildPhrase(const ResolvedFieldHandle& target, std::span<std::string_view> inputTerms,
                     std::span<const int64_t> inputPositions, int32_t slop, float boost = 1.0f,
                     PhraseAnchors anchors = {}, std::string_view endColumn = {}) {
    auto field = poolCopy(target.physicalName);
    if (slop < 0) {
      throw std::runtime_error("Phrase query slop must be nonnegative");
    }
    if (inputTerms.size() != inputPositions.size()) {
      throw std::runtime_error("Phrase query internal term/position size mismatch");
    }
    std::vector<std::string_view> terms;
    std::vector<int32_t> positions;
    terms.reserve(inputTerms.size());
    positions.reserve(inputPositions.size());
    constexpr size_t SCANNED = 16;  // terms among which a scan beats a set
    boost::unordered_flat_set<std::pair<std::string_view, int32_t>> seen;
    int64_t base = anchors.any() || inputPositions.empty() ? 0 : inputPositions[0];
    for (size_t i = 0; i < inputTerms.size(); i++) {
      std::string_view term = fitTerm(target, inputTerms[i]);
      int64_t normalized = inputPositions[i] - base;
      if (normalized < 0 || normalized > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error(
            "Phrase query normalized positions must be in [0, INT_MAX]");
      }
      int32_t position = (int32_t) normalized;
      bool duplicate = false;
      if (inputTerms.size() > SCANNED) {
        duplicate = !seen.emplace(term, position).second;
      } else {
        for (size_t j = 0; j < terms.size() && !duplicate; j++) duplicate = terms[j] == term && positions[j] == position;
      }
      if (!duplicate) {
        terms.push_back(term);
        positions.push_back(position);
      }
    }

    if (terms.empty() && !anchors.any()) {
      return pool.make<MatchNoDocsQuery>();
    }
    if (terms.size() == 1 && !anchors.any()) {
      return pool.make<TermQuery>(field, terms[0], boost);
    }
    auto& type = textFieldType(target);
    if (!type.matchesPhrases()) {
      throw std::runtime_error(std::format(
          "Phrase query on field '{}' requires indexed positions or stored_phrases: true", field));
    }
    auto termSpan = pool.copy_span(std::span<std::string_view>(terms.data(), terms.size()));
    auto positionSpan = pool.copy_span(std::span<int32_t>(positions.data(), positions.size()));
    std::optional<PhraseQuery::StoredSource> stored;
    if (type.storedPhrases && !anchors.any()) {
      const auto& source = *(target.owner ? target.owner->primary.get() : target.fieldType);
      if (!source.hasStoredPhraseSource()) {
        throw std::runtime_error(std::format("stored_phrases requires a stored source for field: {}", field));
      }
      stored.emplace(type, poolCopy(target.logicalName), poolCopy(source.storedResource_),
                     buildPhraseConjunction(field, termSpan));
    }
    Query* phrase = pool.make<PhraseQuery>(field, termSpan, positionSpan, slop, stored, anchors, endColumn);
    if (boost == 1.0f) return phrase;
    return pool.make<BoostQuery>(phrase, boost);
  }

public:
  // How the multiple terms an analyzed text field produces are combined.
  // Mirrors the OpenSearch match "operator".
  enum class Operator { OR, AND };

  QueryBuilder(MemPool& pool, Schema& schema, const CoerceContext& coerceContext,
               std::string_view opName = {},
               std::vector<api::Warning>* warnings = nullptr, FieldResolver* fields = nullptr,
               IndexReader* reader = nullptr, int32_t minLiteralPrefix = 0)
    : pool(pool), schema(schema), reader(reader), localFields(schema, nullptr, reader ? reader->path() : std::string_view{}), fields(fields ? *fields : localFields),
      coerceContext(coerceContext), opName(opName),
      warnings(warnings), minLiteralPrefix(minLiteralPrefix) {}

  // Null uses the field's analyzer.
  void useAnalyzer(const Analyzer* override) { analyzer = override; }

  Query* matchNoDocs() {
    return pool.make<MatchNoDocsQuery>();
  }

  Query* createExistsQuery(std::string_view field) {
    return createExistsQuery(fields.resolveLocal(field, OpClass::EXISTS, opName));
  }

  Query* createExistsQuery(const ResolvedFieldHandle& target) {
    auto field = poolCopy(target.physicalName);
    FieldType& fieldType = *target.fieldType;
    // A flattened key path exists where some term carries its prefix.
    if (!target.flatPrefix.empty()) {
      return pool.make<PrefixQuery>(field, PackedTerm::fitPrefix(fieldType.longTerms, poolCopy(target.flatPrefix)));
    }
    if (!fieldType.indexed() && !fieldType.hasColumn()) {
      throw std::runtime_error(std::format(
          "Exists query requires an indexed or column-stored field: {}", field));
    }
    return pool.make<ExistsQuery>(field);
  }

  // std::sort in byte order. Large membership lists (permission filters run
  // to thousands of values) compare an inline 8-byte key first, so most
  // comparisons neither call memcmp nor chase the term bytes. The key starts
  // past the prefix all terms share: namespaced values ("tenant/role:...")
  // would otherwise tie on every key.
  static void sortTerms(std::vector<std::string_view>& terms) {
    if (terms.size() < 64) {
      std::sort(terms.begin(), terms.end());
      return;
    }
    std::string_view first = terms[0];
    size_t shared = first.size();
    for (size_t i = 1; shared > 0 && i < terms.size(); i++) {
      std::string_view term = terms[i];
      size_t limit = std::min(shared, term.size());
      shared = (size_t) (std::mismatch(first.begin(), first.begin() + limit,
                                       term.begin()).first - first.begin());
    }
    struct Keyed {
      uint64_t key;
      std::string_view term;
    };
    std::vector<Keyed> keyed;
    keyed.reserve(terms.size());
    for (std::string_view term : terms) {
      // Big-endian and zero padded: unequal keys order as the terms do.
      uint64_t key = 0;
      for (size_t i = shared; i < shared + 8; i++) {
        key = (key << 8) | (i < term.size() ? (uint8_t) term[i] : 0);
      }
      keyed.push_back({key, term});
    }
    std::sort(keyed.begin(), keyed.end(), [](const Keyed& a, const Keyed& b) {
      return a.key != b.key ? a.key < b.key : a.term < b.term;
    });
    for (size_t i = 0; i < terms.size(); i++) terms[i] = keyed[i].term;
  }

  CanonicalValueSet canonicalizeFieldValues(
      std::string_view field, ValueSequence values,
      bool preserveInputOrder = false) {
    return canonicalizeFieldValues(fields.resolveLocal(field, OpClass::VALUE, opName), values, preserveInputOrder);
  }

  CanonicalValueSet canonicalizeFieldValues(
      const ResolvedFieldHandle& target, ValueSequence values,
      bool preserveInputOrder = false) {
    auto field = poolCopy(target.physicalName);
    FieldType& fieldType = *target.fieldType;
    fieldType.requireCapability(FieldType::ANY_OF, "any_of", field);
    if (values.empty()) return CanonicalValueSet(target);
    if (FieldType::isNumericColumn(fieldType.type())) {
      std::vector<int64_t> encoded;
      encoded.reserve(values.size());
      values.visit([&](const auto& viewed) {
        for (const auto& value : viewed) {
          if (auto encodedValue = coerceMember(fieldType, field, value)) {
            encoded.push_back(*encodedValue);
          }
        }
      });
      std::vector<int64_t> inputOrder;
      if (preserveInputOrder) {
        for (int64_t value : encoded) {
          if (!std::ranges::contains(inputOrder, value)) {
            inputOrder.push_back(value);
          }
        }
      }
      std::sort(encoded.begin(), encoded.end());
      encoded.erase(std::unique(encoded.begin(), encoded.end()), encoded.end());
      auto stored = pool.copy_span(std::span<int64_t>(encoded));
      if (preserveInputOrder) {
        auto ordered = pool.copy_span(std::span<int64_t>(inputOrder));
        return CanonicalValueSet(
            target, std::span<const int64_t>(stored),
            std::span<const int64_t>(ordered));
      }
      return CanonicalValueSet(
          target, std::span<const int64_t>(stored));
    }

    auto* normalizer = fields.chain(target);
    std::vector<std::string_view> terms;
    terms.reserve(values.size());
    values.visit([&](const auto& viewed) {
      for (const auto& value : viewed) {
        char buf[coerce::TEXT_BUF_SIZE];
        std::string_view term = coerceAnyOfTerm(fieldType, field, value, buf);
        if (fieldType.type() == FieldType::Type::TEXT) {
          normalizer->setValue(term);
          normalizer->reset();
          if (!normalizer->tail->incrementToken()) continue;
          // Token bytes are borrowed only until the next pull, including EOF.
          term = poolCopy(normalizer->getToken().text);
          if (normalizer->tail->incrementToken()) {
            throw std::runtime_error(std::format(
                "Field '{}': any_of / := requires a single term per exact TEXT value. "
                "Use match (field:value), phrase (field:\"words\"), or a whole-value string variant",
                field));
          }
          term = fitTerm(target, term);
        } else {
          term = normalizeLiteral(target, term, true);
          if (term.data() == buf) term = poolCopy(term);
        }
        terms.push_back(term);
      }
    });
    std::vector<std::string_view> inputOrder;
    if (preserveInputOrder) {
      for (std::string_view term : terms) {
        if (!std::ranges::contains(inputOrder, term)) {
          inputOrder.push_back(term);
        }
      }
    }
    sortTerms(terms);
    terms.erase(std::unique(terms.begin(), terms.end()), terms.end());
    auto stored = pool.copy_span(std::span<std::string_view>(terms));
    if (preserveInputOrder) {
      auto ordered = pool.copy_span(std::span<std::string_view>(inputOrder));
      return CanonicalValueSet(
          target, std::span<const std::string_view>(stored),
          std::span<const std::string_view>(ordered));
    }
    return CanonicalValueSet(
        target, std::span<const std::string_view>(stored));
  }

  Query* createAnyOfQuery(const CanonicalValueSet& values) {
    if (values.empty()) return matchNoDocs();

    auto field = poolCopy(values.target.physicalName);
    FieldType& fieldType = *values.target.fieldType;
    if (values.numeric()) {
      if (!fieldType.hasColumn()) {
        throw std::runtime_error(std::format(
            "AnyOf query field '{}' does not support exact equality through an index or column",
            field));
      }
      auto encoded = values.numerics();
      auto intervals = pool.make_span<PointsReader::ValueRange>(encoded.size());
      size_t intervalCount = 0;
      for (int64_t value : encoded) {
        if (intervalCount != 0
            && intervals[intervalCount - 1].hi
                != std::numeric_limits<int64_t>::max()
            && value == intervals[intervalCount - 1].hi + 1) {
          intervals[intervalCount - 1].hi = value;
        } else {
          intervals[intervalCount++] = {value, value};
        }
      }
      // Members without a gap are a range, which compares and prices better.
      if (intervalCount == 1) {
        return pool.make<NumericPredicateQuery>(field, intervals[0].lo, intervals[0].hi);
      }
      return pool.make<NumericPredicateQuery>(
          field, encoded, intervals.first(intervalCount), NumericPredicateQuery::makeMemberBits(pool, encoded));
    }

    assert(values.termBacked());
    if (!fieldType.indexed()) {
      throw std::runtime_error(std::format(
          "AnyOf query field '{}' does not support exact equality through an index or column",
          field));
    }
    auto terms = values.terms();
    if (terms.size() == 1) {
      Query* term = pool.make<TermQuery>(field, terms[0]);
      return pool.make<ConstantScoreQuery>(
          term, Query::ScoreProfile::automatic(1.0f));
    }
    return pool.make<TermInSetQuery>(field, terms);
  }

  // A flattened target's literal is a leaf below its key path, so it gains
  // the path's term prefix before fitting.
  std::string_view normalizeLiteral(const ResolvedFieldHandle& target,
                                    std::string_view text, bool exact) {
    if (auto* chain = fields.chain(target)) text = normalizeMultiterm(*chain, text);
    if (!target.flatPrefix.empty()) text = poolCopy(target.flatPrefix + std::string(text));
    if (exact && (target.fieldType->type() != FieldType::STRING || target.fieldType->indexed())) {
      text = fitTerm(target, text);
    }
    return text;
  }

  // Build a prefix query over term-backed fields. The prefix is normalized
  // (not tokenized) for analyzed TEXT fields and normalized for STRING; ID is verbatim;
  // the field and prefix views must outlive the returned query.
  // maxExpansions 0 expands every matching term; a positive value keeps the
  // highest-docFreq terms per segment, including with caseInsensitive.
  // There is no upper bound; operator expansion and memory limits still apply.
  Query* createPrefixQuery(std::string_view field, std::string_view prefix,
                           int32_t maxExpansions = 0, bool caseInsensitive = false) {
    return createPrefixQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), prefix,
                             maxExpansions, caseInsensitive);
  }

  Query* createPrefixQuery(const ResolvedFieldHandle& target, std::string_view prefix,
                           int32_t maxExpansions = 0, bool caseInsensitive = false) {
    if (maxExpansions < 0) {
      throw std::runtime_error(std::format(
          "Prefix query max_expansions must not be negative (got {})", maxExpansions));
    }
    auto field = poolCopy(target.physicalName);
    FieldType& fieldType = *target.fieldType;
    fieldType.requireCapability(FieldType::PREFIX | (caseInsensitive ? FieldType::PATTERN : 0u),
                                "Prefix query", field);
    if (!fieldType.indexed()) {
      throw std::runtime_error(std::format(
          "Prefix query requires an indexed field: {}", field));
    }
    prefix = normalizeLiteral(target, prefix, false);
    checkLiteralPrefix("Prefix", field, prefix, prefix.size() - target.flatPrefix.size());
    if (caseInsensitive) {
      return makeCaseInsensitiveTerm(AutomatonQuery::Kind::PREFIX, target, field,
                                     prefix, 1.0f, maxExpansions);
    }
    return pool.make<PrefixQuery>(field, PackedTerm::fitPrefix(fieldType.longTerms, prefix), maxExpansions);
  }

  // With `caseInsensitive`, literals (after field folding) and, for regex,
  // character classes also accept their simple Unicode case alternates.
  Query* createWildcardQuery(std::string_view field, std::string_view pattern,
                             bool caseInsensitive = false) {
    return createWildcardQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), pattern,
                               caseInsensitive);
  }

  Query* createWildcardQuery(const ResolvedFieldHandle& target, std::string_view pattern,
                             bool caseInsensitive = false) {
    auto field = poolCopy(target.physicalName);
    return makePatternQuery(AutomatonQuery::Kind::WILDCARD, target, field, pattern, caseInsensitive,
        compileQueryPattern("Wildcard", target, pattern, caseInsensitive, automaton::compileWildcard));
  }

  Query* createRegexQuery(std::string_view field, std::string_view pattern,
                          bool caseInsensitive = false) {
    return createRegexQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), pattern,
                            caseInsensitive);
  }

  Query* createRegexQuery(const ResolvedFieldHandle& target, std::string_view pattern,
                          bool caseInsensitive = false) {
    auto field = poolCopy(target.physicalName);
    return makePatternQuery(AutomatonQuery::Kind::REGEX, target, field, pattern, caseInsensitive,
        compileQueryPattern("Regex", target, pattern, caseInsensitive, automaton::compileRegex));
  }

  // A regex compiled as createRegexQuery compiles it, for callers that test
  // terms themselves.
  TermPattern compileRegexPattern(const ResolvedFieldHandle& target, std::string_view pattern,
                                  bool caseInsensitive = false) {
    return compileFieldPattern("Regex", target, pattern, caseInsensitive, automaton::compileRegex);
  }

  // A prefix normalized and fitted as createPrefixQuery matches it.
  std::string_view normalizePrefix(const ResolvedFieldHandle& target, std::string_view prefix) {
    return PackedTerm::fitPrefix(target.fieldType->longTerms,
                                 normalizeLiteral(target, prefix, false));
  }

private:
  void checkLiteralPrefix(std::string_view kind, std::string_view field,
                         std::string_view pattern, size_t length) const {
    if (minLiteralPrefix <= 0 || length >= (size_t) minLiteralPrefix) return;
    throw ResourceExhaustedError(std::format(
        "{} query '{}' on field '{}' needs a literal prefix of at least {} bytes; use a longer literal prefix",
        kind, pattern, field, minLiteralPrefix), "pattern_prefix_too_short");
  }

  TermPattern compileFieldPattern(std::string_view label, const ResolvedFieldHandle& target,
      std::string_view pattern, bool caseInsensitive,
      automaton::ByteDfa (*compile)(std::string_view, automaton::Budget&,
                                  const automaton::CodepointFolder*, bool)) {
    target.fieldType->requireCapability(
        FieldType::PATTERN, [&] { return std::format("{} query", label); }, target.physicalName);
    checkIndexedField(label, target);
    auto* chain = fields.chain(target);
    FieldCodepointFolder folder(chain);
    const automaton::CodepointFolder* folding = chain ? &folder : nullptr;
    return compilePattern(label, target, pattern, folding, caseInsensitive, compile);
  }

  TermPattern compileQueryPattern(std::string_view label, const ResolvedFieldHandle& target,
      std::string_view pattern, bool caseInsensitive,
      automaton::ByteDfa (*compile)(std::string_view, automaton::Budget&,
                                  const automaton::CodepointFolder*, bool)) {
    auto compiled = compileFieldPattern(label, target, pattern, caseInsensitive, compile);
    if (minLiteralPrefix > 0
        && compiled.dfa.maxAcceptedLength() == automaton::ByteDfaView::UNBOUNDED) {
      auto* chain = fields.chain(target);
      FieldCodepointFolder folder(chain);
      auto length = caseInsensitive
          ? compilePattern(label, target, pattern, chain ? &folder : nullptr, false, compile)
                .dfa.commonPrefixAndState().first.size()
          : compiled.dfa.commonPrefixAndState().first.size();
      checkLiteralPrefix(label, target.physicalName, pattern, length);
    }
    return compiled;
  }

  void checkIndexedField(std::string_view label, const ResolvedFieldHandle& target) {
    const auto& field = target.physicalName;
    FieldType& fieldType = *target.fieldType;
    if (!fieldType.indexed()) {
      throw std::runtime_error(std::format("{} query requires an indexed field: {}", label, field));
    }
  }

  std::string_view poolCopy(std::string_view bytes) {
    if (bytes.empty()) return {};
    char* copy = pool.alloc(bytes.size());
    memcpy(copy, bytes.data(), bytes.size());
    return {copy, bytes.size()};
  }

  TermPattern compilePattern(std::string_view label, const ResolvedFieldHandle& target,
                             std::string_view pattern, const automaton::CodepointFolder* folder,
                             bool caseInsensitive,
                             automaton::ByteDfa (*compile)(std::string_view, automaton::Budget&,
                                                           const automaton::CodepointFolder*, bool)) {
    TermPattern out;
    try {
      automaton::Budget budget;
      out.dfa = compile(pattern, budget, folder, caseInsensitive);
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(std::format("{} query for field '{}' pattern '{}': {}",
                                           label, target.physicalName, pattern, e.what()));
    }
    // Do this before classify(), which treats languages requiring >255 bytes
    // as empty. The DFA prefix already accounts for escapes and field folding.
    auto prefixAndState = out.dfa.commonPrefixAndState();
    auto kept = PackedTerm::fitPrefix(target.fieldType->longTerms, prefixAndState.first);
    if (kept.size() < prefixAndState.first.size()) out.fittedPrefix = std::string(kept);
    out.kind = out.dfa.classify(&out.literal);
    if (out.kind == automaton::ByteDfaKind::NORMAL) {
      // Exact and prefix shapes see fitted terms correctly; a general pattern
      // may test hash or truncation bytes. Planning decides whether it can.
      TermPolicy policy = target.fieldType->longTerms;
      if (policy != TermPolicy::REJECT) out.fittedPolicy = policy;
      out.literal = std::move(prefixAndState.first);
      out.afterLiteral = prefixAndState.second;
      // Only an automaton query scans with it, and a fitted prefix replaces that.
      if (!out.fittedPrefix) out.commonSuffix = out.dfa.commonSuffix();
    }
    return out;
  }

  // Where a pattern on `target` can reach a long value of a STRING field whose
  // values can be read back, what checks those values; else null.
  const LongValuePattern* longValuePattern(const ResolvedFieldHandle& target,
                                           const TermPattern& compiled) {
    FieldType& type = *target.fieldType;
    if (type.type() != FieldType::STRING || type.longTerms == TermPolicy::REJECT
        || !target.flatPrefix.empty() || type.isPluginOutput()) {
      return nullptr;
    }
    const auto& source = *(target.owner ? target.owner->primary.get() : target.fieldType);
    // A source holds the values of root documents' keys, unless the schema
    // filters it.
    bool stored = source.hasStoredPhraseSource();
    if (!stored && (!target.path.empty() || !schema.source.filter.empty()
        || (source.type() != FieldType::STRING && source.type() != FieldType::TEXT))) {
      return nullptr;
    }
    // Exact, prefix and match-all shapes are decided by the terms, unless
    // their literal outgrows what a term keeps.
    bool general = compiled.kind == automaton::ByteDfaKind::NORMAL
        || compiled.kind == automaton::ByteDfaKind::NONE;
    if (!compiled.fittedPrefix
        && !(general && compiled.dfa.maxAcceptedLength() >= (int32_t)PackedTerm::MIN_FITTED_LEN)) {
      return nullptr;
    }
    std::string_view literal = compiled.fittedPrefix ? std::string_view(*compiled.fittedPrefix)
        : std::string_view(compiled.literal);
    // A hashed term may keep a few bytes less than its budget, to end on a
    // whole character.
    literal = literal.substr(0, type.longTerms == TermPolicy::HASH128
        ? PackedTerm::HASH128_PREFIX_LEN - 3 : PackedTerm::MIN_FITTED_LEN);
    auto* values = pool.make<LongValuePattern>();
    values->storedField = poolCopy(target.logicalName);
    if (stored) values->resource = poolCopy(source.storedResource_);
    values->type = &type;
    values->keptPrefix = poolCopy(literal);
    if (compiled.fittedPrefix) values->fittedPrefix = poolCopy(*compiled.fittedPrefix);
    return values;
  }

  Query* makePatternQuery(AutomatonQuery::Kind queryKind, const ResolvedFieldHandle& target,
                          std::string_view field, std::string_view pattern, bool caseInsensitive,
                          TermPattern compiled) {
    const auto* longValues = longValuePattern(target, compiled);
    return makeAutomatonQuery(queryKind, field, pattern, caseInsensitive, std::move(compiled), 0,
                              longValues);
  }

  Query* makeAutomatonQuery(AutomatonQuery::Kind queryKind, std::string_view field,
                            std::string_view pattern, bool caseInsensitive, TermPattern compiled,
                            int32_t maxExpansions = 0, const LongValuePattern* longValues = nullptr) {
    if (compiled.fittedPrefix && !longValues) return pool.make<PrefixQuery>(field, poolCopy(*compiled.fittedPrefix), maxExpansions);
    // Values longer than any term are classified as none, but can be verified.
    if (compiled.kind == automaton::ByteDfaKind::NONE
        && !(longValues && compiled.dfa.maxAcceptedLength() >= 0)) {
      return pool.make<MatchNoDocsQuery>();
    }
    bool normal = compiled.kind == automaton::ByteDfaKind::NORMAL;
    std::string_view patternCopy = poolCopy(pattern);
    std::string_view exactOrPrefixCopy = normal ? std::string_view() : poolCopy(compiled.literal);
    DfaScanPlan scanPlan{normal ? poolCopy(compiled.literal) : std::string_view(),
                         poolCopy(compiled.commonSuffix),
                         normal ? compiled.afterLiteral : compiled.dfa.start()};
    automaton::ByteDfaView frozen = compiled.dfa.freeze(pool);
    auto* query = pool.make<AutomatonQuery>(field, queryKind, caseInsensitive, patternCopy, frozen,
        compiled.kind, exactOrPrefixCopy, scanPlan, compiled.fittedPolicy, maxExpansions);
    query->verifyLongValues(longValues);
    return query;
  }

  // Expand simple Unicode case from the supplied literal without field
  // normalization. Prefix adds the wildcard after escaping the literal.
  Query* makeCaseInsensitiveTerm(AutomatonQuery::Kind kind, const ResolvedFieldHandle& target,
                                 std::string_view field, std::string_view term, float boost = 1.0f,
                                 int32_t maxExpansions = 0) {
    std::string escaped;
    escaped.reserve(term.size());
    for (char c : term) {
      if (c == '*' || c == '?' || c == '\\') escaped.push_back('\\');
      escaped.push_back(c);
    }
    bool prefix = kind == AutomatonQuery::Kind::PREFIX;
    if (prefix) escaped.push_back('*');
    Query* query = makeAutomatonQuery(kind, field, escaped, true,
        compilePattern(prefix ? "Prefix" : "Match", target, escaped, nullptr, true,
                       automaton::compileWildcard), maxExpansions);
    return boost == 1.0f ? query : pool.make<BoostQuery>(query, boost);
  }

public:

  // How a fuzzy query (or a fuzzy match) expands its terms. Unset maxEdits is
  // AUTO by code-point length: 0 edits below autoLow, 1 below autoHigh, else 2.
  struct FuzzyOptions {
    std::optional<int> maxEdits;
    int autoLow = 3;
    int autoHigh = 6;
    std::optional<int> prefixLength;  // code points; unset = 1
    int maxExpansions = 0;            // 0 = FuzzyQuery::DEFAULT_MAX_EXPANSIONS
    bool transpositions = true;
    FuzzyRewrite rewrite = FuzzyRewrite::TOP_TERMS_BLENDED_FREQS;
    int rewriteSize = 0;
  };

  // Elasticsearch-style AUTO fuzziness by code-point length (AUTO = AUTO:3,6).
  static int autoMaxEdits(int termUnits, int low = 3, int high = 6) {
    if (termUnits < low) return 0;
    if (termUnits < high) return 1;
    return 2;
  }

  // Parse an Elasticsearch fuzziness string into `opts`: "AUTO",
  // "AUTO:low,high" (case-insensitive AUTO), or an edit count "0", "1", "2".
  static void parseFuzziness(std::string_view text, FuzzyOptions& opts) {
    auto fail = [&]() -> void {
      throw std::runtime_error(std::format(
          "fuzziness must be AUTO, AUTO:low,high, 0, 1, or 2 (got '{}')", text));
    };
    auto parseInt = [&](std::string_view digits) {
      int v = 0;
      auto [p, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), v);
      if (digits.empty() || ec != std::errc() || p != digits.data() + digits.size()) fail();
      return v;
    };
    auto upper = [](char c) { return c >= 'a' && c <= 'z' ? (char)(c - 'a' + 'A') : c; };
    bool isAuto = text.size() >= 4;
    for (size_t i = 0; isAuto && i < 4; i++) isAuto = upper(text[i]) == "AUTO"[i];
    if (!isAuto) {
      int edits = parseInt(text);
      if (edits < 0 || edits > 2) fail();
      opts.maxEdits = edits;
      return;
    }
    opts.maxEdits.reset();
    std::string_view rest = text.substr(4);
    if (rest.empty()) return;
    size_t comma = rest.find(',');
    if (rest[0] != ':' || comma == std::string_view::npos) fail();
    int low = parseInt(rest.substr(1, comma - 1));
    int high = parseInt(rest.substr(comma + 1));
    if (low < 0 || high < low) {
      throw std::runtime_error(std::format(
          "fuzziness AUTO:low,high needs 0 <= low <= high (got '{}')", text));
    }
    opts.autoLow = low;
    opts.autoHigh = high;
  }

  // Build a fuzzy query over term-backed fields. The term is normalized (not
  // tokenized) for analyzed TEXT fields - AUTO edits are computed from the
  // normalized code points - and normalized for STRING; ID is verbatim.
  // Defaults: maxEdits = AUTO, prefixLength = 1, maxExpansions = 0 (default 50).
  Query* createFuzzyQuery(std::string_view field, std::string_view term,
                          std::optional<int> maxEdits = std::nullopt,
                          std::optional<int> prefixLength = std::nullopt,
                          int maxExpansions = 0) {
    FuzzyOptions opts;
    opts.maxEdits = maxEdits;
    opts.prefixLength = prefixLength;
    opts.maxExpansions = maxExpansions;
    return createFuzzyQuery(field, term, opts);
  }

  Query* createFuzzyQuery(std::string_view field, std::string_view term,
                          const FuzzyOptions& opts) {
    return createFuzzyQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), term, opts);
  }

  Query* createFuzzyQuery(const ResolvedFieldHandle& target, std::string_view term,
                          const FuzzyOptions& opts) {
    validateFuzzyOptions(opts);
    target.fieldType->requireCapability(FieldType::FUZZY, "Fuzzy query", target.physicalName);
    checkIndexedField("Fuzzy", target);
    term = normalizeLiteral(target, term, false);
    return makeFuzzyQuery(target, term, opts);
  }

private:
  void validateFuzzyOptions(const FuzzyOptions& opts) {
    if (opts.maxEdits && (*opts.maxEdits < 0 || *opts.maxEdits > 2)) {
      // Keep fuzzy within the common 0..2 range; wider scans get expensive fast.
      throw std::runtime_error(
          std::format("Fuzzy query max_edits must be 0..2 (got {})", *opts.maxEdits));
    }
    if (opts.prefixLength && *opts.prefixLength < 0) {
      throw std::runtime_error(std::format(
          "Fuzzy query prefix_length must not be negative (got {})", *opts.prefixLength));
    }
    if (opts.maxExpansions < 0) {
      throw std::runtime_error(std::format(
          "Fuzzy query max_expansions must not be negative (got {})", opts.maxExpansions));
    }
    if (opts.rewriteSize < 0) {
      throw std::runtime_error(std::format(
          "Fuzzy query rewrite_size must not be negative (got {})", opts.rewriteSize));
    }
  }

  // `term` is already in field form (normalized or analyzed), not yet fitted.
  Query* makeFuzzyQuery(const ResolvedFieldHandle& target, std::string_view term,
                        const FuzzyOptions& opts) {
    auto field = poolCopy(target.physicalName);
    FieldType& fieldType = *target.fieldType;
    size_t sourceLen = term.size();
    term = fitTerm(target, term); // Edit distance is measured in indexed term units.
    int resolvedEdits = opts.maxEdits
        ? *opts.maxEdits
        : autoMaxEdits(fuzzy_units::count(term), opts.autoLow, opts.autoHigh);
    // The default prefix limits scans; explicit 0 allows a full-field scan.
    int resolvedPrefix = opts.prefixLength.value_or(1);
    // Edits can reach a fitted term, or the query term is fitted itself, and
    // distance over kept bytes misses near long values. Zero edits is an
    // exact lookup, which applies the same transform as ingest. An inserted
    // code point is up to 4 bytes.
    std::optional<TermPolicy> fittedPolicy;
    if (fieldType.longTerms != TermPolicy::REJECT && resolvedEdits > 0
        && sourceLen + (size_t)resolvedEdits * 4 >= PackedTerm::MIN_FITTED_LEN) {
      fittedPolicy = fieldType.longTerms;
    }
    return pool.make<FuzzyQuery>(field, term, resolvedEdits, resolvedPrefix, opts.maxExpansions,
                                 1.0f, fittedPolicy, opts.transpositions, opts.rewrite,
                                 opts.rewriteSize);
  }

public:

  // Build a match query for `field` against raw value `value`.
  //   * TEXT field: run the field's analyzer and combine the resulting terms.
  //     Term bytes are copied into the pool (analyzer buffers are transient).
  //   * STRING / ID field: one term, normalized for STRING, verbatim for ID. The
  //     value must outlive the query tree (caller's storage).
  // The 0/1/N collapse applies: 0 terms -> match nothing, 1 -> TermQuery,
  // N -> BooleanQuery.
  //
  // How the N terms combine is resolved to a "must match at least k of N":
  //   * minMatch > 0 wins (the OR..AND middle ground), clamped into [1, N].
  //   * else `op`: OR -> k = 1 (disjunction), AND -> k = N (conjunction).
  // k <= 1 builds a disjunction, k >= N a conjunction, and the middle a
  // min-should-match boolean.
  //
  // `caseInsensitive` expands each analyzed/normalized token to indexed case
  // alternates, scored together as synonyms. Case-erasing analysis keeps terms.
  // Numeric and DATE fields ignore it.
  //
  // `fuzzy` (match fuzziness) turns each analyzed term, or the one STRING/ID
  // term, into a FuzzyQuery on that term instead of a TermQuery; the
  // combination rules above are unchanged. It needs a fuzzy-capable field and
  // excludes caseInsensitive.
  Query* createMatchQuery(std::string_view field, std::string_view value,
                          Operator op = Operator::OR, int minMatch = 0, float boost = 1.0f,
                          bool caseInsensitive = false, const FuzzyOptions* fuzzy = nullptr) {
    return createMatchQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), value, op, minMatch,
                            boost, caseInsensitive, fuzzy);
  }

  Query* createMatchQuery(const ResolvedFieldHandle& target, std::string_view value,
                          Operator op = Operator::OR, int minMatch = 0, float boost = 1.0f,
                          bool caseInsensitive = false, const FuzzyOptions* fuzzy = nullptr) {
    requireTextForAnalyzer(target);
    if (fuzzy != nullptr) requireFuzzyMatch(target, *fuzzy, caseInsensitive);
    if (value.empty() && FieldType::isNumericColumn(target.fieldType->type())) {
      target.fieldType->requireCapability(FieldType::MATCH, "Match query", target.physicalName);
      return matchNoDocs();
    }
    return createMatchQuery(target, coerce::scalarVal(value), op, minMatch, boost, caseInsensitive, fuzzy);
  }

private:
  void requireFuzzyMatch(const ResolvedFieldHandle& target, const FuzzyOptions& fuzzy,
                         bool caseInsensitive) {
    validateFuzzyOptions(fuzzy);
    target.fieldType->requireCapability(FieldType::FUZZY, "Match fuzziness", target.physicalName);
    if (caseInsensitive) {
      throw RequestError("Match fuzziness cannot be combined with case_insensitive");
    }
  }

  FieldType::TermWindow retainTermWindow(FieldType::TermWindow window, const char* buf) {
    if (window.lo.data() == buf) {
      bool point = window.point();
      window.lo = poolCopy(window.lo);
      window.hi = point ? window.lo : poolCopy(window.hi);
    }
    return window;
  }

  Query* createMatchQueryImpl(const ResolvedFieldHandle& target, FieldType::TermWindow window,
                              Operator op, int minMatch, float boost, bool caseInsensitive,
                              const FuzzyOptions* fuzzy = nullptr) {
    checkIndexedField("Match", target);
    auto field = poolCopy(target.physicalName);
    FieldType& fieldType = *target.fieldType;
    if (!window.point()) {
      Query* query = pool.make<TermRangeQuery>(field, window.lo, true, window.hi, true);
      return boost == 1.0f ? query : pool.make<BoostQuery>(query, boost);
    }
    auto value = window.lo;
    switch (fieldType.type()) {
      case FieldType::TEXT: {
        // Case expansion and fuzzy expansion start from the unfitted token.
        auto terms = caseInsensitive || fuzzy != nullptr ? analyzeText<false>(target, value)
                                                         : analyzeText(target, value);
        if (terms.empty()) return matchNoDocs();
        if (fuzzy != nullptr) {
          auto clauses = pool.make_span<Query*>(terms.size());
          for (size_t i = 0; i < terms.size(); i++) {
            clauses[i] = makeFuzzyQuery(target, terms[i], *fuzzy);
            if (boost != 1.0f) clauses[i] = pool.make<BoostQuery>(clauses[i], boost);
          }
          return combineAnalyzedClauses(clauses, op, minMatch);
        }
        if (!caseInsensitive) {
          if (terms.size() == 1) return pool.make<TermQuery>(field, terms[0], boost);
          auto clauses = pool.make_span<Query*>(terms.size());
          for (size_t i = 0; i < terms.size(); i++) {
            clauses[i] = pool.make<TermQuery>(field, terms[i], boost);
          }
          return combineAnalyzedClauses(clauses, op, minMatch);
        }
        // The field's folding can make case expansion redundant. Otherwise
        // expand simple Unicode case directly from the analyzed token.
        auto* chain = fields.chain(target);
        FieldCodepointFolder folder(chain);
        auto makeTerm = [&](std::string_view term) -> Query* {
          // Character mappings can span scalars or be non-idempotent. In
          // that case use the analyzed bytes verbatim for case expansion.
          if (chain->hasCharFilters() || !automaton::caseAlternatesFoldToSelf(term, folder)) {
            return makeCaseInsensitiveTerm(AutomatonQuery::Kind::MATCH, target, field, term, boost);
          }
          return pool.make<TermQuery>(field, fitTerm(target, term), boost);
        };
        if (terms.size() == 1) return makeTerm(terms[0]);
        auto clauses = pool.make_span<Query*>(terms.size());
        for (size_t i = 0; i < terms.size(); i++) clauses[i] = makeTerm(terms[i]);
        return combineAnalyzedClauses(clauses, op, minMatch);
      }
      case FieldType::SPARSE_VECTOR:
        return pool.make<TermQuery>(field, value, boost);
      case FieldType::STRING:
      case FieldType::ID:
      case FieldType::IP:
        if (fuzzy != nullptr) {
          Query* query = makeFuzzyQuery(target, normalizeLiteral(target, value, false), *fuzzy);
          return boost == 1.0f ? query : pool.make<BoostQuery>(query, boost);
        }
        if (caseInsensitive) {
          return makeCaseInsensitiveTerm(AutomatonQuery::Kind::MATCH, target, field,
                                         normalizeLiteral(target, value, false), boost);
        }
        return pool.make<TermQuery>(field, normalizeLiteral(target, value, true), boost);
      default:
        throw std::logic_error("Unhandled match field type");
    }
  }

public:
  // Match against a wire Val: coerce to term text per the field type (the
  // query-time half of the coercion contract; see schema/ValCoerce.h), then
  // build as usual.  A numeric Val against a text/string field matches its
  // canonical decimal rendering - the same rendering ingest indexes - so
  // index-time and query-time coercion agree.  Uncoercible Vals (arrays,
  // maps) throw.
  Query* createMatchQuery(std::string_view field, const luxir::api::Val& val,
                          Operator op = Operator::OR, int minMatch = 0, float boost = 1.0f,
                          bool caseInsensitive = false, const FuzzyOptions* fuzzy = nullptr) {
    return createMatchQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), val, op, minMatch,
                            boost, caseInsensitive, fuzzy);
  }

  Query* createMatchQuery(const ResolvedFieldHandle& target, const luxir::api::Val& val,
                          Operator op = Operator::OR, int minMatch = 0, float boost = 1.0f,
                          bool caseInsensitive = false, const FuzzyOptions* fuzzy = nullptr) {
    requireTextForAnalyzer(target);
    target.fieldType->requireCapability(FieldType::MATCH
        | (caseInsensitive && !FieldType::isNumericColumn(target.fieldType->type()) ? FieldType::PATTERN : 0u),
        "Match query", target.physicalName);
    if (fuzzy != nullptr) requireFuzzyMatch(target, *fuzzy, caseInsensitive);
    auto field = poolCopy(target.physicalName);
    FieldType& fieldType = *target.fieldType;
    if (fieldType.type() == FieldType::INTERVAL) {
      // Exact match on a range field: the intervals containing the value.
      if (coerce::isNull(val)) return matchNoDocs();
      requireNumericColumn(target);
      return createRangeFieldPredicate(field, coerceIntWindow(target, val, FieldType::LiteralUse::MATCH),
          RangeFieldQuery::Relation::INTERSECTS, boost);
    }
    if (FieldType::isNumericColumn(fieldType.type())) {
      if (coerce::isNull(val)) return matchNoDocs();
      requireNumericColumn(target);
      return createNumericPredicate(field,
          coerceIntWindow(target, val, FieldType::LiteralUse::MATCH), boost);
    }
    char buf[coerce::TEXT_BUF_SIZE];
    auto window = fieldType.coerceTermWindow(coerce::isNull(val) ? coerce::scalarVal(std::string_view{}) : val,
                                             field, buf);
    return createMatchQueryImpl(target, retainTermWindow(window, buf), op, minMatch, boost, caseInsensitive,
                                fuzzy);
  }

  // Wildcard lists include explicit selectors in this physical-target budget.
  static constexpr size_t MAX_PATTERN_FIELDS = 64;

private:
  // Multi-field searches omit only values that cannot coerce to this field.
  // Keep all query construction on the strict match/range path.
  Query* tryCreateMatchQuery(const ResolvedFieldHandle& target, std::string_view text,
                             Operator op, int minMatch, float weight) {
    FieldType& type = *target.fieldType;
    if (FieldType::isNumericColumn(type.type()) || type.supports(FieldType::RANGE_RELATION)) {
      type.requireCapability(FieldType::MATCH, "Match query", target.physicalName);
      requireNumericColumn(target);
      api::Val value;
      value.kind = text;
      auto window = type.tryCoerceIntWindow(value, FieldType::LiteralUse::MATCH,
                                             target.physicalName, coerceContext);
      if (!window) return nullptr;
      warnSkippedGranule(target, value, *window);
      if (type.supports(FieldType::RANGE_RELATION)) {
        return createRangeFieldPredicate(poolCopy(target.physicalName), *window,
            RangeFieldQuery::Relation::INTERSECTS, weight);
      }
      return createNumericPredicate(poolCopy(target.physicalName), *window, weight);
    }
    type.requireCapability(FieldType::MATCH, "Match query", target.physicalName);
    char buf[coerce::TEXT_BUF_SIZE];
    auto window = type.tryCoerceTermWindow(coerce::scalarVal(text), target.physicalName, buf);
    if (!window) return nullptr;
    return createMatchQueryImpl(target, retainTermWindow(*window, buf), op, minMatch, weight, false);
  }

public:
  // Expand selectors and resolve search bindings. Sort before analysis so
  // request order never matters.
  std::span<ResolvedWeightedField> multiMatchFields(std::span<const api::WeightedField> requested, ParseView& view) {
    bool patterns = std::ranges::any_of(requested, [](const auto& field) {
      return field.field.find('*') != std::string_view::npos;
    });
    std::vector<std::string> schemaNames;
    std::span<const std::string> catalog;
    if (patterns) {
      if (reader) {
        assert(reader->schema().get() == &schema);
        catalog = reader->searchableFields();
      } else {
        schemaNames = schema.searchableFields({}, fields.path());
        catalog = schemaNames;
      }
    }
    auto resolved = resolveWeightedFields(requested, "multi_match", [&](std::string_view pattern, auto&& addTarget) {
      auto add = [&](std::string_view name) {
        const auto& target = fields.resolve(name, OpClass::SEARCH, opName);
        if (addTarget(target.physicalName, target) > MAX_PATTERN_FIELDS && patterns) {
          throw std::runtime_error(std::format(
              "multi_match wildcard fields exceed the limit of {} physical targets", MAX_PATTERN_FIELDS));
        }
      };
      if (pattern.find('*') == std::string_view::npos) {
        add(pattern);
      } else {
        auto dot = pattern.rfind('.');
        std::optional<ParseView::Scope> scope;
        std::vector<std::string> nestedNames;
        auto names = catalog;
        if (dot != std::string_view::npos) {
          auto prefix = pattern.substr(0, dot);
          if (prefix.find('*') != std::string_view::npos) {
            throw RequestError("Wildcard nested paths are not supported: " + std::string(pattern));
          }
          const auto& path = fields.resolvePath(prefix);
          scope.emplace(view, path.physicalName);
          pattern.remove_prefix(dot + 1);
          if (view.get()) names = view.get()->searchableFields();
          else {
            nestedNames = schema.searchableFields({}, fields.path());
            names = nestedNames;
          }
        }
        forEachFieldPattern(names, pattern,
            [](const auto& name) { return std::string_view(name); },
            [](const auto& name) { return name.find("__") != std::string_view::npos; },
            [&](const auto& name) { add(name); });
      }
    });
    std::sort(resolved.begin(), resolved.end(), [](const auto& a, const auto& b) {
      return a.target->physicalName < b.target->physicalName;
    });
    return pool.copy_span(std::span(resolved));
  }

public:
  // Combine analyzed-term clauses the way match does: OR, AND, or
  // min-should-match over the term clauses.
  Query* combineAnalyzedClauses(std::span<Query*> clauses, Operator op, int minMatch) {
    if (clauses.empty()) return matchNoDocs();
    if (clauses.size() == 1) return clauses[0];
    int n = (int)clauses.size();
    int k = minMatch > 0 ? minMatch : (op == Operator::AND ? n : 1);
    // The middle arm keeps k for the Boolean plan to adjust after merging duplicates.
    std::span<Query*> none{};
    if (k >= n) return pool.make<BooleanQuery>(clauses, none, none, none);
    if (k <= 1) return pool.make<BooleanQuery>(none, clauses, none, none);
    return pool.make<BooleanQuery>(none, clauses, none, none, k);
  }

  // Fields that analyze text alike share one analysis pass and one BM25F query
  // per term, which has to be the same function in all of them. Group order
  // follows physical field order, independent of request order and the query text.
  Query* createMultiMatchCombined(std::span<const ResolvedWeightedField> resolved,
                                  std::string_view text, Operator op, int minMatch,
                                  float tie = 1.0f) {
    auto grouped = groupFields(resolved, [](const FieldType& a, const FieldType& b) {
      if (a.type() != FieldType::TEXT || b.type() != FieldType::TEXT) return false;
      const auto& x = (const TextFieldType&)a;
      const auto& y = (const TextFieldType&)b;
      return x.analyzesLike(y) && x.bm25.k1 == y.bm25.k1 && x.bm25.b == y.bm25.b;
    });
    struct Group {
      const ResolvedFieldHandle* target;
      std::span<std::string_view> fields;
      std::span<float> weights;
    };
    auto groups = pool.make_span<Group>(grouped.first.size());
    for (size_t g = 0; g < groups.size(); g++) {
      size_t size = (size_t)std::ranges::count(grouped.group, (int32_t)g);
      groups[g] = {resolved[grouped.first[g]].target, pool.make_span<std::string_view>(size),
                   pool.make_span<float>(size)};
      size_t count = 0;
      for (size_t i = grouped.first[g]; count < size; i++) {
        if (grouped.group[i] != (int32_t)g) continue;
        groups[g].fields[count] = poolCopy(resolved[i].target->physicalName);
        groups[g].weights[count++] = resolved[i].weight;
      }
    }

    auto optional = pool.make_span<Query*>(groups.size());
    size_t count = 0;
    for (const auto& group : groups) {
      if (group.target->fieldType->type() != FieldType::TEXT) {
        if (auto* query = tryCreateMatchQuery(*group.target, text, op, minMatch, group.weights[0])) {
          optional[count++] = query;
        }
        continue;
      }
      auto terms = analyzeText(*group.target, text);
      if (terms.empty()) continue;
      bool plainTerm = group.fields.size() == 1 && group.weights[0] == 1.0f;
      auto clauses = pool.make_span<Query*>(terms.size());
      for (size_t t = 0; t < terms.size(); t++) {
        // Only a singleton at weight 1 is ordinary BM25. All other weights
        // scale frequency and length, including in single-field groups.
        if (plainTerm) {
          clauses[t] = pool.make<TermQuery>(group.fields[0], terms[t]);
        } else {
          auto entries = pool.make_span<CombinedFieldQuery::Term>(group.fields.size());
          for (size_t f = 0; f < entries.size(); f++) entries[f] = {f, terms[t]};
          clauses[t] = pool.make<CombinedFieldQuery>(group.fields, group.weights, entries);
        }
      }
      optional[count++] = combineAnalyzedClauses(clauses, op, minMatch);
    }
    if (count == 0) return matchNoDocs();
    return DisMaxQuery::make(pool, optional.first(count), tie);
  }

  // Each field contributes its own match or phrase score multiplied by its weight.
  Query* createMultiMatchField(const ResolvedWeightedField& field,
                              std::string_view text, Operator op, int minMatch,
                              std::optional<int32_t> phraseSlop = {}) {
    if (phraseSlop && hasValueMarks(text)) {
      return createMarkedPhrase(*field.target, std::span<const std::string_view>(&text, 1),
          {}, *phraseSlop, PhraseInput::TEXT, field.weight);
    }
    if (phraseSlop && field.target->fieldType->type() == FieldType::TEXT) {
      return createPhraseQuery(*field.target, std::span<const std::string_view>(&text, 1),
          {}, *phraseSlop, field.weight);
    }
    return tryCreateMatchQuery(*field.target, text, op, minMatch, field.weight);
  }

  // Build a range query over `field` from raw bound Vals (any may be null for
  // an open-ended side).  At most one of gte/gt (lower) and one of lte/lt
  // (upper) may be set.
  //
  // Numeric/date literals admit inclusive windows in encoded column space.
  // Intersect the bounds and build a NumericPredicateQuery, or match nothing.
  // Unrounded NOW bounds restrict filter reuse to the surrounding request.
  //
  // Term-backed fields (TEXT/STRING/ID) build a constant-scoring
  // TermRangeQuery over the terms dictionary in byte order: bounds coerce to
  // term bytes, TEXT bounds fold like the field folds (normalizeMultiterm),
  // and exact bounds obey the post-normalization length limit.
  //
  // Range fields build a RangeFieldQuery comparing each stored interval with
  // the query interval by `relation`; other fields accept only INTERSECTS.
  Query* createRangeQuery(std::string_view field,
                          const luxir::api::Val* gte, const luxir::api::Val* gt,
                          const luxir::api::Val* lte, const luxir::api::Val* lt,
                          RangeFieldQuery::Relation relation = RangeFieldQuery::Relation::INTERSECTS) {
    return createRangeQuery(fields.resolveLocal(field, OpClass::VALUE, opName), gte, gt, lte, lt, relation);
  }

  Query* createRangeQuery(const ResolvedFieldHandle& target,
                          const luxir::api::Val* gte, const luxir::api::Val* gt,
                          const luxir::api::Val* lte, const luxir::api::Val* lt,
                          RangeFieldQuery::Relation relation = RangeFieldQuery::Relation::INTERSECTS) {
    auto field = poolCopy(target.physicalName);
    FieldType& fieldType = *target.fieldType;
    if (relation != RangeFieldQuery::Relation::INTERSECTS && !fieldType.supports(FieldType::RANGE_RELATION)) {
      throw std::runtime_error(std::format(
          "Range query relation applies only to range fields; '{}' is not one", field));
    }
    fieldType.requireCapability(FieldType::RANGE, "Range query", field);
    bool interval = fieldType.supports(FieldType::RANGE_RELATION);
    bool numeric = FieldType::isNumericColumn(fieldType.type()) || interval;
    if (numeric) requireNumericColumn(target);
    auto bounds = rangeBoundLiterals(gte, gt, lte, lt, field);
    bool hasGte = bounds[0] != nullptr, hasGt = bounds[1] != nullptr;
    bool hasLte = bounds[2] != nullptr, hasLt = bounds[3] != nullptr;

    if (!numeric) {
      if (!fieldType.indexed()) {
        if (!hasGte && !hasGt && !hasLte && !hasLt) return createExistsQuery(target);
        checkIndexedField("Range", target);
      }
      auto termBound = [&](const api::Val& v) -> std::string_view {
        char buf[coerce::TEXT_BUF_SIZE];
        std::string_view t = fieldType.coerceTerm(v, field, buf);
        if (t.data() == buf) t = poolCopy(t);  // rendered numerics live in stack buf
        return normalizeLiteral(target, t, true);
      };
      std::optional<std::string_view> lower, upper;
      bool lowerInclusive = hasGte, upperInclusive = hasLte;
      if (hasGte || hasGt) lower = termBound(hasGte ? *gte : *gt);
      if (hasLte || hasLt) upper = termBound(hasLte ? *lte : *lt);
      if (!target.flatPrefix.empty()) {
        // An open side stops at the key path's terms: [prefix, prefix+1).
        if (!lower) {
          lower = poolCopy(target.flatPrefix);
          lowerInclusive = true;
        }
        if (!upper) {
          std::string end = target.flatPrefix;
          end.back()++;
          upper = poolCopy(end);
          upperInclusive = false;
        }
      }
      return pool.make<TermRangeQuery>(field, lower, lowerInclusive, upper, upperInclusive);
    }

    auto domain = interval ? ((RangeFieldType&)fieldType).domainBounds() : FieldType::IntWindow{};
    // The column orders NaN above Infinity. Only a range with no bounds, an exists query, matches it.
    if (hasGte || hasGt || hasLte || hasLt) {
      constexpr double inf = std::numeric_limits<double>::infinity();
      if (fieldType.type() == FieldType::FLOAT) domain.hi = floatToSortableInt32((float)inf);
      else if (fieldType.type() == FieldType::DOUBLE) domain.hi = doubleToSortableInt64(inf);
    }
    auto window = foldRangeBounds(bounds, domain,
        [&](const api::Val& value, FieldType::LiteralUse use) { return coerceIntWindow(target, value, use); });
    return interval ? createRangeFieldPredicate(field, window, relation) : createNumericPredicate(field, window);
  }

  enum class PhraseInput { TEXT, WORDS, TERMS, PREFIX };

private:
  struct MarkedPhraseInput {
    std::vector<std::string_view> terms;
    std::vector<int64_t> positions;
    PhraseAnchors anchors;
    std::string_view endColumn;
    bool marksOnly = false;
  };

  MarkedPhraseInput analyzeMarkedPhrase(const ResolvedFieldHandle& target,
      std::span<const std::string_view> values, std::span<const int32_t> positions,
      int32_t slop, PhraseInput input);

  Query* buildPhrasePrefix(const ResolvedFieldHandle& target, std::span<const std::string_view> tokens,
      std::span<const int64_t> positions, int32_t slop, int32_t maxExpansions,
      PhraseAnchors anchors = {}, std::string_view endColumn = {}, Query* limitFallback = nullptr,
      std::optional<float> prefixLengthWeight = {});

public:
  Query* createOpenPhrasePrefix(std::string_view field, std::string_view text, std::optional<float> prefixLengthWeight = {});

  Query* createMarkedPhrase(const ResolvedFieldHandle& target,
                            std::span<const std::string_view> values,
                            std::span<const int32_t> positions, int32_t slop, PhraseInput input,
                            float boost = 1.0f);

  // Build a phrase query from un-analyzed input by running the field's analyzer.
  // `values` is the raw text to analyze: a single element for a whole text
  // string ("Thomas Anderson"), or one element per word for a word list
  // (["Yonik","Seeley"]). Each value is analyzed independently.
  //
  // `valuePositions` is optional and, when set, parallel to `values` (the proto
  // words + positions form): it gives the intended phrase position of each
  // value.
  //   * empty: positions accumulate into one continuous stream, so a value that
  //     expands to several tokens occupies several positions, including holes
  //     from removed stop words. Empty analysis contributes no positions.
  //   * provided: each value's tokens start at its given position; a value that
  //     expands to multiple tokens consumes extra positions, and every later
  //     value is shifted by that overflow so the caller's gaps survive
  //     multi-token expansion and trailing stop words.
  Query* createPhraseQuery(std::string_view field, std::span<const std::string_view> values,
                           std::span<const int32_t> valuePositions = {}, int32_t slop = 0,
                           float boost = 1.0f) {
    return createPhraseQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), values, valuePositions,
                              slop, boost);
  }

  Query* createPhraseQuery(const ResolvedFieldHandle& target, std::span<const std::string_view> values,
                           std::span<const int32_t> valuePositions = {}, int32_t slop = 0,
                           float boost = 1.0f) {
    validatePositions(valuePositions, values.size(), "words");
    if (slop < 0) {
      throw std::runtime_error("Phrase query slop must be nonnegative");
    }
    textFieldType(target);
    std::vector<std::string_view> terms;
    std::vector<int64_t> positions;
    analyzePhraseWords(target, values, valuePositions, terms, positions);

    return buildPhrase(target,
                       std::span<std::string_view>(terms.data(), terms.size()),
                       std::span<const int64_t>(positions.data(), positions.size()), slop, boost);
  }

  // match_phrase_prefix: analyze `text` with the field's chain like a phrase
  // and treat the last token as a prefix. The prefix expands against the
  // index at weight creation (PhrasePrefixQuery). maxExpansions 0 selects
  // the default cap. Above it the expansion is the request's to size, so
  // the prefix must meet the operator's minimum literal prefix, as a prefix
  // query's does.
  Query* createMatchPhrasePrefixQuery(std::string_view field, std::string_view text,
                                      int32_t slop = 0, int32_t maxExpansions = 0) {
    return createMatchPhrasePrefixQuery(fields.resolveLocal(field, OpClass::SEARCH, opName), text,
                                        slop, maxExpansions);
  }

  Query* createMatchPhrasePrefixQuery(const ResolvedFieldHandle& target, std::string_view text,
                                      int32_t slop = 0, int32_t maxExpansions = 0) {
    if (slop < 0) {
      throw std::runtime_error("match_phrase_prefix slop must be nonnegative");
    }
    if (maxExpansions < 0) {
      throw std::runtime_error(std::format(
          "match_phrase_prefix max_expansions must not be negative (got {})", maxExpansions));
    }
    if (maxExpansions == 0) maxExpansions = PhrasePrefixQuery::DEFAULT_MAX_EXPANSIONS;
    auto values = std::span<const std::string_view>(&text, 1);
    if (hasValueMarks(text)) {
      auto marked = analyzeMarkedPhrase(target, values, {}, slop, PhraseInput::PREFIX);
      if (marked.marksOnly || marked.terms.empty()) {
        if (reader) reader->requireValueEnds(target.physicalName);
        if (!marked.marksOnly) return matchNoDocs();
        return buildPhrase(target, {}, {}, slop, 1.0f, marked.anchors, marked.endColumn);
      }
      return buildPhrasePrefix(target, marked.terms, marked.positions, slop, maxExpansions,
                               marked.anchors, marked.endColumn);
    }
    if (!textFieldType(target).hasPositions()) {
      throw std::runtime_error(std::format(
          "match_phrase_prefix requires indexed positions on field: {}", target.physicalName));
    }
    std::vector<std::string_view> tokens;
    std::vector<int64_t> positions;
    analyzePhraseWords<false>(target, values, {}, tokens, positions);
    return buildPhrasePrefix(target, tokens, positions, slop, maxExpansions);
  }

  // Build a phrase query from already-analyzed terms; the terms are used
  // verbatim, with no analysis. `positions` may be empty (defaults to
  // 0,1,2,...) or must match the term count.
  //
  // The provided span contents are not copied and thus should outlive the returned query.
  Query* createPhraseFromTerms(std::string_view field, std::span<std::string_view> terms,
                               std::span<const int32_t> positions, int32_t slop = 0) {
    return createPhraseFromTerms(fields.resolveLocal(field, OpClass::SEARCH, opName), terms, positions, slop);
  }

  Query* createPhraseFromTerms(const ResolvedFieldHandle& target, std::span<std::string_view> terms,
                               std::span<const int32_t> positions, int32_t slop = 0) {
    textFieldType(target);
    validatePositions(positions, terms.size(), "terms");
    if (slop < 0) {
      throw std::runtime_error("Phrase query slop must be nonnegative");
    }
    // Verbatim terms still honor the indexed-term length cap; rewrite entries
    // in place (the span is mutable by contract).
    for (auto& t : terms) t = fitTerm(target, t);

    std::span<const int64_t> canonicalPositions;
    if (positions.empty()) {
      auto pos = pool.make_span<int64_t>(terms.size());
      for (size_t i = 0; i < terms.size(); i++) {
        pos[i] = (int64_t) i;
      }
      canonicalPositions = pos;
    } else {
      auto pos = pool.make_span<int64_t>(positions.size());
      for (size_t i = 0; i < positions.size(); i++) {
        pos[i] = positions[i];
      }
      canonicalPositions = pos;
    }
    return buildPhrase(target, terms, canonicalPositions, slop);
  }
};

} // namespace luxir
