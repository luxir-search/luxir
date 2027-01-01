// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ProtobufQueryParser.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <variant>

#include "luxir/analysis/AnalysisRegistry.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/PrefixFrequency.h"
#include "luxir/util/Signal.h"

// Reached through the `luxir/...` path (not dir-relative quotes) so they resolve via the
// -isystem src include, matching how every other TU sees them. A dir-relative quote makes
// them non-system headers and surfaces pre-existing -Wsign-compare noise the tree suppresses
// deliberately (include_directories(SYSTEM ./src) in the root CMakeLists).
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/query/AllQuery.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/BoostQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/ToParentQuery.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/query/DisMaxQuery.h"
#include "luxir/query/ExprParser.h"
#include "luxir/query/FirstFoundQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/GeoBoxQuery.h"
#include "luxir/query/GeoDistanceQuery.h"
#include "luxir/query/GeoPolygonQuery.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/QueryRegistry.h"
#include "luxir/query/PluginQueryBase.h"
#include "luxir/query/Query.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/schema/SparseDimensions.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/SimpleQueryLowering.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/query/TypedText.h"
#include "luxir/reader/LevenshteinAutomaton.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/Overloaded.h"
#include "luxir/value/ValueExprParser.h"

namespace luxir {

ProtobufQueryParser::ProtobufQueryParser(ParseContext& context)
  : context(context), pool(context.pool), schema(context.schema) {
}

std::string_view ProtobufQueryParser::getString(const luxir::api::Val& val) {
  // The Val oneof holds the request's string view directly (s arm) or the raw
  // request bytes (bin arm); both view the kept-alive request buffer.
  if (auto* s = std::get_if<std::string_view>(&val.kind)) {
    return *s;
  }
  if (auto* bin = std::get_if<::hpp_proto::bytes_view>(&val.kind)) {
    return std::string_view((const char*)bin->data(), bin->size());
  }
  return {};
}

// The registered analyzer a query names with its "analyzer" option; null for
// no name.
static const Analyzer* queryAnalyzer(std::string_view name) {
  if (name.empty()) return nullptr;
  const auto& registry = globalAnalysisRegistry();
  if (const auto& analyzer = registry.compiledAnalyzer(name)) return analyzer.get();
  throw RequestError(registry.unknownAnalyzerMessage(name), "unknown_analyzer");
}

static luxir::FuzzyRewrite fuzzyRewrite(luxir::api::FuzzyRewrite rewrite) {
  switch (rewrite) {
    case luxir::api::FuzzyRewrite::TOP_TERMS_BLENDED_FREQS:
      return luxir::FuzzyRewrite::TOP_TERMS_BLENDED_FREQS;
    case luxir::api::FuzzyRewrite::TOP_TERMS:
      return luxir::FuzzyRewrite::TOP_TERMS;
    case luxir::api::FuzzyRewrite::TOP_TERMS_BOOST:
      return luxir::FuzzyRewrite::TOP_TERMS_BOOST;
    case luxir::api::FuzzyRewrite::CONSTANT_SCORE:
      return luxir::FuzzyRewrite::CONSTANT_SCORE;
  }
  throw std::runtime_error(std::format("unknown fuzzy rewrite {}", (int)rewrite));
}

luxir::Query* ProtobufQueryParser::parseMatch(const luxir::api::Match& matchQuery, const ResolvedFieldHandle& target) {

  if (matchQuery.min_match < 0) {
    throw std::runtime_error("Match 'min_match' must not be negative");
  }

  auto op = matchQuery.operator_ == luxir::api::Match_::Operator::AND
              ? QueryBuilder::Operator::AND
              : QueryBuilder::Operator::OR;

  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields);
  builder.useAnalyzer(queryAnalyzer(matchQuery.analyzer));
  std::optional<QueryBuilder::FuzzyOptions> fuzzy;
  if (matchQuery.fuzziness.has_value()) {
    fuzzy.emplace();
    QueryBuilder::parseFuzziness(*matchQuery.fuzziness, *fuzzy);
    if (matchQuery.prefix_length.has_value()) fuzzy->prefixLength = *matchQuery.prefix_length;
    fuzzy->maxExpansions = matchQuery.max_expansions.value_or(0);
    fuzzy->transpositions = matchQuery.transpositions.value_or(true);
    if (matchQuery.fuzzy_rewrite.has_value()) {
      fuzzy->rewrite = fuzzyRewrite(*matchQuery.fuzzy_rewrite);
    }
  } else if (matchQuery.prefix_length.has_value() || matchQuery.max_expansions.has_value()
             || matchQuery.transpositions.has_value() || matchQuery.fuzzy_rewrite.has_value()) {
    throw std::runtime_error(
        "Match prefix_length, max_expansions, transpositions and fuzzy_rewrite need fuzziness");
  }
  const QueryBuilder::FuzzyOptions* fuzzyOptions = fuzzy ? &*fuzzy : nullptr;
  if (matchQuery.val.has_value()) {
    // Val goes through the coercion contract: a numeric val against a
    // text/string field matches its canonical rendering (it used to
    // silently match nothing).
    return builder.createMatchQuery(target, *matchQuery.val, op, matchQuery.min_match,
                                    1.0f, matchQuery.case_insensitive, fuzzyOptions);
  }
  return builder.createMatchQuery(target, std::string_view{}, op, matchQuery.min_match,
                                  1.0f, matchQuery.case_insensitive, fuzzyOptions);
}

luxir::Query* ProtobufQueryParser::parseAnyOf(
    const luxir::api::AnyOfQuery& anyOfQuery, const ResolvedFieldHandle& target) {
  if (!anyOfQuery.values.has_value()) {
    throw std::runtime_error("AnyOfQuery requires values");
  }
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields);
  try {
    CanonicalValueSet values = builder.canonicalizeFieldValues(
        target,
        ValueSequence(*anyOfQuery.values, "AnyOfQuery values"));
    return builder.createAnyOfQuery(values);
  } catch (const std::runtime_error& e) {
    auto found = context.exactSources.find(&*anyOfQuery.values);
    if (found == context.exactSources.end()) throw;
    auto [source, offset] = found->second;
    throw std::runtime_error(std::format(
        "expr parse error at byte {}: {} (context: \"{}\")",
        offset, e.what(), Cursor(source).errorContext(offset)));
  }
}

std::span<std::string_view> ProtobufQueryParser::toSpan(std::span<const std::string_view> vals) {
  auto out = pool.make_span<std::string_view>(vals.size());
  for (size_t i = 0; i < vals.size(); i++) {
    out[i] = vals[i];
  }
  return out;
}

std::span<std::string_view> ProtobufQueryParser::binToSpan(
    std::span<const ::hpp_proto::bytes_view> vals) {
  auto out = pool.make_span<std::string_view>(vals.size());
  for (size_t i = 0; i < vals.size(); i++) {
    out[i] = std::string_view((const char*)vals[i].data(), vals[i].size());
  }
  return out;
}

luxir::Query* ProtobufQueryParser::parsePhrase(const luxir::api::PhraseQuery& phraseQuery, const ResolvedFieldHandle& target) {
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields, context.view.get());

  std::span<const int32_t> positions = phraseQuery.positions;
  if (phraseQuery.slop < 0) {
    throw std::runtime_error("Phrase query slop must be nonnegative");
  }
  // Exactly one of text / words / terms / terms_bin selects the phrase input.
  // text and words are un-analyzed (run through the field's analyzer here, at
  // query time); terms and terms_bin are already analyzed and used verbatim.
  // We only translate proto into primitives -- the builder owns the analysis
  // and query-shape decisions so JSON / string parsers can share it.
  bool hasText = !phraseQuery.text.empty();
  bool hasWords = !phraseQuery.words.empty();
  bool hasTerms = !phraseQuery.terms.empty();
  bool hasTermsBin = !phraseQuery.terms_bin.empty();
  if (hasText + hasWords + hasTerms + hasTermsBin > 1) {
    throw std::runtime_error(
      "Phrase query must set exactly one of text / words / terms / terms_bin");
  }
  if (!phraseQuery.analyzer.empty() && (hasTerms || hasTermsBin)) {
    throw RequestError(
      "Phrase query 'analyzer' cannot be combined with already-analyzed 'terms' / 'terms_bin'",
      "invalid_analyzer");
  }
  builder.useAnalyzer(queryAnalyzer(phraseQuery.analyzer));

  if (hasText) {
    if (!positions.empty()) {
      throw std::runtime_error(
        "Phrase query 'positions' cannot be combined with 'text' (text has no word boundaries to position)");
    }
    std::string_view text = phraseQuery.text;
    auto values = std::span<const std::string_view>(&text, 1);
    if (hasValueMarks(text))
      return builder.createMarkedPhrase(target, values, {}, phraseQuery.slop, QueryBuilder::PhraseInput::TEXT);
    return builder.createPhraseQuery(target, values, {},
                                     phraseQuery.slop);
  }
  if (hasWords) {
    // positions (when given) are one per word; the builder shifts them to
    // absorb words that analyze to multiple tokens.
    if (std::ranges::any_of(phraseQuery.words, hasValueMarks))
      return builder.createMarkedPhrase(target, phraseQuery.words, positions, phraseQuery.slop,
                                        QueryBuilder::PhraseInput::WORDS);
    return builder.createPhraseQuery(target, phraseQuery.words, positions, phraseQuery.slop);
  }
  if (hasTerms) {
    if (std::ranges::any_of(phraseQuery.terms, hasValueMarks))
      return builder.createMarkedPhrase(target, phraseQuery.terms, positions, phraseQuery.slop,
                                        QueryBuilder::PhraseInput::TERMS);
    return builder.createPhraseFromTerms(target, toSpan(phraseQuery.terms), positions,
                                         phraseQuery.slop);
  }
  if (hasTermsBin) {
    return builder.createPhraseFromTerms(target, binToSpan(phraseQuery.terms_bin), positions,
                                         phraseQuery.slop);
  }

  // No phrase terms at all.
  if (!positions.empty()) {
    throw std::runtime_error("Phrase query has 'positions' but no terms");
  }
  return builder.createPhraseFromTerms(target, {}, {}, phraseQuery.slop);
}

luxir::Query* ProtobufQueryParser::parseMatchPhrasePrefix(
    const luxir::api::MatchPhrasePrefixQuery& query, const ResolvedFieldHandle& target) {
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings,
      &context.fields, context.view.get(), context.minLiteralPrefix);
  return builder.createMatchPhrasePrefixQuery(target, query.text, query.slop, query.max_expansions);
}

luxir::Query* ProtobufQueryParser::parsePrefix(const luxir::api::PrefixQuery& prefixQuery, const ResolvedFieldHandle& target) {
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings,
      &context.fields, context.view.get(), context.minLiteralPrefix);
  return builder.createPrefixQuery(target, prefixQuery.prefix,
                                   prefixQuery.max_expansions, prefixQuery.case_insensitive);
}

luxir::Query* ProtobufQueryParser::parseWildcard(const luxir::api::WildcardQuery& wildcardQuery, const ResolvedFieldHandle& target) {
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings,
      &context.fields, context.view.get(), context.minLiteralPrefix);
  return builder.createWildcardQuery(target, wildcardQuery.pattern,
                                     wildcardQuery.case_insensitive);
}

luxir::Query* ProtobufQueryParser::parseRegex(const luxir::api::RegexQuery& regexQuery, const ResolvedFieldHandle& target) {
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings,
      &context.fields, context.view.get(), context.minLiteralPrefix);
  return builder.createRegexQuery(target, regexQuery.pattern,
                                  regexQuery.case_insensitive);
}

luxir::Query* ProtobufQueryParser::parseExists(const luxir::api::ExistsQuery& existsQuery, const ResolvedFieldHandle& target) {
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields);
  return builder.createExistsQuery(target);
}

luxir::Query* ProtobufQueryParser::parseRange(const luxir::api::RangeQuery& rangeQuery, const ResolvedFieldHandle& target) {
  auto ptr = [](const ::hpp_proto::optional_indirect_view<luxir::api::Val>& v)
      -> const luxir::api::Val* { return v.has_value() ? &*v : nullptr; };
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields);
  using Relation = luxir::api::RangeQuery_::Relation;
  RangeFieldQuery::Relation relation;
  switch (rangeQuery.relation) {
    case Relation::INTERSECTS: relation = RangeFieldQuery::Relation::INTERSECTS; break;
    case Relation::CONTAINS: relation = RangeFieldQuery::Relation::CONTAINS; break;
    case Relation::WITHIN: relation = RangeFieldQuery::Relation::WITHIN; break;
    default:
      throw std::runtime_error(std::format("Range query on '{}': unknown relation value {}",
                                           rangeQuery.field, (int)rangeQuery.relation));
  }
  return builder.createRangeQuery(target, ptr(rangeQuery.gte), ptr(rangeQuery.gt),
                                  ptr(rangeQuery.lte), ptr(rangeQuery.lt), relation);
}

luxir::Query* ProtobufQueryParser::parseGeoBox(const luxir::api::GeoBoxQuery& geoBoxQuery, const ResolvedFieldHandle& target) {
  if (target.fieldType->type() != FieldType::GEO_POINT) {
    throw std::runtime_error(std::format("GeoBox query on non-geo field: {}", geoBoxQuery.field));
  }
  return pool.make<luxir::GeoBoxQuery>(
      api::build::arenaStr(pool, target.physicalName), geoBoxQuery.min_lat, geoBoxQuery.max_lat,
      geoBoxQuery.min_lon, geoBoxQuery.max_lon);
}

luxir::Query* ProtobufQueryParser::parseGeoDistance(
    const luxir::api::GeoDistanceQuery& geoDistanceQuery, const ResolvedFieldHandle& target) {
  if (target.fieldType->type() != FieldType::GEO_POINT) {
    throw std::runtime_error(std::format("GeoDistance query on non-geo field: {}", geoDistanceQuery.field));
  }
  return pool.make<luxir::GeoDistanceQuery>(
      api::build::arenaStr(pool, target.physicalName), geoDistanceQuery.lat, geoDistanceQuery.lon,
      geoDistanceQuery.radius_meters);
}

luxir::Query* ProtobufQueryParser::parseGeoPolygon(
    const luxir::api::GeoPolygonQuery& geoPolygonQuery, const ResolvedFieldHandle& target) {
  if (target.fieldType->type() != FieldType::GEO_POINT) {
    throw std::runtime_error(std::format("GeoPolygon query on non-geo field: {}", geoPolygonQuery.field));
  }
  auto ring = [this](std::span<const luxir::api::GeoLatLon> points) {
    auto out = pool.make_span<geo::LatLon>(points.size());
    for (size_t i = 0; i < points.size(); i++) out[i] = {points[i].lat, points[i].lon};
    return std::span<const geo::LatLon>(out);
  };
  auto polygons = pool.make_span<geo::PolygonRings>(geoPolygonQuery.polygons.size());
  for (size_t p = 0; p < polygons.size(); p++) {
    const auto& polygon = geoPolygonQuery.polygons[p];
    auto holes = pool.make_span<std::span<const geo::LatLon>>(polygon.holes.size());
    for (size_t h = 0; h < holes.size(); h++) holes[h] = ring(polygon.holes[h].points);
    polygons[p] = {ring(polygon.points), holes};
  }
  return pool.make<luxir::GeoPolygonQuery>(
      pool, api::build::arenaStr(pool, target.physicalName), polygons);
}

luxir::Query* ProtobufQueryParser::parseFuzzy(const luxir::api::FuzzyQuery& fuzzyQuery, const ResolvedFieldHandle& target) {
  if (fuzzyQuery.max_expansions < 0) {
    throw std::runtime_error(
      std::format("Fuzzy query max_expansions must not be negative (got {})",
                  fuzzyQuery.max_expansions));
  }
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields);
  QueryBuilder::FuzzyOptions opts;
  if (fuzzyQuery.fuzziness.has_value()) {
    if (fuzzyQuery.max_edits.has_value()) {
      throw std::runtime_error("Fuzzy query takes fuzziness or max_edits, not both");
    }
    QueryBuilder::parseFuzziness(*fuzzyQuery.fuzziness, opts);
  } else if (fuzzyQuery.max_edits.has_value()) {
    opts.maxEdits = *fuzzyQuery.max_edits;
  }
  if (fuzzyQuery.prefix_length.has_value()) opts.prefixLength = *fuzzyQuery.prefix_length;
  opts.maxExpansions = fuzzyQuery.max_expansions;
  opts.transpositions = fuzzyQuery.transpositions.value_or(true);
  opts.rewrite = fuzzyRewrite(fuzzyQuery.rewrite);
  opts.rewriteSize = fuzzyQuery.rewrite_size;
  return builder.createFuzzyQuery(target, fuzzyQuery.term, opts);
}

luxir::Query* ProtobufQueryParser::parseKnn(const luxir::api::KnnQuery& knnQuery, const ResolvedFieldHandle& target) {
  auto field = api::build::arenaStr(pool, target.physicalName);
  FieldType& fieldType = *target.fieldType;
  if (fieldType.type() != FieldType::Type::VECTOR) {
    throw std::runtime_error(std::format("KnnQuery on non-vector field: {}", field));
  }
  auto& vectorType = (const VectorFieldType&)fieldType;
  if (!vectorType.knnSearchable()) {
    throw std::runtime_error(std::format("KnnQuery on vector field without metric: {}", field));
  }
  if (!knnQuery.query.has_value() || !knnQuery.query->f32.has_value()) {
    throw std::runtime_error(std::format(
      "KnnQuery for field '{}' is missing query vector (only f32 supported in v1)", field));
  }
  const auto& f32 = knnQuery.query->f32->v;
  // The repeated float field is contiguous; the request storage outlives the
  // pool-allocated query tree (request arena), so pointing into it is safe.
  std::span<const float> queryVec(f32.data(), (size_t)f32.size());
  if (queryVec.empty()) {
    throw std::runtime_error(std::format(
      "KnnQuery for field '{}' must have a non-empty query vector", field));
  }
  // Query vectors follow the same input contract as indexed ones and are cut
  // to the same stored prefix, so the query is scored exactly like the
  // indexed vectors.
  if (std::string err = vectorType.inputError(queryVec); !err.empty()) {
    throw std::runtime_error(std::format(
      "KnnQuery: query vector for field '{}': {}", field, err));
  }
  queryVec = queryVec.first(vectorType.storedSize(queryVec.size()));
  if (vectorType.metric() == VectorFieldType::METRIC_COSINE) {
    // No direction to compare (possibly only after truncation): every
    // candidate would score 0.
    double normSq = 0.0;
    for (float x : queryVec) normSq += (double)x * (double)x;
    if (normSq <= VectorFieldType::MIN_COSINE_NORM_SQ) {
      throw std::runtime_error(std::format(
        "KnnQuery: cosine query vector for field '{}' has zero norm", field));
    }
  }

  int32_t k = knnQuery.k;
  if (k <= 0) {
    throw std::runtime_error(std::format("KnnQuery for field '{}' must have k > 0 (got {})", field, k));
  }
  // Engine-specific knobs arrive in per-engine sub-messages; an absent one
  // means "adaptive default" for every knob it carries.
  int32_t nprobe = 0;
  float minScanFraction = 0.0f;
  if (knnQuery.ivf.has_value()) {
    nprobe = knnQuery.ivf->nprobe;
    minScanFraction = knnQuery.ivf->min_scan_fraction;
    if (minScanFraction < 0.0f || minScanFraction > 1.0f) {
      throw std::runtime_error(std::format(
        "KnnQuery for field '{}' has ivf.min_scan_fraction {} outside [0,1]",
        field, minScanFraction));
    }
  }

  bool groups = knnQuery.unit == "groups";
  if (!knnQuery.unit.empty() && knnQuery.unit != "docs" && !groups) {
    throw std::runtime_error("knn.unit must be docs or groups");
  }
  if (groups && context.collapse == nullptr) {
    throw std::runtime_error("knn.unit groups requires an enclosing collapse"
        + (target.path.empty() ? std::string() : " in nested path '" + target.path + "'"));
  }
  std::optional<float> similarity = knnQuery.similarity;
  if (similarity.has_value()) {
    if (!std::isfinite(*similarity)) {
      throw std::runtime_error(std::format(
        "KnnQuery for field '{}' must have a finite similarity", field));
    }
    if (vectorType.metric() == VectorFieldType::METRIC_L2
        && *similarity < 0.0f) {
      throw std::runtime_error(std::format(
        "KnnQuery for l2 field '{}' must have similarity >= 0 (a maximum distance), got {}",
        field, *similarity));
    }
  }

  return pool.make<luxir::KnnQuery>(
    field, vectorType, queryVec, k, nprobe, knnQuery.refine_candidates,
    minScanFraction, knnQuery.exact, groups ? context.collapse : nullptr,
    similarity, context.fields.path().empty() ? std::string_view{} : api::build::arenaStr(pool, context.fields.path()),
    target.path.empty() ? std::string_view{} : api::build::arenaStr(pool, target.path), [&]() -> OwnershipRelation* {
      if (target.path == context.fields.path() || !context.view.owner()) return nullptr;
      auto& req = *context.view.owner();
      return &req.ownershipRelation(*req.pinView(target.path), *context.view.get());
    }());
}

template <class Clause>
std::span<Query*> ProtobufQueryParser::parseQueryList(std::span<const Clause> queries, StepSlot steps) {
  if (queries.empty()) return {};
  auto out = pool.make_span<Query*>(queries.size());
  for (size_t i = 0; i < queries.size(); i++) {
    out[i] = parse(queries[i], steps);
  }
  return out;
}

template <class Clauses>
luxir::Query* ProtobufQueryParser::parseBoolean(const Clauses& booleanQuery, StepSlot steps) {
  int minMatch = booleanQuery.min_match;
  if (minMatch < 0) {
    throw std::runtime_error(std::format("BooleanQuery min_match must not be negative (got {})", minMatch));
  }
  if (minMatch >= 1) {
    if (booleanQuery.optional.empty()) {
      throw std::runtime_error("BooleanQuery min_match needs optional clauses to apply to");
    }
    // Asking for more matches than there are clauses just means "all of them".
    if (minMatch > (int)booleanQuery.optional.size()) {
      minMatch = (int)booleanQuery.optional.size();
    }
  }
  auto required = parseQueryList(booleanQuery.required, minMatch == 0 ? steps : StepSlot{});
  auto optional = parseQueryList(booleanQuery.optional);
  if constexpr (std::same_as<Clauses, SimpleQueryClauses>) {
    auto omitted = std::ranges::find_if(required, [](const Query* query) {
      return query->getKind() == QueryKind::TYPO && static_cast<const TypoQuery&>(*query).omitEntirely();
    });
    if (omitted != required.end()) {
      auto scoring = pool.make_span<Query*>(optional.size() + 1);
      std::ranges::copy(optional, scoring.begin());
      scoring.back() = *omitted;
      optional = scoring;
      std::move(omitted + 1, required.end(), omitted);
      required = required.first(required.size() - 1);
    }
  }
  auto previousProhibited = context.prohibited;
  auto* boxes = std::exchange(context.boxes, nullptr);
  auto restoreBoxes = scope_guard([&]() noexcept { context.boxes = boxes; });
  auto prohibited = [&] {
    context.prohibited = true;
    auto restore = scope_guard([&]() noexcept { context.prohibited = previousProhibited; });
    return parseQueryList(booleanQuery.prohibited);
  }();
  auto filter = parseQueryList(booleanQuery.filter);
  return pool.make<luxir::BooleanQuery>(required, optional, prohibited, filter, minMatch);
}

struct ProtobufQueryParser::JoinSource {
  Query::PlanningContext* planning;
  RowRelation* relation;
};

luxir::Query* ProtobufQueryParser::parse(const SimpleQueryNode& node, StepSlot steps) {
  bool here = !node.path || *node.path == context.fields.path();
  auto lower = [&](const JoinSource* join = nullptr) -> Query* {
    if (node.clauses) return parseBoolean(*node.clauses, {});
    if (node.unit) return parse(*node.unit);
    if (node.readings) return parseReadings(*node.readings, join);
    if (node.quote) {
      const auto& quote = *node.quote;
      QueryBuilder builder(pool, schema, context.coerceContext, context.opName, context.warnings,
                           &context.fields, context.view.get());
      builder.useAnalyzer(queryAnalyzer(quote.analyzer));
      auto clauses = pool.make_span<Query*>(quote.fields.size());
      auto weights = pool.make_span<float>(clauses.size());
      for (size_t i = 0; i < clauses.size(); i++) {
        const auto& field = quote.fields[i];
        clauses[i] = field.exact ? parse(*field.exact)
            : builder.createOpenPhrasePrefix(field.name, quote.text, field.prefixLengthWeight);
        weights[i] = field.weight;
      }
      if (clauses.empty()) return builder.matchNoDocs();
      if (auto* word = PhrasePrefixQuery::mergeOpenWords(pool, clauses, weights, quote.tie)) return word;
      for (size_t i = 0; i < clauses.size(); i++) {
        if (weights[i] != 1.0f) clauses[i] = pool.make<luxir::BoostQuery>(clauses[i], weights[i]);
      }
      return luxir::DisMaxQuery::make(pool, clauses, quote.tie);
    }
    const auto& [typed, minMatch, tie, layout, proximity, minRemaining, phrases] = *node.words;
    if (proximity && layout && context.fields.explains()) {
      if (auto* reader = context.view.get()) TypoQuery::noteProximity(context.fields, *reader, typed, *proximity);
    }
    const auto* scoring = layout ? proximity : nullptr;
    Query* words = relaxing ? relaxing->add(typed, tie, minMatch, minRemaining, layout, scoring)
                            : pool.make<TypoQuery>(typed, tie, minMatch, 0, nullptr, layout, scoring);
    if (phrases.empty()) return words;
    auto clauses = pool.make_span<Query*>(typed.fields.size());
    for (size_t i = 0; i < clauses.size(); ++i) {
      const auto& field = typed.fields[i];
      const auto& phrase = phrases[(size_t)field.group];
      auto terms = pool.copy_span(phrase.terms);
      Query* exact = pool.make<PhraseQuery>(field.name, terms, phrase.positions);
      clauses[i] = phrase.unfinished
          ? pool.make<PhrasePrefixQuery>(field.name, terms.first(terms.size() - 1), phrase.positions,
                terms.back(), 0, 0, PhraseAnchors{}, std::string_view{}, exact)
          : exact;
    }
    words->planQuietly();
    if (here && steps.list && context.list && context.list->query
        && std::holds_alternative<api::InstantQuery>(context.list->query->kind)) {
      steps.list->openQuote = {words, node.words};
    }
    auto* predicate = DisMaxQuery::make(pool, clauses, 1.0f);
    auto required = pool.make_span<Query*>(1);
    auto filters = pool.make_span<Query*>(1);
    required.front() = words;
    filters.front() = predicate;
    return pool.make<BooleanQuery>(required, std::span<Query*>{}, std::span<Query*>{}, filters);
  };
  return here ? lower() : inPath(*node.path, {RowReduction::MAXIMUM}, lower);
}

static float tieOf(std::optional<float> tie, std::string_view label, float defaultValue) {
  float value = tie.value_or(defaultValue);
  if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
    throw std::runtime_error(std::format(
        "{} 'tie' must be finite and in [0, 1] (got {})", label, value));
  }
  return value;
}

// The words that are optional between their neighbors.
static std::optional<std::span<const std::string_view>> optionalBetween(const std::optional<api::ArrStr>& settings,
                                                                       std::string_view query) {
  if (!settings) return std::nullopt;
  for (auto entry : settings->v) {
    if (entry.empty() || entry.find_first_of(" \t\r\n") != std::string_view::npos) {
      throw RequestError(std::format("{} 'optional_between' got '{}'. Write each entry as one word, such as 'and'.", query, entry));
    }
  }
  return settings->v;
}

// A field can opt into correction even when the query's default is off. Returns whether
// letter corrections and spacing are both on, for the query or for any of its fields.
template <class Request>
bool setTypoOptions(SimpleQueryOptions& options, const Request& request, bool defaultsOn) {
  FieldTypoOptions fields{{{.off = !defaultsOn}}, request.spacing, defaultsOn};
  fields.defaults = fields.resolve(request.typos ? &*request.typos : nullptr, {}, options.query);
  const auto& defaults = fields.defaults;
  bool corrects = !defaults.corrections.off;
  bool spaces = !defaults.corrections.spacingOff;
  for (const auto& f : request.fields) {
    if (f.typos || f.spacing) {
      auto policy = fields.resolve(f.typos ? &*f.typos : nullptr, f.spacing, options.query);
      corrects |= !policy.corrections.off;
      spaces |= !policy.corrections.spacingOff;
    }
  }
  options.fieldTypos = fields;
  options.optionalBetween = optionalBetween(request.optional_between, options.query);
  options.words.emplace().corrections = defaults.corrections;
  return corrects && spaces;
}

static std::optional<TypedProximity> proximityOptions(const std::optional<api::Proximity>& settings,
                                                      std::string_view query, bool enabled) {
  if (!settings) return enabled ? std::optional(TypedProximity{}) : std::nullopt;
  const auto& p = *settings;
  if (p.off && (p.weight || p.start || p.whole || p.missing)) {
    throw RequestError(std::format("{} 'proximity' takes 'off' or settings, not both", query));
  }
  for (auto value : {p.start, p.whole}) {
    if (value && !(*value >= 0.0f && *value <= 1.0f)) {
      throw RequestError(std::format("{} 'proximity' start and whole must be in [0, 1]", query));
    }
  }
  float weight = p.weight.value_or(1.0f);
  if (!std::isfinite(weight) || weight < 0.0f) {
    throw RequestError(std::format("{} 'proximity' weight must be finite and >= 0", query));
  }
  if (p.off || weight == 0.0f) return std::nullopt;
  return TypedProximity{.weight = weight, .start = p.start, .whole = p.whole,
                        .missing = p.missing.value_or(TypedProximity{}.missing)};
}

// Envelope validation errors freely: the never-fails contract covers the
// STRING q, not the request shape (request-shape errors are
// author-controlled and deterministic).
template <class Request>
SimpleQueryOptions ProtobufQueryParser::typedOptions(const Request& request, std::string_view query) {
  if (request.fields.empty()) {
    throw std::runtime_error(std::format(
        "{} requires a non-empty 'fields' list (the fields bare words search)", query));
  }
  // The parser is schema-aware (arm selection by FieldType; analysis still
  // happens at build).
  SimpleQueryOptions options(context.coerceContext);
  options.query = query;
  if constexpr (std::is_same_v<Request, api::InstantQuery>) options.instantFields = request.fields;
  else options.fields = request.fields;
  options.schema = &schema;
  options.fieldResolver = &context.fields;
  options.proximity = proximityOptions(request.proximity, query,
      std::is_same_v<Request, api::InstantQuery>);
  options.reader = context.view.get();
  if (auto* req = context.view.owner()) {
    options.multiTermLimits = &req->multiTermBudget.getLimits();
    if (req->checkingSettings && request.q.value_or(std::string_view{}).empty()) {
      throw RequestError(std::format("This {} needs its own q. Only a box that is the whole query of a list takes "
                                     "its text from the request.", query));
    }
  }
  options.qualifiers = request.qualifiers;
  options.operator_ = request.operator_;
  options.analyzer = request.analyzer.value_or(std::string_view{});
  queryAnalyzer(options.analyzer);  // an unknown name is an error even with no TEXT clause
  options.min_prefix_length = context.minLiteralPrefix;
  return options;
}

luxir::Query* ProtobufQueryParser::parseSimpleQuery(const luxir::api::SimpleQuery& sq, StepSlot steps) {
  SimpleQueryOptions options = typedOptions(sq, "simple_query");
  auto minMatch = sq.min_match.value_or(0);
  if (minMatch < 0) {
    throw std::runtime_error("simple_query 'min_match' must not be negative");
  }
  // Applied by the lowering, where user clauses are distinguishable from
  // per-field expansion.
  options.min_match = minMatch;
  options.excluded = context.prohibited;
  setTypoOptions(options, sq, false);

  TypedBox box{.required = steps.required};
  Query* typed = parseTyped(lowerTyped(sq.q.value_or(std::string_view{}), options), &box, false);
  if (context.boxes) context.boxes->push_back(box);
  if (typed) return typed;
  // nothing parsed (e.g. all-whitespace q)
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields);
  return builder.matchNoDocs();
}

// `ordered`: a query that can change letters and spacing pays no less for letters.
static void setInstantFactors(SimpleQueryOptions& options, const api::InstantFactors& settings, bool ordered) {
  using Factors = TypedWords::Factors;
  auto& factors = options.words->factors;
  auto discount = [](double value, std::string_view name, std::string_view toggle) {
    if (value == 0.0) throw RequestError(std::format("factors.{} is zero. Use {}.", name, toggle));
    if (!(value > 0.0 && value <= 1.0 && (float)value > 0.0f)) {
      throw RequestError(std::format("Write factors.{} as a positive number at most 1, such as 0.5.", name));
    }
    return (float)value;
  };
  double typos = settings.typos.value_or(Factors::DEFAULT_TYPOS);
  double spacing = settings.spacing.value_or(Factors::DEFAULT_SPACING);
  factors.readings[(size_t)Reading::CORRECTED] = discount(typos, "typos", "\"typos\": false");
  factors.readings[(size_t)Reading::SPACING] = discount(spacing, "spacing", "\"spacing\": false");
  if (typos > spacing) {
    auto shown = [](double value, bool given) { return std::format("{}{}", value, given ? "" : ", the default"); };
    auto message = std::format("factors.typos ({}) exceeds factors.spacing ({}). Set typos to at most {}, raise "
                               "spacing to at least {}, or turn one of them off.",
                               shown(typos, settings.typos.has_value()), shown(spacing, settings.spacing.has_value()),
                               spacing, typos);
    if (ordered) throw RequestError(std::move(message));
    options.factorOrderError = std::move(message);
  }
  if (settings.missing) {
    double missing = *settings.missing;
    factors.omissions[1] = discount(missing, "missing", "\"max_missing\": 0 in relax");
    factors.omissions[2] = (float)(missing * missing);
    if (factors.omissions[2] == 0.0f) {
      throw RequestError("factors.missing is too small to price two omissions. Use a larger number, such as 0.1.");
    }
  }
  if (settings.whole_word) {
    double whole = *settings.whole_word;
    if (!(whole >= 1.0 && whole <= std::numeric_limits<float>::max())) {
      throw RequestError("Write factors.whole_word as a finite score factor of at least 1. Use 1 for no extra credit.");
    }
    factors.wholeWord = (float)whole;
  }
  if (settings.synonyms) factors.synonyms = discount(*settings.synonyms, "synonyms", "\"synonyms\": []");
}

static const Synonyms* parseSynonyms(google::protobuf::Arena& arena, const Schema& schema, const api::Synonyms& wire) try {
  if (wire.entries.empty()) return nullptr;
  std::vector<Synonyms::Part> parts;
  std::vector<SynonymEntry> entries;
  auto flush = [&](size_t end) {
    if (entries.empty()) return;
    size_t first = end - entries.size();
    parts.push_back({.set = std::make_shared<SynonymSet>(std::exchange(entries, {}), first), .firstEntry = first});
  };
  for (size_t i = 0; i < wire.entries.size(); ++i) {
    const auto& entry = wire.entries[i];
    if (const auto* name = std::get_if<std::string_view>(&entry.kind)) {
      flush(i);
      auto set = schema.synonymSets.find(*name);
      if (set == schema.synonymSets.end()) throw RequestError(std::format("unknown synonym set '{}'", *name));
      parts.push_back({set->second, *name});
    } else entries.push_back(SynonymSet::readEntry(entry, i + 1));
  }
  flush(wire.entries.size());
  return arenaCreate<Synonyms>(arena, std::move(parts));
} catch (const RequestError& error) {
  throw RequestError(std::format("instant_query: {}", error.what()), error.code);
}

struct ProtobufQueryParser::InstantSettings {
  SimpleQueryOptions options;
  TypoQuery::Relax relax;
};

ProtobufQueryParser::InstantSettings ProtobufQueryParser::instantSettings(
    const luxir::api::InstantQuery& iq) {
  using Operator = luxir::api::Match_::Operator;
  SimpleQueryOptions options = typedOptions(iq, "instant_query");
  if (options.operator_ == Operator::OPERATOR_UNSPECIFIED) options.operator_ = Operator::AND;
  options.tie = tieOf(iq.tie, options.query, 0.0f);
  options.searchBox = true;
  options.excluded = context.prohibited;
  options.weighByOrder = true;
  options.hasPopularity = !iq.popularity.empty();
  if (iq.synonyms) options.synonyms = parseSynonyms(context.arena, schema, *iq.synonyms);
  if (iq.prefix && iq.prefix->length_weight) {
    throw RequestError("Set 'prefix.length_weight' on an instant_query field entry.");
  }
  auto text = iq.q.value_or(std::string_view{});
  if (iq.caret && *iq.caret < 0) throw RequestError("instant_query 'caret' must not be negative");
  options.valuePosition = iq.caret ? fuzzy_units::prefixBytes(text, *iq.caret) : text.size();
  if (!iq.prefix || !iq.prefix->off) {
    options.caret = options.valuePosition;
  }
  bool ordered = setTypoOptions(options, iq, true);
  if (iq.factors) setInstantFactors(options, *iq.factors, ordered);
  if (iq.prefix && iq.prefix->typos) {
    if (iq.prefix->off) {
      throw RequestError("Write 'prefix': false alone to finish every word, or set 'prefix.typos' to keep completing.");
    }
    using Wire = api::InstantPrefix::CaretTypos;
    switch (*iq.prefix->typos) {
      case Wire::ALL: break;
      case Wire::WHOLE: options.words->correctBeginnings = false; break;
      case Wire::NONE: options.noEditAtCaret = true; break;
      default: throw RequestError("Write 'prefix.typos' as true, 'whole', or false.");
    }
  }
  TypoQuery::Relax relax;
  if (iq.relax) {
    const auto& settings = *iq.relax;
    auto threshold = [](const auto& wire, std::string_view key, ListStep::Threshold fallback) -> ListStep::Threshold {
      if (!wire) return fallback;
      if (auto* count = std::get_if<int64_t>(&wire->kind)) return *count;
      if (auto* always = std::get_if<bool>(&wire->kind); always && *always) return std::nullopt;
      throw RequestError(std::format("Write 'relax.{}' as a count or 'always'.", key));
    };
    if (settings.off && (settings.typos_below || settings.missing_below || settings.max_missing || settings.drop)) {
      throw RequestError("Write 'relax': false by itself to keep the first step.");
    }
    relax.typosBelow = settings.off ? ListStep::Threshold{0}
        : threshold(settings.typos_below, "typos_below", relax.typosBelow);
    relax.missingBelow = settings.off ? ListStep::Threshold{0}
        : threshold(settings.missing_below, "missing_below", relax.missingBelow);
    relax.maxMissing = settings.max_missing.value_or(relax.maxMissing);
    using Wire = api::Relax::Drop;
    using Drop = TypoQuery::Relax::Drop;
    switch (settings.drop.value_or(Wire::ANY)) {
      case Wire::ANY: relax.drop = Drop::ANY; break;
      case Wire::LAST: relax.drop = Drop::LAST; break;
      case Wire::FIRST: relax.drop = Drop::FIRST; break;
      default: throw RequestError("Write 'relax.drop' as 'any', 'last', or 'first'.");
    }
  }
  return {std::move(options), relax};
}

luxir::Query* ProtobufQueryParser::parseInstantQuery(const luxir::api::InstantQuery& iq, StepSlot steps) {
  auto [options, relax] = instantSettings(iq);
  options.caretAsBeginning = steps.list && steps.required && steps.list->caretBeginning;
  if (iq.relax && (relax.typosBelow != 0 || (relax.missingBelow != 0 && relax.maxMissing != 0)) && !steps.list) {
    throw RequestError(std::format("instant_query 'relax' cannot be on here: {}. Leave 'relax' out to allow every "
                                   "correction, or write 'relax': false to correct only words that are nowhere.",
                                   steps.fixed));
  }
  if (iq.popularity.size() > 1) throw RequestError("instant_query takes only one 'popularity' for now");
  std::string factors = iq.popularity.empty() ? std::string{} : parsePopularity(iq.popularity.front());
  if (!iq.recency.empty()) {
    int64_t now = context.coerceContext.dateMathNowEpochMillis.value_or(currentEpochMillis());
    for (const auto& recency : iq.recency) {
      std::string factor = parseRecency(recency, now);
      if (factor.empty()) continue;
      if (!factors.empty()) factors += " * ";
      factors += factor;
    }
  }
  ValueProgram* rescore = factors.empty() ? nullptr
      : parseScore(api::build::arenaStr(pool, std::format("score * ({})", factors)));

  TypedBox box{.instant = true, .required = steps.required};
  int32_t takers = steps.list ? steps.list->takers : 0;
  Query* query = TypoSteps::build(context, steps, options.query, relax, [&](TypoSteps& queries) -> Query* {
    // Who types has not asked for a syntax, so nothing here adds a warning, now or
    // when the query is planned.
    auto* warnings = std::exchange(context.warnings, nullptr);
    relaxing = &queries;
    auto restore = scope_guard([&]() noexcept {
      context.warnings = warnings;
      relaxing = nullptr;
    });
    auto* typed = parseTyped(lowerTyped(iq.q.value_or(std::string_view{}), options), &box, true, steps);
    if (!typed) return pool.make<luxir::AllQuery>();
    typed->planQuietly();
    // Filters and exclusions alone score 0, so multiplying could not order them.
    auto profile = luxir::scoreProfile(*typed);
    bool scoresNothing = profile.kind != Query::ScoreProfile::Kind::VARIABLE && profile.value == 0.0f;
    return scoresNothing ? pool.make<luxir::ConstantScoreQuery>(typed, 1.0f) : typed;
  });
  if (box.caretValue && (!steps.list || !steps.required || !context.boxes)) {
    context.fields.note(std::format("op {}: the caret value uses the index-wide reading: {}", context.opName, steps.fixed));
  }
  if (context.boxes) {
    box.relaxes = steps.list && steps.list->takers > takers;
    context.boxes->push_back(box);
  }
  if (rescore && steps.list && steps.list->openQuote.words) {
    auto& words = steps.list->openQuote.words;
    words = rescored(words, rescore);
  }
  return rescore ? rescored(query, rescore) : query;
}

TypedFacetQuery ProtobufQueryParser::parseTypedFacet(const luxir::api::InstantQuery& iq) {
  auto [options, relax] = instantSettings(iq);
  options.hasPopularity = false;
  options.facetCaret = options.valuePosition;
  auto input = lowerTyped(iq.q.value_or(std::string_view{}), options);
  if (!input.facet) return {};
  relax.typosBelow.reset();
  relax.missingBelow = 0;
  auto* query = TypoSteps::build(context, {}, options.query, relax, [&](TypoSteps& typed) {
    relaxing = &typed;
    auto restore = scope_guard([&]() noexcept { relaxing = nullptr; });
    auto* query = parseTyped(input, nullptr, true);
    return query ? query : pool.make<AllQuery>();
  });
  query->planQuietly();
  return {query, input.facet->typed, api::build::arenaStr(pool, input.facet->field), input.facet->prefix};
}

// The query for typed text, or null if nothing in it says what to search for.
//
// What was typed does not draw on what the request has left, or parentheses
// that a user types would fail a request, depending on the queries around it.
// That is safe: its nesting is bounded, and as it holds no query of its own
// kind, a path from the root of the request gets this allowance at most once.
SimpleQueryResult ProtobufQueryParser::lowerTyped(std::string_view q, const SimpleQueryOptions& options) {
  auto* req = context.view.owner();
  auto* view = context.view.get();
  if (!req || !view || options.excluded || std::ranges::none_of(options.qualifiers, [&](const auto& entry) {
        return entry.second.greedy.value_or(options.searchBox);
      })) {
    return luxir::parseSimpleQuery(q, options, pool, options.facetCaret ? std::nullopt : options.caret);
  }
  const void* fields = options.searchBox ? static_cast<const void*>(options.instantFields.data()) : options.fields.data();
  auto key = SearchRequest::GreedyInputKey{q, options.qualifiers.data(), fields, view, options.caret,
                                          options.valuePosition, options.min_prefix_length, options.searchBox};
  auto kept = req->greedyInputs.find(key);
  auto resolve = [&](std::span<GreedyQualifierRun> runs, GreedyNearestFields nearestFields) { resolveGreedy(runs, nearestFields); };
  auto save = [&](SimpleQueryInput&& input) { req->greedyInputs.emplace(key, std::move(input)); };
  GreedyQualifierReads greedy{kept == req->greedyInputs.end() ? nullptr : &kept->second, resolve, save};
  return luxir::parseSimpleQuery(q, options, pool, options.caret, &greedy);
}

void ProtobufQueryParser::resolveGreedy(std::span<GreedyQualifierRun> runs, GreedyNearestFields nearestFields) {
  using Reading = api::TypedValue::Reading;
  auto& req = *context.view.owner();
  auto& planning = *req.createPlanningContext(*context.view.get());
  struct Source {
    Query::PlanningContext* planning;
    Query::Context* context = nullptr;
  };
  std::map<std::string_view, Source> sources{{planning.topReader.path(), {&planning}}};
  for (const auto& run : runs) for (const auto& cut : run.cuts) for (const auto& f : cut.fields) {
    // The candidate's row joins must be registered while the request is being built.
    if (auto [entry, fresh] = sources.try_emplace(f.target->path); fresh) {
      entry->second.planning = joinSource(*req.pinView(f.target->path), planning.topReader).planning;
    }
  }
  auto scoped = [&](const ResolvedFieldHandle& field) -> Query::Context& {
    auto& source = sources.at(field.path);
    if (!source.context) source.context = Query::Context::create(&req.arena, *source.planning);
    return *source.context;
  };
  QueryBuilder builder(pool, schema, context.coerceContext, context.opName, nullptr, &context.fields);
  auto termInfo = [&](const GreedyQualifierField& f) {
    auto& read = scoped(*f.target);
    auto* info = read.getCachedFieldInfo(f.target->physicalName);
    return info ? read.getCachedTerminfo(*info, f.term, TERM_STATS) : nullptr;
  };
  auto caseQuery = [&](const GreedyQualifierField& f, std::string_view text) {
    return builder.createMatchQuery(*f.target, text, QueryBuilder::Operator::AND, 0, 1.0f, true);
  };
  auto frequency = [&](const GreedyQualifierCut& cut, bool beginning) -> std::optional<int64_t> {
    int64_t total = 0;
    for (const auto& f : cut.fields) {
      if (beginning && !f.prefix) continue;
      auto* query = beginning ? builder.createPrefixQuery(*f.target, cut.text, 0, f.caseless)
          : f.caseless ? caseQuery(f, cut.text) : nullptr;
      int64_t freq = 0;
      if (auto* expansion = dynamic_cast<MultiTermQuery*>(query)) {
        auto handle = expansion->declareFrequency(scoped(*f.target));
        if (!PrefixFrequency::collect(std::span(&handle, 1))) return std::nullopt;
        freq = handle.statistics().sum;
      } else if (!query || query->getKind() == QueryKind::TERM) {
        if (auto* info = termInfo(f)) freq = info->termStats.docFreq;
      }
      if (__builtin_add_overflow(total, freq, &total)) throw std::overflow_error("value docFreq exceeds int64");
    }
    return total;
  };
  auto wholeReading = [&](const GreedyQualifierCut& cut) -> FirstFoundReading {
    Signal::emit("firstFoundDictionaryLookup");
    for (const auto& f : cut.fields) if (termInfo(f)) return {Reading::AS_TYPED};
    RequestMemResource memory(planning.memoryTracker, {}, "typed case variants");
    std::pmr::set<std::pmr::string, std::less<>> names(&memory);
    try {
      for (const auto& f : cut.fields) if (f.caseless) {
        auto* query = caseQuery(f, cut.text);
        if (FirstFoundQuery::hasAlternateCase(*query)) {
          auto& expansion = static_cast<MultiTermQuery&>(*query);
          expansion.findsAnyTerm(scoped(*f.target), [&](std::string_view term) { names.emplace(term); });
        }
      }
    } catch (const ResourceExhaustedError& error) {
      if (!MultiTermBudget::isLimit(error)) throw;
      return {Reading::LIMITED};
    }
    if (names.empty()) return {Reading::NOT_FOUND};
    return {Reading::OTHER_CASE, {std::vector<std::string>(names.begin(), names.end())}};
  };
  auto prefixWitness = [&](const GreedyQualifierCut& cut, const GreedyQualifierField& field) -> std::optional<bool> {
    if (!field.caseless || !field.target->fieldType->supports(FieldType::PREFIX)) return std::nullopt;
    Query* prefix = nullptr;
    try {
      prefix = builder.createPrefixQuery(*field.target, cut.text, 0, true);
    } catch (const ResourceExhaustedError&) {
      throw;
    } catch (const std::runtime_error&) {
      return std::nullopt;
    }
    auto* expansion = dynamic_cast<MultiTermQuery*>(prefix);
    if (!expansion) return std::nullopt;
    Signal::emit("greedyQualifierPrefixLookup");
    return expansion->termWitness(scoped(*field.target));
  };
  req.lexicalReads([&](ReadDeclarer& reads) {
    for (const auto& run : runs) for (const auto& cut : run.cuts) if (cut.whole) {
      for (const auto& f : cut.fields) reads.term(*sources.at(f.target->path).planning, f.target->physicalName, f.term, TERM_STATS);
    }
  }, [&] {
    for (auto& run : runs) {
      std::vector<bool> possible(run.cuts.size(), true);
      bool caretHasPrefix = false;
      // With a scan limit even an unsuccessful case lookup can spend part of
      // the allowance. Keep those lookups in their original order.
      if (req.multiTermBudget.getLimits().maxTermsExamined == 0) {
        boost::container::small_vector<GreedyQualifierField, 8> absent;
        for (size_t j = 0; j < run.cuts.size(); ++j) {
          const auto& cut = run.cuts[j];
          if (cut.whole && cut.after == run.first + 1) continue;
          possible[j] = std::ranges::any_of(cut.fields, [&](const auto& f) {
            if (!f.caseless || !f.target->fieldType->supports(FieldType::PREFIX)) return true;
            if (std::ranges::any_of(absent, [&](const auto& bound) {
                  return f.target == bound.target && f.term.starts_with(bound.term);
                })) return false;
            if (f.target->fieldType->longTerms == TermPolicy::HASH128
                && f.term.size() > PackedTerm::HASH128_PREFIX_LEN - 3) return true;
            auto witness = prefixWitness(cut, f);
            if (witness.value_or(false) && cut.caretWord) caretHasPrefix = true;
            if (witness.value_or(true)) return true;
            absent.push_back(f);
            return false;
          });
        }
      }
      std::optional<size_t> whole;
      bool wholeRefused = false;
      FirstFoundReading wholeValue(Reading::NOT_FOUND);
      for (size_t j = run.cuts.size(); j-- > 0;) {
        if (!possible[j] || !run.cuts[j].whole) continue;
        auto reading = wholeReading(run.cuts[j]);
        wholeRefused |= reading.kind == Reading::LIMITED;
        if (reading.kind == Reading::AS_TYPED || reading.kind == Reading::OTHER_CASE) {
          whole = j;
          wholeValue = std::move(reading);
          break;
        }
      }
      std::optional<int64_t> minimum = whole ? std::nullopt : std::optional<int64_t>(0);
      auto beatsWhole = [&](int64_t docFreq) {
        if (!minimum) minimum = frequency(run.cuts[*whole], false);
        return minimum && docFreq > *minimum;
      };
      for (size_t j = run.cuts.size(); j > (whole ? *whole + 1 : 0);) {
        const auto& cut = run.cuts[--j];
        if (!possible[j] || !cut.caretBeginning) continue;
        auto count = frequency(cut, true);
        if (count && *count > 0 && beatsWhole(*count)) {
          run.chosen = j;
          run.beginning = true;
          run.reading = arenaCreate<FirstFoundReading>(req.arena, Reading::BEGINNING);
          break;
        }
      }
      if (!run.chosen && run.correctable && !wholeRefused) {
        auto fields = nearestFields.get(run, whole);
        auto& budget = *planning.limits.multiTermBudget;
        auto head = [&](size_t j) { return run.cuts[j].after == run.first + 1; };
        auto competes = [&](size_t j) {
          const auto& cut = run.cuts[j];
          if (!cut.caretWord || !possible[j]) return true;
          if (caretHasPrefix) return false;
          for (const auto& field : cut.fields) {
            auto hasPrefix = prefixWitness(cut, field);
            if (!hasPrefix && budget.remainingTerms() == 0) budget.throwTermsExamined("typed qualifier beginning");
            if (hasPrefix.value_or(true)) return false;
          }
          return true;
        };
        int64_t before = budget.termsExamined();
        try {
          bool longer = std::ranges::any_of(fields, [&](const auto& field) {
            return std::ranges::any_of(field.ends, [&](const auto& end) { return end.eligible && !head(end.cut); });
          });
          if (longer) {
            std::vector<NearestScore> scores(run.cuts.size());
            std::optional<size_t> first;
            for (auto& field : fields) {
              FirstFoundQuery::scanNearest(field, *sources.at(field.target->path).planning, req.arena);
              for (const auto& end : field.ends) if (end.eligible) {
                if (head(end.cut)) first = end.cut;
                if (end.hit) scores[end.cut].add(*end.hit);
              }
            }
            std::optional<size_t> best;
            for (size_t j = 0; j < scores.size(); ++j) {
              const auto& score = scores[j];
              if (score.edits > 2 || (best && score.edits > scores[*best].edits)) continue;
              if (!competes(j)) continue;
              if (beatsWhole(score.docFreq)) best = j;
              if (!minimum) break;
            }
            if (best && FirstFoundQuery::admitNearest(scores[*best], budget)) {
              FirstFoundReading reading(Reading::NEAREST);
              static_cast<NearestScore&>(reading) = scores[*best];
              boost::container::small_vector<SimpleQueryNearestField, 8> nearest;
              for (const auto& field : fields) for (const auto& end : field.ends) {
                if (end.cut != *best || !end.eligible) continue;
                nearest.push_back(end.pattern);
                auto& terms = reading.matches.emplace_back();
                if (end.hit && end.hit->edits == reading.edits) terms = end.hit->terms;
              }
              run.reading = arenaCreate<FirstFoundReading>(req.arena, std::move(reading));
              if (!head(*best)) {
                run.chosen = best;
                std::ranges::copy(nearest, api::build::allocArray(run.nearest, nearest.size(), pool));
              }
            } else if (first && scores[*first].edits > 2) {
              run.reading = arenaCreate<FirstFoundReading>(req.arena, Reading::NOT_FOUND);
            }
          }
        } catch (const ResourceExhaustedError& error) {
          if (!MultiTermBudget::isLimit(error)) throw;
          budget.refundExamined(budget.termsExamined() - before);
        }
      }
      if (!run.chosen && whole) {
        const auto& cut = run.cuts[*whole];
        if (cut.after > run.first + 1) run.chosen = whole;
        run.reading = arenaCreate<FirstFoundReading>(req.arena, std::move(wholeValue));
      }
      if (context.fields.explains()) {
        std::string note = std::format("op {}: qualifier runs", context.opName);
        for (const auto& cut : run.cuts) std::format_to(std::back_inserter(note), " '{}'", cut.text);
        if (run.chosen) std::format_to(std::back_inserter(note), "; chose '{}'{}", run.cuts[*run.chosen].text,
                                       run.beginning ? " as a beginning" : "");
        else note += "; kept the first word";
        context.fields.note(std::move(note));
      }
    }
  });
}

Query* ProtobufQueryParser::parseTyped(const SimpleQueryResult& result, TypedBox* box, bool searchBox,
                                       StepSlot steps) {
  if (box) {
    box->values = result.values;
    box->caretValue = result.caretValue;
    box->joinedValues = result.joinedValues;
  }
  for (const auto& w : result.warnings) context.warn(w.code, w.message);
  if (!result.root || (result.silent && searchBox)) return nullptr;
  int left = std::exchange(context.nestingBudget, SIMPLE_QUERY_UNIT_NESTING);
  auto restore = scope_guard([&]() noexcept { context.nestingBudget = left; });
  std::span<FirstFoundQuery*> choices;
  if (box && std::ranges::any_of(result.values, [](const api::TypedValue& v) {
        return v.reading == api::TypedValue::Reading::AS_TYPED;
      })) {
    choices = pool.make_span<FirstFoundQuery*>(result.values.size());
    std::ranges::fill(choices, nullptr);
  }
  if (box) box->choices = choices;
  auto previous = std::exchange(typedChoices, choices);
  auto restoreChoices = scope_guard([&]() noexcept { typedChoices = previous; });
  auto* query = parse(result.root, steps);
  if (box) box->query = query;
  return query;
}

ProtobufQueryParser::JoinSource ProtobufQueryParser::joinSource(IndexReader& source, IndexReader& destination) {
  auto& req = *context.view.owner();
  auto& relation = req.ownershipRelation(source, destination);
  return {req.createPlanningContext(source), &relation};
}

Query* ProtobufQueryParser::parseReadings(const SimpleQueryReadings& readings, const JoinSource* rowSource) {
  using Kind = FirstFoundQuery::Kind;
  auto* exact = parse(*readings.exact);
  auto* req = context.view.owner();
  if (!req || !context.view.get()) return exact;
  boost::container::small_vector<FirstFoundQuery::Arm, 3> arms;
  arms.push_back({exact, Kind::AS_TYPED});
  if (readings.otherCase) {
    auto* otherCase = parse(*readings.otherCase);
    if (FirstFoundQuery::hasAlternateCase(*otherCase)) arms.push_back({otherCase, Kind::OTHER_CASE});
  }
  if (readings.beginning) arms.push_back({parse(*readings.beginning), Kind::BEGINNING});
  if (readings.limitedBeginning) arms.push_back({nullptr, Kind::LIMITED});
  if (readings.beginningFirst) std::rotate(arms.begin(), arms.end() - 1, arms.end());
  if (arms.size() == 1 && readings.nearest.empty()) return exact;

  auto nearest = pool.make_span<FirstFoundQuery::NearestField>(readings.nearest.size());
  std::ranges::transform(readings.nearest, nearest.begin(), [&](const auto& f) {
    const auto& target = context.fields.resolve(f.name, OpClass::SEARCH, context.opName);
    FirstFoundQuery::NearestField field{f};
    field.name = api::build::arenaStr(pool, target.physicalName);
    if (target.path != context.fields.path()) {
      auto join = joinSource(*req->pinView(target.path), *context.view.get());
      field.source = join.planning;
      field.relation = join.relation;
    }
    return field;
  });
  auto* choice = pool.make<FirstFoundQuery>(pool.copy_span(std::span(arms.data(), arms.size())), nearest,
      req->multiTermBudget.getLimits(), rowSource ? rowSource->planning : nullptr, readings.nearestReading);
  if (!typedChoices.empty()) typedChoices[readings.value] = choice;
  return choice;
}

// Parse the expr string into an api::Query subtree, splice that expansion
// over the expr arm in the request tree (both live in the request arena, so
// lifetimes are identical - and any later serialization of the request
// shows the canonical structured equivalent instead of the opaque string),
// then lower it through the same path as every other node.
luxir::Query* ProtobufQueryParser::parseExpr(
    const luxir::api::ExprQuery& exprQuery, const luxir::api::Query& node, StepSlot steps) {
  if (exprQuery.q.empty()) {
    throw std::runtime_error("expr requires a non-empty query string");
  }
  ExprOptions options;
  options.schema = &schema;
  options.view = &context.view;
  options.vars = context.view.vars();
  options.exactSources = &context.exactSources;
  options.nestingBudget = &context.nestingBudget;
  const luxir::api::Query* root = luxir::parseExpr(exprQuery.q, options, pool);
  const_cast<luxir::api::Query&>(node).kind = root->kind;
  return parse(*root, steps);
}

template <class Lower>
Query* ProtobufQueryParser::inPath(std::string_view path, RowReduction reduction, Lower&& lower) {
  auto* req = context.view.owner();
  if (!req || !context.view.get()) throw RequestError("to_parent requires a searched reader");
  auto& destination = context.view.reader();
  auto scope = context.view.scoped(path);
  auto& source = context.view.reader();
  auto join = joinSource(*source, *destination);
  auto* collapse = std::exchange(context.collapse, nullptr);
  auto* boxes = std::exchange(context.boxes, nullptr);
  auto restore = scope_guard([&]() noexcept {
    context.collapse = collapse;
    context.boxes = boxes;
  });
  auto* child = [&]() {
    if constexpr (std::invocable<Lower, const JoinSource*>) {
      return lower(&join);
    } else {
      return lower();
    }
  }();
  return child ? pool.make<ToParentQuery>(child, *join.planning, *join.relation, reduction) : nullptr;
}

template <class Leaf, class Lower>
Query* ProtobufQueryParser::parseLeaf(const Leaf& leaf, Lower&& lower) {
  constexpr auto op = [] {
    if constexpr (std::is_same_v<Leaf, api::RangeQuery> || std::is_same_v<Leaf, api::AnyOfQuery>) return OpClass::VALUE;
    else if constexpr (std::is_same_v<Leaf, api::ExistsQuery>) return OpClass::EXISTS;
    else if constexpr (std::is_same_v<Leaf, api::KnnQuery> || std::is_same_v<Leaf, api::SparseQuery>
        || std::is_same_v<Leaf, api::RankFeatureQuery>
        || std::is_same_v<Leaf, api::GeoBoxQuery> || std::is_same_v<Leaf, api::GeoDistanceQuery>
        || std::is_same_v<Leaf, api::GeoPolygonQuery>) return OpClass::PRIMARY;
    else return OpClass::SEARCH;
  }();
  const auto& target = context.fields.resolve(leaf.field, op, context.opName);
  if constexpr (std::is_same_v<Leaf, api::ExistsQuery>) {
    if (target.fieldType->type() == FieldType::NESTED) {
      return inPath(target.physicalName, {RowReduction::MAXIMUM}, [&] { return pool.make<AllQuery>(); });
    }
  }
  if constexpr (std::is_same_v<Leaf, api::KnnQuery>) return lower(target);
  if (target.path == context.fields.path()) return lower(target);
  return inPath(target.path, {RowReduction::MAXIMUM}, [&] { return lower(target); });
}

luxir::Query* ProtobufQueryParser::parseToParent(const luxir::api::ToParentQuery& query) {
  if (!query.query || std::holds_alternative<std::monostate>(query.query->kind)) {
    throw RequestError("to_parent requires a child query");
  }
  if (query.path.empty()) throw RequestError("to_parent requires a descendant path");
  RowReduction reduction{RowReduction::MAXIMUM};
  if (query.score.empty() || query.score == "max") {}
  else if (query.score == "none") reduction.kind = RowReduction::NONE;
  else if (query.score == "min") reduction.kind = RowReduction::MINIMUM;
  else if (query.score == "sum") reduction.kind = RowReduction::SUM;
  else if (query.score == "avg") reduction.kind = RowReduction::AVERAGE;
  else throw RequestError("to_parent score must be max, min, sum, avg or none");
  reduction.min = query.min_children.value_or(1);
  reduction.max = query.max_children.value_or(std::numeric_limits<int32_t>::max());
  if (reduction.min < 1) throw RequestError("to_parent min_children must be >= 1");
  if (reduction.max < reduction.min) throw RequestError("to_parent max_children must be >= min_children");
  const auto& path = context.fields.resolvePath(query.path);
  return inPath(path.physicalName, reduction, [&] { return parse(*query.query); });
}

luxir::Query* ProtobufQueryParser::parseConstantScore(
    const luxir::api::ConstantScoreQuery& constantScoreQuery, StepSlot steps) {
  if (!constantScoreQuery.query.has_value() ||
      constantScoreQuery.query->kind.index() == 0) {
    throw std::runtime_error("ConstantScoreQuery requires a child query");
  }
  float score = constantScoreQuery.score.has_value() ? *constantScoreQuery.score : 1.0f;
  return pool.make<luxir::ConstantScoreQuery>(parse(*constantScoreQuery.query, steps), score);
}

luxir::Query* ProtobufQueryParser::parseBoost(const luxir::api::BoostQuery& boostQuery, StepSlot steps) {
  if (!boostQuery.query.has_value() || boostQuery.query->kind.index() == 0) {
    throw std::runtime_error("BoostQuery requires a child query");
  }
  float boost = boostQuery.boost.has_value() ? *boostQuery.boost : 1.0f;
  if (!std::isfinite(boost) || boost < 0.0f) {
    throw std::runtime_error(std::format(
      "BoostQuery boost must be finite and non-negative (got {})", boost));
  }
  return pool.make<luxir::BoostQuery>(parse(*boostQuery.query, steps), boost);
}

std::optional<float> ProtobufQueryParser::constantOutput(const ValueProgram& program) {
  if (!program.constantScalar.has_value()) {
    return std::nullopt;
  }
  const ValueResult& result = *program.constantScalar;
  constexpr double MAX_FLOAT = (double)std::numeric_limits<float>::max();
  if (result.type == ValueType::DOUBLE) {
    double value = result.doubleValue;
    if (!std::isfinite(value) || value < -MAX_FLOAT || value > MAX_FLOAT) {
      throw std::runtime_error(
          "RescoreQuery constant is outside the finite float score range");
    }
    return (float)value;
  }
  return (float)result.intValue;
}

bool ProtobufQueryParser::exactlyRepresented(const ValueResult& result, float value) {
  if (result.type == ValueType::DOUBLE) return (double)value == result.doubleValue;
  // Compare as integers: a double cannot hold every int64.
  return value >= -0x1p63f && value < 0x1p63f && std::trunc(value) == value
      && (int64_t)value == result.intValue;
}

luxir::Query* ProtobufQueryParser::parseRescore(const luxir::api::RescoreQuery& rescoreQuery, StepSlot steps) {
  if (!rescoreQuery.query.has_value()
      || rescoreQuery.query->kind.index() == 0) {
    throw std::runtime_error("RescoreQuery requires a child query");
  }
  if (rescoreQuery.expr.empty()) {
    throw std::runtime_error("RescoreQuery requires a non-empty expression");
  }
  ValueProgram* program = parseScore(rescoreQuery.expr);
  if (rescoreQuery.min_score.has_value()
      && !std::isfinite(*rescoreQuery.min_score)) {
    throw std::runtime_error("RescoreQuery min_score must be finite");
  }
  luxir::Query* query = rescored(parse(*rescoreQuery.query, steps), program);
  if (!rescoreQuery.min_score.has_value()) return query;
  return pool.make<luxir::MinScoreQuery>(query, *rescoreQuery.min_score);
}

ValueProgram* ProtobufQueryParser::parseScore(std::string_view expr) {
  ValueExprOptions options;
  options.view = &context.view;
  options.schema = &schema;
  options.fieldResolver = &context.fields;
  options.vars = context.view.vars();
  options.opName = context.opName;
  options.nestingBudget = &context.nestingBudget;
  ValueProgram* program =
      ValueExprParser(options, context.arena).parse(expr, NaturePolicy::NUMBER);
  ValueType rootType = program->root().type;
  if (valueArray(rootType) || rootType == ValueType::COLUMN_ONLY) {
    throw std::runtime_error(
        "RescoreQuery expression must produce a scalar numeric value");
  }
  return program;
}

luxir::Query* ProtobufQueryParser::rescored(Query* child, ValueProgram* program) {
  if (program->root().kind == ValueNodeKind::SCORE) return child;
  std::optional<float> constant = constantOutput(*program);
  if (constant.has_value() && exactlyRepresented(*program->constantScalar, *constant)) {
    return pool.make<luxir::ConstantScoreQuery>(child, *constant);
  }
  return pool.make<luxir::RescoreQuery>(child, program, constant);
}

namespace {

// Round-trip a double through the value parser, which treats a literal
// without a decimal point or exponent as an int64.
constexpr int factorDigits = std::numeric_limits<double>::max_digits10 - 1;

std::string factorColumn(std::string_view field) {
  std::string column = "col(\"";
  for (char c : field) {
    if (c == '"' || c == '\\') column += '\\';
    column += c;
  }
  column += "\")";
  return column;
}

int64_t recencyHalfLifeMillis(std::string_view halfLife) {
  if (halfLife.empty()) throw RequestError("instant_query recency requires a 'half_life'");
  constexpr int64_t second = 1000, minute = 60 * second, hour = 60 * minute, day = 24 * hour;
  int64_t unit = 0;
  switch (halfLife.back()) {
    case 's': unit = second; break;
    case 'm': unit = minute; break;
    case 'h': unit = hour; break;
    case 'd': unit = day; break;
    case 'w': unit = 7 * day; break;
    case 'y': unit = 365 * day; break;
    case 'M': throw RequestError("instant_query recency months have no fixed length. Use days.");
  }
  int64_t amount = 0;
  const char* end = halfLife.data() + halfLife.size() - 1;
  auto [ptr, ec] = std::from_chars(halfLife.data(), end, amount);
  if (unit == 0 || ec != std::errc{} || ptr != end || amount <= 0
      || amount > std::numeric_limits<int64_t>::max() / unit) {
    throw RequestError(std::format("instant_query recency 'half_life' must be a positive whole number "
                                   "followed by s, m, h, d, w or y and fit in milliseconds (got '{}')", halfLife));
  }
  return amount * unit;
}

} // namespace

std::string ProtobufQueryParser::parsePopularity(const luxir::api::Popularity& popularity) {
  auto fail = [](std::string_view what) { throw RequestError(std::format("instant_query popularity {}", what)); };
  if (popularity.field.empty()) fail("requires a 'field'");
  if (!std::isfinite(popularity.reference) || popularity.reference <= 0.0) {
    fail(std::format("requires a finite 'reference' > 0 (got {})", popularity.reference));
  }
  double strength = popularity.strength.value_or(2.0);
  if (!std::isfinite(strength) || strength < 0.0) {
    fail(std::format("'strength' must be finite and >= 0 (got {})", strength));
  }
  const auto& target = context.fields.resolve(popularity.field, OpClass::VALUE, context.opName);
  auto type = target.fieldType->type();
  bool number = type == FieldType::INT || type == FieldType::FLOAT || type == FieldType::DOUBLE || type == FieldType::DECIMAL;
  if (!number || !target.fieldType->hasColumn()) {
    fail(std::format("field '{}' must be numeric and have a column", popularity.field));
  }
  if (strength == 0.0) return {};
  std::string column = factorColumn(popularity.field);
  // Values of rows below the documents are an array too.
  bool many = target.fieldType->multiValued() || target.path != context.fields.path();
  if (many) column = std::format("max({})", column);
  return std::format("(1 + {:.{}e} * log1p(max(def({}, 0), 0)))",
                     strength / std::log1p(popularity.reference), factorDigits, column);
}

std::string ProtobufQueryParser::parseRecency(const luxir::api::Recency& recency, int64_t now) {
  if (recency.field.empty()) throw RequestError("instant_query recency requires a 'field'");
  int64_t halfLife = recencyHalfLifeMillis(recency.half_life);
  double strength = recency.strength.value_or(0.5);
  if (!std::isfinite(strength) || strength < 0.0) {
    throw RequestError("instant_query recency 'strength' must be finite and >= 0");
  }
  const auto& target = context.fields.resolve(recency.field, OpClass::VALUE, context.opName);
  if (target.fieldType->type() != FieldType::DATE) {
    throw RequestError(std::format("instant_query recency field '{}' must be a date (index it as a date field)",
                                   recency.field));
  }
  if (!target.fieldType->hasColumn()) {
    throw RequestError(std::format("instant_query recency field '{}' must have a column", recency.field));
  }
  if (strength == 0.0) return {};

  int64_t ticksPerMillis = dateUnitNanos(DateUnit::MILLIS) / dateUnitNanos(DateFieldType::unitOf(*target.fieldType));
  // The closest of several dates counts, and no date adds nothing.
  return std::format("(1 + {:.{}e} * exp_decay({}, {}, {:.{}e}, 0, 0.5, 0))", strength, factorDigits,
                     factorColumn(recency.field), now * ticksPerMillis,
                     (double)halfLife * (double)ticksPerMillis, factorDigits);
}

namespace {

QueryBuilder::Operator builderOperator(luxir::api::Match_::Operator op) {
  return op == luxir::api::Match_::Operator::AND ? QueryBuilder::Operator::AND
                                                  : QueryBuilder::Operator::OR;
}

} // namespace

luxir::Query* ProtobufQueryParser::parseMultiMatch(const luxir::api::MultiMatchQuery& query) {
  using Mode = luxir::api::MultiMatchQuery_::Mode;
  if (query.min_match < 0) {
    throw std::runtime_error("multi_match 'min_match' must not be negative");
  }
  if (query.phrase) {
    if (query.mode != Mode::PER_FIELD) {
      throw std::runtime_error("multi_match 'phrase' requires mode per_field");
    }
    if (query.operator_ != api::Match_::Operator::OPERATOR_UNSPECIFIED || query.min_match > 0) {
      throw std::runtime_error("multi_match 'phrase' cannot be combined with 'operator' or 'min_match'");
    }
    if (query.phrase->slop < 0) {
      throw std::runtime_error("multi_match phrase 'slop' must not be negative");
    }
  }
  float tie = tieOf(query.tie, "multi_match", 1.0f);
  if (query.fields.empty()) {
    throw std::runtime_error("multi_match requires a non-empty 'fields' list");
  }
  QueryBuilder builder(
      pool, schema, context.coerceContext, context.opName, context.warnings, &context.fields, context.view.get());
  auto resolved = builder.multiMatchFields(query.fields, context.view);
  auto op = builderOperator(query.operator_);
  switch (query.mode) {
    case Mode::COMBINED: {
      auto lower = [&] { return builder.createMultiMatchCombined(resolved, query.text, op, query.min_match, tie); };
      if (resolved.empty()) return lower();
      const auto& path = resolved.front().target->path;
      for (const auto& field : resolved) {
        if (field.target->path != path) {
          throw RequestError("multi_match combined mixes nested paths '" + path + "' and '"
              + field.target->path + "'; use per_field or explicit to_parent queries");
        }
      }
      return path == context.fields.path() ? lower() : inPath(path, {RowReduction::MAXIMUM}, lower);
    }
    case Mode::PER_FIELD: {
      auto clauses = pool.make_span<Query*>(resolved.size());
      size_t count = 0;
      for (const auto& field : resolved) {
        auto lower = [&] { return builder.createMultiMatchField(field, query.text, op, query.min_match,
            query.phrase ? std::optional<int32_t>(query.phrase->slop) : std::nullopt); };
        const auto& path = field.target->path;
        auto* clause = path == context.fields.path() ? lower() : inPath(path, {RowReduction::MAXIMUM}, lower);
        if (clause) clauses[count++] = clause;
      }
      return count ? DisMaxQuery::make(pool, clauses.first(count), tie) : builder.matchNoDocs();
    }
  }
  throw std::runtime_error(std::format("multi_match: unknown mode {}", (int)query.mode));
}

luxir::Query* ProtobufQueryParser::parseDisMax(const luxir::api::DisMaxQuery& query) {
  if (query.queries.empty()) {
    throw std::runtime_error("dis_max requires a non-empty 'queries' list");
  }
  float tie = tieOf(query.tie, "dis_max", 0.0f);
  return luxir::DisMaxQuery::make(pool, parseQueryList(query.queries), tie);
}

luxir::Query* ProtobufQueryParser::parseSparse(const api::SparseQuery& query, const ResolvedFieldHandle& target) {
  if (target.fieldType->type() != FieldType::SPARSE_VECTOR) {
    throw RequestError(std::format("sparse requires a sparse_vector field: {}", target.physicalName));
  }
  auto field = api::build::arenaStr(pool, target.physicalName);
  const bool hasMap = !query.query.empty();
  const bool hasArrays = !query.indices.empty() || !query.values.empty();
  if (hasMap == hasArrays) {
    throw RequestError("sparse requires either a nonempty query map or nonempty indices and values arrays");
  }
  if (query.indices.size() != query.values.size()) {
    throw RequestError("sparse indices and values must have equal length");
  }

  std::vector<std::pair<std::string_view, float>> entries;
  entries.reserve(hasMap ? query.query.size() : query.indices.size());
  auto add = [&](std::string_view term, float weight) {
    term = sparse::checkTerm<RequestError>(term, field);
    weight = sparse::checkWeight<RequestError>(weight, field);
    entries.emplace_back(api::build::arenaStr(pool, term), weight);
  };
  if (hasMap) {
    for (const auto& [key, weight] : query.query) add(key, weight);
  } else {
    char buf[coerce::TEXT_BUF_SIZE];
    for (size_t i = 0; i < query.indices.size(); ++i) {
      add(sparse::term(query.indices[i], buf), query.values[i]);
    }
  }
  auto dimension = &std::pair<std::string_view, float>::first;
  std::ranges::sort(entries, {}, dimension);
  if (std::ranges::adjacent_find(entries, {}, dimension) != entries.end()) {
    throw RequestError(std::format("Field '{}': duplicate sparse vector dimension", field));
  }
  std::vector<Query*> clauses;
  clauses.reserve(entries.size());
  for (auto [term, weight] : entries) {
    if (weight != 0.0f) clauses.push_back(pool.make<TermQuery>(field, term, weight));
  }
  if (clauses.empty()) return pool.make<MatchNoDocsQuery>();
  if (clauses.size() == 1) return clauses.front();
  std::span<Query*> none;
  return pool.make<BooleanQuery>(none, pool.copy_span(std::span(clauses)), none, none);
}

luxir::Query* ProtobufQueryParser::parseRankFeature(const api::RankFeatureQuery& query,
                                                    const ResolvedFieldHandle& target) {
  if (target.fieldType->type() != FieldType::SPARSE_VECTOR) {
    throw RequestError(std::format("rank_feature requires a sparse_vector field: {}", target.physicalName));
  }
  auto field = api::build::arenaStr(pool, target.physicalName);
  auto dimension = api::build::arenaStr(pool, sparse::checkTerm<RequestError>(query.dimension, field));
  auto positive = [](float value) { return std::isfinite(value) && value > 0.0f; };
  using Fn = Similarity::FeatureFunction::Kind;
  Similarity::FeatureFunction fn{.kind = Fn::SATURATION};
  std::visit(overloaded{
    [](std::monostate) {},
    [&](const api::RankFeatureSaturation& f) {
      if (f.pivot && !positive(*f.pivot)) {
        throw RequestError("rank_feature saturation pivot must be finite and > 0");
      }
      fn.pivot = f.pivot.value_or(0.0f);
    },
    [&](const api::RankFeatureLog& f) {
      if (!std::isfinite(f.scaling_factor) || f.scaling_factor < 1.0f) {
        throw RequestError("rank_feature log scaling_factor must be finite and >= 1");
      }
      fn = {.kind = Fn::LOG, .scaling = f.scaling_factor};
    },
    [&](const api::RankFeatureSigmoid& f) {
      double pivotPow = Similarity::FeatureScorer::sigmoidPivotPow(f.pivot, f.exponent);
      if (!positive(f.pivot) || !positive(f.exponent) || !std::isfinite(pivotPow) || pivotPow <= 0.0) {
        throw RequestError("rank_feature sigmoid pivot and exponent must be finite and > 0, "
                           "with a finite, positive pivot^exponent");
      }
      fn = {.kind = Fn::SIGMOID, .pivot = f.pivot, .exponent = f.exponent};
    },
  }, query.function);
  return pool.make<TermQuery>(field, dimension, 1.0f, true, fn);
}

luxir::Query* ProtobufQueryParser::parsePlugin(const luxir::api::PluginQuery& query, StepSlot steps) {
  const auto& [name, def] = QueryRegistry::global().require(query.name);
  PluginQueryContext ctx(context, name, ParamReader(name, query.params),
                         [this](const luxir::api::Query& nested) { return parse(nested); }, steps);
  luxir::Query* result;
  try {
    result = def.maker(ctx);
  } catch (const ParamError& e) {
    throw RequestError(e.what());
  }
  if (result == nullptr) throw std::logic_error("query type '" + std::string(query.name) + "' made no query");
  if (result->getKind() == QueryKind::PLUGIN) {
    const auto* plugin = dynamic_cast<const PluginQueryBase*>(result);
    if (plugin == nullptr) {
      throw std::logic_error("query type '" + name + "' returned a PLUGIN query that must derive from PluginQueryBase");
    }
  }
  return result;
}

Query* StepSlot::build(ParseContext& context, std::string_view type, std::string_view fixedForm,
                       std::function_ref<Form(ListStep* list)> make) const {
  if (list) {
    list->takers++;
    if (!list->record) list->record = &context.view.owner()->openRecord(list->name);
    auto form = make(list);
    if (ListStep::mayOpen(form.gates) && list->step + 1 >= MAX_STEPS) {
      throw ApiError(ErrorKind::INTERNAL, "internal",
                     std::format("query type '{}' has more than {} steps", type, MAX_STEPS));
    }
    list->setGates(form.gates);
    return form.query;
  }
  auto form = make(nullptr);
  if (ListStep::mayOpen(form.gates)) context.fields.note(std::format("op {}: only {}: {}", context.opName, fixedForm, fixed));
  return form.query;
}

luxir::Query* ProtobufQueryParser::parse(const luxir::api::Query& pquery, StepSlot steps) {
  // The one recursion choke point for structured trees: every nested node
  // passes through here, so the shared budget bounds tree depth no matter
  // which parser (wire, JSON, expr, simple_query) produced the tree.
  NestingScope nesting(context);
  // Exhaustive dispatch over the Query oneof: a new arm is a compile error until handled.
  auto* result = std::visit(luxir::overloaded{
    [&](const luxir::api::Match& m) -> luxir::Query* { return parseLeaf(m, [&](const auto& target) { return parseMatch(m, target); }); },
    [&](const luxir::api::AnyOfQuery& a) -> luxir::Query* { return parseLeaf(a, [&](const auto& target) { return parseAnyOf(a, target); }); },
    [&](const luxir::api::PhraseQuery& p) -> luxir::Query* { return parseLeaf(p, [&](const auto& target) { return parsePhrase(p, target); }); },
    [&](const luxir::api::MatchPhrasePrefixQuery& p) -> luxir::Query* { return parseLeaf(p, [&](const auto& target) { return parseMatchPhrasePrefix(p, target); }); },
    [&](const luxir::api::PrefixQuery& p) -> luxir::Query* { return parseLeaf(p, [&](const auto& target) { return parsePrefix(p, target); }); },
    [&](const luxir::api::WildcardQuery& w) -> luxir::Query* { return parseLeaf(w, [&](const auto& target) { return parseWildcard(w, target); }); },
    [&](const luxir::api::RegexQuery& r) -> luxir::Query* { return parseLeaf(r, [&](const auto& target) { return parseRegex(r, target); }); },
    [&](const luxir::api::ExistsQuery& e) -> luxir::Query* { return parseLeaf(e, [&](const auto& target) { return parseExists(e, target); }); },
    [&](const luxir::api::RangeQuery& r) -> luxir::Query* { return parseLeaf(r, [&](const auto& target) { return parseRange(r, target); }); },
    [&](const luxir::api::GeoBoxQuery& g) -> luxir::Query* { return parseLeaf(g, [&](const auto& target) { return parseGeoBox(g, target); }); },
    [&](const luxir::api::GeoDistanceQuery& g) -> luxir::Query* {
      return parseLeaf(g, [&](const auto& target) { return parseGeoDistance(g, target); });
    },
    [&](const luxir::api::GeoPolygonQuery& g) -> luxir::Query* {
      return parseLeaf(g, [&](const auto& target) { return parseGeoPolygon(g, target); });
    },
    [&](const luxir::api::FuzzyQuery& f) -> luxir::Query* { return parseLeaf(f, [&](const auto& target) { return parseFuzzy(f, target); }); },
    [&](const luxir::api::SimpleQuery& s) -> luxir::Query* { return parseSimpleQuery(s, steps); },
    [&](const luxir::api::InstantQuery& i) -> luxir::Query* { return parseInstantQuery(i, steps); },
    [&](const luxir::api::ExprQuery& e) -> luxir::Query* { return parseExpr(e, pquery, steps); },
    [&](bool) -> luxir::Query* { return pool.make<luxir::AllQuery>(); },  // the `all` arm
    [&](const luxir::api::KnnQuery& k) -> luxir::Query* { return parseLeaf(k, [&](const auto& target) { return parseKnn(k, target); }); },
    [&](const luxir::api::BooleanQuery& b) -> luxir::Query* { return parseBoolean(b, steps); },
    [&](const luxir::api::ConstantScoreQuery& c) -> luxir::Query* { return parseConstantScore(c, steps); },
    [&](const luxir::api::ToParentQuery& q) -> luxir::Query* { return parseToParent(q); },
    [&](const luxir::api::BoostQuery& b) -> luxir::Query* { return parseBoost(b, steps); },
    [&](const luxir::api::RescoreQuery& r) -> luxir::Query* {
      return parseRescore(r, steps);
    },
    [&](const luxir::api::MultiMatchQuery& m) -> luxir::Query* { return parseMultiMatch(m); },
    [&](const luxir::api::DisMaxQuery& d) -> luxir::Query* { return parseDisMax(d); },
    [&](const luxir::api::SparseQuery& s) -> luxir::Query* { return parseLeaf(s, [&](const auto& target) { return parseSparse(s, target); }); },
    [&](const luxir::api::RankFeatureQuery& r) -> luxir::Query* { return parseLeaf(r, [&](const auto& target) { return parseRankFeature(r, target); }); },
    [&](const luxir::api::PluginQuery& p) -> luxir::Query* { return parsePlugin(p, steps); },
    // Unset oneof selects all documents, same as the explicit `all` arm.
    [&](std::monostate) -> luxir::Query* { return pool.make<luxir::AllQuery>(); },
  }, pquery.kind);
  if (pquery.name) {
    if (pquery.name->empty()) throw RequestError("clause name must not be empty");
    if (!context.names) context.names = &context.localNames.emplace();
    if (!context.names->emplace(*pquery.name, NamedClause{
        result, context.list, std::string(context.fields.path()), context.prohibited,
        context.list != nullptr || context.fusionFilter, context.inFilter}).second) {
      throw RequestError("duplicate clause name '" + std::string(*pquery.name) + "'");
    }
  }
  return result;
}

} // luxir
