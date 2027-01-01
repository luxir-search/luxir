// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/SimpleQueryLowering.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "luxir/analysis/AnalysisRegistry.h"
#include "luxir/api/build.h"
#include "luxir/query/DigitEdits.h"
#include "luxir/query/MultiTermBudget.h"
#include "luxir/query/NumericPrefix.h"
#include "luxir/query/TypedLayout.h"
#include "luxir/query/TypedText.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/reader/LevenshteinAutomaton.h"
#include "luxir/schema/FieldPattern.h"
#include "luxir/schema/RangeBounds.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/Cursor.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/NumericUtils.h"

namespace luxir {
namespace {

class SimpleQueryLowering {
  using Unit = SimpleQueryUnit;
  using Kind = Unit::Kind;
  using Sign = Unit::Sign;
  using ValueChange = api::TypedValue::Reading;

  using Field = ResolvedWeightedField;

  // What a typed name searches.
  struct Binding {
    std::string_view name;
    std::span<const Field> fields;
    bool filter = false;  // an exact value of any of them, which only restricts
    std::optional<FieldTypoPolicy> typos = {};
    bool greedy = false;
  };

  // What units without a name of their own search: the request's fields, or
  // inside name:( ... ) what the name does.
  struct Scope {
    Binding binding;
    const Scope* outer = nullptr;
    bool excluded = false;  // inside of -( ... ), where words are only what was typed
  };

  struct ParsedValue {
    Kind kind;
    std::string_view text;
    Unit::RangeSyntax range{};
    std::string_view suffix{};
    std::optional<SourceSpan> source = {};  // span of a value that can be reported
    std::string_view name{};          // the spelling in the input, if it names its own field
    bool excluded = false;
    bool closedQuote = false;
    bool joined = false;
    bool joinedBeginning = false;
    std::span<const SimpleQueryNearestField> joinedNearest{};
    const FirstFoundReading* nearestReading = nullptr;
  };

  struct ValueReading {
    const Binding* binding;
    Kind kind;
    std::string_view text;
    std::span<const Field> fields = {};
    std::string_view year{};
    SimpleQueryNode predicate{};
    bool silent = false;
    bool omitted = false;

    std::string_view literal(const Field& field) const {
      return !year.empty() && field.type().type() == FieldType::DATE ? year : text;
    }
  };

  struct Bounds {
    std::string_view lower{}, upper{};
    bool lowerInclusive = true, upperInclusive = true;
  };

  struct RangeReading {
    SimpleQueryNode query;
    bool reversed = false;
    bool beginning = false;
  };

  enum class RangeOrder { AS_TYPED, OPEN_IF_REVERSED, OPEN };

  struct Lowered {
    SimpleQueryNode q;
    bool filter = false;  // nothing in it scores: the parentheses of (year:1965) add nothing
    bool silent = false;  // nothing in it says what to search for: "&" in a text field
    // A plain word that may be spelled differently: what it searches, its text,
    // and whether a name says so.  q finds it as it is.
    std::span<const Field> fields{};
    std::string_view text{};
    bool named = false;
    int32_t source = -1;    // ordinal before dropSilent, when recording geometry
    size_t caret = 0;
  };

  // A unit of one level that is no exclusion.
  struct Operand : Lowered {
    bool plus = false;         // '+' before it
    bool alternative = false;  // to the operand before it
    int32_t at = 0;            // one more than the operand before it, unless something divides the two
  };

  // One clause list as it is typed: the top level or one group.  Exclusions
  // stand apart, so that alternatives are neighbors even with an exclusion
  // typed between them.
  struct Level {
    boost::container::small_vector<Operand, 8> operands{};
    boost::container::small_vector<Lowered, 4> exclusions{};
    bool reaches = false;  // a '|' here would lead back to the last operand
    bool pipe = false;     // a '|' that does stands before the next unit
    bool tied = false;     // the last operand is what follows a name that is text
    int32_t at = 0;        // of the next operand

    void endRun() { reaches = pipe = tied = false; }
  };

  using Entry = std::pair<std::string_view, api::Qualifier>;

  struct Clause {
    SimpleQueryNode q;
    bool required = false;
    bool plus = false;
    const Operand* operand = nullptr;  // that it is, if it is only one
  };
  using Clauses = boost::container::small_vector<Clause, 8>;
  using Filters = boost::container::small_vector<SimpleQueryNode, 4>;

  const SimpleQueryOptions& opts;
  const Analyzer* analyzer = nullptr;  // that the request names for its text fields
  std::optional<FieldResolver> localFields;
  std::pmr::memory_resource& arena;
  bool defaultAnd;
  bool captureLayout;
  bool dropsSilent = true;  // otherwise nobody asks whether a unit says something
  std::span<const Operand> source;
  api::build::SpanBuilder<api::Warning> warnings;
  api::build::SpanBuilder<api::TypedValue> values;
  api::build::SpanBuilder<size_t> joinedValues;
  std::string_view inputText;
  std::optional<size_t> valueCaret;  // byte offset, also inside excluded values
  std::optional<size_t> caretValue;
  size_t reportedByte = 0;
  int32_t reportedPoint = 0;
  Scope request;
  bool overridesProximity = false;
  bool gatheredQuote = false;
  boost::unordered_flat_map<std::string, Binding> ownNames;  // by the name in small letters
  bool singleWordAtCaret = false;  // the whole input is one word after joining bare groups and omitting empty names
  const Unit* caretUnit = nullptr;
  size_t caretOffset = 0;
  const Unit* facetUnit = nullptr;
  const Unit* facetExclusion = nullptr;
  bool facetIsFilter = false;
  std::optional<SimpleQueryResult::FacetSlot> facet;
  // The qualifiers without fields, in the order in which they are asked: names
  // before patterns, the longest first, and then in byte order.
  std::vector<const Entry*> schemaNames;

public:
  SimpleQueryLowering(const SimpleQueryOptions& opts, std::pmr::memory_resource& arena)
      : opts(opts), arena(arena), defaultAnd(opts.operator_ == api::Match_::Operator::AND),
        captureLayout(false), warnings(arena), values(arena), joinedValues(arena) {
    assert(!opts.fields.empty() || !opts.instantFields.empty());
    assert(opts.schema != nullptr);
    if (!opts.fieldResolver) localFields.emplace(*opts.schema);
    captureLayout = opts.proximity || opts.synonyms || opts.captureLayout || resolver().explains();
    if (!opts.analyzer.empty()) analyzer = globalAnalysisRegistry().compiledAnalyzer(opts.analyzer).get();
    request.binding.fields = list(opts.instantFields.empty() ? textFields(opts.fields) : textFields(opts.instantFields));
    checkWordPaths(request.binding.fields);
    if (opts.weighByOrder && resolver().explains()) {
      resolver().note(fmt::format("{} fields:{}", opts.query, weighted(request.binding.fields)));
    }
    if (resolver().explains()) noteUnusedOptional();
    for (const Entry& entry : opts.qualifiers) {
      const auto& [name, qualifier] = entry;
      try {
        auto typos = qualifierPolicy(name, qualifier);
        if (qualifier.fields.empty()) {
          if (qualifier.greedy.value_or(false) && !name.contains('*')) {
            const auto* target = fieldFor(name, OpClass::SEARCH);
            checkGreedy(qualifier, target && (qualifier.filter.value_or(false) || !canScore(target)) && greedyField(*target));
          }
          if (typos) {
            const auto* target = name.contains('*') ? nullptr : fieldFor(name, OpClass::SEARCH);
            if (target && (qualifier.filter.value_or(false) || !canScore(target))) checkFilterTypos(std::span(&target, 1));
            else if (!qualifier.filter.value_or(false)) {
              const auto* listed = target ? settingsOf(*target) : nullptr;
              checkFactorOrder(&*qualifier.typos, listed ? listed->spacing : std::nullopt);
            }
          }
          schemaNames.push_back(&entry);
          continue;
        }
        Binding& binding = ownNames[smallLetters(name)];
        if (!binding.name.empty() && binding.name != name) {
          throw std::runtime_error(fmt::format("is the same name as '{}', which differs only in case", binding.name));
        }
        binding = bind(name, qualifier, typos);
      } catch (const RequestError& e) {
        throw RequestError(fmt::format("{} qualifier '{}': {}", opts.query, name, e.what()), e.code);
      } catch (const std::runtime_error& e) {
        throw std::runtime_error(fmt::format("{} qualifier '{}': {}", opts.query, name, e.what()));
      }
    }
    std::ranges::sort(schemaNames, {}, [&](const Entry* e) {
      return std::tuple(e->first.contains('*'), -(int64_t)e->first.size(), e->first,
                        -(e - opts.qualifiers.data()));  // of a name given twice the last one counts
    });
  }

  void start(std::string_view q, std::optional<size_t> caret) {
    inputText = q;
    // A menu keeps the box's value caret without giving the lexer a word to complete.
    auto valuesAt = opts.facetCaret ? opts.caret : caret;
    if (opts.searchBox && !opts.excluded && valuesAt) valueCaret = std::min(*valuesAt, q.size());
  }

  SimpleQueryResult finish(const SimpleQueryInput& input) {
    if (opts.facetCaret) {
      findFacetSlot(input.units, *opts.facetCaret, nullptr, {}, nullptr);
      if (!facet) return {};
    }
    const Unit* single = onlyUnit(input.units);
    // Beside the only unit there is nothing that could stand without it.  With a
    // name, which may be text, it is two.
    dropsSilent = opts.searchBox || !single || !single->head.empty();
    if (input.caret && !opts.facetCaret) {
      caretUnit = &input.units[input.caret->unit];
      caretOffset = input.caret->offset;
      singleWordAtCaret = single == caretUnit && caretUnit->kind == Kind::WORD;
    }
    // min_match applies over the top-level USER clauses (never to a leaf's
    // per-field expansion, which is also a BooleanQuery - the shapes are
    // indistinguishable downstream, so the decision lives here).
    Lowered root = lower(input.units, request, defaultAnd ? 0 : opts.min_match);
    if (captureLayout && resolver().explains()) noteLayout(root.q);
    // A menu only asks which documents match, and everything is easier to see bare.
    bool bare = !root.filter || facet;
    return {bare ? root.q : withoutScore(root.q), root.silent, warnings.finish(), values.finish(),
            caretValue, joinedValues.finish(), facet};
  }

  std::vector<GreedyQualifierRun> greedyRuns(const SimpleQueryInput& input) {
    std::vector<GreedyQualifierRun> runs;
    if (!opts.excluded) findRuns(input.units, 0, input.raw.size(), runs);
    return runs;
  }

  std::vector<GreedyNearestField> greedyNearest(const GreedyQualifierRun& run, std::optional<size_t> whole) {
    auto binding = bindingOf(run.name);
    auto path = commonPath(binding->fields);
    const auto& policy = *binding->typos;
    auto* locked = whole ? &run.cuts[*whole] : nullptr;
    std::vector<GreedyNearestField> fields;
    for (const auto& field : binding->fields) {
      std::string_view anchor = run.head;
      if (locked) {
        auto found = std::ranges::find(locked->fields, field.target, &GreedyQualifierField::target);
        if (found == locked->fields.end()) continue;
        anchor = found->term;
      }
      GreedyNearestField work{field.target, anchor, policy.corrections.lengths.value_or(std::pair(4, 7)), {}};
      for (size_t j = whole ? *whole + 1 : 0; j < run.cuts.size(); ++j) {
        const auto& cut = run.cuts[j];
        if (!cut.whole) continue;
        bool joined = cut.after > run.first + 1;
        auto f = std::ranges::find(cut.fields, field.target, &GreedyQualifierField::target);
        if (f == cut.fields.end() || !f->caseless) continue;
        if (!joined) work.first = f->term;
        auto term = f->term;
        std::string_view lead;
        if (locked) {
          size_t bytes = fuzzy_units::prefixBytes(term, fuzzy_units::count(anchor));
          if (bytes == term.size() || term[bytes] != ' ' || !sameLetters(anchor, term.substr(0, bytes))) continue;
          lead = term.substr(0, bytes + 1);
        }
        if (auto candidate = nearestField(field, term, policy, path, joined, lead)) {
          bool eligible = allowsNearest(field, term.substr(lead.size()), term, policy, joined);
          work.ends.push_back({*candidate, j, eligible});
        }
      }
      if (!work.ends.empty()) fields.push_back(std::move(work));
    }
    return fields;
  }

  void joinRuns(SimpleQueryInput& input, std::span<const GreedyQualifierRun> runs) {
    if (std::ranges::none_of(runs, [](const auto& run) { return run.chosen || run.reading; })) return;
    std::vector<Unit> kept;
    kept.reserve(input.units.size());
    std::vector<size_t> offsets(input.units.size() + 1);
    auto run = runs.begin();
    for (size_t i = 0; i < input.units.size();) {
      offsets[i] = kept.size();
      auto& unit = kept.emplace_back(input.units[i]);
      if (run == runs.end() || run->first != i) {
        ++i;
        continue;
      }
      auto chosen = run->chosen;
      const auto& edit = *run++;
      unit.nearestReading = edit.reading;
      if (!chosen) {
        ++i;
        continue;
      }
      const auto& cut = edit.cuts[*chosen];
      auto parts = std::span(input.units).subspan(i, cut.after - i);
      unit.joinedPrefix = prefixThroughCaret(parts, cut);
      unit.joinedBeginning = edit.beginning;
      unit.joinedNearest = edit.nearest;
      unit.value.end = unit.raw.end = cut.end;
      unit.text = cut.text;
      unit.token = api::build::arenaStr(arena, fmt::format("{}{}", unit.head, cut.text));
      if (input.caret && input.caret->unit >= i && input.caret->unit < cut.after) input.caret.reset();
      i = cut.after;
    }
    offsets.back() = kept.size();
    for (size_t i = 0; i < input.units.size(); ++i) {
      const auto& unit = input.units[i];
      if (unit.kind == Kind::GROUP) kept[offsets[i]].members = offsets[i + unit.members + 1] - offsets[i] - 1;
    }
    if (input.caret) input.caret->unit = offsets[input.caret->unit];
    input.units = std::move(kept);
  }

private:
  static bool plain(const Unit& unit, bool named) {
    const auto& range = named ? unit.valueRange : unit.tokenRange;
    return unit.kind == Kind::WORD && !unit.text.empty() && unit.suffix.empty()
        && range.separator == Unit::RangeSyntax::NO_SEPARATOR
        && range.comparison == Unit::RangeSyntax::Comparison::NONE;
  }

  bool whitespace(size_t from, size_t to) const {
    if (from >= to) return false;
    Cursor gap(inputText.substr(from, to - from));
    gap.skipWs();
    return gap.atEnd();
  }

  std::span<const Field> fittingFields(const Binding& binding, std::string_view text) {
    boost::container::small_vector<Field, 8> fields;
    std::ranges::copy_if(binding.fields, std::back_inserter(fields), [&](const auto& field) {
      return normalized(field, text).size() <= PackedTerm::MAX_LEN;
    });
    return list(fields);
  }

  void findRuns(std::span<const Unit> units, size_t base, size_t boundary, std::vector<GreedyQualifierRun>& runs) {
    auto pipe = [&](size_t i) { return i < units.size() && units[i].kind == Kind::PIPE; };
    for (size_t i = 0; i < units.size(); ++i) {
      const auto& head = units[i];
      if (head.kind == Kind::GROUP) {
        if (head.head.empty() && head.sign != Sign::PROHIBITED) {
          findRuns(units.subspan(i + 1, head.members), base + i + 1, head.value.end, runs);
        }
        i += head.members;
        continue;
      }
      if (head.head.empty() || head.sign == Sign::PROHIBITED || !plain(head, true) || (i > 0 && pipe(i - 1))) continue;
      size_t after = i + 1;
      while (after < units.size() && !pipe(after + 1)) {
        const auto& next = units[after];
        if (!next.head.empty() || next.sign != Sign::NONE || !plain(next, false)
            || !whitespace(units[after - 1].raw.end, next.raw.start)) break;
        ++after;
      }
      auto gapAfter = [&](size_t at) {
        return valueCaret && !pipe(at + 1) && *valueCaret <= (at + 1 < units.size() ? units[at + 1].raw.start : boundary)
            && whitespace(units[at].raw.end, *valueCaret);
      };
      if (after == i + 1 && !gapAfter(i)) continue;
      auto binding = bindingOf(head.name());
      if (!binding || !binding->greedy) continue;
      auto run = GreedyQualifierRun{head.name(), head.text, base + i, {}, {}};
      run.correctable = binding->typos && !binding->typos->corrections.off;
      auto cut = [&](std::string_view text, size_t next, size_t end, bool whole, bool caretWord) {
        boost::container::small_vector<GreedyQualifierField, 8> fields;
        bool hasPrefix = false, shortPrefix = false;
        for (const auto& field : binding->fields) {
          auto term = text;
          if (auto* chain = resolver().chain(*field.target)) {
            std::string normalizedTerm(text);
            chain->normalizeTerm(normalizedTerm);
            if (normalizedTerm.size() > PackedTerm::MAX_LEN) continue;
            if (normalizedTerm != text) term = api::build::arenaStr(arena, normalizedTerm);
          }
          if (term.size() > PackedTerm::MAX_LEN) continue;
          bool prefix = field.prefix && field.type().supports(FieldType::PREFIX) && !term.empty();
          fields.push_back({field.target, term, caseable(field, term), prefix});
          if (prefix) {
            hasPrefix = true;
            shortPrefix |= opts.min_prefix_length > 0 && term.size() < (size_t)opts.min_prefix_length;
          }
        }
        if (fields.empty()) return;
        std::span<const GreedyQualifierField> saved;
        std::ranges::copy(fields, api::build::allocArray(saved, fields.size(), arena));
        bool beginning = caretWord && (!whole || next > i + 1);
        run.cuts.push_back({saved, text, base + next, end, whole,
                            beginning && hasPrefix && !shortPrefix, whole && caretWord});
      };
      std::string joined;
      boost::container::small_vector<size_t, 8> ends;
      for (const auto& word : units.subspan(i, after - i)) {
        if (!ends.empty()) joined += ' ';
        joined += word.text;
        ends.push_back(joined.size());
      }
      if (gapAfter(after - 1)) joined += ' ';
      auto text = api::build::arenaStr(arena, joined);
      for (size_t at = i; at < after; ++at) {
        const auto& word = units[at];
        size_t length = ends[at - i];
        bool activeWord = valueCaret && *valueCaret >= word.value.start && *valueCaret <= word.value.end;
        cut(text.substr(0, length), at + 1, word.value.end, true, activeWord);
        if (gapAfter(at)) cut(text.substr(0, length + 1), at + 1, *valueCaret, false, true);
      }
      if (std::ranges::any_of(run.cuts, [&](const auto& cut) {
            return (cut.whole && cut.after > run.first + 1) || cut.caretBeginning;
          })) runs.push_back(std::move(run));
    }
  }

  std::string_view prefixThroughCaret(std::span<const Unit> parts, const GreedyQualifierCut& cut) {
    size_t caret = opts.valuePosition.value_or(inputText.size());
    if (caret >= cut.end) return cut.text;
    std::string prefix;
    size_t previousEnd = parts.front().value.start;
    for (const auto& part : parts) {
      if (caret <= part.value.start) {
        if (!prefix.empty() && caret > previousEnd) prefix += ' ';
        break;
      }
      if (!prefix.empty()) prefix += ' ';
      auto raw = inputText.substr(part.value.start, std::min(caret, part.value.end) - part.value.start);
      prefix += part.text.substr(0, typedValuePrefixBytes(raw));
      if (caret <= part.value.end) break;
      previousEnd = part.value.end;
    }
    return api::build::arenaStr(arena, prefix);
  }

  // ---- request settings ----

  // An explicit field setting applies wherever this text names the same target.
  bool completes(const ResolvedFieldHandle& target) const {
    return std::ranges::none_of(request.binding.fields, [&](const Field& f) {
      return !f.prefix && f.target->physicalName == target.physicalName;
    });
  }

  bool hasValueSynonyms(std::span<const Field> fields) const {
    return opts.synonyms && std::ranges::any_of(fields, &Field::synonymValue);
  }

  // The fields of a list that free text expands over.
  template <class Requested>
  std::vector<Field> textFields(std::span<const Requested> requested) {
    auto fields = resolveWeightedFields(requested, opts.query, [&](std::string_view f, auto&& add) {
      const ResolvedFieldHandle* target;
      try {
        target = &resolver().resolve(f, OpClass::SEARCH);
      } catch (const RequestError& e) {
        if (e.code == "retrieval_only") throw;
        throw std::runtime_error(fmt::format(
            "{} 'fields' entry '{}' is not a queryable text/string/id field: {}", opts.query, f, e.what()));
      }
      if (!canScoreWords(target)) {
        target->fieldType->requireCapability(FieldType::FREE_TEXT, [&] { return fmt::format("{} fields", opts.query); }, f);
        throw std::runtime_error(fmt::format(
            "{} 'fields' entry '{}' is not a queryable text/string/id field", opts.query, f));
      }
      add(f, *target);
    });
    if constexpr (requires { requested.front().proximity; }) {
      for (const auto& f : fields) {
        if constexpr (std::is_same_v<Requested, api::InstantField>) {
          if (f.prefixLengthWeight && !isText(f)) {
            throw RequestError(fmt::format("{} field '{}' prefix.length_weight requires TEXT",
                                           opts.query, f.target->physicalName));
          }
        }
        if (!f.proximity) continue;
        validateProximity(f);
        overridesProximity = true;
      }
    } else {
      for (auto& f : fields) {
        if (const Field* specified = settingsOf(*f.target)) {
          f.proximity = specified->proximity;
          f.typos = specified->typos;
          f.spacing = specified->spacing;
          f.synonyms = specified->synonyms;
          f.prefixLengthWeight = specified->prefixLengthWeight;
        }
      }
    }
    if (opts.caret) {
      for (auto& f : fields) f.prefix &= completes(*f.target);
    }
    if (opts.weighByOrder) weighByOrder(requested, fields);
    return fields;
  }

  Reading readingIn(std::span<const Field> fields) const {
    if (!opts.fieldTypos) return opts.words ? opts.words->loosest : Reading::TYPED;
    const auto& policy = *opts.fieldTypos;
    Reading reading = Reading::TYPED;
    for (const auto& f : fields) {
      if (!isText(f)) continue;
      if (policy.edits(f.typos)) return Reading::CORRECTED;
      if (policy.spaces(f.typos, f.spacing)) reading = Reading::SPACING;
    }
    return reading;
  }

  std::span<const std::string_view> between(std::span<const Field> fields) const {
    static constexpr std::string_view normal[] = {"and"};
    if (opts.optionalBetween) return *opts.optionalBetween;
    if (opts.fieldTypos && (opts.searchBox || readingIn(fields) == Reading::CORRECTED)) return normal;
    return {};
  }

  bool literalIn(std::span<const Field> fields) const {
    return !opts.searchBox && readingIn(fields) == Reading::TYPED;
  }

  bool gathersIn(std::span<const Field> fields) const {
    return opts.words && (!literalIn(fields) || (opts.fieldTypos && (opts.proximity || !between(fields).empty())));
  }

  void checkWordPaths(std::span<const Field> fields) const {
    if (gathersIn(fields) && !literalIn(fields) && (std::ranges::any_of(fields, isText) || hasValueSynonyms(fields))) {
      const std::string& path = fields.front().target->path;
      for (const Field& f : fields) {
        if (f.target->path == path) continue;
        throw RequestError(fmt::format("{} mixes nested paths '{}' and '{}' in fields whose words are looked up "
                                       "together; use explicit to_parent queries", opts.query, path, f.target->path));
      }
    }
  }

  // The settings of a name are checked before anybody types it.
  void checkFactorOrder(const api::Typos* typos, std::optional<bool> spacing) const {
    if (opts.factorOrderError.empty() || !opts.fieldTypos) return;
    if (opts.fieldTypos->edits(typos) && opts.fieldTypos->spaces(typos, spacing)) throw RequestError(opts.factorOrderError);
  }

  const Field* settingsOf(const ResolvedFieldHandle& target) const {
    if (!overridesProximity && !opts.fieldTypos && opts.instantFields.empty()) return nullptr;
    auto fields = request.binding.fields;
    auto at = std::ranges::find_if(fields, [&](const Field& f) {
      return f.target->physicalName == target.physicalName;
    });
    return at == fields.end() ? nullptr : &*at;
  }

  void validateProximity(const Field& field) const {
    const auto& p = *field.proximity;
    auto name = field.target->physicalName;
    auto bad = [&](std::string_view message) {
      throw RequestError(fmt::format("{} field '{}' proximity {}", opts.query, name, message));
    };
    if (p.off) {
      if (p.factor || p.start || p.whole || p.completions) bad("takes 'off' or settings, not both");
      return;
    }
    for (auto value : {p.factor, p.start, p.whole}) {
      if (value && !(*value >= 0.0f && *value <= 1.0f)) bad("factor, start and whole must be in [0, 1]");
    }
    auto& type = field.type();
    if (!isText(field) || !type.hasPositions() || type.isPluginOutput()) bad("requires TEXT with positions");
    if ((p.start || p.whole) && !static_cast<const TextFieldType&>(type).endpos) {
      bad("start and whole require value ends (endpos)");
    }
    if (opts.reader) {
      auto nested = opts.reader->path() == field.target->path ? nullptr : opts.reader->view(field.target->path);
      auto& reader = nested ? *nested : *opts.reader;
      TypoQuery::requireProximityPositions(reader, name);
      if (p.start || p.whole) reader.requireFrequentWords(name);
    }
  }

  bool scoresLength(const Field& field) const {
    const auto& type = field.type();
    if (type.bm25.b == 0.0f || type.bm25.k1 == 0.0f) return false;
    if (!opts.reader) return type.hasNorms();
    // The schema's switch applies to new segments. Scoring uses each segment's own norms.
    auto nested = opts.reader->path() == field.target->path ? nullptr : opts.reader->view(field.target->path);
    auto& reader = nested ? *nested : *opts.reader;
    auto segments = reader.field(field.target->physicalName);
    return std::ranges::any_of(std::views::iota(size_t{0}, segments.size()), [&](size_t ord) {
      const auto* info = segments.at(ord);
      return info && info->norms();
    });
  }

  // The order of a list says which fields count more, but not if any weight is
  // written: then the fields without one count 1.
  template <class Requested>
  static void weighByOrder(std::span<const Requested> requested, std::vector<Field>& fields) {
    if (std::ranges::any_of(requested, [](const auto& f) { return f.weight.has_value(); })) return;
    for (size_t i = 0; i < fields.size(); i++) fields[i].weight = 1.0f / (float)(2 * i + 1);
  }

  std::optional<FieldTypoPolicy> qualifierPolicy(std::string_view name, const api::Qualifier& qualifier) {
    if (!qualifier.typos) return {};
    auto label = fmt::format("{} qualifier '{}'", opts.query, name);
    auto policy = FieldTypoOptions{{}, {}, false}.resolve(&*qualifier.typos, {}, "qualifier");
    if (resolver().explains()) {
      const auto& typos = *qualifier.typos;
      std::string note = fmt::format("{} typos: {}", label, typos.off ? "off" : "on");
      if (typos.lengths) fmt::format_to(std::back_inserter(note), ", lengths [{}]", fmt::join(typos.lengths->v, ", "));
      if (typos.no_edits) fmt::format_to(std::back_inserter(note), ", no_edits [{}]", fmt::join(typos.no_edits->v, ", "));
      if (typos.no_edit_words) fmt::format_to(std::back_inserter(note), ", no_edit_words [{}]",
                                            fmt::join(typos.no_edit_words->v, ", "));
      resolver().note(std::move(note));
    }
    return policy;
  }

  // A text field reads any words as typed, so the closest values beside one
  // would never be looked for.
  static void checkFilterTypos(std::span<const ResolvedFieldHandle* const> targets) {
    auto has = [&](FieldType::Type type) {
      return std::ranges::any_of(targets, [&](const auto* target) { return target->fieldType->type() == type; });
    };
    if (!has(FieldType::STRING)) throw RequestError("'typos' on a filter requires a STRING field");
    if (has(FieldType::TEXT)) throw RequestError("'typos' on a filter cannot be combined with a TEXT field");
  }

  void applyQualifierTypos(Field& field, const api::Typos& typos) {
    if (!field.typos) {
      field.typos = &typos;
      return;
    }
    auto* merged = api::build::allocMessage<api::Typos>(arena);
    *merged = typos;
    if (!typos.off && !typos.lengths) merged->lengths = field.typos->lengths;
    if (!typos.no_edits) merged->no_edits = field.typos->no_edits;
    if (!typos.no_edit_words) merged->no_edit_words = field.typos->no_edit_words;
    field.typos = merged;
  }

  Binding bind(std::string_view name, const api::Qualifier& qualifier, std::optional<FieldTypoPolicy> typos) {
    if (!typeableName(name)) {
      throw std::runtime_error("a name with 'fields' must not be empty, start with '+', '-' or '|', or "
                               "contain a space, a double quote, '*', ':', '(', ')' or '\\'");
    }
    bool filter = qualifier.filter.value_or(false) || std::ranges::none_of(qualifier.fields, [&](const api::WeightedField& f) {
      return canScore(&resolver().resolve(f.field, OpClass::SEARCH));
    });
    auto fields = filter ? filterFields(qualifier.fields) : textFields(qualifier.fields);
    if (typos) {
      if (filter) {
        boost::container::small_vector<const ResolvedFieldHandle*, 8> targets;
        for (const auto& field : fields) targets.push_back(field.target);
        checkFilterTypos(targets);
      } else {
        for (auto& field : fields) {
          applyQualifierTypos(field, *qualifier.typos);
          if (isText(field)) checkFactorOrder(field.typos, field.spacing);
        }
      }
    }
    if (!filter) checkWordPaths(fields);
    bool eligible = filter && !fields.empty() && std::ranges::all_of(fields, [](const auto& f) { return greedyField(*f.target); });
    checkGreedy(qualifier, eligible);
    return {name, list(fields), filter, filter ? typos : std::nullopt, eligible && qualifier.greedy.value_or(opts.searchBox)};
  }

  static bool greedyField(const ResolvedFieldHandle& field) {
    return field.fieldType->type() == FieldType::STRING && field.fieldType->indexed() && field.flatPrefix.empty();
  }

  static void checkGreedy(const api::Qualifier& qualifier, bool eligible) {
    if (!eligible && qualifier.greedy.value_or(false)) {
      throw RequestError("'greedy': true requires a filter on indexed, unflattened STRING fields");
    }
  }

  // The fields of a list that hold the exact value of a filter.
  std::vector<Field> filterFields(std::span<const api::WeightedField> requested) {
    std::vector<Field> fields;
    for (const auto& f : requested) {
      if (f.weight) {
        throw std::runtime_error(fmt::format("field '{}' has a weight, but a filter adds no score", f.field));
      }
      const auto& target = resolver().resolve(f.field, OpClass::SEARCH);
      if (!termQueryable(*target.fieldType) && !columnMatchQueryable(*target.fieldType)) {
        throw std::runtime_error(fmt::format("'filter' field '{}' cannot be matched by value", f.field));
      }
      bool again = std::ranges::any_of(fields, [&](const Field& other) {
        return other.target->physicalName == target.physicalName && keyPath(*other.target) == keyPath(target);
      });
      if (!again) fields.push_back({f.field, &target, 1.0f, !opts.caret || completes(target)});
    }
    return fields;
  }

  std::span<const Field> list(std::span<const Field> fields) {
    std::span<const Field> out;
    std::ranges::copy(fields, api::build::allocArray(out, fields.size(), arena));
    return out;
  }

  // ---- clause structure ----

  void findFacetSlot(std::span<const Unit> units, size_t caret, const Binding* scope,
                     std::string_view scopeName, const Unit* exclusion) {
    for (size_t i = 0; i < units.size() && !facet;) {
      const Unit& unit = units[i++];
      const Unit* excluded = exclusion ? exclusion : unit.sign == Sign::PROHIBITED ? &unit : nullptr;
      if (unit.kind == Kind::GROUP) {
        auto members = units.subspan(i, unit.members);
        i += unit.members;
        if (caret < unit.value.start || caret > unit.value.end) continue;
        auto named = unit.head.empty() ? std::nullopt : bindingOf(unit.name());
        findFacetSlot(members, caret, named ? &*named : scope, named ? unit.name() : scopeName, excluded);
        if (!facet && named && caret == unit.value.start &&
            (members.empty() || members.front().raw.start > caret)) {
          setFacetSlot(unit, *named, unit.name(), {caret, caret}, {}, excluded);
        }
        continue;
      }
      bool phrase = unit.kind == Kind::PHRASE;
      if ((!phrase && unit.kind != Kind::WORD) || unit.slopSuffix != Unit::Slop::NONE) continue;
      SourceSpan span = phrase ? unit.quote : unit.value;
      if (caret < unit.value.start || (caret > unit.value.end && (!phrase || caret != span.end))) continue;
      if (!phrase) {
        const auto& range = unit.head.empty() ? unit.tokenRange : unit.valueRange;
        if (range.separator != Unit::RangeSyntax::NO_SEPARATOR || range.comparison != Unit::RangeSyntax::Comparison::NONE) continue;
        if (unit.head.empty() && !unit.quoteCanOpen) continue;
      }
      size_t end = std::min(caret, unit.value.end);
      auto raw = inputText.substr(unit.value.start, end - unit.value.start);
      auto prefix = unit.joinedPrefix.value_or(unit.text.substr(0, typedValuePrefixBytes(raw)));
      if (!unit.head.empty()) {
        if (auto named = bindingOf(unit.name())) setFacetSlot(unit, *named, unit.name(), span, prefix, excluded);
      } else if (scope) {
        setFacetSlot(unit, *scope, scopeName, span, prefix, excluded);
      }
    }
  }

  void setFacetSlot(const Unit& unit, const Binding& binding, std::string_view name, SourceSpan span,
                    std::string_view prefix, const Unit* exclusion) {
    if (binding.fields.size() != 1) return;
    const Field& field = binding.fields.front();
    const auto& target = *field.target;
    if (field.type().type() != FieldType::STRING || !field.type().indexed() || !target.flatPrefix.empty()
        || target.path != resolver().path()) return;
    const auto* value = fieldFor(field.name, OpClass::VALUE);
    if (!value || value->physicalName != target.physicalName || !value->flatPrefix.empty()
        || value->path != target.path || !value->fieldType->hasColumn()) return;
    facetUnit = &unit;
    facetExclusion = exclusion;
    facetIsFilter = binding.filter;
    int32_t start = fuzzy_units::count(inputText.substr(0, span.start));
    int32_t end = start + fuzzy_units::count(inputText.substr(span.start, span.end - span.start));
    facet.emplace(SimpleQueryResult::FacetSlot{field.name, prefix, {start, end, name}});
  }

  static bool bareGroup(const Unit& unit) {
    return unit.kind == Kind::GROUP && unit.sign == Sign::NONE && unit.head.empty();
  }

  std::optional<Binding> nameWithoutValue(const Unit& unit) {
    if (unit.head.empty() || unit.kind == Kind::PREFIX) return std::nullopt;
    bool empty = unit.kind == Kind::GROUP ? unit.members == 0 : unit.text.empty();
    return empty ? bindingOf(unit.name()) : std::nullopt;
  }

  const Unit* onlyUnit(std::span<const Unit> units) {
    const Unit* single = nullptr;
    for (const Unit& unit : units) {
      // A pipe already counts as a unit, even where it keeps a bare group intact.
      if (defaultAnd && bareGroup(unit)) continue;
      if (&unit != facetUnit && nameWithoutValue(unit)) continue;
      if (single) return nullptr;
      single = &unit;
    }
    return single;
  }

  // A range of units as one query.
  Lowered lower(std::span<const Unit> units, const Scope& scope, int32_t minMatch, bool firstIsFacet = false) {
    Level level;
    if (firstIsFacet) add(level, Sign::NONE, {matchAll(), facetIsFilter});
    addUnits(level, units, scope);
    return finish(level, minMatch, &scope == &request);
  }

  void addUnits(Level& level, std::span<const Unit> units, const Scope& scope) {
    for (size_t i = 0; i < units.size();) {
      const Unit& unit = units[i];
      i++;
      if (&unit == facetExclusion) {
        // A pipe reaches through an excluded operand even when it disappears.
        level.reaches = std::exchange(level.pipe, false);
        level.at++;
        i += unit.members;
        continue;
      }
      if (&unit == facetUnit && unit.kind != Kind::GROUP) {
        add(level, unit.sign, {matchAll(), facetIsFilter});
        continue;
      }
      if (auto named = &unit == facetUnit ? std::nullopt : nameWithoutValue(unit)) {
        if (!opts.searchBox) warn("qualifier_without_value", fmt::format("qualifier '{}' has no value", unit.name()));
        // A pipe at an empty value cannot use the next word in its place.
        level.pipe = false;
        if (unit.kind != Kind::GROUP) {
          auto typed = typedValue(unit, scope, true);
          if (canOmit(*named, typed)) {
            report(*named, typed, ValueChange::LEFT_OUT);
            level.endRun();
          }
        }
        continue;
      }
      switch (unit.kind) {
        case Kind::PIPE:
          level.pipe = level.reaches;
          level.at++;
          break;
        case Kind::TOO_DEEP:
          level.at++;
          warn("depth_clamped",
               "parenthesis nesting exceeds the supported depth; deeper parentheses are ignored");
          break;
        case Kind::GROUP: {
          auto members = units.subspan(i, unit.members);
          i += unit.members;
          if (defaultAnd && bareGroup(unit) && !level.pipe && (i == units.size() || units[i].kind != Kind::PIPE)) {
            // A pipe inside this group cannot join its members to outside clauses.
            level.endRun();
            addUnits(level, members, scope);
            level.endRun();
            break;
          }
          std::optional<Binding> named;
          if (!unit.head.empty()) named = bindingOf(unit.name());
          Scope inside = named ? Scope{*named, &scope} : scope;
          inside.excluded = scope.excluded || unit.sign == Sign::PROHIBITED;
          auto group = [&] { return lower(members, inside, 0, &unit == facetUnit); };
          if (named || unit.head.empty()) add(level, unit.sign, group());
          else addWithTextName(level, unit, scope, group);
          break;
        }
        case Kind::ALL: add(level, unit.sign, {matchAll()}); break;
        case Kind::PHRASE: addPhrase(level, unit, scope); break;
        case Kind::WORD: case Kind::PREFIX: case Kind::FUZZY:
          addWord(level, unit, scope, &unit == caretUnit ? caretOffset : 0);
          break;
      }
    }
  }

  // Add a unit to its level.  '-' always excludes.  An exclusion is no
  // alternative, but '|' on both sides of it reaches through: `a | -b | c` is
  // a or c, without b.  An empty node (empty group or phrase) just consumes the
  // sign and the '|'.
  void add(Level& level, Sign sign, Lowered unit) {
    bool pipe = std::exchange(level.pipe, false);
    if (!unit.q || sign != Sign::NONE) level.at++;
    if (!unit.q) return;
    if (sign == Sign::PROHIBITED) {
      level.exclusions.push_back(unit);
      level.reaches = pipe;
      return;
    }
    if (std::exchange(level.tied, false) && pipe) {
      Operand phrase = level.operands.back();
      level.operands.pop_back();
      Lowered& name = level.operands.back();
      name = both(name, phrase);
    }
    level.operands.push_back({unit, sign == Sign::REQUIRED, pipe, level.at++});
    level.reaches = true;
  }

  // Two units as if in parentheses.
  Lowered both(Lowered a, Lowered b) {
    Level level;
    add(level, Sign::NONE, a);
    add(level, Sign::NONE, b);
    return finish(level, 0);
  }

  // Leave out what says nothing, with its sign, but not all that a level holds:
  // the artist "!!!" can be typed.  Alternatives that lose their first stay
  // alternatives of each other.  Only punctuation leaves nothing that divides the
  // words around it.
  bool dropSilent(Level& level) {
    auto speaks = [](const Lowered& l) { return !l.silent; };
    if (std::ranges::all_of(level.operands, speaks) && std::ranges::all_of(level.exclusions, speaks)) return false;
    if (std::ranges::none_of(level.operands, speaks) && std::ranges::none_of(level.exclusions, speaks)) return true;
    auto divides = [&](const Operand& o) {
      return o.fields.empty() || std::ranges::any_of(o.fields, [&](const Field& f) {
        return isText(f) && textChain(f).hasWord(o.text);
      });
    };
    bool lostFirst = false;
    int32_t closed = 0;
    for (Operand& o : level.operands) {
      o.at -= closed;
      if (o.silent) {
        lostFirst |= !o.alternative;
        closed += !divides(o);
      } else if (std::exchange(lostFirst, false)) o.alternative = false;
    }
    auto erase = [&](auto& list) { list.erase(std::ranges::remove_if(list, std::not_fn(speaks)).begin(), list.end()); };
    erase(level.operands);
    erase(level.exclusions);
    return false;
  }

  // The query a level asks for.  '|' binds tighter than the space: under AND a
  // run of operands joined by it is one required clause, whatever their '+'.
  // Under OR the operands are alternatives as they are, and a '+' takes its
  // operand out as a required clause.  That satisfies the run: the others stay
  // optional, and a filter among them says nothing.
  //
  // A filter restricts its level, under OR too, and so does a group that only
  // excludes, if a filter is among what it does.  Alternatives that are all
  // filters are one filter.  Beside any other alternative a filter adds no
  // score, and the run is a single clause under OR as well: min_match counts
  // what is searched for, so a filter has no vote of its own.
  Lowered finish(Level& level, int32_t minMatch, bool whole = false) {
    std::vector<Operand> original;
    if (captureLayout && std::ranges::any_of(level.operands, [](const Operand& o) {
          return !o.fields.empty() || o.q.words || o.q.clauses;
        })) {
      for (size_t i = 0; i < level.operands.size(); i++) level.operands[i].source = (int32_t)i;
      original.assign(level.operands.begin(), level.operands.end());
      source = original;
      for (size_t i = 0; i < original.size(); i++) {
        if (pipeOperand(i) && (original[i].q.words || original[i].q.clauses)) {
          level.operands[i].q = withoutLayout(original[i].q);
        }
      }
    }
    bool silent = dropSilent(level);
    Clauses clauses;
    Filters filters;
    auto eachRun = [&](auto&& f) {
      std::span<Operand> operands = level.operands;
      for (size_t i = 0, next; i < operands.size(); i = next) {
        for (next = i + 1; next < operands.size() && operands[next].alternative;) next++;
        f(operands.subspan(i, next - i));
      }
    };
    size_t searching = 0;  // runs that are not only filters
    eachRun([&](auto run) { searching += !std::ranges::all_of(run, &Operand::filter); });
    eachRun([&](std::span<Operand> run) {
      bool onlyFilters = std::ranges::all_of(run, &Operand::filter);
      bool mixed = !onlyFilters && std::ranges::any_of(run, &Operand::filter);
      bool satisfied = !defaultAnd && std::ranges::any_of(run, &Operand::plus);
      if (onlyFilters && !satisfied) {
        filters.push_back(anyOf(run));
        return;
      }
      if (mixed) {
        for (Operand& o : run) {
          if (o.filter) o.q = withoutScore(o.q);
        }
      }
      // Alternatives that are all a level asks for need no group of their own.
      bool group = !satisfied && (mixed || (defaultAnd && run.size() > 1));
      if (group && searching > 1) {
        clauses.push_back({anyOf(run), defaultAnd});
        return;
      }
      if (group && mixed) minMatch = 0;
      for (const Operand& o : run) {
        if (satisfied && o.filter && !o.plus) continue;
        if (onlyFilters) filters.push_back(o.q);
        else clauses.push_back({o.q, !group && (defaultAnd || o.plus), o.plus, &o});
      }
    });
    if (clauses.empty() && filters.empty() && std::ranges::any_of(level.exclusions, &Lowered::filter)) {
      filters.push_back(matchAll());
    }
    bool droppedQuote = gathersAny(clauses) && gatherWords(clauses, filters, minMatch, whole);
    source = {};
    silent |= droppedQuote && clauses.empty() && filters.empty() && level.exclusions.empty();
    return {collapse(clauses, filters, level.exclusions, minMatch), clauses.empty() && !filters.empty(), silent};
  }

  // Materialize a clause list into a single node: one optional clause is
  // returned unwrapped; a required clause retains its observable occurrence.
  // A level with only exclusions gets a match-all requirement so `-foo` means
  // "everything except foo" in the canonical parser output. The engine also
  // supplies this complement for raw pure-negative BooleanQuery trees. Beside a
  // filter, optional clauses would only rank, so one of them has to match.
  //
  // minMatch binds only to an optional-only level.  That is this query's own
  // rule: the engine takes a minimum beside required clauses too, but there it
  // would turn words that only rank into a condition.  When the level cannot
  // honor it - a single clause, any required clause from +/operator=AND, a
  // pure-negative or match-all level, empty input - it is SILENTLY
  // inapplicable, because whether it applies is contingent on what the end user
  // typed and a query writer should not have to know user input to author a
  // warning-free query.
  SimpleQueryNode collapse(std::span<const Clause> clauses, std::span<const SimpleQueryNode> filters,
                           std::span<const Lowered> exclusions, int32_t minMatch) {
    size_t total = clauses.size() + filters.size() + exclusions.size();
    if (total == 0) return {};
    if (total == 1 && clauses.size() == 1 && !clauses[0].plus) return clauses[0].q;
    if (total == 1 && filters.size() == 1) return filters[0];
    SimpleQueryClauses lists;
    auto bucket = [&](bool required, std::span<const SimpleQueryNode>& out) {
      auto* clause = api::build::allocArray(
          out, (size_t)std::ranges::count(clauses, required, &Clause::required), arena);
      for (const Clause& c : clauses) {
        if (c.required == required) *clause++ = c.q;
      }
    };
    bucket(true, lists.required);
    bucket(false, lists.optional);
    lists.filter = nodes(filters);
    lists.prohibited = nodes(exclusions, &Lowered::q);
    if (total == exclusions.size()) lists.required = nodes(std::array{matchAll()});  // required and positionally non-scoring
    if (lists.required.empty() && !lists.optional.empty()) {
      lists.min_match = filters.empty() ? minMatch : std::max(minMatch, 1);  // the engine clamps to the count
    }
    return node(lists);
  }

  SimpleQueryNode anyOf(std::span<const Operand> operands) {
    Clauses any;
    for (const Operand& o : operands) any.push_back({o.q, false, false, literalIn(o.fields) ? nullptr : &o});
    Filters filters;
    int32_t minMatch = 0;
    if (gathersAny(any)) gatherWords(any, filters, minMatch);
    return collapse(any, filters, {}, minMatch);
  }

  // Only a filter list keeps a clause from scoring.
  SimpleQueryNode withoutScore(SimpleQueryNode q) {
    const auto* lists = q.clauses;
    if (lists && !lists->filter.empty() && lists->required.empty() && lists->optional.empty()) return q;
    return node({.filter = nodes(std::array{q})});
  }

  bool pipeOperand(size_t i) const {
    return source[i].alternative || (i + 1 < source.size() && source[i + 1].alternative);
  }

  // A parenthesized pipe operand was lowered before its outer pipe was known.
  SimpleQueryNode withoutLayout(SimpleQueryNode q) {
    if (q.words && q.words->layout) {
      auto* copy = api::build::allocMessage<SimpleQueryWords>(arena);
      *copy = *q.words;
      if (!copy->typed.synonyms) copy->layout = nullptr;
      else copy->proximity = nullptr;
      q.words = copy;
    } else if (q.clauses) {
      SimpleQueryClauses lists = *q.clauses;
      for (auto* list : {&lists.required, &lists.optional, &lists.prohibited, &lists.filter}) {
        if (!list->empty()) *list = nodes(*list, [&](const auto& child) { return withoutLayout(child); });
      }
      q.clauses = node(lists).clauses;
    }
    return q;
  }

  // ---- words that may be spelled differently ----

  // An order in which only the same field bindings are equal.
  bool fieldsBefore(std::span<const Field> a, std::span<const Field> b) const {
    return std::ranges::lexicographical_compare(a, b, [&](const Field& x, const Field& y) {
      auto left = std::tie(x.target->physicalName, x.weight, x.prefix);
      auto right = std::tie(y.target->physicalName, y.weight, y.prefix);
      if (left != right) return left < right;
      if (!opts.fieldTypos || (x.typos == y.typos && x.spacing == y.spacing)) return false;
      auto px = opts.fieldTypos->resolve(x.typos, x.spacing, opts.query);
      auto py = opts.fieldTypos->resolve(y.typos, y.spacing, opts.query);
      if (px.corrections != py.corrections) return px.corrections < py.corrections;
      return std::ranges::lexicographical_compare(px.noEditWords, py.noEditWords);
    });
  }

  static bool isPlainWord(const Operand* o) { return o && !o->silent && !o->fields.empty(); }

  static bool gathersAny(std::span<const Clause> clauses) {
    return std::ranges::any_of(clauses, [](const Clause& c) { return isPlainWord(c.operand); });
  }

  // Words that are looked up together.
  struct Gathered {
    std::vector<const Operand*> operands{};
    TypedText text{};
    bool mayLack = false;

    std::span<const Field> fields() const { return operands.front()->fields; }
    int32_t places() const { return (int32_t)text.words.places.size(); }
    bool hasOptional() const {
      return std::ranges::any_of(text.words.places, [](const auto& place) { return place.between; });
    }
  };

  // The words that may be missing between their neighbors, if that can matter: these are two places
  // already, and there is nothing to add to the score for the third one but closeness.
  std::span<const std::string_view> optionalWords(std::span<const Field> fields, bool all, int32_t minMatch, bool proximity) const {
    return all || minMatch > 2 || proximity ? between(fields) : std::span<const std::string_view>{};
  }

  // Whether words that have to be as they are typed can score by how close they are.
  bool scoresCloseness(std::span<const Field> fields) {
    return opts.proximity && std::ranges::all_of(fields, [&](const Field& f) {
      return isText(f) && f.target->path == resolver().path();
    }) && std::ranges::any_of(fields, [](const Field& f) {
      return f.type().hasPositions() && (!f.proximity || (!f.proximity->off && f.proximity->factor.value_or(1.0f) > 0.0f));
    });
  }

  // The gathering lists can skip other clauses and silent operands. Only
  // silent text in the same binding contributes its analyzed increments.
  std::vector<TypedText::Source> layoutSource(const Gathered& words) const {
    std::vector<TypedText::Source> out;
    size_t next = 0;
    bool breaks = true;
    for (size_t i = 0; i < source.size(); i++) {
      const Operand& o = source[i];
      bool kept = next < words.operands.size() && words.operands[next]->source == (int32_t)i;
      bool sameFields = !fieldsBefore(o.fields, words.fields()) && !fieldsBefore(words.fields(), o.fields);
      if (!kept && !(o.silent && sameFields)) {
        breaks = true;
        continue;
      }
      bool pipe = pipeOperand(i);
      bool divided = i == 0 || o.at != source[i - 1].at + 1;
      out.push_back({o.text, kept ? (int32_t)next++ : -1, breaks || divided || o.named || o.plus, pipe});
      breaks = o.named || o.plus || pipe;
    }
    assert(next == words.operands.size());
    return out;
  }

  // If a request may relax the list, a plain place without '+' or a name can be missing.
  template <bool Quote = false>
  Gathered gather(std::vector<const Operand*> operands, std::span<const std::string_view> optional,
                  bool relaxes = false, bool withSynonyms = true) {
    auto isFree = [](const Operand* o) { return !o->plus && !o->named && (!Quote || !o->q.quote); };
    bool mayLack = relaxes && std::ranges::any_of(operands, isFree);
    std::vector<TypedText::Unit> units;
    std::optional<size_t> quoted;
    for (const Operand* o : operands) {
      if (!units.empty()) units.back().barrier = o->at != operands[units.size() - 1]->at + 1;
      bool strict = Quote && o->q.quote;
      if (strict) quoted = units.size();
      units.push_back({.text = o->text, .needed = strict || (mayLack && !isFree(o)),
                       .literal = !isFree(o), .caret = o->caret});
    }
    Gathered words{.operands = std::move(operands), .mayLack = mayLack};
    auto* synonyms = withSynonyms ? opts.synonyms : nullptr;
    bool recordLayout = captureLayout && (withSynonyms || opts.proximity || opts.captureLayout || resolver().explains());
    auto layout = recordLayout ? layoutSource(words) : std::vector<TypedText::Source>{};
    const auto* policy = opts.fieldTypos ? &*opts.fieldTypos : nullptr;
    auto noEditWords = policy && !policy->defaults.corrections.off ? policy->defaults.noEditWords
                                                                  : std::span<const std::string_view>{};
    auto* fieldPolicies = policy && std::ranges::any_of(words.fields(), [](const Field& field) {
      return field.typos || field.spacing.has_value();
    }) ? policy : nullptr;
    words.text = readTypedText(units, words.fields(), analyzer, resolver(), arena, layout, noEditWords, opts.noEditAtCaret,
                               !opts.words->corrections.spacingOff, fieldPolicies, optional, quoted, synonyms);
    auto& typed = words.text.words;
    typed.rules = *opts.words;
    if (opts.fieldTypos) {
      typed.rules.loosest = readingIn(words.fields());
      typed.rules.replaceMissing = typed.rules.loosest != Reading::TYPED;
    }
    if (quoted && units.size() == 1) typed.rules.loosest = Reading::TYPED;
    // A longer input can give the caret word a leaf of its own.
    if (opts.hasPopularity && singleWordAtCaret && typed.places.size() == 1) {
      TypedWords::Field* fields = nullptr;
      for (size_t f = 0; f < typed.fields.size(); ++f) {
        const auto& field = words.fields()[f];
        if (!field.prefix || !field.prefixLengthWeight || !std::holds_alternative<bool>(field.prefixLengthWeight->kind)) {
          continue;
        }
        int32_t group = typed.fields[f].group;
        if (!std::ranges::any_of(typed.words, [&](const auto& word) {
              return word.group == group && word.kind == TypedWords::Word::Kind::TYPED && word.unfinished;
            }) || !scoresLength(field)) continue;
        if (!fields) {
          auto original = typed.fields;
          fields = api::build::allocArray(typed.fields, original.size(), arena);
          std::ranges::copy(original, fields);
        }
        fields[f].adaptivePrefixLength = true;
      }
    }
    return words;
  }

  SimpleQueryNode node(const Gathered& words, int32_t minMatch) {
    noteOptional(words.text.words, minMatch == 0 || minMatch >= words.places());
    auto* out = api::build::allocMessage<SimpleQueryWords>(arena);
    const TypedProximity* proximity = nullptr;
    if (opts.proximity && words.text.layout) {
      auto* p = api::build::allocMessage<TypedProximity>(arena);
      *p = *opts.proximity;
      if (overridesProximity) {
        auto* fields = api::build::allocArray(p->fields, words.fields().size(), arena);
        std::ranges::transform(words.fields(), fields, [](const Field& f) {
          return f.proximity ? *f.proximity : api::FieldProximity{};
        });
      }
      proximity = p;
    }
    int32_t remaining = words.mayLack
        ? (int32_t)std::ranges::count_if(words.text.words.places, [](const auto& place) { return place.needed; }) : -1;
    *out = {words.text.words, minMatch < words.places() ? minMatch : 0, opts.tie,
            words.text.layout, proximity, remaining, words.text.phrase};
    return {.words = out, .path = words.fields().front().target->path};
  }

  // The operator holds for the places of a unit as for the units of a list: with
  // AND, wi-fi needs both of its places wherever it stands, with OR one.
  SimpleQueryNode alone(const Operand* operand, bool withSynonyms = true) {
    auto optional = optionalWords(operand->fields, defaultAnd, 1, opts.proximity.has_value());
    return node(noted(operand->q.quote ? gather<true>({operand}, optional, false, withSynonyms)
                                      : gather({operand}, optional, false, withSynonyms)), defaultAnd ? 0 : 1);
  }

  // Tells ?explain=resolved which words are looked up together.
  Gathered noted(Gathered words) {
    if (!resolver().explains()) return words;
    bool unfinished = std::ranges::any_of(words.text.words.words, &TypedWords::Word::unfinished);
    std::string typed;
    for (const Operand* o : words.operands) {
      fmt::format_to(std::back_inserter(typed), " {}{}", o->text, o->caret && unfinished ? "*" : "");
      if (o->q.quote && !words.text.phrase.empty()) {
        resolver().note(fmt::format("{} requires the open phrase '{}' in{}", opts.query, o->text, weighted(words.fields())));
      }
    }
    resolver().note(fmt::format("{} {}:{} in{}", opts.query, words.text.words.rules.loosest == Reading::CORRECTED ? "typos" : "words",
                                typed, weighted(words.fields())));
    return words;
  }

  // An entry that is not one word in a field, such as a stop word or '&', does nothing there.
  void noteUnusedOptional() {
    for (auto entry : between(request.binding.fields)) {
      for (const Field& f : request.binding.fields) {
        if (!isText(f)) continue;
        TokenChain& chain = textChain(f);
        chain.setValue(entry);
        chain.reset();
        int32_t tokens = 0;
        while (chain.tail->incrementToken()) tokens++;
        if (tokens == 1) continue;
        resolver().note(fmt::format("{} optional_between '{}' is {} in '{}' and has no effect there", opts.query, entry,
                                    tokens == 0 ? "no word" : "several words", f.name));
      }
    }
  }

  void noteOptional(const TypedWords& typed, bool all) {
    if (!resolver().explains()) return;
    std::vector<std::string_view> forms;
    for (const auto& word : typed.words) {
      if (word.kind != TypedWords::Word::Kind::TYPED || word.places != 1 || !typed.places[(size_t)word.first].between) continue;
      if (!std::ranges::contains(forms, word.form)) forms.push_back(word.form);
    }
    if (forms.empty()) return;
    std::string price = all ? fmt::format(", factor {} for each one that is missing", TypedWords::Factors::ONLY_NEIGHBORS) : "";
    resolver().note(fmt::format("{} optional between their neighbors: {}{}", opts.query, fmt::join(forms, " "), price));
  }

  void noteLayout(const SimpleQueryNode& q) {
    if (q.clauses) {
      for (auto list : {q.clauses->required, q.clauses->optional}) {
        for (const auto& child : list) noteLayout(child);
      }
    }
    if (!q.words || !q.words->layout) return;
    const auto& layout = *q.words->layout;
    for (size_t i = 0; i < layout.runs.size(); i++) {
      const auto& run = layout.runs[i];
      if (run.firstPlace == run.endPlace) continue;
      std::string geometry;
      for (size_t e = 0; e < layout.words.size(); e++) {
        const auto& word = layout.words[e];
        if (word.run != (int32_t)i) continue;
        const auto& typedWord = q.words->typed.words[e];
        fmt::format_to(std::back_inserter(geometry), " {}{}@{}..{}{}", typedWord.form,
                       typedWord.unfinished ? "*" : "", word.first, word.last,
                       word.origin == TypedLayout::Origin::JOIN ? " (join)"
                       : word.origin == TypedLayout::Origin::MARK ? " (mark)" : "");
      }
      resolver().note(fmt::format("{} positions for group {}, places {}..{}, end {}:{}", opts.query,
                                  run.group, run.firstPlace, run.endPlace, run.end, geometry));
    }
  }

  static std::string weighted(std::span<const Field> fields) {
    std::string out;
    for (const Field& f : fields) {
      fmt::format_to(std::back_inserter(out), "{} {}^{}", out.empty() ? "" : ",", f.target->physicalName, f.weight);
    }
    return out;
  }

  static bool requiresScoringMatch(const SimpleQueryNode& q) {
    if (!q.clauses) return q.words || q.quote || (q.unit && !std::holds_alternative<bool>(q.unit->kind)
        && !std::holds_alternative<api::ExistsQuery>(q.unit->kind)
        && !std::holds_alternative<api::ConstantScoreQuery>(q.unit->kind));
    const auto& clauses = *q.clauses;
    if (std::ranges::any_of(clauses.required, requiresScoringMatch)) return true;
    int32_t minimum = clauses.required.empty() && clauses.filter.empty() ? std::max(1, clauses.min_match)
                                                                        : clauses.min_match;
    return minimum > std::ranges::count_if(clauses.optional, std::not_fn(requiresScoringMatch));
  }

  // Plain words of a list with the same fields and occurrence are looked up
  // together, in the order they are typed: a document may have two of them
  // written as one, and the reading of the whole decides how they score.  A unit
  // of several places is with others only if the list asks of its clauses what
  // the operator asks of places.  In a nested path each unit is alone, as each
  // may be in another child.
  //
  // minMatch counts places, and every other clause as one.  It is cut to the
  // number of clauses first, so that a unit of several places asks for no more
  // than one word does.
  //
  // Only what the whole input requires of the document itself can relax. A word
  // in a separate group or beside a '|' belongs to that clause.
  //
  // Words that have to be as they are typed gain nothing by it but closeness, and
  // that one of them may be missing between its neighbors. Without either they stay
  // as they are, which is the cheaper query. So they do for closeness if only some of
  // several optional clauses are asked for, as these count a word typed twice once.
  bool gatherWords(Clauses& clauses, Filters& filters, int32_t& minMatch, bool whole = false) {
    return gatheredQuote ? gatherWords<true>(clauses, filters, minMatch, whole)
                         : gatherWords<false>(clauses, filters, minMatch, whole);
  }

  template <bool Quote>
  bool gatherWords(Clauses& clauses, Filters& filters, int32_t& minMatch, bool whole) {
    minMatch = std::min(minMatch, (int32_t)clauses.size());
    bool votes = std::ranges::none_of(clauses, &Clause::required);  // or else optional clauses only rank
    bool some = votes && minMatch > 1 && minMatch < (int32_t)clauses.size();
    // Anyone can type a name of its own for each word, if a pattern allows them.
    auto alike = [&](const Clause& a, const Clause& b) {
      return a.required != b.required ? a.required : fieldsBefore(a.operand->fields, b.operand->fields);
    };
    struct List {
      std::vector<const Operand*> operands{};
      bool stays = false;
      bool withSynonyms = true;
    };
    std::map<Clause, List, decltype(alike)> lists(alike);
    for (const Clause& c : clauses) {
      if (isPlainWord(c.operand)) lists[c].operands.push_back(c.operand);
    }
    Clauses out;
    bool droppedQuote = false;
    std::vector<std::pair<size_t, Gathered>> voting;  // and where in out
    for (const Clause& clause : clauses) {
      List* list = isPlainWord(clause.operand) ? &lists[clause] : nullptr;
      if (!list || list->stays || (!list->withSynonyms && !beginsValue(*clause.operand))) {
        out.push_back(clause);
        continue;
      }
      const auto& operands = list->operands;
      if (operands.front() != clause.operand) continue;
      bool here = operands.front()->fields.front().target->path == resolver().path();
      bool sameDocument = here || (Quote && operands.front()->q.quote);
      bool relaxes = whole && clause.required && here;
      bool literalOnly = literalIn(operands.front()->fields);
      auto optional = optionalWords(operands.front()->fields, clause.required, minMatch,
                                    opts.proximity && !(literalOnly && some));
      Gathered words = gather<Quote>(operands, optional, relaxes, list->withSynonyms);
      if (list->withSynonyms && opts.synonyms && std::ranges::none_of(words.fields(), isText)
          && (!words.text.words.synonyms || words.text.words.synonyms->targets.empty())) {
        // Only a value at the caret would have been gathered without a synonym.
        // Put the finished values back into their ordinary match leaves.
        list->withSynonyms = false;
        std::erase_if(list->operands, [](const Operand* o) { return !beginsValue(*o); });
        list->stays = operands.empty();
        if (list->stays || operands.front() != clause.operand) {
          out.push_back(clause);
          continue;
        }
        words = gather<Quote>(operands, optional, relaxes, false);
      }
      bool literal = literalOnly && !(sameDocument && words.hasOptional());
      std::vector<const Operand*> together;
      std::vector<std::pair<const Operand*, bool>> others;  // and whether the unit is looked up at all
      for (size_t u = 0; u < operands.size(); u++) {
        const auto& unit = words.text.units[u];
        bool strict = Quote && operands[u]->q.quote;
        if (strict && !unit.apart && unit.places == 0) droppedQuote = true;
        else if (unit.apart || (literal && unit.places != 1 && !strict)) others.emplace_back(operands[u], false);
        else if (sameDocument && (unit.places == 1 || clause.required == defaultAnd)) together.push_back(operands[u]);
        else others.emplace_back(operands[u], true);
      }
      if (!together.empty() && !others.empty()) words = gather<Quote>(together, optional, relaxes, list->withSynonyms);
      if (literalOnly && (some || !scoresCloseness(words.fields())) && (together.empty() || !words.hasOptional())) {
        list->stays = true;
        out.push_back(clause);
        continue;
      }
      for (auto [operand, lookedUp] : others) {
        out.push_back({lookedUp ? alone(operand, list->withSynonyms) : operand->q, clause.required});
      }
      if (together.empty()) continue;
      words = noted(std::move(words));
      if (!clause.required && votes) voting.emplace_back(out.size(), std::move(words));
      out.push_back({!clause.required && votes ? SimpleQueryNode{} : node(words, clause.required ? 0 : 1), clause.required});
    }
    for (Clause& clause : out) {
      if (!clause.q.words || clause.q.words->min_remaining != 0) continue;
      bool beside = std::ranges::any_of(out, [&](const Clause& other) {
        return &other != &clause && other.required
            && (!other.q.words || other.q.words->min_remaining != 0) && requiresScoringMatch(other.q);
      });
      if (!beside) {
        auto* words = api::build::allocMessage<SimpleQueryWords>(arena);
        *words = *clause.q.words;
        words->min_remaining = 1;
        clause.q.words = words;
      }
    }
    clauses = std::move(out);
    if (!voting.empty()) countPlaces(clauses, voting, filters, minMatch);
    return droppedQuote;
  }

  // The queries of the words that minMatch counts, and what it is for the clauses
  // then.  Words without others beside them count for themselves.  Otherwise a
  // filter has the ways to reach the number, and the clauses only score.
  void countPlaces(Clauses& clauses, std::span<const std::pair<size_t, Gathered>> voting, Filters& filters,
                   int32_t& minMatch) {
    auto placesOf = [](const auto& words) { return words.second.places(); };
    const auto& most = *std::ranges::max_element(voting, {}, placesOf);
    int32_t all = (int32_t)(clauses.size() - voting.size());
    for (const auto& words : voting) all += placesOf(words);
    auto put = [&](int32_t places) {
      for (const auto& [at, words] : voting) clauses[at].q = node(words, places);
    };
    if (minMatch >= all) {
      put(0);
      minMatch = (int32_t)clauses.size();
      return;
    }
    if (clauses.size() == 1) {
      put(std::max(minMatch, 1));
      minMatch = 0;
      return;
    }
    put(1);
    if (minMatch <= 1 || placesOf(most) == 1) return;

    // Only one list of words counts its places here.  The units of another one,
    // for other fields, are clauses.
    std::vector<SimpleQueryNode> others;
    for (size_t i = 0, next = 0; i < clauses.size(); i++) {
      const auto* words = next < voting.size() && voting[next].first == i ? &voting[next++] : nullptr;
      if (!words || placesOf(*words) == 1) {
        others.push_back(clauses[i].q);
      } else if (words != &most) {
        for (const Operand* o : words->second.operands) others.push_back(alone(o));
      }
    }
    std::vector<SimpleQueryNode> ways;
    auto beside = nodes(others);
    for (int32_t n = std::max(0, minMatch - (int32_t)others.size()); n <= std::min(minMatch, placesOf(most)); n++) {
      std::vector<SimpleQueryNode> both;
      if (n > 0) both.push_back(node(most.second, n));
      if (n < minMatch) both.push_back(node({.optional = beside, .min_match = minMatch - n}));
      ways.push_back(both.size() == 1 ? both[0] : node({.required = nodes(both)}));
    }
    filters.push_back(ways.size() == 1 ? ways[0] : node({.optional = nodes(ways)}));
    minMatch = 0;
  }

  // ---- units ----

  void addPhrase(Level& level, const Unit& unit, const Scope& scope) {
    auto named = unit.head.empty() ? std::nullopt : bindingOf(unit.name());
    if (unit.slopSuffix == Unit::Slop::MALFORMED) {
      warn("phrase_slop_malformed", "malformed phrase slop suffix consumed; exact slop 0 is used");
    } else if (unit.slopSuffix == Unit::Slop::CLAMPED) {
      warn("phrase_slop_clamped", "phrase slop overflow clamped to INT_MAX");
    }
    auto typed = typedValue(unit, scope, named.has_value());
    auto read = named && !unit.text.empty() ? readValue(*named, typed) : std::nullopt;
    bool canGather = unit.head.empty() || read.has_value();
    if (!read && !unit.text.empty()) read = readValue(scope, typedValue(unit, scope, false));
    if (read && read->omitted) {
      level.endRun();
      return;
    }
    auto phrase = [&]() -> Lowered {
      if (unit.text.empty()) return {};
      if (unit.slopSuffix != Unit::Slop::NONE) {
        auto nonText = std::ranges::find_if(read->fields, std::not_fn(isText));
        if (nonText != read->fields.end()) {
          warn("phrase_slop_inapplicable",
               fmt::format("phrase slop does not apply to non-TEXT field '{}'; "
                           "the quoted value remains an exact match", nonText->name));
        }
      }
      if (read->predicate) return {read->predicate, true};
      return quoted(*read, unit, scope.excluded, canGather);
    };
    if (!canGather) {
      addWithTextName(level, unit, scope, phrase);
      return;
    }
    auto lowered = phrase();
    if (!lowered.fields.empty() && (!defaultAnd || level.pipe || named || lowered.q.path)) {
      Level own;
      add(own, Sign::NONE, lowered);
      lowered = finish(own, 0);
    }
    add(level, unit.sign, lowered);
  }

  // A request limit can admit the old per-field prefixes and reject the typed
  // scorer's joint expansion. Keep the old admission decision in that case.
  bool canGatherQuote(const Binding& binding) {
    if (!gathersIn(binding.fields) || (literalIn(binding.fields) && !scoresCloseness(binding.fields))) return false;
    if (const auto* limits = opts.multiTermLimits;
        limits && limits->limited()) return false;
    const auto& path = binding.fields.front().target->path;
    auto nested = opts.reader && path != resolver().path() ? opts.reader->view(path) : nullptr;
    auto* reader = nested ? nested.get() : opts.reader;
    for (const Field& field : binding.fields) {
      if (!isText(field) || !field.type().hasPositions() || field.target->path != path) return false;
      if (reader) {
        auto segments = reader->field(field.target->physicalName);
        for (size_t i = 0; i < segments.size(); ++i) {
          const auto* record = segments.at(i);
          if (record && record->docsWithField && !FieldType::hasPositions(record->flags)) return false;
        }
      }
    }
    return true;
  }

  // name:"..." or name:( ... ) where the name is not a field, or not for this
  // value: it stays literal text, and what follows is searched on its own
  // (site:"foo bar" from a search box keeps its phrase-ness).  They are two
  // clauses, but a sign covers both, and under AND they are one alternative
  // beside '|'.
  void addWithTextName(Level& level, const Unit& unit, const Scope& scope, auto&& value) {
    Lowered head = word(readValue(scope, {Kind::WORD, unit.head}), unit, scope);
    Lowered rest = value();
    if (unit.sign != Sign::NONE || (defaultAnd && level.pipe)) {
      add(level, unit.sign, both(head, rest));
      return;
    }
    add(level, Sign::NONE, head);
    add(level, Sign::NONE, rest);
    level.tied = defaultAnd && rest.q;
  }

  void addWord(Level& level, const Unit& unit, const Scope& scope, size_t caret) {
    auto named = unit.head.empty() ? std::nullopt : bindingOf(unit.name());
    if (unit.minusUnlessNamed && !named) {
      Unit word{.kind = Kind::WORD};
      word.text = word.token = api::build::arenaStr(arena, fmt::format("-{}", unit.token));
      word.raw = unit.raw;
      word.value = unit.raw;
      word.tokenRange = unit.tokenRange;
      if (word.tokenRange.separator != Unit::RangeSyntax::NO_SEPARATOR) word.tokenRange.separator++;
      addWord(level, word, scope, caret != 0 ? caret + 1 : 0);
      return;
    }

    // Unknown names and values their fields cannot read stay as literal text.
    auto typed = typedValue(unit, scope, false);
    std::optional<ValueReading> read;
    if (named && !unit.text.empty()) {
      read = readValue(*named, typedValue(unit, scope, true));
      if (!read) typed = literal(typed);
    } else if (!unit.head.empty() && unit.kind == Kind::PREFIX && unit.text.empty()) {
      if (Lowered exists = hasValue(unit.name()); exists.q) {
        add(level, unit.sign, exists);
        return;
      }
    }

    bool qualified = read.has_value();
    if (qualified) {
      caret = caret > unit.head.size() ? caret - unit.head.size() : 0;
    } else {
      read = readValue(scope, typed);
    }
    if (read->omitted) {
      level.endRun();
      return;
    }
    if (read->predicate) {
      add(level, unit.sign, {read->predicate, true});
      return;
    }
    Kind kind = read->kind;
    auto text = read->text;
    std::optional<int32_t> edits = unit.edits;
    if (edits == -1) edits = 0;
    if (kind == Kind::FUZZY && edits > 2) {
      warn("fuzzy_clamped",
           fmt::format("fuzzy edit distance {} clamped to the supported maximum of 2", *edits));
      edits = 2;
    }
    if (kind == Kind::PREFIX) {
      add(level, unit.sign, perField(*read, [&](const Field& f) {
        api::PrefixQuery prefix;
        prefix.field = f.name;
        prefix.prefix = text;
        return prefix;
      }));
    } else if (kind == Kind::FUZZY && edits != 0) {  // foo~0 is a plain word
      add(level, unit.sign, perField(*read, [&](const Field& f) {
        api::FuzzyQuery fuzzy;
        fuzzy.field = f.name;
        fuzzy.term = text;
        fuzzy.max_edits = edits;  // unset = AUTO by term length
        return fuzzy;
      }));
    } else {
      if (qualified) level.at++;
      add(level, unit.sign, unit.kind == Kind::WORD ? word(*read, unit, scope, caret) : match(*read));
    }
  }

  // Quoted text takes the natural arm per field type: a positional
  // PhraseQuery for analyzed TEXT, or all of its words where the field cannot
  // tell a phrase; for unanalyzed STRING/ID the whole quoted text is one exact
  // term, so it is a plain Match.
  Lowered quoted(const ValueReading& read, const Unit& unit, bool excluded, bool canGather) {
    const Binding& binding = *read.binding;
    auto exact = [&](const Field& f) -> api::Query {
      bool text = f.type().type() == FieldType::Type::TEXT;
      if (text && ((TextFieldType&) f.type()).matchesPhrases()) {
        api::PhraseQuery phrase;
        phrase.field = f.name;
        phrase.text = unit.text;
        phrase.slop = unit.slop;
        phrase.analyzer = opts.analyzer;
        return asQuery(phrase);
      }
      return asQuery(matchLeaf(f, value(read.literal(f)), api::Match_::Operator::AND));
    };
    auto completes = [&](const Field& f) {
      return f.prefix && isText(f) && ((TextFieldType&)f.type()).hasPositions();
    };
    if (unit.openQuote && &unit == caretUnit && caretOffset == unit.text.size()
        && !excluded && !binding.filter && unit.sign != Sign::PROHIBITED
        && std::ranges::any_of(binding.fields, completes)) {
      auto path = commonPath(binding.fields);
      boost::container::small_vector<SimpleQueryQuote::Field, 8> leaves;
      forFields(read.fields, path, [&](const Field& f) {
        leaves.push_back({completes(f) ? nullptr : message(exact(f)), f.name, f.weight, f.fixedPrefixLengthWeight()});
      });
      auto* quote = api::build::allocMessage<SimpleQueryQuote>(arena);
      std::ranges::copy(leaves, api::build::allocArray(quote->fields, leaves.size(), arena));
      quote->text = unit.text;
      quote->analyzer = opts.analyzer;
      quote->tie = opts.tie;
      SimpleQueryNode q{.quote = quote, .path = path};
      if (canGather && leaves.size() == binding.fields.size() && canGatherQuote(binding)) {
        gatheredQuote = true;
        return {.q = q, .fields = binding.fields, .text = unit.text, .caret = caretOffset};
      }
      bool speaks = false;
      forFields(read.fields, path, [&](const Field& f) {
        if (!speaks && completes(f)) speaks = speaksAtCaret(f, unit.text, caretOffset);
      });
      return {q, false, !speaks && read.silent};
    }
    return perField(read, exact);
  }

  bool speaksAtCaret(const Field& f, std::string_view text, size_t caret) {
    auto& chain = textChain(f);
    auto keepStop = chain.keepStopWord(text, caret);
    chain.reset();
    return chain.tail->incrementToken();
  }

  static bool prefixValue(const Field& f) { return f.prefix && f.valueWord(); }
  static bool beginsValue(const Lowered& word) {
    return word.caret != 0 && std::ranges::any_of(word.fields, prefixValue);
  }

  // A word without quotes, '*' and '~'.  One with a space in it is meant as it is.
  Lowered word(const ValueReading& read, const Unit& unit, const Scope& scope, size_t caret = 0) {
    const Binding& binding = *read.binding;
    auto text = read.text;
    Lowered out = match(read);
    if (!gathersIn(binding.fields) || scope.excluded || unit.sign == Sign::PROHIBITED || binding.filter) return out;
    if (literalIn(binding.fields) && between(binding.fields).empty() && !scoresCloseness(binding.fields)) return out;
    if (std::ranges::none_of(binding.fields, isText) && !hasValueSynonyms(binding.fields)
        && (caret == 0 || std::ranges::none_of(binding.fields, prefixValue))) return out;
    for (Cursor cur(text); !cur.atEnd(); cur.advance()) {
      if (cur.wsLen()) return out;
    }
    out.fields = binding.fields;
    out.text = text;
    out.named = !binding.name.empty();
    out.caret = caret;
    if (caret != 0 && out.silent) {
      out.silent = std::ranges::none_of(binding.fields, [&](const Field& f) {
        if (prefixValue(f)) return true;
        return f.prefix && isText(f) && speaksAtCaret(f, text, caret);
      });
    }
    return out;
  }

  // Words, or one exact value: a filter needs all the terms analysis makes of it.
  Lowered match(const ValueReading& read) {
    auto op = read.binding->filter ? api::Match_::Operator::AND : opts.operator_;
    const api::Val* plain = value(read.text);
    const api::Val* year = read.year.empty() ? plain : value(read.year);
    return perField(read, [&](const Field& f) {
      return matchLeaf(f, f.type().type() == FieldType::DATE ? year : plain, op);
    });
  }

  api::Match matchLeaf(const Field& field, const api::Val* val, api::Match_::Operator op) {
    api::Match match;
    match.field = field.name;
    match.val = val;
    // the operator combines the terms that analysis makes of the text, and
    // unanalyzed STRING/ID matches are single terms
    if (field.type().type() == FieldType::Type::TEXT) {
      match.operator_ = op;
      match.analyzer = opts.analyzer;
    }
    return match;
  }

  // ---- arena emission ----

  // Expand a per-field leaf over the fields that can hold the value: one
  // field emits the leaf directly; several emit a group that scores as the tie
  // says, and none a group that matches nothing.
  template <typename Make>
  Lowered perField(const ValueReading& read, Make&& make) {
    const Binding& binding = *read.binding;
    auto weighted = [&](const Field& f) {
      api::Query leaf = asQuery(make(f));
      if (f.weight == 1.0f) return leaf;
      api::BoostQuery boost;
      boost.query = message(leaf);
      boost.boost = f.weight;
      return asQuery(boost);
    };
    auto path = commonPath(binding.fields);
    boost::container::small_vector<api::Query, 8> leaves;
    forFields(read.fields, path, [&](const Field& f) { leaves.push_back(weighted(f)); });
    SimpleQueryNode q = node(anyField(leaves, binding.filter ? 1.0f : opts.tie));
    q.path = path;
    return {q, binding.filter, read.silent};
  }

  size_t namePrefix(std::optional<std::string_view> path) {
    size_t outer = resolver().path().size();
    return path ? path->size() + 1 - (outer > 0 ? outer + 1 : 0) : 0;
  }

  void forFields(std::span<const Field> fields, std::optional<std::string_view> path, auto&& visit) {
    size_t prefix = namePrefix(path);
    for (Field f : fields) {
      f.name.remove_prefix(prefix);
      visit(f);
    }
  }

  // Words that are looked up together have their fields in one nested row.  What
  // stands beside them is no different, if all of its fields are in one path.
  std::optional<std::string_view> commonPath(std::span<const Field> fields) {
    if (fields.empty()) return std::nullopt;
    const std::string& path = fields.front().target->path;
    if (!gathersIn(fields) || literalIn(fields) || path == resolver().path()) return std::nullopt;
    bool same = std::ranges::all_of(fields, [&](const Field& f) { return f.target->path == path; });
    return same ? std::optional<std::string_view>(path) : std::nullopt;
  }

  const api::Query* anyField(std::span<const api::Query> leaves, float tie) {
    if (leaves.size() == 1) return message(leaves[0]);
    if (tie != 1.0f && !leaves.empty()) {
      api::DisMaxQuery best;
      std::ranges::copy(leaves, api::build::allocArray(best.queries, leaves.size(), arena));
      best.tie = tie;
      return message(best);
    }
    api::BooleanQuery bq;
    std::ranges::copy(leaves, api::build::allocArray(bq.optional, leaves.size(), arena));
    return message(bq);
  }

  static api::Query asQuery(api::Query q) { return q; }
  template <typename Arm>
  static api::Query asQuery(const Arm& arm) {
    api::Query q;
    q.kind = arm;
    return q;
  }

  template <typename Arm>
  const api::Query* message(const Arm& arm) {
    auto* q = api::build::allocMessage<api::Query>(arena);
    *q = asQuery(arm);
    return q;
  }

  static SimpleQueryNode node(const api::Query* unit) { return {.unit = unit}; }
  SimpleQueryNode node(const SimpleQueryClauses& lists) {
    auto* clauses = api::build::allocMessage<SimpleQueryClauses>(arena);
    *clauses = lists;
    return {.clauses = clauses};
  }

  template <typename Range, typename Proj = std::identity>
  std::span<const SimpleQueryNode> nodes(const Range& from, Proj proj = {}) {
    std::span<const SimpleQueryNode> out;
    std::ranges::transform(from, api::build::allocArray(out, std::ranges::size(from), arena), proj);
    return out;
  }

  SimpleQueryNode matchAll() { return node(message(true)); }

  const api::Val* value(std::string_view text) {
    auto* val = api::build::allocMessage<api::Val>(arena);
    val->kind = text;
    return val;
  }

  void warn(std::string_view code, std::string_view message) {
    for (const auto& w : warnings.finish()) {
      if (w.code == code) return;  // one declaration per degradation kind
    }
    warnings.emplace_back(api::Warning{code, api::build::arenaStr(arena, message)});
  }

  // ---- schema consultation (arm selection only; text stays uninterpreted) ----

  static bool isText(const Field& f) { return f.type().type() == FieldType::Type::TEXT; }

  static bool canScoreWords(const ResolvedFieldHandle* field) {
    return field && field->fieldType->indexed() && field->fieldType->supports(FieldType::FREE_TEXT);
  }

  // A name filters where no field of it can add a score.  A dimension of a sparse
  // vector is no word, but it has a weight.
  static bool canScore(const ResolvedFieldHandle* field) {
    return canScoreWords(field) || (field && field->fieldType->type() == FieldType::SPARSE_VECTOR);
  }

  FieldResolver& resolver() {
    return opts.fieldResolver ? *opts.fieldResolver : *localFields;
  }

  const ResolvedFieldHandle* fieldFor(std::string_view name, OpClass op) {
    try {
      return &resolver().resolve(name, op);
    } catch (const RequestError&) {
      return nullptr;
    }
  }

  const ResolvedFieldHandle* queryableFor(std::string_view name) {
    auto* target = fieldFor(name, OpClass::SEARCH);
    return target && (termQueryable(*target->fieldType) || columnMatchQueryable(*target->fieldType))
        ? target : nullptr;
  }

  // The key path that a name leads to in a flattened field, empty for the field
  // itself, which every one of its key paths is a part of.
  static std::string_view keyPath(const ResolvedFieldHandle& target) { return target.flatPrefix.c_str(); }

  // Phone keyboards write the first letter large.
  static std::string smallLetters(std::string_view name) {
    std::string small(name);
    for (char& c : small) {
      if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return small;
  }

  const Binding* ownName(std::string_view name) {
    auto own = ownNames.find(smallLetters(name));
    return own == ownNames.end() ? nullptr : &own->second;
  }

  // The qualifier without fields that lets a name stand for a field of the
  // schema, or null.  A flattened field brings its key paths along.  Patterns
  // follow FieldPattern.h: engine names, __self and hidden outputs have to be
  // written out, and variants take a pattern with "__".
  const api::Qualifier* schemaName(std::string_view name, const ResolvedFieldHandle* target) {
    std::string_view path = target ? keyPath(*target) : std::string_view{};
    std::string_view field = path.empty() ? name : name.substr(0, name.size() - path.size() - 1);
    bool variant = field.contains("__");
    bool writtenOut = name.starts_with('_')
        || (variant && target && (target->role == FieldRole::PRIMARY || target->fieldType->hiddenOutput()));
    for (const Entry* entry : schemaNames) {
      std::string_view listed = entry->first;
      bool found = listed.contains('*')
          ? !writtenOut && (!variant || listed.contains("__")) && globMatch(listed, name)
          : listed == name || listed == field;
      if (found) return &entry->second;
    }
    return nullptr;
  }

  // What a head searches, or nothing (degrade to text): one of the request's
  // own names, or a queryable field that it lets be typed.
  std::optional<Binding> bindingOf(std::string_view name) {
    if (const Binding* own = ownName(name)) return *own;
    if (schemaNames.empty()) return std::nullopt;
    auto* target = queryableFor(name);
    auto* qualifier = target ? schemaName(name, target) : nullptr;
    if (!qualifier) return std::nullopt;
    Field field{name, target, 1.0f, !opts.caret || completes(*target)};
    if (const Field* specified = settingsOf(*target)) {
      field.proximity = specified->proximity;
      field.typos = specified->typos;
      field.spacing = specified->spacing;
      field.synonyms = specified->synonyms;
      field.prefixLengthWeight = specified->prefixLengthWeight;
    }
    bool filter = qualifier->filter.value_or(false) || !canScore(target);
    std::optional<FieldTypoPolicy> typos;
    if (qualifier->typos) {
      // A pattern also lets fields be typed that have no closest values.
      if (filter && target->fieldType->type() == FieldType::STRING) {
        typos = FieldTypoOptions{{}, {}, false}.resolve(&*qualifier->typos, {}, opts.query);
      } else if (!filter) {
        applyQualifierTypos(field, *qualifier->typos);
      }
    }
    bool eligible = filter && greedyField(*target);
    checkGreedy(*qualifier, eligible);
    return Binding{name, list(std::span(&field, 1)), filter, typos, eligible && qualifier->greedy.value_or(opts.searchBox)};
  }

  // name:* as a query, or null (degrade to text).
  Lowered hasValue(std::string_view name) {
    if (const Binding* own = ownName(name)) return hasValue(name, *own);
    if (schemaNames.empty()) return {};
    auto* target = fieldFor(name, OpClass::EXISTS);
    auto* qualifier = schemaName(name, target);
    if (!qualifier) return {};
    if (!target) {
      if (!fieldFor(name, OpClass::RETRIEVE)) warnUnknown(name);  // or known, but only to be retrieved
      return {};
    }
    if (!recordsPresence(*target)) {
      warnPresence(name);
      return {};
    }
    return {node(message(exists(name))), qualifier->filter.value_or(false) || !canScore(fieldFor(name, OpClass::SEARCH))};
  }

  Lowered hasValue(std::string_view name, const Binding& own) {
    // Which fields a name leads to is a question of its own here: it can be
    // another field that is searched.
    std::vector<std::pair<std::string_view, std::string_view>> seen;
    std::vector<api::Query> any;
    auto add = [&](std::string_view field) {
      auto* target = fieldFor(field, OpClass::EXISTS);
      if (!target || !recordsPresence(*target)) return;
      std::pair<std::string_view, std::string_view> place{target->physicalName, keyPath(*target)};
      if (std::ranges::contains(seen, place)) return;
      seen.push_back(place);
      any.push_back(exists(field));
    };
    for (const auto& f : opts.qualifiers.at(own.name).fields) add(f.field);
    if (any.empty()) {
      warnPresence(name);
      return {};
    }
    const api::Query* one = anyField(any, own.filter ? 1.0f : opts.tie);
    if (own.filter) return {node(one), true};
    api::ConstantScoreQuery constant;  // the same score, required or not, however many fields there are
    constant.query = one;
    return {node(message(constant))};
  }

  static api::Query exists(std::string_view field) {
    api::ExistsQuery exists;
    exists.field = field;
    return asQuery(exists);
  }

  static bool recordsPresence(const ResolvedFieldHandle& target) {
    return target.fieldType->indexed() || target.fieldType->hasColumn();
  }

  void warnUnknown(std::string_view name) {
    warn("exists_field_unknown",
         fmt::format("field '{}' is unknown; field:* was treated as text", name));
  }

  void warnPresence(std::string_view name) {
    warn("exists_field_unqueryable",
         fmt::format("field '{}' is neither indexed nor column-stored; field:* was treated as text", name));
  }

  static bool ordered(const Field& field) {
    switch (field.type().type()) {
      case FieldType::INT: case FieldType::FLOAT: case FieldType::DOUBLE: case FieldType::DECIMAL: case FieldType::DATE:
        return true;
      default: return false;
    }
  }

  static bool hasRange(const Binding& binding, const ParsedValue& typed) {
    using Syntax = Unit::RangeSyntax;
    return binding.filter && (typed.kind == Kind::WORD || typed.kind == Kind::PREFIX)
        && (typed.range.comparison != Syntax::Comparison::NONE || typed.range.separator != Syntax::NO_SEPARATOR)
        && std::ranges::all_of(binding.fields, ordered);
  }

  static std::optional<Bounds> rangeBounds(std::string_view text, const Unit::RangeSyntax& syntax) {
    using Comparison = Unit::RangeSyntax::Comparison;
    if (syntax.comparison != Comparison::NONE) {
      bool inclusive = syntax.comparison == Comparison::GTE || syntax.comparison == Comparison::LTE;
      auto end = text.substr(inclusive ? 2 : 1);
      if (end.empty()) return std::nullopt;
      if (syntax.comparison == Comparison::GT || syntax.comparison == Comparison::GTE) {
        return Bounds{.lower = end, .lowerInclusive = inclusive};
      }
      return Bounds{.upper = end, .upperInclusive = inclusive};
    }
    auto lower = text.substr(0, syntax.separator);
    auto upper = text.substr(syntax.separator + 2);
    if (lower.empty() && upper.empty()) return std::nullopt;
    if (lower == "*" && syntax.firstStar) lower = {};
    if (upper == "*" && syntax.lastStar) upper = {};
    return Bounds{lower, upper};
  }

  // Match and Range normally resolve through different operation classes.
  // A selector pins a range to the field that supplies the qualifier's values.
  std::optional<std::string_view> rangeField(const Field& field) {
    const auto& search = *field.target;
    auto sameField = [&](std::string_view spelling) {
      auto* target = fieldFor(spelling, OpClass::VALUE);
      return target && target->physicalName == search.physicalName && target->path == search.path
          && target->flatPrefix == search.flatPrefix;
    };
    if (sameField(field.name)) return field.name;
    auto spelling = std::string_view(search.physicalName);
    size_t outer = resolver().path().size();
    if (outer != 0) spelling.remove_prefix(outer + 1);
    if (search.role == FieldRole::PRIMARY) {
      spelling = api::build::arenaStr(arena, fmt::format("{}__self", spelling));
    }
    if (sameField(spelling)) return spelling;
    return std::nullopt;
  }

  api::RangeQuery rangeLeaf(std::string_view field, const Bounds& bounds) {
    api::RangeQuery range;
    range.field = field;
    if (!bounds.lower.empty()) (bounds.lowerInclusive ? range.gte : range.gt) = value(bounds.lower);
    if (!bounds.upper.empty()) (bounds.upperInclusive ? range.lte : range.lt) = value(bounds.upper);
    return range;
  }

  // From the least to the greatest value in any of the fields, if every segment
  // that has values knows its own.
  std::optional<FieldType::IntWindow> numericBounds(std::span<const Field> fields) const {
    if (!opts.reader) return std::nullopt;
    FieldType::IntWindow pooled{INT64_MAX, INT64_MIN};
    for (const Field& field : fields) {
      auto nested = field.target->path != opts.reader->path() ? opts.reader->view(field.target->path) : nullptr;
      const auto* reader = nested ? nested.get() : opts.reader;
      auto segments = reader->field(field.target->physicalName);
      for (size_t i = 0; i < segments.size(); i++) {
        const auto* record = segments.at(i);
        if (!record || record->docsWithField == 0) continue;
        const auto* bounds = record->scalarBounds();
        if (!bounds || bounds->empty()) return std::nullopt;
        pooled.lo = std::min(pooled.lo, bounds->min);
        pooled.hi = std::max(pooled.hi, bounds->max);
      }
    }
    if (pooled.lo > pooled.hi) return std::nullopt;  // no document has a value
    return pooled;
  }

  auto numericDomains(std::span<const Field> fields) const {
    // A name over fields with the same encoding has one shared extent.
    bool shared = fields.size() > 1 && std::ranges::all_of(fields, [&](const Field& field) {
      const auto& first = fields.front().type();
      return numericPrefixField(field) && field.type().type() == first.type()
          && field.type().segmentTypeParameters() == first.segmentTypeParameters();
    });
    auto pooled = shared ? numericBounds(fields) : std::nullopt;
    return [this, shared, pooled](const Field& field) {
      return shared ? pooled : numericBounds(std::span(&field, 1));
    };
  }

  RangeReading readRanges(const Binding& binding, Bounds bounds, RangeOrder order = RangeOrder::AS_TYPED,
                          const NumericPrefix* upper = nullptr) {
    auto path = commonPath(binding.fields);
    size_t prefix = namePrefix(path);
    Bounds dates = bounds;
    if (std::ranges::any_of(binding.fields, [](const Field& f) { return f.type().type() == FieldType::DATE; })) {
      if (auto year = calendarYear(bounds.lower); !year.empty()) dates.lower = year;
      if (auto year = calendarYear(bounds.upper); !year.empty()) dates.upper = year;
    }
    boost::container::small_vector<api::Query, 8> leaves;
    bool empty = true;
    bool beginning = false;
    auto domain = numericDomains(upper ? binding.fields : std::span<const Field>());
    for (const auto& field : binding.fields) {
      auto name = rangeField(field);
      if (!name) return {};
      const auto& ends = field.type().type() == FieldType::DATE ? dates : bounds;
      auto range = rangeLeaf(name->substr(prefix), ends);
      bool completed = false;
      if (upper && numericPrefixField(field) && upper->accepts(field.type())) {
        if (auto limits = domain(field)) {
          auto exact = numericValue(field, ends.upper);
          if (!exact || exact->empty() || exact->lo < limits->lo) {
            if (const auto* last = prefixUpper(*upper, field.type(), *limits)) {
              (bounds.upperInclusive ? range.lte : range.lt) = last;
              completed = true;
            }
          }
        }
      }
      auto ptr = [](const auto& val) -> const api::Val* { return val ? &*val : nullptr; };
      auto literals = rangeBoundLiterals(ptr(range.gte), ptr(range.gt), ptr(range.lte), ptr(range.lt), field.name);
      try {
        auto window = foldRangeBounds(literals, {}, [&](const api::Val& val, FieldType::LiteralUse use) {
          return field.type().coerceIntWindow(val, use, field.name, opts.coerceContext);
        });
        empty &= window.empty() && !window.granuleSkipped;
      } catch (const RequestError& e) {
        if (e.code != "invalid_value") throw;
        continue;  // as for one value, the fields that can read the ends answer
      }
      leaves.push_back(asQuery(range));
      beginning |= completed;
    }
    if (leaves.empty()) return {};
    bool reversed = order == RangeOrder::OPEN || (empty && !bounds.lower.empty() && !bounds.upper.empty());
    if (reversed && order != RangeOrder::AS_TYPED) {
      for (auto& leaf : leaves) {
        auto& range = std::get<api::RangeQuery>(leaf.kind);
        range.lt.reset();
        range.lte.reset();
      }
    }
    SimpleQueryNode query = node(anyField(leaves, 1.0f));
    query.path = path;
    return {query, reversed, beginning};
  }

  static bool numericPrefixField(const Field& field) {
    return NumericPrefix::supports(field.type()) && field.type().hasColumn();
  }

  std::optional<FieldType::IntWindow> numericValue(const Field& field, std::string_view text) const {
    return field.type().tryCoerceIntWindow(coerce::scalarVal(text), FieldType::LiteralUse::MATCH,
                                          field.name, opts.coerceContext);
  }

  const api::Val* prefixUpper(const NumericPrefix& prefix, const FieldType& type,
                              const FieldType::IntWindow& domain) {
    auto intervals = prefix.intervals(type);
    auto end = std::ranges::upper_bound(intervals, domain.hi, {}, &PointsReader::ValueRange::lo);
    if (end == intervals.begin() || std::prev(end)->hi < domain.lo) return nullptr;
    auto last = std::min(domain.hi, std::prev(end)->hi);
    auto* bound = api::build::allocMessage<api::Val>(arena);
    switch (type.type()) {
      case FieldType::FLOAT: bound->kind = sortableInt32ToFloat((int32_t)last); break;
      case FieldType::DOUBLE: bound->kind = sortableInt64ToDouble(last); break;
      case FieldType::DECIMAL:
        if (!opts.coerceContext.decimalScaled) {
          int scale = static_cast<const DecimalFieldType&>(type).scale;
          bound->kind = api::build::arenaStr(arena, fmt::format("{}e-{}", last, scale));
          break;
        }
        [[fallthrough]];
      default: bound->kind = last; break;
    }
    return bound;
  }

  api::PrefixQuery prefixLeaf(const Field& field, std::string_view text) {
    api::PrefixQuery leaf;
    leaf.field = field.name;
    leaf.prefix = text;
    leaf.case_insensitive = field.valueWord() && caseable(field, normalized(field, text));
    return leaf;
  }

  SimpleQueryNode readPrefix(const Binding& binding, const ParsedValue& typed) {
    auto numeric = NumericPrefix::parse(typed.text);
    const api::Val* literalValue = tooShort(binding, typed.text) ? value(literal(typed).text) : nullptr;
    boost::container::small_vector<Field, 8> accepted;
    for (const Field& field : binding.fields) {
      if (numericPrefixField(field)) {
        if (numeric && numeric->accepts(field.type())) accepted.push_back(field);
      } else if (literalValue ? holds(field, Kind::WORD, literalValue->asString())
                              : (field.type().indexed() && field.type().supports(FieldType::PREFIX))) {
        accepted.push_back(field);
      }
    }
    if (accepted.empty() && !literalValue) return {};
    ValueReading read{&binding, typed.kind, typed.text, accepted};
    return perField(read, [&](const Field& field) {
      if (literalValue && field.valueWord()) return asQuery(matchLeaf(field, literalValue, api::Match_::Operator::AND));
      return asQuery(prefixLeaf(field, typed.text));
    }).q;
  }

  ParsedValue literal(ParsedValue typed) {
    if (!typed.suffix.empty()) typed.text = api::build::arenaStr(arena, fmt::format("{}{}", typed.text, typed.suffix));
    return {Kind::WORD, typed.text};
  }

  ParsedValue typedValue(const Unit& unit, const Scope& scope, bool named) const {
    Kind kind = unit.kind == Kind::FUZZY && unit.edits == 0 ? Kind::WORD : unit.kind;
    bool phrase = unit.kind == Kind::PHRASE;
    ParsedValue typed{kind, named || phrase ? unit.text : unit.token,
                      named ? unit.valueRange : unit.tokenRange, unit.suffix};
    bool rangeStar = unit.kind == Kind::PREFIX && typed.range.separator != Unit::RangeSyntax::NO_SEPARATOR;
    if (unit.kind == Kind::WORD || rangeStar || phrase) {
      typed.source = phrase ? unit.quote : named || unit.head.empty() ? unit.value : unit.raw;
      if (rangeStar) typed.source->end = unit.raw.end;
      if (named) typed.name = unit.name();
    }
    typed.closedQuote = phrase && !unit.openQuote;
    typed.joined = unit.joinedPrefix.has_value();
    typed.joinedBeginning = unit.joinedBeginning;
    typed.joinedNearest = unit.joinedNearest;
    typed.nearestReading = unit.nearestReading;
    typed.excluded = scope.excluded || (unit.sign == Sign::PROHIBITED && (!unit.minusUnlessNamed || named));
    return typed;
  }

  size_t report(const Binding& binding, const ParsedValue& typed, ValueChange change) {
    if (opts.facetCaret) return 0;
    assert(typed.source && typed.source->start >= reportedByte);
    reportedPoint += fuzzy_units::count(inputText.substr(reportedByte, typed.source->start - reportedByte));
    int32_t start = reportedPoint;
    reportedPoint += fuzzy_units::count(inputText.substr(typed.source->start, typed.source->end - typed.source->start));
    reportedByte = typed.source->end;
    values.emplace_back(api::TypedValue{start, reportedPoint, typed.name.empty() ? binding.name : typed.name, change});
    if (typed.joined) joinedValues.emplace_back(values.size() - 1);
    return values.size() - 1;
  }

  bool atValue(const ParsedValue& typed) const {
    return valueCaret && typed.source && !typed.closedQuote
        && *valueCaret >= typed.source->start && *valueCaret <= typed.source->end;
  }

  bool canOmit(const Binding& binding, const ParsedValue& typed) const {
    return atValue(typed) && binding.filter && std::ranges::none_of(binding.fields, isText);
  }

  std::optional<ValueReading> unreadableValue(const Binding& binding, const ParsedValue& typed) {
    if (canOmit(binding, typed)) {
      report(binding, typed, ValueChange::LEFT_OUT);
      return ValueReading{.binding = &binding, .kind = typed.kind, .text = typed.text, .omitted = true};
    }
    unreadable(binding, typed.text);
    return std::nullopt;
  }

  bool mayComplete(const Binding& binding, const ParsedValue& typed) const {
    return atValue(typed) && binding.filter && !typed.excluded;
  }

  static bool caseable(const Field& field, std::string_view term) {
    if (field.type().type() != FieldType::STRING || !field.target->flatPrefix.empty()
        || !field.type().supports(FieldType::PATTERN)) return false;
    if (term.empty() || term.size() > PackedTerm::MAX_LEN) return false;
    for (size_t i = 0; i < term.size();) {
      int width = fuzzy_units::sequenceAt(term, i);
      if (!width) return false;
      i += (size_t)width;
    }
    return true;
  }

  static bool sameLetters(std::string_view a, std::string_view b) {
    auto take = [](std::string_view& text) {
      int n = fuzzy_units::sequenceAt(text, 0);
      const auto* bytes = (const uint8_t*)text.data();
      uint32_t cp = n > 1 ? fuzzy_units::decodeSequence(bytes, n)
          : (uint32_t)bytes[0] | (n == 0 ? fuzzy_units::INVALID_UNIT : 0);
      text.remove_prefix((size_t)std::max(1, n));
      return automaton::simpleCaseFold(cp);
    };
    while (!a.empty() && !b.empty()) {
      if (take(a) != take(b)) return false;
    }
    return a.empty() && b.empty();
  }

  std::optional<SimpleQueryNearestField> nearestField(const Field& field, std::string_view term,
      const FieldTypoPolicy& policy, std::optional<std::string_view> path, bool joined = false,
      std::string_view lead = {}) {
    if (!field.type().supports(FieldType::FUZZY)) return std::nullopt;
    using Mode = TypedWords::NoEdits;
    auto protects = [&](Mode mode) { return ((uint8_t)policy.corrections.noEdits & (uint8_t)mode) != 0; };
    auto [one, two] = policy.corrections.lengths.value_or(std::pair(4, 7));
    auto editable = term.substr(lead.size());
    int length = fuzzy_units::count(term);
    if (editable.empty() || length < one) return std::nullopt;
    int edits = length >= two ? 2 : 1;
    int twoFrom = 0;
    if (joined && edits == 2 && fuzzy_units::count(editable.substr(0, editable.find(' '))) < two) {
      if (fuzzy_units::count(editable) < two) edits = 1;
      else twoFrom = two;
    }
    return SimpleQueryNearestField{field.name.substr(namePrefix(path)), term, edits, protects(Mode::DIGITS),
                                   protects(Mode::FIRST_LETTER), lead, twoFrom};
  }

  bool allowsNearest(const Field& field, std::string_view editable, std::string_view normalizedRun,
                     const FieldTypoPolicy& policy, bool joined) {
    auto protection = (uint8_t)policy.corrections.noEdits;
    if ((protection & (uint8_t)TypedWords::NoEdits::DIGIT_WORDS) && hasDecimalDigit(editable)) return false;
    for (auto word : policy.noEditWords) {
      auto protectedWord = normalized(field, word);
      if (sameLetters(normalizedRun, protectedWord)) return false;
      if (!joined) continue;
      for (auto part = editable; !part.empty();) {
        size_t space = part.find(' ');
        if (sameLetters(part.substr(0, space), protectedWord)) return false;
        if (space == std::string_view::npos) break;
        part.remove_prefix(space + 1);
      }
    }
    return true;
  }

  SimpleQueryReadings stringArms(const ValueReading& read, bool mayBegin, const FieldTypoPolicy* policy) {
    const api::Val* literal = value(read.text);
    auto arm = [&](std::span<const Field> fields, auto&& make) -> const api::Query* {
      if (fields.empty()) return nullptr;
      ValueReading selected = read;
      selected.fields = fields;
      return perField(selected, make).q.unit;
    };
    boost::container::small_vector<Field, 8> caseless, prefixes;
    boost::container::small_vector<SimpleQueryNearestField, 8> nearest;
    auto path = policy ? commonPath(read.binding->fields) : std::nullopt;
    for (const auto& f : read.fields) {
      auto term = normalized(f, read.text);
      bool canIgnoreCase = caseable(f, term);
      if (canIgnoreCase) caseless.push_back(f);
      if (mayBegin && f.prefix && f.type().supports(FieldType::PREFIX) && !term.empty()) {
        prefixes.push_back(f);
      }
      if (policy && canIgnoreCase) {
        if (auto candidate = nearestField(f, term, *policy, path);
            candidate && allowsNearest(f, term, term, *policy, false)) {
          candidate->term = api::build::arenaStr(arena, term);
          nearest.push_back(*candidate);
        }
      }
    }
    bool limited = !prefixes.empty() && tooShort({read.binding->name, prefixes, true}, read.text);
    auto ignoresCase = [&](const Field& f) {
      return std::ranges::any_of(caseless, [&](const Field& eligible) { return eligible.target == f.target; });
    };
    const auto* otherCase = arm(caseless, [&](const Field& f) {
      auto leaf = matchLeaf(f, literal, api::Match_::Operator::AND);
      leaf.case_insensitive = true;
      return leaf;
    });
    const auto* beginning = limited ? nullptr : arm(prefixes, [&](const Field& f) {
      api::PrefixQuery leaf;
      leaf.field = f.name;
      leaf.prefix = read.text;
      leaf.case_insensitive = ignoresCase(f);
      return leaf;
    });
    SimpleQueryReadings arms{nullptr, otherCase, beginning, {}, 0, limited, false};
    std::ranges::copy(nearest, api::build::allocArray(arms.nearest, nearest.size(), arena));
    return arms;
  }

  SimpleQueryNode stringReadings(const ValueReading& read, const ParsedValue& typed) {
    const Binding& binding = *read.binding;
    bool enabled = binding.typos && !binding.typos->corrections.off && !opts.excluded && !typed.excluded;
    if ((!opts.searchBox && !enabled && !typed.joined) || !typed.source || !binding.filter || read.fields.empty()
        || !std::ranges::all_of(read.fields, [](const Field& f) {
          return f.valueWord() && f.type().indexed() && f.target->flatPrefix.empty();
        })) {
      return {};
    }
    auto path = commonPath(binding.fields);
    auto* policy = enabled && !typed.closedQuote && !typed.joined ? &*binding.typos : nullptr;
    auto arms = stringArms(read, typed.joinedNearest.empty() && mayComplete(binding, typed), policy);
    if (typed.joined) arms.nearest = typed.joinedNearest;
    arms.nearestReading = typed.nearestReading;
    if (!typed.joined && !arms.otherCase && !arms.beginning && !arms.limitedBeginning && arms.nearest.empty()) return {};
    arms.exact = match(read).q.unit;
    arms.value = report(binding, typed, ValueChange::AS_TYPED);
    bool plainBeginning = typed.kind == Kind::WORD && (arms.beginning || arms.limitedBeginning);
    if (plainBeginning && !typed.joinedBeginning && !opts.facetCaret) caretValue = arms.value;
    arms.beginningFirst = plainBeginning && (typed.joinedBeginning || opts.caretAsBeginning);
    auto* readings = api::build::allocMessage<SimpleQueryReadings>(arena);
    *readings = arms;
    return {.readings = readings, .path = path};
  }

  static bool allOfType(const Binding& binding, FieldType::Type type) {
    return std::ranges::all_of(binding.fields, [type](const Field& f) { return f.type().type() == type; });
  }

  ValueReading readValue(const Scope& scope, ParsedValue typed) {
    for (auto* s = &scope; s; s = s->outer) {
      if (auto read = readValue(s->binding, typed)) return *read;
      if (hasRange(s->binding, typed)) typed = literal(typed);
    }
    std::unreachable();  // the request's free-text fields always have a reading
  }

  static bool digit(char c) { return c >= '0' && c <= '9'; }

  // Date math keeps a year a single literal with calendar boundaries in the request zone.
  std::string_view calendarYear(std::string_view text) {
    if (text.size() != 4 || !std::ranges::all_of(text, digit)) return {};
    return api::build::arenaStr(arena, fmt::format("{}-01||/y", text));
  }

  // Every edge is a complete date literal in the request frame. In particular
  // the last day of a month is determined before the zone is applied.
  std::optional<Bounds> dateBeginning(std::string_view text) {
    auto padded = [&](size_t width, char first, char last, std::string_view suffix) -> Bounds {
      return {api::build::arenaStr(arena, fmt::format("{}{}{}", text, std::string(width, first), suffix)),
              api::build::arenaStr(arena, fmt::format("{}{}{}", text, std::string(width, last), suffix))};
    };
    if (!text.empty() && text.size() < 4 && std::ranges::all_of(text, digit)) {
      return padded(4 - text.size(), '0', '9', "-01||/y");
    }
    if (text.size() == 5 && text.back() == '-' && std::ranges::all_of(text.substr(0, 4), digit)) {
      auto year = calendarYear(text.substr(0, 4));
      return Bounds{year, year};
    }
    if (text.size() < 6 || text[4] != '-' || !std::ranges::all_of(text.substr(0, 4), digit)) return std::nullopt;
    if (text.size() == 6) {
      if (text.back() == '0') return padded(1, '1', '9', "");
      if (text.back() == '1') return padded(1, '0', '2', "");
      return std::nullopt;
    }
    if (text.size() < 8 || text[7] != '-') return std::nullopt;
    if (text.size() == 8) return Bounds{text.substr(0, 7), text.substr(0, 7)};
    if (text.size() == 9 && digit(text.back())) {
      auto year = coerce::parseInt64(text.substr(0, 4));
      auto month = coerce::parseInt64(text.substr(5, 2));
      if (!year || !month || *month < 1 || *month > 12) return std::nullopt;
      using namespace std::chrono;
      auto lastDay = (unsigned)((std::chrono::year((int)*year) / (unsigned)*month / last).day());
      unsigned int start = (unsigned int)(text.back() - '0') * 10;
      if (start > lastDay) return std::nullopt;
      auto date = [&](unsigned int day) {
        return api::build::arenaStr(arena, fmt::format("{}{:02}", text.substr(0, 8), day));
      };
      return Bounds{date(std::max(start, 1u)), date(std::min(start + 9, lastDay))};
    }
    if (text.size() < 11 || (text[10] != 'T' && text[10] != 't')) return std::nullopt;
    switch (text.size()) {
      case 11:
        return Bounds{text.substr(0, 10), text.substr(0, 10)};
      case 12:
        if (text.back() >= '0' && text.back() <= '2') {
          return padded(1, '0', text.back() == '2' ? '3' : '9', "");
        }
        break;
      case 14: case 17:
        if (text.back() == ':') return Bounds{text.substr(0, text.size() - 1), text.substr(0, text.size() - 1)};
        break;
      case 15: case 18:
        if (text[text.size() - 2] == ':' && text.back() >= '0' && text.back() <= '5') return padded(1, '0', '9', "");
        break;
      case 20:
        if (text.back() == ',') return Bounds{text.substr(0, 19), text.substr(0, 19)};
        break;
      default: break;
    }
    return std::nullopt;
  }

  static std::optional<bool> reversedNumbers(const Bounds& bounds) {
    if (bounds.lower.empty() || bounds.upper.empty()) return std::nullopt;
    auto first = coerce::parseInt64(bounds.lower), last = coerce::parseInt64(bounds.upper);
    if (first && last) return *first > *last;
    auto lo = coerce::parseDouble(bounds.lower), hi = coerce::parseDouble(bounds.upper);
    if (lo && hi) return *lo > *hi;
    return std::nullopt;
  }

  std::optional<ValueReading> readRange(const Binding& binding, ParsedValue typed) {
    if (typed.kind == Kind::PREFIX) typed.text = literal(typed).text;
    auto bounds = rangeBounds(typed.text, typed.range);
    if (!bounds) return unreadableValue(binding, typed);
    ValueChange change = ValueChange::AS_TYPED;
    bool complete = mayComplete(binding, typed);
    bool dates = allOfType(binding, FieldType::DATE);
    bool hasDate = dates || std::ranges::any_of(binding.fields, [](const Field& f) {
      return f.type().type() == FieldType::DATE;
    });
    auto reversed = hasDate ? std::nullopt : reversedNumbers(*bounds);
    auto order = RangeOrder::AS_TYPED;
    std::optional<NumericPrefix> upper;
    if (complete && reversed.value_or(false)) {
      order = RangeOrder::OPEN;
    } else if (complete) {
      if (!reversed) order = RangeOrder::OPEN_IF_REVERSED;
      if (dates) {
        if (auto window = dateBeginning(bounds->lower)) {
          bounds->lower = window->lower;
          change = ValueChange::BEGINNING;
        }
        if (auto window = dateBeginning(bounds->upper)) {
          bounds->upper = window->upper;
          change = ValueChange::BEGINNING;
        }
      } else if (!hasDate) {
        upper = NumericPrefix::parse(bounds->upper);
      }
    }
    auto read = readRanges(binding, *bounds, order, upper ? &*upper : nullptr);
    if (read.beginning) change = ValueChange::BEGINNING;
    if (!read.query) return unreadableValue(binding, typed);
    if (read.reversed) {
      if (order != RangeOrder::AS_TYPED) {
        change = ValueChange::OPEN_END;
      } else if (!opts.searchBox) {
        warn("range_reversed", fmt::format("range '{}' to '{}' on '{}' has no values between its bounds",
                                          bounds->lower, bounds->upper, binding.name));
      }
    }
    if (change != ValueChange::AS_TYPED) {
      if (change == ValueChange::OPEN_END) typed.source->start = typed.range.separatorAt + 2;
      report(binding, typed, change);
    }
    return ValueReading{&binding, typed.kind, typed.text, {}, {}, read.query};
  }

  void unreadable(const Binding& binding, std::string_view text) {
    warn("numeric_field_value", fmt::format("'{}' is not a valid {} value for field '{}'; treated as text",
                                           text, literalTypeName(binding.fields.front().type().type()), binding.name));
  }

  // A name may reject a value and let the enclosing field or request read it.
  // A readable filter with no possible matches still restricts its clause list.
  std::optional<ValueReading> readValue(const Binding& binding, ParsedValue typed) {
    if (typed.joined) {
      ValueReading read{&binding, typed.kind, typed.text, fittingFields(binding, typed.text)};
      read.predicate = stringReadings(read, typed);
      return read;
    }
    if (hasRange(binding, typed)) return readRange(binding, typed);

    bool complete = mayComplete(binding, typed);
    if (complete) {
      // On fields without a decimal point, the first dot of '..' is unfinished syntax.
      if (typed.text.size() > 1 && typed.text.back() == '.' && std::ranges::all_of(binding.fields, [](const Field& f) {
            return f.type().type() == FieldType::INT || f.type().type() == FieldType::DATE;
          })) {
        typed.text.remove_suffix(1);
      }
      if (allOfType(binding, FieldType::DATE)) {
        if (auto bounds = dateBeginning(typed.text)) {
          if (auto read = readRanges(binding, *bounds); read.query) {
            report(binding, typed, ValueChange::BEGINNING);
            return ValueReading{&binding, typed.kind, typed.text, {}, {}, read.query};
          }
        }
      } else if (allOfType(binding, FieldType::BOOLEAN)) {
        auto lower = smallLetters(typed.text);
        for (std::string_view truth : {"true", "false"}) {
          if (!lower.empty() && truth.starts_with(lower) && !coercible(binding.fields.front().type(), typed.text)) {
            report(binding, typed, ValueChange::BEGINNING);
            typed.text = truth;
            break;
          }
        }
      }
    }

    if (typed.kind == Kind::PREFIX || typed.kind == Kind::FUZZY) {
      bool filterPrefix = binding.filter && typed.kind == Kind::PREFIX &&
          std::ranges::all_of(binding.fields, [](const Field& f) { return f.valueWord() || numericPrefixField(f); });
      if (!filterPrefix && (binding.filter || std::ranges::any_of(binding.fields, [](const Field& f) {
            return !canScoreWords(f.target);
          }))) {
        warn("numeric_field_syntax",
             fmt::format("wildcard '*' or fuzzy '~' does not apply to field '{}'; treated as text", binding.name));
        return std::nullopt;
      }
      if (filterPrefix) {
        if (auto q = readPrefix(binding, typed)) return ValueReading{&binding, typed.kind, typed.text, {}, {}, q};
        unreadable(binding, typed.text);
        return std::nullopt;
      }
      if (typed.kind == Kind::PREFIX && tooShort(binding, typed.text)) typed = literal(typed);
    }

    ValueReading read{&binding, typed.kind, typed.text, binding.fields};
    if (typed.text.size() == 4 && std::ranges::any_of(binding.fields, [](const Field& f) { return f.type().type() == FieldType::DATE; })) {
      read.year = calendarYear(typed.text);
    }
    auto numeric = complete ? NumericPrefix::parse(typed.text) : std::nullopt;
    bool canRetry = typed.kind == Kind::WORD && numeric && numeric->canonical();
    bool preferBeginning = canRetry && opts.caretAsBeginning;
    bool checkFinished = opts.searchBox && binding.filter && typed.source && !complete;
    auto domain = numericDomains(numeric || checkFinished ? binding.fields : std::span<const Field>());
    boost::container::small_vector<const ResolvedFieldHandle*, 4> beginnings;
    boost::container::small_vector<Field, 8> selected;
    bool excluded = false;
    bool readable = false;
    bool noExact = checkFinished;
    bool nonText = false;
    bool hasNumericBeginning = false;
    for (const Field& f : binding.fields) {
      auto text = read.literal(f);
      bool accepts;
      bool mayBegin = numeric && numeric->accepts(f.type());
      if ((mayBegin || checkFinished) && numericPrefixField(f)) {
        auto exact = numericValue(f, text);
        auto limits = exact && !exact->empty() ? domain(f) : std::nullopt;
        bool outside = exact && (exact->empty()
            || (limits && (exact->lo < limits->lo || exact->lo > limits->hi)));
        if (mayBegin) {
          hasNumericBeginning = true;
          if (preferBeginning || !exact || outside) beginnings.push_back(f.target);
        }
        accepts = mayBegin || exact.has_value();
        noExact &= !accepts || outside;
      } else {
        accepts = canScoreWords(f.target) || coercible(f.type(), text);
        noExact &= !accepts;
      }
      readable |= accepts;
      nonText |= accepts && !isText(f);
      if (accepts && holds(f, typed.kind, text)) {
        if (excluded) selected.push_back(f);
      } else if (!excluded) {
        excluded = true;
        selected.assign(binding.fields.data(), &f);
      }
    }
    if (!readable && !binding.name.empty()) {
      return unreadableValue(binding, typed);
    }
    if (excluded) {
      if (!binding.filter && selected.empty() && !binding.name.empty()) return std::nullopt;
      read.fields = list(selected);
    }
    if (!beginnings.empty()) {
      report(binding, typed, ValueChange::BEGINNING);
      read.predicate = perField(read, [&](const Field& field) {
        if (std::ranges::contains(beginnings, field.target)) return asQuery(prefixLeaf(field, typed.text));
        return asQuery(matchLeaf(field, value(read.literal(field)), api::Match_::Operator::AND));
      }).q;
      return read;
    }
    if (noExact && readable) report(binding, typed, ValueChange::NOT_FOUND);
    read.silent = saysNothing(binding, typed.kind, typed.text, nonText);
    if (!read.silent) {
      if (canRetry && hasNumericBeginning && !opts.facetCaret) caretValue = report(binding, typed, ValueChange::AS_TYPED);
      else read.predicate = stringReadings(read, typed);
    }
    return read;
  }

  // Whether what was typed has no word for any text field that it would search,
  // like punctuation, or a stop word where all of them leave it out.  Fields of
  // other types could have it as a value, but then `rock & roll` would find
  // nothing over a title and a sku.  A filter does ask for that value.  A prefix
  // or fuzzy word is not analyzed when it is searched, so a filter that drops the
  // word does not count: the* can still find theater.
  bool saysNothing(const Binding& binding, Kind kind, std::string_view text, bool nonText) {
    if ((!dropsSilent && !gathersIn(binding.fields)) || (binding.filter && nonText)) return false;
    bool any = false;
    for (const Field& f : binding.fields) {
      if (!isText(f)) continue;
      any = true;
      if (kind == Kind::PREFIX || kind == Kind::FUZZY) {
        if (resolver().chain(*f.target)->hasWord(text)) return false;
        continue;
      }
      TokenChain& chain = textChain(f);
      chain.setValue(text);
      chain.reset();
      if (chain.tail->incrementToken()) return false;
    }
    return any;
  }

  // What analyzes words and phrases for a text field.
  TokenChain& textChain(const Field& f) { return resolver().textChain(*f.target, analyzer); }

  // Whether a field could have indexed a typed value.  One that rejects long
  // terms has no document with them, and refuses a query for them.
  bool holds(const Field& f, Kind kind, std::string_view text) {
    if (f.type().longTerms != TermPolicy::REJECT || kind == Kind::PREFIX) return true;
    if (f.type().type() != FieldType::Type::TEXT || kind == Kind::FUZZY) {
      return f.target->flatPrefix.size() + normalized(f, text).size() <= PackedTerm::MAX_LEN;
    }
    TokenChain& chain = textChain(f);
    chain.setValue(text);
    chain.reset();
    while (chain.tail->incrementToken()) {
      if (chain.getToken().text.size() > PackedTerm::MAX_LEN) return false;
    }
    return true;
  }

  // Whether any field needs a longer prefix than was typed.
  bool tooShort(const Binding& binding, std::string_view prefix) {
    return opts.min_prefix_length > 0 && std::ranges::any_of(binding.fields, [&](const Field& f) {
      return (isText(f) || f.valueWord()) && normalized(f, prefix).size() < (size_t)opts.min_prefix_length;
    });
  }

  // A typed value as the field's terms are written.
  std::string normalized(const Field& f, std::string_view text) {
    std::string term(text);
    if (auto* chain = resolver().chain(*f.target)) chain->normalizeTerm(term);
    return term;
  }

  bool coercible(FieldType& type, std::string_view text) {
    api::Val v;
    v.kind = text;
    try {
      if (!columnMatchQueryable(type)) {
        char scratch[coerce::TEXT_BUF_SIZE];
        return type.tryCoerceTermWindow(v, type.name(), scratch).has_value();
      }
      return type.tryCoerceIntWindow(v, FieldType::LiteralUse::MATCH,
                                     type.name(), opts.coerceContext).has_value();
    } catch (const std::exception&) {
      return false;
    }
  }

  static std::string_view literalTypeName(FieldType::Type t) {
    switch (t) {
      case FieldType::Type::INT: return "integer";
      case FieldType::Type::DATE: return "date";
      case FieldType::Type::BOOLEAN: return "boolean";
      case FieldType::Type::DECIMAL: return "decimal";
      case FieldType::Type::IP: return "IP address";
      case FieldType::Type::FLOAT: case FieldType::Type::DOUBLE: return "number";
      default: return FieldType::typeName(t);
    }
  }
};

} // namespace

SimpleQueryResult parseSimpleQuery(std::string_view q, const SimpleQueryOptions& options,
                                   std::pmr::memory_resource& arena, std::optional<size_t> caret,
                                   const GreedyQualifierReads* greedy) {
  SimpleQueryLowering lowering(options, arena);
  lowering.start(q, caret);
  if (greedy && greedy->prepared) return lowering.finish(*greedy->prepared);
  auto input = parseSimpleQueryInput(q, arena, {options.searchBox}, greedy && options.facetCaret ? options.caret : caret);
  if (greedy) {
    auto runs = lowering.greedyRuns(input);
    if (!runs.empty()) {
      greedy->resolve(runs, {[&](const GreedyQualifierRun& run, std::optional<size_t> whole) {
        return lowering.greedyNearest(run, whole);
      }});
      lowering.joinRuns(input, runs);
      auto result = lowering.finish(input);
      greedy->save(std::move(input));
      return result;
    }
  }
  return lowering.finish(input);
}

} // namespace luxir
