// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/SimpleQueryLowering.h"

#include <algorithm>
#include <cassert>
#include <functional>
#include <optional>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <fmt/format.h>

#include "luxir/analysis/AnalysisRegistry.h"
#include "luxir/api/build.h"
#include "luxir/schema/FieldPattern.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

class SimpleQueryLowering {
  using Unit = SimpleQueryUnit;
  using Kind = Unit::Kind;
  using Sign = Unit::Sign;

  using Field = ResolvedWeightedField;

  // What a typed name searches.
  struct Binding {
    std::string_view name;
    std::span<const Field> fields;
    bool filter = false;  // an exact value of any of them, which only restricts
  };

  // What units without a name of their own search: the request's fields, or
  // inside name:( ... ) what the name does.
  struct Scope {
    Binding binding;
    const Scope* outer = nullptr;
  };

  struct Lowered {
    const api::Query* q;  // null says nothing
    bool filter = false;  // nothing in it scores: the parentheses of (year:1965) add nothing
    bool silent = false;  // nothing in it says what to search for: "&" in a text field
  };

  // A unit of one level that is no exclusion.
  struct Operand : Lowered {
    bool plus = false;         // '+' before it
    bool alternative = false;  // to the operand before it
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
  };

  using Entry = std::pair<std::string_view, api::Qualifier>;

  struct Clause {
    const api::Query* q;
    bool required;
    bool plus = false;
  };

  const SimpleQueryOptions& opts;
  const Analyzer* analyzer = nullptr;  // that the request names for its text fields
  std::optional<FieldResolver> localFields;
  std::pmr::memory_resource& arena;
  bool defaultAnd;
  api::build::SpanBuilder<api::Warning> warnings;
  Scope request;
  boost::unordered_flat_map<std::string, Binding> ownNames;  // by the name in small letters
  // The qualifiers without fields, in the order in which they are asked: names
  // before patterns, the longest first, and then in byte order.
  std::vector<const Entry*> schemaNames;

public:
  SimpleQueryLowering(const SimpleQueryOptions& opts, std::pmr::memory_resource& arena)
      : opts(opts), arena(arena), defaultAnd(opts.operator_ == api::Match_::Operator::AND),
        warnings(arena) {
    assert(!opts.fields.empty());
    assert(opts.schema != nullptr);
    if (!opts.fieldResolver) localFields.emplace(*opts.schema);
    if (!opts.analyzer.empty()) analyzer = globalAnalysisRegistry().compiledAnalyzer(opts.analyzer).get();
    request.binding.fields = list(textFields(opts.fields));
    for (const Entry& entry : opts.qualifiers) {
      const auto& [name, qualifier] = entry;
      try {
        if (qualifier.fields.empty()) {
          schemaNames.push_back(&entry);
          continue;
        }
        Binding& binding = ownNames[smallLetters(name)];
        if (!binding.name.empty() && binding.name != name) {
          throw std::runtime_error(fmt::format("is the same name as '{}', which differs only in case", binding.name));
        }
        binding = bind(name, qualifier);
      } catch (const RequestError& e) {
        throw RequestError(fmt::format("simple_query qualifier '{}': {}", name, e.what()), e.code);
      } catch (const std::runtime_error& e) {
        throw std::runtime_error(fmt::format("simple_query qualifier '{}': {}", name, e.what()));
      }
    }
    std::ranges::sort(schemaNames, {}, [&](const Entry* e) {
      return std::tuple(e->first.contains('*'), -(int64_t)e->first.size(), e->first,
                        -(e - opts.qualifiers.data()));  // of a name given twice the last one counts
    });
  }

  SimpleQueryResult run(std::string_view q) {
    auto input = parseSimpleQueryInput(q, arena);
    // min_match applies over the top-level USER clauses (never to a leaf's
    // per-field expansion, which is also a BooleanQuery - the shapes are
    // indistinguishable downstream, so the decision lives here).
    Lowered root = lower(input.units, request, opts.min_match);
    return {root.filter ? withoutScore(root.q) : root.q, warnings.finish()};
  }

private:
  // ---- request settings ----

  // The fields of a list that free text expands over.
  std::vector<Field> textFields(std::span<const api::WeightedField> requested) {
    return resolveWeightedFields(requested, "simple_query", [&](std::string_view f, auto&& add) {
      const ResolvedFieldHandle* target;
      try {
        target = &resolver().resolve(f, OpClass::SEARCH);
      } catch (const RequestError& e) {
        if (e.code == "retrieval_only") throw;
        throw std::runtime_error(fmt::format(
            "simple_query 'fields' entry '{}' is not a queryable text/string/id field: {}", f, e.what()));
      }
      target->fieldType->requireCapability(FieldType::FREE_TEXT, "simple_query fields", f);
      if (!target->fieldType->indexed()) {
        throw std::runtime_error(fmt::format(
            "simple_query 'fields' entry '{}' is not a queryable text/string/id field", f));
      }
      add(f, *target);
    });
  }

  Binding bind(std::string_view name, const api::Qualifier& qualifier) {
    if (!typeableName(name)) {
      throw std::runtime_error("a name with 'fields' must not be empty, start with '+', '-' or '|', or "
                               "contain a space, '*', ':', '\"', '(', ')' or '\\'");
    }
    return {name, list(qualifier.filter ? filterFields(qualifier.fields) : textFields(qualifier.fields)), qualifier.filter};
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
      if (!again) fields.push_back({f.field, &target});
    }
    return fields;
  }

  std::span<const Field> list(const std::vector<Field>& fields) {
    std::span<const Field> out;
    std::ranges::copy(fields, api::build::allocArray(out, fields.size(), arena));
    return out;
  }

  // ---- clause structure ----

  // A range of units as one query.
  Lowered lower(std::span<const Unit> units, const Scope& scope, int32_t minMatch) {
    Level level;
    for (size_t i = 0; i < units.size(); i++) {
      const Unit& unit = units[i];
      switch (unit.kind) {
        case Kind::PIPE:
          level.pipe = level.reaches;
          break;
        case Kind::TOO_DEEP:
          warn("depth_clamped",
               "parenthesis nesting exceeds the supported depth; deeper parentheses are ignored");
          break;
        case Kind::GROUP: {
          auto inside = [&](const Scope& s) { return lower(units.subspan(i + 1, unit.members), s, 0); };
          std::optional<Binding> named;
          if (!unit.head.empty()) named = bindingOf(unit.name());
          if (named) add(level, unit.sign, inside({*named, &scope}));
          else if (unit.head.empty()) add(level, unit.sign, inside(scope));
          else addWithTextName(level, unit, scope, [&] { return inside(scope); });
          i += unit.members;
          break;
        }
        case Kind::ALL: add(level, unit.sign, {matchAll()}); break;
        case Kind::PHRASE: addPhrase(level, unit, scope); break;
        case Kind::WORD: case Kind::PREFIX: case Kind::FUZZY:
          addWord(level, unit, scope);
          break;
      }
    }
    return finish(level, minMatch);
  }

  // Add a unit to its level.  '-' always excludes.  An exclusion is no
  // alternative, but '|' on both sides of it reaches through: `a | -b | c` is
  // a or c, without b.  A null query (empty group or phrase) just consumes the
  // sign and the '|'.
  void add(Level& level, Sign sign, Lowered unit) {
    bool pipe = std::exchange(level.pipe, false);
    if (unit.q == nullptr) return;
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
    level.operands.push_back({unit, sign == Sign::REQUIRED, pipe});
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
  // alternatives of each other.
  bool dropSilent(Level& level) {
    auto speaks = [](const Lowered& l) { return !l.silent; };
    if (std::ranges::all_of(level.operands, speaks) && std::ranges::all_of(level.exclusions, speaks)) return false;
    if (std::ranges::none_of(level.operands, speaks) && std::ranges::none_of(level.exclusions, speaks)) return true;
    bool lostFirst = false;
    for (Operand& o : level.operands) {
      if (o.silent) lostFirst |= !o.alternative;
      else if (std::exchange(lostFirst, false)) o.alternative = false;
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
  Lowered finish(Level& level, int32_t minMatch) {
    bool silent = dropSilent(level);
    boost::container::small_vector<Clause, 8> clauses;
    boost::container::small_vector<const api::Query*, 4> filters;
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
        else clauses.push_back({o.q, !group && (defaultAnd || o.plus), o.plus});
      }
    });
    if (clauses.empty() && filters.empty() && std::ranges::any_of(level.exclusions, &Lowered::filter)) {
      filters.push_back(matchAll());
    }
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
  const api::Query* collapse(std::span<const Clause> clauses, std::span<const api::Query* const> filters,
                             std::span<const Lowered> exclusions, int32_t minMatch) {
    size_t total = clauses.size() + filters.size() + exclusions.size();
    if (total == 0) return nullptr;
    if (total == 1 && clauses.size() == 1 && !clauses[0].plus) return clauses[0].q;
    if (total == 1 && filters.size() == 1) return filters[0];
    api::BooleanQuery bq;
    auto bucket = [&](bool required, std::span<const api::Query>& out) {
      auto* clause = api::build::allocArray(
          out, (size_t)std::ranges::count(clauses, required, &Clause::required), arena);
      for (const Clause& c : clauses) {
        if (c.required == required) *clause++ = *c.q;
      }
    };
    bucket(true, bq.required);
    bucket(false, bq.optional);
    auto* filter = api::build::allocArray(bq.filter, filters.size(), arena);
    for (const api::Query* q : filters) *filter++ = *q;
    auto* excluded = api::build::allocArray(bq.prohibited, exclusions.size(), arena);
    for (const Lowered& l : exclusions) *excluded++ = *l.q;
    if (total == exclusions.size()) bq.required = {matchAll(), 1};  // required and positionally non-scoring
    if (bq.required.empty() && !bq.optional.empty()) {
      bq.min_match = filters.empty() ? minMatch : std::max(minMatch, 1);  // the engine clamps to the count
    }
    return node(bq);
  }

  const api::Query* anyOf(std::span<const Operand> operands) {
    if (operands.size() == 1) return operands[0].q;
    api::BooleanQuery bq;
    auto* clause = api::build::allocArray(bq.optional, operands.size(), arena);
    for (const Operand& o : operands) *clause++ = *o.q;
    return node(bq);
  }

  // Only a filter list keeps a clause from scoring.
  const api::Query* withoutScore(const api::Query* q) {
    const auto* boolean = std::get_if<api::BooleanQuery>(&q->kind);
    if (boolean && !boolean->filter.empty() && boolean->required.empty() && boolean->optional.empty()) return q;
    api::BooleanQuery bq;
    bq.filter = {q, 1};
    return node(bq);
  }

  // ---- units ----

  void addPhrase(Level& level, const Unit& unit, const Scope& scope) {
    std::optional<Binding> named;
    if (!unit.head.empty()) named = bindingOf(unit.name());
    if (unit.slopSuffix == Unit::Slop::MALFORMED) {
      warn("phrase_slop_malformed", "malformed phrase slop suffix consumed; exact slop 0 is used");
    } else if (unit.slopSuffix == Unit::Slop::CLAMPED) {
      warn("phrase_slop_clamped", "phrase slop overflow clamped to INT_MAX");
    }
    if (named && !unit.text.empty() && !reads(*named, unit.kind, unit.text)) named.reset();
    auto phrase = [&]() -> Lowered {
      if (unit.text.empty()) return {nullptr};
      const Binding& binding = named ? *named : readerOf(scope, unit.kind, unit.text);
      return quoted(binding, unit);
    };
    if (unit.head.empty() || named) add(level, unit.sign, phrase());
    else addWithTextName(level, unit, scope, phrase);
  }

  // name:"..." or name:( ... ) where the name is not a field, or not for this
  // value: it stays literal text, and what follows is searched on its own
  // (site:"foo bar" from a search box keeps its phrase-ness).  They are two
  // clauses, but a sign covers both, and under AND they are one alternative
  // beside '|'.
  void addWithTextName(Level& level, const Unit& unit, const Scope& scope, auto&& value) {
    Lowered head = match(readerOf(scope, Kind::WORD, unit.head), unit.head);
    Lowered rest = value();
    if (unit.sign != Sign::NONE || (defaultAnd && level.pipe)) {
      add(level, unit.sign, both(head, rest));
      return;
    }
    add(level, Sign::NONE, head);
    add(level, Sign::NONE, rest);
    level.tied = defaultAnd && rest.q != nullptr;
  }

  void addWord(Level& level, const Unit& unit, const Scope& scope) {
    // A head that searches nothing leaves the whole token as literal text, and so
    // does a missing value, except in name:* (has a value).  A value that the
    // field cannot read makes a plain word of all that is typed.
    std::optional<Binding> named;
    Kind kind = unit.kind;
    std::string_view text = unit.token;
    if (!unit.head.empty() && !unit.text.empty()) {
      named = bindingOf(unit.name());
      if (named && !reads(*named, kind, unit.text)) {
        named.reset();
        kind = Kind::WORD;
        if (!unit.suffix.empty()) text = api::build::arenaStr(arena, fmt::format("{}{}", text, unit.suffix));
      }
    } else if (!unit.head.empty() && unit.kind == Kind::PREFIX) {
      if (Lowered exists = hasValue(unit.name()); exists.q != nullptr) {
        add(level, unit.sign, exists);
        return;
      }
    }

    if (named) text = unit.text;
    const Binding* binding = named ? &*named : &readerOf(scope, kind, text);
    if (kind == Kind::PREFIX && tooShort(*binding, text)) {
      kind = Kind::WORD;  // which the same fields can search
      text = api::build::arenaStr(arena, fmt::format("{}{}", text, unit.suffix));
    }
    std::optional<int32_t> edits = unit.edits;
    if (kind == Kind::FUZZY && edits > 2) {
      warn("fuzzy_clamped",
           fmt::format("fuzzy edit distance {} clamped to the supported maximum of 2", *edits));
      edits = 2;
    }
    if (kind == Kind::PREFIX) {
      add(level, unit.sign, perField(*binding, kind, text, [&](const Field& f) {
        api::PrefixQuery prefix;
        prefix.field = f.name;
        prefix.prefix = text;
        return prefix;
      }));
    } else if (kind == Kind::FUZZY && edits != 0) {  // foo~0 is a plain word
      add(level, unit.sign, perField(*binding, kind, text, [&](const Field& f) {
        api::FuzzyQuery fuzzy;
        fuzzy.field = f.name;
        fuzzy.term = text;
        fuzzy.max_edits = edits;  // unset = AUTO by term length
        return fuzzy;
      }));
    } else {
      add(level, unit.sign, match(*binding, text));
    }
  }

  // Quoted text takes the natural arm per field type: a positional
  // PhraseQuery for analyzed TEXT, or all of its words where the field cannot
  // tell a phrase; for unanalyzed STRING/ID the whole quoted text is one exact
  // term, so it is a plain Match.
  Lowered quoted(const Binding& binding, const Unit& unit) {
    const api::Val* val = nullptr;
    return perField(binding, unit.kind, unit.text, [&](const Field& f) -> api::Query {
      bool text = f.type().type() == FieldType::Type::TEXT;
      if (text && ((TextFieldType&) f.type()).matchesPhrases()) {
        api::PhraseQuery phrase;
        phrase.field = f.name;
        phrase.text = unit.text;
        phrase.slop = unit.slop;
        phrase.analyzer = opts.analyzer;
        return asQuery(phrase);
      }
      if (!text && unit.slopSuffix != Unit::Slop::NONE) {
        warn("phrase_slop_inapplicable",
             fmt::format("phrase slop does not apply to non-TEXT field '{}'; "
                         "the quoted value remains an exact match", f.name));
      }
      if (val == nullptr) val = value(unit.text);
      return asQuery(matchLeaf(f, val, api::Match_::Operator::AND));
    });
  }

  // Words, or one exact value: a filter needs all the terms analysis makes of it.
  Lowered match(const Binding& binding, std::string_view text) {
    const api::Val* val = value(text);
    auto op = binding.filter ? api::Match_::Operator::AND : opts.operator_;
    return perField(binding, Kind::WORD, text, [&](const Field& f) { return matchLeaf(f, val, op); });
  }

  api::Match matchLeaf(const Field& field, const api::Val* val, api::Match_::Operator op) {
    api::Match match;
    match.field = field.name;
    match.val = val;
    // the operator shapes analyzed multi-term combination; unanalyzed
    // STRING/ID matches are single terms, so it would be echo noise there
    if (field.type().type() == FieldType::Type::TEXT) {
      match.operator_ = op;
      match.analyzer = opts.analyzer;
    }
    return match;
  }

  // ---- arena emission ----

  // Expand a per-field leaf over the fields that can hold the value: one
  // field emits the leaf directly; several emit a Boolean optional group (scores
  // sum across fields; a max-scoring dismax alternative is a future engine
  // question), and so does none, which matches nothing.
  template <typename Make>
  Lowered perField(const Binding& binding, Kind kind, std::string_view text, Make&& make) {
    auto weighted = [&](const Field& f) {
      api::Query leaf = asQuery(make(f));
      if (f.weight == 1.0f) return leaf;
      api::BoostQuery boost;
      boost.query = node(leaf);
      boost.boost = f.weight;
      return asQuery(boost);
    };
    boost::container::small_vector<api::Query, 8> leaves;
    for (const Field& f : binding.fields) {
      if (takes(f, text) && holds(f, kind, text)) leaves.push_back(weighted(f));
    }
    bool silent = saysNothing(binding, kind, text);
    if (leaves.size() == 1) return {node(leaves[0]), binding.filter, silent};
    api::BooleanQuery bq;
    std::ranges::copy(leaves, api::build::allocArray(bq.optional, leaves.size(), arena));
    return {node(bq), binding.filter, silent};
  }

  static api::Query asQuery(api::Query q) { return q; }
  template <typename Arm>
  static api::Query asQuery(const Arm& arm) {
    api::Query q;
    q.kind = arm;
    return q;
  }

  template <typename Arm>
  const api::Query* node(const Arm& arm) {
    auto* q = api::build::allocMessage<api::Query>(arena);
    *q = asQuery(arm);
    return q;
  }

  const api::Query* matchAll() { return node(true); }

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
    return Binding{name, list({{name, target}}), qualifier->filter};
  }

  // name:* as a query, or null (degrade to text).
  Lowered hasValue(std::string_view name) {
    if (const Binding* own = ownName(name)) return hasValue(name, *own);
    if (schemaNames.empty()) return {nullptr};
    auto* target = fieldFor(name, OpClass::EXISTS);
    auto* qualifier = schemaName(name, target);
    if (!qualifier) return {nullptr};
    if (!target) {
      if (!fieldFor(name, OpClass::RETRIEVE)) warnUnknown(name);  // or known, but only to be retrieved
      return {nullptr};
    }
    if (!recordsPresence(*target)) {
      warnPresence(name);
      return {nullptr};
    }
    return {exists(name), qualifier->filter};
  }

  Lowered hasValue(std::string_view name, const Binding& own) {
    // Which fields a name leads to is a question of its own here: it can be
    // another field that is searched.
    std::vector<std::pair<std::string_view, std::string_view>> seen;
    std::vector<Operand> any;
    auto add = [&](std::string_view field) {
      auto* target = fieldFor(field, OpClass::EXISTS);
      if (!target || !recordsPresence(*target)) return;
      std::pair<std::string_view, std::string_view> place{target->physicalName, keyPath(*target)};
      if (std::ranges::contains(seen, place)) return;
      seen.push_back(place);
      any.push_back({{exists(field)}});
    };
    for (const auto& f : opts.qualifiers.at(own.name).fields) add(f.field);
    if (any.empty()) {
      warnPresence(name);
      return {nullptr};
    }
    if (own.filter) return {anyOf(any), true};
    api::ConstantScoreQuery one;  // the same score, required or not, however many fields there are
    one.query = anyOf(any);
    return {node(one)};
  }

  const api::Query* exists(std::string_view field) {
    api::ExistsQuery exists;
    exists.field = field;
    return node(exists);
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

  // Column numerics and fields without free-text expansion take exact-match
  // literals only.
  static bool exactOnly(FieldType& type) {
    return columnMatchQueryable(type) || !type.supports(FieldType::FREE_TEXT);
  }

  static bool exactOnly(const Binding& binding) {
    return binding.filter || std::ranges::any_of(binding.fields, [](const Field& f) { return exactOnly(f.type()); });
  }

  // What searches a unit without a name.  In name:( ... ) one that the name
  // cannot read stays as it was typed, for what is around the group:
  // year:(dune 1965) is the text dune and the year.
  const Binding& readerOf(const Scope& scope, Kind kind, std::string_view text) {
    const Scope* s = &scope;
    while (s->outer && !reads(s->binding, kind, text)) s = s->outer;
    return s->binding;
  }

  // Whether what a name searches can match a unit.  One that it cannot
  // degrades to text with a warning, keeping simple_query build lenient.  A
  // filter stays one for a value that no document can have, and finds nothing.
  bool reads(const Binding& binding, Kind kind, std::string_view text) {
    if ((kind == Kind::PREFIX || kind == Kind::FUZZY) && exactOnly(binding)) {
      warn("numeric_field_syntax",
           fmt::format("field '{0}' requires exact-match syntax; wildcard '*' and fuzzy '~' do not "
                       "apply - use {0}:value for an exact match", binding.name));
      return false;
    }
    if (std::ranges::none_of(binding.fields, [&](const Field& f) { return takes(f, text); })) {
      warn("numeric_field_value",
           fmt::format("'{}' is not a valid {} value for field '{}'; treated as text",
                       text, literalTypeName(binding.fields[0].type().type()), binding.name));
      return false;
    }
    return binding.filter || std::ranges::any_of(binding.fields, [&](const Field& f) { return holds(f, kind, text); });
  }

  // Whether a field can read a typed value at all: year:dune is none.
  bool takes(const Field& f, std::string_view text) {
    return !exactOnly(f.type()) || coercible(f.type(), text);
  }

  // Whether what was typed has no word for any text field that it would search,
  // like punctuation, or a stop word where all of them leave it out.  Fields of
  // other types could have it as a value, but then `rock & roll` would find
  // nothing over a title and a sku.  A filter does ask for that value.  A prefix
  // or fuzzy word is not analyzed when it is searched, so a filter that drops the
  // word does not count: the* can still find theater.
  bool saysNothing(const Binding& binding, Kind kind, std::string_view text) {
    bool any = false;
    for (const Field& f : binding.fields) {
      if (f.type().type() != FieldType::Type::TEXT) {
        if (binding.filter && takes(f, text)) return false;
        continue;
      }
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
  TokenChain& textChain(const Field& f) {
    return analyzer ? resolver().analyzerChain(*analyzer) : *resolver().chain(*f.target);
  }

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
      return normalized(f, prefix).size() < (size_t) opts.min_prefix_length;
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
                                   std::pmr::memory_resource& arena) {
  return SimpleQueryLowering(options, arena).run(q);
}

} // namespace luxir
