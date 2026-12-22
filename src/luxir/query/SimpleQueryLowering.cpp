// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/SimpleQueryLowering.h"

#include <algorithm>
#include <cassert>
#include <optional>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "luxir/api/build.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

class SimpleQueryLowering {
  using Unit = SimpleQueryUnit;
  using Kind = Unit::Kind;
  using Sign = Unit::Sign;

  using Field = ResolvedWeightedField;

  struct Clause {
    const api::Query* q;
    bool required;
    bool explicitRequired = false;
    bool alternative = false;  // to the clause before it
  };

  // One clause list under construction (the top level or one group), collapsed
  // into a single BooleanQuery.  Exclusions stand apart, so that alternatives
  // are neighbors even with an exclusion typed between them.
  struct Level {
    std::vector<Clause> clauses;  // in input order
    std::vector<const api::Query*> exclusions;
    bool reaches = false;  // a '|' here would lead back to the last clause
    bool pipe = false;     // a '|' that does stands before the next unit
    bool split = false;    // the last two clauses are one unit
  };

  const SimpleQueryOptions& opts;
  std::optional<FieldResolver> localFields;
  std::pmr::memory_resource& arena;
  bool defaultAnd;
  api::build::SpanBuilder<api::Warning> warnings;
  std::vector<Field> expFields;  // what bare clauses expand over

public:
  SimpleQueryLowering(const SimpleQueryOptions& opts, std::pmr::memory_resource& arena)
      : opts(opts), arena(arena), defaultAnd(opts.operator_ == api::Match_::Operator::AND),
        warnings(arena) {
    assert(!opts.fields.empty());
    assert(opts.schema != nullptr);
    if (!opts.fieldResolver) localFields.emplace(*opts.schema);
    expFields = resolveWeightedFields(opts.fields, "simple_query", [&](std::string_view f, auto&& add) {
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

  SimpleQueryResult run(std::string_view q) {
    auto isField = [&](std::string_view name) { return this->isField(name); };
    auto input = parseSimpleQueryInput(q, {isField}, arena);
    // min_match applies over the top-level USER clauses (never to a leaf's
    // per-field expansion, which is also a BooleanQuery - the shapes are
    // indistinguishable downstream, so the decision lives here).
    const api::Query* root = lower(input.units, opts.min_match);
    return {root, warnings.finish()};
  }

private:
  // ---- clause structure ----

  // A range of units as one query, or null without any clause.
  const api::Query* lower(std::span<const Unit> units, int32_t minMatch) {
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
        case Kind::GROUP:
          add(level, unit.sign, lower(units.subspan(i + 1, unit.members), 0));
          i += unit.members;
          break;
        case Kind::ALL: add(level, unit.sign, matchAll()); break;
        case Kind::PHRASE: addPhrase(level, unit); break;
        case Kind::WORD: case Kind::PREFIX: case Kind::FUZZY:
          add(level, unit.sign, word(unit));
          break;
      }
    }
    if (defaultAnd) requireAlternatives(level.clauses);
    return collapse(level.clauses, level.exclusions, minMatch);
  }

  // Whether the next clause is an alternative to the last one.  Only under AND:
  // the clauses of an OR level are alternatives as they are.
  bool joins(const Level& level) const { return defaultAnd && level.pipe; }

  // Add a unit as a clause.  '-' always excludes.  Any other clause is required
  // under AND, and only with a '+' under OR.  '|' binds tighter than the space:
  // under AND it joins the two units beside it into alternatives, whatever
  // their '+'.  An exclusion is no alternative, but '|' on both sides of it
  // reaches through: `a | -b | c` is a or c, without b.  A null query (empty
  // group or phrase) just consumes the sign and the '|'.
  void add(Level& level, Sign sign, const api::Query* q) {
    bool alternative = joins(level);
    bool pipe = std::exchange(level.pipe, false);
    if (q == nullptr) return;
    if (sign == Sign::PROHIBITED) {
      level.exclusions.push_back(q);
      level.reaches = pipe;
      return;
    }
    bool plus = sign == Sign::REQUIRED;
    if (alternative) {
      if (level.split) {
        const api::Query* unit = collapse(std::span(level.clauses).last(2), {}, 0);
        level.clauses.pop_back();
        level.clauses.back() = {unit, true};
      }
      level.clauses.back().required = false;
    }
    level.clauses.push_back({q, !alternative && (defaultAnd || plus), plus, alternative});
    level.reaches = true;
    level.split = false;
  }

  // Under AND a run of alternatives is required like any other unit: `a | b c`
  // is (a or b) and c.  A run that is all the level asks for needs no group of
  // its own: its members stay the level's optional clauses.
  void requireAlternatives(std::vector<Clause>& clauses) {
    if (std::ranges::count(clauses, false, &Clause::alternative) < 2) return;
    size_t kept = 0;
    for (size_t i = 0, next; i < clauses.size(); i = next) {
      for (next = i + 1; next < clauses.size() && clauses[next].alternative;) next++;
      clauses[kept++] = next == i + 1 ? clauses[i]
          : Clause{collapse(std::span(clauses).subspan(i, next - i), {}, 0), true};
    }
    clauses.resize(kept);
  }

  // Materialize a clause list into a single node: one optional clause is
  // returned unwrapped; a required clause retains its observable occurrence.
  // A level with only exclusions gets a match-all requirement so `-foo` means
  // "everything except foo" in the canonical parser output. The engine also
  // supplies this complement for raw pure-negative BooleanQuery trees.
  //
  // minMatch binds only to an optional-only level.  That is this query's own
  // rule: the engine takes a minimum beside required clauses too, but there it
  // would turn words that only rank into a condition.  When the level cannot
  // honor it - a single clause, any required clause from +/operator=AND, a
  // pure-negative or match-all level, empty input - it is SILENTLY
  // inapplicable, because whether it applies is contingent on what the end user
  // typed and a query writer should not have to know user input to author a
  // warning-free query.
  const api::Query* collapse(std::span<const Clause> clauses,
                             std::span<const api::Query* const> exclusions, int32_t minMatch) {
    if (clauses.empty() && exclusions.empty()) return nullptr;
    if (clauses.size() == 1 && exclusions.empty() && !clauses[0].explicitRequired) return clauses[0].q;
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
    auto* excluded = api::build::allocArray(bq.prohibited, exclusions.size(), arena);
    for (const api::Query* q : exclusions) *excluded++ = *q;
    if (clauses.empty()) bq.required = {matchAll(), 1};  // required and positionally non-scoring
    if (bq.required.empty()) bq.min_match = minMatch;  // the engine clamps to the count
    return node(bq);
  }

  // ---- units ----

  void addPhrase(Level& level, const Unit& unit) {
    std::optional<Field> field;
    if (!unit.head.empty()) field = searchField(unit.name());
    if (unit.slopSuffix == Unit::Slop::MALFORMED) {
      warn("phrase_slop_malformed", "malformed phrase slop suffix consumed; exact slop 0 is used");
    } else if (unit.slopSuffix == Unit::Slop::CLAMPED) {
      warn("phrase_slop_clamped", "phrase slop overflow clamped to INT_MAX");
    }
    if (field && !unit.text.empty() && !takesValue(*field, unit.text)) field.reset();
    if (unit.head.empty() || field) {
      add(level, unit.sign, unit.text.empty() ? nullptr : phrase(over(field), unit));
      return;
    }
    // The head is not a field for this value: it stays literal text, and the
    // quoted value is an unfielded phrase (site:"foo bar" from a search box
    // keeps its phrase-ness).
    const api::Query* head = match(expFields, unit.head);
    if (unit.text.empty()) {
      add(level, unit.sign, head);
      return;
    }
    const api::Query* quoted = phrase(expFields, unit);
    if (unit.sign != Sign::PROHIBITED && joins(level)) {
      Clause both[] = {{head, true}, {quoted, true}};
      add(level, unit.sign, collapse(both, {}, 0));
      return;
    }
    add(level, unit.sign, head);
    add(level, Sign::NONE, quoted);
    level.split = unit.sign != Sign::PROHIBITED;
  }

  const api::Query* word(const Unit& unit) {
    // Without its quote name:"foo reads as name:foo, but the name was judged,
    // and a narrowed one declared, when the quote was found.
    if (unit.quoteDropped) searchField(unit.name());

    // A head that is not a queryable/allowed field leaves the whole token as
    // literal text, and so does a missing value, except in name:* (has a value).
    // '*' and '~' that the field cannot read are text too.
    std::optional<Field> field;
    Kind kind = unit.kind;
    std::string_view text = unit.token;
    if (!unit.head.empty() && !unit.text.empty()) {
      field = searchField(unit.name());
      if (field && exactOnly(field->type()) && kind != Kind::WORD) {
        warn("numeric_field_syntax",
             fmt::format("field '{0}' requires exact-match syntax; wildcard '*' and fuzzy '~' do not "
                         "apply - use {0}:value for an exact match", field->name));
        field.reset();
        kind = Kind::WORD;
        text = api::build::arenaStr(arena, fmt::format("{}{}", text, unit.suffix));
      }
      if (field && !takesValue(*field, unit.text)) field.reset();
    } else if (!unit.head.empty() && unit.kind == Kind::PREFIX && existsField(unit.name())) {
      api::ExistsQuery exists;
      exists.field = unit.name();
      return node(exists);
    }

    if (field) text = unit.text;
    std::optional<int32_t> edits = unit.edits;
    if (kind == Kind::FUZZY && edits > 2) {
      warn("fuzzy_clamped",
           fmt::format("fuzzy edit distance {} clamped to the supported maximum of 2", *edits));
      edits = 2;
    }
    if (kind == Kind::PREFIX) {
      return perField(over(field), [&](const Field& f) {
        api::PrefixQuery prefix;
        prefix.field = f.name;
        prefix.prefix = text;
        return prefix;
      });
    }
    if (kind == Kind::FUZZY && edits != 0) {  // foo~0 is a plain word
      return perField(over(field), [&](const Field& f) {
        api::FuzzyQuery fuzzy;
        fuzzy.field = f.name;
        fuzzy.term = text;
        fuzzy.max_edits = edits;  // unset = AUTO by term length
        return fuzzy;
      });
    }
    return match(over(field), text);
  }

  // Quoted text takes the natural arm per field type: a positional
  // PhraseQuery for analyzed TEXT; for unanalyzed STRING/ID the whole quoted
  // text is one exact term, so it is a plain Match.
  const api::Query* phrase(std::span<const Field> fields, const Unit& unit) {
    const api::Val* val = nullptr;
    return perField(fields, [&](const Field& f) -> api::Query {
      if (f.type().type() == FieldType::Type::TEXT) {
        api::PhraseQuery phrase;
        phrase.field = f.name;
        phrase.text = unit.text;
        phrase.slop = unit.slop;
        phrase.analyzer = opts.analyzer;
        return asQuery(phrase);
      }
      if (unit.slopSuffix != Unit::Slop::NONE) {
        warn("phrase_slop_inapplicable",
             fmt::format("phrase slop does not apply to non-TEXT field '{}'; "
                         "the quoted value remains an exact match", f.name));
      }
      if (val == nullptr) val = value(unit.text);
      return asQuery(matchLeaf(f, val));
    });
  }

  const api::Query* match(std::span<const Field> fields, std::string_view text) {
    const api::Val* val = value(text);
    return perField(fields, [&](const Field& f) { return matchLeaf(f, val); });
  }

  api::Match matchLeaf(const Field& field, const api::Val* val) {
    api::Match match;
    match.field = field.name;
    match.val = val;
    // the operator shapes analyzed multi-term combination; unanalyzed
    // STRING/ID matches are single terms, so it would be echo noise there
    if (field.type().type() == FieldType::Type::TEXT) {
      match.operator_ = opts.operator_;
      match.analyzer = opts.analyzer;
    }
    return match;
  }

  // ---- arena emission ----

  // Expand a per-field leaf over the fields: one field emits the leaf
  // directly; several emit a Boolean optional group (scores sum across fields;
  // a max-scoring dismax alternative is a future engine question).
  template <typename Make>
  const api::Query* perField(std::span<const Field> fields, Make&& make) {
    auto weighted = [&](const Field& f) {
      api::Query leaf = asQuery(make(f));
      if (f.weight == 1.0f) return leaf;
      api::BoostQuery boost;
      boost.query = node(leaf);
      boost.boost = f.weight;
      return asQuery(boost);
    };
    if (fields.size() == 1) return node(weighted(fields[0]));
    api::BooleanQuery bq;
    auto* leaf = api::build::allocArray(bq.optional, fields.size(), arena);
    for (const Field& f : fields) *leaf++ = weighted(f);
    return node(bq);
  }

  std::span<const Field> over(const std::optional<Field>& field) const {
    return field ? std::span<const Field>(&*field, 1) : std::span<const Field>(expFields);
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
    } catch (const RequestError& e) {
      if (e.code == "retrieval_only") throw;
      return nullptr;
    }
  }

  const ResolvedFieldHandle* queryableFor(std::string_view name) {
    auto* target = fieldFor(name, OpClass::SEARCH);
    return target && (termQueryable(*target->fieldType) || columnMatchQueryable(*target->fieldType))
        ? target : nullptr;
  }

  bool isAllowed(const ResolvedFieldHandle& target) {
    if (opts.allowed_fields.empty()) return true;
    for (auto name : opts.allowed_fields) {
      // The list describes SEARCH targets; existence does not widen the grant.
      auto* allowed = fieldFor(name, OpClass::SEARCH);
      if (allowed && allowed->physicalName == target.physicalName) return true;
    }
    return false;
  }

  // What searchField() will answer.  Declaring or throwing is left to it, so
  // that both happen in input order.
  bool isField(std::string_view name) {
    try {
      auto* target = queryableFor(name);
      return target && isAllowed(*target);
    } catch (const RequestError&) {
      return false;
    }
  }

  // The queryable field for a head, or nothing (degrade to text).
  std::optional<Field> searchField(std::string_view name) {
    auto* target = queryableFor(name);
    if (!target || narrowed(name, *target)) return std::nullopt;
    return Field{name, target};
  }

  bool existsField(std::string_view name) {
    auto* target = fieldFor(name, OpClass::EXISTS);
    if (!target) {
      warn("exists_field_unknown",
           fmt::format("field '{}' is unknown; field:* was treated as text", name));
      return false;
    }
    if (!target->fieldType->indexed() && !target->fieldType->hasColumn()) {
      warn("exists_field_unqueryable",
           fmt::format("field '{}' is neither indexed nor column-stored; field:* was treated as text", name));
      return false;
    }
    return !narrowed(name, *target);
  }

  bool narrowed(std::string_view name, const ResolvedFieldHandle& target) {
    if (isAllowed(target)) return false;
    warn("field_narrowed",
         fmt::format("field '{}' is outside this request's allowed_fields; treated as text", name));
    return true;
  }

  // Column numerics and fields without free-text expansion take exact-match
  // literals only.
  static bool exactOnly(FieldType& type) {
    return columnMatchQueryable(type) || !type.supports(FieldType::FREE_TEXT);
  }

  // Whether the field can match this value.  One it cannot read degrades to
  // text with a warning, keeping simple_query build lenient.
  bool takesValue(const Field& field, std::string_view text) {
    if (!exactOnly(field.type()) || coercible(field.type(), text)) return true;
    warn("numeric_field_value",
         fmt::format("'{}' is not a valid {} value for field '{}'; treated as text",
                     text, literalTypeName(field.type().type()), field.name));
    return false;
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
