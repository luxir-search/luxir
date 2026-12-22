// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/Highlighter.h"

#include <deque>
#include <ranges>

#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/api/build.h"
#include "luxir/query/FieldResolver.h"
#include "luxir/query/ListPhraseMatcher.h"
#include "luxir/search/HighlightFragments.h"
#include "luxir/search/SearchRequest.h"

namespace luxir {
namespace {
using namespace highlight;

bool isText(FieldType* type) {
  return type && type->type() == FieldType::TEXT && !type->isPluginOutput();
}

bool isStoredText(const FieldType* type) {
  return type && type->hasStoredPhraseSource() && !flattenedType(type) && !type->isPluginOutput();
}

struct Phrase {
  std::vector<std::vector<std::string_view>> slots;
  std::vector<int32_t> positions;
  int32_t slop;
  bool operator==(const Phrase&) const = default;
};

struct Term {
  uint32_t unit = UINT32_MAX;
  bool phrase = false;
};

struct Pattern {
  const TermPredicate& predicate;
  const Query& query;
  uint32_t unit;
};

struct Variant {
  const TextFieldType* type;
  std::string_view physical;
  uint32_t& units;  // The next unit in the logical field.
  boost::unordered_flat_map<std::string_view, Term, PackedTermHash, PackedTermEqual> terms;
  std::vector<Pattern> patterns;
  std::vector<std::pair<Phrase, uint32_t>> phrases;

  Variant(const TextFieldType* type, std::string_view physical, uint32_t& units)
      : type(type), physical(physical), units(units) {}
};

struct Field {
  std::string input, output;
  std::map<std::string_view, Variant, std::less<>> variants;
  uint32_t units = 0;

  Field(std::string_view input, std::string_view output) : input(input), output(output) {}
};

struct FieldMatches {
  std::pmr::vector<Match> matches;
  std::pmr::vector<Mark> marks;
  std::pmr::vector<size_t> frequencies;

  explicit FieldMatches(std::pmr::memory_resource& mr) : matches(&mr), marks(&mr), frequencies(&mr) {}

  void clear(size_t units) {
    matches.clear();
    marks.clear();
    frequencies.assign(units, 0);
  }
};

class VariantWalk {
  struct TokenSpan {
    int32_t position;
    uint32_t value;
    Bytes bytes;
    std::vector<int32_t>* list;
    bool marked = false;
  };
  const Variant& variant;
  std::unique_ptr<TokenChain> chain;
  PhrasePositionLists lists;
  std::pmr::deque<ListPhraseMatcher> matchers;
  std::pmr::vector<TokenSpan> tokens;
  std::pmr::vector<size_t> cursors;  // Forward token cursor per slot.
  std::pmr::vector<size_t> pieces;   // Match index per value of the current phrase witness.
  RequestControl& control;
  WorkCheck work;

  Bytes sourceBytes(std::string_view text) {
    auto& token = chain->getToken();
    int begin = chain->sourceOffset(token.startOffset, false);
    int end = chain->sourceOffset(token.endOffset, true);
    if (begin < 0 || begin >= end || (size_t)end > text.size() ||
        ((uint8_t)text[(size_t)begin] & 0xc0) == 0x80 ||
        ((size_t)end < text.size() && ((uint8_t)text[(size_t)end] & 0xc0) == 0x80)) return {};
    return {(uint32_t)begin, (uint32_t)end};
  }

  void reportPhrases(FieldMatches& out, bool byteAxis, size_t valueCount) {
    if (tokens.empty()) return;
    for (auto& token : tokens) {
      work.tick();
      auto& list = *token.list;
      if (list.empty() || list.back() != token.position) list.push_back(token.position);
    }
    pieces.resize(valueCount, SIZE_MAX);
    for (auto [matcher, entry] : std::views::zip(matchers, variant.phrases)) {
      control.check();
      const auto& [phrase, unit] = entry;
      cursors.assign(phrase.slots.size(), 0);
      matcher.forEachMatch([&](std::span<const int32_t> positions, int32_t) {
        work.tick();
        size_t firstPiece = out.matches.size();
        for (size_t slot = 0; slot < positions.size(); ++slot) {
          work.tick();
          auto pos = positions[slot];
          auto& cursor = cursors[slot];
          assert(cursor < tokens.size() && tokens[cursor].position <= pos);
          cursor = (size_t)screaming::gallopLowerBound((int64_t)cursor, (int64_t)tokens.size(),
              pos, [&](int64_t i) { return tokens[(size_t)i].position; });
          for (auto& [position, value, bytes, list, marked] : std::span(tokens).subspan(cursor)) {
            work.tick();
            if (position != pos) break;
            if (bytes.start == bytes.end || !matcher.takesTerm(slot, list)) continue;
            auto coord = byteAxis ? bytes.start : (uint32_t)position;
            auto& piece = pieces[value];
            if (piece == SIZE_MAX) {
              piece = out.matches.size();
              out.matches.push_back({value, unit, coord, coord, bytes});
            } else {
              auto& match = out.matches[piece];
              match.first = std::min(match.first, coord);
              match.last = std::max(match.last, coord);
              match.core.start = std::min(match.core.start, bytes.start);
              match.core.end = std::max(match.core.end, bytes.end);
            }
            if (!marked) out.marks.push_back({value, bytes});
            marked = true;
          }
        }
        ++out.frequencies[unit];
        for (size_t i = firstPiece; i < out.matches.size(); ++i) {
          work.tick();
          pieces[out.matches[i].value] = SIZE_MAX;
        }
      });
    }
    for (auto& token : tokens) {
      work.tick();
      if (!token.list->empty()) token.list->clear();
    }
    tokens.clear();
  }

public:
  VariantWalk(const Variant& variant, std::pmr::memory_resource& mr, RequestControl& control)
      : variant(variant), chain(variant.type->analyzer_->createChain()), matchers(&mr),
        tokens(&mr), cursors(&mr), pieces(&mr), control(control), work(control) {
    std::pmr::vector<std::span<const std::string_view>> slots(&mr);
    for (const auto& [phrase, unit] : variant.phrases) {
      slots.clear();
      for (const auto& slot : phrase.slots) slots.emplace_back(slot);
      matchers.emplace_back(lists, slots, phrase.positions, phrase.slop);
    }
  }

  void analyze(std::span<const std::string_view> values, bool byteAxis, FieldMatches& out) {
    TextTokenWalk walk;
    for (uint32_t value = 0; value < values.size(); ++value) {
      control.check();
      size_t first = out.matches.size(), firstToken = tokens.size();
      try {
        walk.value(*chain, values[value], variant.type->longTerms, variant.physical,
                   [&](std::string_view text, int32_t position) {
          work.tick();
          auto term = variant.terms.find(text);
          std::optional<Bytes> bytes;
          auto offsets = [&] {
            if (!bytes) bytes = sourceBytes(values[value]);
            return *bytes;
          };
          auto record = [&](uint32_t unit) {
            auto span = offsets();
            if (span.start == span.end) return;
            auto coord = byteAxis ? span.start : (uint32_t)position;
            out.matches.push_back({value, unit, coord, coord, span});
          };
          if (term != variant.terms.end()) {
            if (term->second.phrase) tokens.push_back({position, value, offsets(), lists.find(text)});
            if (term->second.unit != UINT32_MAX) record(term->second.unit);
          }
          for (const auto& [predicate, query, unit] : variant.patterns) {
            work.tick();
            if (predicate.accepts(text)) record(unit);
          }
        });
        for (const auto& match : std::span(out.matches).subspan(first)) {
          work.tick();
          ++out.frequencies[match.unit];
          Mark mark{value, match.core};
          if (out.marks.empty() || out.marks.back() != mark) out.marks.push_back(mark);
        }
        continue;
      } catch (const DocumentError&) {
        out.matches.resize(first);
        tokens.resize(firstToken);
      }
      reportPhrases(out, byteAxis, values.size());
      walk = TextTokenWalk();
    }
    reportPhrases(out, byteAxis, values.size());
    control.check();
  }
};

class Highlighter final : public HitDecorator, private QueryVisitor {
  SearchRequest& req;
  const Query* overrideQuery;
  std::string path;
  Options options;
  std::map<std::string, Field, std::less<>> fields;
  bool explicitFields;
  std::vector<std::string_view> inputs;
  std::vector<const Field*> active;

  Variant* target(std::string_view physical) {
    req.control.check();
    auto* type = req.schema->physical(physical);
    if (!isText(type)) return {};
    auto root = physical.substr(0, physical.rfind("__"));
    if (spaceParentPath(root) != path || !isStoredText(req.schema->physical(root))) return {};
    auto it = fields.find(root);
    if (it == fields.end()) {
      if (explicitFields) return {};
      auto local = root.substr(path.empty() ? 0 : path.size() + 1);
      it = fields.try_emplace(std::string(root), local, local).first;
    }
    auto& field = it->second;
    return &field.variants.try_emplace(physical, static_cast<const TextFieldType*>(type),
                                      physical, field.units).first->second;
  }

  void term(std::string_view name, std::string_view text, float) override {
    if (auto t = target(name)) {
      auto& term = t->terms[text];
      if (term.unit == UINT32_MAX) term.unit = t->units++;
    }
  }

  void phrase(std::string_view name, std::span<const std::span<const std::string_view>> slots,
              std::span<const int32_t> positions, int32_t slop, float) override {
    if (auto t = target(name)) {
      Phrase phrase{{}, {positions.begin(), positions.end()}, slop};
      for (auto slot : slots) {
        auto& terms = phrase.slots.emplace_back(slot.begin(), slot.end());
        std::ranges::sort(terms);
        terms.erase(std::unique(terms.begin(), terms.end()), terms.end());
        for (auto text : terms) t->terms[text].phrase = true;
      }
      if (!std::ranges::contains(t->phrases, phrase, [](const auto& p) -> const Phrase& { return p.first; })) {
        t->phrases.emplace_back(std::move(phrase), t->units++);
      }
    }
  }

  void pattern(std::string_view name, const TermPredicate& predicate, float, const Query& query) override {
    if (auto t = target(name)) {
      if (!std::ranges::any_of(t->patterns, [&](const auto& p) { return query.equals(p.query); })) {
        t->patterns.push_back({predicate, query, t->units++});
      }
    }
  }

public:
  Highlighter(SearchRequest& req, FieldResolver& resolver, const api::Highlight& spec, const Query* overrideQuery)
      : req(req), overrideQuery(overrideQuery), path(resolver.path()), explicitFields(!spec.fields.empty()) {
    options.maxFragments = spec.max_fragments.value_or(3);
    options.size = spec.fragment_size.value_or(150);
    using Format = api::Highlight::Format;
    if (options.maxFragments < 0 || options.maxFragments > 100)
      throw RequestError("highlight.max_fragments must be between 0 and 100");
    if (options.size < 1 || options.size > 65536)
      throw RequestError("highlight.fragment_size must be between 1 and 65536");
    if (spec.format != Format::TAGGED && spec.format != Format::PARTS)
      throw RequestError("unknown highlight.format");
    options.parts = spec.format == Format::PARTS;
    if (options.parts && (spec.pre_tag || spec.post_tag || spec.escape_html))
      throw RequestError("highlight.format PARTS does not accept pre_tag, post_tag or escape_html");
    options.preTag = spec.pre_tag.value_or(options.preTag);
    options.postTag = spec.post_tag.value_or(options.postTag);
    options.escape = spec.escape_html.value_or(true);
    for (auto name : spec.fields) {
      try {
        if (name.find_first_of("*?") != std::string_view::npos) throw RequestError("expected a field name");
        const auto& found = resolver.resolveLocal(name, OpClass::RETRIEVE);
        auto root = found.logicalName;
        auto* primary = req.schema->physical(root);
        if (found.fieldType->isPluginOutput() || !isStoredText(primary) ||
            !(isText(primary) || (found.owner && std::ranges::any_of(found.owner->variants, [](const auto& v) {
              return isText(v.second.get());
            })))) {
          throw RequestError("expected a stored field with a TEXT representation");
        }
        auto local = std::string_view(root).substr(path.empty() ? 0 : path.size() + 1);
        if (!fields.try_emplace(root, local, name).second) throw RequestError("duplicate logical field");
      } catch (const RequestError& error) {
        throw RequestError(std::format("highlight.fields '{}': {}", name, error.what()), "invalid_field");
      }
    }
  }

  std::string_view columnName() const override { return "_highlight_"; }

  void bind(std::span<const QuerySource> sources) override {
    if (overrideQuery) overrideQuery->visit(*this, sources.front().context);
    else for (const auto& [query, context] : sources) if (query) query->visit(*this, context);
    for (auto& [root, field] : fields) {
      if (!field.units) continue;
      inputs.push_back(field.input);
      active.push_back(&field);
    }
  }

  std::span<const std::string_view> storedInputs() const override { return inputs; }

  void decorate(std::span<const segdoc>, std::span<const uint32_t> rows, StoredValues stored,
                std::span<api::Val> out, std::pmr::memory_resource& mr) const override {
    if (active.empty()) return;
    RequestMemResource tracking(req.memoryTracker, "highlight scratch", "highlight");
    std::pmr::unsynchronized_pool_resource scratch(&tracking);
    FieldMatches matches(scratch);
    for (size_t input = 0; input < active.size(); ++input) {
      const auto& field = *active[input];
      std::pmr::deque<VariantWalk> variants(&scratch);
      for (const auto& [physical, variant] : field.variants) variants.emplace_back(variant, scratch, req.control);
      bool byteAxis = variants.size() > 1;
      uint32_t window = (uint32_t)(byteAxis ? options.size : std::max(1, options.size / 6));
      for (auto row : rows) {
        auto values = stored(input, row);
        if (values.empty()) continue;
        matches.clear(field.units);
        size_t largest = 0;
        for (auto value : values) {
          largest = std::max(largest, value.size());
          req.control.check();
        }
        {
          size_t estimate;
          if (__builtin_mul_overflow(largest, 2 * variants.size(), &estimate))
            req.memoryTracker.chargeOverflow("highlight", "highlight analysis");
          req.memoryTracker.charge(estimate, "highlight", "highlight analysis");
          auto release = scope_guard([&] { req.memoryTracker.release(estimate); });
          for (auto& variant : variants) variant.analyze(values, byteAxis, matches);
        }
        auto fragments = select(values, matches.matches, matches.frequencies, window, options, req.control, scratch);
        if (fragments.empty()) continue;
        auto result = render(values, fragments, matches.marks, options, req.control, scratch, mr);
        if (out[row].isNull()) out[row].kind.emplace<api::Map>();
        auto& map = std::get<api::Map>(out[row].kind).fields;
        *api::build::mapSlot(map, active.size(), api::build::arenaStr(mr, field.output), mr) = result;
      }
    }
  }
};
} // namespace

std::shared_ptr<HitDecorator> makeHighlighter(SearchRequest& req, FieldResolver& fields,
                                               const api::Highlight& spec, const Query* overrideQuery) {
  return std::make_shared<Highlighter>(req, fields, spec, overrideQuery);
}

} // namespace luxir
