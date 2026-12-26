// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/TypedText.h"

#include <algorithm>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "luxir/analysis/Analyzer.h"
#include "luxir/api/build.h"
#include "luxir/schema/FieldType.h"

namespace luxir {
namespace {

class Reader {
  using Word = TypedWords::Word;
  using Kind = Word::Kind;
  using Link = TypedWords::Link;

  struct Token {
    std::string_view typed;
    std::string_view form;  // empty if the field cannot have the word
    Kind kind;
    int32_t start;          // in the unit
    int32_t end;
    int32_t position;
    int32_t first = 0;
    int32_t places = 0;
    bool unfinished = false;
  };

  struct Group {
    int32_t id;
    TermPolicy longTerms;
    TokenChain* chain;                 // none: values are not normalized
    bool prefix = true;
    bool prefixValue = false;          // STRING or ID
    bool hyphens = false;              // reads a point inside a word as a hyphen
    int32_t position = 0;              // of the next token, if no filter drops one before it
    std::vector<Token> tokens = {};    // of the unit
    std::optional<Token> last = {};    // of the units before
  };

  std::pmr::memory_resource& arena;
  std::vector<Group> texts;
  std::vector<Group> values;
  std::vector<TypedWords::Field> fields;
  std::vector<TypedWords::Place> places;
  std::vector<Word> words;
  int32_t caretPlace = -1;

  std::string_view keep(std::string_view text) { return api::build::arenaStr(arena, text); }

  template <typename T>
  std::span<const T> keep(const std::vector<T>& from) {
    std::span<const T> kept;
    std::ranges::copy(from, api::build::allocArray(kept, from.size(), arena));
    return kept;
  }

  // The tokens of a unit, or false if they are not simply one after the other.
  bool analyze(Group& group, std::string_view text) {
    TokenChain& chain = *group.chain;
    const luxir::Token& token = chain.getToken();
    PackedTerm::TermBuffer scratch;
    group.tokens.clear();
    chain.reset();
    int32_t end = 0;
    while (chain.tail->incrementToken()) {
      int32_t start = chain.sourceOffset(token.startOffset, false);
      if (token.positionIncrement == 0 || token.positionLength > 1 || start < end) return false;
      end = chain.sourceOffset(token.endOffset, true);
      if (end <= start) return false;
      group.position += token.positionIncrement;
      auto term = PackedTerm::fitTerm(group.longTerms, token.text, scratch);
      group.tokens.push_back({text.substr((size_t)start, (size_t)(end - start)), term ? keep(*term) : std::string_view(),
                              token.text.size() > PackedTerm::MAX_LEN ? Kind::VALUE : Kind::TYPED,
                              start, end, group.position});
    }
    group.position += chain.end();
    return true;
  }

  bool analyze(Group& group, std::string_view text, size_t caret) {
    TokenChain& chain = *group.chain;
    if (caret == 0 || !group.prefix) {
      chain.setValue(text);
      return analyze(group, text);
    }
    auto keepStop = chain.keepStopWord(text, caret);
    if (!analyze(group, text)) return false;
    auto next = std::ranges::lower_bound(group.tokens, caret, {}, [](const Token& t) { return (size_t)t.start; });
    if (next != group.tokens.begin() && (next - 1)->kind == Kind::TYPED) (next - 1)->unfinished = true;
    return true;
  }

  // The text with a hyphen for each point that has something on both sides.
  std::string_view hyphened(std::string_view text) {
    std::string out(text);
    for (size_t i = 1; i + 1 < text.size(); i++) {
      if (text[i] == '.' && TypedWords::isMark(".", text.substr(0, i), text.substr(i + 1))) out[i] = '-';
    }
    return keep(out);
  }

  // Two words written together, if that is one word for the group.
  void join(Group& group, const Token& a, const Token& b) {
    if (a.position + 1 != b.position || a.first + a.places != b.first) return;
    if (places[(size_t)b.first - 1].next == Link::BARRIER) return;
    std::string together(a.typed);
    together += b.typed;
    TokenChain& chain = *group.chain;
    const luxir::Token& token = chain.getToken();
    chain.setValue(together);
    chain.reset();
    if (!chain.tail->incrementToken()) return;
    if (chain.sourceOffset(token.startOffset, false) != 0) return;
    if (chain.sourceOffset(token.endOffset, true) != (int)together.size()) return;
    if (token.text.size() > PackedTerm::MAX_LEN) return;
    std::string_view form = keep(token.text);
    if (chain.tail->incrementToken()) return;
    // A stemmer can change the end of the whole, but where the second word begins
    // is known from what it does not change.
    std::string first(a.typed);
    chain.normalizeTerm(first);
    bool seam = form.size() > first.size() && form.starts_with(first);
    words.push_back({.form = form, .group = group.id, .first = a.first, .places = a.places + b.places,
                     .kind = Kind::JOIN, .mark = seam ? (int32_t)first.size() : 0, .unfinished = b.unfinished});
  }

  // Places for the tokens of a unit, and the words over them. A barrier stands
  // before it.
  TypedText::Result add(std::string_view text, bool barrier, size_t caret) {
    std::vector<int32_t> starts;
    for (const Group& group : texts) {
      for (const Token& token : group.tokens) starts.push_back(token.start);
    }
    if (starts.empty() && caret != 0 && std::ranges::any_of(values, &Group::prefixValue)) starts.push_back(0);
    std::ranges::sort(starts);
    starts.erase(std::ranges::unique(starts).begin(), starts.end());
    TypedText::Result unit{.first = (int32_t)places.size(), .places = (int32_t)starts.size()};
    if (starts.empty()) return unit;
    if (barrier && !places.empty()) places.back().next = Link::BARRIER;
    places.resize(places.size() + starts.size());

    auto placesBefore = [&](int32_t offset) {
      return (int32_t)(std::ranges::lower_bound(starts, offset) - starts.begin());
    };
    int32_t atCaret = caret == 0 ? -1 : unit.first + placesBefore((int32_t)caret) - 1;
    std::vector<bool> asTyped(starts.size());  // a word of the text itself begins at the place
    for (Group& group : texts) {
      const Token* before = nullptr;
      for (Token& token : group.tokens) {
        token.first = unit.first + placesBefore(token.start);
        token.places = unit.first + placesBefore(token.end) - token.first;
        // A different analyzer may have a later token at the caret.
        if (token.unfinished) {
          token.unfinished = atCaret < token.first + token.places;
          if (token.unfinished) caretPlace = atCaret;
        }
        if (!group.hyphens) asTyped[(size_t)(token.first - unit.first)] = true;
        if (before && before->first + before->places == token.first) {
          auto between = text.substr((size_t)before->end, (size_t)(token.start - before->end));
          if (TypedWords::isMark(between, before->typed, token.typed)) places[(size_t)token.first - 1].next = Link::MARK;
        }
        if (!token.form.empty()) {
          words.push_back({.form = token.form, .group = group.id, .first = token.first, .places = token.places,
                           .kind = token.kind, .unfinished = token.unfinished});
        }
        before = &token;
      }
    }
    // Where only a hyphen would divide the text, a point stands inside a word.
    for (int32_t p = 1; p < unit.places; p++) {
      if (!asTyped[(size_t)p]) places[(size_t)(unit.first + p - 1)].next = Link::POINT;
    }
    for (Group& group : texts) {
      for (const Token& token : group.tokens) {
        if (group.last && group.last->kind == Kind::TYPED && token.kind == Kind::TYPED) join(group, *group.last, token);
        group.last = token;
      }
    }
    for (const Group& group : values) {
      std::string value(text);
      if (group.chain) group.chain->normalizeTerm(value);
      PackedTerm::TermBuffer scratch;
      auto term = PackedTerm::fitTerm(group.longTerms, value, scratch);
      if (!term) continue;
      bool unfinished = atCaret >= unit.first && group.prefixValue && !value.empty() && value == *term;
      if (unfinished) caretPlace = atCaret;
      words.push_back({.form = keep(*term), .group = group.id, .first = unit.first, .places = unit.places,
                       .kind = Kind::VALUE, .unfinished = unfinished});
    }
    return unit;
  }

public:
  Reader(std::span<const ResolvedWeightedField> searched, const Analyzer* named, FieldResolver& resolver,
         std::pmr::memory_resource& arena, bool hasCaret) : arena(arena) {
    auto isText = [](const FieldType& type) { return type.type() == FieldType::TEXT; };
    auto grouped = groupFields(searched, [&](const FieldType& a, const FieldType& b) {
      if (a.type() != b.type() || a.longTerms != b.longTerms) return false;
      if (isText(a)) return named || ((const TextFieldType&)a).analyzesLike((const TextFieldType&)b);
      return a.type() != FieldType::STRING || ((const StrFieldType&)a).normalizesLike((const StrFieldType&)b);
    }, hasCaret);
    for (size_t f = 0; f < searched.size(); f++) {
      fields.push_back({keep(searched[f].target->physicalName), searched[f].weight, grouped.group[f]});
    }
    for (size_t g = 0; g < grouped.first.size(); g++) {
      const auto& field = searched[grouped.first[g]];
      bool text = isText(field.type());
      auto* chain = text ? &resolver.textChain(*field.target, named) : resolver.chain(*field.target);
      bool prefixValue = field.prefix && (field.type().type() == FieldType::STRING || field.type().type() == FieldType::ID);
      (text ? texts : values).push_back({(int32_t)g, field.type().longTerms, chain, field.prefix, prefixValue});
    }
  }

  TypedText read(std::span<const TypedText::Unit> units) {
    // Another reading of the whole text by every group, over the same places.
    std::vector<std::string_view> others;
    for (const auto& unit : units) others.push_back(hyphened(unit.text));
    bool points = !std::ranges::equal(units, others, {}, &TypedText::Unit::text);
    if (points) {
      for (size_t g = 0, n = texts.size(); g < n; g++) {
        texts.push_back(texts[g]);
        texts.back().hyphens = true;
      }
    }

    std::vector<TypedText::Result> results(units.size());
    bool barrier = false;
    for (size_t i = 0; i < units.size(); i++) {
      bool apart = !std::ranges::all_of(texts, [&](Group& group) {
        return analyze(group, group.hyphens ? others[i] : units[i].text, units[i].caret);
      });
      results[i] = apart ? TypedText::Result{.apart = true} : add(units[i].text, barrier, units[i].caret);
      if (units[i].needed) {
        for (int32_t p = 0; p < results[i].places; p++) places[(size_t)(results[i].first + p)].needed = true;
      }
      // What has no place leaves its barrier to the next one that has.
      if (results[i].places > 0) barrier = false;
      barrier = barrier || apart || units[i].barrier;
    }
    if (points) {
      // What both readings have is as it was typed, which was added first.
      auto what = [](const Word& word) { return std::tuple(word.group, word.first, word.places, word.kind); };
      std::ranges::stable_sort(words, {}, what);
      words.erase(std::ranges::unique(words, {}, what).begin(), words.end());
    }
    return {{.places = keep(places), .fields = keep(fields), .words = keep(words)}, keep(results), caretPlace};
  }
};

} // namespace

TypedText readTypedText(std::span<const TypedText::Unit> units, std::span<const ResolvedWeightedField> fields,
                        const Analyzer* named, FieldResolver& resolver, std::pmr::memory_resource& arena) {
  return Reader(fields, named, resolver, arena,
                std::ranges::any_of(units, [](const TypedText::Unit& unit) { return unit.caret != 0; })).read(units);
}

} // namespace luxir
