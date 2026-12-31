// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/TypedText.h"

#include <algorithm>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "luxir/analysis/Analyzer.h"
#include "luxir/api/build.h"
#include "luxir/query/TypedLayout.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/Cursor.h"

namespace luxir {

// How words are looked up as `typos` says, which is checked even if it is off.
FieldTypoPolicy FieldTypoOptions::resolve(const api::Typos* typos, std::optional<bool> fieldSpacing,
                                         std::string_view query) const {
  auto policy = defaults;
  auto& rules = policy.corrections;
  if (typos) {
    rules.off = typos->off;
    if (typos->no_edit_words) policy.noEditWords = typos->no_edit_words->v;
  }
  rules.spacingOff = !fieldSpacing.value_or(spacing.value_or(instant || !rules.off));
  auto lengths = typos && typos->lengths ? typos->lengths->v : std::span<const int32_t>{};
  if (typos && typos->off && !lengths.empty()) {
    throw RequestError(std::format("{} 'typos' is off; write false alone or supply lengths to enable corrections", query));
  }
  if (lengths.size() > 2) {
    throw std::runtime_error(std::format(
        "{} 'typos' takes one or two lengths, like [4,8]; got {}", query, lengths.size()));
  }
  for (int32_t length : lengths) {
    if (length < 1) {
      throw std::runtime_error(std::format("{} 'typos.lengths' got {}; use positive lengths such as [4,8]", query, length));
    }
  }
  if (lengths.size() == 2 && lengths[1] < lengths[0]) {
    throw std::runtime_error(std::format(
        "{} 'typos.lengths' got [{},{}]; give one length or two in nondecreasing order",
        query, lengths[0], lengths[1]));
  }
  if (typos && typos->no_edits) {
    using Mode = TypedWords::NoEdits;
    rules.noEdits = Mode::NONE;
    for (auto entry : typos->no_edits->v) {
      Mode mask;
      if (entry == "digits") mask = Mode::DIGITS;
      else if (entry == "digit_words") mask = Mode::DIGIT_WORDS;
      else if (entry == "first_letter") mask = Mode::FIRST_LETTER;
      else {
        throw RequestError(std::format("{} 'typos.no_edits' got '{}'. Use any of 'digits', 'digit_words', and 'first_letter'.",
                                       query, entry));
      }
      rules.noEdits = (Mode)((uint8_t)rules.noEdits | (uint8_t)mask);
    }
  }
  if (typos && typos->lengths && lengths.empty()) rules.lengths.reset();
  if (!lengths.empty()) {
    rules.lengths.emplace(lengths[0], lengths.size() > 1 ? lengths[1] : std::numeric_limits<int32_t>::max());
  }
  return policy;
}

namespace {

// Both the typed input and an entry's source require a linear reading. Keep
// increments even when a filter dropped a token at the end of a unit.
bool readLinear(TokenChain& chain, TermPolicy longTerms, int32_t& position, auto&& put) {
  const luxir::Token& token = chain.getToken();
  PackedTerm::TermBuffer scratch;
  chain.reset();
  int32_t end = 0;
  while (chain.tail->incrementToken()) {
    int32_t start = chain.sourceOffset(token.startOffset, false);
    if (token.positionIncrement == 0 || token.positionLength > 1 || start < end) return false;
    end = chain.sourceOffset(token.endOffset, true);
    if (end <= start) return false;
    position += token.positionIncrement;
    put(PackedTerm::fitTerm(longTerms, token.text, scratch).value_or(std::string_view{}),
        token.text.size() > PackedTerm::MAX_LEN, start, end, position);
  }
  position += chain.end();
  return true;
}

std::optional<std::string_view> valueForm(TokenChain* chain, TermPolicy policy, std::string& value,
                                          PackedTerm::TermBuffer& scratch) {
  if (chain) chain->normalizeTerm(value);
  return PackedTerm::fitTerm(policy, value, scratch);
}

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
    struct SynonymAnalysis {
      SynonymSet::Analysis source, target;
      TokenChain* targetChain;
    };
    int32_t id;
    TermPolicy longTerms;
    TokenChain* chain;                 // none: values are not normalized
    bool prefix = true;
    bool prefixValue = false;          // STRING or ID
    bool spacing = true;
    int32_t original = -1;            // group whose points this reading replaces with hyphens
    int32_t position = 0;              // of the next token, if no filter drops one before it
    std::vector<Token> tokens = {};    // of the unit
    std::optional<Token> last = {};    // of the units before
    // The single letters typed one after the other, up to the last token.
    std::vector<std::pair<Token, TypedLayout::Word>> letters = {};
    std::optional<SynonymAnalysis> synonymAnalysis = {};
  };

  struct Geometry {
    struct GroupState {
      int32_t holes = 0;
      int32_t origin = 0;  // group.position + holes when the run started
      int32_t run = -1;
      std::vector<TypedLayout::Word> tokens;
      TypedLayout::Word last;
    };
    std::vector<GroupState> groups;
    std::vector<TypedLayout::Run> runs;
    std::vector<TypedLayout::Word> words;
    bool newRun = true;
  };

  std::pmr::memory_resource& arena;
  std::vector<Group> texts;
  std::vector<Group> values;
  std::vector<TypedWords::Field> fields;
  std::vector<TypedWords::Corrections> groupCorrections;
  std::vector<std::span<const std::string_view>> protection;
  std::vector<TypedWords::Place> places;
  std::vector<Word> words;
  bool noEditAtCaret;
  const Synonyms* synonyms;
  bool valueSynonyms;
  bool explainSynonyms;
  std::vector<std::vector<Synonyms::Word>> synonymWords;
  std::span<const bool> synonymFields;
  int32_t synonymRun = 0;

  std::string_view keep(std::string_view text) { return api::build::arenaStr(arena, text); }

  template <typename T>
  std::span<const T> keep(const std::vector<T>& from) {
    std::span<const T> kept;
    std::ranges::copy(from, api::build::allocArray(kept, from.size(), arena));
    return kept;
  }

  // The tokens of a unit, or false if they are not simply one after the other.
  bool analyze(Group& group, std::string_view text) {
    group.tokens.clear();
    return readLinear(*group.chain, group.longTerms, group.position,
                      [&](std::string_view form, bool longTerm, int32_t start, int32_t end, int32_t position) {
      group.tokens.push_back({text.substr((size_t)start, (size_t)(end - start)),
                              form.empty() ? form : keep(form), longTerm ? Kind::VALUE : Kind::TYPED,
                              start, end, position});
    });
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

  bool analyzeStrict(const TypedText::Unit& unit, size_t primary, std::span<const TypedText::Phrase>& phrases) {
    auto groups = std::span(texts).first(primary);
    for (Group& group : groups) {
      int32_t first = group.position;
      if (!analyze(group, unit.text, unit.caret)) return false;
      for (Group& alternate : std::span(texts).subspan(primary)) {
        if (alternate.original != group.id) continue;
        alternate.tokens.clear();
        alternate.position += group.position - first;
      }
    }
    if (std::ranges::all_of(groups, [](const Group& group) { return group.tokens.empty(); })) return true;
    auto boundaries = [](const Token& token) { return std::pair(token.start, token.end); };
    const auto& first = groups.front().tokens;
    for (const Group& group : groups) {
      if (group.tokens.empty() || !std::ranges::equal(first, group.tokens, {}, boundaries, boundaries)
          || std::ranges::any_of(group.tokens, [](const Token& token) { return token.form.empty(); })
          || (group.prefix && (!group.tokens.back().unfinished || (size_t)group.tokens.back().end != unit.caret))) return false;
    }
    if (first.size() == 1) return true;
    auto* out = api::build::allocArray(phrases, primary, arena);
    for (const Group& group : groups) {
      auto& phrase = out[(size_t)group.id];
      auto* terms = api::build::allocArray(phrase.terms, group.tokens.size(), arena);
      auto* positions = api::build::allocArray(phrase.positions, group.tokens.size(), arena);
      int32_t base = group.tokens.front().position;
      for (const Token& token : group.tokens) {
        *terms++ = token.form;
        *positions++ = token.position - base;
      }
      phrase.unfinished = group.prefix;
    }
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

  // Whether nothing is between two tokens of a group that stands in the way of a join.
  bool touch(const Token& a, const Token& b) const {
    return a.position + 1 == b.position && a.first + a.places == b.first
        && places[(size_t)b.first - 1].next != Link::BARRIER;
  }

  // Words written together, if that is one word for the group.
  bool join(Group& group, std::span<const Token* const> tokens) {
    const Token& a = *tokens.front();
    const Token& b = *tokens.back();
    std::string together;
    for (const Token* token : tokens) together += token->typed;
    TokenChain& chain = *group.chain;
    const luxir::Token& token = chain.getToken();
    chain.setValue(together);
    chain.reset();
    if (!chain.tail->incrementToken()) return false;
    if (chain.sourceOffset(token.startOffset, false) != 0) return false;
    if (chain.sourceOffset(token.endOffset, true) != (int)together.size()) return false;
    if (token.text.size() > PackedTerm::MAX_LEN) return false;
    std::string_view form = keep(token.text);
    if (chain.tail->incrementToken()) return false;
    // A stemmer can change the end of the whole, but where the second word begins
    // is known from what it does not change.
    std::string first(a.typed);
    chain.normalizeTerm(first);
    bool seam = tokens.size() == 2 && form.size() > first.size() && form.starts_with(first);
    words.push_back({.form = form, .group = group.id, .first = a.first, .places = b.first + b.places - a.first,
                     .kind = Kind::JOIN, .mark = seam ? (int32_t)first.size() : 0,
                     .unfinished = tokens.size() == 2 && b.unfinished});
    return true;
  }

  // Three and more single letters are also read as one word, h m s as HMS and H.M.S.: the
  // whole run, and without a letter at the caret, where the next word may begin. The word
  // is complete: whoever types the letters one by one goes on with a space.
  void joinLetters(Group& group, Geometry* geometry) {
    std::vector<const Token*> tokens;
    for (const auto& [token, _] : group.letters) tokens.push_back(&token);
    for (; tokens.size() > 2; tokens.pop_back()) {
      if (join(group, tokens) && geometry) {
        const auto& from = group.letters.front().second;
        const auto& to = group.letters[tokens.size() - 1].second;
        if (to.run < 0 || from.run != to.run) geometry->words.emplace_back();
        else geometry->words.push_back({to.run, from.first, to.last, TypedLayout::Origin::JOIN});
      }
      if (!tokens.back()->unfinished) break;
    }
    group.letters.clear();
  }

  // Places for the tokens of a unit, and the words over them. A barrier stands
  // before it.
  template <bool Capture, bool Strict = false>
  TypedText::Result add(std::string_view text, bool barrier, size_t caret, Geometry* geometry) {
    std::vector<int32_t> starts;
    for (const Group& group : texts) {
      for (const Token& token : group.tokens) starts.push_back(token.start);
    }
    if (starts.empty() && caret != 0 && std::ranges::any_of(values, &Group::prefixValue)) starts.push_back(0);
    if (!Strict && starts.empty() && valueSynonyms && texts.empty()) starts.push_back(0);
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
    if constexpr (Capture) positionWords(*geometry);
    for (Group& group : texts) {
      const Token* before = nullptr;
      for (Token& token : group.tokens) {
        token.first = unit.first + placesBefore(token.start);
        token.places = unit.first + placesBefore(token.end) - token.first;
        // A different analyzer may have a later token at the caret.
        if (token.unfinished) token.unfinished = atCaret < token.first + token.places;
        if (group.original < 0) asTyped[(size_t)(token.first - unit.first)] = true;
        if (!Strict && before && before->first + before->places == token.first) {
          auto between = text.substr((size_t)before->end, (size_t)(token.start - before->end));
          if (TypedWords::isMark(between, before->typed, token.typed)) places[(size_t)token.first - 1].next = Link::MARK;
        }
        if (!token.form.empty()) {
          bool here = token.first <= atCaret && atCaret < token.first + token.places;
          words.push_back({.form = token.form, .group = group.id, .first = token.first, .places = token.places,
                           .kind = token.kind, .unfinished = token.unfinished, .noEdit = noEditAtCaret && here,
                           .strict = Strict});
          if constexpr (Capture) {
            auto& state = geometry->groups[(size_t)(&group - texts.data())];
            geometry->words.push_back(state.tokens[(size_t)(&token - group.tokens.data())]);
          }
        }
        before = &token;
      }
    }
    // Where only a hyphen would divide the text, a point stands inside a word.
    for (int32_t p = 1; p < unit.places; p++) {
      if (!Strict && !asTyped[(size_t)p]) places[(size_t)(unit.first + p - 1)].next = Link::POINT;
    }
    for (Group& group : texts) {
      for (const Token& token : group.tokens) {
        bool touches = !Strict && group.spacing && group.last && group.last->kind == Kind::TYPED && token.kind == Kind::TYPED
            && touch(*group.last, token);
        bool joined = touches && join(group, std::array<const Token*, 2>{&*group.last, &token});
        if constexpr (Capture) {
          auto& state = geometry->groups[(size_t)(&group - texts.data())];
          const auto& current = state.tokens[(size_t)(&token - group.tokens.data())];
          // Record the pair before joinLetters can append another word.
          if (joined) {
            if (current.run < 0 || state.last.run != current.run) geometry->words.emplace_back();
            else geometry->words.push_back({current.run, state.last.first, current.last, TypedLayout::Origin::JOIN});
          }
          state.last = current;
        }
        if (!touches) joinLetters(group, geometry);
        if (!Strict && token.kind == Kind::TYPED && TypedWords::casedLetters(token.form).size() == 1) {
          auto& at = group.letters.emplace_back(token, TypedLayout::Word{}).second;
          if constexpr (Capture) at = geometry->groups[(size_t)(&group - texts.data())].last;
        } else {
          joinLetters(group, geometry);
        }
        group.last = token;
      }
      if constexpr (Strict) {
        joinLetters(group, geometry);
        group.last.reset();
      }
    }
    for (Group& group : values) {
      std::string value(text);
      PackedTerm::TermBuffer scratch;
      auto term = valueForm(group.chain, group.longTerms, value, scratch);
      bool unfinished = term && atCaret >= unit.first && group.prefixValue && !value.empty() && value == *term;
      auto form = term ? keep(*term) : std::string_view{};
      if (!Strict && group.synonymAnalysis) {
        synonymWords[(size_t)group.id].push_back({form, ++group.position, unit.first, unit.first + unit.places, synonymRun});
      }
      if (!term) continue;
      words.push_back({.form = form, .group = group.id, .first = unit.first, .places = unit.places,
                       .kind = Kind::VALUE, .unfinished = unfinished});
      if constexpr (Capture) geometry->words.emplace_back();
    }
    return unit;
  }

public:
  Reader(std::span<const ResolvedWeightedField> searched, const Analyzer* named, FieldResolver& resolver,
         std::pmr::memory_resource& arena, bool hasCaret, bool noEditAtCaret, bool spacing,
         const FieldTypoOptions* defaults, const Synonyms* synonyms)
      : arena(arena), noEditAtCaret(noEditAtCaret), synonyms(synonyms),
        valueSynonyms(synonyms && std::ranges::any_of(searched, &ResolvedWeightedField::synonymValue)),
        explainSynonyms(synonyms && resolver.explains()) {
    auto isText = [](const FieldType& type) { return type.type() == FieldType::TEXT; };
    auto indexAnalyzer = [&](const FieldType& type) -> const Analyzer* {
      if (isText(type)) return ((const TextFieldType&)type).analyzer_.get();
      if (type.type() == FieldType::STRING) return ((const StrFieldType&)type).normalizer.get();
      return nullptr;
    };
    auto analysisKey = [](const Analyzer* analyzer, TermPolicy policy, bool text) -> SynonymSet::Analysis {
      return {analyzer ? analyzer->fingerprint(policy) : 0, policy, text,
              analyzer ? analyzer->unversionedIdentity() : 0};
    };
    auto alike = [&](const FieldType& a, const FieldType& b, bool queryAnalysis) {
      if (a.type() != b.type() || a.longTerms != b.longTerms) return false;
      if (!queryAnalysis) {
        auto* aa = indexAnalyzer(a);
        auto* ba = indexAnalyzer(b);
        if ((aa && aa->unversionedIdentity()) || (ba && ba->unversionedIdentity())) return aa == ba;
      }
      if (isText(a)) return (named && queryAnalysis) || ((const TextFieldType&)a).analyzesLike((const TextFieldType&)b);
      return a.type() != FieldType::STRING || ((const StrFieldType&)a).normalizesLike((const StrFieldType&)b);
    };
    auto grouped = groupFields(searched, [&](const FieldType& a, const FieldType& b) {
      return alike(a, b, !synonyms);
    }, hasCaret);
    if (defaults) grouped = groupByPolicy(searched, grouped, *defaults, named, resolver);
    std::vector<bool> enabledGroups;
    if (synonyms) {
      synonymWords.resize(grouped.first.size());
      enabledGroups.resize(grouped.first.size());
      auto* enabled = api::build::allocArray(synonymFields, searched.size(), arena);
      for (size_t f = 0; f < searched.size(); ++f) {
        enabled[f] = searched[f].synonyms.value_or(true);
        if (enabled[f]) enabledGroups[(size_t)grouped.group[f]] = true;
      }
    }
    for (size_t f = 0; f < searched.size(); f++) {
      const auto& field = searched[f];
      float lengthWeight = field.fixedPrefixLengthWeight().value_or(TypedWords::Field::DEFAULT_PREFIX_LENGTH_WEIGHT);
      fields.push_back({.name = keep(field.target->physicalName), .weight = field.weight, .group = grouped.group[f],
                        .prefixLengthWeight = lengthWeight});
    }
    for (size_t g = 0; g < grouped.first.size(); g++) {
      const auto& field = searched[grouped.first[g]];
      bool text = isText(field.type());
      auto* chain = text ? &resolver.textChain(*field.target, named) : resolver.chain(*field.target);
      bool value = field.valueWord();
      bool groupSpacing = groupCorrections.empty() ? spacing : !groupCorrections[g].spacingOff;
      std::optional<Group::SynonymAnalysis> analysis;
      if (synonyms && (text || value) && enabledGroups[g]) {
        auto policy = field.type().longTerms;
        const Analyzer* index = indexAnalyzer(field.type());
        const Analyzer* source = text && named ? named : index;
        analysis = Group::SynonymAnalysis{analysisKey(source, policy, text), analysisKey(index, policy, text),
                                         text && named ? resolver.chain(*field.target) : chain};
      }
      (text ? texts : values).push_back({.id = (int32_t)g, .longTerms = field.type().longTerms, .chain = chain,
                                        .prefix = field.prefix, .prefixValue = field.prefix && value,
                                        .spacing = groupSpacing,
                                        .synonymAnalysis = analysis});
    }
  }

  template <bool Capture, bool Strict = false>
  TypedText read(std::span<const TypedText::Unit> units, std::span<const TypedText::Source> source,
                 std::span<const std::string_view> noEditWords, std::span<const std::string_view> optionalBetween,
                 size_t quoted = 0) {
    // Another reading of the whole text by every group, over the same places.
    std::vector<std::string_view> others;
    const size_t primary = texts.size();
    std::span<const TypedText::Phrase> phrase;
    if (std::ranges::any_of(texts, &Group::spacing)) {
      for (const auto& unit : units) {
        others.push_back(Strict && others.size() == quoted ? unit.text : hyphened(unit.text));
      }
      if (!std::ranges::equal(units, others, {}, &TypedText::Unit::text)) {
        for (size_t g = 0; g < primary; g++) {
          if (!texts[g].spacing) continue;
          texts.push_back(texts[g]);
          texts.back().original = (int32_t)g;
        }
      }
    }
    bool points = texts.size() != primary;
    std::optional<Geometry> geometry;
    size_t nextSource = 0;
    if constexpr (Capture) geometry.emplace().groups.resize(texts.size());

    std::vector<TypedText::Result> results(units.size());
    bool barrier = false;
    for (size_t i = 0; i < units.size(); i++) {
      bool pipe = false;
      if constexpr (Capture) {
        while (nextSource < source.size() && source[nextSource].unit < 0) {
          if (synonyms) {
            if (source[nextSource].breakBefore || source[nextSource].pipe) ++synonymRun;
            skipSynonymValue();
          }
          silent(source[nextSource++], *geometry, primary);
        }
        assert(nextSource < source.size() && source[nextSource].unit == (int32_t)i);
        pipe = source[nextSource].pipe;
        if (synonyms && (source[nextSource].breakBefore || pipe)) ++synonymRun;
        beginSource(source[nextSource], *geometry, primary);
      }
      const auto& unit = units[i];
      bool strict = Strict && i == quoted;
      bool apart;
      if (strict) {
        apart = !analyzeStrict(unit, primary, phrase);
        if (!apart) results[i] = add<Capture, true>(unit.text, barrier, unit.caret, Capture ? &*geometry : nullptr);
      } else {
        apart = !std::ranges::all_of(texts, [&](Group& group) {
          return analyze(group, group.original >= 0 ? others[i] : unit.text, unit.caret);
        });
        if (!apart) results[i] = add<Capture>(unit.text, barrier, unit.caret, Capture ? &*geometry : nullptr);
      }
      if (apart) results[i] = {.apart = true};
      if constexpr (Capture) {
        ++nextSource;
        endSource(*geometry, primary, apart || pipe);
      }
      if (synonyms) {
        if (!apart && !strict) {
          recordSynonymWords(primary, Capture ? &*geometry : nullptr);
          if (results[i].places == 0) skipSynonymValue();
        }
        // With the original operands, syntax breaks are recorded in Source.
        // Unit::barrier also includes silent operands omitted from the places.
        if (apart || strict || (!Capture && unit.barrier) || pipe) ++synonymRun;
      }
      if (units[i].needed) {
        for (int32_t p = 0; p < results[i].places; p++) places[(size_t)(results[i].first + p)].needed = true;
      }
      // What has no place leaves its barrier to the next one that has.
      if (results[i].places > 0) barrier = false;
      barrier = barrier || apart || units[i].barrier;
    }
    for (Group& group : texts) joinLetters(group, geometry ? &*geometry : nullptr);
    // Over the same places, c.e and b are one join, and the letters c, e and b another.
    auto what = [](const Word& word) { return std::tuple(word.group, word.first, word.places, word.kind, word.joinsLetters()); };
    const TypedLayout* layout = nullptr;
    if constexpr (Capture) {
      while (nextSource < source.size()) silent(source[nextSource++], *geometry, primary);
      assert(words.size() == geometry->words.size());
      if (points) {
        std::vector<size_t> order(words.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::ranges::stable_sort(order, {}, [&](size_t i) { return what(words[i]); });
        std::vector<Word> sorted;
        std::vector<TypedLayout::Word> recorded;
        for (size_t i : order) {
          if (!sorted.empty() && what(sorted.back()) == what(words[i])) continue;
          sorted.push_back(words[i]);
          recorded.push_back(geometry->words[i]);
        }
        words = std::move(sorted);
        geometry->words = std::move(recorded);
      }
      auto* out = api::build::allocMessage<TypedLayout>(arena);
      *out = {keep(geometry->runs), keep(geometry->words)};
      layout = out;
    } else if (points) {
      // What both readings have is as it was typed, which was added first.
      std::ranges::stable_sort(words, {}, what);
      words.erase(std::ranges::unique(words, {}, what).begin(), words.end());
    }
    auto originals = std::span(texts).first(primary);
    if (!protection.empty() || !noEditWords.empty()) {
      for (const auto& group : originals) {
        auto forms = protection.empty() ? analyzedProtection(*group.chain, group.longTerms, noEditWords)
                                        : protection[(size_t)group.id];
        if (forms.empty()) continue;
        for (auto& word : words) {
          if (word.group == group.id && word.kind == Kind::TYPED) {
            word.noEdit |= std::ranges::binary_search(forms, word.form);
          }
        }
      }
    }
    if (places.size() > 2 && !optionalBetween.empty()) markBetween(originals, units, results, optionalBetween);
    auto matches = synonyms ? matchSynonyms(originals) : std::span<const SynonymMatch>{};
    return {{.places = keep(places), .fields = keep(fields), .words = keep(words),
             .groupCorrections = keep(groupCorrections), .synonyms = synonyms ? targetsFor(matches, originals) : nullptr},
             keep(results), layout, phrase, matches};
  }

private:
  void skipSynonymValue() {
    // A unit omitted from the text places still separates exact value words.
    for (Group& group : values) {
      if (group.synonymAnalysis) ++group.position;
    }
  }

  // The word at the caret is a source if it is one as it stands, never as a beginning.
  void recordSynonymWords(size_t primary, const Geometry* geometry) {
    for (size_t g = 0; g < primary; ++g) {
      const Group& group = texts[g];
      if (!group.synonymAnalysis) continue;
      auto& out = synonymWords[(size_t)group.id];
      int32_t holes = geometry ? geometry->groups[g].holes : 0;
      for (const Token& token : group.tokens) {
        out.push_back({token.form, token.position + holes, token.first, token.first + token.places, synonymRun});
      }
    }
  }

  // Sources are read as plain units. A gap from a dropped word is part of the
  // trie path. An overlapping or rejected token makes the side unusable.
  static std::vector<Synonyms::Term> readSynonymSource(const Group& group, bool text, std::string_view source) {
    std::vector<Synonyms::Term> terms;
    int32_t position = 0;
    Cursor cursor(source);
    cursor.skipWs();
    while (!cursor.atEnd()) {
      size_t first = cursor.position();
      while (!cursor.atEnd() && !cursor.wsLen()) cursor.advance();
      auto unit = cursor.slice(first, cursor.position());
      if (text) {
        group.chain->setValue(unit);
        if (!readLinear(*group.chain, group.longTerms, position,
                        [&](std::string_view form, bool, int32_t, int32_t, int32_t at) {
          terms.push_back({std::string(form), at});
        })) return {};
      } else {
        std::string value(unit);
        PackedTerm::TermBuffer scratch;
        auto form = valueForm(group.chain, group.longTerms, value, scratch);
        if (!form || form->empty()) return {};
        terms.push_back({std::string(*form), ++position});
      }
      cursor.skipWs();
    }
    if (std::ranges::any_of(terms, [](const auto& term) { return term.form.empty(); })) return {};
    return terms;
  }

  std::span<const SynonymMatch> matchSynonyms(std::span<const Group> originals) {
    std::vector<SynonymMatch> matches;
    auto match = [&](const Group& group, bool text) {
      auto& words = synonymWords[(size_t)group.id];
      if (words.empty()) return;
      synonyms->match(group.synonymAnalysis->source, [&](auto side) { return readSynonymSource(group, text, side); },
                      group.id, words, matches);
    };
    for (const Group& group : originals) match(group, true);
    for (const Group& group : values) match(group, false);
    return keep(matches);
  }

  const TypedSynonyms* targetsFor(std::span<const SynonymMatch> matches, std::span<const Group> originals) {
    struct Target {
      std::span<const std::string_view> terms;
      std::span<const int32_t> positions;

      auto operator<=>(const Target& other) const {
        auto words = std::lexicographical_compare_three_way(terms.begin(), terms.end(),
                                                           other.terms.begin(), other.terms.end());
        if (words != 0) return words;
        return std::lexicographical_compare_three_way(positions.begin(), positions.end(),
                                                      other.positions.begin(), other.positions.end());
      }
    };
    std::map<std::pair<int32_t, std::string_view>, Target> readings;
    std::vector<const Group*> groups(synonymWords.size());
    for (const Group& group : originals) groups[(size_t)group.id] = &group;
    for (const Group& group : values) groups[(size_t)group.id] = &group;
    auto read = [&](int32_t id, const SynonymSet& set, const std::string& raw) {
      auto [at, added] = readings.try_emplace({id, raw});
      if (!added) return at->second;
      const auto& analysis = *groups[(size_t)id]->synonymAnalysis;
      auto analyzed = set.target(analysis.target, raw, [&](std::string_view value) -> std::vector<Synonyms::Term> {
        auto* chain = analysis.targetChain;
        auto policy = analysis.target.longTerms;
        std::vector<Synonyms::Term> terms;
        if (analysis.target.text) {
          int32_t position = 0, first = 0;
          chain->setValue(value);
          if (!readLinear(*chain, policy, position, [&](std::string_view form, bool, int32_t, int32_t, int32_t p) {
                if (terms.empty()) first = p;
                terms.push_back({std::string(form), p - first});
              }) || std::ranges::any_of(terms, [](const auto& term) { return term.form.empty(); })) return {};
        } else {
          std::string term(value);
          PackedTerm::TermBuffer scratch;
          if (auto form = valueForm(chain, policy, term, scratch); form && !form->empty()) {
            terms.push_back({std::string(*form), 0});
          }
        }
        return terms;
      });
      std::vector<std::string_view> terms;
      std::vector<int32_t> positions;
      for (const auto& term : analyzed) {
        terms.push_back(keep(term.form));
        positions.push_back(term.position);
      }
      if (!positions.empty() && positions.back() == (int32_t)positions.size() - 1) positions.clear();
      return at->second = {keep(terms), keep(positions)};
    };

    std::vector<TypedSynonym> targets;
    int32_t group = -1;
    size_t next = 0;
    auto sameInterval = [](const SynonymMatch& a, const SynonymMatch& b) {
      return a.group == b.group && a.first == b.first && a.end == b.end;
    };
    auto sameEntry = [](const SynonymMatch& a, const SynonymMatch& b) {
      return a.part == b.part && a.entry == b.entry;
    };
    for (auto interval : matches | std::views::chunk_by(sameInterval)) {
      const auto& match = interval.front();
      const auto& input = synonymWords[(size_t)match.group];
      if (group != match.group) {
        group = match.group;
        next = 0;
      }
      next = (size_t)screaming::gallopLowerBound((int64_t)next, (int64_t)input.size(), match.first,
          [&](int64_t i) { return input[(size_t)i].first; });
      auto word = input.begin() + (ptrdiff_t)next;
      std::vector<std::string_view> source;
      std::vector<int32_t> sourcePositions;
      int32_t sourceFirst = word->position;
      for (; word != input.end() && word->first < match.end; ++word) {
        source.push_back(word->form);
        sourcePositions.push_back(word->position - sourceFirst);
      }
      if (sourcePositions.back() == (int32_t)sourcePositions.size() - 1) sourcePositions.clear();
      auto from = keep(source);
      struct Choice {
        double weight = 0.0;
        std::vector<std::string_view> labels;
      };
      std::map<Target, Choice> choices;
      for (auto sides : interval | std::views::chunk_by(sameEntry)) {
        const auto& first = sides.front();
        const auto& part = synonyms->getParts()[first.part];
        const auto& entry = part.set->getEntries()[first.entry];
        std::string_view label;
        if (explainSynonyms) {
          label = keep(part.name.empty() ? std::format("inline entry {}", part.firstEntry + first.entry + 1)
                                         : std::format("set '{}' entry {}", part.name, first.entry + 1));
        }
        auto add = [&](const std::string& raw) {
          auto target = read(match.group, *part.set, raw);
          if (target.terms.empty() || (target <=> Target{from, sourcePositions}) == 0) return;
          auto& choice = choices[target];
          choice.weight = std::max(choice.weight, entry.weight);
          if (!label.empty() && (choice.labels.empty() || choice.labels.back() != label)) choice.labels.push_back(label);
        };
        if (entry.to.empty()) {
          // Two source sides that read alike can each supply the other side
          // under a different target analysis.
          for (size_t side = 0; side < entry.from.size(); ++side) {
            if (sides.size() > 1 || side != first.side) add(entry.from[side]);
          }
        } else for (const auto& to : entry.to) add(to);
      }
      for (auto& [target, choice] : choices) {
        std::string_view label;
        if (choice.labels.size() == 1) label = choice.labels.front();
        else if (!choice.labels.empty()) {
          std::ranges::sort(choice.labels);
          std::string joined;
          for (auto equal : choice.labels | std::views::chunk_by(std::ranges::equal_to{})) {
            if (!joined.empty()) joined += ", ";
            joined += equal.front();
          }
          label = keep(joined);
        }
        targets.push_back({match.group, match.first, match.end, from, target.terms, target.positions, choice.weight, label});
      }
    }
    std::ranges::stable_sort(targets, {}, [](const TypedSynonym& target) {
      return std::tuple(target.end, target.end - target.first, target.group);
    });
    auto* out = api::build::allocMessage<TypedSynonyms>(arena);
    *out = {synonyms->identity(), synonymFields, keep(targets)};
    return out;
  }

  // Marks the places of listed words that may be missing between their neighbors. Something can
  // only be left out between two words that are not on the list, with nothing that divides them.
  void markBetween(std::span<Group> groups, std::span<const TypedText::Unit> units,
                   std::span<const TypedText::Result> results, std::span<const std::string_view> entries) {
    std::vector<bool> listed(places.size()), literal(places.size());
    for (const Group& group : groups) {
      for (const auto& entry : entries) {
        auto forms = analyzedProtection(*group.chain, group.longTerms, {&entry, 1});
        if (forms.size() != 1) continue;  // the field has no such word, or several for it
        for (const Word& word : words) {
          if (word.group == group.id && word.kind == Kind::TYPED && word.places == 1 && word.form == forms.front()) {
            listed[(size_t)word.first] = true;
          }
        }
      }
    }
    for (size_t u = 0; u < units.size(); u++) {
      if (units[u].literal) std::fill_n(literal.begin() + results[u].first, results[u].places, true);
    }
    for (size_t p = 1; p + 1 < places.size(); p++) {
      places[p].between = listed[p] && !literal[p] && !listed[p - 1] && !listed[p + 1]
          && places[p - 1].next != Link::BARRIER && places[p].next != Link::BARRIER;
    }
  }

  std::span<const std::string_view> analyzedProtection(TokenChain& chain, TermPolicy policy,
                                                        std::span<const std::string_view> entries) {
    const auto& token = chain.getToken();
    std::vector<std::string_view> forms;
    PackedTerm::TermBuffer scratch;
    for (auto entry : entries) {
      chain.setValue(entry);
      chain.reset();
      while (chain.tail->incrementToken()) {
        if (auto term = PackedTerm::fitTerm(policy, token.text, scratch)) forms.push_back(keep(*term));
      }
      chain.end();
    }
    std::ranges::sort(forms);
    forms.erase(std::ranges::unique(forms).begin(), forms.end());
    return keep(forms);
  }

  FieldGroups groupByPolicy(std::span<const ResolvedWeightedField> fields, const FieldGroups& analysis,
                            const FieldTypoOptions& defaults, const Analyzer* named, FieldResolver& resolver) {
    FieldGroups grouped;
    std::vector<FieldTypoPolicy> raw;
    std::vector<std::span<const std::string_view>> analyzed;
    for (size_t f = 0; f < fields.size(); ++f) {
      const auto& field = fields[f];
      bool text = field.type().type() == FieldType::TEXT;
      auto policy = defaults.resolve(field.typos, field.spacing, "field");
      if (policy.corrections.off || !text) policy.noEditWords = {};
      if (policy.corrections.off) {
        policy.corrections.lengths.reset();
        policy.corrections.noEdits = {};
      }
      std::span<const std::string_view> forms;
      if (!policy.noEditWords.empty()) {
        size_t same = 0;
        while (same < f && (analysis.group[same] != analysis.group[f]
                            || !std::ranges::equal(raw[same].noEditWords, policy.noEditWords))) ++same;
        forms = same < f ? analyzed[same]
            : analyzedProtection(resolver.textChain(*field.target, named), field.type().longTerms, policy.noEditWords);
      }
      auto match = std::ranges::find_if(grouped.first, [&](size_t rep) {
        return analysis.group[rep] == analysis.group[f] && raw[rep].corrections == policy.corrections
            && std::ranges::equal(analyzed[rep], forms);
      });
      grouped.group.push_back((int32_t)(match - grouped.first.begin()));
      if (match == grouped.first.end()) {
        grouped.first.push_back(f);
        groupCorrections.push_back(policy.corrections);
        protection.push_back(forms);
      }
      raw.push_back(policy);
      analyzed.push_back(forms);
    }
    // A list override can leave the correction rules identical and change only
    // the protected words (recorded on the analyzed words themselves).
    if (!defaults.defaults.corrections.off && std::ranges::all_of(groupCorrections, [&](const auto& policy) {
          return policy == defaults.defaults.corrections;
        })) groupCorrections.clear();
    return grouped;
  }

  void positionWords(Geometry& layout) {
    for (size_t i = 0; i < texts.size(); i++) {
      const Group& group = texts[i];
      auto& state = layout.groups[i];
      auto& out = state.tokens;
      out.clear();
      if (group.original < 0) {
        for (const Token& token : group.tokens) {
          int32_t position = token.position + state.holes - state.origin - 1;
          out.push_back(state.run < 0 ? TypedLayout::Word{}
                    : TypedLayout::Word{state.run, position, position, TypedLayout::Origin::ORIGINAL});
        }
        continue;
      }
      const auto& original = texts[(size_t)group.original].tokens;
      const auto& positions = layout.groups[(size_t)group.original].tokens;
      // A point reading changes the spelling of a source word, not where that
      // word was typed. Project its pieces back to the original token ranges.
      size_t first = 0;
      for (const Token& piece : group.tokens) {
        TypedLayout::Word span;
        while (first < original.size() && original[first].end <= piece.start) ++first;
        for (size_t w = first; w < original.size() && original[w].start < piece.end; w++) {
          if (positions[w].run < 0) continue;
          if (span.run < 0) span = positions[w];
          span.last = positions[w].last;
          span.origin = TypedLayout::Origin::MARK;
        }
        out.push_back(span);
      }
    }
  }

  void beginSource(const TypedText::Source& source, Geometry& layout, size_t primary) {
    if (source.pipe) {
      for (auto& group : layout.groups) group.run = -1;
      layout.newRun = true;
      return;
    }
    if (!layout.newRun && !source.breakBefore) return;
    layout.newRun = false;
    for (size_t i = 0; i < texts.size(); i++) {
      auto& state = layout.groups[i];
      state.origin = texts[i].position + state.holes;
      if (i >= primary) state.run = layout.groups[(size_t)texts[i].original].run;
      else {
        state.run = (int32_t)layout.runs.size();
        layout.runs.push_back({texts[i].id, (int32_t)places.size(), (int32_t)places.size(), 0});
      }
    }
  }

  void endSource(Geometry& layout, size_t primary, bool broken) {
    layout.newRun |= broken;
    if (broken) return;
    for (size_t i = 0; i < primary; i++) {
      const auto& state = layout.groups[i];
      auto& run = layout.runs[(size_t)state.run];
      run.endPlace = (int32_t)places.size();
      run.end = texts[i].position + state.holes - state.origin;
    }
  }

  void silent(const TypedText::Source& source, Geometry& layout, size_t primary) {
    beginSource(source, layout, primary);
    if (!source.pipe) {
      for (size_t i = 0; i < primary; i++) {
        TokenChain& chain = *texts[i].chain;
        chain.setValue(source.text);
        chain.reset();
        while (chain.tail->incrementToken()) layout.groups[i].holes += chain.getToken().positionIncrement;
        layout.groups[i].holes += chain.end();
      }
    }
    endSource(layout, primary, source.pipe);
  }
};

} // namespace

TypedText readTypedText(std::span<const TypedText::Unit> units, std::span<const ResolvedWeightedField> fields,
                        const Analyzer* named, FieldResolver& resolver, std::pmr::memory_resource& arena,
                        std::span<const TypedText::Source> source, std::span<const std::string_view> noEditWords,
                        bool noEditAtCaret, bool spacing, const FieldTypoOptions* fieldDefaults,
                        std::span<const std::string_view> optionalBetween, std::optional<size_t> quoted,
                        const Synonyms* synonyms) {
  if (synonyms && synonyms->getParts().empty()) synonyms = nullptr;
  Reader reader(fields, named, resolver, arena,
                std::ranges::any_of(units, [](const TypedText::Unit& unit) { return unit.caret != 0; }),
                noEditAtCaret, spacing, fieldDefaults, synonyms);
  if (quoted) {
    return source.empty() ? reader.read<false, true>(units, {}, noEditWords, optionalBetween, *quoted)
                          : reader.read<true, true>(units, source, noEditWords, optionalBetween, *quoted);
  }
  if (!source.empty()) return reader.read<true>(units, source, noEditWords, optionalBetween);
  return reader.read<false>(units, {}, noEditWords, optionalBetween);
}

} // namespace luxir
