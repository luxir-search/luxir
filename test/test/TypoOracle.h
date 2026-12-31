// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "luxir/query/TermQuery.h"
#include "luxir/search/Similarity.h"
#include "uni_algo/conv.h"
#include "uni_algo/prop.h"

namespace luxir::test {

// What typo tolerance has to compute, found by trying everything: the reference
// that the engine's scorer must reproduce to the last score bit. It keeps no
// index, prunes nothing, and counts by reading every document.
//
// The typed words are places. An interpretation covers them with single words
// and with joins, two neighbors written as one word. A word may be spelled in
// several ways: as typed, as two words (a split), with or without a mark,
// corrected, or as a row of single letters; a join only with or without marks. Single
// letters in a row may be one word as well. Some words may also be missing between
// their neighbors, where these stand side by side. A field takes its best
// spelling. A reading says which spellings are allowed and has a factor. If all
// words are required, a document scores the best of
//
//   factor * (sum of the parts + closeness) * popularity
//
// over readings and interpretations. If words may be missing, each part has the
// best reading of its own, and the document scores the best interpretation of
//
//   (sum of factor * part) * popularity
//
// With omissions the documents that have all words are followed by those that lack
// one place, then two. The best mixed text path at the first matching level earns
// closeness over the words left, before the factor for that level is applied.
//
// Tokens and typed words are valid UTF-8 in indexed form, the same in every
// field.
class TypoOracle {
public:
  // Largest factor first. A free spelling belongs to every reading.
  enum class Reading : uint8_t { TYPED, SPACING, CORRECTED };
  static constexpr Reading READINGS[] = {Reading::TYPED, Reading::SPACING, Reading::CORRECTED};

  static constexpr int32_t MAX_CORRECTIONS = 64;
  static constexpr float FURTHER_EDIT = 0.25f;

  struct Token {
    std::string text = {};
    int32_t position = 0;
  };
  using Value = std::vector<Token>;  // positions ascend and may have gaps

  struct Interval {
    int32_t start = 0;
    int32_t end = 0;  // exclusive
  };

  struct Document {
    std::map<std::string, std::vector<Value>> fields = {};
    std::vector<double> popularity = {};
    bool deleted = false;  // included in raw scoring statistics
    int32_t segment = 0;
    std::map<std::string, std::vector<Interval>> intervals = {};
    bool filtered = false;
  };

  // What stands between a typed word and the next one. Nothing joins across a
  // barrier: a sign, a pipe, a group, a field name, a quote.
  enum class Link : uint8_t { SPACE, HYPHEN, BARRIER };

  struct Place {
    std::string word = {};
    int32_t position = 0;
    Link next = Link::SPACE;
    bool needed = false;  // never missing
    bool unfinished = false;
    bool pipe = false;    // operand of an explicit pipe
    bool runBreak = false;  // syntax break after this place
    int32_t leading = 0;    // before the first token of a run
    int32_t trailing = 0;   // after the last token of a run
    bool between = false;   // may be missing between its neighbors
  };

  struct SourceWord {
    int32_t place = 0;
    int32_t places = 1;
    int32_t first = 0;
    int32_t last = 0;
    std::string form = {};  // empty uses the covered places written together
  };

  struct Field {
    std::string name = {};
    float weight = 1.0f;
    float closeness = 1.0f;  // b
    Bm25Params bm25 = {};
    bool value = false;
    bool positions = true;
    bool begun = true;
    float start = 0.25f;
    float whole = 0.25f;
    std::vector<SourceWord> source = {};  // original analysis, empty = one token per place
    bool complete = true;
    bool typos = true;
    float prefixLengthWeight = 0.5f;
    bool synonyms = true;
    std::vector<std::string_view> synonymStops = {};

    auto spellingSettings() const { return std::tuple(value, complete, typos); }
  };

  static std::vector<std::vector<size_t>> spellingGroups(std::span<const Field> fields) {
    std::vector<std::vector<size_t>> groups;
    for (size_t f = 0; f < fields.size(); ++f) {
      auto group = std::ranges::find_if(groups, [&](const auto& members) {
        return fields[members.front()].spellingSettings() == fields[f].spellingSettings();
      });
      if (group == groups.end()) groups.push_back({f});
      else group->push_back(f);
    }
    std::ranges::stable_partition(groups, [&](const auto& members) { return !fields[members.front()].value; });
    return groups;
  }

  struct Popularity {
    double strength = 2.0;
    double reference = 1.0;
  };

  enum class Paths { TEXT_WINNERS, EXHAUSTIVE };

  struct Factors {
    std::array<float, 3> readings{1.0f, 0.5f, 0.2f};
    std::array<float, 3> lacking{1.0f, 0.1f, 0.01f};  // by places that the document lacks
    float wholeWord = 1.1f;
    float synonyms = 1.0f;
  };

  struct SynonymEntry {
    std::vector<std::string> from;
    std::vector<std::string> to = {};
    double weight = 1.0;
  };

  struct Query {
    std::vector<Place> places = {};
    std::vector<Field> fields = {};
    std::vector<std::string> excluded = {};
    float tie = 0.0f;
    float closeness = 0.0f;   // w, 0 is off
    int32_t minMatch = 0;     // places a document must cover, 0 for all
    int32_t omissions = 0;    // places it may lack, behind those that have all
    // Letters from which one and two edits are allowed. Unset: 5 and 9, and 4
    // and 7 for a correction Rules::common times as frequent as the typed word.
    std::optional<std::pair<int32_t, int32_t>> lengths = {};
    Reading loosest = Reading::CORRECTED;
    bool replaceMissing = true;  // a word that is nowhere, at no cost in every reading
    bool foundNone = false;      // the list was empty before letters of words that exist could change
    std::optional<Popularity> popularity = {};
    float boost = 1.0f;
    Factors factors = {};
    bool missingCloseness = true;
    std::vector<SynonymEntry> synonyms = {};
  };

  // Choices that may still change.
  struct Rules {
    // How many times as frequent a correction of a short word has to be.
    int64_t common = 10;
    // Do not split a word above this document count.
    int64_t splitCount = 1000;
    int64_t splitShare = 800;
    int64_t commonSplitShare = 20;
    int64_t commonSplitRatio = 1000;
    int64_t commonSplitLetters = 3;
    // The same for a word and the beginning of the next one.
    int64_t begunSplitCount = 10;
    int64_t begunSplitShare = 20000;
    // A word in more documents of a field is an everyday one.
    int64_t everydayCount = 10000;
    int64_t everydayShare = 20;
  };

  enum class Kind : uint8_t { TYPED, SPLIT, MARK, CORRECTION, NEIGHBORS, SYNONYM };

  // One way to write a unit.
  struct Spelling {
    Kind kind = Kind::TYPED;
    std::string word = {};    // the first half of a split
    std::string second = {};  // the second half of a split
    bool beginning = false;   // the word, or the second half, may go on
    bool once = false;        // scored at tf 1 however often it occurs
    bool join = false;
    bool atCaret = false;
    int32_t edits = 0;
    float discount = 1.0f;
    Reading from = Reading::TYPED;      // the first reading that allows it
    int64_t count = 0;                  // for decisions
    int64_t rawCount = 0;               // for ordering corrections
    std::vector<int64_t> docFreq = {};  // per searched field, for the score
    std::vector<Similarity::BM25Scorer> scorers = {};
    // A split into single letters, and the words of which it has to touch one, if any.
    std::vector<std::string> letters = {};
    std::vector<int32_t> positions = {};  // relative to the first word of a synonym phrase
    std::set<std::string> neighbors = {};
    std::vector<bool> nowhere = {};  // by field, whether no document has them beside one of those
    bool neighborFirst = false;
    // Of a word that is missing: what stands before and behind the place, and the letters with
    // which what stands behind may begin as well, if any.
    std::set<std::string> before = {}, behind = {};
    std::string begun = {};
    size_t bestField = 0;               // a split's best field, before choosing in each group
  };

  // A typed word, or neighbors written as one word.
  struct Unit {
    int32_t place = 0;
    int32_t places = 1;
    std::string word = {};
    bool unfinished = false;
    int64_t count = 0;
    int64_t candidates = 0;  // corrections before the cut
    std::vector<Spelling> spellings = {};

    const Spelling* find(Kind kind, std::string_view word) const {
      for (const Spelling& s : spellings) {
        if (s.kind == kind && s.word == word) return &s;
      }
      return nullptr;
    }
  };

  // One unit of an interpretation, as a document matches it.
  struct Part {
    const Unit* unit = nullptr;
    Reading reading = Reading::TYPED;  // the same for all parts if all words are required
    std::vector<const Spelling*> spellings = {};  // the best one per searched field, or null
    float score = 0.0f;   // times the factor if words may be missing
    int32_t changes = 0;  // edits, moved spaces and marks of the best field's spelling
    size_t field = 0;     // the best field
    bool onlyNeighbors = true;  // in no field is there any other spelling
  };

  struct Match {
    int32_t doc = 0;
    float score = 0.0f;
    std::vector<Part> parts = {};
    float text = 0.0f;
    float bonus = 0.0f;
    // With omissions:
    int32_t lacks = 0;     // places
    bool guarded = false;  // has all of them in a reading that corrects nothing
    std::array<uint8_t, 3> completePaths = {};  // per reading, saturated at two
  };

  // What a document lacks of the words and has changed: words that omissions leave out,
  // letters, and splits, joins and marks.
  struct Count {
    int32_t missing = 0;
    int32_t typos = 0;
    int32_t spacing = 0;

    auto operator<=>(const Count&) const = default;
  };

private:
  std::vector<Document> documents;
  Query query;
  Rules rules;
  std::vector<std::vector<size_t>> groups;
  int64_t liveDocuments = 0;
  std::vector<std::map<std::string, int64_t, std::less<>>> docFreq;
  std::vector<std::map<std::string, int64_t, std::less<>>> liveFreq;
  std::vector<Similarity::FieldStats> stats;  // per searched field
  std::set<std::string> dictionary;           // the words of the searched fields
  std::vector<Unit> singles;                  // by place
  std::vector<std::optional<Unit>> joins;     // by first place
  std::vector<std::vector<Unit>> wider;       // letters or original analysis covering more than two places
  std::vector<std::vector<Unit>> synonyms;
  std::set<std::pair<int32_t, int32_t>> protectedSources;

  // Rounds a product on its own, so that no compiler fuses it with a sum.
  static float times(float a, float b) {
    volatile float product = a * b;
    return product;
  }

  static std::u32string codePoints(std::string_view s) { return una::utf8to32u(s); }
  static std::string utf8(std::u32string_view s) { return una::utf32to8(s); }

  static bool combining(char32_t c) {
    una::codepoint::prop p(c);
    return p.General_Category_Mn() || p.General_Category_Mc() || p.General_Category_Me();
  }

  // Optimal string alignment against every prefix of b, including b itself.
  static std::vector<int32_t> prefixDistances(std::u32string_view a, std::u32string_view b) {
    std::vector<std::vector<int32_t>> d(a.size() + 1, std::vector<int32_t>(b.size() + 1));
    for (size_t i = 0; i <= a.size(); i++) {
      for (size_t j = 0; j <= b.size(); j++) {
        if (i == 0 || j == 0) {
          d[i][j] = (int32_t)(i + j);
          continue;
        }
        d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1,
                            d[i - 1][j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
        if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
          d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
        }
      }
    }
    return std::move(d.back());
  }

public:
  // Insertions, deletions, replacements and swaps of two neighbors, no part
  // edited twice (optimal string alignment), over code points.
  static int32_t distance(std::u32string_view a, std::u32string_view b) {
    return prefixDistances(a, b).back();
  }

  static int32_t distance(std::string_view a, std::string_view b) {
    return distance(codePoints(a), codePoints(b));
  }

  // From a beginning to the closest beginning of the word. Dropping just the last
  // typed letter counts as two edits.
  static int32_t beginningDistance(std::string_view beginning, std::string_view word) {
    std::u32string a = codePoints(beginning);
    std::u32string b = codePoints(word);
    auto edits = prefixDistances(a, b);
    if (!a.empty() && std::u32string_view(b).starts_with(std::u32string_view(a).substr(0, a.size() - 1))) {
      edits[a.size() - 1] = 2;
    }
    return std::ranges::min(edits);
  }

private:
  static bool matches(bool beginning, std::string_view wanted, std::string_view token) {
    return beginning ? token.starts_with(wanted) : token == wanted;
  }

  // Where a spelling stands in a value. A split stands where its second half
  // follows its first. Whole says that no letters follow the typed ones.
  struct Span {
    int32_t first = 0;
    int32_t last = 0;
    bool whole = false;
  };
  static bool has(const Value& value, int32_t position, std::string_view word) {
    return std::ranges::any_of(value, [&](const Token& t) { return t.position == position && t.text == word; });
  }
  static bool touches(const Value& value, const Span& row, const Spelling& s) {
    int32_t beside = s.neighborFirst ? row.first - 1 : row.last + 1;
    return s.neighbors.empty() || std::ranges::any_of(s.neighbors, [&](const auto& word) { return has(value, beside, word); });
  }
  static std::vector<Span> findIn(const Value& value, const Spelling& s, bool complete) {
    std::vector<Span> found;
    bool beginning = s.beginning && complete;
    for (const Token& a : value) {
      if (s.kind == Kind::NEIGHBORS) {
        if (s.before.contains(a.text) && std::ranges::any_of(value, [&](const Token& b) {
              return b.position == a.position + 1
                  && (s.behind.contains(b.text) || (!s.begun.empty() && complete && b.text.starts_with(s.begun)));
            })) found.push_back({a.position, a.position + 1, true});
        continue;
      }
      if (!s.letters.empty()) {
        if (a.text != s.letters.front()) continue;
        auto position = [&](size_t i) { return a.position + (s.positions.empty() ? (int32_t)i : s.positions[i]); };
        bool matches = true;
        for (size_t i = 1; i < s.letters.size(); ++i) matches &= has(value, position(i), s.letters[i]);
        if (matches) found.push_back({a.position, position(s.letters.size() - 1), true});
        continue;
      }
      if (s.kind != Kind::SPLIT) {
        if (matches(beginning, s.word, a.text)) found.push_back({a.position, a.position, a.text == s.word});
        continue;
      }
      if (a.text != s.word) continue;
      bool any = false;
      bool whole = false;
      for (const Token& b : value) {
        if (b.position != a.position + 1 || !matches(beginning, s.second, b.text)) continue;
        any = true;
        whole |= b.text == s.second;
      }
      if (any) found.push_back({a.position, a.position + 1, whole});
    }
    return found;
  }

  static const std::vector<Value>& valuesOf(const Document& doc, const Field& field) {
    static const std::vector<Value> none;
    auto it = doc.fields.find(field.name);
    return it == doc.fields.end() ? none : it->second;
  }

  static bool isIn(const Document& doc, const Field& field, const Spelling& s) {
    for (const Value& value : valuesOf(doc, field)) {
      if (!findIn(value, s, field.complete).empty()) return true;
    }
    return false;
  }

  // Initials are in a document whose text has them beside their neighbor. Then all that
  // stand there count as places.
  static bool besideNeighbor(const Document& doc, const Field& field, const Spelling& s) {
    return s.neighbors.empty() || std::ranges::any_of(valuesOf(doc, field), [&](const Value& value) {
      return std::ranges::any_of(findIn(value, s, field.complete), [&](const Span& row) { return touches(value, row, s); });
    });
  }

  static int64_t frequency(const auto& counts, std::string_view word) {
    auto at = counts.find(word);
    return at == counts.end() ? 0 : at->second;
  }

  // The document frequencies of a spelling, and its count for decisions: the
  // largest of them.
  void countDocuments(Spelling& s, bool textOnly = false, std::span<const size_t> group = {}) const {
    for (size_t f = 0; f < query.fields.size(); f++) {
      const auto& field = query.fields[f];
      bool pair = s.kind == Kind::SPLIT;
      bool beginning = field.complete && s.beginning;
      if ((!group.empty() && !std::ranges::contains(group, f))
          || (field.value && (textOnly || s.kind != Kind::TYPED || s.join))
          || (pair && !field.positions)
          || (!field.complete && ((s.beginning && pair) || (s.kind == Kind::CORRECTION && s.once)))) {
        s.docFreq.push_back(0);
        continue;
      }
      int64_t live = pair || beginning ? std::ranges::count_if(documents, [&](const Document& doc) {
        return !doc.deleted && isIn(doc, field, s);
      }) : frequency(liveFreq[f], s.word);
      s.count = std::max(s.count, live);
      int64_t raw = frequency(docFreq[f], s.word);
      s.rawCount = std::max(s.rawCount, raw);
      s.docFreq.push_back(pair ? live : beginning ? beginningFrequency(field, s.word) : raw);
    }
  }

  int64_t beginningFrequency(const Field& field, std::string_view prefix) const {
    std::map<std::string_view, int64_t> frequencies;
    int64_t docs = 0;
    bool disjoint = field.value;
    for (const Document& doc : documents) {
      const auto& values = valuesOf(doc, field);
      if (values.empty()) continue;
      docs++;
      std::set<std::string_view> terms;
      for (const Value& value : values) {
        for (const Token& token : value) terms.insert(token.text);
      }
      disjoint &= terms.size() == 1;
      for (auto term : terms) {
        if (term.starts_with(prefix)) frequencies[term]++;
      }
    }
    if (frequencies.empty()) return 0;
    int64_t sum = 0, largest = (docs - 1) / 50 + 1;
    for (const auto& [term, frequency] : frequencies) {
      sum += frequency;
      largest = std::max(largest, frequency);
    }
    if (disjoint) return sum;
    largest = std::min(sum, largest);
    volatile double adjustment = (double)(docs - largest) * std::expm1(-(double)(sum - largest) / (double)docs);
    return (int64_t)std::round((double)largest - adjustment);
  }

  // Edits allowed for a word of this many letters.
  static int32_t editsFrom(int32_t letters, std::pair<int32_t, int32_t> lengths) {
    return letters >= lengths.second ? 2 : letters >= lengths.first ? 1 : 0;
  }

  double expectedPair(const Spelling& split, const Field& field) const {
    struct Counts {
      double words = 0, docsWithField = 0;
      double docs[2] = {}, occurrences[2] = {};  // of the halves
    };
    Counts all;
    int64_t live = 0;
    for (const Document& doc : documents) {
      live += !doc.deleted;
      int64_t inDoc[2] = {};
      for (const Value& value : valuesOf(doc, field)) {
        all.words += (double)value.size();
        for (const Token& token : value) {
          inDoc[0] += token.text == split.word;
          inDoc[1] += matches(split.beginning, split.second, token.text);
        }
      }
      all.docsWithField += !valuesOf(doc, field).empty();
      for (int half : {0, 1}) {
        all.docs[half] += inDoc[half] > 0;
        all.occurrences[half] += (double)inDoc[half];
      }
    }
    if (split.beginning) all.occurrences[1] = all.docs[1];
    double rarer = std::min(all.docs[0], all.docs[1]);
    if (rarer == 0) return 0;
    double pairs = all.occurrences[0] * all.occurrences[1] / all.words * ((all.words - all.docsWithField) / all.words);
    return rarer * -std::expm1(-pairs / rarer) * ((double)live / (double)documents.size());
  }

  // Takes a split from the fields in which chance predicts it would occur much more often.
  void mustBeProvable(Spelling& split) const {
    for (size_t f = 0; f < query.fields.size(); f++) {
      if (split.docFreq[f] == 0) continue;
      if (std::sqrt((double)split.docFreq[f] + 1) + 3 < std::sqrt(expectedPair(split, query.fields[f]))) {
        split.docFreq[f] = 0;
      }
    }
    split.count = std::ranges::max(split.docFreq);
  }

  // Each group takes its most frequent supported pair, with counts shared
  // over all fields that offer the pair. The leftmost of equal pairs wins.
  void addSplit(Unit& unit, Reading from, int64_t present, bool begun = false) const {
    if (present > (begun ? std::max(rules.begunSplitCount, liveDocuments / rules.begunSplitShare)
                         : std::max(rules.splitCount, liveDocuments / rules.splitShare))) return;
    std::u32string word = codePoints(unit.word);
    std::vector<Spelling> pairs;
    auto divide = [&](const std::u32string& first, const std::u32string& second) {
      if (begun && second.size() < 2) return;
      Reading splitReading = isMark(U',', first, second) ? Reading::SPACING : from;
      if (splitReading > query.loosest) return;
      Spelling s{.kind = Kind::SPLIT, .word = utf8(first), .second = utf8(second),
                 .beginning = begun, .once = begun, .from = splitReading};
      if (!dictionary.contains(s.word)) return;
      auto secondTerm = dictionary.lower_bound(s.second);
      if (secondTerm == dictionary.end() || !matches(begun, s.second, *secondTerm)) return;
      Spelling left{.word = s.word};
      countDocuments(left, true);
      if (left.count == 0) return;
      if (!begun) {
        Spelling right{.word = s.second};
        countDocuments(right, true);
        if (right.count == 0) return;
      }
      countDocuments(s);
      if (present > 0) mustBeProvable(s);
      if (s.count < std::max<int64_t>(present, 1)) return;
      s.bestField = (size_t)(std::ranges::max_element(s.docFreq) - s.docFreq.begin());
      pairs.push_back(std::move(s));
    };
    for (size_t i = 1; i < word.size(); i++) {
      if (combining(word[i])) continue;
      std::u32string before = word.substr(0, i), after = word.substr(i + 1);
      divide(before, word.substr(i));
      // A mark that is typed may be left out.
      if (!after.empty() && isMark(word[i], before, after)) divide(before, after);
    }
    std::vector<const Spelling*> best(query.fields.size());
    for (const auto& group : groups) {
      const Spelling* chosen = nullptr;
      for (const auto& pair : pairs) {
        if ((!chosen || pair.count > chosen->count)
            && std::ranges::any_of(group, [&](size_t f) { return pair.docFreq[f] > 0; })) chosen = &pair;
      }
      for (size_t f : group) best[f] = chosen;
    }
    for (auto& pair : pairs) {
      if (!std::ranges::contains(best, &pair)) continue;
      if (!begun && present > 0 && pair.count / present < rules.commonSplitRatio) {
        int64_t frequent = std::max(rules.splitCount, liveDocuments / rules.commonSplitShare);
        const bool few = (int64_t)std::max(codePoints(pair.word).size(), codePoints(pair.second).size()) < rules.commonSplitLetters;
        bool common = false;
        for (size_t f = 0; f < query.fields.size(); ++f) {
          if (query.fields[f].value
              || std::min(frequency(liveFreq[f], pair.word), frequency(liveFreq[f], pair.second)) <= frequent) continue;
          common = true;
          pair.docFreq[f] = 0;
        }
        if (common && few) continue;
        pair.bestField = (size_t)(std::ranges::max_element(pair.docFreq) - pair.docFreq.begin());
        pair.count = pair.docFreq[pair.bestField];
      }
      for (size_t f = 0; f < best.size(); ++f) if (best[f] != &pair) pair.docFreq[f] = 0;
      if (std::ranges::max(pair.docFreq) > 0) unit.spellings.push_back(std::move(pair));
    }
  }

  static constexpr std::u32string_view MARKS = U"-'.\u2010\u2011\u2019";
  static constexpr std::u32string_view DIGITS = U"0123456789";

  static bool thousands(std::u32string_view word) {
    if (!word.contains(U',')) return false;
    size_t group = 0;
    for (auto digits : word | std::views::split(U',')) {
      if (!std::ranges::all_of(digits, [](char32_t c) { return DIGITS.contains(c); })) return false;
      if (group++ == 0 ? digits.empty() || digits.size() > 3 : digits.size() != 3) return false;
    }
    return true;
  }

  static std::u32string thousandsForm(std::u32string_view word) {
    if (word.size() < 4 || !std::ranges::all_of(word, [](char32_t c) { return DIGITS.contains(c); })) return {};
    std::u32string form;
    for (size_t i = 0; i < word.size(); i++) {
      if (i && (word.size() - i) % 3 == 0) form += U',';
      form += word[i];
    }
    return form;
  }

  // A decimal point stays in a number. A comma can separate thousands.
  static bool isMark(char32_t c, std::u32string_view before, std::u32string_view after) {
    if (c == U',') {
      if (before.empty() || after.empty() || !DIGITS.contains(before.back()) || !DIGITS.contains(after.front())) return false;
      size_t left = before.find_last_not_of(U"0123456789,");
      size_t right = after.find_first_not_of(U"0123456789,");
      return thousands(std::u32string(before.substr(left + 1)) + U',' + std::u32string(after.substr(0, right)));
    }
    if (c == U'.' && !before.empty() && !after.empty() && DIGITS.contains(before.back()) && DIGITS.contains(after[0])) {
      return false;
    }
    return MARKS.contains(c);
  }

  static bool hasCase(char32_t c) {
    una::codepoint::prop p(c);
    return p.General_Category_Ll() || p.General_Category_Lu();
  }

  static std::string withPoints(std::u32string_view letters) {
    std::u32string form(1, letters.front());
    for (char32_t c : letters.substr(1)) form += {U'.', c};
    return utf8(form);
  }

  // Only letters, and not a word of very many documents.
  bool mayBeInitials(const Unit& unit) const {
    return std::ranges::all_of(codePoints(unit.word), hasCase)
        && unit.count <= 10 * std::max(rules.splitCount, liveDocuments / rules.splitShare);
  }

  // The word with one mark inside it, without its own, and with points between all letters.
  std::set<std::string> markedForms(const Unit& unit) const {
    std::u32string word = codePoints(unit.word);
    std::set<std::string> forms;
    std::u32string bare;
    for (size_t i = 0; i < word.size(); i++) {
      std::u32string before = word.substr(0, i);
      if (!isMark(word[i], before, word.substr(i + 1))) bare += word[i];
      if (i == 0 || combining(word[i])) continue;
      for (char32_t mark : MARKS) {
        if (isMark(mark, before, word.substr(i))) forms.insert(utf8(before + mark + word.substr(i)));
      }
    }
    if (!bare.empty() && bare != word) forms.insert(utf8(bare));
    if (auto grouped = thousandsForm(word); !grouped.empty()) forms.insert(utf8(grouped));
    if (word.size() > 2 && mayBeInitials(unit)) forms.insert(withPoints(word));
    return forms;
  }

  // The two words of a join with a mark between them.
  std::set<std::string> markedJoins(const Unit& unit) const {
    if (unit.places > 2) return {withPoints(codePoints(unit.word))};
    std::set<std::string> forms;
    std::u32string first = codePoints(query.places[(size_t)unit.place].word);
    std::u32string second = codePoints(query.places[(size_t)unit.place + 1].word);
    for (char32_t mark : MARKS) {
      if (isMark(mark, first, second)) forms.insert(utf8(first + mark + second));
    }
    if (second.size() % 3 == 0) {
      if (auto grouped = thousandsForm(first + second); !grouped.empty()) forms.insert(utf8(grouped));
    }
    return forms;
  }

  void addMarks(Unit& unit, const std::set<std::string>& forms, Reading from) const {
    bool fromThousands = thousands(codePoints(unit.word));
    for (const std::string& form : forms) {
      Reading marked = fromThousands || thousands(codePoints(form)) ? std::max(from, Reading::SPACING) : from;
      if (marked > query.loosest) continue;
      Spelling s{.kind = Kind::MARK, .word = form, .from = marked};
      countDocuments(s);
      if (s.count == 0) continue;
      // Fields that are analyzed apart each need a document that is not deleted.
      for (const auto& group : groups) {
        if (std::ranges::any_of(group, [&](size_t f) { return liveFreq[f].contains(form) && liveFreq[f].at(form) > 0; })) continue;
        for (size_t f : group) s.docFreq[f] = 0;
      }
      // Of a single word whose end is still to come the form is one more way to go on.
      // It must not win for being the rarest of them.
      if (unit.unfinished && query.places.size() == 1) {
        for (size_t f = 0; f < query.fields.size(); f++) {
          if (s.docFreq[f] == 0 || !query.fields[f].complete) continue;
          s.docFreq[f] = std::max(s.docFreq[f], beginningFrequency(query.fields[f], unit.word));
        }
      }
      unit.spellings.push_back(s);
    }
  }

  void addCorrections(Unit& unit, const std::set<std::string>& marks, bool free,
                      std::span<const size_t> group) const {
    const Field& settings = query.fields[group.front()];
    if (settings.value || !settings.typos) return;
    const bool unfinished = unit.unfinished && settings.complete;
    constexpr int32_t NO_REPAIR = 3;
    struct Repair {
      Spelling term;
      int32_t whole, begun;

      int32_t distance() const { return std::min(whole, begun); }
      bool begins() const { return begun < whole; }
    };
    auto allowed = [&](int32_t distance, bool beginning, int64_t count) {
      int32_t letters = (int32_t)codePoints(unit.word).size() - (beginning && !query.lengths);
      auto ordinary = editsFrom(letters, query.lengths.value_or(std::pair(5, 9)));
      auto common = query.lengths ? ordinary : editsFrom(letters, {4, 7});
      return distance > 0 && (distance <= ordinary || (distance <= common && count >= rules.common * unit.count));
    };

    std::vector<Repair> found;
    int32_t nearestBeginning = NO_REPAIR;
    for (const auto& word : dictionary) {
      if (word == unit.word || marks.contains(word) || (unfinished && word.starts_with(unit.word))) continue;
      int32_t whole = distance(unit.word, word);
      int32_t begun = unfinished ? beginningDistance(unit.word, word) : NO_REPAIR;
      if (std::min(whole, begun) >= NO_REPAIR) continue;
      Spelling term{.kind = Kind::CORRECTION, .word = word, .from = free ? Reading::TYPED : Reading::CORRECTED};
      countDocuments(term, true, group);
      if (term.count == 0) continue;
      if (!allowed(whole, false, term.count)) whole = NO_REPAIR;
      if (!allowed(begun, true, term.count)) begun = NO_REPAIR;
      if (begun < whole) nearestBeginning = std::min(nearestBeginning, begun);
      if (std::min(whole, begun) < NO_REPAIR) found.push_back({std::move(term), whole, begun});
    }
    for (auto& r : found) if (r.begun > nearestBeginning) r.begun = NO_REPAIR;
    std::erase_if(found, [=](const Repair& r) { return r.distance() == NO_REPAIR; });
    unit.candidates += (int64_t)found.size();
    std::ranges::sort(found, [](const Repair& a, const Repair& b) {
      return std::tuple(a.distance(), -a.term.rawCount, std::string_view(a.term.word))
          < std::tuple(b.distance(), -b.term.rawCount, std::string_view(b.term.word));
    });
    if (found.size() > MAX_CORRECTIONS) found.resize(MAX_CORRECTIONS);

    for (auto& r : found) {
      r.term.edits = r.distance();
      r.term.once = r.begins();
      unit.spellings.push_back(std::move(r.term));
    }
  }

  // The words exist but not together, so one of them may be wrong. The text around a
  // word tells: a correction that is written next to a typed neighbor far more often than
  // the word is, and than words meet by accident, was meant and costs nothing.
  void freeLikely(Unit& unit) const {
    size_t at = (size_t)unit.place;
    auto besideNeighbors = [&](const std::string& word) {
      std::vector<Spelling> pairs;
      if (at > 0 && query.places[at - 1].next != Link::BARRIER) {
        pairs.push_back({.kind = Kind::SPLIT, .word = query.places[at - 1].word, .second = word});
      }
      if (at + 1 < query.places.size() && query.places[at].next != Link::BARRIER) {
        pairs.push_back({.kind = Kind::SPLIT, .word = word, .second = query.places[at + 1].word});
      }
      for (auto& pair : pairs) countDocuments(pair);
      return pairs;
    };
    int64_t asTyped = 0;
    for (const auto& pair : besideNeighbors(unit.word)) asTyped = std::max(asTyped, pair.count);

    // A spelling is one of a group. What is found out about its word holds in every group.
    auto finishedIn = [&](const Spelling& s, size_t f) {
      return s.kind == Kind::CORRECTION && s.docFreq[f] > 0 && !(unit.unfinished && query.fields[f].complete);
    };
    std::set<std::string> likely;
    for (const auto& s : unit.spellings) {
      if (s.kind != Kind::CORRECTION) continue;
      for (const auto& pair : besideNeighbors(s.word)) {
        for (size_t f = 0; f < query.fields.size(); f++) {
          int64_t docs = pair.docFreq[f];
          if (docs > 0 && finishedIn(s, f) && docs >= 10 * asTyped
              && (double)docs >= 10 * expectedPair(pair, query.fields[f])) likely.insert(s.word);
        }
      }
    }
    for (auto& s : unit.spellings) {
      if (!likely.contains(s.word)) continue;
      for (size_t f = 0; f < query.fields.size(); f++) if (finishedIn(s, f)) s.from = Reading::TYPED;
    }
  }

  // Initials typed together: c s lewis for cs lewis. In a text of several words they are that
  // only where a neighbor touches them, in one of the forms that it can have in the document.
  // A neighbor behind them that is not a whole word yet has too many of those, so then they can
  // be anywhere. They are priced by how rare the row is, and are a correction where only a
  // corrected neighbor stands beside them that costs as one. Alone they must not win for being
  // rare against the word itself, or what it begins.
  std::vector<Spelling> rowsOf(const Unit& unit) const {
    std::vector<Spelling> rows;
    std::u32string word = codePoints(unit.word);
    if (word.size() < 2 || word.size() > 3 || !mayBeInitials(unit) || query.loosest == Reading::TYPED) return rows;
    const int64_t many = 25 * std::max(rules.splitCount, liveDocuments / rules.splitShare);
    const bool alone = query.places.size() == 1;
    size_t at = (size_t)unit.place;
    const Unit* before = at > 0 && query.places[at - 1].next != Link::BARRIER ? &singles[at - 1] : nullptr;
    const Unit* behind = at + 1 < query.places.size() && query.places[at].next != Link::BARRIER ? &singles[at + 1] : nullptr;
    Spelling row{.kind = Kind::SPLIT, .atCaret = unit.unfinished, .from = Reading::SPACING};
    for (char32_t c : word) row.letters.push_back(utf8({&c, 1}));
    row.word = row.letters.front();
    row.second = row.letters.back();
    countDocuments(row, true);
    auto documentsOf = [&](size_t f, const std::string& each) {
      auto found = docFreq[f].find(each);
      return found == docFreq[f].end() ? 0 : found->second;
    };
    auto rarestLetter = [&](size_t f) {
      return std::ranges::min(row.letters | std::views::transform([&](const auto& c) { return documentsOf(f, c); }));
    };
    for (const auto& group : groups) {
      if (word.size() == 2 && std::ranges::any_of(unit.spellings, [&](const Spelling& s) {
            return s.kind == Kind::SPLIT && !s.beginning && s.letters.empty() && s.word == row.word
                && std::ranges::any_of(group, [&](size_t f) { return s.docFreq[f] > 0; });
          })) continue;
      const bool open = alone || (behind && behind->unfinished && query.fields[group.front()].complete);
      auto anywhere = [&](size_t f) { return open && rarestLetter(f) <= many; };
      // Takes the fields in which the row can be found so.
      auto add = [&](Spelling s, auto&& isFound) {
        for (size_t f = 0; f < s.docFreq.size(); f++) {
          if (!std::ranges::contains(group, f) || !isFound(f)) s.docFreq[f] = 0;
          if (s.docFreq[f] == 0 || !alone) continue;
          s.docFreq[f] = std::max(s.docFreq[f], unit.unfinished && query.fields[f].complete
              ? beginningFrequency(query.fields[f], unit.word) : documentsOf(f, unit.word));
        }
        makeScorers(s);
        s.count = std::ranges::max(s.docFreq);
        if (s.count > 0) rows.push_back(std::move(s));
      };
      if (open) add(row, anywhere);
      for (const Unit* neighbor : {before, behind}) {
        if (!neighbor) continue;
        for (bool corrected : {false, true}) {
          Spelling s = row;
          s.neighborFirst = neighbor == before;
          if (corrected) s.from = Reading::CORRECTED;
          std::vector<int64_t> docs(query.fields.size());  // that have any of the forms, added up
          for (const Spelling& form : neighbor->spellings) {
            bool single = form.kind == Kind::TYPED || form.kind == Kind::MARK || (form.kind == Kind::CORRECTION && !form.once);
            if (!single || (form.from == Reading::CORRECTED) != corrected) continue;
            // Another field may offer it, or have the word.
            for (size_t f : group) {
              if (form.docFreq[f] == 0 || documentsOf(f, form.word) == 0) continue;
              docs[f] += documentsOf(f, form.word);
              s.neighbors.insert(form.word);
            }
          }
          // Of all that has to stand there, something must not be in very many documents.
          for (const Field& field : query.fields) {
            s.nowhere.push_back(std::ranges::none_of(documents, [&](const Document& doc) { return besideNeighbor(doc, field, s); }));
          }
          add(s, [&](size_t f) { return !anywhere(f) && docs[f] > 0 && std::min(rarestLetter(f), docs[f]) <= many; });
        }
      }
    }
    return rows;
  }

  // A word that may be missing between its neighbors is met, at a price of 0, where a form of the
  // word before stands directly in front of a form of the word behind. A reading has the forms
  // that it allows. Where only the beginning of the word behind is typed yet, it goes with the
  // word before as typed, and one letter is too little. In no field are both in very many
  // documents, all forms added up.
  std::vector<Spelling> neighborsOf(const Unit& unit) const {
    std::vector<Spelling> found;
    if (!query.places[(size_t)unit.place].between) return found;
    const Unit& before = singles[(size_t)unit.place - 1];
    const Unit& behind = singles[(size_t)unit.place + 1];
    const int64_t many = 80 * std::max(rules.splitCount, liveDocuments / rules.splitShare);
    auto occurs = [&](size_t f, const std::string& word) { return docFreq[f].contains(word); };
    for (const auto& group : groups) {
      const Field& settings = query.fields[group.front()];
      if (settings.value) continue;
      using Docs = std::vector<int64_t>;
      auto formsOf = [&](const Unit& neighbor, Reading reading, Docs& docs) {
        std::set<std::string> forms;
        docs.assign(query.fields.size(), 0);
        for (const Spelling& form : neighbor.spellings) {
          if (form.kind == Kind::SPLIT || (form.kind == Kind::CORRECTION && form.once) || !allowed(form, reading)) continue;
          if (std::ranges::any_of(group, [&](size_t f) { return form.docFreq[f] > 0 && occurs(f, form.word); })) {
            forms.insert(form.word);
            for (size_t f : group) docs[f] += form.docFreq[f] > 0 ? frequency(docFreq[f], form.word) : 0;
          }
        }
        return forms;
      };
      auto add = [&](Spelling s, const Docs& firstDocs, const Docs& secondDocs) {
        for (size_t f = 0; f < query.fields.size(); f++) {
          s.docFreq.push_back(std::ranges::contains(group, f) && query.fields[f].positions && std::min(firstDocs[f], secondDocs[f]) <= many
              && std::ranges::any_of(documents, [&](const Document& doc) { return isIn(doc, query.fields[f], s); }));
        }
        if (std::ranges::max(s.docFreq) > 0) found.push_back(std::move(s));
      };
      std::set<std::string> first, second;
      Docs firstDocs, secondDocs;
      for (Reading reading : READINGS) {
        if (reading > query.loosest) break;
        // One that allows no more forms than the one before says nothing new.
        const size_t known = first.size() + second.size();
        first = formsOf(before, reading, firstDocs);
        second = formsOf(behind, reading, secondDocs);
        if (first.size() + second.size() == known) continue;
        add({.kind = Kind::NEIGHBORS, .from = reading, .before = first, .behind = second}, firstDocs, secondDocs);
      }
      if (behind.unfinished && settings.complete && codePoints(behind.word).size() > 1) {
        for (size_t f = 0; f < query.fields.size(); f++) {
          firstDocs[f] = frequency(docFreq[f], before.word);
          secondDocs[f] = beginningFrequency(query.fields[f], behind.word);
        }
        add({.kind = Kind::NEIGHBORS, .before = {before.word}, .begun = behind.word}, firstDocs, secondDocs);
      }
    }
    return found;
  }

  Unit makeUnit(int32_t place, int32_t places) const {
    bool join = places > 1;
    Unit unit{.place = place, .places = places};
    for (int32_t i = 0; i < places; i++) unit.word += query.places[(size_t)(place + i)].word;
    // Letters typed one by one are a complete word.
    unit.unfinished = places < 3 && query.places[(size_t)(place + places - 1)].unfinished;

    Spelling typed{.word = unit.word, .beginning = unit.unfinished, .once = unit.unfinished, .join = join};
    auto inside = std::span(query.places).subspan((size_t)place, (size_t)places - 1);
    if (!std::ranges::all_of(inside, [](const Place& p) { return p.next == Link::HYPHEN; })) typed.from = Reading::SPACING;
    if (typed.from > query.loosest) return unit;
    countDocuments(typed);
    unit.count = typed.count;
    unit.spellings.push_back(std::move(typed));

    if (join) {
      addMarks(unit, markedJoins(unit), unit.spellings.front().from);
    } else {
      bool free = unit.count == 0 && query.replaceMissing && !protectedSources.contains({place, places});
      auto marks = markedForms(unit);
      addSplit(unit, free ? Reading::TYPED : Reading::SPACING, unit.count);
      if (unit.unfinished && (unit.count == 0 || query.loosest == Reading::CORRECTED)) {
        addSplit(unit, free ? Reading::TYPED : Reading::SPACING, unit.count, true);
      }
      addMarks(unit, marks, free ? Reading::TYPED : Reading::SPACING);
      if (free || query.loosest == Reading::CORRECTED) {
        for (const auto& group : groups) addCorrections(unit, marks, free, group);
      }
    }

    int64_t oneEditCount = 0;
    int32_t baseline = 2;
    const bool free = !join && unit.count == 0 && query.replaceMissing && !protectedSources.contains({place, places});
    Spelling literal{.word = unit.word};
    if (!free && !join) countDocuments(literal, true);
    std::vector<int64_t> correctionFreq = std::move(literal.docFreq);
    correctionFreq.resize(query.fields.size());
    std::vector<int64_t> beginningFreq(query.fields.size());
    auto shared = [=](const Spelling& s) { return s.kind == Kind::CORRECTION && (free || !s.once); };
    for (const Spelling& s : unit.spellings) {
      if (s.kind != Kind::CORRECTION) continue;
      if (shared(s)) baseline = std::min(baseline, s.edits);
      if (s.edits == 1) oneEditCount = std::max(oneEditCount, s.count);
      auto& frequencies = shared(s) ? correctionFreq : beginningFreq;
      for (size_t f = 0; f < correctionFreq.size(); f++) {
        frequencies[f] = std::max(frequencies[f], s.docFreq[f]);
      }
    }
    for (Spelling& s : unit.spellings) {
      if (s.kind != Kind::SPLIT || s.from != Reading::TYPED) continue;
      int64_t n = s.count;
      const double expected = expectedPair(s, query.fields[s.bestField]);
      if (n > oneEditCount) {
        const bool byAccident = std::sqrt((double)n + 1) + 3 < std::sqrt(expected);
        if (!byAccident) baseline = 0;
      } else if ((double)n < 10 * expected) {
        s.from = Reading::SPACING;
        for (size_t f = 0; f < correctionFreq.size(); f++) {
          if (s.docFreq[f] > 0) s.docFreq[f] = std::max(s.docFreq[f], correctionFreq[f]);
        }
      }
    }
    for (Spelling& s : unit.spellings) {
      if (s.kind == Kind::CORRECTION) {
        for (size_t f = 0; f < correctionFreq.size(); ++f) {
          if (s.docFreq[f] == 0) continue;
          if (shared(s)) s.docFreq[f] = correctionFreq[f];
          else {
            auto typed = unit.spellings.front().docFreq[f];
            s.docFreq[f] = typed > 0 ? typed : beginningFreq[f];
          }
        }
        if (shared(s)) for (int32_t e = baseline; e < s.edits; ++e) s.discount *= FURTHER_EDIT;
      }
      s.atCaret = unit.unfinished && (s.kind == Kind::TYPED || !s.once);
      makeScorers(s);
    }
    std::erase_if(unit.spellings, [&](const Spelling& s) {
      return s.kind == Kind::SPLIT && s.from > query.loosest;
    });
    return unit;
  }

  void makeScorers(Spelling& s) const {
    for (size_t f = 0; f < query.fields.size(); f++) {
      const auto& field = query.fields[f];
      Bm25Params params = field.bm25;
      if (field.complete && (s.beginning || (s.kind == Kind::CORRECTION && s.once))) params.b *= field.prefixLengthWeight;
      s.scorers.push_back(Similarity(params)
          .getScorer(1.0f, stats[f], Similarity::TermStats{.docFreq = s.docFreq[f]}, !field.value));
    }
  }

  // Equal sides and rule sources are tried at every token, and containment
  // is tested against all resulting spans. The fixture supplies the stop words.
  static Value synonymWords(std::string_view text, const Field& field, bool target = false) {
    if (field.value && target) return {{std::string(text), 0}};
    Value out;
    int32_t position = 0;
    while (!text.empty()) {
      size_t end = std::min(text.size(), text.find_first_of(field.value ? " " : " -"));
      auto word = text.substr(0, end);
      if (!word.empty() && !std::ranges::contains(field.synonymStops, word)) out.push_back({std::string(word), position});
      if (!word.empty()) ++position;
      text.remove_prefix(std::min(text.size(), end + 1));
    }
    return out;
  }

  void findSynonyms() {
    synonyms.resize(query.places.size());
    for (size_t f = 0; f < query.fields.size(); ++f) {
      const auto& field = query.fields[f];
      if (!field.synonyms) continue;
      auto words = field.source;
      if (words.empty()) {
        for (size_t i = 0; i < query.places.size(); ++i) {
          const auto& place = query.places[i];
          words.push_back({(int32_t)i, 1, place.position, place.position, place.word});
        }
      } else {
        for (auto& word : words) if (word.form.empty()) {
          for (int32_t p = word.place; p < word.place + word.places; ++p) word.form += query.places[(size_t)p].word;
        }
      }
      struct Source {
        size_t start, past, entry, side;
      };
      std::vector<Source> sources;
      for (size_t entry = 0; entry < query.synonyms.size(); ++entry) {
        const auto& from = query.synonyms[entry].from;
        for (size_t side = 0; side < from.size(); ++side) {
          auto pattern = synonymWords(from[side], field);
          if (pattern.empty()) continue;
          for (size_t start = 0; start + pattern.size() <= words.size(); ++start) {
            size_t past = start + pattern.size();
            if (!sameRun(words[start].place, words[past - 1].place + words[past - 1].places - 1)) continue;
            bool matches = true;
            for (size_t i = 0; i < pattern.size(); ++i) {
              matches &= words[start + i].form == pattern[i].text
                  && words[start + i].first - words[start].first == pattern[i].position - pattern.front().position;
            }
            if (matches) sources.push_back({start, past, entry, side});
          }
        }
      }
      for (const auto& source : sources) {
        if (std::ranges::any_of(sources, [&](const Source& other) {
              return other.start <= source.start && source.past <= other.past
                  && (other.start < source.start || source.past < other.past);
            })) continue;
        int32_t first = words[source.start].place;
        int32_t last = words[source.past - 1].place + words[source.past - 1].places;
        auto input = std::span(words).subspan(source.start, source.past - source.start);
        const auto& entry = query.synonyms[source.entry];
        const auto& alternatives = entry.to.empty() ? entry.from : entry.to;
        for (size_t side = 0; side < alternatives.size(); ++side) {
          if (entry.to.empty() && side == source.side) continue;
          auto target = synonymWords(alternatives[side], field, true);
          if (target.empty() || (target.size() > 1 && !field.positions)) continue;
          if (std::ranges::equal(input, target, [&](const SourceWord& a, const Token& b) {
                return a.form == b.text && a.first - input.front().first == b.position - target.front().position;
              })) continue;
          Spelling s{.kind = Kind::SYNONYM, .word = target.front().text,
                     .discount = (float)(entry.weight * query.factors.synonyms)};
          if (target.size() > 1) {
            for (const auto& token : target) {
              s.letters.push_back(token.text);
              s.positions.push_back(token.position - target.front().position);
            }
          }
          int64_t live = std::ranges::count_if(documents, [&](const Document& doc) {
            return !doc.deleted && isIn(doc, field, s);
          });
          if (live == 0) continue;
          if (input.size() == 1) protectedSources.emplace(first, last - first);
          s.docFreq.resize(query.fields.size());
          s.docFreq[f] = target.size() == 1 ? frequency(docFreq[f], s.word) : live;
          for (size_t g = 0; g < query.fields.size(); ++g) {
            const auto& rated = query.fields[g];
            Similarity sim(rated.bm25);
            float cap = 0.0f;
            for (const auto& token : input) cap += sim.idf(frequency(docFreq[g], token.form), stats[g].docsWithField);
            float idf = std::min(cap, sim.idf(s.docFreq[g], stats[g].docsWithField));
            s.scorers.emplace_back(1.0f, sim.k1, sim.b, idf, sim.avgFieldLength(stats[g]), !rated.value);
          }
          auto& edges = synonyms[(size_t)first];
          auto edge = std::ranges::find(edges, last - first, &Unit::places);
          if (edge == edges.end()) edge = edges.insert(edges.end(), {.place = first, .places = last - first});
          auto duplicate = std::ranges::find_if(edge->spellings, [&](const Spelling& other) {
            return other.docFreq[f] > 0 && other.word == s.word && other.letters == s.letters
                && other.positions == s.positions;
          });
          if (duplicate == edge->spellings.end()) edge->spellings.push_back(std::move(s));
          else duplicate->discount = std::max(duplicate->discount, s.discount);
        }
      }
    }
  }

  void addSynonyms() {
    for (size_t p = 0; p < synonyms.size(); ++p) {
      for (auto& entry : synonyms[p]) {
        if (entry.places == 1) singles[p].spellings.append_range(std::move(entry.spellings));
        else if (entry.places == 2) {
          if (joins[p]) joins[p]->spellings.append_range(std::move(entry.spellings));
          else joins[p] = std::move(entry);
        } else {
          auto edge = std::ranges::find(wider[p], entry.places, &Unit::places);
          if (edge == wider[p].end()) wider[p].push_back(std::move(entry));
          else edge->spellings.append_range(std::move(entry.spellings));
        }
      }
    }
  }

  // Another analyzer can produce an original token spanning several places.
  // Its literal belongs to that field and shares the edge with any join over
  // the same places. One edge can never count as two complete paths.
  void addOriginals() {
    for (size_t f = 0; f < query.fields.size(); f++) {
      for (const auto& source : query.fields[f].source) {
        size_t at = (size_t)source.place;
        std::string form;
        bool unfinished = false;
        for (int32_t i = 0; i < source.places; i++) {
          const auto& place = query.places[at + (size_t)i];
          form += place.word;
          unfinished |= place.unfinished;
        }
        Unit edge{.place = source.place, .places = source.places, .word = std::move(form), .unfinished = unfinished};
        Unit* existing;
        if (source.places == 1) existing = &singles[at];
        else if (source.places == 2) {
          if (!joins[at]) joins[at] = std::move(edge);
          existing = &*joins[at];
        } else {
          auto found = std::ranges::find(wider[at], source.places, &Unit::places);
          existing = found == wider[at].end() ? &wider[at].emplace_back(std::move(edge)) : &*found;
        }
        Spelling literal{.word = source.form.empty() ? existing->word : source.form, .beginning = unfinished,
                         .once = unfinished, .atCaret = unfinished};
        if (std::ranges::any_of(existing->spellings, [&](const Spelling& s) {
              return s.kind == Kind::TYPED && s.from == Reading::TYPED && s.beginning == literal.beginning
                  && s.word == literal.word && s.docFreq[f] != 0;
            })) continue;
        countDocuments(literal);
        if (literal.docFreq[f] == 0) continue;
        for (size_t other = 0; other < literal.docFreq.size(); other++) {
          if (other != f) literal.docFreq[other] = 0;
        }
        makeScorers(literal);
        existing->spellings.push_back(std::move(literal));
      }
    }
  }

  static bool allowed(const Spelling& s, Reading reading) {
    return reading >= s.from;
  }

  float price(const Document& doc, size_t field, const Spelling& s, int32_t tf, bool whole) const {
    if (s.kind == Kind::NEIGHBORS) return 0.0f;
    int64_t length = 0;
    for (const Value& value : valuesOf(doc, query.fields[field])) length += (int64_t)value.size();
    float score = times(query.fields[field].weight * s.discount,
                        s.scorers[field].score((float)tf, SmallFloat::intToByte4((int32_t)length)));
    return whole && query.fields[field].complete && s.atCaret
        ? times(score, query.factors.wholeWord) : score;
  }

  // Whether it differs from the typed word in spaces or marks.
  static bool moves(const Spelling& s) {
    return s.kind == Kind::SPLIT || s.kind == Kind::MARK || s.kind == Kind::NEIGHBORS;
  }

  static int32_t changes(const Spelling& s) {
    return s.edits + (moves(s) ? 1 : 0);
  }

  // Which of two spellings with equal scores explains the match.
  static bool explainsBetter(const Spelling& a, const Spelling& b) {
    auto key = [](const Spelling& s) {
      return std::tuple(changes(s), s.kind != Kind::SPLIT, std::string_view(s.word));
    };
    return key(a) < key(b);
  }

  // Scores a part: the best spelling of each field, then the fields. False if
  // the document does not have it.
  bool scorePart(const Document& doc, Reading reading, Part& part) const {
    part.reading = reading;
    part.spellings.assign(query.fields.size(), nullptr);
    float best = 0.0f;
    float sum = 0.0f;
    bool any = false;
    for (size_t f = 0; f < query.fields.size(); f++) {
      if (!edgeInField(*part.unit, query.fields[f])) continue;
      float fieldBest = 0.0f;
      for (const Spelling& s : part.unit->spellings) {
        if (!allowed(s, reading) || s.docFreq[f] == 0) continue;
        int32_t tf = 0;
        bool whole = false;
        for (const Value& value : valuesOf(doc, query.fields[f])) {
          for (const Span& p : findIn(value, s, query.fields[f].complete)) {
            if (!touches(value, p, s)) continue;
            tf++;
            whole |= p.whole;
          }
        }
        if (tf == 0) continue;
        part.onlyNeighbors &= s.kind == Kind::NEIGHBORS;
        float score = price(doc, f, s, s.once && query.fields[f].complete ? 1 : tf, whole);
        if (part.spellings[f] == nullptr || score > fieldBest
            || (score == fieldBest && explainsBetter(s, *part.spellings[f]))) {
          part.spellings[f] = &s;
          fieldBest = score;
        }
      }
      if (part.spellings[f] == nullptr) continue;
      if (!any || fieldBest > best
          || (fieldBest == best && explainsBetter(*part.spellings[f], *part.spellings[part.field]))) {
        best = fieldBest;
        part.field = f;
      }
      sum += fieldBest;
      any = true;
    }
    if (!any) return false;
    // As dis_max adds its queries, of which one alone stays as it is.
    part.score = query.fields.size() == 1 ? best : times(1.0f - query.tie, best) + times(query.tie, sum);
    const Spelling& s = *part.spellings[part.field];
    bool movedBoundary = !originalForm(*part.unit, query.fields[part.field]).has_value();
    part.changes = changes(s) + (movedBoundary && s.kind != Kind::SYNONYM ? part.unit->places - 1 : 0);
    return true;
  }

  static int32_t end(const Part& part) { return part.unit->place + part.unit->places; }

  bool edgeInField(const Unit& unit, const Field& field) const {
    if (field.source.empty()) return true;
    return std::ranges::contains(field.source, unit.place, &SourceWord::place)
        && std::ranges::any_of(field.source, [&](const SourceWord& word) {
          return word.place + word.places == unit.place + unit.places;
        });
  }

  // A source word is literal only in the analysis that produced it.
  std::optional<std::string_view> originalForm(const Unit& unit, const Field& field) const {
    if (field.source.empty()) return unit.places == 1 ? std::optional<std::string_view>(unit.word) : std::nullopt;
    for (const auto& word : field.source) {
      if (word.place == unit.place && word.places == unit.places) {
        return word.form.empty() ? std::string_view(unit.word) : std::string_view(word.form);
      }
    }
    return std::nullopt;
  }

  int32_t firstPosition(const Part& part, const Field& field) const {
    for (const auto& word : field.source) {
      if (word.place <= part.unit->place && part.unit->place < word.place + word.places) return word.first;
    }
    return query.places[(size_t)part.unit->place].position;
  }

  int32_t lastPosition(const Part& part, const Field& field) const {
    for (const auto& word : field.source) {
      if (word.place < end(part) && end(part) <= word.place + word.places) return word.last;
    }
    return query.places[(size_t)end(part) - 1].position;
  }

  bool eligible(const Part& part) const {
    for (int32_t p = part.unit->place; p < end(part); p++) {
      const auto& place = query.places[(size_t)p];
      if (place.pipe || (p + 1 < end(part) && (place.runBreak || place.next == Link::BARRIER))) return false;
    }
    return true;
  }

  bool sameRun(int32_t a, int32_t b) const {
    for (int32_t p = a; p < b; ++p) {
      const auto& before = query.places[(size_t)p];
      if (before.pipe || before.runBreak || before.next == Link::BARRIER
          || query.places[(size_t)p + 1].pipe) return false;
    }
    return true;
  }

  bool frequentLead(const Value& value, Interval interval, size_t f) const {
    const int64_t n = stats[f].docsWithField;
    return n > 1 && std::ranges::any_of(value, [&](const Token& token) {
      return token.position == interval.start && (docFreq[f].at(token.text) - 1) * 50 > n - 1;
    });
  }

public:
  // A part of an interpretation somewhere in a value.
  struct Occurrence {
    int32_t first = 0;
    int32_t last = 0;
    float price = 0.0f;    // the spelling's score at tf 1
    bool literal = false;  // neither corrected nor a longer word than typed
    bool begun = false;    // longer or a corrected beginning
  };

  using Slots = std::vector<std::vector<Occurrence>>;
  // A slot can be left out where the next one stands directly behind the one before: never, if
  // a whole word of the next one stands there, or whatever does.
  enum class Pass : uint8_t { NEVER, FINISHED, ANY };

  // The plain Cartesian product, including absent slots. Examine each chosen
  // tuple for forward and backward chains and for a full exact run.
  static float occurrenceProduct(const Slots& slots, const std::vector<int32_t>& gaps, Interval interval,
                                 bool lead, int32_t leading, int32_t trailing, const Field& field,
                                 std::span<const Pass> passes = {}) {
    if (slots.empty()) return 0.0f;
    // Force each rounding independently of the compiler's contraction policy.
    auto round = [](float value) {
      volatile float rounded = value;
      return rounded;
    };
    std::vector<const Occurrence*> chosen;
    static const Occurrence LEFT_OUT;
    float best = 0.0f;
    // Whether the slot before this one was left out, and may be.
    auto closesUp = [&](size_t k) {
      const auto* a = chosen[k - 2];
      const auto* b = chosen[k];
      return a && b && a->last + 1 == b->first && (passes[k - 1] == Pass::ANY || std::ranges::any_of(slots[k], [&](const auto& hit) {
        return hit.first == b->first && hit.last == b->last && !hit.begun;
      }));
    };
    auto evaluate = [&] {
      for (size_t k = 0; k < chosen.size(); k++) if (chosen[k] == &LEFT_OUT && !closesUp(k + 1)) return;
      float forward = 0.0f;
      float backward = 0.0f;
      float exact = 0.0f;
      bool inOrder = true;
      bool literal = true;
      for (size_t k = 0; k < chosen.size(); k++) {
        const auto* b = chosen[k];
        const auto* a = k == 0 ? nullptr : chosen[k - 1];
        if (b == &LEFT_OUT) continue;
        const bool close = a == &LEFT_OUT;
        if (close) a = chosen[k - 2];
        if (!b) {
          inOrder = false;
          forward = backward = 0.0f;
          continue;
        }
        literal &= b->literal;
        exact = round(exact + b->price);
        if (k == 0) continue;
        int64_t distance = !a ? 0
            : a->last < b->first ? (int64_t)b->first - a->last
            : b->last < a->first && !a->begun && !b->begun ? (int64_t)b->last - a->first : 0;
        const int64_t gap = close ? 1 : gaps[k - 1];
        const int64_t miss = std::abs(std::abs(distance) - gap);
        inOrder &= distance > 0 && distance <= 100 && distance == gap;
        if (distance == 0 || std::abs(distance) > 100 || miss > 7) {
          forward = backward = 0.0f;
          continue;
        }
        float share = miss == 0 ? 1.0f : miss == 1 ? 0.5f : miss <= 3 ? 0.25f : 0.125f;
        float amount = round(share * round(0.5f * round(a->price + b->price)));
        forward = distance > 0 ? round(forward + amount) : 0.0f;
        backward = distance < 0 ? round(backward + amount) : 0.0f;
        best = std::max({best, forward, round(0.25f * backward)});
      }
      if (!inOrder) return;
      const auto start = (int64_t)chosen.front()->first - leading;
      const auto stop = (int64_t)chosen.back()->last + 1 + trailing;
      bool aligned = start == interval.start || (lead && start == (int64_t)interval.start + 1);
      float share = chosen.size() > 1 ? 1.0f : 0.0f;
      if (aligned) {
        share = round(share + field.start);
        if (literal && stop == interval.end) share = round(share + field.whole);
      }
      best = std::max(best, round(share * exact));
    };
    auto enumerate = [&](this auto&& enumerate, size_t k) -> void {
      if (k == slots.size()) return evaluate();
      if (slots[k].empty()) {
        chosen.push_back(nullptr);
        enumerate(k + 1);
        chosen.pop_back();
      }
      if (!passes.empty() && passes[k] != Pass::NEVER) {
        chosen.push_back(&LEFT_OUT);
        enumerate(k + 1);
        chosen.pop_back();
      }
      for (const auto& hit : slots[k]) {
        chosen.push_back(&hit);
        enumerate(k + 1);
        chosen.pop_back();
      }
    };
    enumerate(0);
    return best;
  }

private:
  // Whether one of the words that a document has in a field is no everyday word there.
  bool telling(const Document& doc, Reading reading, std::span<const Part> parts, size_t f) const {
    const auto& field = query.fields[f];
    const int64_t everyday = std::max(rules.everydayCount, (int64_t)documents.size() / rules.everydayShare);
    return std::ranges::any_of(parts, [&](const Part& part) {
      return eligible(part) && edgeInField(*part.unit, field)
          && std::ranges::any_of(part.unit->spellings, [&](const Spelling& s) {
        return s.kind != Kind::NEIGHBORS && allowed(s, reading) && s.docFreq[f] > 0 && s.docFreq[f] <= everyday
            && isIn(doc, field, s) && besideNeighbor(doc, field, s);
      });
    });
  }

  float closeness(const Document& doc, Reading reading, std::span<const Part> parts, bool shortened = false) const {
    float best = 0.0f;
    std::vector<bool> kept(query.places.size(), !shortened);
    if (shortened) {
      for (const auto& part : parts) std::fill(kept.begin() + part.unit->place, kept.begin() + end(part), true);
    }
    for (size_t f = 0; f < query.fields.size(); f++) {
      const auto& field = query.fields[f];
      if (field.value || !field.positions || field.closeness == 0.0f) continue;
      if (shortened && !telling(doc, reading, parts, f)) continue;
      auto removedWidth = [&](int32_t first, int32_t last) {
        int32_t width = 0;
        if (field.source.empty()) {
          for (int32_t p = first; p < last; ++p) width += !kept[(size_t)p];
        } else {
          for (const auto& word : field.source) {
            if (word.place >= first && word.place + word.places <= last
                && std::none_of(kept.begin() + word.place, kept.begin() + word.place + word.places,
                                [](bool retained) { return retained; })) ++width;
          }
        }
        return width;
      };
      float inField = 0.0f;
      auto intervals = doc.intervals.find(field.name);
      const auto& values = valuesOf(doc, field);
      for (size_t v = 0; v < values.size(); v++) {
        const auto& value = values[v];
        if (value.empty()) continue;
        Interval interval = intervals == doc.intervals.end() ? Interval{0, value.back().position + 1}
                                                             : intervals->second.at(v);
        bool lead = frequentLead(value, interval, f);
        for (size_t i = 0; i < parts.size();) {
          size_t j = i++;
          if (!eligible(parts[j])) continue;
          while (i < parts.size() && eligible(parts[i])
                 && (shortened || end(parts[i - 1]) == parts[i].unit->place)
                 && sameRun(end(parts[i - 1]) - 1, parts[i].unit->place)) i++;
          Slots slots(i - j);
          std::vector<Pass> passes(i - j);
          std::vector<int32_t> gaps;
          for (size_t k = j; k < i; k++) {
            if (k > j) {
              gaps.push_back(firstPosition(parts[k], field) - lastPosition(parts[k - 1], field)
                             - removedWidth(end(parts[k - 1]), parts[k].unit->place));
            }
            const auto& unit = *parts[k].unit;
            if (!edgeInField(unit, field)) continue;
            auto literalForm = originalForm(unit, field);
            if (k > j && k + 1 < i && end(parts[k - 1]) == unit.place && end(parts[k]) == parts[k + 1].unit->place
                && unit.places == 1 && literalForm && query.places[(size_t)unit.place].between) {
              const auto& behind = query.places[(size_t)unit.place + 1];
              passes[k - j] = behind.unfinished && codePoints(behind.word).size() == 1 ? Pass::FINISHED : Pass::ANY;
            }
            for (const Spelling& s : unit.spellings) {
              if (s.kind == Kind::NEIGHBORS) continue;
              if (!allowed(s, reading) || s.docFreq[f] == 0 || !besideNeighbor(doc, field, s)) continue;
              bool written = false;
              if (s.kind == Kind::TYPED) {
                written = literalForm == s.word;
                if (s.join && s.word == unit.word) {
                  auto between = std::span(query.places).subspan((size_t)unit.place, (size_t)unit.places - 1);
                  written |= std::ranges::all_of(between, [](const Place& place) { return place.next == Link::SPACE; });
                }
              } else if (s.kind == Kind::SPLIT && literalForm) {
                written = *literalForm == (s.letters.empty() ? s.word + s.second : unit.word);
              }
              for (const Span& p : findIn(value, s, field.complete)) {
                bool literal = written && p.whole;
                bool begun = (s.beginning && field.complete && !p.whole) || (s.kind == Kind::CORRECTION && s.once);
                if (begun && !field.begun) continue;
                slots[k - j].push_back({p.first, p.last, price(doc, f, s, 1, false), literal, begun});
              }
            }
          }
          int32_t first = parts[j].unit->place, last = end(parts[i - 1]) - 1;
          int32_t leading = query.places[(size_t)first].leading;
          int32_t trailing = query.places[(size_t)last].trailing;
          if (shortened) {
            int32_t start = first, stop = last;
            while (start > 0 && !kept[(size_t)start - 1] && sameRun(start - 1, start)) --start;
            while ((size_t)stop + 1 < kept.size() && !kept[(size_t)stop + 1] && sameRun(stop, stop + 1)) ++stop;
            int32_t firstAt = firstPosition(parts[j], field), lastAt = lastPosition(parts[i - 1], field);
            int32_t runFirst = firstAt, runLast = lastAt;
            if (field.source.empty()) {
              runFirst = query.places[(size_t)start].position;
              runLast = query.places[(size_t)stop].position;
            } else {
              for (const auto& word : field.source) {
                if (word.place < start || word.place + word.places > stop + 1) continue;
                runFirst = std::min(runFirst, word.first);
                runLast = std::max(runLast, word.last);
              }
            }
            leading = firstAt - runFirst + query.places[(size_t)start].leading - removedWidth(start, first);
            trailing = runLast - lastAt + query.places[(size_t)stop].trailing - removedWidth(last + 1, stop + 1);
          }
          inField = std::max(inField, occurrenceProduct(slots, gaps, interval, lead, leading, trailing, field, passes));
        }
      }
      best = std::max(best, times(field.closeness, inField));
    }
    return times(query.closeness, best);
  }

  // The same for two interpretations: more places, then the larger factor (of the
  // part with the smallest one), then as above, a split as far left as possible.
  static bool explainsBetter(const Match& a, const Match& b) {
    auto key = [](const Match& m) {
      int32_t covered = 0;
      Reading reading = Reading::TYPED;
      int32_t changes = 0;
      int32_t split = INT32_MAX;
      std::vector<std::string_view> words;
      for (const Part& part : m.parts) {
        const Spelling& s = *part.spellings[part.field];
        covered += part.unit->places;
        reading = std::max(reading, part.reading);
        changes += part.changes;
        if (s.kind == Kind::SPLIT) split = std::min(split, part.unit->place);
        words.push_back(s.word);
      }
      return std::tuple(-covered, reading, changes, split, words);
    };
    return key(a) < key(b);
  }

  static void keepBest(Match match, std::optional<Match>& best) {
    bool guarded = match.guarded || (best && best->guarded);
    // An omission factor can round different mixed texts to the same score.
    bool textBreaksTie = best && match.lacks > 0 && match.lacks == best->lacks && match.text != best->text;
    if (!best || match.score > best->score || (match.score == best->score
        && (textBreaksTie ? match.text > best->text : explainsBetter(match, *best)))) {
      best = std::move(match);
    }
    best->guarded = guarded;
  }

  bool allRequired() const {
    return query.minMatch == 0 || query.minMatch >= (int32_t)query.places.size();
  }

  // If all words are asked for, each one that a document only has by its neighbors takes a little
  // of the whole score of a reading, whatever path is the best one, even if that has the word in a join.
  float remaining(const Document& doc, Reading reading, float score) const {
    float remains = 1.0f;
    for (const Unit& unit : singles) {
      Part part{.unit = &unit};
      if (!allRequired() || !query.places[(size_t)unit.place].between) continue;
      if (scorePart(doc, reading, part) && part.onlyNeighbors) remains = times(0.96f, remains);
    }
    return times(remains, score);
  }

  // One reading for the document, its factor on the whole.
  void factorOnDocument(const Document& doc, Reading reading, std::vector<Part> parts,
                        std::optional<Match>& best) const {
    float text = 0.0f;
    for (Part& part : parts) {
      if (!scorePart(doc, reading, part)) return;
      text += part.score;
    }
    float score = times(times(query.boost, query.factors.readings[(size_t)reading]), text);
    keepBest({.score = remaining(doc, reading, score), .parts = parts,
              .text = text, .guarded = query.omissions > 0 && reading != Reading::CORRECTED}, best);
  }

  std::optional<Part> bestPart(const Document& doc, const Unit& unit) const {
    std::optional<Part> chosen;
    for (Reading reading : READINGS) {
      if (reading > query.loosest) break;
      Part part{.unit = &unit};
      if (!scorePart(doc, reading, part)) continue;
      part.score = times(times(query.boost, query.factors.readings[(size_t)reading]), part.score);
      if (!chosen || part.score > chosen->score) chosen = std::move(part);
    }
    return chosen;
  }

  // The best reading for each part, its factor on the part.
  void factorOnPlaces(const Document& doc, std::vector<Part> parts, int32_t lacks, std::optional<Match>& best) const {
    float text = 0.0f;
    for (Part& part : parts) {
      auto chosen = bestPart(doc, *part.unit);
      if (!chosen) return;
      part = std::move(*chosen);
      text += part.score;
    }
    if (query.omissions == 0) lacks = 0;
    float score = remaining(doc, Reading::CORRECTED, times(query.factors.lacking[(size_t)lacks], text));
    keepBest({.score = score, .parts = parts, .text = text, .lacks = lacks}, best);
  }

  struct TextPath {
    std::vector<Part> parts = {};
    float text = 0.0f;
    const TextPath* prefix = nullptr;
  };

  void scoreShortened(const Document& doc, Match& match) const {
    size_t lacks = (size_t)match.lacks, n = query.places.size();
    if (!query.missingCloseness || n - lacks < 2) return;
    std::vector<std::vector<std::optional<TextPath>>> best(n + 1, std::vector<std::optional<TextPath>>(lacks + 1));
    best[0][0].emplace();
    for (size_t p = 1; p <= n; ++p) {
      if (!query.places[p - 1].needed) {
        for (size_t k = 1; k <= lacks; ++k) best[p][k] = best[p - 1][k - 1];
      }
      for (size_t first = p; first-- > 0;) {
        auto take = [&](const Unit& unit) {
          if (first + (size_t)unit.places != p) return;
          auto part = bestPart(doc, unit);
          if (!part) return;
          for (size_t k = 0; k <= lacks; ++k) {
            const auto& from = best[first][k];
            if (!from) continue;
            float text = roundedClauseScore(from->text + part->score);
            auto& to = best[p][k];
            if (to && to->text >= text) continue;
            to = *from;
            to->text = text;
            to->parts.push_back(*part);
          }
        };
        take(singles[first]);
        if (joins[first]) take(*joins[first]);
        for (const auto& unit : wider[first]) take(unit);
      }
    }
    assert(best[n][lacks]);
    const auto& path = *best[n][lacks];
    assert(path.text == match.text);
    if (n - lacks == 2 && end(path.parts.back()) == (int32_t)n
        && query.places.back().unfinished && codePoints(query.places.back().word).size() == 1
        && std::ranges::any_of(query.fields, [](const Field& field) { return field.complete; })) return;
    float bonus = 0.0f;
    for (Reading reading : READINGS) {
      if (reading > query.loosest) break;
      if (!std::ranges::all_of(path.parts, [&](Part part) { return scorePart(doc, reading, part); })) continue;
      float factor = times(query.boost, query.factors.readings[(size_t)reading]);
      bonus = std::max(bonus, times(factor, closeness(doc, reading, path.parts, true)));
    }
    match.parts = path.parts;
    match.bonus = bonus;
    match.score = remaining(doc, Reading::CORRECTED,
                            times(query.factors.lacking[lacks], roundedClauseScore(path.text + bonus)));
  }

  static bool textWins(const TextPath& a, const TextPath& b) {
    if (a.text != b.text) return a.text > b.text;
    auto ties = [](const TextPath& path) {
      int32_t changes = 0;
      int32_t split = INT32_MAX;
      std::vector<std::pair<std::string_view, std::string_view>> words;
      std::vector<size_t> fields;
      std::vector<int32_t> edges;
      for (const Part& part : path.parts) {
        const Spelling& s = *part.spellings[part.field];
        changes += part.changes;
        if (s.kind == Kind::SPLIT) split = std::min(split, part.unit->place);
        words.emplace_back(s.word, s.second);
        fields.push_back(part.field);
        edges.push_back(part.unit->places);  // singles before joins at a place
      }
      return std::tuple(changes, split, words, fields, edges);
    };
    return ties(a) < ties(b);
  }

  bool literalPath(const Document& doc, const TextPath& path) const {
    for (size_t f = 0; f < query.fields.size(); f++) {
      const auto& field = query.fields[f];
      if (field.value || !field.positions) continue;
      if (std::ranges::all_of(path.parts, [&](const Part& p) {
            auto original = originalForm(*p.unit, field);
            return original && ((p.unit->places == 1 && query.places[(size_t)p.unit->place].between)
                                || isIn(doc, field, Spelling{.word = std::string(*original)}));
          })) return true;
    }
    return false;
  }

  void scoreCompletePath(const Document& doc, const TextPath& path, Reading reading,
                         std::optional<Match>& best) const {
    float bonus = closeness(doc, reading, path.parts);
    float factor = times(query.boost, query.factors.readings[(size_t)reading]);
    float score = remaining(doc, reading, times(factor, roundedClauseScore(path.text + bonus)));
    if (!allRequired()) {
      float mixed = 0.0f;
      for (const Part& p : path.parts) {
        auto part = bestPart(doc, *p.unit);
        assert(part);  // This edge is already present in reading.
        mixed = roundedClauseScore(mixed + part->score);
      }
      score = roundedClauseScore(mixed + times(factor, bonus));
    }
    keepBest({.score = score, .parts = path.parts, .text = path.text, .bonus = bonus,
              .guarded = allRequired() && query.omissions > 0 && reading != Reading::CORRECTED}, best);
  }

  // Enumerate edge paths even through a losing prefix. They are useful for
  // measuring ambiguity and for the experimental exhaustive competitor. A
  // losing prefix cannot contribute to the ordinary winner at a later boundary.
  std::array<uint8_t, 3> scoreComplete(const Document& doc, Paths selection, bool safeguard,
                                       std::optional<Match>& best) const {
    std::array<uint8_t, 3> counts{};
    for (Reading reading : READINGS) {
      if (reading > query.loosest) break;
      size_t n = query.places.size();
      std::vector<std::vector<TextPath>> paths(n + 1);
      std::vector<const TextPath*> winner(n + 1);
      paths[0].emplace_back();
      winner[0] = &paths[0].front();
      for (size_t i = 0; i <= n; i++) {
        for (const auto& path : paths[i]) {
          if (i > 0 && path.prefix == winner[(size_t)path.parts.back().unit->place]
              && (!winner[i] || textWins(path, *winner[i]))) winner[i] = &path;
        }
        if (i == n || paths[i].empty()) continue;
        auto extend = [&](const Unit& unit) {
          Part part{.unit = &unit};
          if (!scorePart(doc, reading, part)) return;
          for (const auto& path : paths[i]) {
            auto& next = paths[i + (size_t)unit.places].emplace_back(
                path.parts, roundedClauseScore(path.text + part.score), &path);
            next.parts.push_back(part);
          }
        };
        extend(singles[i]);
        if (joins[i]) extend(*joins[i]);
        for (const auto& edge : wider[i]) extend(edge);
      }
      counts[(size_t)reading] = (uint8_t)std::min<size_t>(paths[n].size(), 2);
      if (!winner[n]) continue;
      for (const auto& path : paths[n]) {
        if (selection == Paths::EXHAUSTIVE || &path == winner[n]
            || (safeguard && reading == Reading::TYPED && literalPath(doc, path))) {
          scoreCompletePath(doc, path, reading, best);
        }
      }
    }
    return counts;
  }

  // Where the factors go depends on how many places have to be covered.
  void evaluate(const Document& doc, const std::vector<Part>& parts, int32_t lacks, std::optional<Match>& best) const {
    if (lacks > 0 || !allRequired()) return factorOnPlaces(doc, parts, lacks, best);
    for (Reading reading : READINGS) {
      if (reading <= query.loosest) factorOnDocument(doc, reading, parts, best);
    }
  }

  // Tries every way to cover the places from this one on, or to leave them out.
  // Without the ways that lead nowhere this can be done for many places: a part
  // that the document lacks, and more places left out than may be missing. Fewer may
  // be only if that is not a matter of omissions.
  void interpret(const Document& doc, size_t place, int32_t omissible, int32_t lacks, std::vector<Part>& parts,
                 std::optional<Match>& best) const {
    if (lacks > omissible) return;
    if (place == query.places.size()) {
      if (parts.empty() || (query.omissions > 0 && lacks < omissible)) return;
      return evaluate(doc, parts, lacks, best);
    }
    if (!query.places[place].needed) interpret(doc, place + 1, omissible, lacks + 1, parts, best);
    auto take = [&](const Unit& unit) {
      Part part{.unit = &unit};
      if (!scorePart(doc, Reading::CORRECTED, part)) return;  // allows every spelling
      parts.push_back({.unit = &unit});
      interpret(doc, place + (size_t)unit.places, omissible, lacks, parts, best);
      parts.pop_back();
    };
    take(singles[place]);
    if (joins[place]) take(*joins[place]);
    for (const auto& edge : wider[place]) take(edge);
  }

  // Every choice of a spelling for each place from this one on.
  void count(const Document& doc, size_t place, int32_t covered, Count so, std::optional<Count>& least) const {
    if (place == query.places.size()) {
      int32_t lacks = (int32_t)place - covered;
      if (covered == 0 || (allRequired() ? lacks > query.omissions : covered < query.minMatch)) return;
      if (allRequired()) so.missing = lacks;
      if (!least || so < *least) least = so;
      return;
    }
    if (!query.places[place].needed) count(doc, place + 1, covered, so, least);
    auto take = [&](const Unit& unit) {
      for (const Spelling& s : unit.spellings) {
        bool has = false;
        for (size_t f = 0; f < query.fields.size(); f++) {
          has = has || (s.docFreq[f] != 0 && edgeInField(unit, query.fields[f]) && isIn(doc, query.fields[f], s)
                        && besideNeighbor(doc, query.fields[f], s));
        }
        bool spaced = s.join || moves(s);
        if (has) {
          count(doc, place + (size_t)unit.places, covered + unit.places, {0, so.typos + s.edits, so.spacing + spaced}, least);
        }
      }
    };
    take(singles[place]);
    if (joins[place]) take(*joins[place]);
    for (const auto& edge : wider[place]) take(edge);
  }

public:
  // Where three and more single letters were typed one after the other, as first place and
  // number of places. A letter that is still being typed may begin the next word.
  static std::vector<std::pair<int32_t, int32_t>> letterRuns(std::span<const Place> places) {
    std::vector<std::pair<int32_t, int32_t>> runs;
    auto isLetter = [](const Place& p) { return codePoints(p.word).size() == 1 && hasCase(codePoints(p.word)[0]); };
    for (size_t i = 0, end; i < places.size(); i = std::max(end, i + 1)) {
      for (end = i; end < places.size() && isLetter(places[end]); end++) {
        if (end > i && (places[end - 1].next == Link::BARRIER || places[end].position != places[end - 1].position + 1)) break;
      }
      if (end - i > 2) runs.emplace_back((int32_t)i, (int32_t)(end - i));
      if (end - i > 3 && places[end - 1].unfinished) runs.emplace_back((int32_t)i, (int32_t)(end - i - 1));
    }
    return runs;
  }

  TypoOracle(std::vector<Document> documents, Query query)
      : TypoOracle(std::move(documents), std::move(query), Rules()) {}

  TypoOracle(std::vector<Document> documents, Query query, Rules rules)
      : documents(std::move(documents)), query(std::move(query)), rules(rules), groups(spellingGroups(this->query.fields)) {
    liveDocuments = std::ranges::count(this->documents, false, &Document::deleted);
    for (const Field& field : this->query.fields) {
      auto& counts = docFreq.emplace_back();
      auto& live = liveFreq.emplace_back();
      Similarity::FieldStats& s = stats.emplace_back();
      for (const Document& doc : this->documents) {
        s.maxDoc++;
        if (!valuesOf(doc, field).empty()) s.docsWithField++;
        std::set<std::string_view> terms;
        for (const Value& value : valuesOf(doc, field)) {
          s.sumTotalTermFreq += (int64_t)value.size();
          for (const Token& token : value) {
            dictionary.insert(token.text);
            terms.insert(token.text);
          }
        }
        for (auto term : terms) {
          counts[std::string(term)]++;
          if (!doc.deleted) live[std::string(term)]++;
        }
      }
    }
    size_t n = this->query.places.size();
    auto joinsNext = [&](size_t i) {
      return i + 1 < n && this->query.places[i].next != Link::BARRIER
          && this->query.places[i + 1].position == this->query.places[i].position + 1;
    };
    int32_t needed = (int32_t)std::ranges::count_if(this->query.places, &Place::needed);
    if (this->query.minMatch > 0) this->query.minMatch = std::max(this->query.minMatch, needed);
    this->query.omissions = std::min(this->query.omissions, (int32_t)n - std::max(needed, 1));
    if (!this->query.synonyms.empty()) findSynonyms();
    for (size_t i = 0; i < n; i++) singles.push_back(makeUnit((int32_t)i, 1));
    // What the words around tell. What a correction costs tells what one beside it does.
    if (this->query.foundNone) for (Unit& unit : singles) {
      if (!protectedSources.contains({unit.place, unit.places})) freeLikely(unit);
    }
    std::vector<std::vector<Spelling>> placed;
    for (Unit& unit : singles) placed.push_back(rowsOf(unit)), placed.back().append_range(neighborsOf(unit));
    for (size_t i = 0; i < n; i++) singles[i].spellings.append_range(std::move(placed[i]));
    for (size_t i = 0; i < n; i++) {
      bool neighbors = joinsNext(i);
      joins.push_back(neighbors ? std::optional(makeUnit((int32_t)i, 2)) : std::nullopt);
      if (neighbors && joins.back()->spellings.empty()) joins.back().reset();
    }
    wider.resize(singles.size());
    for (auto [place, places] : letterRuns(this->query.places)) {
      auto unit = makeUnit(place, places);
      if (!unit.spellings.empty()) wider[(size_t)place].push_back(std::move(unit));
    }
    addOriginals();
    addSynonyms();
  }

  // Parts point into it.
  TypoOracle(const TypoOracle&) = delete;
  TypoOracle& operator=(const TypoOracle&) = delete;

  // What was chosen for a typed word, for the whole index.
  const Unit& word(size_t place) const { return singles[place]; }
  // The same for a typed word and the next one written together, if they may be.
  const std::optional<Unit>& join(size_t place) const { return joins[place]; }
  // Those of three and more, which begin at the place.
  std::span<const Unit> joinsOfLetters(size_t place) const { return wider[place]; }

  static float popularityFactor(const Popularity& p, const std::vector<double>& values) {
    double value = 0.0;
    for (double v : values) value = std::max(value, v);
    return (float)(1.0 + p.strength * std::log1p(value) / std::log1p(p.reference));
  }

  std::optional<Match> match(int32_t doc, Paths selection = Paths::TEXT_WINNERS, bool safeguard = true,
                             bool rawPostings = false) const {
    const Document& d = documents[(size_t)doc];
    if (d.filtered || (d.deleted && !rawPostings)) return std::nullopt;
    for (const std::string& word : query.excluded) {
      for (const Field& field : query.fields) {
        if (isIn(d, field, Spelling{.word = word})) return std::nullopt;
      }
    }
    std::optional<Match> best;
    std::vector<Part> parts;
    int32_t omissible = allRequired() ? 0 : (int32_t)query.places.size() - query.minMatch;
    interpret(d, 0, omissible, 0, parts, best);
    for (int32_t lacks = 1; !best && lacks <= query.omissions; lacks++) interpret(d, 0, lacks, 0, parts, best);
    if (!best) return std::nullopt;
    if (query.closeness > 0.0f && best->lacks == 0) {
      if (allRequired()) best.reset();
      auto paths = scoreComplete(d, selection, safeguard, best);
      best->completePaths = paths;
    } else if (query.closeness > 0.0f) {
      scoreShortened(d, *best);
    }
    best->doc = doc;
    if (query.popularity) best->score = times(best->score, popularityFactor(*query.popularity, d.popularity));
    return best;
  }

  // The least of any way in which a document matches, whatever that one scores. Fewer
  // missing words count more than fewer letters, and these more than fewer spaces.
  std::optional<Count> counts(int32_t doc) const {
    std::optional<Count> least;
    count(documents[(size_t)doc], 0, 0, {}, least);
    return least;
  }

  // In document order.
  std::vector<Match> matches(Paths selection = Paths::TEXT_WINNERS, bool safeguard = true) const {
    std::vector<Match> out;
    for (size_t i = 0; i < documents.size(); i++) {
      if (auto m = match((int32_t)i, selection, safeguard)) out.push_back(*m);
    }
    return out;
  }

  // In the order of the hits. By score, but no document that lacks a place comes
  // before the last guarded one.
  std::vector<Match> ranked(Paths selection = Paths::TEXT_WINNERS, bool safeguard = true) const {
    std::vector<Match> out = matches(selection, safeguard);
    auto byScore = [](const Match& a, const Match& b) { return a.score > b.score || (a.score == b.score && a.doc < b.doc); };
    std::ranges::sort(out, byScore);
    std::ranges::stable_sort(out, {}, [](const Match& m) { return m.lacks > 0; });
    auto last = std::ranges::find_last_if(out, &Match::guarded).begin();
    std::sort(last == out.end() ? out.begin() : last + 1, out.end(), byScore);
    return out;
  }
};

} // namespace luxir::test
