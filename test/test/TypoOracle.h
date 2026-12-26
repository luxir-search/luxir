// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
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
// corrected; a join only with or without a mark. A field takes its best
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
// one place, then two: they score as if words may be missing, but are worth a tenth
// for each place. A document takes the interpretations that lack fewest.
//
// Tokens and typed words are valid UTF-8 in indexed form, the same in every
// field.
class TypoOracle {
public:
  // Largest factor first. SPACING moves spaces and marks only: the free
  // corrections of an absent word are in all readings but this one.
  enum class Reading : uint8_t { TYPED, SPACING, CORRECTED };
  static constexpr Reading READINGS[] = {Reading::TYPED, Reading::SPACING, Reading::CORRECTED};
  static constexpr float FACTORS[] = {1.0f, 0.5f, 0.2f};
  static constexpr float LACKING[] = {1.0f, 0.1f, 0.01f};  // by places that the document lacks

  static constexpr int32_t MAX_CORRECTIONS = 64;
  static constexpr float FURTHER_EDIT = 0.25f;
  static constexpr float WHOLE_WORD = 1.1f;  // the word at the caret, when it is there as typed

  struct Token {
    std::string text = {};
    int32_t position = 0;
  };
  using Value = std::vector<Token>;  // positions ascend and may have gaps

  struct Document {
    std::map<std::string, std::vector<Value>> fields = {};
    std::vector<double> popularity = {};
    bool deleted = false;  // counts in every statistic, matches nothing
    int32_t segment = 0;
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
    bool caret = false;   // needed only while the caret word is required
  };

  struct Field {
    std::string name = {};
    float weight = 1.0f;
    float closeness = 1.0f;  // b
    Bm25Params bm25 = {};
    bool value = false;
  };

  struct Popularity {
    double strength = 2.0;
    double reference = 1.0;
  };

  struct Query {
    std::vector<Place> places = {};
    std::vector<Field> fields = {};
    std::vector<std::string> excluded = {};
    float tie = 0.0f;
    float closeness = 0.0f;   // w, 0 is off; counts only if all words are required
    int32_t minMatch = 0;     // places a document must cover, 0 for all
    int32_t omissions = 0;    // places it may lack, behind those that have all
    // Letters from which one and two edits are allowed. Unset: 5 and 9, and 4
    // and 7 for a correction Rules::common times as frequent as the typed word.
    std::optional<std::pair<int32_t, int32_t>> lengths = {};
    Reading loosest = Reading::CORRECTED;
    bool replaceMissing = true;  // a word that is nowhere, at no cost in every reading
    std::optional<Popularity> popularity = {};
    bool correctAbsentCaret = false;
    bool omitCaretIfEmpty = false;
  };

  // Choices that may still change.
  struct Rules {
    // How many times as frequent a correction of a short word has to be.
    int64_t common = 10;
    // A word in more than max(splitCount, documents / splitShare) documents is
    // not split.
    int64_t splitCount = 1000;
    int64_t splitShare = 800;
    bool caretReplacements = true;
  };

  enum class Kind : uint8_t { TYPED, SPLIT, MARK, CORRECTION };

  // One way to write a unit.
  struct Spelling {
    Kind kind = Kind::TYPED;
    std::string word = {};    // the first half of a split
    std::string second = {};  // the second half of a split
    bool beginning = false;   // the word, or the second half, may go on
    bool once = false;        // scored at tf 1 however often it occurs
    bool join = false;
    int32_t edits = 0;
    float discount = 1.0f;
    Reading from = Reading::TYPED;      // the first reading that allows it
    int64_t count = 0;                  // for decisions
    std::vector<int64_t> docFreq = {};  // per searched field, for the score
    std::vector<Similarity::BM25Scorer> scorers = {};
  };

  // A typed word, or two neighbors written as one word.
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
  };

  struct Match {
    int32_t doc = 0;
    float score = 0.0f;
    std::vector<Part> parts = {};
    float text = 0.0f;
    float bonus = 0.0f;
    // With omissions:
    int32_t lacks = 0;     // places
    bool guarded = false;  // has all of them in a reading that corrects nothing, which may not be the best one
  };

private:
  std::vector<Document> documents;
  Query query;
  Rules rules;
  std::vector<Similarity::FieldStats> stats;  // per searched field
  std::set<std::string> dictionary;           // the words of the searched fields
  std::vector<Unit> singles;                  // by place
  std::vector<std::optional<Unit>> joins;     // by first place
  int64_t typedBeginnings = 0;
  bool omittedCaret = false;

  // A part of an interpretation somewhere in a value.
  struct Occurrence {
    int32_t first = 0;
    int32_t last = 0;
    float price = 0.0f;    // the spelling's score at tf 1
    bool literal = false;  // neither corrected nor a longer word than typed
    bool longer = false;   // goes on after the typed letters, or their correction
  };

  // Rounds a product on its own, so that no compiler fuses it with a sum.
  static float times(float a, float b) { return roundedClauseScore(a * b); }

  static std::u32string codePoints(std::string_view s) { return una::utf8to32u(s); }
  static std::string utf8(std::u32string_view s) { return una::utf32to8(s); }

  static bool combining(char32_t c) {
    una::codepoint::prop p(c);
    return p.General_Category_Mn() || p.General_Category_Mc() || p.General_Category_Me();
  }

public:
  // Insertions, deletions, replacements and swaps of two neighbors, no part
  // edited twice (optimal string alignment), over code points.
  static int32_t distance(std::u32string_view a, std::u32string_view b) {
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
    return d[a.size()][b.size()];
  }

  static int32_t distance(std::string_view a, std::string_view b) {
    return distance(codePoints(a), codePoints(b));
  }

  // From a beginning to the closest beginning of the word. Dropping just the last
  // typed letter counts as two edits.
  static int32_t beginningDistance(std::string_view beginning, std::string_view word) {
    std::u32string a = codePoints(beginning);
    std::u32string b = codePoints(word);
    int32_t best = INT32_MAX;
    for (size_t n = 0; n <= b.size(); n++) {
      std::u32string_view start = std::u32string_view(b).substr(0, n);
      bool drops = start == std::u32string_view(a).substr(0, a.size() - 1);
      best = std::min(best, drops ? 2 : distance(a, start));
    }
    return best;
  }

private:
  static bool matches(const Spelling& s, std::string_view wanted, std::string_view token) {
    return s.beginning ? token.starts_with(wanted) : token == wanted;
  }

  // Where a spelling stands in a value. A split stands where its second half
  // follows its first. Whole says that no letters follow the typed ones.
  struct Span {
    int32_t first = 0;
    int32_t last = 0;
    bool whole = false;
  };
  static std::vector<Span> findIn(const Value& value, const Spelling& s) {
    std::vector<Span> found;
    for (const Token& a : value) {
      if (s.kind != Kind::SPLIT) {
        if (matches(s, s.word, a.text)) found.push_back({a.position, a.position, a.text == s.word});
        continue;
      }
      if (a.text != s.word) continue;
      bool any = false;
      bool whole = false;
      for (const Token& b : value) {
        if (b.position != a.position + 1 || !matches(s, s.second, b.text)) continue;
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
      if (!findIn(value, s).empty()) return true;
    }
    return false;
  }

  // The document frequencies of a spelling, and its count for decisions: the
  // largest of them.
  void countDocuments(Spelling& s) const {
    for (const Field& field : query.fields) {
      if (field.value && (s.kind != Kind::TYPED || s.join)) {
        s.docFreq.push_back(0);
        continue;
      }
      s.docFreq.push_back(std::ranges::count_if(documents, [&](const Document& doc) {
        return isIn(doc, field, s);
      }));
    }
    s.count = std::ranges::max(s.docFreq);
    if (s.kind == Kind::TYPED && s.beginning) {
      for (size_t f = 0; f < query.fields.size(); f++) {
        if (s.docFreq[f] > 0) s.docFreq[f] = beginningFrequency(query.fields[f], s.word);
      }
    }
  }

  int64_t beginningFrequency(const Field& field, std::string_view prefix, std::optional<int32_t> only = {}) const {
    struct Segment {
      int64_t docs = 0;
      bool disjoint = true;
      std::map<std::string_view, int64_t> terms;
    };
    std::map<int32_t, Segment> segments;
    for (const Document& doc : documents) {
      if (only && doc.segment != *only) continue;
      const auto& values = valuesOf(doc, field);
      if (values.empty()) continue;
      auto& segment = segments[doc.segment];
      segment.docs++;
      std::set<std::string_view> terms;
      for (const Value& value : values) {
        for (const Token& token : value) terms.insert(token.text);
      }
      segment.disjoint &= terms.size() == 1;
      for (std::string_view term : terms) {
        if (term.starts_with(prefix)) segment.terms[term]++;
      }
    }
    int64_t sum = 0, largest = 0, docs = 0, lower = 0, upper = 0;
    for (const auto& [_, segment] : segments) {
      int64_t segmentSum = 0, segmentLargest = 0;
      for (const auto& [term, frequency] : segment.terms) {
        segmentSum += frequency;
        segmentLargest = std::max(segmentLargest, frequency);
      }
      sum += segmentSum;
      largest += segmentLargest;
      docs += segment.docs;
      lower += field.value && segment.disjoint ? segmentSum : segmentLargest;
      upper += std::min(segmentSum, segment.docs);
    }
    if (lower == upper) return lower;
    volatile double adjustment = (double)(docs - largest) * std::expm1(-(double)(sum - largest) / (double)docs);
    return std::clamp((int64_t)std::round((double)largest - adjustment), lower, upper);
  }

  // Edits allowed for a word of this many letters.
  static int32_t editsFrom(int32_t letters, std::pair<int32_t, int32_t> lengths) {
    return letters >= lengths.second ? 2 : letters >= lengths.first ? 1 : 0;
  }

  // Takes a split from the fields in which chance explains it: words strewn at random over
  // the documents of each segment.
  void mustBeProvable(Spelling& split) const {
    for (size_t f = 0; f < query.fields.size(); f++) {
      if (query.fields[f].value) continue;
      struct Counts {
        double words = 0, docsWithField = 0;
        double docs[2] = {}, occurrences[2] = {};  // of the halves
      };
      std::map<int32_t, Counts> segments;
      for (const Document& doc : documents) {
        Counts& all = segments[doc.segment];
        int64_t inDoc[2] = {};
        for (const Value& value : valuesOf(doc, query.fields[f])) {
          all.words += (double)value.size();
          for (const Token& token : value) {
            inDoc[0] += token.text == split.word;
            inDoc[1] += token.text == split.second;
          }
        }
        all.docsWithField += !valuesOf(doc, query.fields[f]).empty();
        for (int half : {0, 1}) {
          all.docs[half] += inDoc[half] > 0;
          all.occurrences[half] += (double)inDoc[half];
        }
      }
      double byChance = 0;
      for (auto& [seg, all] : segments) {
        if (split.beginning) {
          all.docs[1] = (double)beginningFrequency(query.fields[f], split.second, seg);
          all.occurrences[1] = all.docs[1];
        }
        double rarer = std::min(all.docs[0], all.docs[1]);
        if (rarer == 0) continue;
        double pairs = all.occurrences[0] * all.occurrences[1] / all.words * ((all.words - all.docsWithField) / all.words);
        byChance += rarer * -std::expm1(-pairs / rarer);
      }
      if (std::sqrt((double)split.docFreq[f] + 1) + 3 < std::sqrt(byChance)) split.docFreq[f] = 0;
    }
    split.count = std::ranges::max(split.docFreq);
  }

  // The two words of the most frequent split, the leftmost of equals.
  void addSplit(Unit& unit, Reading from, int64_t present, bool begun = false) const {
    if (present > std::max(rules.splitCount, (int64_t)documents.size() / rules.splitShare)) return;
    std::u32string word = codePoints(unit.word);
    std::optional<Spelling> best;
    auto divide = [&](const std::u32string& first, const std::u32string& second) {
      if (begun && second.size() < 2) return;
      Reading splitReading = isMark(U',', first, second) ? Reading::SPACING : from;
      if (splitReading > query.loosest) return;
      Spelling s{.kind = Kind::SPLIT, .word = utf8(first), .second = utf8(second),
                 .beginning = begun, .once = begun, .from = splitReading};
      countDocuments(s);
      if (present > 0) mustBeProvable(s);
      if (s.count < std::max<int64_t>(present, 1)) return;
      if (!best || s.count > best->count) best = std::move(s);
    };
    for (size_t i = 1; i < word.size(); i++) {
      if (combining(word[i])) continue;
      std::u32string before = word.substr(0, i), after = word.substr(i + 1);
      divide(before, word.substr(i));
      // A mark that is typed may be left out.
      if (!after.empty() && isMark(word[i], before, after)) divide(before, after);
    }
    if (best) unit.spellings.push_back(*best);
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

  // The word with one mark inside it, and without its own.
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
    return forms;
  }

  // The two words of a join with a mark between them.
  std::set<std::string> markedJoins(const Unit& unit) const {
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
      if (s.count > 0) unit.spellings.push_back(s);
    }
  }

  void addCorrections(Unit& unit, Reading from) const {
    int32_t letters = (int32_t)codePoints(unit.word).size();
    int32_t always = editsFrom(letters, query.lengths.value_or(std::pair(5, 9)));
    int32_t ifCommon = query.lengths ? always : editsFrom(letters, {4, 7});
    std::vector<Spelling> found;
    for (const std::string& word : dictionary) {
      // A spelling has one distance: what is typed, or differs only by a mark,
      // is not a correction as well.
      if (std::ranges::any_of(unit.spellings, [&](const Spelling& s) {
            return s.kind != Kind::SPLIT && matches(s, s.word, word);
          })) continue;
      int32_t edits = distance(unit.word, word);
      if (edits > ifCommon) continue;
      Spelling s{.kind = Kind::CORRECTION, .word = word, .edits = edits, .from = from};
      countDocuments(s);
      if (s.count == 0 || (edits > always && s.count < rules.common * unit.count)) continue;
      found.push_back(s);
    }
    std::ranges::sort(found, [](const Spelling& a, const Spelling& b) {
      return std::tuple(a.edits, -a.count, std::string_view(a.word))
          < std::tuple(b.edits, -b.count, std::string_view(b.word));
    });
    unit.candidates = (int64_t)found.size();
    if (found.size() > (size_t)MAX_CORRECTIONS) found.resize((size_t)MAX_CORRECTIONS);
    // One frequency for all of them: the largest among the typed word and its corrections.
    std::vector<int64_t> shared = unit.spellings[0].docFreq;
    for (size_t f = 0; f < shared.size(); f++) {
      if (query.fields[f].value) {
        shared[f] = 0;
        continue;
      }
      for (const Spelling& s : found) shared[f] = std::max(shared[f], s.docFreq[f]);
    }
    for (Spelling& s : found) {
      s.docFreq = shared;
      unit.spellings.push_back(s);
    }
  }

  void addCaretCorrections(Unit& unit) const {
    if (query.loosest != Reading::CORRECTED && (!query.correctAbsentCaret || typedBeginnings != 0)) return;
    const int32_t letters = (int32_t)codePoints(unit.word).size();
    std::vector<Spelling> candidates;
    auto marks = typedBeginnings == 0 ? markedForms(unit) : std::set<std::string>();
    int32_t nearest = INT32_MAX;
    for (const auto& word : dictionary) {
      if (word.starts_with(unit.word)) continue;
      for (bool beginning : {false, true}) {
        if (!beginning && (typedBeginnings != 0 || marks.contains(word))) continue;
        int32_t n = letters - (beginning && !query.lengths ? 1 : 0);
        int32_t edits = beginning ? beginningDistance(unit.word, word) : distance(unit.word, word);
        int32_t always = editsFrom(n, query.lengths.value_or(std::pair(5, 9)));
        int32_t reach = query.lengths ? always : editsFrom(n, {4, 7});
        if (edits == 0 || edits > std::min(nearest, reach)) continue;
        Spelling s{.kind = Kind::CORRECTION, .word = word, .once = beginning, .edits = edits,
                   .from = Reading::CORRECTED};
        countDocuments(s);
        if (s.count == 0 || (edits > always && s.count < rules.common * typedBeginnings)) continue;
        nearest = edits;
        candidates.push_back(std::move(s));
      }
    }
    std::erase_if(candidates, [nearest](const Spelling& s) { return s.edits != nearest; });
    std::ranges::sort(candidates, [](const Spelling& a, const Spelling& b) {
      return std::tuple(-a.count, a.word, a.once) < std::tuple(-b.count, b.word, b.once);
    });
    std::vector<int64_t> largest(query.fields.size());
    std::string_view previous;
    for (const auto& s : candidates) {
      if (s.word == previous) continue;
      previous = s.word;
      unit.candidates++;
    }
    previous = {};
    size_t terms = 0, end = 0;
    for (; end < candidates.size(); end++) {
      const auto& s = candidates[end];
      if (s.word != previous) {
        if (terms == MAX_CORRECTIONS) break;
        terms++;
        previous = s.word;
      }
      for (size_t f = 0; f < largest.size(); f++) largest[f] = std::max(largest[f], s.docFreq[f]);
    }
    for (Spelling& s : std::span(candidates).first(end)) {
      for (size_t f = 0; f < largest.size(); f++) {
        int64_t typed = unit.spellings.front().docFreq[f];
        if (!query.fields[f].value) s.docFreq[f] = s.once && typed > 0 ? typed : largest[f];
      }
      unit.spellings.push_back(std::move(s));
    }
  }

  Unit makeUnit(int32_t place, int32_t places) const {
    bool join = places == 2;
    Unit unit{.place = place, .places = places};
    for (int32_t i = 0; i < places; i++) unit.word += query.places[(size_t)(place + i)].word;
    unit.unfinished = query.places[(size_t)(place + places - 1)].unfinished;

    Spelling typed{.word = unit.word, .beginning = unit.unfinished, .once = unit.unfinished, .join = join};
    if (join && query.places[(size_t)place].next != Link::HYPHEN) typed.from = Reading::SPACING;
    if (typed.from > query.loosest) return unit;
    bool free = false;
    countDocuments(typed);
    unit.count = typed.count;
    unit.spellings.push_back(typed);

    if (join) {
      if (!unit.unfinished) addMarks(unit, markedJoins(unit), typed.from);
    } else if (!unit.unfinished || rules.caretReplacements) {
      // A finished word that is nowhere is replaced for free.
      free = !unit.unfinished && unit.count == 0 && query.replaceMissing;
      Reading spaced = free ? Reading::TYPED : Reading::SPACING;
      Reading corrected = free ? Reading::TYPED : Reading::CORRECTED;
      if (spaced <= query.loosest) {
        if (!unit.unfinished) {
          addSplit(unit, spaced, unit.count);
        } else if (query.loosest >= Reading::SPACING && (typedBeginnings == 0 || query.loosest == Reading::CORRECTED)) {
          Spelling finished{.word = unit.word};
          countDocuments(finished);
          addSplit(unit, finished.count == 0 && query.replaceMissing ? Reading::TYPED : Reading::SPACING, finished.count);
          addSplit(unit, Reading::SPACING, typedBeginnings, true);
        }
        if (!unit.unfinished) addMarks(unit, markedForms(unit), spaced);
      }
      if (!unit.unfinished && corrected <= query.loosest) addCorrections(unit, corrected);
    }
    if (!join && unit.unfinished) addCaretCorrections(unit);

    // The closest replacement counts in full, a split or a mark being no edit. For
    // a word that exists, and at the caret, only corrections are compared.
    int32_t nearest = INT32_MAX;
    for (const Spelling& s : unit.spellings) {
      if (s.kind != Kind::CORRECTION && (s.kind == Kind::TYPED || !free)) continue;
      nearest = std::min(nearest, s.edits);
    }
    for (Spelling& s : unit.spellings) {
      for (int32_t e = nearest; e < s.edits; e++) s.discount *= FURTHER_EDIT;
      for (size_t f = 0; f < query.fields.size(); f++) {
        s.scorers.push_back(Similarity(query.fields[f].bm25)
            .getScorer(1.0f, stats[f], Similarity::TermStats{.docFreq = s.docFreq[f]}, !query.fields[f].value));
      }
    }
    return unit;
  }

  static bool allowed(const Spelling& s, Reading reading) {
    return reading >= s.from && !(reading == Reading::SPACING && s.kind == Kind::CORRECTION);
  }

  float price(const Document& doc, size_t field, const Spelling& s, int32_t tf, bool whole) const {
    int64_t length = 0;
    for (const Value& value : valuesOf(doc, query.fields[field])) length += (int64_t)value.size();
    float score = times(query.fields[field].weight * s.discount,
                        s.scorers[field].score((float)tf, SmallFloat::intToByte4((int32_t)length)));
    return s.kind == Kind::TYPED && s.beginning && whole ? times(score, WHOLE_WORD) : score;
  }

  static int32_t changes(const Spelling& s) {
    return s.edits + (s.kind == Kind::SPLIT || s.kind == Kind::MARK ? 1 : 0);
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
      float fieldBest = 0.0f;
      for (const Spelling& s : part.unit->spellings) {
        if (!allowed(s, reading) || s.docFreq[f] == 0) continue;
        int32_t tf = 0;
        bool whole = false;
        for (const Value& value : valuesOf(doc, query.fields[f])) {
          for (const Span& p : findIn(value, s)) {
            tf++;
            whole |= p.whole;
          }
        }
        if (tf == 0) continue;
        float score = price(doc, f, s, s.once ? 1 : tf, whole);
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
    // As dis_max adds its queries.
    part.score = times(1.0f - query.tie, best) + times(query.tie, sum);
    const Spelling& s = *part.spellings[part.field];
    part.changes = changes(s) + part.unit->places - 1;
    return true;
  }

  // The typed distance from the end of a part to the start of the next.
  int32_t typedGap(const Part& a, const Part& b) const {
    return query.places[(size_t)b.unit->place].position
        - query.places[(size_t)(a.unit->place + a.unit->places - 1)].position;
  }

  // How far an occurrence of the next part is from where typing puts it, or -1
  // if both share a word.
  static int32_t displacement(const Occurrence& a, const Occurrence& b, int32_t gap) {
    if (b.first > a.last) return std::abs(b.first - a.last - gap);
    if (b.last < a.first) return std::abs(a.first - b.last - gap);
    return -1;
  }

  float link(const Occurrence& a, const Occurrence& b, int32_t gap) const {
    int32_t c = displacement(a, b, gap);
    if (c < 0 || c > 7) return 0.0f;
    float share = c == 0 ? 1.0f : c == 1 ? 0.5f : c <= 3 ? 0.25f : 0.125f;
    return share * ((a.price + b.price) / 2.0f);
  }

  using Slots = std::vector<std::vector<Occurrence>>;  // by part

  // The best chain in one direction that goes on from occurrence a of part k. A
  // half-typed word is not looked for backwards.
  float bestChain(const std::vector<Part>& parts, const Slots& slots, size_t k, const Occurrence& a,
                  bool backwards, float sum) const {
    float best = sum;
    if (k + 1 == parts.size()) return best;
    for (const Occurrence& b : slots[k + 1]) {
      if (backwards ? b.last >= a.first || b.longer : b.first <= a.last) continue;
      float l = link(a, b, typedGap(parts[k], parts[k + 1]));
      if (l > 0.0f) best = std::max(best, bestChain(parts, slots, k + 1, b, backwards, sum + l));
    }
    return best;
  }

  // The best run of all parts, in order with nothing between, that goes on from
  // occurrence a of part k.
  float bestRun(const std::vector<Part>& parts, const Slots& slots, const Value& value, size_t k,
                const Occurrence& a, bool starts, bool literal, float prices) const {
    if (k + 1 == parts.size()) {
      bool ends = a.last == value.back().position;
      float share = parts.size() > 1 ? 1.0f : 0.0f;
      if (starts) share += 0.25f;
      if (starts && ends && literal) share += 0.25f;
      return times(share, prices);
    }
    float best = 0.0f;
    for (const Occurrence& b : slots[k + 1]) {
      if (b.first <= a.last || displacement(a, b, typedGap(parts[k], parts[k + 1])) != 0) continue;
      best = std::max(best, bestRun(parts, slots, value, k + 1, b, starts, literal && b.literal,
                                    prices + b.price));
    }
    return best;
  }

  float closeness(const Document& doc, Reading reading, const std::vector<Part>& parts) const {
    float best = 0.0f;
    for (size_t f = 0; f < query.fields.size(); f++) {
      float inField = 0.0f;
      for (const Value& value : valuesOf(doc, query.fields[f])) {
        Slots slots(parts.size());
        for (size_t k = 0; k < parts.size(); k++) {
          for (const Spelling& s : parts[k].unit->spellings) {
            if (!allowed(s, reading) || s.docFreq[f] == 0) continue;
            for (const Span& p : findIn(value, s)) {
              bool corrected = s.kind == Kind::CORRECTION;
              slots[k].push_back({p.first, p.last, price(doc, f, s, 1, false), p.whole && !corrected,
                                  parts[k].unit->unfinished && (corrected || !p.whole)});
            }
          }
        }
        for (size_t k = 0; k < parts.size(); k++) {
          for (const Occurrence& a : slots[k]) {
            inField = std::max(inField, bestChain(parts, slots, k, a, false, 0.0f));
            inField = std::max(inField, 0.25f * bestChain(parts, slots, k, a, true, 0.0f));
            if (k > 0) continue;
            bool starts = a.first == value.front().position;
            inField = std::max(inField, bestRun(parts, slots, value, 0, a, starts, a.literal, a.price));
          }
        }
      }
      best = std::max(best, times(query.fields[f].closeness, inField));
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
    if (!best || match.score > best->score || (match.score == best->score && explainsBetter(match, *best))) {
      best = std::move(match);
    }
    best->guarded = guarded;
  }

  bool allRequired() const {
    return query.minMatch == 0 || query.minMatch >= (int32_t)query.places.size();
  }

  // One reading for the document, its factor on the whole.
  void factorOnDocument(const Document& doc, Reading reading, std::vector<Part> parts,
                        std::optional<Match>& best) const {
    float text = 0.0f;
    for (Part& part : parts) {
      if (!scorePart(doc, reading, part)) return;
      text += part.score;
    }
    float bonus = query.closeness > 0.0f ? closeness(doc, reading, parts) : 0.0f;
    keepBest({.score = times(FACTORS[(size_t)reading], text + bonus), .parts = parts,
              .text = text, .bonus = bonus, .guarded = query.omissions > 0 && reading != Reading::CORRECTED}, best);
  }

  // The best reading for each part, its factor on the part.
  void factorOnPlaces(const Document& doc, std::vector<Part> parts, int32_t lacks, std::optional<Match>& best) const {
    float text = 0.0f;
    for (Part& part : parts) {
      std::optional<Part> chosen;
      for (Reading reading : READINGS) {
        if (reading > query.loosest) break;
        if (!scorePart(doc, reading, part)) continue;
        part.score = times(FACTORS[(size_t)reading], part.score);
        if (!chosen || part.score > chosen->score) chosen = part;
      }
      if (!chosen) return;
      part = *chosen;
      text += part.score;
    }
    if (query.omissions == 0) lacks = 0;
    keepBest({.score = times(LACKING[lacks], text), .parts = parts, .text = text, .lacks = lacks}, best);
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
  }

public:
  TypoOracle(std::vector<Document> documents, Query query) : TypoOracle(documents, query, Rules()) {}

  TypoOracle(std::vector<Document> documents, Query query, Rules rules)
      : documents(std::move(documents)), query(std::move(query)), rules(rules) {
    for (const Field& field : this->query.fields) {
      Similarity::FieldStats& s = stats.emplace_back();
      for (const Document& doc : this->documents) {
        s.maxDoc++;
        if (!valuesOf(doc, field).empty()) s.docsWithField++;
        for (const Value& value : valuesOf(doc, field)) {
          s.sumTotalTermFreq += (int64_t)value.size();
          for (const Token& token : value) dictionary.insert(token.text);
        }
      }
    }
    size_t n = this->query.places.size();
    int32_t requestedOmissions = this->query.omissions;
    auto joinsNext = [&](size_t i) {
      return i + 1 < n && this->query.places[i].next != Link::BARRIER
          && this->query.places[i + 1].position == this->query.places[i].position + 1;
    };
    for (size_t i = 0; i < n; i++) {
      if (!this->query.places[i].unfinished) continue;
      const auto& word = this->query.places[i].word;
      Spelling written{.word = word, .beginning = true};
      countDocuments(written);
      typedBeginnings = std::max(typedBeginnings, written.count);
      if (i > 0 && joinsNext(i - 1)) {
        Spelling joined{.word = this->query.places[i - 1].word + word, .beginning = true, .join = true};
        countDocuments(joined);
        typedBeginnings = std::max(typedBeginnings, joined.count);
      }
    }
    // One place is always there. If all of them are, that is no question of enough places.
    int32_t needed = (int32_t)std::ranges::count_if(this->query.places, &Place::needed);
    if (this->query.minMatch > 0) this->query.minMatch = std::max(this->query.minMatch, needed);
    this->query.omissions = std::min(this->query.omissions, (int32_t)n - std::max(needed, 1));
    for (size_t i = 0; i < n; i++) singles.push_back(makeUnit((int32_t)i, 1));
    for (size_t i = 0; i < n; i++) {
      bool neighbors = joinsNext(i);
      joins.push_back(neighbors ? std::optional(makeUnit((int32_t)i, 2)) : std::nullopt);
      if (neighbors && joins.back()->spellings.empty()) joins.back().reset();
    }
    if (this->query.correctAbsentCaret && std::ranges::any_of(singles, [](const Unit& unit) {
          return unit.unfinished && unit.candidates > 0;
        })) this->query.loosest = Reading::CORRECTED;
    if (this->query.omitCaretIfEmpty && requestedOmissions > 0 && matches().empty()) {
      for (auto& place : this->query.places) {
        if (place.caret && place.needed) {
          place.needed = false;
          needed--;
        }
      }
      this->query.omissions = std::min(requestedOmissions, (int32_t)n - std::max(needed, 1));
      omittedCaret = !matches().empty();
    }
  }

  // Parts point into it.
  TypoOracle(const TypoOracle&) = delete;
  TypoOracle& operator=(const TypoOracle&) = delete;

  // What was chosen for a typed word, for the whole index.
  const Unit& word(size_t place) const { return singles[place]; }
  // The same for a typed word and the next one written together, if they may be.
  const std::optional<Unit>& join(size_t place) const { return joins[place]; }
  bool caretWasOmitted() const { return omittedCaret; }

  static float popularityFactor(const Popularity& p, const std::vector<double>& values) {
    double value = 0.0;
    for (double v : values) value = std::max(value, v);
    return (float)(1.0 + p.strength * std::log1p(value) / std::log1p(p.reference));
  }

  std::optional<Match> match(int32_t doc) const {
    const Document& d = documents[(size_t)doc];
    if (d.deleted) return std::nullopt;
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
    best->doc = doc;
    if (query.popularity) best->score = times(best->score, popularityFactor(*query.popularity, d.popularity));
    return best;
  }

  // In document order.
  std::vector<Match> matches() const {
    std::vector<Match> out;
    for (size_t i = 0; i < documents.size(); i++) {
      if (auto m = match((int32_t)i)) out.push_back(*m);
    }
    return out;
  }

  // In the order of the hits. By score, but no document that lacks a place comes
  // before the last guarded one.
  std::vector<Match> ranked() const {
    std::vector<Match> out = matches();
    auto byScore = [](const Match& a, const Match& b) { return a.score > b.score || (a.score == b.score && a.doc < b.doc); };
    std::ranges::sort(out, byScore);
    std::ranges::stable_sort(out, {}, [](const Match& m) { return m.lacks > 0; });
    auto last = std::ranges::find_last_if(out, &Match::guarded).begin();
    std::sort(last == out.end() ? out.begin() : last + 1, out.end(), byScore);
    return out;
  }
};

} // namespace luxir::test
