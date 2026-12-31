// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "Query.h"
#include "luxir/query/PhraseRow.h"

namespace luxir {

struct SpellingChoice;
class MultiTermQuery;
class PhraseQuery;
struct CountedSplit;

struct TypedSynonym {
  int32_t group;
  int32_t first;
  int32_t end;
  std::span<const std::string_view> source;
  std::span<const std::string_view> target;
  std::span<const int32_t> positions;
  double weight;
  std::string_view entryLabel = {};  // resolved explain only

  bool operator==(const TypedSynonym& other) const {
    return group == other.group && first == other.first && end == other.end && weight == other.weight
        && std::ranges::equal(source, other.source) && std::ranges::equal(target, other.target)
        && std::ranges::equal(positions, other.positions);
  }
};

struct TypedSynonyms {
  uint64_t identity;
  std::span<const bool> enabled;  // by field
  std::span<const TypedSynonym> targets;

  bool operator==(const TypedSynonyms& other) const {
    return identity == other.identity && std::ranges::equal(enabled, other.enabled)
        && std::ranges::equal(targets, other.targets);
  }
};

// How freely a document's words are read, and what that costs its score. A
// document takes the reading that gives it the best score.
enum class Reading : uint8_t {
  TYPED,      // the words as typed
  SPACING,    // spaces, hyphens, apostrophes and points may differ
  CORRECTED,  // letters may differ as well
};
inline constexpr Reading READINGS[] = {Reading::TYPED, Reading::SPACING, Reading::CORRECTED};

// Words as they were typed, and the fields to look for them. The places are what
// can be there or be missing; the words say what each group of fields has for
// them. Analyzers divide the same text differently, so a word covers one place or
// some neighboring ones: wi-fi is two places if one field splits it, and one word
// over both in a field that does not.
struct TypedWords {
  // What stands between a place and the next one. Nothing joins across a
  // barrier: a sign, a pipe, a group, a field name, a quote. A point is a mark
  // that is inside one word: c.e is that word, or else the words c and e.
  enum class Link : uint8_t { SPACE, MARK, BARRIER, POINT };

  // Whether what stands between two pieces of text is a hyphen, an apostrophe,
  // a point outside a decimal, or a comma that groups thousands.
  static bool isMark(std::string_view between, std::string_view before, std::string_view after);

  // The letters of a word, or none if anything in it is not a letter of a script with
  // case. Only those are written as initials.
  static std::vector<std::string_view> casedLetters(std::string_view word);

  struct Place {
    Link next = Link::SPACE;
    bool needed : 1 = false;  // must match even in a query that allows places to be missing
    // Not needed where its neighbors stand side by side: "romeo and juliet" is also met by
    // "romeo juliet". It has two, and they are not such places themselves.
    bool between : 1 = false;

    bool operator==(const Place&) const = default;
  };

  struct Word {
    enum class Kind : uint8_t {
      TYPED,
      JOIN,   // two neighbors written together, or three and more single letters
      VALUE,  // of a string or an id, or not to be changed: found only as it is
    };

    std::string_view form;  // as it is indexed
    int32_t group = 0;
    int32_t first = 0;
    int32_t places = 1;
    Kind kind = Kind::TYPED;
    int32_t mark = 0;       // JOIN: bytes of the form before a mark between the two, 0 for no mark
    bool unfinished = false;
    bool noEdit = false;    // its letters stay as they are
    bool strict = false;    // only the typed form or its exact completions

    int32_t end() const { return first + places; }
    // One of the single letters from each place.
    bool joinsLetters() const { return kind == Kind::JOIN && places > 2 && casedLetters(form).size() == (size_t)places; }
    auto operator<=>(const Word&) const = default;
  };

  // Fields with equal analysis are one group. A field of strings or ids has
  // values only. Fields that no segment has, and those whose terms are not text
  // (numbers, vectors), have no spelling of any word.
  struct Field {
    static constexpr float DEFAULT_PREFIX_LENGTH_WEIGHT = 0.5f;
    std::string_view name;
    float weight = 1.0f;
    int32_t group = 0;
    bool adaptivePrefixLength = false;  // the single unfinished word as typed, with popularity and norms
    float prefixLengthWeight = DEFAULT_PREFIX_LENGTH_WEIGHT;

    bool operator==(const Field&) const = default;
  };

  enum class NoEdits : uint8_t { NONE = 0, DIGITS = 1, DIGIT_WORDS = 2, FIRST_LETTER = 4 };

  struct Corrections {
    // Letters from which a word may have one and two edits, exactly. Unset: 5
    // and 9, and 4 and 7 for a term that is `common` times as frequent as the
    // typed word, which any term is if the word is nowhere.
    std::optional<std::pair<int32_t, int32_t>> lengths = {};
    NoEdits noEdits = NoEdits::NONE;
    bool off = false;
    bool spacingOff = false;

    auto operator<=>(const Corrections&) const = default;
  };

  struct Factors {
    static constexpr double DEFAULT_SPACING = 0.5;
    static constexpr double DEFAULT_TYPOS = 0.2;
    static constexpr double DEFAULT_MISSING = 0.1;
    static constexpr float DEFAULT_WHOLE_WORD = 1.1f;
    // For each word that a document lacks between its neighbors (see Place::between), if all words are
    // asked for. Without the word a text is shorter, and that must not make it the better one.
    static constexpr float ONLY_NEIGHBORS = 0.96f;

    std::array<float, std::size(READINGS)> readings{1.0f, (float)DEFAULT_SPACING, (float)DEFAULT_TYPOS};
    std::array<float, 3> omissions{1.0f, (float)DEFAULT_MISSING, (float)(DEFAULT_MISSING * DEFAULT_MISSING)};
    float wholeWord = DEFAULT_WHOLE_WORD;
    float synonyms = 1.0f;

    bool operator==(const Factors&) const = default;
  };

  struct Rules {
    Corrections corrections = {};  // of every group, unless they differ
    int64_t common = 10;
    // A word in more than max(splitCount, documents / splitShare) documents is
    // not split: that costs most, and changes nothing.
    int64_t splitCount = 1000;
    int64_t splitShare = 800;
    // Two very common halves can bury a rare typed word. A field that has both in more than
    // max(splitCount, live documents / commonSplitShare) gets the split only if some field has
    // the pair in commonSplitRatio times the word's live frequency. No other field gets it either
    // if both have fewer than commonSplitLetters letters: "isa" is not every title with "is a".
    int64_t commonSplitShare = 20;
    int64_t commonSplitRatio = 1000;
    int64_t commonSplitLetters = 3;
    // The same for the first word and the beginning of the second. There all documents count
    // that have a word beginning with what was typed.
    int64_t begunSplitCount = 10;
    int64_t begunSplitShare = 20000;
    // Of the documents with the rarer half of a split at most about as many are
    // read, evenly spread: a sixteenth of them first, then a quarter, then all, until
    // it is certain which split most documents have, and that chance does not explain
    // it. If it never is, the estimates decide. So a split is exact unless both halves
    // are in more documents. If the second one is unfinished, those with the first are
    // read like that, or once all with a completion if these are not more (see Spellings).
    int64_t splitSample = 32768;
    // To find likely corrections, about as many documents of pairs are read for all words
    // together. Those of the words behind keep their price then. Texts that people type
    // read a third of it at most; a pasted one of 100 frequent words would read far more.
    int64_t likelyReads = 1024 * 1024;
    // Many documents can lack the one rare word of a text and have its everyday words, those in
    // more than max(everydayCount, documents / everydayShare) documents of a field. Reading where
    // these stand costs most and says little, so without another word a field has no closeness there.
    int64_t everydayCount = 10000;
    int64_t everydayShare = 20;
    // CORRECTED also splits the unfinished word where its beginning is somewhere,
    // even if letters may not change.
    Reading loosest = Reading::CORRECTED;
    // A word that is nowhere is replaced at no cost, in every reading. Without
    // this and with TYPED the loosest one, documents have the words as typed.
    bool replaceMissing = true;
    bool correctBeginnings = true;  // of the unfinished word, not only the whole
    // No document has the words as typed, with free replacements and other spacing at most.
    // Then a correction of a finished word is free if it is likely (see Spellings).
    bool likelyFree = false;
    Factors factors = {};

    bool operator==(const Rules&) const = default;
  };

  std::span<const Place> places;
  std::span<const Field> fields;
  // In any order. A group has at most one word of a kind over the same places,
  // and none where its analysis drops the text.
  std::span<const Word> words;
  Rules rules = {};
  // Indexed by analysis group when the fields override the query's rules.
  std::span<const Corrections> groupCorrections = {};
  const TypedSynonyms* synonyms = nullptr;

  const Corrections& corrections(size_t group) const {
    return groupCorrections.empty() ? rules.corrections : groupCorrections[group];
  }

  bool operator==(const TypedWords& other) const {
    return std::ranges::equal(places, other.places) && std::ranges::equal(fields, other.fields)
        && std::ranges::equal(words, other.words) && rules == other.rules
        && std::ranges::equal(groupCorrections, other.groupCorrections) && sameSynonyms(other);
  }

  bool sameSynonyms(const TypedWords& other) const {
    return synonyms == other.synonyms || (synonyms && other.synonyms && *synonyms == *other.synonyms);
  }
};

// A term that stands for a typed word, or for two of them written together, in
// the fields of one group.
struct Spelling {
  enum class Kind : uint8_t {
    TYPED,
    SPLIT,       // two words, the second right behind the first, or a row of single letters
    MARK,        // with one more hyphen, apostrophe or point, or without any
    CORRECTION,  // with other letters
    COMPLETION,  // every term starting with the written form
    NEIGHBORS,   // nothing, where the word before stands directly in front of the one behind
    SYNONYM,
  };

  // What is known of the documents of a field.
  enum class Presence : uint8_t {
    ABSENT,  // none has it
    SEEN,
    UNSEEN,  // SPLIT: some may, but none of those that were read
  };

  // Words of which the text has one directly in front, or directly behind: another typed word,
  // and what else can stand for that.
  struct Neighbors {
    std::span<const std::string_view> before = {}, behind = {};

    bool any() const { return !before.empty() || !behind.empty(); }
    bool operator==(const Neighbors& other) const {
      return std::ranges::equal(before, other.before) && std::ranges::equal(behind, other.behind);
    }
  };

  std::string_view term;         // begun NEIGHBORS: the word before
  std::string_view second = {};  // SPLIT: the other half, begun NEIGHBORS: how the word behind begins
  std::span<const std::string_view> inner = {};
  std::span<const int32_t> positions = {};  // relative to the first term, empty when consecutive
  // SPLIT: found only where it touches them, if there are any. NEIGHBORS: that touch each other.
  Neighbors beside = {};
  int32_t group = 0;
  Kind kind = Kind::TYPED;
  Reading from = Reading::TYPED;  // The strongest reading that allows it.
  int32_t edits = 0;    // of letters
  // Spaces and marks that differ: 1 for a split, a mark, two words written together, or a word
  // that is missing between its neighbors.
  int32_t spacing = 0;
  bool atCaret = false;
  float discount = 1.0f;  // for being further away than the closest replacement
  int64_t count = 0;      // for choosing: documents in the field that has it in most
  // By field, 0 for those of other groups. Where it is not 0, what the score takes as
  // the frequency can be raised: that of a split, and of the forms of a lone beginning
  // with a mark. Of NEIGHBORS, which have no price, no more than how many it can be.
  std::span<const int64_t> docFreq = {};
  // Indexed frequencies of the exact word, for a typed completion with adaptive length weight.
  std::span<const int64_t> wholeDocFreq = {};
  std::span<const bool> unseen = {};  // SPLIT: by field
  std::span<MultiTermQuery* const> prefixes = {};  // COMPLETION: admitted unions by field

  bool begun = false;  // SPLIT, NEIGHBORS: the second word is unfinished
  // SPLIT, begun NEIGHBORS: what was found, by field, for a row only beside its neighbor.
  std::span<const CountedSplit> counted = {};
  std::span<const std::string_view> synonymSource = {};

  Presence in(size_t field) const {
    return !unseen.empty() && unseen[field] ? Presence::UNSEEN
        : docFreq[field] > 0 ? Presence::SEEN : Presence::ABSENT;
  }
  bool allowedIn(Reading reading) const { return from <= reading; }

  // The phrase itself, without its optional neighbors.
  PhraseRow row() const { return {term, second, inner, positions}; }
  bool phraseTerms() const { return kind == Kind::SPLIT || (kind == Kind::SYNONYM && !second.empty()); }
  // SPLIT, NEIGHBORS: what may stand at each position of the text, with the neighbors.
  struct Slots {
    std::span<const std::span<const std::string_view>> words;
    std::span<const int32_t> positions;
  };
  Slots slots(MemPool& pool) const;
  // SPLIT, NEIGHBORS: finds the documents, if it is not begun.
  PhraseQuery& query(Query::Context& context, std::string_view field) const;
};

// The spellings of typed words, chosen once for a whole reader: every segment,
// and hits, counts and facets, have to use the same ones. Spelling decisions use
// live counts over the reader. BM25 keeps its raw term and field statistics.
//
// Each group of fields has the spellings that its own terms offer. Whether a
// word is anywhere, how often, and how far its closest replacement is, are
// facts about the word in all groups.
//
// A word that is somewhere is not split into two that stand next to each other
// more rarely than by chance. With the words of a field strewn at random over its
// N documents, about
//   E = D * (1 - exp(-P / D)),  P = A * B / T * (T - N) / T
// of them would have the two, where A and B are the occurrences of each, T is
// those of all words, of which N have none behind them, and D the documents that
// have the rarer one. These are totals over the reader. A field in which n
// documents have the two has no such split if
//   sqrt(n + 1) + 3 < sqrt(E),
// a distance that small numbers do not reach by accident. If the rarer word is in
// more than splitSample documents, that is decided by the largest sample and not by
// all of them: n is of it, and E in proportion. A merge can change the sample. How many
// documents have a completion of an unfinished second word is not known without reading them, so
// the documents of the first word are sampled, even if it is the more frequent one. If the
// completions, added up with deleted documents, are in no more than splitSample, all of them are
// read, and n and E are of all documents.
// Letters that begin the words of more than a few documents are hardly the first ones of two
// words: "hasan" is not the beginning of "has an...". It costs too much to count and read
// all completions of the second half for that. At some later letter two words written together
// begin nothing anymore, and once finished they are split by the rule above alone.
// A word that is nowhere has to be something else, however rarely the two stand next to
// each other. Its split is free if it either beats every kept one-edit correction or has the
// pair in its best field at least ten times as often as chance predicts. One that beats them is
// the nearest spelling, and they cost an edit more. Not if that field has no such split by the test
// above: "inand" is "in and" or "inland", both free, and the documents decide.
//
// Rules::likelyFree is about words that are somewhere and still wrong, as in "harry poter".
// The correction of such a word is likely if some field has it beside a neighbor, as that
// is typed, in at least ten times as many documents as any field has the word itself beside
// one, and in at least ten times as many as chance predicts. If both words are in more than a
// sixteenth of splitSample documents, a sample of so many comes first and rules out what it does
// not speak for. Where the largest sample does not have all documents either, ten of it must have
// the correction. A pair that has too few by the test above for what it needs is not read on: beside
// "the" ten times chance is every second document. Alone its frequency says less: many right words
// are ten times as rare as one that is a letter away.
//
// A finished split of a word that is somewhere is not searched in the fields in which both halves
// clear the commonSplitShare threshold: "asan" is not every text with "as an". The others keep it:
// "oldman" finds a title with "old man", however common the two are in descriptions. Not if both
// halves have fewer than commonSplitLetters letters: a short field seldom has "is" and "a" in so
// many documents, yet the pair says as little there. Whether a space is missing, and where, is
// about the word: there all fields count. All fields keep the split if one of them has the pair in
// commonSplitRatio times as many live documents as the word.
// None of this holds while the word is typed: "thema" is more often the beginning of "the matrix"
// than a word. Above the sample limit the first sample can rule out that the ratio is reached, as
// for likely corrections. The common fields then count by that sample.
// Where all documents fit, only exact counts or bounds decide. Larger pairs use estimates,
// which can change with the layout of the segments. A refused winner has no runner-up.
//
// Initials are often typed together. A word of two or three letters is also read as a row
// of single letters, "cs lewis" as "c s lewis", where the row stands directly beside a
// typed neighbor, with the marks or the correction that the neighbor may have: a row beside
// one that costs as a correction is one too. It can be anywhere if nothing else was typed, or
// as long as the word behind it is unfinished. That is a change of spacing at its usual price,
// however rare the row is; a small sample is enough for its frequency. A word in more than ten
// times the documents of one that can be split is not read so: "of" and "us" are in too many
// texts. Nor is a row if all that has to stand there, letters and neighbor, is in more than 25
// times as many. What is too frequent to be looked for anywhere can still be found beside a
// neighbor. The documents of a row and of a row beside a neighbor do not depend on the text, so the
// filter cache keeps them for other requests, too. A row that is not beside its neighbor in any is
// left out. That only saves time: what it matches and its price are the same without them.
//
// A word that may be missing between its neighbors (TypedWords::Place::between) is met where a
// form of the word before stands directly in front of one of the word behind, in one field. The
// forms are the typed ones, those with other marks and the corrections, each in the readings that
// allow it. If only the beginning of the word behind is typed yet, what begins so counts behind the
// word before as that was typed, from two letters on: with one, nearly any word would do.
//
// Rows, neighbors and likely corrections depend on the text around a word. The rest depends on
// the word alone, so a word that is repeated, and the next step of a list, take it over.
//
// Known loss: "thename", which is in 2 documents, is not split into "the name",
// which is in 59,109, because by chance it would be in 76,440. Letting a split
// pass that is in many times the documents of the word would not tell such cases
// apart: some that are meant are in 30 times as many, some that are not in 150.
// So it is with an unfinished second word if all documents with a completion are read. If
// these are a few more than splitSample, a sample of the first word decides, which is often too
// small to see that chance would give more. The same pair is then a split.
//
// Plain data that points into the pool it was made in, and into what the query
// cache has for the request. It depends on the terms, raw frequencies and live
// documents of the reader and on everything in TypedWords but the weights.
struct Spellings {
  // Corrections a word keeps in each group.
  static constexpr size_t MAX_CORRECTIONS = 64;

  // How many live documents have something, as far as that is known.
  struct Bounds {
    int64_t lower = 0, upper = 0;
  };

  // What has been counted of terms so far depends on the other words of the text, and on what
  // the query cache had. What the dictionaries say does not, and is what an estimate may go by.
  struct Known : Bounds {
    Bounds stated = {};
  };

  struct TermPresence : Known {
    const TypedWords::Word* word = nullptr;
  };

  struct Presence : Known {
    std::span<MultiTermQuery* const> beginnings = {};
    std::span<TermPresence* const> terms = {};
  };

  // A short word as a row of single letters, wherever those stand.
  struct Initials {
    Spelling row;
    std::span<const int64_t> rarest;  // documents that have its rarest letter, by field
    // Of the row, for all steps, once the first one has counted it.
    static constexpr int64_t UNCOUNTED = -1;
    std::span<int64_t> docFreq;
    std::span<CountedSplit> counted;
    std::span<bool> found;  // all documents
    // Beside a neighbor in a field, where all documents are known. For all steps, too.
    struct Beside {
      Spelling::Neighbors neighbor;
      size_t field;
      CountedSplit& counted;
      const Beside* next;
    };
    const Beside** beside;
  };

  // What covers the same neighboring places, in all groups.
  struct Edge {
    int32_t first = 0;
    int32_t places = 1;
    int64_t candidates = 0;  // corrections there were before the best were kept
    // Group by group the word as written, also if it is nowhere, then its split,
    // then marks, the kept corrections, rows of its letters, and its neighbors without it. All
    // of the others are somewhere.
    std::span<const Spelling> spellings = {};
    // The shared price per field for whole corrections, including corrected
    // beginnings when the place was absent.
    std::span<const int64_t> correctionDocFreq = {};
    std::span<const Initials> initials = {};  // of the groups that can have rows

    int32_t end() const { return first + places; }
    static bool sharesCorrectionPrice(const Spelling& s) {
      return s.edits > 0 && (s.kind == Spelling::Kind::CORRECTION || s.from == Reading::TYPED);
    }
    // An unseen split has a minimum scoring frequency of one.
    int64_t scoredDocFreq(const Spelling& spelling, size_t field) const {
      if (sharesCorrectionPrice(spelling)) return correctionDocFreq[field];
      return spelling.in(field) == Spelling::Presence::UNSEEN ? std::max<int64_t>(1, spelling.docFreq[field])
                                                            : spelling.docFreq[field];
    }
  };

  // By the last place they cover, then by the first, from the last to the first.
  // None for a join that no reading allows.
  std::span<const Edge> edges = {};
  // The same without what depends on the text around, for the next step of a list.
  std::span<const Edge> ofWords = {};
  // The second reading spans points and keeps its own presence.
  std::span<std::array<Presence, 2>> present = {};
  bool completionLimited = false;

  struct SynonymOffer {
    int32_t first;
    int32_t end;
    Spelling spelling;
  };
  std::span<const SynonymOffer> synonyms = {};

  // Uses the request's allowance for examined dictionary terms. A word whose
  // search it ends has no corrections, rather than some that depend on the
  // order of the segments, and the request a warning.
  // Given a list's choice, it takes that or extends it if the typed words still
  // agree, and typed and its backing data must live in the request pool.
  static const Spellings& choose(Query::Context& context, const TypedWords& typed, SpellingChoice* choice = nullptr);
};

// The list's choice for one query, in the request pool. Lists of one request can
// run at the same time on one segment, so sharing belongs to the list, never to a
// request and segment. Only serial planning accesses this data. The typed words and
// spellings already live in the request pool. As all steps of the list use it,
// what it takes is charged and reported to what stays with the list.
struct SpellingChoice {
  MultiTermBudget& budget;
  ExecutionWarnings& warnings;
  const TypedWords* typed = nullptr;
  const Spellings* spellings = nullptr;
  const IndexReader* reader = nullptr;
  SpellingChoice* next = nullptr;  // for the next typo query of the same text

  // Whether it was made for these words, whatever the loosest reading of either, and
  // whether or not likely corrections are free.
  bool isFor(const TypedWords& words) const;
};

} // namespace luxir
