// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "Query.h"

namespace luxir {

// How freely a document's words are read, and what that costs its score. A
// document takes the reading that gives it the best score.
enum class Reading : uint8_t {
  TYPED,      // the words as typed
  SPACING,    // spaces, hyphens, apostrophes and points may differ
  CORRECTED,  // letters may differ as well
};
inline constexpr Reading READINGS[] = {Reading::TYPED, Reading::SPACING, Reading::CORRECTED};
inline constexpr float READING_FACTORS[] = {1.0f, 0.5f, 0.2f};

// Words as they were typed, and the fields to look for them. The places are what
// can be there or be missing; the words say what each group of fields has for
// them. Analyzers divide the same text differently, so a word covers one place or
// some neighboring ones: wi-fi is two places if one field splits it, and one word
// over both in a field that does not.
struct TypedWords {
  // What stands between a place and the next one. Nothing joins across a
  // barrier: a sign, a pipe, a group, a field name, a quote.
  enum class Link : uint8_t { SPACE, MARK, BARRIER };

  // Whether what stands between two pieces of text is a hyphen, an apostrophe or
  // a point, alone. The point of a number like 3.5 is none.
  static bool isMark(std::string_view between, std::string_view before, std::string_view after);

  struct Place {
    Link next = Link::SPACE;

    bool operator==(const Place&) const = default;
  };

  struct Word {
    enum class Kind : uint8_t {
      TYPED,
      JOIN,   // two neighbors written together
      VALUE,  // of a string or an id, or not to be changed: found only as it is
    };

    std::string_view form;  // as it is indexed
    int32_t group = 0;
    int32_t first = 0;
    int32_t places = 1;
    Kind kind = Kind::TYPED;
    int32_t mark = 0;       // JOIN: bytes of the form before a mark between the two, 0 for no mark

    int32_t end() const { return first + places; }
    auto operator<=>(const Word&) const = default;
  };

  // Fields with equal analysis are one group. A field of strings or ids has
  // values only. Fields that no segment has, and those whose terms are not text
  // (numbers, vectors), have no spelling of any word.
  struct Field {
    std::string_view name;
    float weight = 1.0f;
    int32_t group = 0;

    bool operator==(const Field&) const = default;
  };

  struct Rules {
    // Letters from which a word may have one and two edits, exactly. Unset: 5
    // and 9, and 4 and 7 for a term that is `common` times as frequent as the
    // typed word, which any term is if the word is nowhere.
    std::optional<std::pair<int32_t, int32_t>> lengths = {};
    int64_t common = 10;
    // A word in more than max(splitCount, documents / splitShare) documents is
    // not split: that costs most, and changes nothing.
    int64_t splitCount = 1000;
    int64_t splitShare = 800;
    // Of the documents with the rarer half of a split at most about as many are
    // read, evenly spread: a sixteenth of them first, then a quarter, then all, until
    // it is certain which split most documents have. If it never is, the estimates
    // decide. So a split is exact unless both halves are in more documents.
    int64_t splitSample = 32768;
    Reading loosest = Reading::CORRECTED;
    // A word that is nowhere is replaced at no cost, in every reading. Without
    // this and with TYPED the loosest one, documents have the words as typed.
    bool replaceMissing = true;

    bool operator==(const Rules&) const = default;
  };

  std::span<const Place> places;
  std::span<const Field> fields;
  // In any order. A group has at most one word of a kind over the same places,
  // and none where its analysis drops the text.
  std::span<const Word> words;
  Rules rules = {};

  bool operator==(const TypedWords& other) const {
    return std::ranges::equal(places, other.places) && std::ranges::equal(fields, other.fields)
        && std::ranges::equal(words, other.words) && rules == other.rules;
  }
};

// A term that stands for a typed word, or for two of them written together, in
// the fields of one group.
struct Spelling {
  enum class Kind : uint8_t {
    TYPED,
    SPLIT,       // two words, the second right behind the first
    MARK,        // with one more hyphen, apostrophe or point, or without any
    CORRECTION,  // with other letters
  };

  // What is known of the documents of a field.
  enum class Presence : uint8_t {
    ABSENT,  // none has it
    SEEN,
    UNSEEN,  // SPLIT: some may, but none of those that were read
  };

  std::string_view term;
  std::string_view second = {};  // SPLIT: the other half
  int32_t group = 0;
  Kind kind = Kind::TYPED;
  uint8_t readings = 0;   // the ones that allow it, one bit each
  int32_t edits = 0;
  float discount = 1.0f;  // for being further away than the closest replacement
  int64_t count = 0;      // for choosing: documents in the field that has it in most
  // By field, 0 for those of other groups. Estimated for a common split, and 0
  // where it is unseen.
  std::span<const int64_t> docFreq = {};
  std::span<const bool> unseen = {};  // SPLIT: by field

  Presence in(size_t field) const {
    return docFreq[field] > 0 ? Presence::SEEN
        : !unseen.empty() && unseen[field] ? Presence::UNSEEN : Presence::ABSENT;
  }
  bool allowedIn(Reading reading) const { return readings >> (int)reading & 1; }
  // SPLIT: finds the documents. Its scorers are of the class PhraseQuery::Scorer.
  Query::Weight& phrase(Query::Context& context, std::string_view field) const;
};

// The spellings of typed words, chosen once for a whole reader: every segment,
// and hits, counts and facets, have to use the same ones, and the counts that
// decide are known only after the last segment. Counts include deleted
// documents, as document frequencies do.
//
// Each group of fields has the spellings that its own terms offer. Whether a
// word is anywhere, how often, and how far its closest replacement is, are
// facts about the word in all groups.
//
// Plain data that points only into the pool it was made in. It depends on the
// terms and frequencies of the segments, so on the reader's core, and on
// everything in TypedWords but the weights.
struct Spellings {
  // Corrections a word keeps in each group.
  static constexpr size_t MAX_CORRECTIONS = 64;

  // What covers the same neighboring places, in all groups.
  struct Edge {
    int32_t first = 0;
    int32_t places = 1;
    int64_t count = 0;       // as written in TypedWords
    int64_t candidates = 0;  // corrections there were before the best were kept
    // Group by group the word as written, also if it is nowhere, then its split,
    // then marks, then corrections from the best to the worst. All of the others
    // are somewhere.
    std::span<const Spelling> spellings = {};
    // By field, what every correction scores with: the largest frequency among
    // them and the typed word. A misspelling is rare, and must not outscore the
    // word for it.
    std::span<const int64_t> correctionDocFreq = {};

    int32_t end() const { return first + places; }
    // An unseen split counts as rare.
    int64_t scoredDocFreq(const Spelling& spelling, size_t field) const {
      return spelling.kind == Spelling::Kind::CORRECTION ? correctionDocFreq[field]
          : spelling.in(field) == Spelling::Presence::UNSEEN ? 1 : spelling.docFreq[field];
    }
  };

  // By the last place they cover, then by the first, from the last to the first.
  // None for a join that no reading allows.
  std::span<const Edge> edges = {};

  // Uses the request's allowance for examined dictionary terms. A word whose
  // search it ends has no corrections, rather than some that depend on the
  // order of the segments, and the request a warning.
  static const Spellings& choose(Query::Context& context, const TypedWords& typed);
};

} // namespace luxir
