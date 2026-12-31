// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>

#include "luxir/query/FieldResolver.h"
#include "luxir/query/Spellings.h"
#include "luxir/query/Synonyms.h"

namespace luxir {

struct TypedLayout;

// What was typed for some fields, one unit after the other, as the words that a
// TypoQuery looks for. Each unit is analyzed once for every group of fields with
// equal analysis. A place begins where a word of any group of text fields begins,
// so wi-fi is two places if one group splits it. A point inside a word is read as
// a hyphen as well, by the fields that split at one: c.e is one word over two
// places, and the words c and e.
struct TypedText {
  struct Unit {
    std::string_view text;  // without syntax: wi-fi, not +wi-fi or "wi-fi"
    bool barrier = false;   // nothing joins it with the unit after it
    bool needed = false;    // no document may lack it
    bool literal = false;   // none of its words is optional between its neighbors
    size_t caret = 0;       // byte offset into text, 0 when all its words are finished
  };

  // A strict unit's positional reading, from the same tokens as its places.
  struct Phrase {
    std::span<const std::string_view> terms;
    std::span<const int32_t> positions;
    bool unfinished = false;
  };

  // What a unit has become in the shared places.
  struct Result {
    int32_t first = 0;
    int32_t places = 0;
    bool apart = false;  // its tokens overlap, so it needs a query of its own
  };

  // Original source order, including silent units between the retained units.
  // Without a unit ordinal this is a silent input whose increments still count.
  struct Source {
    std::string_view text;
    int32_t unit = -1;
    bool breakBefore = false;
    bool pipe = false;
  };

  TypedWords words;  // with the rules that are usual
  std::span<const Result> units;
  const TypedLayout* layout = nullptr;
  std::span<const Phrase> phrase = {};  // by analysis group, for the strict unit
  std::span<const SynonymMatch> synonymMatches = {};
};

struct FieldTypoPolicy {
  TypedWords::Corrections corrections;
  std::span<const std::string_view> noEditWords = {};
};

struct FieldTypoOptions {
  FieldTypoPolicy defaults;
  std::optional<bool> spacing;
  bool instant;

  bool edits(const api::Typos* typos) const {
    return !(typos ? typos->off : defaults.corrections.off);
  }
  bool spaces(const api::Typos* typos, std::optional<bool> fieldSpacing) const {
    return fieldSpacing.value_or(spacing.value_or(instant || edits(typos)));
  }

  FieldTypoPolicy resolve(const api::Typos* typos, std::optional<bool> fieldSpacing, std::string_view query) const;
};

// With fieldDefaults, group the fields by analysis and effective typo settings.
// Without it, every group uses the same typo settings.
// With noEditAtCaret the letters of the word at the caret stay in every field, also where
// that word is finished.
// optionalBetween has words that may be missing between their neighbors.
// quoted is the ordinal of the one unit that uses strict words.
// named analyzes text instead of the analyzers of the fields, if there is one.
// With synonyms, also match sources against the original words of each group.
// The result is in the arena.
TypedText readTypedText(std::span<const TypedText::Unit> units, std::span<const ResolvedWeightedField> fields,
                        const Analyzer* named, FieldResolver& resolver, std::pmr::memory_resource& arena,
                        std::span<const TypedText::Source> source = {},
                        std::span<const std::string_view> noEditWords = {}, bool noEditAtCaret = false,
                        bool spacing = true, const FieldTypoOptions* fieldDefaults = nullptr,
                        std::span<const std::string_view> optionalBetween = {}, std::optional<size_t> quoted = {},
                        const Synonyms* synonyms = nullptr);

} // namespace luxir
