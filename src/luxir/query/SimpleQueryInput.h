// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace luxir {

struct FirstFoundReading;

// Forgiving end-user query syntax: Lucene SimpleQueryParser's operators plus
// Gmail-style fielded terms (field:value, field:"a phrase", field:(a group)).
//
// An open group extends to the end of the input. Stray closing parentheses and
// unclosed quotes (unless the syntax says otherwise) are extraneous. Mangled
// decorations are literal text. Specials are POSITIONAL: '+' '-' '|' act at
// a clause boundary, and a boundary '|' can be followed by one sign. '*' and
// '~' act as clean trailing suffixes. A quote opens a phrase where a value can
// begin, so can't, say"hi, c++, and a|b are single terms.
//
// The result says what was typed and where, not what it means: which names are
// fields, what a value may be, and what deserves a warning are for the
// lowering that turns units into a query.

struct SourceSpan {  // byte offsets into the input
  size_t start = 0;
  size_t end = 0;
};

struct SimpleQueryNearestField {
  std::string_view name;
  std::string_view term;  // The normalized pattern, including any lead.
  int edits;
  bool protectDigits;
  bool protectFirst;
  std::string_view lead{};  // The part that must match in letter case only.
  int twoFrom = 0;  // The first editable position where two edits may have been spent.

  std::string_view fixedLead() const;
  std::string_view tail() const { return term.substr(fixedLead().size()); }
  bool operator==(const SimpleQueryNearestField&) const = default;
};

struct SimpleQueryUnit {
  enum class Kind : uint8_t {
    WORD, PREFIX, FUZZY,  // foo, foo*, foo~1
    PHRASE,               // "foo bar", "foo bar"~2
    ALL,                  // *:*, or * as the whole input
    GROUP,                // ( ... ) or name:( ... ), followed by its members
    PIPE,                 // the '|' between two units, or several in a row
    TOO_DEEP              // a '(' beyond the depth limit, otherwise ignored
  };
  enum class Sign : uint8_t { NONE, REQUIRED, PROHIBITED };
  enum class Slop : uint8_t { NONE, NUMBER, CLAMPED, MALFORMED };

  struct RangeSyntax {
    enum class Comparison : uint8_t { NONE, GT, GTE, LT, LTE };
    static constexpr size_t NO_SEPARATOR = std::string_view::npos;

    size_t separator = NO_SEPARATOR;  // first unescaped '..', in decoded bytes
    size_t separatorAt = 0;           // its byte offset in the original input
    Comparison comparison = Comparison::NONE;
    bool firstStar = false;
    bool lastStar = false;
  };

  Kind kind;
  Sign sign = Sign::NONE;
  Slop slopSuffix = Slop::NONE;
  bool minusUnlessNamed = false;   // the '-' of -name:foo is a sign only if the name leads to a field
  bool openQuote = false;
  bool quoteCanOpen = false;      // a headless word can be replaced with a phrase here
  int32_t slop = 0;
  std::optional<int32_t> edits{};  // FUZZY: as typed, -1 for overflow, unset for a bare '~'
  size_t members = 0;              // GROUP: how many of the next units are inside
  SourceSpan raw{};                // with sign, name, quotes and suffix
  SourceSpan value{};              // what `text` was read from
  SourceSpan quote{};              // the value including its quote delimiters
  std::string_view head{};         // "name:" before the value, if any
  std::string_view text{};         // the value without escapes
  std::string_view token{};        // WORD, PREFIX, FUZZY: head and text together
  std::string_view suffix{};       // PREFIX, FUZZY: what follows them, '*' or '~1'
  RangeSyntax tokenRange{};
  RangeSyntax valueRange{};       // when a name precedes the value
  // A qualifier that claimed whitespace. The menu uses the joined bytes up to the caret.
  std::optional<std::string_view> joinedPrefix{};
  bool joinedBeginning = false;
  std::span<const SimpleQueryNearestField> joinedNearest{};
  const FirstFoundReading* nearestReading = nullptr;

  std::string_view name() const { return head.substr(0, head.size() - !head.empty()); }
};

// Groups nest one less deep, inside the top level.  Parentheses beyond that are
// extraneous characters.
inline constexpr int SIMPLE_QUERY_LEVELS = 64;

struct SimpleQueryInput {
  struct Caret {
    size_t unit;    // index into units
    size_t offset;  // unescaped bytes from the start of a WORD's token or a PHRASE's text
  };

  std::string_view raw;
  std::vector<SimpleQueryUnit> units;  // in input order
  std::optional<Caret> caret;
};

struct SimpleQuerySyntax {
  // An opening quote without a partner opens a phrase that goes to the end of
  // the input, and a '-' before a digit or a dot followed by a digit, or at the
  // very beginning, belongs to the plain word after it. Otherwise the quote is
  // an extraneous character, and the '-' a sign.
  bool searchBox = false;
};

// Whether a request can define this name: name:value can be typed as it stands,
// without escapes, and it is no pattern.
bool typeableName(std::string_view name);
bool canQuoteTypedValue(std::string_view value);
std::string quoteTypedValue(std::string_view value);

// Size in decoded bytes of what was typed before the caret in the value.
size_t typedValuePrefixBytes(std::string_view raw);

// Strings in the result refer to q where they can and to `arena` where escapes
// had to be removed. The caret is a byte offset into q.
SimpleQueryInput parseSimpleQueryInput(std::string_view q, std::pmr::memory_resource& arena,
                                       SimpleQuerySyntax syntax = {}, std::optional<size_t> caret = {});

} // namespace luxir
