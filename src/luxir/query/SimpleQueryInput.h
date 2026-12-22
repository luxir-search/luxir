// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory_resource>
#include <optional>
#include <string_view>
#include <vector>

namespace luxir {

// Forgiving end-user query syntax: Lucene SimpleQueryParser's operators plus
// Gmail-style fielded terms (field:value, field:"a phrase").
//
// Every input reads as something: unbalanced quotes and parentheses are
// extraneous characters, mangled decorations are literal text.  Specials are
// POSITIONAL: '+' '-' '|' act only at a clause boundary, '*' and '~' only as
// clean trailing suffixes, and a quote opens a phrase only where a value can
// begin (a boundary, after one leading sign, or right after name:) - so can't,
// say"hi, c++, and a|b are single terms.
//
// The result says what was typed and where, not what it means: which names are
// fields, what a value may be, and what deserves a warning are for the
// lowering that turns units into a query.

struct SourceSpan {  // byte offsets into the input
  size_t start = 0;
  size_t end = 0;
};

struct SimpleQueryUnit {
  enum class Kind : uint8_t {
    WORD, PREFIX, FUZZY,  // foo, foo*, foo~1
    PHRASE,               // "foo bar", "foo bar"~2
    ALL,                  // *:*, or * as the whole input
    GROUP,                // ( ... ), followed by its members
    PIPE,                 // the '|' between two units
    TOO_DEEP              // a '(' beyond the depth limit, otherwise ignored
  };
  enum class Sign : uint8_t { NONE, REQUIRED, PROHIBITED };
  enum class Slop : uint8_t { NONE, NUMBER, CLAMPED, MALFORMED };

  Kind kind;
  Sign sign = Sign::NONE;
  Slop slopSuffix = Slop::NONE;
  int32_t slop = 0;
  std::optional<int32_t> edits{};  // FUZZY: as typed; unset for a bare '~'
  size_t members = 0;              // GROUP: how many of the next units are inside
  SourceSpan raw{};                // with sign, name, quotes and suffix
  SourceSpan value{};              // what `text` was read from
  std::string_view head{};         // "name:" before the value, if any
  std::string_view text{};         // the value without escapes
  std::string_view token{};        // WORD, PREFIX, FUZZY: head and text together
  std::string_view suffix{};       // PREFIX, FUZZY: what follows them, '*' or '~1'

  std::string_view name() const { return head.substr(0, head.size() - !head.empty()); }
};

// Groups nest one less deep, inside the top level.  Parentheses beyond that are
// extraneous characters.
inline constexpr int SIMPLE_QUERY_LEVELS = 64;

struct SimpleQueryInput {
  std::string_view raw;
  std::vector<SimpleQueryUnit> units;  // in input order
};

struct SimpleQuerySyntax {
  // Whether name: leads to a field.  The grammar needs this for name:"" only,
  // which is nothing for a field and the text name: otherwise.
  std::function_ref<bool(std::string_view name)> isField;
};

// Whether a request can define this name: name:value can be typed as it stands,
// without escapes, and it is no pattern.
bool typeableName(std::string_view name);

// Strings in the result refer to q where they can and to `arena` where escapes
// had to be removed.
SimpleQueryInput parseSimpleQueryInput(std::string_view q, const SimpleQuerySyntax& syntax,
                                       std::pmr::memory_resource& arena);

} // namespace luxir
