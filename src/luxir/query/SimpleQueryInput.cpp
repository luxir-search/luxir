// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/SimpleQueryInput.h"
#include "luxir/query/PhraseAnchors.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <string>
#include <utility>

#include "luxir/api/build.h"
#include "luxir/reader/LevenshteinAutomaton.h"
#include "luxir/util/Cursor.h"

namespace luxir {
namespace {

// Byte length of a phrase delimiter, or zero. Any delimiter can open or close.
size_t quoteLen(const Cursor& scan, char lead) {
  if ((uint8_t)lead < 0x80) return lead == '"';
  switch ((uint8_t)lead) {
    case 0xC2: {  // U+00AB, U+00BB
      uint8_t next = (uint8_t)scan.peekAt(1);
      return next == 0xAB || next == 0xBB ? 2 : 0;
    }
    case 0xE2:  // U+201C through U+201F
      return (uint8_t)scan.peekAt(1) == 0x80 && ((uint8_t)scan.peekAt(2) & 0xFC) == 0x9C ? 3 : 0;
    case 0xEF:  // U+FF02
      return (uint8_t)scan.peekAt(1) == 0xBC && (uint8_t)scan.peekAt(2) == 0x82 ? 3 : 0;
    default:
      return 0;
  }
}

// Byte-oriented lexing over a bounds-checked Cursor. UTF-8 other than phrase
// delimiters and U+3000 whitespace passes through opaquely.
class InputParser {
  static constexpr size_t NPOS = (size_t)-1;

  using Unit = SimpleQueryUnit;
  using Kind = Unit::Kind;
  using Sign = Unit::Sign;

  SimpleQuerySyntax syntax;
  std::pmr::memory_resource& arena;
  Cursor cur;
  size_t first;  // byte that is no space

  // What waits for the unit right after it: a sign, and the name: of a group.
  Sign sign = Sign::NONE;
  std::string_view groupHead;
  size_t waitingStart = NPOS;

  std::string buf;  // the token or phrase being read, without escapes
  std::vector<Unit> units;

public:
  InputParser(std::string_view q, std::pmr::memory_resource& arena, SimpleQuerySyntax syntax)
      : syntax(syntax), arena(arena), cur(q) {
    cur.skipWs();
    first = cur.position();
    units.reserve(8);
  }

  std::vector<Unit> parse() {
    // Input that is exactly "*" (ignoring whitespace) selects everything
    // (Lucene SimpleQueryParser special case).
    Cursor scan = cur;
    bool star = scan.consume('*');
    scan.skipWs();
    if (star && scan.atEnd()) {
      add({.kind = Kind::ALL, .raw = {first, first + 1}});
      return std::move(units);
    }
    readRange(0);
    return std::move(units);
  }

private:
  void add(Unit unit) {
    if (waitingStart != NPOS) {
      unit.sign = sign;
      unit.raw.start = waitingStart;
    }
    units.push_back(unit);
    dropWaiting();
  }

  void dropWaiting() {
    sign = Sign::NONE;
    groupHead = {};
    waitingStart = NPOS;
  }

  // What was read since `start`.  Reading only ever drops bytes, so an equal
  // length means the input itself says it.
  std::string_view readSince(size_t start) {
    return buf.size() == cur.position() - start ? cur.slice(start, cur.position())
                                                : api::build::arenaStr(arena, buf);
  }

  // Reads the whole input, or a group up to its ')' or the end of the input.
  // Returns whether it holds a unit that says something, as anything with a name: does.
  //
  // '+' '-' '|' are operators only at a clause boundary: the start of the
  // range, just after whitespace, or just after an opening '('.  Anywhere
  // else they are ordinary term bytes (see tokenFinished), so `+foo`/`-foo`
  // is a modifier but `a+b`/`c++`/`a|b` is one literal token, and only the
  // FIRST leading sign is a modifier (`+-foo` = require the term "-foo"). One
  // sign can also follow a boundary '|'. A quote opens a phrase at a boundary
  // or after either operator (-"a b" prohibits the phrase).
  // Several '|' in a row are one.
  // Whitespace re-opens a boundary and drops a sign that never reached a unit.
  bool readRange(int depth) {
    size_t open = 0;  // excess '(' take their own ')' before the containing group can close
    bool any = false;
    bool atBoundary = true;
    bool afterPipe = false;
    bool afterSign = false;
    while (!cur.atEnd()) {
      size_t pos = cur.position();
      char c = cur.peek();
      bool signOpens = std::exchange(afterPipe, false) || atBoundary;
      bool quoteOpens = std::exchange(afterSign, false) || signOpens;
      if ((atBoundary && c == '|') || (signOpens && (c == '+' || c == '-'))) {
        if (c == '|') {
          while (cur.peekAt(1) == '|') cur.advance();
          add({.kind = Kind::PIPE, .raw = {pos, cur.position() + 1}});
          afterPipe = true;
        } else {
          sign = c == '+' ? Sign::REQUIRED : Sign::PROHIBITED;
          waitingStart = pos;
          afterSign = true;
        }
        cur.advance();
        atBoundary = false;
        continue;
      }
      if (c == '(') {
        // An extraneous '(' and a group without content leave the boundary
        // as it was.
        if (!canOpenGroup(depth)) {
          open++;
          cur.advance();
          add({.kind = Kind::TOO_DEEP, .raw = {pos, cur.position()}});
        } else if (readGroup(depth)) {
          any = true;
          atBoundary = false;
        }
      } else if (c == ')') {
        // Extraneous, or of a '(' beyond the depth limit: neutral for the boundary
        if (open > 0) open--;
        else if (depth > 0) break;
        cur.advance();
      } else if (size_t quote = quoteOpens ? quoteLen(cur, c) : 0) {
        any |= readPhrase(quote);
        atBoundary = false;
      } else if (size_t n = cur.wsLen()) {
        cur.advance(n);
        atBoundary = true;
      } else {
        any |= readToken(depth, quoteOpens);
        if (!groupHead.empty()) continue;
        atBoundary = false;
      }
      dropWaiting();
    }
    return any;
  }

  // At '('.  Returns whether a group with content was read.
  bool readGroup(int depth) {
    size_t start = cur.position();
    cur.advance();
    size_t at = units.size();
    add({.kind = Kind::GROUP, .raw = {start, start}, .head = groupHead});
    bool any = readRange(depth + 1) || !units[at].head.empty();
    units[at].value = {start + 1, cur.position()};
    units[at].members = units.size() - at - 1;
    cur.consume(')');
    units[at].raw.end = cur.position();
    return any;
  }

  static bool canOpenGroup(int depth) { return depth + 1 < SIMPLE_QUERY_LEVELS; }

  // At a quote that may open a phrase.
  bool readPhrase(size_t opening) {
    size_t start = cur.position();
    auto phrase = readQuoted(opening);
    if (!phrase) return false;
    phrase->raw = {start, cur.position()};
    add(*phrase);
    return !phrase->text.empty();
  }

  // At an opening quote: the text up to the closing one, with a ~ suffix.  A
  // quote without a partner has the rest of the input, or is extraneous: the
  // cursor then stands after it, and what follows reparses as tokens.
  std::optional<Unit> readQuoted(size_t opening) {
    size_t quoteStart = cur.position();
    cur.advance(opening);
    size_t start = cur.position();
    buf.clear();
    bool escaped = false;
    for (; !cur.atEnd(); cur.advance()) {
      char c = cur.peek();
      if (!escaped && c == '\\') {
        escaped = true;
        continue;
      }
      if (size_t closing = escaped ? 0 : quoteLen(cur, c)) {
        Unit phrase{.kind = Kind::PHRASE, .value = {start, cur.position()}, .text = readSince(start)};
        cur.advance(closing);
        phrase.quote = {quoteStart, cur.position()};
        if (cur.consume('~')) readSlop(phrase);
        return phrase;
      }
      escaped = false;
      buf.push_back(c);
    }
    if (syntax.searchBox) {
      return Unit{.kind = Kind::PHRASE, .openQuote = true, .value = {start, cur.position()},
                  .quote = {quoteStart, cur.position()}, .text = readSince(start)};
    }
    cur.seek(start);
    return std::nullopt;
  }

  // After the '~' of a phrase: everything up to a token boundary.
  void readSlop(Unit& phrase) {
    std::string_view suffix = restOfToken();
    uint32_t value = 0;
    auto [last, error] = std::from_chars(suffix.data(), suffix.data() + suffix.size(), value);
    constexpr auto MAX = std::numeric_limits<int32_t>::max();
    if (error == std::errc::invalid_argument || last != suffix.data() + suffix.size()) {
      phrase.slopSuffix = Unit::Slop::MALFORMED;
    } else if (error == std::errc::result_out_of_range || value > (uint32_t)MAX) {
      phrase.slopSuffix = Unit::Slop::CLAMPED;
      phrase.slop = MAX;
    } else {
      phrase.slopSuffix = Unit::Slop::NUMBER;
      phrase.slop = (int32_t)value;
    }
  }

  // A token ends at a paren or whitespace.  The operator characters '+' '-'
  // '|' do NOT end a token: they are operators only at a clause boundary
  // (see readRange), so mid-token they are ordinary term bytes and pass
  // through to analysis (c++, at&t, a|b, rock-n-roll ... stay one token).
  // Quotes do not end a token either: a quote opens a phrase only where a
  // value can begin - at a clause boundary, after one leading sign, or right
  // after a token's first ':' (field:"...") - so can"t and say"hi stay one
  // token (same positional rule, applied to quotes).
  static bool tokenFinished(const Cursor& scan) {
    char c = scan.peek();
    return c == '(' || c == ')' || scan.wsLen() > 0;
  }

  std::string_view restOfToken() {
    size_t start = cur.position();
    while (!cur.atEnd() && !tokenFinished(cur)) cur.advance();
    return cur.slice(start, cur.position());
  }

  // Is the '~' at the cursor a clean trailing fuzzy operator: '~' then optional
  // ASCII digits then a token boundary (or end)?  If not - '~' with non-digit
  // junk after it, e.g. abc~2+d or abc~xyz - the '~' is a literal term byte,
  // like '*' anywhere but the token end.  Mangled decorations read as text.
  bool atFuzzySuffix() const {
    Cursor scan = cur;
    scan.advance();
    while (scan.peek() >= '0' && scan.peek() <= '9') scan.advance();
    return scan.atEnd() || tokenFinished(scan);
  }

  // After the '~' of a word. Filters can only take a zero that was typed.
  std::optional<int32_t> readEdits() {
    std::string_view digits = restOfToken();
    if (digits.empty()) return std::nullopt;
    int32_t edits = 0;
    auto [last, error] = std::from_chars(digits.data(), digits.data() + digits.size(), edits);
    return error == std::errc() ? edits : -1;
  }

  // Whether the sign before the token in buf is a '-' of the token itself.
  bool minusIsText() const {
    if (!syntax.searchBox || sign != Sign::PROHIBITED) return false;
    auto digit = [](char c) { return c >= '0' && c <= '9'; };
    return waitingStart == first || digit(buf[0]) || (buf[0] == '.' && buf.size() > 1 && digit(buf[1]));
  }

  // Returns whether the token says something.  The name: of a group does not
  // yet: it waits for the group.
  bool readToken(int depth, bool quoteOpens) {
    size_t start = cur.position();
    size_t valueStart = start;
    size_t headSize = 0;  // in buf, up to and including the first unescaped ':'
    bool colonSeen = false;
    bool quoteDropped = false;
    bool escaped = false;
    bool star = false;
    bool fuzzy = false;
    bool dot = false;
    Unit::RangeSyntax tokenRange, valueRange;
    buf.clear();
    while (!cur.atEnd()) {
      char c = cur.peek();
      if (!escaped) {
        if (c == '\\') {
          escaped = true;
          star = false;
          dot = false;
          tokenRange.lastStar = valueRange.lastStar = false;
          cur.advance();
          continue;
        }
        if (tokenFinished(cur)) break;
        if (size_t quote = headSize > 0 && headSize == buf.size() ? quoteLen(cur, c) : 0) {
          // Right after the token's first ':' a quote delimits the value.
          // Anywhere else it is an ordinary term byte.
          std::string_view head = readSince(start);
          if (auto phrase = readQuoted(quote)) {
            phrase->raw = {start, cur.position()};
            phrase->head = head;
            add(*phrase);
            return true;
          }
          quoteDropped = true;
          buf = head;
          continue;
        }
        if (c == '~' && !buf.empty() && atFuzzySuffix()) {
          fuzzy = true;
          break;
        }
        if (c == ':' && !std::exchange(colonSeen, true) && !buf.empty()) {
          headSize = buf.size() + 1;
          valueStart = cur.position() + 1;
        }
        star = c == '*' && !buf.empty();
      }
      auto markRange = [&](Unit::RangeSyntax& marks, size_t begin) {
        using Comparison = Unit::RangeSyntax::Comparison;
        marks.lastStar = !escaped && c == '*';
        if (buf.size() == begin) {
          marks.firstStar = marks.lastStar;
          if (!escaped && c == '>') marks.comparison = cur.peekAt(1) == '=' ? Comparison::GTE : Comparison::GT;
          if (!escaped && c == '<') marks.comparison = cur.peekAt(1) == '=' ? Comparison::LTE : Comparison::LT;
        } else if (!escaped && c == '.' && dot && marks.separator == Unit::RangeSyntax::NO_SEPARATOR) {
          marks.separator = buf.size() - begin - 1;
          marks.separatorAt = cur.position() - 1;
        }
      };
      markRange(tokenRange, 0);
      if (headSize > 0 && buf.size() >= headSize) markRange(valueRange, headSize);
      dot = !escaped && c == '.';
      escaped = false;
      buf.push_back(c);
      cur.advance();
    }
    if (buf.empty()) return false;
    if (headSize == buf.size() && !quoteDropped && cur.peek() == '(' && canOpenGroup(depth)) {
      groupHead = readSince(start);
      waitingStart = std::min(waitingStart, start);
      return false;
    }

    if (cur.slice(start, cur.position()) == "*:*") {
      // the traditional Lucene/Solr match-all spelling; escaped it is text
      add({.kind = Kind::ALL, .raw = {start, cur.position()}});
      return true;
    }
    bool minus = !star && !fuzzy && minusIsText();
    if (minus && headSize == 0) {
      start = valueStart = waitingStart;
      buf.insert(buf.begin(), '-');
      if (tokenRange.separator != Unit::RangeSyntax::NO_SEPARATOR) tokenRange.separator++;
      dropWaiting();
    }

    Unit unit{.kind = Kind::WORD, .minusUnlessNamed = minus && headSize > 0, .quoteCanOpen = quoteOpens,
              .value = {valueStart, cur.position()}, .token = readSince(start)};
    if (fuzzy) {
      unit.kind = Kind::FUZZY;
      cur.advance();
      unit.edits = readEdits();
    } else if (star) {
      unit.kind = Kind::PREFIX;
      unit.token.remove_suffix(1);
      unit.value.end--;
    }
    unit.suffix = cur.slice(unit.value.end, cur.position());
    unit.raw = {start, cur.position()};
    unit.head = unit.token.substr(0, headSize);
    unit.text = unit.token.substr(headSize);
    unit.tokenRange = tokenRange;
    unit.valueRange = valueRange;
    add(unit);
    return true;
  }
};

std::optional<SimpleQueryInput::Caret> locateCaret(const SimpleQueryInput& input, std::string_view q, size_t caret) {
  if (caret == 0 || caret > q.size()) return {};
  Cursor before(q.substr(0, caret));
  size_t last = caret - 1;
  while (last > 0 && ((uint8_t)q[last] & 0xc0) == 0x80) last--;
  before.seek(last);
  if (before.wsLen()) return {};

  using Kind = SimpleQueryUnit::Kind;
  for (size_t i = 0; i < input.units.size(); i++) {
    const auto& unit = input.units[i];
    if (unit.kind != Kind::WORD && unit.kind != Kind::PHRASE) continue;
    if (unit.sign == SimpleQueryUnit::Sign::PROHIBITED && !unit.minusUnlessNamed) continue;
    bool phrase = unit.kind == Kind::PHRASE;
    size_t start = phrase ? unit.value.start : unit.raw.start + (unit.sign != SimpleQueryUnit::Sign::NONE);
    if (caret <= start || caret > unit.value.end) continue;
    size_t offset = caret - start;
    auto decoded = phrase ? unit.text : unit.token;
    if (decoded.size() != unit.value.end - start) {
      // An escape drops the backslash. An unmatched quote after name: also
      // drops out of the word when open phrases are off.
      Cursor scan(q);
      scan.seek(start);
      bool escaped = false;
      for (; scan.position() < caret; scan.advance()) {
        char c = scan.peek();
        if (!escaped && c == '\\') {
          offset--;
        } else if (!escaped && !phrase && scan.position() == unit.value.start && !unit.head.empty()) {
          offset -= std::min(quoteLen(scan, c), caret - scan.position());
        }
        escaped = !escaped && c == '\\';
      }
    }
    if (offset != 0) return SimpleQueryInput::Caret{i, offset};
  }
  return {};
}

} // namespace

bool typeableName(std::string_view name) {
  if (name.empty() || std::string_view("+-|").contains(name[0])) return false;
  Cursor scan(name);
  for (; !scan.atEnd(); scan.advance()) {
    char c = scan.peek();
    if (std::string_view("*:()\\").contains(c) || quoteLen(scan, c) || scan.wsLen() > 0) return false;
  }
  return true;
}

size_t typedValuePrefixBytes(std::string_view raw) {
  size_t size = 0;
  bool escaped = false;
  for (char c : raw) {
    escaped = !escaped && c == '\\';
    if (!escaped) size++;
  }
  return size;
}

bool canQuoteTypedValue(std::string_view value) {
  if (value.empty()) return false;
  for (size_t i = 0; i < value.size();) {
    const int width = fuzzy_units::sequenceAt(value, i);
    if (width == 0) return false;
    const auto lead = (uint8_t)value[i];
    if (lead < 0x20 || lead == 0x7f || (lead == 0xc2 && (uint8_t)value[i + 1] < 0xa0)) return false;
    i += (size_t)width;
  }
  return true;
}

std::string quoteTypedValue(std::string_view value) {
  std::string quoted;
  quoted.reserve(value.size() + 2);
  quoted.push_back('"');
  Cursor scan(value);
  for (; !scan.atEnd(); scan.advance()) {
    char c = scan.peek();
    if (c == '\\' || quoteLen(scan, c)) quoted.push_back('\\');
    quoted.push_back(c);
  }
  quoted.push_back('"');
  return quoted;
}

SimpleQueryInput parseSimpleQueryInput(std::string_view q, std::pmr::memory_resource& arena,
                                       SimpleQuerySyntax syntax, std::optional<size_t> caret) {
  std::string buffer;
  auto text = separateValueMarks(q, buffer);  // of the same length, so offsets stay
  if (!buffer.empty()) text = api::build::arenaStr(arena, text);
  SimpleQueryInput input{q, InputParser(text, arena, syntax).parse(), {}};
  if (caret) input.caret = locateCaret(input, text, *caret);
  return input;
}

} // namespace luxir
