// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/automaton/RequiredLiteral.h"

#include <algorithm>
#include <optional>
#include <span>
#include <vector>

namespace luxir::automaton {
namespace {

class Finder {
  using State = ByteDfaView::State;
  using Range = ByteDfaView::Range;

  // About a millisecond. Running out yields no literal, or a shorter one.
  static constexpr int64_t WORK_LIMIT = 500'000;

  ByteDfaView dfa;
  State start;
  int64_t work = 0;
  std::string dense;      // RequiredLiteral::dense.
  std::string universal;  // States from which every string is accepted.

  bool exhausted() const { return work > WORK_LIMIT; }

  struct ByteRange { uint8_t min, max; };
  // Strings with one byte from each range.
  using Sequence = std::span<const ByteRange>;

  static constexpr ByteRange ANY_BYTE[] = {{0, 0xff}};
  static constexpr Sequence BYTES[] = {ANY_BYTE};

  // Every UTF-8 character.
  static constexpr ByteRange ASCII[] = {{0, 0x7f}};
  static constexpr ByteRange TWO[] = {{0xc2, 0xdf}, {0x80, 0xbf}};
  static constexpr ByteRange THREE_E0[] = {{0xe0, 0xe0}, {0xa0, 0xbf}, {0x80, 0xbf}};
  static constexpr ByteRange THREE_LOW[] = {{0xe1, 0xec}, {0x80, 0xbf}, {0x80, 0xbf}};
  static constexpr ByteRange THREE_ED[] = {{0xed, 0xed}, {0x80, 0x9f}, {0x80, 0xbf}};
  static constexpr ByteRange THREE_HIGH[] = {{0xee, 0xef}, {0x80, 0xbf}, {0x80, 0xbf}};
  static constexpr ByteRange FOUR_F0[] = {{0xf0, 0xf0}, {0x90, 0xbf}, {0x80, 0xbf}, {0x80, 0xbf}};
  static constexpr ByteRange FOUR_MID[] = {{0xf1, 0xf3}, {0x80, 0xbf}, {0x80, 0xbf}, {0x80, 0xbf}};
  static constexpr ByteRange FOUR_F4[] = {{0xf4, 0xf4}, {0x80, 0x8f}, {0x80, 0xbf}, {0x80, 0xbf}};
  static constexpr Sequence CHARACTERS[] = {ASCII, TWO, THREE_E0, THREE_LOW, THREE_ED, THREE_HIGH,
                                            FOUR_F0, FOUR_MID, FOUR_F4};

  // Whether every string of `sequence` leads from `state` to one of `states`.
  bool allLeadTo(const std::string& states, State state, Sequence sequence) {
    if (sequence.empty()) return states[(size_t)state] != 0;
    int32_t next = sequence[0].min;
    for (const Range& range : dfa.transitions(state)) {
      work++;
      if (range.max < next) continue;
      if (range.min > next || exhausted() || !allLeadTo(states, range.dest, sequence.subspan(1))) return false;
      next = (int32_t)range.max + 1;
      if (next > sequence[0].max) return true;
    }
    return false;
  }

  // Clears states from which a string of `sequences` dies or leads to a
  // cleared state, until none is left.
  void closeOver(std::string& states, std::span<const Sequence> sequences) {
    for (bool changed = true; changed;) {
      changed = false;
      for (State state = 0; state < (State)states.size(); state++) {
        if (!states[(size_t)state]) continue;
        if (!std::ranges::all_of(sequences, [&](Sequence sequence) { return allLeadTo(states, state, sequence); })) {
          states[(size_t)state] = 0;
          changed = true;
        }
      }
      if (exhausted()) {
        states.assign(states.size(), 0);
        return;
      }
    }
  }

  // A shortest accepted string. Every required literal is a substring of it.
  std::optional<std::string> shortestAccepted() {
    struct Step { State from; uint8_t byte; };
    std::vector<Step> steps(dfa.size(), {ByteDfaView::DEAD, 0});
    std::vector<uint8_t> seen(dfa.size());
    std::vector<State> pending{start};
    seen[(size_t)start] = 1;
    for (size_t i = 0; i < pending.size(); i++) {
      State state = pending[i];
      if (dfa.isMatch(state)) {
        std::string bytes;
        for (; state != start; state = steps[(size_t)state].from) {
          bytes.push_back((char)steps[(size_t)state].byte);
        }
        std::reverse(bytes.begin(), bytes.end());
        return bytes;
      }
      for (const Range& range : dfa.transitions(state)) {
        work++;
        if (seen[(size_t)range.dest]) continue;
        seen[(size_t)range.dest] = 1;
        steps[(size_t)range.dest] = {state, range.min};
        pending.push_back(range.dest);
      }
    }
    return std::nullopt;
  }

  struct Check {
    bool required;
    bool decides;
    bool rejects;  // Some dense state comes before the end of the literal.
  };

  // Runs the DFA beside the matcher that has seen the first k bytes of
  // `literal`, stopping where the literal completes. The literal is required
  // when no accepting state is reached before that.
  Check check(std::string_view literal) {
    constexpr Check NO{false, false, false};
    const size_t length = literal.size();
    if (dfa.size() * length > (size_t)WORK_LIMIT) return NO;
    std::string bytes(literal);
    std::sort(bytes.begin(), bytes.end(), [](uint8_t a, uint8_t b) { return a < b; });
    bytes.erase(std::unique(bytes.begin(), bytes.end()), bytes.end());

    // next[k * bytes.size() + i] is the matcher's state after bytes[i]. Every
    // other byte takes it back to zero.
    std::vector<uint32_t> next(length * bytes.size());
    for (size_t k = 0, fallback = 0; k < length; k++) {
      for (size_t i = 0; i < bytes.size(); i++) {
        next[k * bytes.size() + i] = bytes[i] == literal[k] ? (uint32_t)k + 1
            : k == 0 ? 0 : next[fallback * bytes.size() + i];
      }
      if (k != 0) fallback = next[fallback * bytes.size() + bytes.find(literal[k])];
    }

    bool decides = true;
    bool rejects = false;
    work += (int64_t)(dfa.size() * length / 16);  // Clearing `seen`.
    if (exhausted()) return NO;
    std::vector<uint8_t> seen(dfa.size() * length);
    std::vector<std::pair<State, uint32_t>> pending;
    auto visit = [&](State state, uint32_t k) {
      if (k == length) {
        decides = decides && universal[(size_t)state];
        return;
      }
      uint8_t& mark = seen[(size_t)state * length + k];
      if (mark) return;
      mark = 1;
      pending.emplace_back(state, k);
    };
    visit(start, 0);
    while (!pending.empty()) {
      auto [state, k] = pending.back();
      pending.pop_back();
      if (dfa.isMatch(state)) return NO;
      rejects = rejects || dense[(size_t)state];
      int32_t expected = 0;
      for (const Range& range : dfa.transitions(state)) {
        decides = decides && range.min == expected;
        expected = (int32_t)range.max + 1;
        size_t inLiteral = 0;
        for (size_t i = 0; i < bytes.size(); i++) {
          auto byte = (uint8_t)bytes[i];
          if (byte < range.min || byte > range.max) continue;
          inLiteral++;
          visit(range.dest, next[k * bytes.size() + i]);
        }
        if (inLiteral < (size_t)(range.max - range.min) + 1) visit(range.dest, 0);
        work += (int64_t)bytes.size() + 1;
      }
      decides = decides && expected == 256;
      if (exhausted()) return NO;
    }
    return {true, decides, rejects};
  }

public:
  Finder(ByteDfaView dfa, State start) : dfa(dfa), start(start) {}

  RequiredLiteral find(std::string_view suffix) {
    RequiredLiteral out;
    if (start == ByteDfaView::DEAD) return out;
    dense.assign(dfa.size(), 1);
    closeOver(dense, CHARACTERS);
    // Only scans below a dense state test for the literal, and one that accepts
    // comes after it.
    bool useful = false;
    for (size_t i = 0; i < dense.size() && !useful; i++) useful = dense[i] && !dfa.isMatch((State)i);
    if (!useful) return out;
    auto shortest = shortestAccepted();
    if (!shortest || shortest->empty()) return out;
    universal.resize(dfa.size());
    for (size_t i = 0; i < universal.size(); i++) universal[i] = dfa.isMatch((State)i);
    closeOver(universal, BYTES);

    std::string_view candidates = *shortest;
    auto consider = [&](std::string_view literal) {
      Check result = check(literal);
      // Most terms contain a common byte, so testing for one only pays when it
      // replaces the DFA.
      if (result.required && result.rejects && (literal.size() > 1 || result.decides)
          && literal.size() > out.bytes.size()
          && suffix.find(literal) == std::string_view::npos) {
        out.bytes = literal;
        out.decides = result.decides;
      }
      return result.required;
    };
    // `*literal*` settles here. Otherwise slide a window over the candidates:
    // a literal can only be required if all its substrings are.
    if (!consider(candidates)) {
      size_t begin = 0;
      for (size_t end = 1; end <= candidates.size() && !exhausted(); end++) {
        while (begin < end && !consider(candidates.substr(begin, end - begin))) begin++;
      }
    }
    if (!out.bytes.empty()) out.dense = std::move(dense);
    return out;
  }
};

} // namespace

RequiredLiteral requiredLiteral(ByteDfaView dfa, ByteDfaView::State start,
                                std::string_view suffix) {
  return Finder(dfa, start).find(suffix);
}

} // namespace luxir::automaton
