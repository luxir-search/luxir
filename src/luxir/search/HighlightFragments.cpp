// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/HighlightFragments.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>
#include <tuple>

#include <uni_algo/prop.h>
#include <uni_algo/ranges_conv.h>

#include "luxir/api/build.h"

namespace luxir::highlight {
namespace {

bool whitespace(char32_t cp) {
  return una::codepoint::prop(cp).White_Space();
}

bool sentenceEnd(char32_t cp, bool followedBySpace) {
  return (followedBySpace && (cp == '.' || cp == '!' || cp == '?')) ||
      cp == '\n' || cp == '\r' || cp == 0x85 || cp == 0x2028 || cp == 0x2029 ||
      cp == 0x3002 || cp == 0xff01 || cp == 0xff1f;
}

uint32_t trimLeft(std::string_view text) {
  una::ranges::utf8_view chars(text);
  auto i = chars.begin();
  while (i != chars.end() && whitespace(*i)) ++i;
  return (uint32_t)(i.begin() - text.begin());
}

uint32_t trimRight(std::string_view text) {
  una::ranges::utf8_view chars(text);
  auto i = chars.end();
  while (i != chars.begin() && whitespace(*std::prev(i))) --i;
  return (uint32_t)(i.begin() - text.begin());
}

// Advance with a code point budget.
uint32_t advance(std::string_view text, uint32_t at, int budget) {
  while (at < text.size() && budget-- > 0) {
    do { ++at; } while (at < text.size() && ((uint8_t)text[at] & 0xc0) == 0x80);
  }
  return at;
}

// A code point has one byte that does not continue another.
int64_t codePoints(std::string_view text) {
  return std::ranges::count_if(text, [](char c) { return ((uint8_t)c & 0xc0) != 0x80; });
}

struct Edge { uint32_t byte; int length; };

Edge leftEdge(std::string_view text, uint32_t lower, uint32_t start, int spare) {
  una::ranges::utf8_view chars(text.substr(0, start));
  Edge first{start, 0}, half = first;
  std::optional<Edge> word;
  bool afterSpace = false;
  int length = 0;
  for (auto i = chars.end(); i != chars.begin();) {
    --i;
    ++length;
    auto byte = (uint32_t)(i.begin() - text.begin());
    bool space = whitespace(*i);
    // The preceding whitespace and terminator can be outside the budget
    // or in the previous fragment. Only the sentence start must fit.
    if (sentenceEnd(*i, afterSpace)) return first;
    if (byte < lower) {
      if (!space) break;
      afterSpace = true;
      continue;
    }
    if (length <= spare / 2 && !space) half = {byte, length};
    if (space && !afterSpace && first.length <= spare / 2) word = first;
    if (!space) {
      if (length > spare) break;
      first = {byte, length};
    }
    if (byte == 0) return first;
    if (length >= spare && word && word->byte == first.byte) return first;
    afterSpace = space;
  }
  return word.value_or(half);
}

Bytes edges(std::string_view text, Bytes core, uint32_t lower, uint32_t upper, int size) {
  una::ranges::utf8_view center(text.substr(core.start, core.end - core.start));
  int spare = size;
  for (auto i = center.begin(); spare && i != center.end(); ++i) --spare;
  if (!spare) return core;

  auto [begin, used] = leftEdge(text, lower, core.start, spare);
  una::ranges::utf8_view right(text.substr(core.end));
  uint32_t last = core.end;
  std::optional<uint32_t> word, sentence;
  auto previous = *std::prev(center.end());
  for (auto i = right.begin(); ; ++i) {
    last = (uint32_t)(i.begin() - text.begin());
    bool atEnd = i == right.end();
    bool space = atEnd || whitespace(*i);
    if (space && !whitespace(previous)) word = last;
    if (atEnd || (sentenceEnd(previous, space) && size - spare + used >= (size + 1) / 2)) sentence = last;
    if (atEnd || last == upper || used == spare) break;
    previous = *i;
    ++used;
  }
  auto end = sentence.value_or(word.value_or(last));
  return {begin, core.end + trimRight(text.substr(core.end, end - core.end))};
}

struct Group {
  std::span<Match> matches;
  std::span<const Match* const> byEnd;
  bool whole;
};

struct Window {
  uint32_t value, first;
  uint64_t end;
};

using Score = std::tuple<int64_t, int64_t, size_t>;

uint64_t effectiveEnd(const Match& match, uint32_t width) {
  return std::min((uint64_t)match.last + 1, (uint64_t)match.first + width);
}

std::string_view escaped(char byte) {
  switch (byte) {
    case '&': return "&amp;";
    case '<': return "&lt;";
    case '>': return "&gt;";
    case '"': return "&quot;";
    case '\'': return "&#39;";
    default: return {};
  }
}

} // namespace

std::pmr::vector<Fragment> select(std::span<const std::string_view> values, std::span<Match> matches,
                                  std::span<const size_t> frequencies, uint32_t width,
                                  const Options& options, RequestControl& control,
                                  std::pmr::memory_resource& mr,
                                  std::optional<std::function_ref<void(Match&)>> resolve) {
  std::pmr::vector<Fragment> fragments(&mr);
  if (matches.empty()) return fragments;
  control.check();
  WorkCheck work(control);
  std::ranges::sort(matches, [&](const Match& a, const Match& b) {
    work.tick();
    return std::tie(a.value, a.first) < std::tie(b.value, b.first);
  });

  std::pmr::vector<Group> groups(&mr);
  std::pmr::vector<const Match*> endpoints(&mr);
  if (options.maxFragments) endpoints.resize(matches.size());
  for (size_t i = 0; i < matches.size();) {
    control.check();
    const uint32_t value = matches[i].value;
    const auto text = values[value];
    size_t stop = i;
    while (stop < matches.size() && matches[stop].value == value) {
      work.tick();
      ++stop;
    }
    if (!options.maxFragments) {
      Bytes whole{0, (uint32_t)text.size()};
      fragments.push_back({value, whole, whole});
    } else {
      auto group = matches.subspan(i, stop - i);
      auto byEnd = std::span(endpoints).subspan(i, group.size());
      for (size_t j = 0; j < group.size(); ++j) {
        work.tick();
        byEnd[j] = &group[j];
      }
      auto earlierEnd = [&](const Match* a, const Match* b) {
        work.tick();
        return effectiveEnd(*a, width) < effectiveEnd(*b, width);
      };
      bool whole = text.size() <= 4u * options.size && advance(text, 0, options.size) == text.size();
      if (!whole && !std::ranges::is_sorted(byEnd, earlierEnd)) std::ranges::sort(byEnd, earlierEnd);
      groups.push_back({group, byEnd, whole});
    }
    i = stop;
  }
  if (!options.maxFragments) return fragments;

  double length = 0;
  for (auto value : values) {
    work.tick();
    length += (double)value.size();
  }
  std::pmr::vector<int64_t> weights(&mr);
  for (size_t tf : frequencies) {
    work.tick();
    weights.push_back(tf ? std::llround(std::log1p(length / (6.0 * (double)tf)) * (1 << 20)) : 0);
  }
  std::pmr::vector<uint8_t> covered(weights.size(), 0, &mr);
  std::pmr::vector<size_t> counts(weights.size(), 0, &mr);
  std::pmr::vector<Window> chosen(&mr);
  for (int pick = 0; pick < options.maxFragments; ++pick) {
    control.check();
    Score best{};
    std::span<Match> winner;
    Window reserved{};
    bool wholeWinner = false;
    auto used = chosen.begin();
    for (const auto& group : groups) {
      control.check();
      const auto list = group.matches;
      const uint32_t value = list.front().value;
      size_t added = 0;
      Score score{};
      auto& [gain, total, count] = score;
      auto change = [&](uint32_t unit, int sign) {
        total += sign * weights[unit];
        if (!covered[unit]) gain += sign * weights[unit];
      };
      for (size_t i = 0; i < list.size();) {
        const auto first = list[i].first;
        const uint64_t limit = group.whole ? UINT64_MAX : (uint64_t)first + width;
        uint64_t realEnd = limit;
        size_t next = i;
        do {
          work.tick();
          realEnd = std::max(realEnd, (uint64_t)list[next++].last + 1);
        } while (next < list.size() && (group.whole || list[next].first == first));

        while (added < list.size() && (group.whole || effectiveEnd(*group.byEnd[added], width) <= limit)) {
          work.tick();
          const auto& match = *group.byEnd[added++];
          ++count;
          if (!counts[match.unit]++) change(match.unit, 1);
        }
        while (used != chosen.end() && (used->value < value || (used->value == value && used->end <= first))) {
          work.tick();
          ++used;
        }
        if ((used == chosen.end() || used->value != value || realEnd <= used->first) &&
            (winner.empty() || score > best)) {
          best = score;
          winner = list.subspan(i);
          reserved = {value, first, realEnd};
          wholeWinner = group.whole;
        }
        do {
          work.tick();
          --count;
          if (!--counts[list[i].unit]) change(list[i].unit, -1);
        } while (++i < next);
      }
    }
    if (winner.empty()) break;

    // Apply the distance cutoff after selection. A postings-based selector
    // knows positions but has no byte distances until it chooses a window.
    const auto text = values[reserved.value];
    uint64_t limit = wholeWinner ? UINT64_MAX : (uint64_t)reserved.first + width;
    Bytes core = wholeWinner ? Bytes{0, (uint32_t)text.size()} : Bytes{UINT32_MAX, 0};
    for (auto& m : winner) {
      work.tick();
      if (m.first >= limit) break;
      if (effectiveEnd(m, width) > limit) continue;
      if (resolve) (*resolve)(m);
      core.start = std::min(core.start, m.core.start);
    }
    auto near = wholeWinner ? core.end : advance(text, core.start, 2 * options.size);
    uint64_t retained = 0;
    bool trimmed = false;
    for (const auto& m : winner) {
      work.tick();
      if (m.first >= limit) break;
      if (effectiveEnd(m, width) > limit) continue;
      if (m.core.start > near) {
        trimmed = true;
        continue;
      }
      core.end = std::max(core.end, m.core.end);
      covered[m.unit] = true;
      retained = std::max(retained, (uint64_t)m.last + 1);
    }
    if (trimmed) reserved.end = retained;
    auto key = [](const Window& w) { return std::pair(w.value, w.first); };
    chosen.insert(std::ranges::lower_bound(chosen, key(reserved), {}, key), reserved);
    fragments.push_back({reserved.value, core, core});
  }

  std::ranges::sort(fragments, [](const Fragment& a, const Fragment& b) {
    return std::tie(a.value, a.core.start) < std::tie(b.value, b.core.start);
  });
  size_t count = 0;
  for (auto fragment : fragments) {
    if (count && fragments[count - 1].value == fragment.value &&
        fragments[count - 1].core.end > fragment.core.start) {
      auto& merged = fragments[count - 1];
      merged.bytes.end = merged.core.end = std::max(merged.core.end, fragment.core.end);
    } else {
      fragments[count++] = fragment;
    }
  }
  fragments.resize(count);
  uint32_t left = 0;
  for (size_t i = 0; i < count; ++i) {
    control.check();
    auto& fragment = fragments[i];
    auto text = values[fragment.value];
    if (!i || fragments[i - 1].value != fragment.value) left = 0;
    uint32_t right = i + 1 < count && fragments[i + 1].value == fragment.value ?
        fragments[i + 1].core.start : (uint32_t)text.size();
    fragment.bytes = edges(text, fragment.core, left, right, options.size);
    left = fragment.bytes.end;
  }
  return fragments;
}

api::Val render(std::span<const std::string_view> values, std::span<const Fragment> fragments,
                std::span<Mark> marks, const Options& options, RequestControl& control,
                std::pmr::memory_resource& scratch, std::pmr::memory_resource& out) {
  using namespace api;
  control.check();
  WorkCheck work(control);
  std::ranges::sort(marks, [&](const Mark& a, const Mark& b) {
    work.tick();
    return std::tie(a.value, a.bytes.start, a.bytes.end) < std::tie(b.value, b.bytes.start, b.bytes.end);
  });
  Val result;
  auto* entries = build::allocArray(result.kind.emplace<ArrVal>().v, fragments.size(), out);
  std::pmr::vector<std::string_view> parts(&scratch);
  size_t cursor = 0;
  std::optional<uint32_t> countedValue;
  size_t countedBytes = 0;
  int64_t countedCodePoints = 0;
  for (const auto& [value, bytes, core] : fragments) {
    control.check();
    auto [start, end] = bytes;
    auto text = values[value];
    parts.clear();
    while (cursor < marks.size() && marks[cursor].value < value) {
      work.tick();
      ++cursor;
    }
    // Clip context at crossing marks. A mark from another variant can cross
    // the core's edge. Include it only if the final fragment contains it.
    size_t first = cursor;
    while (first < marks.size() && marks[first].value == value && marks[first].bytes.start < start) {
      work.tick();
      auto cut = marks[first++].bytes.end;
      if (cut > start && cut <= core.start) {
        start = cut + trimLeft(text.substr(cut, core.start - cut));
      }
    }
    size_t stop = first;
    while (stop < marks.size() && marks[stop].value == value && marks[stop].bytes.start < end) {
      work.tick();
      ++stop;
    }
    for (size_t i = stop; i > first && marks[i - 1].bytes.start >= core.end;) {
      work.tick();
      const auto& mark = marks[--i].bytes;
      if (mark.start < end && mark.end > end) {
        end = core.end + trimRight(text.substr(core.end, mark.start - core.end));
      }
    }
    uint32_t plain = start;
    Bytes merged{0, 0};
    auto flush = [&] {
      if (merged.start == merged.end) return;
      parts.push_back(text.substr(plain, merged.start - plain));
      parts.push_back(text.substr(merged.start, merged.end - merged.start));
      plain = merged.end;
    };
    for (size_t i = first; i < stop; ++i) {
      work.tick();
      auto mark = marks[i].bytes;
      if (mark.start < start || mark.end > end) continue;
      if (mark.start > merged.end) {
        flush();
        merged = mark;
      } else {
        merged.end = std::max(merged.end, mark.end);
      }
    }
    flush();
    cursor = first;
    assert(!parts.empty());
    parts.push_back(text.substr(plain, end - plain));
    auto& entry = *entries++;
    if (options.parts) {
      // Fragments of a value come in text order, so each count continues the last.
      if (countedValue != value) {
        countedValue = value;
        countedBytes = 0;
        countedCodePoints = 0;
      }
      countedCodePoints += codePoints(text.substr(countedBytes, start - countedBytes));
      countedBytes = start;
      auto& map = entry.kind.emplace<Map>().fields;
      build::mapSlot(map, 3, "value", out)->kind = (int64_t)value;
      build::mapSlot(map, 3, "start", out)->kind = countedCodePoints;
      auto& strings = build::mapSlot(map, 3, "parts", out)->kind.emplace<ArrStr>();
      auto* arr = build::allocArray(strings.v, parts.size(), out);
      for (auto part : parts) {
        work.tick();
        *arr++ = build::arenaStr(out, part);
      }
    } else {
      size_t length = end - start + (parts.size() / 2) * (options.preTag.size() + options.postTag.size());
      if (options.escape) {
        for (uint32_t i = start; i < end; ++i) {
          auto replacement = escaped(text[i]);
          if (!replacement.empty()) length += replacement.size() - 1;
        }
      }
      auto* data = (char*)out.allocate(length, 1);
      char* next = data;
      auto append = [&](std::string_view s) {
        if (!s.empty()) std::memcpy(next, s.data(), s.size());
        next += s.size();
      };
      for (size_t i = 0; i < parts.size(); ++i) {
        work.tick();
        if (i % 2) append(options.preTag);
        if (options.escape) {
          for (char c : parts[i]) {
            auto replacement = escaped(c);
            if (replacement.empty()) *next++ = c;
            else append(replacement);
          }
        } else {
          append(parts[i]);
        }
        if (i % 2) append(options.postTag);
      }
      entry.kind = std::string_view(data, length);
    }
  }
  return result;
}

} // namespace luxir::highlight
