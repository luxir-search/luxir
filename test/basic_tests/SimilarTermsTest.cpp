// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/query/SimilarTerms.h"
#include "luxir/reader/FuzzyTermsEnum.h"
#include "luxir/reader/SimilarRanges.h"
#include "test/LuxirTest.h"
#include "test/TestIndex.h"
#include "test/TestTermHeads.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// Words of few distinct units, so that random ones are often a few edits apart:
// ASCII, the control characters 0 and 1, two- to four-byte code points (two of
// them with the same code), and bytes that are not UTF-8.
std::string randomWord(std::mt19937& rng, int minUnits, int maxUnits) {
  using namespace std::string_view_literals;
  static constexpr std::string_view UNITS[] = {
    "a"sv, "a"sv, "b"sv, "b"sv, "c"sv, "\0"sv, "\x01"sv, "\x7f"sv, "\u00e9"sv, "\u0168"sv,
    "\u0436"sv, "\u65e5"sv, "\U0001f600"sv, "\x80"sv, "\xc3"sv, "\xe6\x97"sv, "\xff"sv,
  };
  // Mostly plain words, as in real text.
  size_t choices = rng() % 3 == 0 ? std::size(UNITS) : 5;
  std::string word;
  for (int left = minUnits + (int)(rng() % (uint32_t)(maxUnits - minUnits + 1)); left > 0; left--) {
    word += UNITS[rng() % choices];
  }
  return word;
}

std::set<std::string> randomVocabulary(std::mt19937& rng, size_t size, int maxUnits) {
  std::set<std::string> words;
  for (size_t tries = 0; words.size() < size && tries < 20 * size; tries++) {
    words.insert(randomWord(rng, 0, maxUnits));
  }
  return words;
}

// The codes a term begins with.
std::string headOf(std::string_view term) {
  std::string codes(heads::UNITS, (char)heads::PADDING);
  std::vector<uint32_t> units(term.size());
  units.resize((size_t)fuzzy_units::decode(term, units.data()));
  for (size_t i = 0; i < std::min(units.size(), codes.size()); i++) codes[i] = (char)TermHeads::codeOf(units[i]);
  return codes;
}

// The table of some terms as its layout is documented, one part after another.
std::string layOut(const std::vector<std::string>& terms) {
  std::vector<std::vector<std::string>> tops;
  std::vector<uint64_t> starts(terms.size() / 64 + 1);
  std::vector<uint32_t> samples, topStarts;
  uint32_t headCount = 0;
  std::string last;
  for (uint32_t term = 0; term < terms.size(); term++) {
    std::string head = headOf(terms[term]);
    if (head == last) continue;
    if (tops.empty() || !head.starts_with(last.substr(0, heads::TOP_UNITS))) {
      tops.emplace_back();
      topStarts.push_back(headCount);
    }
    tops.back().push_back(head);
    starts[term / 64] |= 1ull << (term % 64);
    if (headCount++ % 64 == 0) samples.push_back(term);
    last = head;
  }
  starts.back() |= 1ull << (terms.size() % 64);
  if (headCount % 64 == 0) samples.push_back((uint32_t)terms.size());
  topStarts.push_back(headCount);

  std::string out;
  auto put = [&](const auto& part) { out.append((const char*)part.data(), std::as_bytes(std::span(part)).size()); };
  for (const auto& top : tops) {
    for (size_t chunk = 0; chunk < top.size(); chunk += 64) {
      for (size_t c = heads::TOP_UNITS; c < heads::UNITS; c++) {
        for (size_t i = chunk; i < std::min(chunk + 64, top.size()); i++) out += top[i][c];
      }
    }
  }
  out.append(64, '\0');
  put(starts);
  put(samples);
  for (size_t c = 0; c < heads::TOP_UNITS; c++) {
    for (const auto& top : tops) out += top[0][c];
  }
  put(topStarts);
  put(std::array<uint32_t, 4>{TermHeads::VERSION, (uint32_t)terms.size(), headCount, (uint32_t)tops.size()});
  return out;
}

// An index of one field whose segments hold one vocabulary each. The number of
// documents of a term differs between terms and segments.
struct Dictionaries {
  TestIndex index;
  TestField field{index, "foo_s"};

  explicit Dictionaries(const std::vector<std::set<std::string>>& segments) {
    for (const auto& words : segments) {
      field.startIndexing();
      int32_t doc = 0;
      for (const auto& word : words) {
        for (size_t n = std::hash<std::string>()(word) % 3 + words.size() % 2 + 1; n > 0; n--) {
          field.add(doc++, word);
        }
      }
      index.flush();
    }
    field.startReading();
  }

  // Calls fn with a segment's terms and its table read by each kernel.
  template <class Fn>
  void eachSegment(Fn&& fn) {
    for (auto& segment : index.reader->segments()) {
      auto* info = segment.postingsReader().fieldInfo(field.name);
      TermsEnum te(index.pool, segment.postingsReader(), *info);
      // A table has no alignment.
      auto bytes = buildTermHeads(te);
      bytes.insert(bytes.begin(), 'x');
      std::vector<TermHeads> tables;
      for (const auto& kernel : heads::supported()) {
        tables.push_back(TermHeads::parse(std::span(bytes).subspan(1), kernel).value());
      }
      fn(te, std::span<const TermHeads>(tables));
    }
  }
};

struct Allowance final : ScanAllowance {
  int64_t left;

  explicit Allowance(int64_t left) : left(left) {}
  int64_t charge(int64_t visited) override { return left = std::max<int64_t>(0, left - visited); }
};

std::string describe(const SimilarPattern& pattern) {
  std::string out = std::format("edits={} prefix={} swaps={} lead={} text=", pattern.maxEdits(),
                                pattern.isPrefix(), pattern.transpositions(), pattern.exactLead().size());
  for (char c : pattern.getText()) out += std::format("{:02x} ", (uint8_t)c);
  return out;
}

// One range per matching term, from the full matrix of every term.
std::vector<SimilarRange> bruteForce(MemPool& pool, TermsEnum& te, const SimilarPattern& pattern) {
  std::vector<SimilarRange> out;
  std::string_view lead = pattern.exactLead();
  FuzzyTermsEnum all(pool, te, lead, pattern.getText().substr(lead.size()), pattern.maxEdits(),
                     pattern.isPrefix(), pattern.transpositions());
  while (all.next()) out.push_back({te.ord(), te.ord() + 1, all.currentEdits()});
  return out;
}

void expectSimilar(MemPool& pool, TermsEnum& te, std::span<const TermHeads> tables,
                   const SimilarPattern& pattern) {
  SCOPED_TRACE(describe(pattern));
  auto expected = bruteForce(pool, te, pattern);
  auto [lo, hi] = similar::termsWith(te, pattern.exactLead());
  for (int kernel = -1; kernel < (int)tables.size(); kernel++) {
    SCOPED_TRACE(kernel < 0 ? "walk" : heads::supported()[(size_t)kernel].name);
    // Behind an exact lead, a table can be asked for only those terms.
    for (bool part : {false, true}) {
      std::optional<TermHeads> table;
      if (kernel >= 0) table = part ? tables[(size_t)kernel].within(lo, hi) : tables[(size_t)kernel];
      std::vector<SimilarRange> found;
      ASSERT_TRUE(visitSimilar(pool, te, table ? &*table : nullptr, pattern, nullptr, [&](const SimilarRange& range) {
        for (int64_t ord = range.lo; ord < range.hi; ord++) found.push_back({ord, ord + 1, range.edits});
      }));
      ASSERT_TRUE(found == expected) << found.size() << " terms, not " << expected.size() << (part ? ", part" : "");
    }
  }

  auto next = expected.begin();
  for (int64_t ord = 0; ord < te.numTerms(); ord++) {
    te.seekOrd(ord);
    std::optional<int> edits;
    if (next != expected.end() && next->lo == ord) edits = (next++)->edits;
    ASSERT_EQ(edits, pattern.edits((std::string_view)te.term())) << "ord " << ord;
  }
}

} // namespace

class SimilarTermsTest : public LuxirTest {};

TEST_F(SimilarTermsTest, matchesBruteForce) {
  std::mt19937 rng((uint32_t)rng_seed + 20261222);
  for (size_t size : {1, 2, 7, 31, 32, 33, 63, 64, 65, 300}) {
    auto words = randomVocabulary(rng, size, size % 2 ? 4 : 9);
    Dictionaries dictionaries({words});
    dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads> tables) {
      for (int i = 0; i < 40 && !HasFatalFailure(); i++) {
        // Half of the texts are terms, cut or not.
        std::string text = randomWord(rng, 0, 8);
        if (i % 2) text = std::next(words.begin(), (ptrdiff_t)(rng() % words.size()))->substr(0, rng() % 8);
        for (int edits = 0; edits <= 2; edits++) {
          for (int flags = 0; flags < 4; flags++) {
            for (int exact : {0, 1, 2, 3, 4, 9}) {
              auto guard = dictionaries.index.pool.rewindScopeGuard();
              expectSimilar(guard.pool(), te, tables, SimilarPattern(text, edits, flags & 1, flags & 2, exact));
            }
          }
        }
      }
    });
  }
}

// Terms that begin with whole code points are one range. When the text ends
// inside a code point, terms that complete it do not begin with the same units.
TEST_F(SimilarTermsTest, exactBeginnings) {
  std::set<std::string> words{"a", "\xd0", "\xd0" "a", "\u0436", "\u0436a", "\u0436\u0438", "\u0438", "\u65e5"};
  Dictionaries dictionaries({words});
  dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads>) {
    auto ranges = [&](std::string_view text) {
      std::vector<SimilarRange> found;
      EXPECT_TRUE(visitSimilar(dictionaries.index.pool, te, nullptr, SimilarPattern(text, 0, true), nullptr,
                               [&](const SimilarRange& range) { found.push_back(range); }));
      return found;
    };
    EXPECT_EQ((std::vector<SimilarRange>{{0, 8, 0}}), ranges(""));
    EXPECT_EQ((std::vector<SimilarRange>{{3, 6, 0}}), ranges("\u0436"));
    EXPECT_EQ((std::vector<SimilarRange>{{1, 2, 0}, {2, 3, 0}}), ranges("\xd0"));
  });
}

// Above 64 units single terms go through the automaton.
TEST_F(SimilarTermsTest, longWords) {
  std::string word(80, 'a');
  std::set<std::string> words{word, word + "b", word + "bbb", word.substr(1), "b" + word, word.substr(16),
                              word.substr(17), "\u00e9" + word.substr(2)};
  Dictionaries dictionaries({words});
  dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads> tables) {
    for (size_t length : {63, 64, 65, 80}) {
      for (int edits = 0; edits <= 2; edits++) {
        expectSimilar(dictionaries.index.pool, te, tables, SimilarPattern(word.substr(0, length), edits));
        expectSimilar(dictionaries.index.pool, te, tables, SimilarPattern(word.substr(0, length), edits, true));
      }
    }
  });
}

TEST_F(SimilarTermsTest, mergesSegmentsBeforeChoosing) {
  std::mt19937 rng((uint32_t)rng_seed + 7);
  std::vector<std::set<std::string>> segments;
  for (int i = 0; i < 4; i++) segments.push_back(randomVocabulary(rng, 150, 5));
  Dictionaries dictionaries(segments);
  auto& pool = dictionaries.index.pool;
  SimilarPattern pattern("abc", 2);

  std::map<std::string, SimilarTerm> expected;
  SimilarTerms similar(pool);
  dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads> tables) {
    int64_t added = 0;
    int64_t counted = 0;
    for (const auto& range : bruteForce(pool, te, pattern)) {
      te.seekOrd(range.lo);
      auto& term = expected[(std::string)(std::string_view)te.term()];
      if (term.stats.empty()) term.stats = pool.make_span_zeroed<Similarity::TermStats>(1);
      term.edits = range.edits;
      term.stats[0].docFreq += te.docFreq();
      term.stats[0].totalTermFreq += te.totalTermFreq();
      counted += te.docFreq();
    }
    ASSERT_TRUE(visitSimilar(pool, te, &tables.back(), pattern, nullptr, [&](const SimilarRange& range) {
      added += similar.add(te, range);
    }));
    EXPECT_EQ(counted, added);
  });
  ASSERT_GT(expected.size(), 20);

  std::vector<SimilarTerm> order;
  for (auto& [word, term] : expected) {
    term.term = word;
    order.push_back(term);
  }
  std::ranges::sort(order, SimilarTerms::better);
  ASSERT_EQ(order.size(), similar.all().size());
  for (size_t count : {(size_t)3, order.size(), order.size() + 1}) {
    auto best = similar.best(count);
    ASSERT_EQ(std::min(count, order.size()), best.size());
    for (size_t i = 0; i < best.size(); i++) {
      EXPECT_EQ(order[i].term, best[i].term);
      EXPECT_EQ(order[i].edits, best[i].edits);
      EXPECT_EQ(order[i].stats[0].docFreq, best[i].stats[0].docFreq);
      EXPECT_EQ(order[i].stats[0].totalTermFreq, best[i].stats[0].totalTermFreq);
    }
  }
}

// The scan says so when the allowance ends it, and charges the same terms
// however many it is allowed: some for a scan without matches, and every match.
// An exact lead saves some.
TEST_F(SimilarTermsTest, stopsAtTheAllowance) {
  std::mt19937 rng((uint32_t)rng_seed + 11);
  Dictionaries dictionaries({randomVocabulary(rng, 1000, 9)});
  auto& pool = dictionaries.index.pool;
  dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads> tables) {
    for (std::string_view text : {"ab", "abcabca", "zzzzzz"}) {
      for (int edits = 0; edits <= 2; edits++) {
        int64_t allTerms = 0;
        for (int flags = 0; flags < 8; flags++) {
          const TermHeads* table = flags & 2 ? &tables.back() : nullptr;
          SimilarPattern pattern(text, edits, flags & 4, true, flags & 1);
          SCOPED_TRACE(describe(pattern));
          int64_t matches = 0;
          auto examined = [&](int64_t limit, bool& complete) {
            Allowance allowance(limit);
            matches = 0;
            complete = visitSimilar(pool, te, table, pattern, &allowance,
                                    [&](const SimilarRange& range) { matches += range.hi - range.lo; });
            return limit - allowance.left;
          };
          bool complete = false;
          int64_t all = examined(1 << 20, complete);
          ASSERT_TRUE(complete);
          EXPECT_GE(all, matches);
          if (flags & 1) {
            EXPECT_LE(all, allTerms);
          } else {
            allTerms = all;
            EXPECT_TRUE(all > 0 || edits == 0);
          }
          if (edits == 0 && !pattern.isPrefix()) {
            FuzzySeekEnum walk(pool, te, pattern);
            while (walk.next()) {}
            EXPECT_EQ(walk.termsVisited(), all);
          }
          EXPECT_EQ(all, examined(all + 1, complete));
          EXPECT_TRUE(complete);
          if (all == 0) continue;
          examined(all / 2, complete);
          EXPECT_FALSE(complete);
        }
      }
    }
  });
}

// Whatever the terms look like, a table does not raise by much what a search is
// charged: five times at most, and one for every 256 heads that it compares.
TEST_F(SimilarTermsTest, chargesNotMuchMoreThanTheWalk) {
  std::mt19937 rng((uint32_t)rng_seed + 29);
  auto letters = [&](size_t atLeast, size_t atMost, uint32_t count = 26) {
    std::string out;
    for (size_t n = atLeast + rng() % (atMost - atLeast + 1); n > 0; n--) out += (char)('a' + rng() % count);
    return out;
  };
  for (int round = 0; round < 12; round++) {
    // Beginnings with endings: from words that have little in common to a few
    // long beginnings of all terms, and words of syllables.
    size_t size = scaleTestWork(20000);
    size_t beginnings = 1 + rng() % (round % 2 ? 50 : 3000);
    size_t length = 1 + rng() % 12;
    uint32_t alphabet = round % 3 ? 26 : 6;
    int parts = 1 + (int)(rng() % 4);
    std::vector<std::string> begins;
    for (size_t i = 0; i < beginnings; i++) begins.push_back(letters(1, length, alphabet));
    std::set<std::string> words;
    for (size_t tries = 0; words.size() < size && tries < 3 * size; tries++) {
      std::string word;
      for (int part = 0; part < parts; part++) word += begins[rng() % beginnings];
      words.insert(word + letters(0, 5, alphabet));
    }
    Dictionaries dictionaries({words});
    dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads> tables) {
      double walks = 0;
      double searches = 0;
      for (int i = 0; i < 400; i++) {
        auto guard = dictionaries.index.pool.rewindScopeGuard();
        te.seekOrd((int64_t)(rng() % (uint64_t)te.numTerms()));
        std::string text((std::string_view)te.term());
        for (size_t n = 1 + rng() % 2; n > 0; n--) text[rng() % text.size()] = (char)('a' + rng() % alphabet);
        if (i & 1) text.resize(std::max<size_t>(3, text.size() * 2 / 3));
        SimilarPattern pattern(text, 1 + i / 2 % 2, i & 1, true, i / 4 % 4);
        auto [lo, hi] = similar::termsWith(te, pattern.exactLead());
        if (hi - lo < 256) continue;  // is walked
        auto charged = [&](const TermHeads* table) {
          Allowance allowance(1 << 30);
          EXPECT_TRUE(visitSimilar(guard.pool(), te, table, pattern, &allowance, [](const SimilarRange&) {}));
          return (double)((1 << 30) - allowance.left);
        };
        auto part = tables.back().within(lo, hi);
        double walk = charged(nullptr);
        double search = charged(&part);
        walks += walk;
        searches += search;
        EXPECT_LE(search, 5 * walk + part.numHeads() / 256 + 4) << describe(pattern);
      }
      EXPECT_LE(searches, 1.5 * walks);
    });
  }
}

// Runs of terms that share a head are long enough to be walked, and some of
// their beginnings end inside a code point that a neighbor completes.
TEST_F(SimilarTermsTest, longRunsOfOneHead) {
  std::mt19937 rng((uint32_t)rng_seed + 5);
  std::set<std::string> words;
  for (std::string beginning : {"abcabc", "abcab\xc3", "abcab\u00e9", "abcab\xc3\xff", "\xe6\x97\u65e5\u65e5" "a"}) {
    for (int i = 0; i < 400; i++) words.insert(beginning + randomWord(rng, 0, 8));
  }
  Dictionaries dictionaries({words});
  dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads> tables) {
    for (int i = 0; i < 100 && !HasFatalFailure(); i++) {
      std::string text = *std::next(words.begin(), (ptrdiff_t)(rng() % words.size()));
      text.resize(rng() % (text.size() + 1));
      text += randomWord(rng, 0, 2);
      for (int exact = 0; exact <= 4; exact++) {
        auto guard = dictionaries.index.pool.rewindScopeGuard();
        expectSimilar(guard.pool(), te, tables, SimilarPattern(text, 1 + i % 2, i & 2, i & 4, exact));
      }
    }
  });
}

// More heads than a kernel compares in one batch, with tops of every size.
TEST_F(SimilarTermsTest, manyHeads) {
  std::mt19937 rng((uint32_t)rng_seed + 3);
  auto words = randomVocabulary(rng, scaleTestWork(20000), 9);
  Dictionaries dictionaries({words});
  dictionaries.eachSegment([&](TermsEnum& te, std::span<const TermHeads> tables) {
    TermHeads::Ordinals forward(tables[0]);
    uint32_t head = 0;
    std::string last;
    for (int64_t ord = 0; ord < te.numTerms(); ord++) {
      te.seekOrd(ord);
      std::string codes = headOf((std::string_view)te.term());
      if (ord > 0 && codes == last) continue;
      last = codes;
      ASSERT_EQ(ord, forward.firstTerm(head));
      ASSERT_EQ(ord, TermHeads::Ordinals(tables[0]).firstTerm(head));
      head++;
    }
    ASSERT_EQ(head, tables[0].numHeads());
    EXPECT_EQ(te.numTerms(), forward.firstTerm(head));

    for (int i = 0; i < 80 && !HasFatalFailure(); i++) {
      auto guard = dictionaries.index.pool.rewindScopeGuard();
      std::string text = randomWord(rng, 1, 9);
      SimilarPattern pattern(text, 1 + i % 2, i & 2, i & 4, i / 8 % 5);
      expectSimilar(guard.pool(), te, tables, pattern);
      if (!TermHeads::helps(pattern)) continue;
      heads::Ranges expected;
      uint64_t compared = tables[0].find(pattern, expected);
      for (const auto& table : tables) {
        heads::Ranges found;
        EXPECT_EQ(compared, table.find(pattern, found));
        EXPECT_TRUE(std::ranges::equal(expected.all(), found.all()));
      }
    }
  });
}

TEST_F(SimilarTermsTest, rejectsOtherTables) {
  auto bytes = buildTermHeads(std::vector<std::string>{"a", "ab", "b"});
  EXPECT_TRUE(TermHeads::parse(bytes));
  EXPECT_FALSE(TermHeads::parse(std::span(bytes).first(bytes.size() - 1)));
  EXPECT_FALSE(TermHeads::parse(std::span(bytes).subspan(1)));
  EXPECT_FALSE(TermHeads::parse({}));
  bytes[bytes.size() - TermHeads::FOOTER_BYTES]++;
  EXPECT_FALSE(TermHeads::parse(bytes));

  auto empty = buildTermHeads(std::vector<std::string>());
  heads::Ranges none;
  EXPECT_EQ(0, TermHeads::parse(empty).value().find(SimilarPattern("a", 2, true), none));
  EXPECT_TRUE(none.all().empty());
}

// A builder holds back up to 1024 heads. They may end anywhere in a chunk, a top
// or a run of terms, and the last ones are fewer.
TEST_F(SimilarTermsTest, buildsTheDocumentedLayout) {
  std::vector<std::vector<std::string>> dictionaries;
  std::mt19937 rng((uint32_t)rng_seed + 23);
  for (size_t size : {0, 1, 64, 5000}) {
    auto words = randomVocabulary(rng, size, 9);
    dictionaries.emplace_back(words.begin(), words.end());
  }
  for (std::vector<int> headsOfTops : {std::vector{1024}, {1024, 1}, {1023, 2}, {1, 3000}, {100, 1000, 30}}) {
    auto& terms = dictionaries.emplace_back();
    char top = 'a';
    for (int count : headsOfTops) {
      for (int head = 0; head < count; head++) {
        for (const char* rest : {"", "a", "b"}) terms.push_back(std::format("{}--{:03x}{}", top, head, rest));
      }
      top++;
    }
  }
  for (const auto& terms : dictionaries) {
    // Each on its own, so that a sanitizer sees a read past the term.
    std::vector<std::vector<char>> bytes;
    for (const auto& term : terms) bytes.emplace_back(term.begin(), term.end());
    auto table = buildTermHeads(bytes | std::views::transform([](const auto& term) { return std::string_view(term.data(), term.size()); }));
    EXPECT_TRUE(layOut(terms) == std::string_view(table.data(), table.size())) << terms.size() << " terms";
  }
}
