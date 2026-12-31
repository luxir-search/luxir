// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cmath>
#include <random>
#include <stop_token>

#include "luxir/search/HighlightFragments.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/util/ApiError.h"

namespace luxir::highlight {
namespace {

class HighlightFragmentsTest : public testing::Test {
protected:
  RequestControl control;
  std::pmr::unsynchronized_pool_resource scratch;
  std::pmr::monotonic_buffer_resource output;

  std::vector<std::string> run(std::initializer_list<std::string_view> values, std::vector<Match> matches,
      std::initializer_list<size_t> tf, unsigned window, Options options,
      std::vector<Mark> marks = {}) {
    if (marks.empty()) for (const auto& m : matches) marks.push_back({m.value, m.core});
    auto fragments = select(values, matches, tf, window, options, control, scratch);
    auto val = render(values, fragments, marks, options, control, scratch, output);
    std::vector<std::string> strings;
    for (const auto& part : std::get<api::ArrVal>(val.kind).v) strings.emplace_back(part.asString());
    return strings;
  }
};

TEST_F(HighlightFragmentsTest, rareFirstThenCoverageAndTextOrder) {
  std::vector<Match> hits{{0, 0, 0, 0, {0, 1}}, {0, 0, 1, 1, {2, 3}},
                         {0, 1, 8, 8, {8, 9}}, {0, 2, 15, 15, {15, 16}}};
  EXPECT_EQ((std::vector<std::string>{"<em>b</em>"}),
      run({"a a.....b......c"}, hits, {2, 1, 1}, 2, {1, 1}));
  EXPECT_EQ((std::vector<std::string>{"<em>a</em> <em>a</em>", "<em>b</em>", "<em>c</em>"}),
      run({"a a.....b......c"}, hits, {2, 1, 1}, 2, {3, 1}));
}

TEST_F(HighlightFragmentsTest, longPhraseWindowCanContainAnotherUnitWithoutClipping) {
  std::vector<Match> hits{{0, 0, 0, 8, {0, 9}}, {0, 1, 2, 2, {2, 3}},
                         {0, 2, 5, 10, {5, 11}}, {0, 3, 11, 11, {12, 13}}};
  EXPECT_EQ((std::vector<std::string>{"<em>a</em> <em>b</em>     <em>c</em>", "<em>y</em>"}),
      run({"a b     c x y"}, hits, {1, 1, 2, 1}, 2, {2, 1},
          {{0, {0, 1}}, {0, {2, 3}}, {0, {8, 9}}, {0, {12, 13}}}));
}

TEST_F(HighlightFragmentsTest, shortValueAndWholeMode) {
  std::string repeated;
  std::vector<Match> hits;
  for (uint32_t i = 0; i < 70; ++i) {
    repeated += "a ";
    hits.push_back({0, 0, i, i, {2 * i, 2 * i + 1}});
  }
  hits.push_back({1, 0, 71, 71, {0, 1}});
  auto strings = run({repeated, "a!"}, hits, {71}, 25, {2, 150});
  ASSERT_EQ(2u, strings.size());
  EXPECT_EQ("<em>a</em>!", strings[1]);
  EXPECT_EQ(70 * std::string_view("<em>a</em> ").size(), strings[0].size());
  EXPECT_EQ(strings, run({repeated, "a!"}, hits, {71}, 1, {0, 1}));
}

TEST_F(HighlightFragmentsTest, distantMatchesAndIndivisibleToken) {
  std::string value = "red" + std::string(20000, ' ') + "blue";
  for (auto second : {1, 20003}) {
    EXPECT_EQ((std::vector<std::string>{"<em>red</em>", "<em>blue</em>"}),
        run({value}, {{0, 0, 0, 0, {0, 3}}, {0, 1, (uint32_t)second, (uint32_t)second, {20003, 20007}}},
            {1, 1}, 25, {3, 150}));
  }
  EXPECT_EQ((std::vector<std::string>{"<em>abcdefgh</em>"}),
      run({"abcdefgh tail"}, {{0, 0, 0, 0, {0, 8}}}, {1}, 1, {1, 3}));
}

TEST_F(HighlightFragmentsTest, sentenceWordAndCodePointEdges) {
  EXPECT_EQ((std::vector<std::string>{"Two <em>hit</em>."}),
      run({"Previous sentence. Two hit. Tail"}, {{0, 0, 0, 0, {23, 26}}}, {1}, 1, {1, 11}));
  EXPECT_EQ((std::vector<std::string>{"<em>hit</em> after"}),
      run({"a longword hit after following"}, {{0, 0, 0, 0, {11, 14}}}, {1}, 1, {1, 10}));
  EXPECT_EQ((std::vector<std::string>{"\xe4\xb8\xad<em>\xe6\x96\x87</em>\xe5\xad\x97"}),
      run({"\xe5\x89\x8d\xe5\x89\x8d\xe4\xb8\xad\xe6\x96\x87\xe5\xad\x97\xe5\x90\x8e"},
          {{0, 0, 0, 0, {9, 12}}}, {1}, 1, {1, 3}));
}

TEST_F(HighlightFragmentsTest, sentenceStartAndValueEnd) {
  EXPECT_EQ((std::vector<std::string>{"One two <em>hit</em>"}),
      run({"Prev.   One two hit tail"}, {{0, 0, 0, 0, {16, 19}}}, {1}, 1, {1, 11}));
  std::string text = "Preceding sentence with filler. One hit. Tail text";
  auto start = (uint32_t)text.find("hit");
  EXPECT_EQ((std::vector<std::string>{"One <em>hit</em>. Tail text"}),
      run({text}, {{0, 0, 0, 0, {start, start + 3}}}, {1}, 1, {1, 18}));
}

TEST_F(HighlightFragmentsTest, sentenceStartAfterPreviousFragment) {
  EXPECT_EQ((std::vector<std::string>{"<em>red</em>.", "blue <em>hit</em>"}),
      run({"red. blue hit"}, {{0, 0, 0, 0, {0, 3}}, {0, 1, 2, 2, {10, 13}}},
          {1, 1}, 1, {2, 8}));
}

TEST_F(HighlightFragmentsTest, touchingHanMarksAllowBoundedSnippets) {
  std::string value;
  std::vector<Match> matches;
  for (uint32_t i = 0; i < 300; ++i) {
    value += "\xe4\xb8\xad";
    matches.push_back({0, 0, i, i, {3 * i, 3 * (i + 1)}});
  }
  auto fragments = run({value}, matches, {300}, 25, {3, 150});
  ASSERT_FALSE(fragments.empty());
  for (const auto& text : fragments) ASSERT_LE(text.size(), 450 + 9);
}

TEST_F(HighlightFragmentsTest, contextShowsAllWholeMarksAndCutsBetweenTouchingOnes) {
  EXPECT_EQ((std::vector<std::string>{"<em>hitnear</em>"}),
      run({"       hitnearfaraway"}, {{0, 0, 0, 0, {7, 10}}}, {1}, 1, {1, 10},
          {{0, {7, 10}}, {0, {10, 14}}, {0, {14, 21}}}));
}

TEST_F(HighlightFragmentsTest, markCutOnBothSidesOfFragmentBoundary) {
  EXPECT_EQ((std::vector<std::string>{"<em>a</em>/", "/<em>b</em>"}),
      run({"a/abcdef/b abcdef"},
          {{0, 0, 0, 0, {0, 1}}, {0, 1, 1, 1, {2, 8}}, {0, 2, 2, 2, {9, 10}},
           {0, 1, 3, 3, {11, 17}}}, {1, 2, 1}, 1, {2, 7}));
}

TEST_F(HighlightFragmentsTest, trimmingContextContinuesPastTheNextMark) {
  // A mapping char filter can include the trailing space in x's source span.
  EXPECT_EQ((std::vector<std::string>{"<em>a</em>"}),
      run({"a abc def gh ij abc def gh"},
          {{0, 0, 0, 0, {0, 1}}, {0, 1, 1, 1, {2, 6}}, {0, 2, 2, 2, {6, 12}},
           {0, 1, 4, 4, {16, 20}}, {0, 2, 5, 5, {20, 26}}}, {1, 2, 2}, 1, {1, 10}));
}

TEST_F(HighlightFragmentsTest, distanceCutOnStackedMatches) {
  std::vector<Match> stacked{{0, 1, 0, 0, {4, 5}}, {0, 0, 0, 0, {0, 1}}};
  EXPECT_EQ((std::vector<std::string>{"<em>a</em>"}), run({"a   b"}, stacked, {1, 1}, 1, {1, 1}));
  std::ranges::reverse(stacked);
  EXPECT_EQ((std::vector<std::string>{"<em>a</em>"}), run({"a   b"}, stacked, {1, 1}, 1, {1, 1}));
}

TEST_F(HighlightFragmentsTest, crossingMarkFromAnotherVariantDoesNotWidenCore) {
  std::vector<Match> matches{{0, 0, 0, 0, {0, 14}}, {0, 1, 7, 7, {7, 10}},
                             {0, 0, 15, 15, {15, 19}}};
  EXPECT_EQ((std::vector<std::string>{"-<em>red</em>-"}),
      run({"abcdef-red-xyz abcq"}, matches, {2, 1}, 5, {1, 5}));
}

TEST_F(HighlightFragmentsTest, windowSelectionAgreesWithBruteForce) {
  std::mt19937 rng(861);
  std::string text(180, 'a');
  std::string_view values[] = {text};
  for (int iter = 0; iter < 100; ++iter) {
    std::vector<Match> matches;
    size_t tf[5] = {};
    for (uint32_t i = 0; i < 45; ++i) {
      uint32_t first = (uint32_t)(rng() % 65);
      uint32_t last = first + (uint32_t)(rng() % 8);
      uint32_t unit = (uint32_t)(rng() % 5);
      matches.push_back({0, unit, first, last, {first, last + 1}});
      ++tf[unit];
    }
    uint32_t window = 1 + (uint32_t)(rng() % 10);
    using Score = std::tuple<int64_t, int64_t, int, int>;
    struct Pick { uint32_t first, end; Bytes core; };
    std::vector<Pick> chosen;
    unsigned covered = 0;
    for (int pick = 0; pick < 6; ++pick) {
      std::optional<Score> best;
      Pick winner{};
      unsigned winnerUnits = 0;
      for (auto start : matches) {
        uint32_t end = start.first + window;
        uint32_t last = start.first;
        unsigned units = 0;
        int count = 0;
        for (auto m : matches) {
          if (m.first < start.first || std::min(m.last, m.first + window - 1) >= end) continue;
          units |= 1u << m.unit;
          last = std::max(last, m.last);
          ++count;
        }
        uint32_t extent = std::max(end, last + 1);
        if (std::ranges::any_of(chosen, [&](auto old) { return old.first < extent && start.first < old.end; })) continue;
        int64_t gain = 0, total = 0;
        for (unsigned unit = 0; unit < std::size(tf); ++unit) {
          if (!(units & (1u << unit))) continue;
          auto weight = std::llround(std::log1p((double)text.size() / (6 * (double)tf[unit])) * (1 << 20));
          total += weight;
          if (!(covered & (1u << unit))) gain += weight;
        }
        Score score(gain, total, count, -(int)start.first);
        if (!best || score > *best) {
          best = score;
          winner = {start.first, extent, {start.first, last + 1}};
          winnerUnits = units;
        }
      }
      if (!best) break;
      chosen.push_back(winner);
      covered |= winnerUnits;
    }
    std::ranges::sort(chosen, {}, &Pick::first);
    auto actual = select(values, matches, tf, window, {6, 80}, control, scratch);
    ASSERT_EQ(chosen.size(), actual.size()) << iter;
    for (size_t i = 0; i < chosen.size(); ++i) {
      EXPECT_EQ(chosen[i].core.start, actual[i].core.start) << iter;
      EXPECT_EQ(chosen[i].core.end, actual[i].core.end) << iter;
    }
  }
}

class StopOnAllocation final : public std::pmr::memory_resource {
  std::pmr::memory_resource& upstream;
  std::stop_source& stop;
  size_t size, alignment;

  void* do_allocate(size_t bytes, size_t align) override {
    auto* ptr = upstream.allocate(bytes, align);
    if (stop.stop_requested()) ++allocationsAfterStop;
    else if (bytes == size && align == alignment) stop.request_stop();
    return ptr;
  }
  void do_deallocate(void* ptr, size_t bytes, size_t align) override {
    upstream.deallocate(ptr, bytes, align);
  }
  bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }

public:
  size_t allocationsAfterStop = 0;
  StopOnAllocation(std::pmr::memory_resource& upstream, std::stop_source& stop,
                   size_t size, size_t alignment)
      : upstream(upstream), stop(stop), size(size), alignment(alignment) {}
};

TEST_F(HighlightFragmentsTest, scratchLimit) {
  std::string_view values[] = {"abc"};
  Match matches[] = {{0, 0, 0, 0, {0, 3}}};
  size_t tf[] = {1};
  RequestMemTracker tracker(1);
  RequestMemResource mr(tracker, "selection");
  EXPECT_THROW(select(values, matches, tf, 1, {}, control, mr), ResourceExhaustedError);
}

TEST_F(HighlightFragmentsTest, cancelsBetweenPicks) {
  std::string_view values[] = {"a  b"};
  Match matches[] = {{0, 0, 0, 0, {0, 1}}, {0, 1, 1, 1, {3, 4}}};
  size_t tf[] = {1, 1};
  std::stop_source stop;
  control.bindCancellation(stop.get_token());
  RequestMemTracker tracker(0);
  RequestMemResource tracked(tracker, "selection");
  StopOnAllocation mr(tracked, stop, sizeof(Fragment), alignof(Fragment));
  EXPECT_THROW(select(values, matches, tf, 1, {2, 1}, control, mr), RequestInterrupted);
  EXPECT_EQ(0u, mr.allocationsAfterStop);
  EXPECT_EQ(0u, tracker.bytes());
}

TEST_F(HighlightFragmentsTest, cancelsBetweenRenderedFragments) {
  std::string_view values[] = {"a  b"};
  Fragment fragments[] = {{0, {0, 1}, {0, 1}}, {0, {3, 4}, {3, 4}}};
  Mark marks[] = {{0, {0, 1}}, {0, {3, 4}}};
  std::stop_source stop;
  control.bindCancellation(stop.get_token());
  RequestMemTracker tracker(0);
  RequestMemResource tracked(tracker, "rendering");
  StopOnAllocation out(output, stop, std::string_view("<em>a</em>").size(), alignof(char));
  EXPECT_THROW(render(values, fragments, marks, {}, control, tracked, out), RequestInterrupted);
  EXPECT_EQ(0u, out.allocationsAfterStop);
  EXPECT_EQ(0u, tracker.bytes());
}

} // namespace
} // namespace luxir::highlight
