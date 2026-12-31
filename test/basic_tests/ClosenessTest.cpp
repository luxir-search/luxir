// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <random>
#include <stop_token>
#include <tuple>
#include <vector>

#include "luxir/analysis/Analyzer.h"
#include "luxir/query/Closeness.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "test/TypoOracle.h"

namespace luxir {
namespace {

using Kind = ClosenessPlace::Kind;
using Pass = ClosenessSlot::Pass;
using Oracle = test::TypoOracle;

float score(ClosenessField field) {
  size_t largest = 0;
  std::vector<ClosenessSlot> slots(field.slots.begin(), field.slots.end());
  for (auto& slot : slots) {
    largest = std::max(largest, slot.places.size());
    for (const auto& place : slot.places) slot.widest = std::max(slot.widest, place.last - place.first);
  }
  field.slots = slots;
  std::vector<ClosenessState> scratch(ClosenessScratch::BANKS * largest);
  std::vector<float> leads(field.values.size());
  return fieldCloseness(field, {scratch, leads});
}

float product(const ClosenessField& field, std::span<const uint8_t> frequent, float start, float whole) {
  Oracle::Field shares{.start = start, .whole = whole};
  float best = 0.0f;
  for (size_t v = 0; v < field.values.size(); ++v) {
    const auto interval = field.values[v];
    for (size_t i = 0; i < field.slots.size();) {
      size_t first = i++;
      auto typed = field.slots[first].typed;
      if (typed.run < 0) continue;
      while (i < field.slots.size() && field.slots[i].typed.run == typed.run) ++i;
      Oracle::Slots slots(i - first);
      std::vector<Oracle::Pass> passes;
      std::vector<int32_t> gaps;
      for (size_t j = first; j < i; ++j) {
        passes.push_back((Oracle::Pass)field.slots[j].pass);
        if (j > first) gaps.push_back(field.slots[j].typed.first - field.slots[j - 1].typed.last);
        for (const auto& place : field.slots[j].places) {
          if (place.first < interval.start || place.last >= interval.end) continue;
          slots[j - first].push_back({place.first, place.last, place.price, place.kind == Kind::LITERAL,
                                     place.kind == Kind::BEGUN});
        }
      }
      int32_t trailing = field.runs[(size_t)typed.run].end - 1 - field.slots[i - 1].typed.last;
      best = std::max(best, Oracle::occurrenceProduct(slots, gaps, {interval.start, interval.end},
                                                    frequent[v], typed.first, trailing, shares, passes));
    }
  }
  return field.factor * best;
}

TEST(ClosenessTest, ExactPredecessorsWithEqualEndsCompete) {
  const std::array left{ClosenessPlace{0, 1, 5.0f, Kind::FINISHED}, ClosenessPlace{1, 1, 2.0f}};
  const std::array right{ClosenessPlace{2, 2, 4.0f}};
  const std::array slots{ClosenessSlot{left, {0, 0, 0}}, ClosenessSlot{right, {0, 1, 1}}};
  const std::array runs{TypedLayout::Run{0, 0, 2, 2}};
  const std::array values{ClosenessValue{0, 3}};
  EXPECT_EQ(score({slots, runs, values}), 11.25f);
}

TEST(ClosenessTest, TiesKeepEachPriceAndEachWidth) {
  const std::array left{ClosenessPlace{0, 0, 2.0f}, ClosenessPlace{0, 0, 3.0f, Kind::FINISHED},
                        ClosenessPlace{0, 0, 16.0f, Kind::BEGUN}, ClosenessPlace{0, 1, 26.0f, Kind::FINISHED}};
  const std::array right{ClosenessPlace{1, 1, 32.0f}};
  std::array slots{ClosenessSlot{left, {0, 0, 0}}, ClosenessSlot{right, {0, 1, 1}}};
  const std::array runs{TypedLayout::Run{0, 0, 2, 2}};
  const std::array values{ClosenessValue{0, 2}};
  EXPECT_EQ(score({slots, runs, values}), 60.0f);
  std::swap(slots[0].places, slots[1].places);
  EXPECT_EQ(score({slots, runs, values}), 4.375f);
}

TEST(ClosenessTest, HolesAndEvidenceBelongToTheSameValue) {
  const std::array values{ClosenessValue{0, 0}, ClosenessValue{100, 101}, ClosenessValue{201, 206}};
  const std::array place{ClosenessPlace{203, 203, 4.0f}};
  const std::array runs{TypedLayout::Run{0, 0, 1, 4}};
  const std::array slots{ClosenessSlot{place, {0, 1, 1}}};
  std::vector<int32_t> asked;
  auto frequent = [&](int32_t start) {
    asked.push_back(start);
    return start == 100;
  };
  ClosenessField field{.slots = slots, .runs = runs, .values = values, .shares = {0.0f, 0.25f}, .frequentLead = frequent};
  EXPECT_EQ(score(field), 0.0f);
  EXPECT_EQ(asked, (std::vector<int32_t>{201}));
  auto actual = [&](int32_t start) {
    asked.push_back(start);
    return start == 201;
  };
  field.frequentLead.emplace(actual);
  EXPECT_EQ(score(field), 1.0f);  // whole survives with start zero
  EXPECT_EQ(asked, (std::vector<int32_t>{201, 201}));

  field.values = {};
  EXPECT_EQ(score(field), 0.0f);
  EXPECT_EQ(asked.size(), 2u);
}

TEST(ClosenessTest, ResolveOnlyCompetitiveEvidenceOncePerValue) {
  const std::array left{ClosenessPlace{1, 1, 2.0f}};
  std::array right{ClosenessPlace{0, 0, 4.0f}};
  const std::array runs{TypedLayout::Run{0, 0, 1, 1}, TypedLayout::Run{0, 1, 2, 1},
                        TypedLayout::Run{0, 2, 3, 2}};
  const std::array slots{ClosenessSlot{left, {0, 0, 0}}, ClosenessSlot{left, {1, 0, 0}},
                         ClosenessSlot{right, {2, 0, 0}}};
  const std::array values{ClosenessValue{0, 2}};
  int probes = 0;
  auto frequent = [&](int32_t) { ++probes; return true; };
  ClosenessField field{.slots = slots, .runs = runs, .values = values, .frequentLead = frequent};
  EXPECT_EQ(score(field), 2.0f);
  EXPECT_EQ(probes, 0);
  right[0].price = 1.0f;
  EXPECT_EQ(score(field), 1.0f);
  EXPECT_EQ(probes, 1);
}

TEST(ClosenessTest, LinksUseEndToStartAndStayInsideAValue) {
  const std::array left{ClosenessPlace{10, 11, 4.0f, Kind::FINISHED}};
  std::array right{ClosenessPlace{111, 111, 4.0f}};
  std::array slots{ClosenessSlot{left, {0, 0, 0}}, ClosenessSlot{right, {0, 100, 100}}};
  const std::array runs{TypedLayout::Run{0, 0, 2, 101}};
  const std::array one{ClosenessValue{0, 150}};
  EXPECT_EQ(score({slots, runs, one}), 8.0f);
  const std::array two{ClosenessValue{0, 12}, ClosenessValue{111, 150}};
  EXPECT_EQ(score({slots, runs, two}), 0.0f);
  ++right[0].first;
  ++right[0].last;
  EXPECT_EQ(score({slots, runs, one}), 0.0f);
  slots[1].typed = {-1, 0, 0};
  EXPECT_EQ(score({slots, runs, one}), 0.0f);
}

TEST(ClosenessTest, NoContractedLinkAddition) {
  const float d = std::numeric_limits<float>::denorm_min();
  ASSERT_EQ(std::bit_cast<uint32_t>(std::fma(0.5f, d, d)), 2u);
  std::array places{ClosenessPlace{0, 0, d}, ClosenessPlace{1, 1, d}, ClosenessPlace{2, 2, 0.0f}};
  std::array<ClosenessSlot, 4> slots;
  // A missing fourth slot excludes the exact-run award. Test both the
  // singleton and general recurrence.
  for (size_t i = 0; i < 3; ++i) slots[i] = {std::span(places).subspan(i, 1), {0, (int32_t)i, (int32_t)i}};
  slots[3] = {{}, {0, 3, 3}};
  const std::array runs{TypedLayout::Run{0, 0, 4, 4}};
  const std::array values{ClosenessValue{0, 3}};
  EXPECT_EQ(std::bit_cast<uint32_t>(score({slots, runs, values})), 1u);

  // Keep a complete three-slot run but put the second actual link off exact.
  // Its H multiplication underflows before the separate chain addition.
  std::array same{ClosenessValue{0, 5}};
  slots[2].typed.first = slots[2].typed.last = 3;
  EXPECT_EQ(std::bit_cast<uint32_t>(score({std::span(slots).first(3), runs, same})), 1u);
}

TEST(ClosenessTest, RandomAgainstProduct) {
  constexpr int32_t gaps[]{0, 1, 2, 7, 8, 99, 100, 101};
  for (uint32_t seed : {0x420313adu, 127u, 24913u}) {
    std::mt19937 rng(seed);
    auto random = [&](size_t n) { return rng() % n; };
    for (int trial = 0; trial < 5000; ++trial) {
      SCOPED_TRACE(::testing::Message() << seed << ' ' << trial);
      size_t n = 1 + random(6);
      size_t valueCount = 1 + random(3);
      std::vector<TypedLayout::Run> runs;
      std::array<std::vector<ClosenessPlace>, 6> occurrences;
      std::array<ClosenessSlot, 6> slots;
      std::array<ClosenessValue, 3> values;
      std::array<uint8_t, 3> frequent{};
      int32_t start = 0;
      for (size_t v = 0; v < valueCount; ++v) {
        int32_t length = (int32_t)random(7);
        int32_t hole = random(3) == 0 ? (int32_t)random(length + 1) : length;
        int32_t extra = hole < length ? 92 + (int32_t)random(17) : 0;
        values[v] = {start, start + length + extra};
        frequent[v] = (uint8_t)random(2);
        for (int32_t i = 0; i < length; ++i) {
          int32_t first = start + i + (i >= hole ? extra : 0);
          for (size_t stack = random(4); stack > 0; --stack) {
            auto& list = occurrences[random(n)];
            int32_t width = random(3) == 0 ? (int32_t)random(7) : 0;
            if (i + width >= (i < hole ? hole : length)) width = 0;
            float price = std::ldexp((float)random(10000) / 37.0f, (int)random(180) - 150);
            list.push_back({first, first + width, price, (Kind)random(3)});
          }
        }
        start = values[v].end + TextPosition::GAP;
      }
      int32_t last = 0;
      for (size_t i = 0; i < n; ++i) {
        auto& places = occurrences[i];
        std::ranges::sort(places, {}, [](const auto& p) { return std::pair(p.first, p.last); });
        bool newRun = runs.empty() || random(5) == 0;
        int32_t first = newRun ? (int32_t)random(3) : last + gaps[random(std::size(gaps))];
        if (newRun) runs.push_back({0, (int32_t)i, 0, 0});
        last = first + (int32_t)random(2);
        runs.back().end = last + 1 + (int32_t)random(3);
        runs.back().endPlace = (int32_t)i + 1;
        slots[i] = {places, {(int32_t)runs.size() - 1, first, last}};
        bool inside = i > 1 && slots[i - 2].typed.run == slots[i].typed.run;
        if (inside && slots[i - 2].pass == Pass::NEVER && random(3) != 0) slots[i - 1].pass = (Pass)(1 + random(2));
      }
      std::array<int, 3> calls{};
      auto lead = [&](int32_t position) {
        size_t at = 0;
        while (at < valueCount && values[at].start != position) ++at;
        if (at == valueCount) {
          ADD_FAILURE() << "no value at the requested start";
          return false;
        }
        EXPECT_EQ(++calls[at], 1);
        return frequent[at] != 0;
      };
      float factor = (float)random(101) / 100.0f;
      float startShare = (float)random(101) / 100.0f;
      float wholeShare = (float)random(101) / 100.0f;
      ClosenessField field{std::span(slots).first(n), runs, std::span(values).first(valueCount),
                           factor, {startShare, wholeShare}, lead};
      EXPECT_EQ(std::bit_cast<uint32_t>(score(field)),
                std::bit_cast<uint32_t>(product(field, std::span(frequent).first(valueCount), startShare, wholeShare)));
    }
  }
}

TEST(ClosenessTest, WidePredecessorLinksDirectlyAndAcrossAnOptionalSlot) {
  const std::array left{ClosenessPlace{0, 20, 10.0f, Kind::FINISHED}, ClosenessPlace{3, 3, 1.0f},
                        ClosenessPlace{4, 4, 1.0f}};
  const std::array right{ClosenessPlace{21, 21, 8.0f}};
  const std::array values{ClosenessValue{0, 22}};
  for (bool pass : {false, true}) {
    std::vector<ClosenessSlot> slots{{left, {0, 0, 0}}};
    if (pass) slots.push_back({{}, {0, 1, 1}, Pass::ANY});
    auto end = (int32_t)slots.size();
    slots.push_back({right, {0, end, end}});
    const std::array runs{TypedLayout::Run{0, 0, end + 1, end + 1}};
    const ClosenessField field{slots, runs, values, 1.0f, {0.0f, 0.0f}};
    EXPECT_FLOAT_EQ(18.0f, score(field)) << pass;
  }
}

TEST(ClosenessTest, RepeatedSlotsAndCancellation) {
  constexpr int32_t n = 160;
  std::vector<ClosenessPlace> places;
  for (int32_t i = 0; i < 2 * n; ++i) places.push_back({i, i, 1.0f});
  std::vector<ClosenessSlot> slots;
  for (int32_t i = 0; i < n; ++i) slots.push_back({places, {0, i, i}});
  const std::array runs{TypedLayout::Run{0, 0, n, n}};
  const std::array values{ClosenessValue{0, 2 * n}};
  EXPECT_EQ(score({slots, runs, values}), 1.25f * n);

  RequestControl control;
  std::stop_source stop;
  stop.request_stop();
  control.setStopToken(stop.get_token());
  ReadFrameBinding read({nullptr, &control});
  EXPECT_THROW(score({slots, runs, values}), RequestInterrupted);

  std::vector<ClosenessPlace> stack(1024, {0, 0, 1.0f});
  const std::array stacked{ClosenessSlot{stack, {0, 0, 0}}};
  const std::array one{TypedLayout::Run{0, 0, 1, 1}};
  EXPECT_THROW(score({stacked, one, values}), RequestInterrupted);
}

} // namespace
} // namespace luxir
