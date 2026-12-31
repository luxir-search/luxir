// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <vector>

#include "luxir/query/Closeness.h"
#include "ThreadPerf.h"

namespace luxir {
namespace {

struct ClosenessInput {
  std::array<std::vector<ClosenessPlace>, 6> words;
  std::array<ClosenessSlot, 6> slots;
};

void BM_Closeness(benchmark::State& state) {
  int32_t length = (int32_t)state.range(0);
  size_t slotCount = (size_t)state.range(1);
  bool frequent = state.range(2) != 0;
  // Let frequent three-word titles repeat a word. A distinct list for each
  // slot would make the rare and frequent cases identical at 3+ slots.
  size_t vocabulary = length == 3 && frequent ? 2 : (size_t)length;
  size_t wordCount = std::min(slotCount, vocabulary);
  std::mt19937 rng(72);
  std::array<ClosenessInput, 128> docs;
  std::vector<int32_t> positions((size_t)length);
  size_t maxPlaces = 0;
  size_t totalPlaces = 0;
  for (auto& doc : docs) {
    std::iota(positions.begin(), positions.end(), 0);
    std::shuffle(positions.begin(), positions.end(), rng);
    auto add = [&](size_t word, int32_t position) {
      doc.words[word].push_back({position, position, 1.0f + 0.1f * (float)word});
    };
    for (size_t word = 0; word < wordCount; ++word) add(word, positions[word]);
    if (frequent) {
      for (size_t i = wordCount; i < positions.size(); ++i) {
        if (length == 3 || rng() % 2 == 0) add(rng() % wordCount, positions[i]);
      }
    }
    for (auto& word : doc.words) {
      std::ranges::sort(word, {}, &ClosenessPlace::first);
      maxPlaces = std::max(maxPlaces, word.size());
    }
    for (size_t slot = 0; slot < slotCount; ++slot) {
      doc.slots[slot] = {doc.words[slot % wordCount], {0, (int32_t)slot, (int32_t)slot}};
      totalPlaces += doc.slots[slot].places.size();
    }
  }
  std::vector<ClosenessState> scratch(maxPlaces * ClosenessScratch::BANKS);
  const std::array runs{TypedLayout::Run{0, 0, (int32_t)slotCount, (int32_t)slotCount}};
  const std::array values{ClosenessValue{0, length}};
  auto noFrequentWord = [](int32_t) { return false; };
  size_t i = 0;
#ifdef __linux__
  test::PerfCounts instructions;
  bool counted = instructions.start();
#endif
  for (auto _ : state) {
    const auto& doc = docs[i++ % docs.size()];
    float score = fieldCloseness({std::span(doc.slots).first(slotCount), runs, values,
                                  1.0f, {0.25f, 0.25f}, noFrequentWord}, {scratch});
    benchmark::DoNotOptimize(score);
  }
#ifdef __linux__
  if (counted) {
    auto sample = instructions.stop();
    if (sample.running) state.counters["instructions/doc"] = (double)sample.instructions * sample.scale() / (double)i;
  }
#endif
  state.counters["places/doc"] = (double)totalPlaces / (double)docs.size();
}

BENCHMARK(BM_Closeness)
    ->ArgsProduct({{3, 60, 1000}, {2, 3, 4, 5, 6}, {0, 1}})
    ->ArgNames({"length", "slots", "frequent"});

void BM_ClosenessRepeated(benchmark::State& state) {
  int32_t n = (int32_t)state.range(0);
  constexpr int32_t positions = 512;
  std::vector<ClosenessPlace> places;
  for (int32_t i = 0; i < positions; ++i) places.push_back({i, i, 1.0f});
  std::vector<ClosenessSlot> slots;
  for (int32_t i = 0; i < n; ++i) slots.push_back({places, {0, i, i}});
  const std::array runs{TypedLayout::Run{0, 0, n, n}};
  const std::array values{ClosenessValue{0, positions}};
  const ClosenessField field{slots, runs, values};
  std::vector<ClosenessState> scratch(ClosenessScratch::BANKS * positions);
#ifdef __linux__
  test::PerfCounts instructions;
  bool counted = instructions.start();
#endif
  for (auto _ : state) {
    benchmark::DoNotOptimize(fieldCloseness(field, {scratch}));
  }
#ifdef __linux__
  if (counted) {
    auto sample = instructions.stop();
    if (sample.running) {
      state.counters["instructions/doc"] = (double)sample.instructions * sample.scale() / (double)state.iterations();
    }
  }
#endif
}

BENCHMARK(BM_ClosenessRepeated)->Arg(32)->Arg(64)->Arg(128);

} // namespace
} // namespace luxir
