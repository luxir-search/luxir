// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/Closeness.h"

#include <algorithm>
#include <cassert>
#include <utility>

#include <oneapi/tbb/task_group.h>

#include "luxir/analysis/Analyzer.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "luxir/util/screaming.h"

namespace luxir {

namespace {

constexpr float absent = -1.0f;
constexpr int64_t deviation = 7;
constexpr int64_t maxDistance = TextPosition::GAP;
constexpr float gapWeight[] = {
    0.125f, 0.125f, 0.125f, 0.125f, 0.25f, 0.25f, 0.5f, 1.0f,
    0.5f, 0.25f, 0.25f, 0.125f, 0.125f, 0.125f, 0.125f,
};

// Keep these boundaries even when this file is built with contraction on.
float binary32(float value) {
#if defined(__has_builtin) && __has_builtin(__builtin_assoc_barrier)
  return __builtin_assoc_barrier(value);
#elif defined(__has_builtin) && __has_builtin(__arithmetic_fence)
  return __arithmetic_fence(value);
#else
  volatile float rounded = value;
  return rounded;
#endif
}

float link(float from, float to, int64_t miss) {
  return binary32(binary32(binary32(from + to) * 0.5f) * gapWeight[miss + deviation]);
}

float extend(float previous, float price) {
  return previous == absent ? absent : binary32(previous + price);
}

using Kind = ClosenessPlace::Kind;

} // namespace

class ClosenessKernel {
  const ClosenessField& field;
  ClosenessScratch scratch;
  bool seekLead;
  float best = 0.0f;
  float singleLead = 0.0f;
  size_t visited = 0;

  struct Run {
    int64_t leading;
    int64_t trailing;
    float base;
    float start;
    float whole;
  };

  void visit() {
    if ((++visited & 255) == 0) pollReadRequest();
  }

  void offerLead(size_t value, float possible) {
    if (possible <= best) return;
    auto& pending = field.values.size() == 1 ? singleLead : scratch.leads[value];
    pending = std::max(pending, possible);
  }

  // This is the complete path when every slot has exactly one occurrence in
  // one value. No predecessor search or partial exact state is needed.
  void singlePath(std::span<const ClosenessSlot> slots, const Run& run) {
    const auto value = field.values.front();
    const ClosenessPlace* previous = &slots.front().places.front();
    bool exact = true;
    bool literal = previous->kind == Kind::LITERAL;
    float sum = previous->price;
    float forward = 0.0f;
    float backward = 0.0f;
    for (size_t i = 1; i < slots.size(); ++i) {
      visit();
      const auto& current = slots[i].places.front();
      int64_t gap = (int64_t)slots[i].typed.first - slots[i - 1].typed.last;
      int64_t distance = (int64_t)current.first - previous->last;
      int64_t miss = distance - gap;
      exact &= distance > 0 && distance <= maxDistance && miss == 0;
      if (distance > 0 && distance <= maxDistance && -deviation <= miss && miss <= deviation) {
        forward = binary32(forward + link(previous->price, current.price, miss));
        backward = 0.0f;
        best = std::max(best, forward);
      } else {
        distance = (int64_t)previous->first - current.last;
        miss = distance - gap;
        forward = 0.0f;
        if (distance > 0 && distance <= maxDistance && -deviation <= miss && miss <= deviation
            && previous->kind != Kind::BEGUN && current.kind != Kind::BEGUN) {
          backward = binary32(backward + link(previous->price, current.price, miss));
          best = std::max(best, binary32(0.25f * backward));
        } else {
          backward = 0.0f;
        }
      }
      literal &= current.kind == Kind::LITERAL;
      sum = binary32(sum + current.price);
      previous = &current;
    }
    if (!exact) return;
    int64_t start = (int64_t)slots.front().places.front().first - run.leading;
    bool whole = literal && (int64_t)previous->last + 1 + run.trailing == value.end;
    float share = whole ? run.whole : run.start;
    best = std::max(best, binary32(run.base * sum));
    if (start == value.start) best = std::max(best, binary32(share * sum));
    else if (seekLead && start == (int64_t)value.start + 1) offerLead(0, binary32(share * sum));
  }

  template<bool SingleValue>
  void runPaths(std::span<const ClosenessSlot> slots, const Run& run) {
    auto next = scratch.states.first(scratch.states.size() / 2);
    auto bank = scratch.states.subspan(next.size());
    std::span<ClosenessState> previous;
    for (size_t k = 0; k < slots.size(); ++k) {
      const auto& slot = slots[k];
      assert(slot.places.size() <= next.size());
      visit();
      int64_t gap = k == 0 ? 0 : (int64_t)slot.typed.first - slots[k - 1].typed.last;
      int64_t low = std::max<int64_t>(1, gap - deviation);
      int64_t high = std::min<int64_t>(maxDistance, gap + deviation);
      int64_t forwardIndex = 0;
      int64_t backwardIndex = 0;
      int64_t valueIndex = 0;
      int64_t end = (int64_t)previous.size();
      auto firstAt = [&](int64_t i) { return previous[(size_t)i].first; };
      auto lastAt = [&](int64_t i) { return previous[(size_t)i].last; };
      size_t count = 0;
      bool terminal = k + 1 == slots.size();
      for (size_t i = 0; i < slot.places.size();) {
        visit();
        const auto& place = slot.places[i++];
        ClosenessState state{place.first, place.last, 0, place.price,
                             place.kind == Kind::BEGUN ? absent : place.price, 0.0f, 0.0f, absent,
                             {absent, absent}, {absent, absent}};
        float literalPrice = place.kind == Kind::LITERAL ? place.price : absent;
        for (; i < slot.places.size() && slot.places[i].first == place.first && slot.places[i].last == place.last; ++i) {
          visit();
          const auto& hit = slot.places[i];
          state.price = std::max(state.price, hit.price);
          if (hit.kind != Kind::BEGUN) state.backwardPrice = std::max(state.backwardPrice, hit.price);
          if (hit.kind == Kind::LITERAL) literalPrice = std::max(literalPrice, hit.price);
        }

        if constexpr (!SingleValue) {
          valueIndex = screaming::gallopLowerBound(valueIndex, (int64_t)field.values.size(), (int64_t)place.last + 1,
              [&](int64_t j) { return field.values[(size_t)j].end; });
        }
        assert((size_t)valueIndex < field.values.size());
        state.value = valueIndex;
        const auto value = field.values[(size_t)valueIndex];
        assert(value.start <= place.first && place.first <= place.last && place.last < value.end
               && (int64_t)place.last - place.first <= 1);

        if (k == 0) {
          state.exact = state.price;
          int64_t align = (int64_t)place.first - run.leading - value.start;
          if (align == 0 || (seekLead && align == 1)) {
            state.aligned[align] = state.price;
            state.literal[align] = literalPrice;
          }
        } else if (low <= high) {
          auto forward = [&](const ClosenessState& from, int64_t distance) {
            int64_t miss = distance - gap;
            state.forward = std::max(state.forward, binary32(from.forward + link(from.price, state.price, miss)));
            if (miss == 0 && from.exact != absent) {
              state.exact = std::max(state.exact, binary32(from.exact + state.price));
              for (size_t a = 0; a < 2; ++a) {
                state.aligned[a] = std::max(state.aligned[a], extend(from.aligned[a], state.price));
                if (literalPrice != absent) {
                  state.literal[a] = std::max(state.literal[a], extend(from.literal[a], literalPrice));
                }
              }
            }
          };
          auto backward = [&](const ClosenessState& from, int64_t distance) {
            if (from.backwardPrice == absent) return;
            state.backward = std::max(state.backward,
                binary32(from.backward + link(from.backwardPrice, state.backwardPrice, distance - gap)));
          };
          auto sameValue = [&](const ClosenessState& from) { return SingleValue || from.value == valueIndex; };
          if (end <= 2) {
            // Both bands over the same tiny list fit in one pass.
            for (const auto& from : previous) {
              if (!sameValue(from)) continue;
              int64_t distance = (int64_t)place.first - from.last;
              if (low <= distance && distance <= high) forward(from, distance);
              else if (state.backwardPrice != absent) {
                distance = (int64_t)from.first - place.last;
                if (low <= distance && distance <= high) backward(from, distance);
              }
            }
          } else {
            forwardIndex = screaming::gallopLowerBound(forwardIndex, end, (int64_t)place.first - high, lastAt);
            int64_t forwardEnd = (int64_t)place.first - low;
            for (int64_t j = forwardIndex; j < end && lastAt(j) <= forwardEnd; ++j) {
              const auto& from = previous[(size_t)j];
              if (sameValue(from)) forward(from, (int64_t)place.first - from.last);
            }
            if (state.backwardPrice != absent) {
              backwardIndex = screaming::gallopLowerBound(backwardIndex, end, (int64_t)place.last + low, firstAt);
              int64_t backwardEnd = (int64_t)place.last + high;
              for (int64_t j = backwardIndex; j < end && firstAt(j) <= backwardEnd; ++j) {
                const auto& from = previous[(size_t)j];
                if (sameValue(from)) backward(from, (int64_t)from.first - place.last);
              }
            }
          }
          best = std::max({best, state.forward, binary32(0.25f * state.backward)});
        }
        if (terminal) {
          if (state.exact != absent) {
            best = std::max({best, binary32(run.base * state.exact), binary32(run.start * state.aligned[0])});
            float pending = binary32(run.start * state.aligned[1]);
            if ((int64_t)place.last + 1 + run.trailing == value.end) {
              best = std::max(best, binary32(run.whole * state.literal[0]));
              pending = std::max(pending, binary32(run.whole * state.literal[1]));
            }
            if (seekLead) offerLead((size_t)valueIndex, pending);
          }
        } else {
          next[count++] = state;
        }
      }
      previous = next.first(count);
      std::swap(bank, next);
    }
  }

public:
  ClosenessKernel(const ClosenessField& field, ClosenessScratch scratch)
      : field(field), scratch(scratch), seekLead(field.frequentLead && (field.start > 0 || field.whole > 0)) {}

  float score() {
    if (seekLead && field.values.size() > 1) {
      assert(scratch.leads.size() >= field.values.size());
      for (float& lead : scratch.leads.first(field.values.size())) {
        visit();
        lead = 0.0f;
      }
    }
    bool singleValue = field.values.size() == 1;
    for (size_t first = 0, end; first < field.slots.size(); first = end) {
      visit();
      const auto& word = field.slots[first].typed;
      end = first + 1;
      if (word.run < 0) continue;
      bool single = field.slots[first].places.size() == 1;
      while (end < field.slots.size() && field.slots[end].typed.run == word.run) {
        visit();
        single &= field.slots[end++].places.size() == 1;
      }
      auto slots = field.slots.subspan(first, end - first);
      float base = slots.size() == 1 ? 0.0f : 1.0f;
      float start = binary32(base + field.start);
      Run run{word.first, (int64_t)field.runs[(size_t)word.run].end - 1 - slots.back().typed.last,
              base, start, binary32(start + field.whole)};
      if (singleValue && single) singlePath(slots, run);
      else if (singleValue) runPaths<true>(slots, run);
      else runPaths<false>(slots, run);
    }
    // Resolve a value at most once, after scoring paths independent of gb21.
    if (seekLead) {
      if (field.values.size() == 1) {
        if (singleLead > best && (*field.frequentLead)(field.values.front().start)) best = singleLead;
      } else {
        for (size_t v = 0; v < field.values.size(); ++v) {
          visit();
          if (scratch.leads[v] > best && (*field.frequentLead)(field.values[v].start)) best = scratch.leads[v];
        }
      }
    }
    return binary32(field.factor * best);
  }
};

float fieldCloseness(const ClosenessField& field, ClosenessScratch scratch) {
  if (field.factor == 0.0f || field.values.empty()) return 0.0f;
  return ClosenessKernel(field, scratch).score();
}

} // namespace luxir
