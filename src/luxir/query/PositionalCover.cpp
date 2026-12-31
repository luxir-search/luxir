// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "PositionalCover.h"

#include <array>
#include <format>
#include <limits>
#include <map>
#include <memory_resource>
#include <unordered_map>
#include <vector>

namespace luxir {

namespace {

struct ReadWork {
  TermReadResolver::Checkpoint checkpoint;
  size_t done = 0;
  void step() { if (!(done++ % 256)) checkpoint(); }
};

} // namespace

void PositionalCover::profileSlots(Query::Context& context, CachedFieldInfo& field, size_t segment,
                                  std::span<const std::string_view> words, std::span<const size_t> chosen,
                                  bool missing) {
  if (!profile) {
    profile = context.planningContext().profiles->addQueryProfile(
        std::format("common_grams({})", field.segInfos.name()));
    if (!profile) return;
    profile->pieces.resize(context.numSegments());
  }
  auto& piece = profile->pieces[segment];
  piece.wire.kind = "common_grams";
  piece.wire.segment = (int32_t)segment;
  piece.wire.max_doc = context.topReader.segments()[segment].maxDoc();
  std::string detail = missing ? "absent [" : "slots [";
  for (size_t i = 0; i < chosen.size(); ++i) {
    if (i) detail += ", ";
    size_t word = chosen[i] / 2;
    detail += words[word];
    if (chosen[i] % 2 != 0) {
      detail += ' ';
      detail += words[word + 1];
    }
  }
  detail += ']';
  piece.details.push_back(std::move(detail));
}

void PositionalCover::profilePair(Query::Context& context, CachedFieldInfo& field,
                                 std::span<const std::string_view> words, const CommonGramLookup& pair) {
  if (!context.planningContext().profiles || pair.covered.none()) return;
  constexpr std::array<size_t, 1> chosen{1};
  for (size_t segment = 0; segment < context.numSegments(); ++segment) {
    if (pair.covered.test(segment)) {
      profileSlots(context, field, segment, words, chosen, !pair.term || !pair.term->statsState(segment));
    }
  }
}

void PositionalCover::plan(Query::Context& context, CachedFieldInfo& field,
                           const PositionalSlots& words, CachedFieldInfo* grams, bool residentOnly,
                           const Query* owner, bool scored, std::span<const int32_t> upper) {
  auto parts = grams ? context.commonGramSegments(*grams, upper) : SegmentSet::empty();
  if (parts.none()) {
    if (owner) bindStreams(context, *owner, field, words, scored, nullptr, upper, nullptr);
    return;
  }
  auto& planning = context.planningContext();
  RequestMemResource memory(planning.memoryTracker, field.segInfos.name(), "positional cover");
  std::pmr::vector<const CommonGramLookup*> pairs(words.facts.size() - 1, nullptr, &memory);
  std::pmr::map<std::pair<std::string_view, std::string_view>, CommonGramLookup> distinct(&memory);
  std::pmr::vector<StreamUse> stats(&memory);
  ReadWork work{planning.termReadCheckpoint};
  bool anyCovered = false;
  for (size_t i = 0; i < pairs.size(); ++i) {
    work.step();
    if (!words.facts[i] || !words.facts[i + 1]
        || (int64_t)words.positions[i + 1] - words.positions[i] != 1) continue;
    auto [entry, inserted] = distinct.try_emplace(std::pair{words.keys[i], words.keys[i + 1]});
    auto& pair = entry->second;
    if (inserted) {
      pair = context.prepareCommonGram(*grams, words.keys[i], *words.facts[i], words.keys[i + 1], *words.facts[i + 1],
                                       parts, residentOnly);
      if (!residentOnly && pair.term && pair.field->staged())
        stats.push_back({pair.field, pair.term, pair.key, nullptr, TERM_STATS});
      anyCovered |= !pair.covered.none();
    }
    if (!pair.covered.none()) pairs[i] = &pair;
  }
  if (!stats.empty()) context.readCommonGramStats(stats);
  if (anyCovered) select(context, field, words, parts, pairs, &memory);
  if (owner) {
    PairFields fields(&memory);
    for (const auto& [key, pair] : distinct) {
      work.step();
      if (pair.term) fields.try_emplace(pair.term, pair.field);
    }
    bindStreams(context, *owner, field, words, scored, nullptr, upper, &fields);
  }
}

void PositionalCover::select(Query::Context& context, CachedFieldInfo& field, const PositionalSlots& words,
                             SegmentSet parts, std::span<const CommonGramLookup* const> pairs,
                             std::pmr::memory_resource* memory) {
  const size_t count = words.facts.size();
  const size_t segments = context.numSegments();
  auto retained = context.retainedReadMemory();
  auto slots = retained.make_span<const PositionalSlots*>(segments);
  std::ranges::fill(slots, nullptr);
  ReadWork work{context.planningContext().termReadCheckpoint};
  constexpr double unavailable = std::numeric_limits<double>::infinity();
  std::pmr::vector<double> wordCost(count, memory);
  std::pmr::vector<double> pairCost(count, unavailable, memory);
  // Index 1 means the preceding pair already covers this word.
  std::pmr::vector<std::array<bool, 2>> takePair(count, memory);
  std::pmr::vector<size_t> chosen(memory);
  std::pmr::map<std::pmr::vector<size_t>, const PositionalSlots*> layouts(memory);
  for (size_t segment = 0; segment < segments; ++segment) {
    work.step();
    if (!parts.test(segment)) continue;
    bool hasPair = false;
    bool missingPair = false;
    for (size_t i = 0; i < pairs.size(); ++i) {
      work.step();
      auto* pair = pairs[i];
      pairCost[i] = unavailable;
      if (!pair || !pair->covered.test(segment)) continue;
      const auto* state = pair->term ? pair->term->statsState(segment) : nullptr;
      if (!state) {
        if (context.planningContext().profiles) {
          const std::array missing{2 * i + 1};
          profileSlots(context, field, segment, words.keys, missing, true);
        }
        missingPair = true;
        break;
      }
      pairCost[i] = (double)state->totalTermFreq;
      hasPair = true;
    }
    if (missingPair) {
      slots[segment] = &absent;
      continue;
    }
    if (!hasPair) continue;

    for (size_t i = 0; i < count; ++i) {
      work.step();
      const auto* state = words.facts[i] ? words.facts[i]->statsState(segment) : nullptr;
      wordCost[i] = state ? (double)state->totalTermFreq : unavailable;
    }
    // A suffix costs either a word (unless already covered), or a pair
    // that also covers the first word of the suffix that follows.
    double nextNeeded = 0.0;
    double nextCovered = 0.0;
    for (size_t i = count; i-- > 0;) {
      work.step();
      double pair = pairCost[i] + nextCovered;
      double word = wordCost[i] + nextNeeded;
      takePair[i] = {pair <= word, pair <= nextNeeded};
      nextCovered = std::min(pair, nextNeeded);
      nextNeeded = std::min(pair, word);
    }
    if (nextNeeded == unavailable) {
      slots[segment] = &absent;
      continue;
    }
    chosen.clear();
    bool covered = false;
    bool usesPair = false;
    for (size_t i = 0; i < count; ++i) {
      work.step();
      bool pair = takePair[i][covered];
      if (pair || !covered) chosen.push_back(2 * i + pair);
      usesPair |= pair;
      covered = pair;
    }
    if (!usesPair) continue;

    auto [entry, inserted] = layouts.try_emplace(chosen);
    if (inserted) {
      auto facts = retained.make_span<CachedTermInfo*>(chosen.size());
      auto keys = retained.make_span<std::string_view>(chosen.size());
      auto positions = retained.make_span<int32_t>(chosen.size());
      for (size_t i = 0; i < chosen.size(); ++i) {
        work.step();
        size_t word = chosen[i] / 2;
        bool pair = chosen[i] % 2 != 0;
        facts[i] = pair ? pairs[word]->term : words.facts[word];
        keys[i] = pair ? pairs[word]->key : words.keys[word];
        positions[i] = words.positions[word];
      }
      auto& layout = retained.make_span<PositionalSlots>(1).front();
      layout = {facts, keys, positions};
      entry->second = &layout;
    }
    slots[segment] = entry->second;
    if (context.planningContext().profiles) profileSlots(context, field, segment, words.keys, chosen, false);
  }

  overrides = slots;
}

void PositionalCover::bindStreams(Query::Context& context, const Query& owner, CachedFieldInfo& field,
                                  const PositionalSlots& words, bool scored, const CommonGramLookup* exactPair,
                                  std::span<const int32_t> upper, const PairFields* pairs) {
  // Pair probes and chunk rounding can cost more than word lists at a tight cap.
  // A sibling clause that needs the words can also keep their lists pinned.
  auto& planning = context.planningContext();
  RequestMemResource memory(planning.memoryTracker, field.segInfos.name(), "chosen phrase streams");
  struct Wanted {
    StreamUse use;
    std::pmr::vector<uint64_t> bits;
    Wanted(StreamUse use, size_t n, std::pmr::memory_resource* memory) : use(use), bits(n, 0, memory) {}
  };
  std::pmr::unordered_map<CachedTermInfo*, Wanted> wanted(&memory);
  auto segments = context.numSegments();
  auto add = [&](size_t segment, CachedFieldInfo& source, CachedTermInfo* term, std::string_view key, uint8_t products) {
    if (!source.staged()) return;
    auto& use = wanted.try_emplace(term, StreamUse{&source, term, key, nullptr, products},
                                   (segments + 63) / 64, &memory).first->second;
    use.bits[segment / 64] |= 1ULL << (segment % 64);
  };
  auto consumers = context.consumers();
  ReadWork work{planning.termReadCheckpoint};
  for (size_t i = 0; i < segments; ++i) {
    work.step();
    if (!consumers.includes(i) || (!upper.empty() && !upper[i])) continue;
    auto* record = field.segInfos.at(i);
    if (!record || !FieldType::hasPositions(record->flags)) continue;
    if (exactPair && exactPair->covered.test(i)) {
      if (!exactPair->term || !exactPair->term->statsState(i)) continue;
      add(i, *exactPair->field, exactPair->term, exactPair->key, TERM_DOCS);
    } else {
      auto& slots = slotsFor(words, i);
      if (&slots == &absent || !std::ranges::all_of(slots.facts, [&](auto* term) {
        work.step();
        return term && term->statsState(i);
      })) continue;
      for (size_t s = 0; s < slots.facts.size(); ++s) {
        work.step();
        auto* source = &field;
        if (pairs && &slots != &words) {
          auto found = pairs->find(slots.facts[s]);
          if (found != pairs->end()) source = found->second;
        }
        add(i, *source, slots.facts[s], slots.keys[s], TERM_DOCS | TERM_POSITIONS);
      }
    }
    if (scored && record->norms()) add(i, field, nullptr, {}, FIELD_NORMS);
  }
  std::pmr::vector<StreamUse> products(&memory);
  products.reserve(wanted.size());
  for (auto& [term, demand] : wanted) {
    demand.use.segments = SegmentSet::select(context.retainedReadMemory(), segments, [&](size_t i) {
      work.step();
      return (demand.bits[i / 64] & (1ULL << (i % 64))) != 0;
    });
    products.push_back(demand.use);
  }
  context.bindSelectedStreams(owner, products);
}

}  // namespace luxir
