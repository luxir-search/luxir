// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "CommonGramsBuilder.h"
#include "luxir/reader/SegmentCore.h"

#include <unordered_set>

namespace luxir {

class GramSourceTerm {
  static constexpr uint32_t COVERED = 1u << 31;
  static_assert((uint64_t)Postings::MAX_TERM_BLOCKS * Postings::TERMS_BLOCK_SIZE < COVERED);
  uint32_t encoded = 0;  // Zero is absent. The low bits hold the ordinal plus one.

public:
  GramSourceTerm() = default;
  GramSourceTerm(int64_t ordinal, bool covered)
      : encoded(((uint32_t)ordinal + 1) | (covered ? COVERED : 0)) {}
  bool present() const { return encoded != 0; }
  bool covered() const { return encoded & COVERED; }
  bool missing() const { return present() && !covered(); }
  int64_t ordinal() const { return (encoded & ~COVERED) - 1; }
};

struct MergeGramWord {
  std::string_view word;
  int64_t frequency;
  std::span<const GramSourceTerm> coverage;  // Indexed by compact parent source ordinal.
};

class MergeGramCandidates {
  struct Candidate {
    std::pmr::string word;
    int64_t frequency;
  };

  CommonGramMemory memory;
  std::pmr::vector<Candidate> candidates;
  std::pmr::vector<GramSourceTerm> coverage;  // One row only for each retained candidate.
  std::pmr::vector<GramSourceTerm> current;  // Reused while the term group is consumed.
  int64_t bufferedDivisor;
  int64_t minimumTtf;
  bool refused = false;

public:
  MergeGramCandidates(IndexRamBudget& budget, int32_t divisor, int64_t minimumTtf, size_t sources);
  void observe(size_t source, GramSourceTerm state) { current[source] = state; }
  void add(PackedTerm term, int64_t frequency, int64_t total);
  bool exhausted() const { return refused; }
  int64_t cutoff(int64_t total) const { return commonGramCutoff(total, bufferedDivisor, minimumTtf); }

  // Emit in dictionary order. Ranges concatenate their results in range order.
  void select(int64_t limit, auto emit) const {
    auto stride = current.size();
    for (size_t i = 0; i < candidates.size(); ++i) {
      const auto& candidate = candidates[i];
      if (candidate.frequency >= limit)
        emit(MergeGramWord{candidate.word, candidate.frequency, std::span(coverage).subspan(i * stride, stride)});
    }
  }
};

struct MergeGramSelection {
  uint64_t minTtf;  // INT64_MAX + 1 means the part must be omitted.
  std::vector<MergeGramWord> words;  // Lexical order, kept through repair and final filtering.

  MergeGramSelection(std::span<const MergeGramCandidates* const> candidates, int64_t total, int32_t divisor);

  void giveUp(int64_t frequency) { minTtf = std::max(minTtf, (uint64_t)frequency + 1); }
  void prune() {
    std::erase_if(words, [&](const auto& word) { return (uint64_t)word.frequency < minTtf; });
  }
};

bool commonGramPairCovered(PackedTerm term, const std::unordered_set<std::string_view>& members);

struct CommonGramLiveRows {
  const screaming::FixedBitSet* rootLive;
  std::span<const int32_t> childMap;

  bool contains(int32_t doc) const {
    return (!rootLive || rootLive->get(doc)) && (childMap.empty() || childMap[doc] >= 0);
  }
};

class CommonGramRepair {
  IndexRamBudget::Guard retained;
  std::filesystem::path path;
  std::unique_ptr<Directory> directory;
  std::shared_ptr<SegmentCore> core;
  FieldRecordPtr record;

public:
  ~CommonGramRepair();
  PostingsReader& reader() const { return core->rootReader(); }
  FieldRecordPtr takeRecord() { return std::move(record); }

  // Words and coverage describe the same tentative W. An empty result means
  // there are no live hits to repair. Resource exhaustion is reported before
  // any output pair dictionary is opened.
  static std::unique_ptr<CommonGramRepair> build(IndexRamBudget& budget, Directory& output,
      PostingsReader& input, const DecodedFieldRecord& parent, CommonGramLiveRows live,
      std::span<const std::string_view> words, std::span<const GramSourceTerm> coverage, const std::function<bool(int64_t)>& admitPins);
};

std::unique_ptr<CommonGramRepair> repairCommonGrams(IndexRamBudget& budget, PostingsWriter& writer,
    const IndexFieldInfo& output, PostingsReader& input, const DecodedFieldRecord& parent, CommonGramLiveRows live,
    size_t source, int32_t segmentOrd, bool deriveAll, MergeGramSelection& selection,
    const std::function<bool(int64_t)>& admitPins);

} // namespace luxir
