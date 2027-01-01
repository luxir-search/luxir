// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DestinationRuns.h"
#include "DocStream.h"
#include "IndexRamBudget.h"
#include "PostingsWriter.h"
#include "luxir/util/TermValHash.h"

namespace luxir {

class Inverter;
class ResourceExhaustedError;
enum class MetricCounter;

inline int64_t commonGramBufferedDivisor(int32_t divisor) {
  return ceilDiv((int64_t)divisor * 4, (int64_t)3);
}

int64_t commonGramMinimumTtf();
void checkCommonGramCancellation();
inline int64_t commonGramCutoff(int64_t total, int64_t divisor, int64_t minimum) {
  return std::max({(int64_t)1, minimum, total / divisor + (total % divisor != 0)});
}

int64_t commonGramOutputWorkspace(uint64_t pairs, size_t longestTerm, int32_t docs, bool filesystem);
inline constexpr auto COMMON_GRAM_CACHE_PIN_LIMIT = "common_gram_cache_pin_limit";
MetricCounter commonGramOmissionCause(const ResourceExhaustedError& error);
void omitCommonGrams(PostingsWriter& writer, const IndexFieldInfo& field, MetricCounter cause, std::string_view reason);

// Admits optional allocations, including the overlap when a container grows.
class CommonGramMemory final : public std::pmr::memory_resource {
  std::optional<IndexRamBudget::Guard> lease;

  void* do_allocate(size_t bytes, size_t alignment) override;
  void do_deallocate(void* ptr, size_t bytes, size_t alignment) override;
  bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }

public:
  explicit CommonGramMemory(std::optional<IndexRamBudget::Guard> lease) : lease(std::move(lease)) {}
};

class CommonGramCandidates {
  struct Candidate {
    uint32_t ordinal;
    int64_t frequency;
  };

  int64_t divisor;  // Flush's buffered inverse frequency cutoff.
  int64_t minimumTtf;
  CommonGramMemory memory;
  std::pmr::vector<Candidate> words;
  bool refused = false;

public:
  CommonGramCandidates(Inverter& inverter, int32_t divisor);

  void add(uint32_t ordinal, std::string_view word, int64_t frequency, int64_t total);
  int64_t cutoff(int64_t total) const { return commonGramCutoff(total, divisor, minimumTtf); }
  std::span<const Candidate> select(int64_t cutoff);
  bool exhausted() const { return refused; }
  void release() { std::pmr::vector<Candidate>(&memory).swap(words); }
};

void writeCommonGramRecord(PostingsWriter& writer, const IndexFieldInfo& parent,
                           field_parts::CommonGrams limit, WrittenTerms terms);

void flushCommonGrams(Inverter& inverter, IndexFieldInfo& field, TextNormsView norms,
                      std::span<const TermValRef<DocFreqPosStream>> terms, CommonGramCandidates& candidates);

// One cursor per covered word, producing increasing (doc, position) pairs.
// All cursors use output-space doc IDs.
class CommonGramsBuilder {
  static constexpr uint32_t NONE = UINT32_MAX;

  struct Occurrence {
    uint64_t rank;  // left length-order rank * vocabulary size + right lexical rank.
    int32_t doc, pos;
    std::tuple<uint64_t, int32_t, int32_t> mergeKey() const { return {rank, doc, pos}; }
    size_t payloadBytes() const { return 0; }
  };

  struct RankOrder {
    uint64_t ranks;
    void operator()(std::pmr::vector<Occurrence>& records) const;
  };

  struct Head {
    int32_t doc;
    uint32_t word;
  };

  static constexpr uint32_t WINDOW_SHIFT = 12;
  static constexpr uint32_t WINDOW_SIZE = 1u << WINDOW_SHIFT;

  // The current window is bucket zero. Later windows fall in buckets by
  // their highest differing bit from the current window.
  class WindowWords {
    struct Entry {
      uint32_t window, next;
    };
    std::vector<Entry> words;
    std::array<uint32_t, 32 - WINDOW_SHIFT> heads;
    uint32_t nonempty = 0;  // One bit per bucket.
    uint32_t current = 0;

    void enqueue(uint32_t word, uint32_t window);

  public:
    explicit WindowWords(size_t count) : words(count) {}
    static constexpr size_t wordBytes() { return sizeof(Entry); }
    void startDoc() { current = 0; }
    void add(uint32_t word, int32_t pos) { enqueue(word, (uint32_t)pos >> WINDOW_SHIFT); }
    bool nextWindow();
    uint32_t base() const { return current << WINDOW_SHIFT; }
    uint32_t pop();
  };

  class PositionSets {
    struct Slot {
      uint32_t word, next;
    };

    std::pmr::vector<Slot> stacks;  // Additional words at occupied positions.
    std::vector<uint32_t> trailing;  // Words at the preceding window's last position.
    std::array<Slot, WINDOW_SIZE> slots;
    std::array<uint64_t, WINDOW_SIZE / 64> occupied = {};
    uint64_t nonempty = 0;  // One bit per occupied 64-position block.
    uint32_t previousBase = UINT32_MAX;

    void visit(Slot slot, auto consume) const {
      consume(slot.word);
      for (auto next = slot.next; next != NONE; next = stacks[next].next) consume(stacks[next].word);
    }

  public:
    PositionSets(size_t words, std::pmr::memory_resource& memory) : stacks(&memory) { trailing.reserve(words); }
    void startDoc() { trailing.clear(); }
    void add(uint32_t offset, uint32_t word);

    void cross(uint32_t base, auto emit) {
      if (!trailing.empty() && base == previousBase + WINDOW_SIZE && (occupied[0] & 1)) {
        for (auto left : trailing) {
          visit(slots[0], [&](uint32_t right) { emit(left, right, (int32_t)(base - 1)); });
        }
      }
      trailing.clear();
      if (occupied.back() >> 63) {
        visit(slots.back(), [&](uint32_t word) { trailing.push_back(word); });
      }
      previousBase = base;
      while (nonempty) {
        auto block = (uint32_t)std::countr_zero(nonempty);
        auto bits = occupied[block];
        auto next = block + 1 < occupied.size() ? occupied[block + 1] : 0;
        auto adjacent = bits & ((bits >> 1) | (next << 63));
        while (adjacent) {
          uint32_t offset = block * 64 + (uint32_t)std::countr_zero(adjacent);
          visit(slots[offset], [&](uint32_t left) {
            visit(slots[offset + 1], [&](uint32_t right) { emit(left, right, (int32_t)(base + offset)); });
          });
          adjacent &= adjacent - 1;
        }
        occupied[block] = 0;
        nonempty &= nonempty - 1;
      }
      stacks.clear();
    }
  };

  using Runs = DestinationRuns<Occurrence, sizeof(Occurrence), &Occurrence::mergeKey, RankOrder>;
  std::span<const std::string_view> words;
  std::vector<uint32_t> leftOrder;  // Rank by (byte length, word bytes).
  Runs runs;

  static Runs::Plan planRuns(size_t bytes, uint64_t maxPairs, bool spill);

public:
  CommonGramsBuilder(std::span<const std::string_view> words, const std::filesystem::path& temps,
                     size_t runBytes, uint64_t maxPairs, std::pmr::memory_resource& memory);

  template<class Cursor>
  static constexpr size_t wordWorkspace() {
    return sizeof(std::string_view) + sizeof(Cursor) + sizeof(Head) + WindowWords::wordBytes()
        + 3 * sizeof(uint32_t) + sizeof(uint64_t);
  }
  static constexpr size_t fixedWorkspace() {
    return sizeof(PositionSets) + sizeof(WindowWords) + 256 * sizeof(size_t);  // Includes radix counters.
  }
  static constexpr size_t MIN_RUN_BYTES = 4096;
  static constexpr size_t MAX_RUN_BYTES = 8 << 20;
  static size_t runWorkspace(uint64_t maxPairs);

  template<auto Poll = nullptr, class Cursors, class Filter = std::nullptr_t>
  void collect(Cursors&& cursors, std::pmr::memory_resource& memory, Filter filter = nullptr) {
    assert(cursors.size() == words.size());
    std::vector<uint64_t> leftBases(words.size());
    for (uint32_t i = 0; i < words.size(); ++i) leftBases[leftOrder[i]] = (uint64_t)i * words.size();

    std::vector<Head> heads;
    heads.reserve(words.size());
    for (uint32_t i = 0; i < words.size(); ++i) {
      if (cursors[i].nextDoc()) heads.push_back({cursors[i].doc(), i});
    }
    auto later = [](const Head& a, const Head& b) { return a.doc > b.doc; };
    std::ranges::make_heap(heads, later);
    std::vector<uint32_t> matching;
    matching.reserve(words.size());
    WindowWords window(words.size());
    PositionSets positions(words.size(), memory);
    while (!heads.empty()) {
      auto doc = heads.front().doc;
      window.startDoc();
      positions.startDoc();

      // Equal-doc entries form a subtree. Visit it while the heap is intact,
      // then advance each of those cursors once after consuming their positions.
      matching.clear();
      matching.push_back(0);
      for (size_t i = 0; i < matching.size(); ++i) {
        auto idx = matching[i];
        auto word = heads[idx].word;
        auto& cursor = cursors[word];
        if (cursor.nextPosition()) window.add(word, cursor.position());
        size_t child = (size_t)idx * 2 + 1;
        for (auto j = child; j <= child + 1 && j < heads.size(); ++j) {
          if (heads[j].doc == doc) matching.push_back((uint32_t)j);
        }
      }

      while (window.nextWindow()) {
        if constexpr (Poll != nullptr) Poll();
        auto base = window.base();
        for (auto word = window.pop(); word != NONE; word = window.pop()) {
          auto& cursor = cursors[word];
          do {
            auto offset = (uint32_t)cursor.position() - base;
            if (offset >= WINDOW_SIZE) {
              window.add(word, cursor.position());
              break;
            }
            positions.add(offset, word);
          } while (cursor.nextPosition());
        }
        positions.cross(base, [&](uint32_t left, uint32_t right, int32_t pos) {
          if constexpr (!std::is_same_v<Filter, std::nullptr_t>) {
            if (!filter(left, right)) return;
          }
          runs.add({leftBases[left] + right, doc, pos}, [](auto) {});
        });
      }

      do {
        auto& cursor = cursors[heads.front().word];
        if (cursor.nextDoc()) {
          heads.front().doc = cursor.doc();
        } else {
          heads.front() = heads.back();
          heads.pop_back();
        }
        if (!heads.empty()) update_heap_top(heads.begin(), heads.end(), later);
      } while (!heads.empty() && heads.front().doc == doc);
    }
    runs.finish([](const auto& file) { Signal::emit("commonGramRunsSealed", (void*)&file); });
  }

  // Counts distinct pairs up to the codec's limit, then rewinds the run reader.
  uint64_t countPairs();
  uint64_t occurrenceCount() const { return runs.fixedRecordCount(); }
  bool empty() const { return runs.empty(); }
  WrittenTerms writeTerms(PostingsWriter& writer, const IndexFieldInfo& field, TextNormsView norms = {});
};

} // namespace luxir
