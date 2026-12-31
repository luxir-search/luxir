// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "CommonGramsBuilder.h"
#include "Inverter.h"
#include "MergeCostModel.h"
#include "luxir/schema/GeneratedFieldName.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/util/Metrics.h"
#include "luxir/util/log.h"

#include <numeric>
#include <oneapi/tbb/task_group.h>

namespace luxir {

namespace {

constexpr int64_t STREAM_STAGING_BYTES = 256 << 10;
constexpr int64_t MINIMUM_TTF = 1;
constexpr uint32_t REPLAY_POLL_INTERVAL = 4096;
constexpr auto REPRESENTATION_LIMIT = "common_gram_representation_limit";

} // namespace

void checkCommonGramCancellation() {
  if (oneapi::tbb::is_current_task_group_canceling()) throw std::runtime_error("common gram build cancelled");
}

int64_t commonGramMinimumTtf() {
  int64_t minimum = MINIMUM_TTF;
  Signal::emit("commonGramMinimumTtf", &minimum);
  return minimum;
}

MetricCounter commonGramOmissionCause(const ResourceExhaustedError& error) {
  if (error.code == REPRESENTATION_LIMIT) return MetricCounter::COMMON_GRAMS_REPRESENTATION;
  if (error.code == COMMON_GRAM_CACHE_PIN_LIMIT || dynamic_cast<const CacheMemoryLimitError*>(&error))
    return MetricCounter::COMMON_GRAMS_CACHE_PINS;
  return MetricCounter::COMMON_GRAMS_INDEX_RAM;
}

void omitCommonGrams(PostingsWriter& writer, const IndexFieldInfo& field, MetricCounter cause, std::string_view reason) {
  if (writer.metrics) writer.metrics->add(cause);
  LOG_WARN("Segment {} field '{}': common grams omitted: {}", writer.getSegId(),
           std::string_view(field.header.name), reason);
}

int64_t commonGramOutputWorkspace(uint64_t pairs, size_t longestTerm, int32_t docs, bool filesystem) {
  if (!pairs) return STREAM_STAGING_BYTES + File::NORMAL_WRITE_BUFFER;
  int64_t groups = ceilDiv(docs, PostingsGroupTable::DOCS_PER_GROUP);
  // Each group can keep a full norm frontier as well as its table entry.
  int64_t groupBytes = 3 * groups * (32 + NormSurface::NUM_NORMS * (1 + MAX_VINT_SIZE));
  return MergeCostModel::LIGHT_BYTES + 3 * File::NORMAL_WRITE_BUFFER + STREAM_STAGING_BYTES + groupBytes
      + (int64_t)TextWriter::routingWorkspace(pairs, filesystem, longestTerm);
}

void* CommonGramMemory::do_allocate(size_t bytes, size_t alignment) {
  if (!lease || (*lease && (bytes > (uint64_t)(INT64_MAX - lease->size())
                             || !lease->tryResize(lease->size() + (int64_t)bytes)))) {
    throw ResourceExhaustedError("indexing RAM budget for common gram workspace");
  }
  try {
    return std::pmr::new_delete_resource()->allocate(bytes, alignment);
  } catch (...) {
    if (*lease) lease->tryResize(lease->size() - (int64_t)bytes);
    throw;
  }
}

void CommonGramMemory::do_deallocate(void* ptr, size_t bytes, size_t alignment) {
  std::pmr::new_delete_resource()->deallocate(ptr, bytes, alignment);
  if (*lease) lease->tryResize(lease->size() - (int64_t)bytes);
}

CommonGramCandidates::CommonGramCandidates(Inverter& inverter, int32_t divisor)
    : divisor(commonGramBufferedDivisor(divisor)), minimumTtf(commonGramMinimumTtf()),
      memory(inverter.tryReserveFlushWorkspace(0)), words(&memory) {}

void CommonGramCandidates::add(uint32_t ordinal, std::string_view word, int64_t frequency, int64_t total) {
  // The running cutoff can only rise. A term below it cannot qualify at the end.
  if (refused || frequency < minimumTtf || !field_parts::CommonGrams::eligible(word)
      || (__uint128_t)frequency * (uint64_t)divisor < (uint64_t)total) return;
  try {
    words.push_back({ordinal, frequency});
  } catch (const ResourceExhaustedError&) {
    refused = true;
    release();
  }
}

std::span<const CommonGramCandidates::Candidate> CommonGramCandidates::select(int64_t cutoff) {
  std::erase_if(words, [&](const auto& word) { return word.frequency < cutoff; });
  return words;
}

void writeCommonGramRecord(PostingsWriter& writer, const IndexFieldInfo& parent,
                           field_parts::CommonGrams limit, WrittenTerms terms) {
  auto& field = writer.addField(parent.space, commonGramName((std::string_view)parent.header.name));
  field.header.type = FieldType::TEXT;
  field.header.flags = FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::OMIT_NORMS;
  field.setPresence({parent.header.docsWithField, parent.docs});
  field.setPostings(std::move(terms));
  field.commonGrams = limit;
  field.header.parts.add(FieldPart::GRAM_LIMIT);
}

void flushCommonGrams(Inverter& inverter, IndexFieldInfo& field, TextNormsView norms,
                      std::span<const TermValRef<DocFreqPosStream>> terms, CommonGramCandidates& candidates) {
  auto& writer = inverter.getPostingsWriter();
  if (candidates.exhausted()) {
    omitCommonGrams(writer, field, MetricCounter::COMMON_GRAMS_INDEX_RAM, "indexing RAM budget for common gram candidates");
    return;
  }
  auto minTtf = candidates.cutoff(field.header.indexedTotals.sumTotalTermFreq);
  auto selected = candidates.select(minTtf);
  size_t numWords = selected.size();
  if (!numWords) {
    writeCommonGramRecord(writer, field, {minTtf, 0}, {});
    return;
  }

  using Cursor = DocFreqPosStream::Cursor;
  const auto& temps = writer.getDirectory().privateTemps;
  uint64_t commonOccurrences = 0;
  for (auto word : selected) commonOccurrences += (uint64_t)word.frequency;
  uint64_t maxPairs = std::min(commonOccurrences, UINT64_MAX / numWords) * numWords;
  size_t runBytes = temps.empty() ? 0 : CommonGramsBuilder::runWorkspace(maxPairs);
  Signal::emit("commonGramRunBudget", &writer.getDirectory(), &runBytes);
  size_t fixedBytes = CommonGramsBuilder::fixedWorkspace() + numWords * CommonGramsBuilder::wordWorkspace<Cursor>();
  auto work = inverter.tryReserveFlushWorkspace((int64_t)(fixedBytes + runBytes));
  while (!work && runBytes > CommonGramsBuilder::MIN_RUN_BYTES) {
    runBytes = std::max(CommonGramsBuilder::MIN_RUN_BYTES, runBytes / 2);
    work = inverter.tryReserveFlushWorkspace((int64_t)(fixedBytes + runBytes));
  }
  if (!work) {
    omitCommonGrams(writer, field, MetricCounter::COMMON_GRAMS_INDEX_RAM, "indexing RAM budget");
    return;
  }

  std::vector<std::string_view> words;
  words.reserve(numWords);
  std::vector<Cursor> cursors;
  cursors.reserve(numWords);
  size_t longestWord = 0;
  for (auto word : selected) {
    const auto& term = terms[word.ordinal];
    words.emplace_back(term);
    cursors.emplace_back(term.val(), inverter.pool);
    longestWord = std::max(longestWord, (size_t)term.size());
  }
  candidates.release();

  CommonGramMemory variable(inverter.tryReserveFlushWorkspace(0));
  CommonGramsBuilder builder(words, temps, runBytes, maxPairs, variable);
  try {
    builder.collect(std::span(cursors), variable);
  } catch (const ResourceExhaustedError& error) {
    omitCommonGrams(writer, field, commonGramOmissionCause(error), error.what());
    return;
  }
  std::vector<Cursor>().swap(cursors);
  if (*work) work->tryResize((int64_t)(runBytes + numWords * (sizeof(std::string_view) + sizeof(uint32_t))));

  uint64_t pairs = builder.empty() ? 0 : std::min(maxPairs, (uint64_t)numWords * numWords);
  auto reserveOutput = [&] {
    return inverter.tryReserveFlushWorkspace(commonGramOutputWorkspace(pairs, 1 + longestWord * 2,
                                                                      writer.getMaxDoc(field.space), !temps.empty()));
  };
  std::optional<IndexRamBudget::Guard> output;
  if (Postings::fitsTermBlocks(0, Postings::termBlockCount(pairs))) output = reserveOutput();
  if (!output && pairs) {
    try {
      pairs = builder.countPairs();
    } catch (const ResourceExhaustedError& error) {
      omitCommonGrams(writer, field, commonGramOmissionCause(error), error.what());
      return;
    }
    output = reserveOutput();
  }
  if (!output) {
    omitCommonGrams(writer, field, MetricCounter::COMMON_GRAMS_INDEX_RAM,
                   "indexing RAM budget for the pair dictionary and postings");
    return;
  }
  int64_t staged = 0;
  auto accounting = writer.withOutputAccounting([&](int64_t delta, bool staging) {
    if (!staging) return true;  // The encoder workspace is reserved above.
    if (delta > STREAM_STAGING_BYTES - staged) return false;
    staged += delta;
    assert(staged >= 0);
    return true;
  });
  auto written = builder.writeTerms(writer, field, norms);
  writeCommonGramRecord(writer, field, {minTtf, (uint32_t)numWords}, written);
  assert(staged == 0);
}

void CommonGramsBuilder::RankOrder::operator()(std::pmr::vector<Occurrence>& records) const {
  if (records.empty()) return;
  uint64_t first = records.front().rank;
  uint64_t varying = 0;
  for (const auto& record : records) varying |= record.rank ^ first;
  if (!varying) return;

  std::pmr::vector<Occurrence> scratch(records.size(), records.get_allocator());
  auto scatter = [&](std::span<size_t> counts, auto digit) {
    std::ranges::fill(counts, 0);
    for (const auto& record : records) ++counts[digit(record.rank)];
    size_t offset = 0;
    for (auto& count : counts) {
      size_t next = offset + count;
      count = offset;
      offset = next;
    }
    for (const auto& record : records) scratch[counts[digit(record.rank)]++] = record;
    records.swap(scratch);
  };

  std::array<size_t, 256> bins;
  if (ranks > bins.size() && ranks <= records.size() / 4) {
    std::pmr::vector<size_t> counts((size_t)ranks, records.get_allocator().resource());
    scatter(counts, [](uint64_t rank) { return (size_t)rank; });
  } else {
    for (unsigned shift = 0; varying; shift += 8, varying >>= 8) {
      if (varying & 255) scatter(bins, [=](uint64_t rank) { return (uint8_t)(rank >> shift); });
    }
  }
}

namespace {

// Two occurrence arrays and, for the dense counting pass, at most one
// counter for every four records. The radix counters use fixed workspace.
constexpr size_t runBytesPerRecord(size_t recordBytes) { return 2 * recordBytes + sizeof(size_t) / 4; }

} // namespace

size_t CommonGramsBuilder::runWorkspace(uint64_t maxPairs) {
  constexpr size_t perRecord = runBytesPerRecord(sizeof(Occurrence));
  return (size_t)std::min<uint64_t>(maxPairs, MAX_RUN_BYTES / perRecord) * perRecord;
}

CommonGramsBuilder::Runs::Plan CommonGramsBuilder::planRuns(size_t bytes, uint64_t maxPairs, bool spill) {
  if (!spill) return {Runs::Plan::GROW_RESIDENT, 0, 0, 0, 0};
  constexpr size_t perRecord = runBytesPerRecord(sizeof(Occurrence));
  size_t rows = bytes / perRecord;
  if (maxPairs <= rows || bytes < MIN_RUN_BYTES)
    return {(size_t)std::min<uint64_t>(maxPairs, rows), 0, 0, 0, 0};
  size_t bufferBytes = MIN_RUN_BYTES / 4;
  size_t runBytes = bytes / 2;
  size_t ranges = (bytes - runBytes - bufferBytes) / SortedScratchRanges::directoryBytes();
  // Keep at least one block per run during the merge. Give each actual run more if it fits.
  ranges = std::min(ranges, (bytes / 2) / (SortedScratchRanges::directoryBytes() + 128));
  return {runBytes / perRecord, 0, ranges,
          bytes - ranges * SortedScratchRanges::directoryBytes(), bufferBytes};
}

CommonGramsBuilder::CommonGramsBuilder(std::span<const std::string_view> words, const std::filesystem::path& temps,
                                       size_t runBytes, uint64_t maxPairs, std::pmr::memory_resource& memory)
    : words(words), leftOrder(words.size()),
      runs(temps, planRuns(runBytes, maxPairs, !temps.empty()), "common grams",
           temps.empty() ? &memory : std::pmr::new_delete_resource(), RankOrder{(uint64_t)words.size() * words.size()}) {
  // Compare the left word with its separator, including when one word is a prefix.
  std::iota(leftOrder.begin(), leftOrder.end(), 0u);
  std::ranges::sort(leftOrder, [&](uint32_t a, uint32_t b) {
    auto left = words[a], right = words[b];
    size_t n = std::min(left.size(), right.size());
    int cmp = left.substr(0, n).compare(right.substr(0, n));
    if (cmp) return cmp < 0;
    return (left.size() == n ? ' ' : (unsigned char)left[n])
        < (right.size() == n ? ' ' : (unsigned char)right[n]);
  });
}

void CommonGramsBuilder::WindowWords::enqueue(uint32_t word, uint32_t window) {
  assert(window >= current);
  auto bucket = std::bit_width(window ^ current);
  uint32_t bit = 1u << bucket;
  words[word] = {window, nonempty & bit ? heads[bucket] : NONE};
  heads[bucket] = word;
  nonempty |= bit;
}

bool CommonGramsBuilder::WindowWords::nextWindow() {
  if (!nonempty) return false;
  unsigned bucket = std::countr_zero(nonempty);
  if (!bucket) return true;

  // Only the lowest nonempty bucket can contain the next occupied window.
  // Redistributed cursors move to lower buckets.
  uint32_t first = heads[bucket];
  current = words[first].window;
  for (auto word = words[first].next; word != NONE; word = words[word].next)
    current = std::min(current, words[word].window);
  nonempty &= nonempty - 1;
  for (auto word = first; word != NONE;) {
    auto entry = words[word];
    enqueue(word, entry.window);
    word = entry.next;
  }
  return true;
}

uint32_t CommonGramsBuilder::WindowWords::pop() {
  if (!(nonempty & 1)) return NONE;
  auto word = heads[0];
  heads[0] = words[word].next;
  if (heads[0] == NONE) nonempty &= ~1u;
  return word;
}

void CommonGramsBuilder::PositionSets::add(uint32_t offset, uint32_t word) {
  auto block = offset >> 6;
  auto bit = 1ull << (offset & 63);
  auto& bits = occupied[block];
  auto& slot = slots[offset];
  if (bits & bit) {
    if (stacks.size() == NONE)
      throw ResourceExhaustedError("common gram position stack exceeds its offset range", REPRESENTATION_LIMIT);
    auto next = (uint32_t)stacks.size();
    stacks.push_back(slot);
    slot = {word, next};
  } else {
    slot = {word, NONE};
    bits |= bit;
    nonempty |= 1ull << block;
  }
}

uint64_t CommonGramsBuilder::countPairs() {
  uint64_t distinct = 0;
  uint64_t previous = UINT64_MAX;
  while (!runs.empty()) {
    checkCommonGramCancellation();
    for (uint32_t i = 0; i < REPLAY_POLL_INTERVAL && !runs.empty(); ++i) {
      auto rank = runs.head().rank;
      if (rank != previous && !Postings::fitsTermBlocks(0, Postings::termBlockCount(++distinct)))
        throw ResourceExhaustedError(Postings::TERM_BLOCK_LIMIT_ERROR, REPRESENTATION_LIMIT);
      previous = rank;
      runs.pop([](auto) {});
    }
  }
  checkCommonGramCancellation();
  runs.rewind();
  return distinct;
}

WrittenTerms CommonGramsBuilder::writeTerms(PostingsWriter& writer, const IndexFieldInfo& field, TextNormsView norms) {
  WrittenTerms written = {};
  if (!runs.empty()) {
    TextWriter text(writer);
    text.boundMergeTrie();
    text.startField(field.space, field);
    text.setNorms(norms);
    char term[PackedTerm::MAX_BYTES];
    uint32_t untilPoll = 0;
    while (!runs.empty()) {
      auto rank = runs.head().rank;
      auto left = words[leftOrder[rank / words.size()]];
      auto right = words[rank % words.size()];
      auto key = field_parts::CommonGrams::key(term, left, right);
      text.startTerm(key);
      do {
        int32_t doc = runs.head().doc;
        int32_t previous = -1;
        text.startDoc(doc);
        auto sameDoc = [&] { return !runs.empty() && runs.head().rank == rank && runs.head().doc == doc; };
        do {
          if (!untilPoll) {
            checkCommonGramCancellation();
            untilPoll = REPLAY_POLL_INTERVAL;
          }
          do {
            int32_t pos = runs.head().pos;
            if (pos != previous) text.addPositionDelta(pos - previous);
            previous = pos;
            runs.pop([](auto) {});
          } while (--untilPoll && sameDoc());
        } while (!untilPoll && sameDoc());
        text.endDoc(doc);
      } while (!runs.empty() && runs.head().rank == rank);
      text.endTerm(key);
    }
    checkCommonGramCancellation();
    written = text.endField();
  }
  return written;
}

} // namespace luxir
