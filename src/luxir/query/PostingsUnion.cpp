// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "PostingsUnion.h"

#include "luxir/reader/PosEnum.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/Signal.h"

namespace luxir {

static constexpr int32_t GATHER_CHUNK = 16 * DocsEnumMeta::L1_DOCS;

LUXIR_NOINLINE static void gatherInChunks(
    const TermsEnum::PostingsState& state, std::span<uint64_t> bits, int32_t maxDoc) {
  constexpr int32_t chunk = GATHER_CHUNK;
  DocsOnlyEnum docs(state);
  for (int32_t doc = docs.nextDoc(); doc < maxDoc;) {
    pollReadRequest();
    const auto base = doc - doc % chunk;
    const auto end = (int32_t)std::min<int64_t>((int64_t)base + chunk, maxDoc);
    docs.intoBitSet(bits.subspan((size_t)base / 64), base, end);
    doc = docs.docId() < end ? docs.advance(end) : docs.docId();
  }
}

void gatherUnionPostings(const TermsEnum::PostingsState& state, std::span<uint64_t> bits, int32_t maxDoc) {
  if (state.docFreq > GATHER_CHUNK) {
    gatherInChunks(state, bits, maxDoc);
    return;
  }
  DocsOnlyEnum docs(state);
  docs.intoBitSet(bits, 0, maxDoc);
}

ListUnion::ListUnion(int32_t maxDoc, int64_t most)
    : many(most * SORT_COST > searchCost(maxDoc) ? std::make_unique<RAMBitDocSet>(maxDoc) : nullptr), maxDoc(maxDoc) {}

std::span<uint64_t> ListUnion::bits() const {
  return many ? std::span(many->mutableBits().words, FixedBitSet::sizeInWords(maxDoc)) : std::span<uint64_t>{};
}

void ListUnion::add(const TermsEnum::PostingsState& list) {
  if (many) return gatherUnionPostings(list, bits(), maxDoc);
  if (list.docsStart == list.docsEnd) {
    few.push_back(list.pulsedDoc);
    return;
  }
  DocsOnlyEnum docs(list);
  for (int32_t doc = docs.next(); doc != PostingsReader::END; doc = docs.next()) few.push_back(doc);
}

void ListUnion::add(const DocSet& docs) {
  auto words = bits();
  docs.forEach([&](int32_t doc) LUXIR_INLINE {
    if (words.empty()) few.push_back(doc);
    else words[(size_t)doc >> 6] |= 1ULL << (doc & 63);
  });
}

std::unique_ptr<DocSet> ListUnion::build() {
  if (many) return std::move(many);
  std::ranges::sort(few);
  few.erase(std::ranges::unique(few).begin(), few.end());
  return std::make_unique<ArrDocSet>(std::move(few));
}

namespace {

void countPosition(PositionalUnion::Stats& counts) {
  auto at = counts.positions++;
  if (!(at & 4095)) {
    if (at == 4096) Signal::emit("positionalUnionWalk", &counts);
    pollReadRequest();
  }
}

uint32_t occurrenceOrdinal(const TermsEnum::PostingsState& state) {
  if ((uint64_t)state.termOrdinal >= UINT32_MAX) {
    throw SegmentCorruptError("term ordinal exceeds the positional union range");
  }
  return (uint32_t)state.termOrdinal;
}

template <class Emit>
bool visitPulsed(const TermsEnum::PostingsState& state, PositionalUnion::Stats& counts, Emit&& emit) {
  ++counts.postings;
  auto ord = occurrenceOrdinal(state);
  return PosEnum::visitPulsed(state, [&](int32_t pos) {
    countPosition(counts);
    return emit(pos, ord);
  });
}

} // namespace

struct PositionalUnion::Cursor {
  DocsPosEnum docs;
  PosEnum positions;
  uint32_t ordinal;

  explicit Cursor(const TermsEnum::PostingsState& state)
      : docs(state), positions(docs), ordinal(occurrenceOrdinal(state)) {}

  template <class Emit>
  bool visit(Stats& counts, Emit&& emit) {
    ++counts.postings;
    positions.startPositions<pollReadRequest>();
    for (auto pos = positions.nextPosition(); pos != PostingsReader::END; pos = positions.nextPosition()) {
      countPosition(counts);
      if (!emit(pos, ordinal)) return false;
    }
    return true;
  }
};

PositionalUnion::PositionalUnion(ExpansionStates states, int32_t maxDoc, std::span<const int32_t> remaining,
                                 Route route, size_t bufferBytes, std::pmr::memory_resource* memory)
    : states(states), remaining(remaining), maxDoc(maxDoc), limit(bufferBytes),
      route(route == Route::AUTO ? (states.size() <= cursorTermLimit ? Route::CURSORS : Route::MASKED) : route),
      buckets(memory), row(memory) {}

PositionalUnion::PositionalUnion(ExpansionStates states, int32_t maxDoc, int32_t from, int32_t past,
                                 std::pmr::memory_resource* memory)
    : PositionalUnion(states, maxDoc, {}, Route::MASKED, defaultBufferBytes, memory) {
  assert(0 <= from && from < past && past <= maxDoc);
  denseStart = from;
  denseEnd = past;
}

PositionalUnion::~PositionalUnion() = default;

size_t PositionalUnion::lower(size_t first, size_t past, int32_t target) const {
  if (denseStart >= 0) return (size_t)std::clamp((int64_t)target - denseStart, (int64_t)first, (int64_t)past);
  return (size_t)screaming::gallopLowerBound((int64_t)first, (int64_t)past, target,
      [&](int64_t i) { return remaining[(size_t)i]; });
}

size_t PositionalUnion::memory() const {
  return buckets.capacity() * sizeof(Bucket) + bucketBytes + row.capacity() * sizeof(WordOccurrence)
      + (cursors ? cursors->size() * sizeof(Cursor) : 0);
}

size_t PositionalUnion::estimateStripe() const {
  double positions = 0;
  ReadRequestPoll poll;
  for (const auto& state : states) {
    poll();
    positions += (double)state.totalTermFreq;
  }
  // Use an average over document IDs, including those outside the mask.
  // Allow for bucket capacity and the temporary overlap when a bucket grows.
  size_t left = maskSize() - maskIndex;
  double room = (double)stripePositionBudget(limit) * maxDoc;
  return positions * (double)left <= room ? left : std::max<size_t>(1, (size_t)(room / positions));
}

void PositionalUnion::clearBuckets() {
  std::pmr::vector<Bucket>(buckets.get_allocator()).swap(buckets);
  bucketBytes = released = 0;
}

bool PositionalUnion::fill(size_t from, size_t past) {
  clearBuckets();
  firstWindow = at(from) / WINDOW;
  size_t windows = (size_t)(at(past - 1) / WINDOW - firstWindow + 1);
  if (windows > limit / sizeof(Bucket)) return false;
  buckets.resize(windows);
  ++counts.walks;
  counts.peakBytes = std::max<uint64_t>(counts.peakBytes, memory() + sizeof(Cursor));

  auto append = [&](int32_t doc, int32_t pos, uint32_t ordinal) {
    auto& bucket = buckets[(size_t)(doc / WINDOW - firstWindow)];
    if (bucket.size() == bucket.capacity()) {
      size_t next = std::max<size_t>(16, 2 * bucket.size());
      auto used = buckets.capacity() * sizeof(Bucket) + bucketBytes;
      if (used > limit || next > (limit - used) / sizeof(Hit)) return false;
      counts.peakBytes = std::max<uint64_t>(counts.peakBytes, memory() + next * sizeof(Hit) + sizeof(Cursor));
      auto before = bucket.capacity();
      bucket.reserve(next);
      bucketBytes += (bucket.capacity() - before) * sizeof(Hit);
    }
    bucket.push_back({doc, pos, ordinal});
    return true;
  };
  // A pulsed term can intersect the mask before any position decoding.
  // Other terms seek between masked docs without retaining a cursor.
  size_t visited = 0;
  int32_t firstDoc = at(from), lastDoc = at(past - 1);
  for (const auto& state : states) {
    if (!(visited++ & 1023)) pollReadRequest();
    if (state.docsStart == state.docsEnd) {
      if (state.pulsedDoc < firstDoc || state.pulsedDoc > lastDoc) continue;
      auto index = lower(from, past, state.pulsedDoc);
      if (index < past && at(index) == state.pulsedDoc
          && !visitPulsed(state, counts, [&](auto pos, auto ord) { return append(state.pulsedDoc, pos, ord); })) {
        return false;
      }
      continue;
    }
    if (DocsOnlyEnum::firstDocLowerBound(state) > lastDoc) continue;
    Cursor cursor(state);
    for (auto i = from; i < past;) {
      if (!(counts.advances++ & 1023)) pollReadRequest();
      auto doc = cursor.docs.advance(at(i));
      if (doc > lastDoc) break;
      i = lower(i, past, doc);
      if (at(i) != doc) continue;
      if (!cursor.visit(counts, [&](auto pos, auto ord) { return append(doc, pos, ord); })) return false;
      ++i;
    }
  }
  ReadRequestPoll poll;
  for (auto& bucket : buckets) {
    poll();
    std::ranges::sort(bucket, [&](const Hit& a, const Hit& b) {
      poll();
      return a < b;
    });
  }
  return true;
}

void PositionalUnion::direct(int32_t doc, bool retain) {
  auto emit = [&](int32_t pos, uint32_t ord) {
    row.push_back({pos, pos, ord});
    return true;
  };
  auto append = [&](Cursor& cursor) {
    auto found = cursor.docs.docId();
    if (found < doc) {
      ++counts.advances;
      found = cursor.docs.advance(doc);
    }
    if (found == doc) cursor.visit(counts, emit);
  };
  if (retain && !initializedCursors) {
    ReadRequestPoll poll;
    for (const auto& state : states) {
      poll();
      if (state.docsStart == state.docsEnd) continue;
      if (!cursors) cursors.emplace(row.get_allocator().resource());
      cursors->emplace_back(state);
    }
    initializedCursors = true;
  }
  size_t next = 0;
  size_t visited = 0;
  for (const auto& state : states) {
    if (!(visited++ & 1023)) pollReadRequest();
    if (state.docsStart == state.docsEnd) {
      if (state.pulsedDoc == doc) visitPulsed(state, counts, emit);
    } else if (retain) {
      append((*cursors)[next++]);
    } else {
      // Even one document can exceed the staging limit.
      Cursor cursor(state);
      append(cursor);
    }
  }
  ReadRequestPoll poll;
  std::ranges::sort(row, [&](const WordOccurrence& a, const WordOccurrence& b) {
    poll();
    return a < b;
  });
  counts.peakBytes = std::max<uint64_t>(counts.peakBytes, memory() + (retain ? 0 : sizeof(Cursor)));
}

void PositionalUnion::masked(int32_t doc) {
  if (maskIndex >= stripeEnd) {
    auto count = stripeDocs ? std::min(stripeDocs, maskSize() - maskIndex) : estimateStripe();
    while (!fill(maskIndex, maskIndex + count)) {
      if (count == 1) {
        clearBuckets();
        stripeEnd = maskIndex + 1;
        stripeDocs = 0;  // An unbufferable row says nothing about the next one.
        direct(doc, false);
        return;
      }
      count /= 2;
    }
    stripeEnd = maskIndex + count;
    auto used = buckets.capacity() * sizeof(Bucket) + bucketBytes;
    stripeDocs = used <= limit / 2 ? 2 * count : count;
  }
  auto window = (size_t)(doc / WINDOW - firstWindow);
  ReadRequestPoll poll;
  for (; released < window; ++released) {
    poll();
    bucketBytes -= buckets[released].capacity() * sizeof(Hit);
    Bucket(buckets.get_allocator().resource()).swap(buckets[released]);
  }
  auto [first, past] = std::ranges::equal_range(buckets[window], doc, {}, &Hit::doc);
  row.reserve((size_t)(past - first));
  for (; first != past; ++first) {
    poll();
    row.push_back({first->position, first->position, first->ordinal});
  }
  counts.peakBytes = std::max<uint64_t>(counts.peakBytes, memory());
}

std::span<const WordOccurrence> PositionalUnion::read(int32_t doc) {
  assert(doc >= current);
  if (doc == current) return row;
  current = doc;
  row.clear();
  if (states.empty()) return row;
  maskIndex = lower(maskIndex, maskSize(), doc);
  if (maskIndex == maskSize() || at(maskIndex) != doc) return row;
  if (route == Route::CURSORS) direct(doc, true);
  else masked(doc);
  // The caller has a private copy of the returned row. Once it passes the
  // last masked doc in a window the whole underlying bucket is disposable.
  if (route == Route::MASKED && !buckets.empty()
      && (maskIndex + 1 == stripeEnd || at(maskIndex + 1) / WINDOW != doc / WINDOW)) {
    bucketBytes -= buckets[released].capacity() * sizeof(Hit);
    Bucket(buckets.get_allocator().resource()).swap(buckets[released++]);
  }
  return row;
}

} // namespace luxir
