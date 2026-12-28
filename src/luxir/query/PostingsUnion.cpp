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

void readPulsed(const TermsEnum::PostingsState& state, PositionalUnion::Stats& counts, std::pmr::vector<WordOccurrence>& row) {
  ++counts.postings;
  auto ord = occurrenceOrdinal(state);
  PosEnum::visitPulsed(state, [&](int32_t pos) {
    countPosition(counts);
    row.push_back({pos, pos, ord});
    return true;
  });
}

} // namespace

struct PositionalUnion::Cursor {
  DocsPosEnum docs;
  PosEnum positions;
  uint32_t ordinal;

  explicit Cursor(const TermsEnum::PostingsState& state)
      : docs(state), positions(docs), ordinal(occurrenceOrdinal(state)) {}

  void read(Stats& counts, std::pmr::vector<WordOccurrence>& row) {
    ++counts.postings;
    positions.startPositions<pollReadRequest>();
    for (auto pos = positions.nextPosition(); pos != PostingsReader::END; pos = positions.nextPosition()) {
      countPosition(counts);
      row.push_back({pos, pos, ordinal});
    }
  }
};

PositionalUnion::PositionalUnion(ExpansionStates states, int32_t maxDoc, Route route, size_t bufferBytes,
                                 std::pmr::memory_resource* memory)
    : states(states), maxDoc(maxDoc), limit(bufferBytes / (3 * sizeof(Hit))),
      route(route), frequent(memory), upcoming(memory), groups(memory), hits(memory), row(memory) {
  const size_t most = limit * sizeof(Hit) / sizeof(Cursor);
  double postings = 0;
  ReadRequestPoll poll;
  for (size_t list = 0; list < states.size(); ++list) {
    poll();
    const auto& state = states[list];
    if (state.docsStart == state.docsEnd) continue;  // One document. There is nothing to open.
    if (route == Route::CURSORS || (route == Route::AUTO && (states.size() <= FEW_LISTS
        || ((int64_t)state.docFreq * FREQUENT >= maxDoc && frequent.size() < most)))) {
      frequent.push_back((uint32_t)list);
    } else {
      ++sizes[(size_t)std::bit_width((uint32_t)state.docFreq)];
      postings += state.docFreq;
    }
  }
  density = postings / maxDoc;
}

PositionalUnion::~PositionalUnion() = default;

size_t PositionalUnion::memory() const {
  return (frequent.capacity() * sizeof(uint32_t)) + (upcoming.capacity() + groups.capacity()) * sizeof(int32_t) + hits.capacity() * sizeof(Hit)
      + row.capacity() * sizeof(WordOccurrence) + (cursors ? cursors->size() * sizeof(Cursor) : 0);
}

void PositionalUnion::add(const Hit& hit) {
  if (hits.size() >= limit && windowEnd - windowStart > 1) narrow();
  if (hit.doc < windowEnd) hits.push_back(hit);
  else upcoming[hit.list] = std::min(upcoming[hit.list], hit.doc);
}

// There are too many hits. Those in the second half of the window are left for a later walk.
void PositionalUnion::narrow() {
  while (hits.size() >= limit && windowEnd - windowStart > 1) {
    windowEnd = windowStart + (windowEnd - windowStart) / 2;
    std::erase_if(hits, [&](const Hit& hit) {
      if (hit.doc < windowEnd) return false;
      upcoming[hit.list] = std::min(upcoming[hit.list], hit.doc);
      groups[hit.list / GROUP] = std::min(groups[hit.list / GROUP], hit.doc);
      return true;
    });
  }
}

void PositionalUnion::expect(std::span<const int32_t> docs) {
  assert(docs.empty() || docs.front() >= lastInBatch);
  batch = docs;
  batchAt = 0;
  if (!docs.empty()) lastInBatch = docs.back();
  offered += (int64_t)docs.size();
}

// The first document from this one on that can be read.
int32_t PositionalUnion::nextInBatch(int32_t doc, size_t& from) const {
  if (doc > lastInBatch) return doc;
  from = (size_t)(screaming::gallopLowerBound(batch.data() + from, batch.data() + batch.size(), doc) - batch.data());
  return batch[from];
}

// Returns the list's first document behind the window.
int32_t PositionalUnion::readList(size_t list) {
  const auto& state = states[list];
  const bool unread = upcoming[list] == 0;
  size_t next = batchAt;
  upcoming[list] = PostingsReader::END;
  if (state.docsStart == state.docsEnd) {
    if (state.pulsedDoc >= windowEnd) return state.pulsedDoc;
    if (state.pulsedDoc >= windowStart && nextInBatch(state.pulsedDoc, next) == state.pulsedDoc) {
      add({state.pulsedDoc, (uint32_t)list});
    }
    return upcoming[list];
  }
  if (unread) {
    auto first = DocsOnlyEnum::firstDocLowerBound(state);
    if (first >= windowEnd) return first;
  }
  DocsOnlyEnum docs(state);
  auto doc = docs.advance(windowStart);
  ++counts.advances;
  while (doc < windowEnd) {
    auto wanted = nextInBatch(doc, next);
    if (wanted == doc) {
      add({doc, (uint32_t)list});
      doc = docs.nextDoc();
    } else {
      doc = docs.advance(wanted);
    }
  }
  return std::min(upcoming[list], doc);
}

// About so many lists have one of this many documents in a row.
double PositionalUnion::reach(double docs) const {
  double some = 0;
  for (size_t bits = 1; bits < sizes.size(); ++bits) {
    some += sizes[bits] * std::min(1.0, 0.75 * (double)(1u << bits) * docs / maxDoc);
  }
  return some;
}

double PositionalUnion::cost(int32_t doc, int32_t from) {
  constexpr double READ = 5, ADVANCE = 0.05;
  ask(doc);
  const double rest = lastInBatch < doc ? INFINITY
      : (reach(lastInBatch - from) + density * (lastInBatch - doc) / (double)UnionGatherer::LIST_COST) / left();
  return READ + ADVANCE * (double)frequent.size() + std::min(reach(doc - from), rest);
}

void PositionalUnion::ask(int32_t doc) {
  if (doc == lastAsked) return;
  lastAsked = doc;
  ++asked;
  nextInBatch(doc, batchAt);
}

// About so many documents of the batch will be read, with this one. That is known from the ones before.
double PositionalUnion::left() const {
  const auto docs = (double)(batch.size() - batchAt);
  return 1 + (docs - 1) * std::min(1.0, (double)asked / ((double)offered - docs + 64));
}

// The rest of the batch is one window if that is less work than one for each document that will
// be read. Each of their windows opens the lists that have a document since the last one.
int32_t PositionalUnion::span(int32_t doc) const {
  if (lastInBatch - doc < width) return width;
  const int32_t whole = lastInBatch - doc + 1;
  const double reads = left();
  auto cost = [&](double gap, double docs) {
    return docs * density + (double)UnionGatherer::LIST_COST * reach(gap + docs);
  };
  return cost(0, whole) <= cost(0, width) + (reads - 1) * cost(whole / reads, width) ? whole : width;
}

void PositionalUnion::open() {
  opened = true;
  upcoming.resize(states.size());
  groups.resize((states.size() + GROUP - 1) / GROUP);
  if (frequent.empty()) return;
  cursors.emplace(row.get_allocator().resource());
  ReadRequestPoll poll;
  for (auto list : frequent) {
    poll();
    cursors->emplace_back(states[list]);
    upcoming[list] = PostingsReader::END;
  }
}

void PositionalUnion::walk(int32_t doc) {
  if (windowEnd == 0 || doc - windowEnd >= width) {
    width = minWindow;
  } else if (hits.size() <= limit / 2 && windowEnd - windowStart >= width) {
    width = std::min(2 * width, maxWindow);
  } else {
    width = windowEnd - windowStart;
  }
  hits.clear();
  windowStart = doc;
  windowEnd = doc + std::min(span(doc), maxDoc - doc);
  at = 0;
  ++counts.walks;
  for (size_t group = 0; group < groups.size(); ++group) {
    if (!(group & 15)) pollReadRequest();
    if (groups[group] >= windowEnd) continue;
    int32_t least = PostingsReader::END;
    size_t past = std::min(states.size(), (group + 1) * GROUP);
    groups[group] = least;
    for (size_t list = group * GROUP; list < past; ++list) {
      if (upcoming[list] < windowEnd) upcoming[list] = readList(list);
      least = std::min(least, upcoming[list]);
    }
    // What was left of this group's own hits is known to its lists.
    groups[group] = std::min(least, groups[group]);
  }
  ReadRequestPoll poll;
  std::ranges::sort(hits, [&](const Hit& a, const Hit& b) {
    poll();
    return a < b;
  });
  counts.peakBytes = std::max<uint64_t>(counts.peakBytes, memory() + sizeof(Cursor));
}

std::span<const WordOccurrence> PositionalUnion::read(int32_t doc) {
  assert(doc >= current && doc < maxDoc);
  if (doc == current) return row;
  assert(doc > lastInBatch || std::ranges::binary_search(batch, doc));
  current = doc;
  ask(doc);
  row.clear();
  if (!opened) open();
  ReadRequestPoll poll;
  if (cursors) {
    for (auto& cursor : *cursors) {
      poll();
      auto found = cursor.docs.docId();
      if (found < doc) {
        ++counts.advances;
        found = cursor.docs.advance(doc);
      }
      if (found == doc) cursor.read(counts, row);
    }
  }
  if (frequent.size() < states.size()) {
    if (doc >= windowEnd) walk(doc);
    at = (size_t)screaming::gallopLowerBound((int64_t)at, (int64_t)hits.size(), doc,
                                             [&](int64_t i) { return hits[(size_t)i].doc; });
    for (; at < hits.size() && hits[at].doc == doc; ++at) {
      poll();
      const auto& state = states[hits[at].list];
      if (state.docsStart == state.docsEnd) {
        readPulsed(state, counts, row);
      } else {
        Cursor cursor(state);
        cursor.docs.advance(doc);
        cursor.read(counts, row);
      }
    }
  }
  std::ranges::sort(row, [&](const WordOccurrence& a, const WordOccurrence& b) {
    poll();
    return a < b;
  });
  counts.peakBytes = std::max<uint64_t>(counts.peakBytes, memory());
  return row;
}

} // namespace luxir
