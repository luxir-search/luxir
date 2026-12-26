// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermHeadsCache.h"

#include <algorithm>
#include <exception>
#include <memory_resource>
#include <ranges>
#include <span>
#include <tuple>

#include "luxir/index/CommitSnapshot.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/BackgroundGate.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"

namespace luxir {

namespace {

constexpr std::chrono::hours FORGET_AFTER{1};  // a field that is not searched any more

void count(std::atomic<uint64_t>& total, uint64_t n = 1) { total.fetch_add(n, std::memory_order_relaxed); }

} // namespace

// A part of one of the cache's totals, for as long as it lives.
struct TermHeadsCache::Share {
  std::shared_ptr<TermHeadsCache> cache;
  std::atomic<uint64_t>* total;
  uint64_t n;

  Share(TermHeadsCache& cache, std::atomic<uint64_t>& total, uint64_t n)
      : cache(cache.shared_from_this()), total(&total), n(n) { count(total, n); }
  Share(Share&& other) noexcept : cache(std::move(other.cache)), total(other.total), n(other.n) {}
  ~Share() {
    if (cache) total->fetch_sub(n, std::memory_order_relaxed);
  }
};

struct TermHeadsCache::Table {
  const std::vector<char> data;
  const TermHeads heads;
  const Share bytes;
  const Share one;

  Table(std::vector<char> built, Share&& bytes)
      : data(std::move(built)), heads(*TermHeads::parse(data)), bytes(std::move(bytes)),
        one(*this->bytes.cache, this->bytes.cache->tables, 1) {}
};

void TermHeadsCache::enqueue(const std::shared_ptr<TermHeadsField>& field, const std::shared_ptr<SegmentCore>& core) noexcept {
  auto segment = TermHeadsField::idOf(*core);
  try {
    std::lock_guard lock(mutex);
    if (stopped) return;
    if (!scheduled) arena.enqueue([self = shared_from_this()] { self->drain(); });
    scheduled = true;
    queue.push_back({field, core, segment});
  } catch (const std::exception&) {
    // Out of memory. A later search asks again.
    std::lock_guard lock(field->mutex);
    if (auto* slot = field->find(segment)) slot->building = false;
  }
}

void TermHeadsCache::drain() noexcept {
  std::unique_lock lock(mutex);
  running = true;
  while (!stopped && !queue.empty()) {
    auto next = std::exchange(queue, {});
    lock.unlock();
    // Flushes and merges need most of the arena, and wait while it is full.
    auto width = std::clamp<int64_t>(arena.max_concurrency() / 4, 1, (int64_t)next.size());
    std::atomic<size_t> begun = 0;
    auto buildNext = [&](int64_t) { build(next[begun++], width); };
    try {
      backgroundFor((int64_t)next.size(), width, buildNext);
    } catch (const std::exception&) {
      while (begun < next.size()) buildNext(0);  // No memory for helpers. They have left.
    }
    lock.lock();
  }
  scheduled = running = false;
  changed.notify_all();
}

void TermHeadsCache::build(const Build& next, int64_t width) noexcept {
  auto field = next.field.lock();
  if (!field) return;
  auto core = next.core.lock();
  std::shared_ptr<const Table> table;
  bool failed = false;
  if (core) {
    MetricScope metric(*metrics, metricActivity(MetricStage::FUZZY_TABLE_BUILD));
    try {
      table = make(*field, *core, width);
      if (table) metric.finish();
    } catch (const std::exception& e) {
      failed = true;
      metric.finish(MetricOutcome::ERROR);
      LOG_WARN("no table for the terms of field {} in segment {}, fuzzy searches walk them: {}", field->name, core->segmentName(), e.what());
    }
  }
  std::lock_guard lock(field->mutex);
  auto* slot = field->find(next.segment);
  if (!slot) return;
  if (failed) slot->retryAt = TermHeadsField::Clock::now() + retryAfter;
  if (table) slot->refused.reset();
  slot->table = std::move(table);
  field->tables.reset();
  slot->building = false;
}

// Null when there is no room, or the cache was stopped. Reads the terms twice
// the first time. After that the size of everything is known, so that nothing is
// evicted before it is, and nothing grows or is copied.
std::shared_ptr<const TermHeadsCache::Table> TermHeadsCache::make(TermHeadsField& field, SegmentCore& core, int64_t width) {
  Signal::emit("termHeadsBuild");
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  auto& postings = *core.spaceReader(field.space);
  auto& record = *postings.fieldInfo(field.name);
  auto& file = core.part(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole().file();
  uint64_t window = TermsEnum::Scan::windowFor(ReadAdvice::dataCapacity(file), (uint64_t)width);
  auto addAll = [&](auto& to) {
    MemPool pool;
    TermsEnum terms(pool, postings, record, TermsEnum::Exact());
    TermsEnum::Scan scan(terms, window);
    while (terms.nextTerm(scan)) {
      to.add((std::string_view)terms.term());
      if (terms.ord() % 4096 == 0 && stopped.load(std::memory_order_relaxed)) return false;
    }
    return true;
  };

  auto id = TermHeadsField::idOf(core);
  std::optional<TermHeads::Counter> counted;
  {
    std::lock_guard lock(field.mutex);
    auto* slot = field.find(id);
    if (!slot) return nullptr;  // The segment was merged away.
    counted = slot->counted;
  }
  if (!counted && !addAll(counted.emplace())) return nullptr;
  double saving;
  {
    std::lock_guard lock(field.mutex);
    auto* slot = field.find(id);
    if (!slot) return nullptr;
    slot->counted = counted;
    saving = field.saving(record.indexedTotals().numTerms, TermHeadsField::Clock::now());
  }
  auto bytes = reserve(sizeOf(*counted), saving);
  if (!bytes) {
    std::lock_guard lock(field.mutex);
    if (auto* slot = field.find(id)) slot->refused = field.demand;
    return nullptr;
  }
  TermHeads::Builder builder(*counted);
  if (!addAll(builder)) return nullptr;
  return std::make_shared<const Table>(builder.finish(), std::move(*bytes));
}

uint64_t TermHeadsCache::sizeOf(const TermHeads::Counter& counted) { return sizeof(Table) + counted.tableBytes(); }

bool TermHeadsCache::fits(uint64_t bytes) const {
  uint64_t limit = maxBytes.load(std::memory_order_relaxed);
  return bytes <= limit && used.load(std::memory_order_relaxed) <= limit - bytes;
}

std::optional<TermHeadsCache::Share> TermHeadsCache::reserve(uint64_t bytes, double saving) {
  std::lock_guard lock(mutex);
  if (stopped) return {};
  if (!makeRoom(bytes, saving)) {
    count(refused);
    return {};
  }
  return Share(*this, used, bytes);
}

// Whether so many bytes more are within the limit, if need be after evicting
// tables. Those that save least for their size go first, but only if all that
// go save less than half of what the new one does. So a small table never costs
// a large one, and tables that are worth about the same do not take turns.
bool TermHeadsCache::makeRoom(uint64_t bytes, double saving) {
  uint64_t limit = maxBytes.load(std::memory_order_relaxed);
  uint64_t taken = used.load(std::memory_order_relaxed);
  auto fits = [&](uint64_t more) { return more <= limit && taken <= limit - more; };
  if (fits(bytes)) return true;

  struct Candidate {
    TermHeadsField* field;
    SegmentId segment;
    uint64_t bytes;
    double saving;
  };
  auto now = TermHeadsField::Clock::now();
  std::vector<Candidate> going;
  for (auto* field : fields) {
    std::lock_guard lock(field->mutex);
    for (auto& [segment, slot] : field->slots) {
      if (slot.table) going.push_back({field, segment, slot.table->bytes.n, field->saving(slot.table->heads.numTerms(), now)});
    }
  }
  std::ranges::sort(going, {}, [](const Candidate& c) { return c.saving / (double)c.bytes; });
  // A search may still use a table that goes. It is not waited for.
  size_t n = 0;
  double lost = 0;
  for (; n < going.size() && !fits(bytes); n++) {
    taken -= std::min(taken, going[n].bytes);
    lost += going[n].saving;
  }
  if (!fits(bytes) && bytes > 0) return false;
  going.resize(n);
  // The last ones may have made enough room without some of the others.
  std::ranges::reverse(going);
  std::erase_if(going, [&](const Candidate& c) {
    if (!fits(bytes + c.bytes)) return false;
    taken += c.bytes;
    lost -= c.saving;
    return true;
  });
  if (lost > saving / 2) return false;
  for (const Candidate& c : going) {
    std::lock_guard lock(c.field->mutex);
    auto* slot = c.field->find(c.segment);
    if (!slot) continue;  // It was merged away.
    slot->table.reset();
    c.field->tables.reset();
    count(evicted);
  }
  return true;
}

void TermHeadsCache::setMaxBytes(uint64_t bytes) {
  std::lock_guard lock(mutex);
  maxBytes = bytes;
  makeRoom(0, std::numeric_limits<double>::infinity());
}

TermHeadsCache::Stats TermHeadsCache::stats() const {
  auto get = [](const auto& value) { return value.load(std::memory_order_relaxed); };
  return {.tables = get(tables), .bytes = get(used), .maxBytes = get(maxBytes), .refused = get(refused),
          .evicted = get(evicted), .lookupsWith = get(lookupsWith), .lookupsWithout = get(lookupsWithout)};
}

void TermHeadsCache::stop() noexcept {
  std::unique_lock lock(mutex);
  stopped = true;
  changed.wait(lock, [&] { return !running; });
}

void TermHeadsCache::waitIdle() {
  std::unique_lock lock(mutex);
  changed.wait(lock, [&] { return !scheduled; });
}

TermHeadsField::TermHeadsField(std::shared_ptr<TermHeadsCache> cache, std::string_view space, std::string_view name)
    : cache(std::move(cache)), space(space), name(name) {
  std::lock_guard lock(this->cache->mutex);
  this->cache->fields.insert(this);
}

TermHeadsField::~TermHeadsField() {
  std::lock_guard lock(cache->mutex);
  cache->fields.erase(this);
}

TermHeadsField::SegmentId TermHeadsField::idOf(const SegmentCore& core) { return {core.id(), core.epoch()}; }

TermHeadsField::Slot* TermHeadsField::find(SegmentId segment) {
  auto slot = slots.find(segment);
  return slot == slots.end() ? nullptr : &slot->second;
}

std::shared_ptr<const TermHeadsField::Tables> TermHeadsField::allTables() {
  if (!tables) {
    Tables all;
    for (const auto& [segment, slot] : slots) if (slot.table) all.push_back({segment, slot.table});
    tables = std::make_shared<const Tables>(std::move(all));
  }
  return tables;
}

double TermHeadsField::saving(int64_t terms, Clock::time_point now) const {
  return demand.now(now) * std::sqrt((double)terms);
}

bool TermHeadsField::ask(Slot& slot, Clock::time_point now) {
  double searched = demand.now(now);
  if (slot.table || slot.building || now < slot.retryAt || searched < Demand::ENOUGH) return false;
  if (slot.refused && searched < 2 * slot.refused->now(now) && !cache->fits(TermHeadsCache::sizeOf(*slot.counted))) return false;
  return slot.building = true;
}

std::shared_ptr<TermHeadsField> TermHeadsFields::field(std::string_view space, std::string_view name) {
  std::lock_guard lock(mutex);
  if (auto found = fields.find({space, name}); found != fields.end()) return found->second;
  auto field = std::make_shared<TermHeadsField>(cache, space, name);
  fields.emplace(std::pair(std::string_view(field->space), std::string_view(field->name)), field);
  return field;
}

std::vector<std::shared_ptr<TermHeadsField>> TermHeadsFields::all() {
  std::lock_guard lock(mutex);
  return std::ranges::to<std::vector>(fields | std::views::values);
}

void TermHeadsFields::clear() {
  std::lock_guard lock(mutex);
  fields.clear();
  commit = 0;
}

void TermHeadsFields::opened(IndexReader& reader) noexcept try {
  if (cache->maxBytes.load(std::memory_order_relaxed) == 0) return;
  auto now = TermHeadsField::Clock::now();
  for (const auto& field : all()) {
    for (const auto& segment : reader.segments()) {
      auto id = TermHeadsField::idOf(segment.segmentCore());
      {
        std::lock_guard lock(field->mutex);
        if (field->demand.now(now) < TermHeadsField::Demand::ENOUGH) break;
        if (field->find(id)) continue;
      }
      auto* postings = segment.segmentCore().spaceReader(field->space);
      auto* record = postings ? postings->fieldInfo(field->name) : nullptr;
      if (!record || !record->terms() || !cache->suits(record->indexedTotals().numTerms)) continue;
      bool build;
      {
        std::lock_guard lock(field->mutex);
        if (isOld(reader)) return;
        build = field->ask(field->slots[id], now);
      }
      if (build) cache->enqueue(field, segment.segmentCoreShared());
    }
  }
} catch (const std::exception& e) {
  LOG_WARN("no tables for the terms of new segments until searches ask for them: {}", e.what());
}

void TermHeadsFields::published(const CommitSnapshot& snapshot, Clock::time_point now) noexcept try {
  commit.store(snapshot.id.index_gen, std::memory_order_relaxed);
  auto searched = all();
  if (searched.empty()) return;
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(snapshot.bytes, arena);
  std::vector<TermHeadsField::SegmentId> segments;
  for (const auto& segment : info.segments) segments.push_back({segment.seg_id, segment.creator_epoch});
  std::ranges::sort(segments);
  for (const auto& field : searched) {
    std::unique_lock lock(field->mutex);
    std::erase_if(field->slots, [&](const auto& slot) { return !std::ranges::binary_search(segments, slot.first); });
    field->tables.reset();
    if (now - field->demand.last() < FORGET_AFTER) continue;
    lock.unlock();
    std::lock_guard fieldsLock(mutex);
    fields.erase({field->space, field->name});
  }
} catch (const std::exception& e) {
  LOG_WARN("tables for the terms of segments that are gone stay until the next commit: {}", e.what());
}

TermHeadsSearch::Found TermHeadsSearch::find(const IndexReader& reader, const Segment& segment,
                                             const DecodedFieldRecord& field, TermsEnum& te,
                                             const SimilarPattern& pattern) {
  auto* fields = reader.termHeads();
  int64_t terms = field.indexedTotals().numTerms;
  if (fields == nullptr || !TermHeads::helps(pattern)) return {};
  auto& cache = *fields->cache;
  if (!cache.suits(terms) || cache.maxBytes.load(std::memory_order_relaxed) == 0) return {};
  int64_t lo = 0;
  int64_t hi = terms;
  if (!pattern.exactLead().empty()) {
    std::tie(lo, hi) = similar::termsWith(te, pattern.exactLead());
    if (hi - lo < cache.minTerms) return {};
  }

  double walk = (pattern.maxEdits() > 1 ? TermHeadsField::Demand::TWO_EDITS : 1) * std::sqrt((double)(hi - lo) / (double)terms);
  auto id = TermHeadsField::idOf(segment.segmentCore());
  const TermHeadsField::Table* table = nullptr;
  std::shared_ptr<TermHeadsField> build;
  {
    std::lock_guard lock(mutex);
    auto use = std::ranges::find_if(uses, [&](const Use& use) {
      return use.of == fields && use.field->name == (std::string_view)field.name && use.field->space == reader.path();
    });
    if (use == uses.end()) use = uses.insert(use, {fields, fields->field(reader.path(), (std::string_view)field.name)});
    auto take = [&] {
      auto at = std::ranges::lower_bound(*use->tables, id, {}, &TermHeadsField::Tables::value_type::first);
      if (at != use->tables->end() && at->first == id) table = at->second.get();
    };
    if (use->tables) take();
    if (!table || walk > use->demand) {
      auto now = Clock::now();
      std::lock_guard fieldLock(use->field->mutex);
      bool old = fields->isOld(reader);
      if (!old && walk > use->demand) use->field->demand.add(walk - use->demand, now);
      use->demand = std::max(use->demand, walk);
      if (!use->tables) {
        use->tables = use->field->allTables();
        take();
      }
      if (!table && !old && use->field->ask(use->field->slots[id], now)) build = use->field;
    }
  }
  count(table ? cache.lookupsWith : cache.lookupsWithout);
  Found found;
  if (table) found.heads = table->heads.within(lo, hi);
  if (build) cache.enqueue(build, segment.segmentCoreShared());
  return found;
}

} // namespace luxir
