// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SegmentTableCache.h"

#include <algorithm>
#include <exception>
#include <ranges>

#include "luxir/index/CommitSnapshot.h"
#include "luxir/util/BackgroundGate.h"
#include "luxir/util/log.h"
#include "luxir/util/screaming.h"

namespace luxir {

namespace {

void count(std::atomic<uint64_t>& total, uint64_t n = 1) { total.fetch_add(n, std::memory_order_relaxed); }

} // namespace

template <class Policy>
SegmentTableCache<Policy>::Share::Share(SegmentTableCache& cache, std::atomic<uint64_t>& total, uint64_t n)
    : cache(cache.shared_from_this()), total(&total), n(n) { count(total, n); }

template <class Policy>
SegmentTableCache<Policy>::Share::Share(Share&& other) noexcept
    : cache(std::move(other.cache)), total(other.total), n(other.n) {}

template <class Policy>
SegmentTableCache<Policy>::Share::~Share() {
  if (cache) total->fetch_sub(n, std::memory_order_relaxed);
}

template <class Policy>
void SegmentTableCache<Policy>::enqueue(const std::shared_ptr<SegmentTableField<Policy>>& field, const std::shared_ptr<SegmentCore>& core) noexcept {
  auto segment = SegmentTableField<Policy>::idOf(*core);
  try {
    std::lock_guard lock(mutex);
    if (stopped) return;
    if (!scheduled) arena.enqueue([self = this->shared_from_this()] { self->drain(); });
    scheduled = true;
    queue.push_back({field, core, segment});
  } catch (const std::exception&) {
    // Out of memory. A later search asks again.
    std::lock_guard lock(field->mutex);
    if (auto* slot = field->find(segment)) slot->building = false;
  }
}

template <class Policy>
void SegmentTableCache<Policy>::drain() noexcept {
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

template <class Policy>
void SegmentTableCache<Policy>::build(const Build& next, int64_t width) noexcept {
  auto field = next.field.lock();
  if (!field) return;
  auto core = next.core.lock();
  std::shared_ptr<const Table> table;
  bool failed = false;
  if (core) {
    auto started = Field::Clock::now();
    MetricScope metric(*metrics, metricActivity(Policy::stage));
    try {
      BuildContext context(*this, *field, next.segment);
      auto* postings = core->spaceReader(field->space);
      if (postings) {
        if (auto* record = postings->fieldInfo(field->name)) {
          table = Policy::build(context, *postings, *record, width);
        }
      }
      if (table) {
        metric.finish();
        count(built);
        count(buildNanos, (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            Field::Clock::now() - started).count());
      }
    } catch (const std::exception& e) {
      failed = true;
      metric.finish(MetricOutcome::ERROR);
      LOG_WARN("no cached table for field {} in segment {}: {}", field->name, core->segmentName(), e.what());
    }
  }
  std::lock_guard lock(field->mutex);
  auto* slot = field->find(next.segment);
  if (!slot) return;
  if (core && !table && slot->refused && slot->size.peak > limit() && limit() > 0) {
    LOG_WARN("field {} in segment {} is searched without a table that takes {} bytes: {} is {}", field->name,
             core->segmentName(), slot->size.peak, Policy::limitOption, limit());
  }
  if (failed) slot->retryAt = Field::Clock::now() + retryAfter;
  if (table) {
    slot->refused.reset();
    slot->refusal = Room::FIT;
    slot->avoided = 0;
  }
  slot->table = std::move(table);
  field->tables.reset();
  slot->building = false;
}

template <class Policy>
bool SegmentTableCache<Policy>::fits(uint64_t bytes) const {
  uint64_t limit = maxBytes.load(std::memory_order_relaxed);
  return bytes <= limit && used.load(std::memory_order_relaxed) <= limit - bytes;
}

template <class Policy>
std::optional<typename SegmentTableCache<Policy>::Share> SegmentTableCache<Policy>::reserve(
    SegmentTableSize size, double saving, Room& result) {
  std::lock_guard lock(mutex);
  if (stopped) return {};
  result = makeRoom(size, saving);
  if (result != Room::FIT) {
    count(refused);
    return {};
  }
  Share share(*this, used, size.peak);
  peak.store(std::max(peak.load(std::memory_order_relaxed), used.load(std::memory_order_relaxed)),
             std::memory_order_relaxed);
  return share;
}

// Choose victims even if a reader pins them. Dropping their slots prevents
// new pins; the build is refused until those readers actually return the bytes.
template <class Policy>
auto SegmentTableCache<Policy>::makeRoom(SegmentTableSize size, double saving) -> Room {
  auto bytes = size.peak;
  uint64_t limit = maxBytes.load(std::memory_order_relaxed);
  if (bytes > limit) return Room::TOO_LARGE;
  uint64_t taken = used.load(std::memory_order_relaxed);
  auto fits = [&](uint64_t more) { return more <= limit && taken <= limit - more; };
  if (fits(bytes)) return Room::FIT;

  struct Candidate {
    Field* field;
    SegmentId segment;
    uint64_t bytes;
    double saving;
    double density() const { return saving / (double)bytes; }
  };
  auto now = Field::Clock::now();
  std::vector<Candidate> going;
  for (auto* field : fields) {
    std::lock_guard lock(field->mutex);
    double searches = field->demand.now(now);
    for (auto& [segment, slot] : field->slots) {
      if (!slot.table) continue;
      auto retained = slot.table->bytes.n;
      going.push_back({field, segment, retained, searches * slot.work});
    }
  }
  std::ranges::sort(going, {}, &Candidate::density);
  size_t n = 0;
  for (; n < going.size() && !fits(bytes); n++) taken -= std::min(taken, going[n].bytes);
  if (!fits(bytes) && bytes) return Room::PINNED;
  going.resize(n);
  std::ranges::reverse(going);
  std::erase_if(going, [&](const Candidate& c) {
    if (c.bytes > limit - bytes || !fits(bytes + c.bytes)) return false;
    taken += c.bytes;
    return true;
  });
  double saved = 0;
  for (const auto& c : going) saved += c.saving;
  // The last victim can free much more than the requested space. Do not
  // throw away more total savings than the incoming table can recover.
  if (!Policy::paysFor(saved, saving)) return Room::COLD;
  for (const auto& c : going) {
    std::lock_guard lock(c.field->mutex);
    auto* slot = c.field->find(c.segment);
    if (!slot || !slot->table) continue;
    slot->table.reset();
    c.field->tables.reset();
    count(evicted);
  }
  return this->fits(bytes) ? Room::FIT : Room::PINNED;
}

template <class Policy>
void SegmentTableCache<Policy>::setMaxBytes(uint64_t bytes) {
  std::lock_guard lock(mutex);
  maxBytes = bytes;
  makeRoom({1, 0}, std::numeric_limits<double>::infinity());
}

template <class Policy>
SegmentTableCache<Policy>::Stats SegmentTableCache<Policy>::stats() const {
  auto get = [](const auto& value) { return value.load(std::memory_order_relaxed); };
  return {.tables = get(tables), .bytes = get(used), .maxBytes = get(maxBytes), .refused = get(refused),
          .evicted = get(evicted), .lookupsWith = get(lookupsWith), .lookupsWithout = get(lookupsWithout),
          .peakBytes = get(peak), .readyBytes = get(ready), .built = get(built), .buildNanos = get(buildNanos)};
}

template <class Policy>
void SegmentTableCache<Policy>::stop() noexcept {
  std::unique_lock lock(mutex);
  stopped = true;
  changed.wait(lock, [&] { return !running; });
}

template <class Policy>
void SegmentTableCache<Policy>::waitIdle() {
  std::unique_lock lock(mutex);
  changed.wait(lock, [&] { return !scheduled; });
}

template <class Policy>
SegmentTableField<Policy>::SegmentTableField(std::shared_ptr<SegmentTableCache<Policy>> cache, std::string_view space, std::string_view name)
    : cache(std::move(cache)), space(space), name(name) {
  std::lock_guard lock(this->cache->mutex);
  this->cache->fields.insert(this);
}

template <class Policy>
SegmentTableField<Policy>::~SegmentTableField() {
  std::lock_guard lock(cache->mutex);
  cache->fields.erase(this);
}

template <class Policy>
SegmentTableField<Policy>::Slot* SegmentTableField<Policy>::find(SegmentId segment) {
  auto slot = slots.find(segment);
  return slot == slots.end() ? nullptr : &slot->second;
}

template <class Policy>
std::shared_ptr<const typename SegmentTableField<Policy>::Tables> SegmentTableField<Policy>::allTables() {
  if (!tables) {
    Tables all;
    for (const auto& [segment, slot] : slots) if (slot.table) all.push_back({segment, slot.table});
    tables = std::make_shared<const Tables>(std::move(all));
  }
  return tables;
}

template <class Policy>
auto SegmentTableField<Policy>::slotFor(SegmentId id, const DecodedFieldRecord& record) -> Slot& {
  auto [at, inserted] = slots.try_emplace(id);
  auto& slot = at->second;
  if (inserted) {
    slot.work = Policy::work(record);
    slot.buildCost = Policy::buildCost(record);
    if (slot.work > 0) openingDemand = std::min(openingDemand, WORK_BEFORE_BUILD * slot.buildCost / slot.work);
  }
  return slot;
}

template <class Policy>
bool SegmentTableField<Policy>::ask(Slot& slot, Clock::time_point now) {
  using Room = typename Cache::Room;
  if (slot.table || slot.building || now < slot.retryAt
      || (!primed && Policy::admissionWork(slot.avoided, saving(slot, now)) < WORK_BEFORE_BUILD * slot.buildCost)) return false;
  if (slot.refused && !cache->fits(slot.size.peak)) {
    if (slot.refusal == Room::TOO_LARGE && slot.size.peak > cache->limit()) return false;
    if (slot.refusal == Room::PINNED) return false;
    if (slot.refusal == Room::COLD && demand.now(now) < 2 * slot.refused->now(now)) return false;
  }
  admitted = true;
  return slot.building = true;
}

template <class Policy>
std::shared_ptr<SegmentTableField<Policy>> SegmentTableFields<Policy>::field(std::string_view space, std::string_view name) {
  std::lock_guard lock(mutex);
  if (auto found = fields.find({space, name}); found != fields.end()) return found->second;
  auto field = std::make_shared<SegmentTableField<Policy>>(cache, space, name);
  fields.emplace(std::pair(std::string_view(field->space), std::string_view(field->name)), field);
  return field;
}

template <class Policy>
std::vector<std::shared_ptr<SegmentTableField<Policy>>> SegmentTableFields<Policy>::all() {
  std::lock_guard lock(mutex);
  return std::ranges::to<std::vector>(fields | std::views::values);
}

template <class Policy>
void SegmentTableFields<Policy>::clear() {
  std::lock_guard lock(mutex);
  fields.clear();
  commit = 0;
}

template <class Policy>
void SegmentTableFields<Policy>::prime(std::string_view space, std::string_view name) {
  auto selected = field(space, name);
  std::lock_guard lock(selected->mutex);
  selected->primed = true;
}

template <class Policy>
void SegmentTableFields<Policy>::opened(IndexReader& reader) noexcept try {
  if (cache->maxBytes.load(std::memory_order_relaxed) == 0) return;
  auto now = Field::Clock::now();
  for (const auto& field : all()) {
    {
      std::lock_guard lock(field->mutex);
      if (!field->primed && (!field->admitted || field->demand.now(now) < field->openingDemand)) continue;
    }
    for (const auto& segment : reader.segments()) {
      auto id = SegmentTableField<Policy>::idOf(segment.segmentCore());
      {
        std::lock_guard lock(field->mutex);
        if (field->find(id)) continue;
      }
      auto* postings = segment.segmentCore().spaceReader(field->space);
      auto* record = postings ? postings->fieldInfo(field->name) : nullptr;
      if (!record || !cache->eligible(*record)) continue;
      bool build;
      {
        std::lock_guard lock(field->mutex);
        if (isOld(reader)) return;
        if (field->find(id)) continue;
        auto& slot = field->slotFor(id, *record);
        // Recent field traffic predicts how much a new segment will save.
        slot.avoided = field->saving(slot, now);
        build = field->ask(slot, now);
      }
      if (build) cache->enqueue(field, segment.segmentCoreShared());
    }
  }
} catch (const std::exception& e) {
  LOG_WARN("no cached tables for new segments until searches ask for them: {}", e.what());
}

template <class Policy>
void SegmentTableFields<Policy>::published(const CommitSnapshot& snapshot, Clock::time_point) noexcept try {
  commit.store(snapshot.id.index_gen, std::memory_order_relaxed);
  for (const auto& field : all()) {
    std::lock_guard lock(field->mutex);
    const auto* next = snapshot.segmentKeys.data();
    const auto* past = next + snapshot.segmentKeys.size();
    if (std::erase_if(field->slots, [&](const auto& slot) {
      if (next == past) return true;
      next = screaming::gallopLowerBound(next, past, slot.first);
      return next == past || *next != slot.first;
    })) {
      field->tables.reset();
    }
  }
} catch (const std::exception& e) {
  LOG_WARN("cached tables for segments that are gone stay until the next commit: {}", e.what());
}


template <class Policy>
bool SegmentTableCache<Policy>::BuildContext::cancelled() const {
  if (cache.stopped.load(std::memory_order_relaxed)) return true;
  std::lock_guard lock(field.mutex);
  return field.find(id) == nullptr;
}

template <class Policy>
std::optional<typename Policy::BuildInfo> SegmentTableCache<Policy>::BuildContext::previousSize() const {
  std::lock_guard lock(field.mutex);
  auto* slot = field.find(id);
  return slot ? slot->counted : std::nullopt;
}

template <class Policy>
void SegmentTableCache<Policy>::BuildContext::remember(const typename Policy::BuildInfo& counted) {
  std::lock_guard lock(field.mutex);
  if (auto* slot = field.find(id)) slot->counted = counted;
}

template <class Policy>
auto SegmentTableCache<Policy>::BuildContext::reserve(SegmentTableSize size) -> std::optional<Share> {
  double saving;
  {
    std::lock_guard lock(field.mutex);
    auto* slot = field.find(id);
    if (!slot) return {};
    slot->size = size;
    saving = field.saving(*slot, Field::Clock::now());
  }
  Room result = Room::FIT;
  auto reserved = cache.reserve(size, saving, result);
  if (!reserved && result != Room::FIT) {
    std::lock_guard lock(field.mutex);
    if (auto* slot = field.find(id)) {
      slot->refused = field.demand;
      slot->refusal = result;
    }
  }
  return reserved;
}

template <class Policy>
bool SegmentTableCache<Policy>::BuildContext::grow(Share& share, uint64_t bytes) {
  if (bytes <= share.n) return true;
  std::lock_guard lock(cache.mutex);
  auto more = bytes - share.n;
  if (!cache.fits(more)) return false;
  auto taken = share.total->fetch_add(more, std::memory_order_relaxed) + more;
  share.n = bytes;
  cache.peak.store(std::max(cache.peak.load(std::memory_order_relaxed), taken), std::memory_order_relaxed);
  return true;
}

template <class Policy>
void SegmentTableCache<Policy>::BuildContext::shrink(Share& bytes, uint64_t retained) {
  assert(retained <= bytes.n);
  bytes.total->fetch_sub(bytes.n - retained, std::memory_order_relaxed);
  bytes.n = retained;
  std::lock_guard lock(field.mutex);
  if (auto* slot = field.find(id)) slot->size.ready = retained;
}

template <class Policy>
void SegmentTableCache<Policy>::BuildContext::needs(SegmentTableSize size) {
  std::lock_guard lock(field.mutex);
  if (auto* slot = field.find(id)) {
    slot->size = size;
    slot->refused = field.demand;
    slot->refusal = Room::TOO_LARGE;
    count(cache.refused);
  }
}

template <class Policy>
const typename Policy::Data* SegmentTableSearch<Policy>::find(
    Fields& fields, const IndexReader& reader, const Segment& segment,
    const DecodedFieldRecord& field, double walk) {
  auto& cache = *fields.cache;
  auto id = Field::idOf(segment.segmentCore());
  const typename Field::Table* table = nullptr;
  std::shared_ptr<Field> build;
  {
    std::lock_guard lock(mutex);
    auto use = std::ranges::find_if(uses, [&](const Use& use) {
      return use.of == &fields && use.field->name == (std::string_view)field.name && use.field->space == reader.path();
    });
    if (use == uses.end()) use = uses.insert(use, {&fields, fields.field(reader.path(), (std::string_view)field.name), {}});
    auto take = [&] {
      auto at = std::ranges::lower_bound(*use->tables, id, {}, &Field::Tables::value_type::first);
      if (at != use->tables->end() && at->first == id) table = at->second.get();
    };
    if (use->tables) take();
    double work = Policy::work(field);
    double avoided = Policy::avoided(walk, work);
    double demand = work > 0 ? avoided / work : 0;
    if (!table || demand > use->demand) {
      auto now = Field::Clock::now();
      std::lock_guard fieldLock(use->field->mutex);
      bool old = fields.isOld(reader);
      if (!old && demand > use->demand) use->field->demand.add(demand - use->demand, now);
      use->demand = std::max(use->demand, demand);
      if (!use->tables) {
        use->tables = use->field->allTables();
        take();
      }
      if (!table && !old) {
        auto& slot = use->field->slotFor(id, field);
        if (!slot.table) {
          auto at = std::ranges::find(use->walks, id, [](const auto& entry) { return entry.first; });
          if (at == use->walks.end()) {
            use->walks.emplace_back(id, avoided);
            slot.avoided += avoided;
          } else if (avoided > at->second) {
            slot.avoided += avoided - at->second;
            at->second = avoided;
          }
          if (use->field->ask(slot, now)) build = use->field;
        }
      }
    }
  }
  count(table ? cache.lookupsWith : cache.lookupsWithout);
  if (build) cache.enqueue(build, segment.segmentCoreShared());
  return table ? &table->data : nullptr;
}

} // namespace luxir
