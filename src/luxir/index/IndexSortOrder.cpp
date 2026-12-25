// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "MergeOrder.h"

#include "SortedKeyRuns.h"
#include "luxir/codec/LinearPack.h"
#include "luxir/util/heap.h"
#include "IndexSortKeys.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

using Keys = std::span<const IndexSortKey>;
using LocalTuple = std::array<IndexKeyPosition, IndexSortSpec::MAX_KEYS>;

struct Tuple {
  LocalTuple parts{};
  std::array<std::string, IndexSortSpec::MAX_KEYS> terms;
  uint64_t tie = 0;
};

int compare(const Tuple& a, const Tuple& b, Keys keys) {
  for (size_t k = 0; k < keys.size(); ++k) {
    auto x = a.parts[k], y = b.parts[k];
    if (x.group != y.group) return x.group < y.group ? -1 : 1;
    if (x.group != 1) continue;
    if (keys[k].usesOrdinals()) {
      int cmp = a.terms[k].compare(b.terms[k]);
      if (cmp) return ((cmp < 0) != (keys[k].order == IndexSortKey::Order::DESC)) ? -1 : 1;
    } else if (x.value != y.value) return x.value < y.value ? -1 : 1;
  }
  return a.tie == b.tie ? 0 : a.tie < b.tie ? -1 : 1;
}

struct Component {
  IndexSortKeyCursor cursor;
  std::optional<TermsEnum> dictionary;

  TermsEnum::OrdinalCursor block;
  uint32_t headOrd = 0;  // Bytes owned by the live head.

  Component(PostingsReader& reader, const IndexSortKey& key) : cursor(reader, key) {}
};

struct SourceStream {
  MergeOrder& order;
  const MergeOrder::Source& source;
  PostingsReader& reader;
  Keys keys;
  uint32_t ordinal;
  MemPool& pool;
  std::vector<std::unique_ptr<Component>> components;
  MergeReservations& ram;
  bool projectionCharged = false;
  std::optional<SortedKeyRuns> sorted;
  std::optional<Tuple> first, last;
  Tuple head;
  std::optional<Tuple> low, high;
  int32_t emitted = 0, local = -1;

  SourceStream(MergeOrder& order, uint32_t ordinal, const MergeInput& input, Keys keys, MemPool& pool, MergeReservations& ram)
      : order(order), source(order.source(ordinal)), reader(input.core->rootReader()), keys(keys), ordinal(ordinal), pool(pool), ram(ram) {
    // Conservative bounds on the leading selected value. A missing physical
    // row widens the interval even when that row may since have been deleted.
    const auto& key = keys.front();
    const auto* field = reader.fieldInfo(key.field);
    if (!(input.eligibility.populated & 1)) {
      low.emplace().parts[0] = IndexKeyPosition::of({}, key.missingFirst);
      high = low;
      return;
    }
    if (key.order == IndexSortKey::Order::HILBERT) return;
    bool desc = key.order == IndexSortKey::Order::DESC;
    if (auto* bounds = field->scalarBounds()) {
      uint64_t a = (uint64_t)bounds->min ^ (1ULL << 63), b = (uint64_t)bounds->max ^ (1ULL << 63);
      low.emplace().parts[0] = {1, desc ? ~b : a};
      high.emplace().parts[0] = {1, desc ? ~a : b};
    } else if (auto* bounds = field->dictionaryBounds()) {
      auto& lower = desc ? high : low;
      lower.emplace().parts[0] = {1, 0};
      lower->terms[0] = (std::string_view)bounds->lower;
      if (bounds->upperMode != field_parts::DictionaryBounds::Upper::UNBOUNDED) {
        auto& upper = desc ? low : high;
        upper.emplace().parts[0] = {1, 0};
        upper->terms[0] = (std::string_view)bounds->upper;
      }
    }
    if (field->docsWithField < source.maxDoc)
      (key.missingFirst ? low : high).emplace().parts[0] = IndexKeyPosition::of({}, key.missingFirst);
  }

  void reserveProjection() {
    if (projectionCharged) return;
    size_t bytes = keys.size() * (sizeof(Component) + sizeof(std::unique_ptr<Component>));
    for (const auto& key : keys) {
      // Live head, two exact endpoints, two bounds and the dictionary decoder.
      if (key.usesOrdinals()) bytes += 6 * (2 * PackedTerm::MAX_BYTES + 16);
    }
    ram.require(ram.workspace, ram.workspace.size() + bytes);
    projectionCharged = true;
    order.observeReservation();
  }

  void bind() {
    if (!components.empty()) return;
    reserveProjection();
    components.reserve(keys.size());
    for (const auto& key : keys) components.push_back(std::make_unique<Component>(reader, key));
  }

  void project(int32_t doc, bool point, std::span<IndexKeyPosition> out) {
    bind();
    for (size_t k = 0; k < keys.size(); ++k) {
      auto& cursor = components[k]->cursor;
      out[k] = IndexKeyPosition::of(point ? cursor.pointKey(doc) : cursor.key(doc), keys[k].missingFirst);
    }
  }

  bool inverted(const IndexSortPtr& achieved) {
    if (source.numLive == 1 || (achieved && achieved->startsWith(keys))) return false;
    LocalTuple previous{}, current{};
    int32_t doc = -1;
    bool inversion = false;
    for (int i = 0; i < source.numLive; ++i) {
      doc = source.nextLocal(doc);
      project(doc, false, current);
      if (i && current < previous) { inversion = true; break; }
      previous = current;
    }
    for (auto& component : components) component->cursor.rewind();
    return inversion;
  }

  void resolveBytes(Tuple& out, bool point) {
    for (size_t k = 0; k < keys.size(); ++k) {
      if (!keys[k].usesOrdinals() || out.parts[k].group != 1) continue;
      auto& component = *components[k];
      if (!component.dictionary)
        component.dictionary.emplace(pool, reader, *reader.fieldInfo(keys[k].field), TermsEnum::Exact{});
      auto& dict = *component.dictionary;
      auto value = out.parts[k].value;
      uint64_t ord = keys[k].order == IndexSortKey::Order::DESC ? ~value : value;
      if (!point && component.headOrd == ord) continue;
      dict.seekOrd((int64_t)ord - 1, component.block);
      if (!point) component.headOrd = (uint32_t)ord;
      out.terms[k] = (std::string_view)dict.term();
    }
  }

  const Tuple& endpoint(bool upper) {
    auto& cached = upper ? last : first;
    if (!cached) {
      auto& out = cached.emplace();
      int32_t doc = upper ? source.maxDoc - 1 : 0;
      if (sorted) {
        const char* row = sorted->endpoint(upper);
        doc = SortedKeyRuns::local(row);
        for (size_t k = 0; k < keys.size(); ++k) out.parts[k] = sorted->key(row, k);
      } else {
        if (source.live && upper) {
          int32_t word = doc >> 6;
          while (!source.live->words[word]) --word;
          doc = word * 64 + 63 - std::countl_zero(source.live->words[word]);
        } else if (source.live) doc = source.nextLocal(-1);
        project(doc, true, out.parts);
      }
      resolveBytes(out, true);
      out.tie = MergeOrder::pack(ordinal, doc);
    }
    return *cached;
  }

  bool advance() {
    if (emitted == source.numLive) return false;
    if (sorted) sorted->next(local, std::span(head.parts).first(keys.size()));
    else {
      local = source.nextLocal(local);
      project(local, false, head.parts);
    }
    resolveBytes(head, false);
    head.tie = MergeOrder::pack(ordinal, local);
    ++emitted;
    return true;
  }
};

bool before(SourceStream& a, bool lastA, SourceStream& b, bool lastB) {
  Keys leading = a.keys.first(1);
  if (a.high && b.low && compare(*a.high, *b.low, leading) < 0) return true;
  if (b.high && a.low && compare(*b.high, *a.low, leading) < 0) return false;
  return compare(a.endpoint(lastA), b.endpoint(lastB), a.keys) < 0;
}

// Header intervals may include deleted or rounded endpoints. Only a strict
// gap splits the reservation; exact endpoints can split a group again later.
size_t reserveOverlapHeads(std::span<SourceStream*> starts, Keys leading) {
  std::ranges::sort(starts, [&](const auto* a, const auto* b) {
    if (!a->low || !b->low) return !a->low && b->low.has_value();
    return compare(*a->low, *b->low, leading) < 0;
  });
  size_t bytes = 0;
  for (size_t begin = 0; begin < starts.size();) {
    auto* right = starts[begin];
    size_t end = begin + 1;
    while (end < starts.size()) {
      auto* run = starts[end];
      if (right->high && run->low && compare(*right->high, *run->low, leading) < 0) break;
      if (right->high && (!run->high || compare(*right->high, *run->high, leading) < 0)) right = run;
      ++end;
    }
    auto group = starts.subspan(begin, end - begin);
    if (group.size() > 1) {
      size_t rows = 0;
      for (auto* run : group) {
        run->reserveProjection();
        rows += run->source.numLive;
      }
      bytes += LinearPack::packedByteSize(rows, (uint8_t)std::bit_width(group.size() - 1))
          + group.size() * (LinearPack::TAIL_PAD + 1);
    }
    begin = end;
  }
  return bytes;
}

struct RunPlan {
  int32_t rows;
  int64_t bytes;
  size_t readBuffer = 0, writeBuffer = 0;
};

std::optional<RunPlan> planRuns(std::span<SourceStream*> inputs, size_t width, int64_t available, bool canSpill) {
  int64_t total = 0, largest = 0;
  for (auto* run : inputs) {
    total += run->source.numLive;
    largest = std::max(largest, (int64_t)run->source.numLive);
  }
  int64_t entry = (int64_t)(width + sizeof(int32_t));
  if (entry * total <= available) return RunPlan{(int32_t)largest, entry * total};
  if (canSpill && available > 0) {
    size_t write = (size_t)std::min<int64_t>(65536, available / 8);
    // Start with the largest affordable chunk; smaller chunks trade sort
    // workspace for more range heads. The directory lives across both phases.
    for (int64_t rows = std::min(largest, (available - (int64_t)write) / entry); rows > 0;) {
      int64_t count = 0;
      for (auto* run : inputs) count += 1 + (run->source.numLive - 1) / rows;
      int64_t directory = count * (int64_t)SortedKeyRuns::rangeBytes();
      int64_t build = rows * entry + (int64_t)write;
      if (build + directory > available) {
        // Fewer rows can only increase the directory. Skip impossible sizes.
        rows = (available - (int64_t)write - directory) / entry;
        continue;
      }
      int64_t read = std::min<int64_t>(65536, (available - directory) / count);
      read = std::min(read, rows * (int64_t)width);
      read -= read % (int64_t)width;
      if (read < (int64_t)width) break;
      return RunPlan{(int32_t)rows, directory + std::max(build, count * read), (size_t)read, write};
    }
  }
  return {};
}

} // namespace

void MergeOrder::sort(std::span<const MergeInput> inputs, std::span<const IndexSortKey> keys,
                      const std::filesystem::path& privateTemps) {
  auto releaseWork = scope_guard([&] { ram.resize(ram.workspace, 0); });
  std::optional<ScratchBytes> spill;
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  MemPool pool;
  std::deque<SourceStream> runs;
  std::vector<SourceStream*> starts, inverted;
  for (uint32_t i = 0; i < inputs.size(); ++i) {
    if (!sources[i].numLive) continue;
    auto& run = runs.emplace_back(*this, i, inputs[i], keys, pool, ram);
    if (run.inverted(inputs[i].achieved)) {
      beginPermutation(i);
      run.sorted.emplace(keys);
      inverted.push_back(&run);
    }
    starts.push_back(&run);
  }
  if (!inverted.empty()) {
    auto tapeBound = reserveOverlapHeads(starts, keys.first(1));
    ram.require(ram.tape, tapeBound);
    int64_t fixed = (int64_t)starts.size() * (sizeof(SourceStream) + 6 * sizeof(SourceStream*));
    auto available = ram.available();
    auto width = SortedKeyRuns::recordBytes(keys.size());
    auto planFor = [&](int64_t bytes) { return planRuns(inverted, width, bytes - fixed, !privateTemps.empty()); };
    auto choice = planFor(available);
    if (!choice) {
      // Only a refusal pays for finding the least feasible reservation.
      // One resident run per source always fits at the upper bound.
      int64_t high = fixed;
      for (auto* run : inverted) high += (int64_t)run->source.numLive * (width + sizeof(int32_t));
      int64_t low = std::max<int64_t>(0, available);
      while (low < high) {
        int64_t mid = low + (high - low) / 2;
        if (planFor(mid)) high = mid;
        else low = mid + 1;
      }
      ram.refused(ram.held() + high, "index_sort_order_budget", privateTemps.empty()
          ? "index sort on RAM-only storage" : "index sort runs");
    }
    auto plan = *choice;
    ram.require(ram.workspace, ram.workspace.size() + fixed + plan.bytes);
    observeReservation();
    if (plan.readBuffer) spill.emplace(privateTemps, 0, plan.writeBuffer);
    size_t chunks = 0;
    for (auto* run : inverted) {
      int32_t doc = -1;
      run->sorted->build(run->source.numLive, plan.rows, spill ? &*spill : nullptr, [&](LocalTuple& tuple) {
        doc = run->source.nextLocal(doc);
        run->project(doc, false, tuple);
        return doc;
      });
      chunks += run->sorted->chunks();
    }
    if (spill) spill->finish();
    RunStats stats{plan.rows, chunks, spill ? spill->size() : 0, fixed + plan.bytes};
    Signal::emit("mergeKeyRunsReady", this, &stats);
    for (auto* run : inverted) run->sorted->openRanges(plan.readBuffer);
  }
  std::ranges::sort(starts, [](SourceStream* a, SourceStream* b) { return before(*a, false, *b, false); });
  beginPlacement();
  for (size_t begin = 0; begin < starts.size();) {
    SourceStream* right = starts[begin];
    size_t end = begin + 1;
    while (end < starts.size() && !before(*right, true, *starts[end], false)) {
      if (before(*right, true, *starts[end], true)) right = starts[end];
      ++end;
    }
    std::vector<uint32_t> members;
    std::vector<SourceStream*> active;
    for (size_t i = begin; i < end; ++i) {
      SourceStream* run = starts[i];
      members.push_back(run->ordinal);
      if (end - begin > 1) {
        run->advance();
        active.push_back(run);
      }
    }
    if (members.size() == 1) {
      auto& run = *starts[begin];
      if (!run.sorted) appendExtent(run.ordinal);
      else appendGroup(members, [&] {
        run.sorted->next(run.local, {});
        return pack(run.ordinal, run.local);
      });
    } else {
      auto later = [](const SourceStream& a, const SourceStream& b) { return compare(a.head, b.head, a.keys) > 0; };
      IndirectPQ<SourceStream, decltype(later)> heads(active);
      appendGroup(members, [&] {
        auto& run = heads.top();
        auto row = run.head.tie;
        if (run.advance()) heads.updateTop();
        else heads.removeTop();
        return row;
      });
    }
    begin = end;
  }
  std::vector<uint32_t>().swap(memberSlots);
  ram.resize(ram.tape, (int64_t)tapeBytes);
  for (auto& run : runs) {
    headAdvances += run.emitted;
    for (auto& component : run.components) forwardOrdSteps += component->cursor.ordinalAdvances();
  }
}

} // namespace luxir
