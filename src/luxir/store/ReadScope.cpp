// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadScopeAccess.h"
#include "ReadScopeBinding.h"
#include "RequestControl.h"
#include "CacheRound.h"
#include "InputFile.h"
#include "ReadAdvice.h"
#include "StorageReadError.h"
#include "cache/CachedInputFile.h"
#include "cache/PinPath.h"
#include "luxir/util/Signal.h"
#include <algorithm>
#include <functional>
#include <string_view>
#include <oneapi/tbb/task_group.h>

namespace luxir {

void pollReadRequest() {
  auto* control = currentReadFrame.caller;
  if (control) control->check();
  if (oneapi::tbb::is_current_task_group_canceling()) {
    if (control) control->taskCancelled();
    throw RequestInterrupted(RequestControl::StopReason::SCHEDULER_CANCELLED);
  }
}

ReadScopeAccess::Entry& ReadScopeAccess::create(ReadScope& scope, const std::shared_ptr<cache::CacheCore>& core) {
  using Impl = cache::ScopeOwner;
  auto creating = [] { return reinterpret_cast<Impl*>(1); };
  auto waiting = [] { return reinterpret_cast<Impl*>(2); };
  auto publish = [&](Impl* result) {
    if (scope.impl.exchange(result, std::memory_order_release) == waiting()) scope.impl.notify_all();
  };
  for (;;) {
    auto result = scope.impl.load(std::memory_order_acquire);
    if (result == creating()) {
      if (!scope.impl.compare_exchange_weak(result, waiting(), std::memory_order_acquire)) continue;
      result = waiting();
    }
    if (result == waiting()) {
      scope.impl.wait(result, std::memory_order_acquire);
    } else if (result) return *result;
    else if (scope.impl.compare_exchange_weak(result, creating(), std::memory_order_acquire)) {
      try {
        result = scope.ownerStorage ? core->admitInto(core, scope.scopeRole, scope.account, *scope.ownerStorage)
                                    : core->admit(core, scope.scopeRole, scope.account);
        publish(result);
        return *result;
      } catch (...) {
        publish(nullptr);
        throw;
      }
    }
  }
}

ReadScope::ReadScope(Role role, std::shared_ptr<PinAccount> account, ReadContextPtr context, AdviceBudget* adviceBudget,
                     ReadOwnerStorage* ownerStorage, ReadCounts* counts)
    : scopeRole(role), account(std::move(account)), readContext(std::move(context)), adviceBudget(adviceBudget),
      ownerStorage(ownerStorage), counts(counts) {}
ReadScope::ReadScope(Stage, const ReadScope& request)
    : ReadScope(request.scopeRole, request.account, request.readContext, request.adviceBudget, nullptr,
                request.counts) {
  auto* held = request.impl.load(std::memory_order_acquire);
  if ((uintptr_t)held > 2 && held->headroom()) lent = held;
}
ReadScope::~ReadScope() noexcept {
  auto* owned = impl.load(std::memory_order_relaxed);
  if (ownerStorage && (void*)owned == ownerStorage->bytes) owned->~ScopeOwner();
  else delete owned;
}

bool ReadScope::takeAdvice(uint64_t bytes) const noexcept {
  auto* budget = adviceBudget;
  // An operation opened under a request charges that request's budget.
  if (!budget) {
    if (auto* ambient = currentReadScope()) budget = ambient->adviceBudget;
  }
  return !budget || budget->take(bytes);
}

const char* ReadScope::protection() const {
  auto* state = impl.load(std::memory_order_acquire);
  // Request profiles are read after joined work, not during first-entry publication.
  assert((uintptr_t)state != 1 && (uintptr_t)state != 2);
  if (!lent) return state ? state->protection() : "none";
  return !state || std::string_view(state->protection()) == "headroom" ? "headroom" : "mixed";
}

// Reports a typed probe after either pin path returns.
static void observeProbe(const ReadRange& range, bool hit) {
  if (Signal::observed()) [[unlikely]] Signal::emit("typedReadProbe", const_cast<ReadRange*>(&range), &hit);
}

std::optional<ReadView> ReadScope::tryPin(ReadRange range) {
  auto extent = range.extent();
  if (!extent.length()) return ReadView();
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try {
    auto view = ReadScopeAccess::tryPin(*this, file, extent, range.kind());
    observeProbe(range, view.has_value());
    return view;
  } catch (...) { rethrowStorageReadError(); }
}

std::optional<ReadView> ReadScopeAccess::tryPin(const ReadRange& range, ScopedPin* loan) {
  if (loan) loan->reset();
  auto extent = range.extent();
  if (!extent.length()) return ReadView();
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try {
    check(file, extent, range.kind());
    auto view = loan ? loan->tryChecked(*this, file, extent, range.kind())
                     : tryChecked(owner(file), file, extent, range.kind());
    observeProbe(range, view.has_value());
    return view;
  } catch (...) { rethrowStorageReadError(); }
}

std::optional<ReadView> ReadScopeAccess::tryHeld(const ReadRange& range) try {
  const auto& extent = range.extent();
  if (!extent.length()) return ReadView();
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  auto* entry = enrolledOwner(file);
  auto* image = file.pinImage;
  if (!entry || !image) return {};
  auto* nodes = entry->pinNodes();
  if (!nodes) return {};
  if (image->nodes != nodes || image->size != extent.fileSize()) {
    throw std::invalid_argument("cache: extent names another file");
  }
  std::optional<ReadView> view;
  if (entry->headroom()) {
    view = cache::tryPinHeadroom(nodes, *image, extent);
  } else if (entry->pin) {
    auto [first, last] = image->protectedChunks(extent.offset(), extent.end());
    if (entry->pin->holds(*image, first, last)) {
      view.emplace(image->base + extent.offset(), (size_t)extent.length());
    }
  }
  if (view) check(file, extent, range.kind());
  return view;
} catch (...) { rethrowStorageReadError(); }

void ReadScopeAccess::ItemRead::open(ReadScopeAccess& pins, InputFile& input, uint32_t slots) {
  open(pins, input, slots, false);
}

namespace {
bool fitsItemRange(const cache::PinFile& image, uint64_t offset, uint64_t end, uint64_t chunkLimit) noexcept {
  if (offset == end) return true;
  auto [first, last] = image.protectedChunks(offset, end);
  return last - first < chunkLimit && image.fitsResidentSlot(first, last);
}
}

uint64_t ReadAdvice::chunkBytes(const InputFile& file) noexcept {
  if (auto* image = file.pinImage) return image->chunkBytes();
  return file.imageCore ? file.imageCore->chunkBytes(*file.imageState) : 0;
}

bool ReadAdvice::resident(ReadRange range) noexcept {
  const auto& extent = range.extent();
  if (range.file().directImage || !extent.length()) return true;
  auto* image = range.file().pinImage;
  if (!image) return false;
  auto [first, last] = image->protectedChunks(extent.offset(), extent.end());
  return image->rangeResident(first, last);
}

std::optional<ReadScopeAccess::ProtectedRange> ReadScopeAccess::protectedRange(const ReadRange& range) noexcept {
  const auto& extent = range.extent();
  if (range.file().directImage || !extent.length()) return ProtectedRange{};
  auto* image = range.file().pinImage;
  if (!image) return {};
  auto [first, last] = image->protectedChunks(extent.offset(), extent.end());
  auto begin = (uint64_t)first * image->chunkBytes();
  return ProtectedRange{image, begin, begin + image->chargeFor(first, last + 1), (uint64_t)last - first + 1};
}

bool ReadScopeAccess::PinAdmission::add(const ReadRange& range) {
  auto extent = protectedRange(range);
  if (!extent || !extent->file) return true;
  Run added{extent->first, extent->past};
  uint64_t charge = added.past - added.first;
  if (recent == files.size() || files[recent].file != extent->file) {
    recent = (size_t)(std::ranges::lower_bound(files, extent->file, std::less<const void*>(), &FileRuns::file) - files.begin());
    if (recent == files.size() || files[recent].file != extent->file) {
      if (charge > remaining) return false;
      files.insert(files.begin() + (ptrdiff_t)recent, {extent->file, {{added}, files.get_allocator()}});
      remaining -= charge;
      return true;
    }
  }
  auto& runs = files[recent].runs;
  // The runs [from, to) overlap or touch the range and become one run with it.
  auto from = runs.end();
  if (runs.back().past >= added.first) {
    from = runs.back().first <= added.first ? runs.end() - 1
        : std::ranges::partition_point(runs, [&](const Run& run) { return run.past < added.first; });
  }
  auto to = from;
  for (; to != runs.end() && to->first <= extent->past; ++to) {
    charge -= std::min(extent->past, to->past) - std::max(extent->first, to->first);
    added.first = std::min(added.first, to->first);
    added.past = std::max(added.past, to->past);
  }
  if (charge > remaining) return false;
  if (from == to) runs.insert(from, added);
  else {
    *from = added;
    runs.erase(from + 1, to);
  }
  remaining -= charge;
  return true;
}

bool ReadScopeAccess::fitsOneChunk(const ReadRange& range) noexcept {
  auto* image = range.file().pinImage;
  const auto& extent = range.extent();
  return image && fitsItemRange(*image, extent.offset(), extent.end(), 1);
}

bool ReadScopeAccess::ItemRead::fitsSlot(const ReadRange& range) noexcept {
  auto* image = range.file().pinImage;
  auto extent = range.extent();
  return image && fitsItemRange(*image, extent.offset(), extent.end(), UINT64_MAX);
}

bool ReadScopeAccess::ItemRead::fitsAdjacent(const ReadRange& first, const ReadRange& second, uint32_t chunkLimit) noexcept {
  auto* image = first.file().pinImage;
  const auto& a = first.extent();
  const auto& b = second.extent();
  if (!image || &first.file() != &second.file() || a.end() != b.offset()) return false;
  return fitsItemRange(*image, a.offset(), b.end(), chunkLimit);
}

void ReadScopeAccess::ItemRead::open(
    ReadScopeAccess& pins, InputFile& input, uint32_t slots, bool fittingAdjacent) try {
  assert(!file && (slots == 1 || slots == 2));
  auto* image = input.pinImage;
  if (!pins.allowsResidentRead() || !image) return;
  auto& entry = pins.owner(input);
  auto* nodes = entry.pinNodes();
  if (!nodes) return;
  if (image->nodes != nodes) throw std::invalid_argument("cache: file belongs to another cache");
  if (image->size != input.imageBytes) throw std::invalid_argument("cache: the extent names another file size");
  if (entry.headroom()) headroom = image;
  // Exact reads use ordinary pins on oversized chunks. A fitted union may use just the tail.
  else {
    if ((!fittingAdjacent && image->chunkBytes() > cache::kResidentReadBytes) || !entry.pin) return;
    if (!records.tryCheckout(*entry.ledger, *input.imageState, slots)) return;
  }
  file = &input;
  checksParts = dynamic_cast<CachedInputFile*>(&input) == nullptr;
} catch (...) { rethrowStorageReadError(); }

std::expected<ReadScopeAccess::ItemRead::AdjacentViews, ReadScopeAccess::ItemRead::AdjacentDecline>
ReadScopeAccess::ItemRead::openAndBindAdjacent(
    ReadScopeAccess& pins, const ReadRange& first, const ReadRange& second, uint32_t chunkLimit) try {
  assert(!file);
  if (!fitsAdjacent(first, second, chunkLimit)) return std::unexpected(AdjacentDecline::SKIPPED);
  open(pins, first.file(), 1, true);
  if (!file) return std::unexpected(AdjacentDecline::SKIPPED);
  const auto& a = first.extent();
  const auto& b = second.extent();
  if (b.end() == a.offset()) return AdjacentViews();
  ReadScopeAccess::checkPart(*file, a, first.kind());
  ReadScopeAccess::checkPart(*file, b, second.kind());
  const char* data = headroom ? cache::residentAddress(*headroom, a.offset(), b.end())
                              : records.tryBindScratch(a.offset(), b.end() - a.offset());
  if (!data) return std::unexpected(AdjacentDecline::CHECKED_MISS);
  return std::array{ReadView(data, (size_t)a.length()), ReadView(data + a.length(), (size_t)b.length())};
} catch (...) {
  if (records) records.resetScratch();
  rethrowStorageReadError();
}

template<bool Promote>
const char* ReadScopeAccess::ItemRead::bindRecorded(const ReadPart& part, uint64_t start, uint64_t bytes) try {
  uint64_t offset = checkedOffset(part, start, bytes);
  if constexpr (Promote) return records.tryBindCurrent(offset, bytes);
  return records.tryBindScratch(offset, bytes);
} catch (...) {
  records.resetScratch();
  rethrowStorageReadError();
}

template const char* ReadScopeAccess::ItemRead::bindRecorded<false>(const ReadPart&, uint64_t, uint64_t);
template const char* ReadScopeAccess::ItemRead::bindRecorded<true>(const ReadPart&, uint64_t, uint64_t);

std::optional<ReadView> ScopedReadPin::tryRecorded(
    ReadScopeAccess& pins, cache::ScopeOwner& entry, InputFile& file, ReadExtent extent, PartKind kind) try {
  owner = &entry;
  if (auto* image = file.pinImage; entry.pin && image) {
    if (image->nodes != entry.pin->nodes || image->size != extent.fileSize()) {
      throw std::invalid_argument("cache: extent names another file");
    }
    auto view = borrowed.tryBind(*entry.pin, *image, extent, pins.allowsResidentRead());
    if (view) return *view;
    if (view.error() == cache::ResidentBorrow::Decline::MISS) return {};
  }
  child = entry.core->createLedger(pins.scope.scopeRole, pins.scope.account, entry.ledger);
  auto view = entry.core->tryPin(*child, *file.imageState, extent, kind);
  if (!view) reset();
  return view;
} catch (...) {
  reset();
  rethrowStorageReadError();
}

const char* ReadScopeAccess::ItemRead::bindScoped(ReadScopeAccess& pins, ScopedPin& fallback,
                                                 const ReadPart& part, uint64_t start, uint64_t bytes) {
  auto range = part.subrange(start, bytes);
  if (headroom || (records && fitsSlot(range))) return nullptr;
  auto view = fallback.tryPin(pins, range);
  if (!view) return nullptr;
  if (view->size() != bytes || !view->data()) throw std::out_of_range("item view does not match its extent");
  return view->data();
}

void ReadScopeAccess::check(InputFile& file, uint64_t offset, uint64_t bytes, PartKind kind) {
  check(file, extent(file, offset, bytes), kind);
}

ReadView ReadScope::pin(ReadRange range) {
  auto extent = range.extent();
  if (!extent.length()) return {};
  auto& file = range.file();
  if (file.directImage) return file.directView(extent.offset(), extent.length());
  try { return ReadScopeAccess::pin(*this, file, extent, range.kind()); }
  catch (...) { rethrowStorageReadError(); }
}

ReadView ReadScopeAccess::fill(ReadScope& scope, Entry& owner, InputFile& file, ReadExtent extent, PartKind kind) {
  auto* caller = currentReadFrame.caller;
  if (caller) caller->check();
  cache::Round round(owner.core, owner.getLedger(scope.scopeRole, scope.account), scope.scopeRole, scope.account, caller,
                     scope.readContext);
  auto slot = round.require({file.imageState, extent, kind});
  if (scope.counts) scope.counts->count(1, extent.length());
  round.submit();
  round.wait();
  if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
  auto view = round.view(slot);
  round.adopt();
  return view;
}

} // namespace luxir
