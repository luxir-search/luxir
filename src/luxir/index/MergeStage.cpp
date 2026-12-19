// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "MergeStage.h"
#include "IndexSortEligibility.h"
#include "MergeReservations.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/object/ObjectStore.h"

#include <unordered_set>
#ifdef __linux__
#include <sys/vfs.h>
#include <linux/magic.h>
#endif

namespace luxir {

MergeStagePool::MergeStagePool(uint64_t limit, uint64_t cacheBytes, const std::filesystem::path& scratch)
    : limit(limit), cacheBytes(cacheBytes) {
  counts.limit_bytes = limit;
#ifdef __linux__
  struct statfs info{};
  if (limit && ::statfs(scratch.c_str(), &info) == 0 && info.f_type == TMPFS_MAGIC) {
    LOG_WARN("Merge staging scratch is on tmpfs ({}). Staged bytes can use RAM outside the index budget", scratch.string());
  }
#else
  unused(scratch);
#endif
}

api::ObjectMergeStageStats MergeStagePool::stats() const {
  std::lock_guard lock(mutex);
  return counts;
}

MergeStage::MergeStage(MergeStagePool* pool) : pool(pool) {}
MergeStage::~MergeStage() { clear(); }

void MergeStage::admit(uint64_t needed) {
  assert(enabled() && !charged);
  bytes = needed;
  std::lock_guard lock(pool->mutex);
  auto& counts = pool->counts;
  reservedAtDecision = counts.reserved_bytes;
  if (bytes > pool->limit - pool->stranded) decision = Decision::LIMIT;
  else if (bytes > pool->limit - counts.reserved_bytes) decision = Decision::BUSY;
  else {
    decision = Decision::READY;
    counts.reserved_bytes += bytes;
    counts.peak_reserved_bytes = std::max(counts.peak_reserved_bytes, counts.reserved_bytes);
    charged = true;
  }
}

void MergeStage::defer() {
  std::lock_guard lock(pool->mutex);
  ++pool->counts.busy_deferrals;
}

void MergeStage::failed() {
  if (!enabled()) return;
  std::lock_guard lock(pool->mutex);
  ++pool->counts.failures;
}

void MergeStage::handoff() {
  std::lock_guard lock(pool->mutex);
  ++pool->counts.staged;
}

void MergeStage::clear() noexcept {
  local.reset();
  if (!charged) return;
  bool removed = true;
  if (!tree.empty()) {
    std::error_code error;
    try {
      Signal::emit("mergeStageRemove", &tree);
      std::filesystem::remove_all(tree, error);
      removed = !error;
    } catch (...) {
      removed = false;
    }
    if (!removed) {
      try {
        if (error) LOG_ERROR("Could not remove merge staging directory {} (error {})", tree.native(), error.value());
        else LOG_ERROR("Could not remove merge staging directory {}", tree.native());
      } catch (...) {}
    }
    tree.clear();
  }
  std::lock_guard lock(pool->mutex);
  if (removed) pool->counts.reserved_bytes -= bytes;
  else {
    pool->stranded += bytes;
    ++pool->counts.cleanup_errors;
  }
  charged = false;
}

void MergeStage::fallback(Decision reason) {
  decision = reason;
  clear();
  std::lock_guard lock(pool->mutex);
  auto& counts = pool->counts;
  switch (reason) {
    case Decision::LIMIT: ++counts.fallback_limit; break;
    case Decision::BUSY: ++counts.fallback_busy; break;
    case Decision::SPACE: ++counts.fallback_space; break;
    case Decision::RAM: ++counts.fallback_ram; break;
    default: break;
  }
}

void MergeStage::useCache() {
  if (decision == Decision::LIMIT || decision == Decision::BUSY) fallback(decision);
}

std::string MergeStage::diagnostics() const {
  if (!pool || decision == Decision::READY) return {};
  auto detail = std::format("; s3.merge-stage-bytes={} cache.bytes={}", pool->limit, pool->cacheBytes);
  if (decision == Decision::DISABLED) return detail + " staging=disabled";
  const char* reason = "limit";
  if (decision == Decision::BUSY) reason = "busy";
  if (decision == Decision::SPACE) reason = "space";
  if (decision == Decision::RAM) reason = "ram";
  detail += std::format(" stage_input_bytes={} stage_reserved_bytes={} staging={}", bytes, reservedAtDecision, reason);
  if (freeBytes) detail += std::format(" stage_free_bytes={}", *freeBytes);
  return detail;
}

std::vector<std::shared_ptr<SegmentCore>> MergeStage::load(Directory& source, std::span<const Input> inputs,
                                                           MergeReservations& ram, std::stop_token stop) {
  assert(ready() && charged);
  std::vector<const FileDescriptor*> files;
  std::unordered_set<std::string_view> names;
  uint64_t remaining = bytes;
  for (const auto& input : inputs) {
    for (size_t i = 0; i < input.layout.files.size(); ++i) {
      uint64_t size = input.layout.files[i];
      if (!size) continue;
      auto name = Postings::getIndexFileName(Postings::segmentKey(input.id, input.epoch), (uint32_t)i);
      auto file = std::ranges::find(input.descriptors, name, &FileDescriptor::name);
      if (size > remaining || file == input.descriptors.end() || file->size != size || !names.insert(file->name).second) {
        throw SegmentCorruptError("invalid merge staging descriptor for " + name);
      }
      remaining -= size;
      files.push_back(&*file);
    }
  }
  if (remaining || files.empty()) throw SegmentCorruptError("merge staging bytes differ from admitted inputs");
  std::ranges::sort(files, [](auto* left, auto* right) {
    return left->size != right->size ? left->size > right->size : left->name < right->name;
  });

  auto context = std::make_shared<ReadContext>();
  context->stop = stop;
  auto check = [&] {
    try { context->check(); } catch (...) { rethrowStorageReadError(); }
  };
  CopyStats copy;
  auto tally = scope_guard([&] {
    std::lock_guard lock(pool->mutex);
    auto& counts = pool->counts;
    counts.ranges += copy.ranges;
    counts.read_bytes += copy.readBytes;
    counts.files += copy.files;
    counts.mismatches += copy.mismatches;
  });
  Decision outcome = Decision::READY;
  try {
    check();
    auto available = std::filesystem::space(source.privateTemps).available;
    if (available != std::numeric_limits<uintmax_t>::max()) freeBytes = available;
    if (!freeBytes || *freeBytes < bytes) outcome = Decision::SPACE;
    else {
      auto path = source.privateTemps / ("merge-" + newUuid());
      if (!std::filesystem::create_directory(path)) throw FileIOException("merge staging directory already exists");
      tree = std::move(path);
      local = std::make_unique<FSDirectory>(tree, tree, std::make_shared<FSDirectory::ParentSync>(), tree,
                                            nullptr, ReadIdentity{}, true);
      auto returnWork = scope_guard([&] { ram.returnWork(ram.workspace); });
      uint64_t grant = 0;
      for (auto* file : files) {
        check();
        Signal::emit("mergeStageCopy", this, (void*)file);
        std::shared_ptr<ReadSource> held;
        try {
          held = source.openSource(file->name, {.size = file->size});
        } catch (const ObjectStoreError& e) {
          if (e.kind() == ObjectStoreError::Kind::RETRY_EXHAUSTED)
            throw MergeInspectionFailure{MergeReadOrigin::INPUT, std::current_exception()};
          throw;
        } catch (...) { rethrowStorageReadError(); }
        if (!held) throw SegmentCorruptError("merge staging input missing: " + file->name);
        if (!grant) {
          grant = Directory::copyGrant(*held, (uint64_t)std::max<int64_t>(0, ram.available()));
          while (grant && !ram.resize(ram.workspace, (int64_t)grant))
            grant = Directory::copyGrant(*held, grant - 1);
          if (!grant) {
            outcome = Decision::RAM;
            break;
          }
        }
        try {
          local->copyFile(std::move(held), *file, file->name, context, grant, copy);
        } catch (const ReadRetryExhaustedError&) {
          throw MergeInspectionFailure{MergeReadOrigin::INPUT, std::current_exception()};
        }
      }
    }
  } catch (...) {
    if (!isFileSpaceError(std::current_exception())) throw;
    outcome = Decision::SPACE;
  }
  check();
  if (outcome != Decision::READY) {
    fallback(outcome);
    return {};
  }

  std::vector<std::shared_ptr<SegmentCore>> cores;
  cores.reserve(inputs.size());
  for (const auto& input : inputs) {
    check();
    cores.push_back(SegmentCore::create(*local, input.id, input.epoch, input.layout));
  }
  check();
  return cores;
}

} // namespace luxir
