// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/reader/OrdinalReadObserver.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/util/Signal.h"

#include <array>
#include <map>
#include <mutex>
#include <ranges>

namespace luxir::test {

class LogicalTrace {
  struct Ask {
    std::string file;
    ReadExtent extent;
    PartKind kind;
    const InputFile* input;
  };
  std::mutex mutex;
  std::vector<Ask> asks;
  std::vector<Ask> guards; // Successful typed inline reads.
  std::vector<std::vector<Ask>> covers; // The two views of each speculative cover.
  std::map<const InputFile*, std::string> files; // Traced file names, even before a typed attempt.
  std::vector<Ask> unmatched; // Successful events with no corresponding typed check.
  bool keepAttempts; // The ordinal report needs failed probes as well as successful attempts.

public:
  explicit LogicalTrace(bool keepAttempts = false) : keepAttempts(keepAttempts) {
    if (keepAttempts) return;
    Signal::listen("ordinalCoverMiss", [this](void* input, void* parts, void*) -> void* {
      std::lock_guard lock(mutex);
      for (const auto& [slice, kind] : *(const std::span<const SegmentCore::TypedSlice>*)parts) {
        auto recent = asks | std::views::reverse;
        auto found = std::ranges::find_if(recent, [&](const Ask& ask) {
          return ask.input == input && ask.kind == kind && ask.extent.offset() == slice.location.offset()
              && ask.extent.length() == slice.bytes;
        });
        if (found != recent.end()) asks.erase(std::next(found).base());
      }
      return nullptr;
    });
  }
  ~LogicalTrace() { if (!keepAttempts) Signal::unlisten("ordinalCoverMiss"); }

  void record(const InputFile& input, std::string_view file, ReadExtent extent, PartKind kind) {
    std::lock_guard lock(mutex);
    asks.push_back({std::string(file), extent, kind, &input});
  }
  void track(const InputFile& input, std::string_view name) {
    if (!keepAttempts) return;
    std::lock_guard lock(mutex);
    files.insert_or_assign(&input, name);
  }
  void recordGuards(std::span<const ReadRange> ranges, bool cover = false) {
    std::lock_guard lock(mutex);
    std::vector<Ask> pair;
    for (const auto& range : ranges) {
      const auto& extent = range.extent();
      auto file = files.find(&range.file());
      if (file == files.end() || !isOrdinalRead(range.kind())) continue;
      Ask view{file->second, extent, range.kind(), &range.file()};
      if (extent.length()) {
        auto recent = asks | std::views::reverse;
        auto found = std::ranges::find_if(recent, [&](const Ask& ask) {
          return ask.input == view.input && ask.kind == view.kind &&
              ask.extent.offset() == extent.offset() && ask.extent.length() == extent.length();
        });
        if (found == recent.end()) unmatched.push_back(view);
      } else if (!cover) continue;
      if (cover) pair.push_back(std::move(view));
      else guards.push_back(std::move(view));
    }
    if (cover && !pair.empty()) covers.push_back(std::move(pair));
  }
  void clear() { asks.clear(); guards.clear(); covers.clear(); unmatched.clear(); }
  auto entries() const { return std::span(asks); }
  auto guardedEntries() const { return std::span(guards); }
  auto coverEntries() const { return std::span(covers); }
  auto unmatchedEntries() const { return std::span(unmatched); }
};

class TracedCacheDirectory final : public DelegatingDirectory {
  std::shared_ptr<LogicalTrace> trace;
  std::shared_ptr<cache::CacheCore> core;
  std::shared_ptr<AllocationAccount> account;
  std::string prefix; // Qualified directory name for stores with nested keys.

  class File final : public InputFile {
    std::shared_ptr<InputFile> file;
    std::shared_ptr<LogicalTrace> trace;
    std::string name;

    void checkRead(ReadExtent extent, PartKind kind) const override {
      if (trace) trace->record(*this, name, extent, kind);
    }

  public:
    File(std::shared_ptr<InputFile> file, std::shared_ptr<LogicalTrace> trace, std::string_view name)
        : file(std::move(file)), trace(std::move(trace)), name(name) {
      copyImage(*this->file);
      if (this->trace) this->trace->track(*this, name);
    }
    File(const std::shared_ptr<cache::CacheCore>& core, std::shared_ptr<ReadSource> source,
         const std::shared_ptr<AllocationAccount>& account, std::shared_ptr<LogicalTrace> trace,
         std::string_view name)
        : InputFile(core, std::move(source), account), trace(std::move(trace)), name(name) {
      if (this->trace) this->trace->track(*this, name);
    }
  };

public:
  TracedCacheDirectory(std::shared_ptr<Directory> inner, std::shared_ptr<LogicalTrace> trace,
                       std::string prefix = {})
      : DelegatingDirectory(std::move(inner)), trace(std::move(trace)), prefix(std::move(prefix)) {}
  TracedCacheDirectory(std::shared_ptr<Directory> inner, std::shared_ptr<LogicalTrace> trace,
                       std::shared_ptr<cache::CacheCore> core, std::shared_ptr<StorageMemory> memory)
      : DelegatingDirectory(std::move(inner)), trace(std::move(trace)), core(std::move(core)),
        account(std::make_shared<StorageAllocationAccount>(std::move(memory))) {}

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    if (core) {
      auto source = delegate->openSource(name, options);
      return source ? std::make_shared<File>(core, std::move(source), account, trace, name) : nullptr;
    }
    auto file = delegate->openFile(name, options);
    if (!file) return nullptr;
    std::string qualified;
    if (!prefix.empty()) {
      qualified = prefix + std::string(name);
      name = qualified;
    }
    return std::make_shared<File>(std::move(file), trace, name);
  }
  Capabilities capabilities() const override {
    return core ? (delegate->capabilities() & ~MEMORY_MAPPED) | CACHED : delegate->capabilities();
  }
};

inline constexpr std::array logicalKindNames = {
    "HEADER", "CATALOG", "CONTROL", "TERM_BLOCKS", "TERM_OFFSETS", "TERM_TRIE", "DOCS",
    "POSITIONS", "NORMS", "DOCS_BITMAP", "COLUMN", "COLUMN_INDEX", "POINTS", "POINTS_INDEX",
    "STORED", "STORED_INDEX", "VECTORS", "VECTOR_LISTS", "ID_FILTER", "VERSIONS", "LIVE_DOCS", "TERM_GUIDE", "OVERLAY"};
static_assert(logicalKindNames.size() == (size_t)PartKind::OVERLAY + 1);

} // namespace luxir::test
