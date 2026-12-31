// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "OverlayKinds.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>

#include "ReaderErrors.h"
#include "TestOverlayAuxReader.h"
#include "VectorAuxReader.h"

namespace luxir {

namespace {

// The overlay's one file; any other count is `segment`'s corruption.
std::shared_ptr<InputFile> onlyFile(std::span<const std::shared_ptr<InputFile>> files,
                                    const luxir::api::AuxIndexInfo& entry, std::string_view segment) {
  if (files.size() != 1) {
    corruptSegment(segment, std::format("overlay '{}': expected 1 file, got {}", entry.name, files.size()));
  }
  return files.front();
}

template <class Reader>
std::shared_ptr<AuxReader> openSingleFileOverlay(const OverlayKind&, std::span<const std::shared_ptr<InputFile>> files,
                                                 const luxir::api::AuxIndexInfo& entry, std::string_view segment,
                                                 ReadRound&) {
  return Reader::open(onlyFile(files, entry, segment), entry, segment);
}

template <class Reader>
std::shared_ptr<AuxReader> openFromDirectory(Directory& dir, const luxir::api::AuxIndexInfo& entry,
                                             bool missingFileOK, OpenOptions options) {
  return Reader::open(dir, entry, missingFileOK, options);
}

template <class Reader>
constexpr OverlayKind singleFileKind(std::string_view kind, OverlayPolicy policy) {
  return {kind, policy, &openSingleFileOverlay<Reader>, &openFromDirectory<Reader>, nullptr, Reader::NAME_SPACE};
}

constexpr OverlayKind BUILTIN_KINDS[] = {
  singleFileKind<VectorAuxReader>(VectorAuxReader::KIND, OverlayPolicy::REQUIRED),
  singleFileKind<TestOverlayAuxReader>(TestOverlayAuxReader::KIND, OverlayPolicy::REQUIRED),
  singleFileKind<TestOverlayAuxReader>(TestOverlayAuxReader::ADVISORY_KIND, OverlayPolicy::ADVISORY),
};

// Registered rows: an append-only list, so a lookup walks it without a lock
// while a registration appends (both happen at startup only in practice).
struct RegisteredRow {
  OverlayKind row;
  std::atomic<RegisteredRow*> next = nullptr;
};

std::atomic<RegisteredRow*> registeredHead = nullptr;

const OverlayKind* findBuiltin(std::string_view kind) {
  for (const auto& row : BUILTIN_KINDS) {
    if (row.kind == kind) return &row;
  }
  return nullptr;
}

} // namespace

std::span<const OverlayKind> builtinOverlayKinds() {
  return BUILTIN_KINDS;
}

const OverlayKind* findOverlayKind(std::string_view kind) {
  if (const auto* row = findBuiltin(kind)) return row;
  for (auto* node = registeredHead.load(std::memory_order_acquire); node;
       node = node->next.load(std::memory_order_acquire)) {
    if (node->row.kind == kind) return &node->row;
  }
  return nullptr;
}

bool overlayKindNameTaken(std::string_view name) {
  auto taken = [&](const OverlayKind& row) { return row.kind == name || row.nameSpace == name; };
  if (std::ranges::any_of(BUILTIN_KINDS, taken)) return true;
  for (auto* node = registeredHead.load(std::memory_order_acquire); node;
       node = node->next.load(std::memory_order_acquire)) {
    if (taken(node->row)) return true;
  }
  return false;
}

const OverlayKind& addOverlayKind(const OverlayKind& row) {
  static std::mutex mutex;
  std::lock_guard lock(mutex);
  if (!row.openOverlay) throw std::invalid_argument(std::format("overlay kind '{}' has no opener", row.kind));
  if (overlayKindNameTaken(row.kind) || overlayKindNameTaken(row.nameSpace)) {
    throw std::invalid_argument(std::format("duplicate overlay kind '{}'", row.kind));
  }
  // Never freed: readers keep pointers to rows for the life of the process.
  auto* node = new RegisteredRow{row};
  auto* tail = registeredHead.load(std::memory_order_relaxed);
  if (!tail) {
    registeredHead.store(node, std::memory_order_release);
  } else {
    while (auto* next = tail->next.load(std::memory_order_relaxed)) tail = next;
    tail->next.store(node, std::memory_order_release);
  }
  return node->row;
}

} // namespace luxir
