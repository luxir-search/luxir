// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <string_view>

#include "AuxReader.h"
#include "ReaderErrors.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/store/Directory.h"
#include "luxir/store/OutputStream.h"
#include "luxir/store/ResourceReadScope.h"
#include "luxir/util/log.h"

namespace luxir {

/// Cheap test-only overlay kind. It pins its file on first overlay use so
/// lifecycle and retry tests can exercise the same path as vector overlays
/// without requiring a vector field or FAISS training. Its two kinds differ
/// only in the policy their row of the overlay kind table gives them.
class TestOverlayAuxReader : public AuxReader {
  std::string kind;
  std::string name;
  std::shared_ptr<InputFile> file;
  ResourceReadScope reads = ResourceReadScope(ReadRole::PERSISTENT);
  ReadView bytes;

public:
  static constexpr std::string_view KIND = "test_overlay";
  static constexpr std::string_view NAME = "test.overlay";
  // The same overlay under an advisory kind.
  static constexpr std::string_view ADVISORY_KIND = "test_overlay_advisory";
  static constexpr std::string_view ADVISORY_NAME = "test.overlay.advisory";
  static constexpr std::string_view NAME_SPACE = "test";
  static_assert(NAME.starts_with(NAME_SPACE) && NAME[NAME_SPACE.size()] == '.' && ADVISORY_NAME.starts_with(NAME));

  // Production gate: builds for this kind run only when a test enables them.
  // Without this, any client commit naming a test overlay in
  // build_aux_indexes would write test overlay files into a real index.
  static inline bool enabledForTests = false;
  // What the writer stores in the overlay's file; anything else is invalid.
  static constexpr std::string_view PAYLOAD = "luxir test overlay\n";

  TestOverlayAuxReader(std::string kind, std::string name, uint64_t gen, uint64_t builtCoreGen,
                       std::shared_ptr<InputFile> file)
    : AuxReader(gen, builtCoreGen), kind(std::move(kind)), name(std::move(name)), file(std::move(file)),
      bytes(reads.scope.pin(ReadPart::wholeFile(*this->file, PartKind::CONTROL).whole())) {}

  std::string_view getKind() const override { return kind; }
  std::string_view getName() const override { return name; }
  size_t size() const noexcept { return bytes.size(); }

  static std::shared_ptr<TestOverlayAuxReader> open(Directory& dir,
                                                    const luxir::api::AuxIndexInfo& info,
                                                    bool missingFileOK, OpenOptions options = {.expectSynced = true}) {
    if (info.files.size() != 1) {
      throw std::runtime_error(std::format(
        "TestOverlayAuxReader: expected 1 file, got {} for overlay '{}'",
        info.files.size(), info.name));
    }
    std::string_view fname = info.files[0].name;
    options.size = info.files[0].size;
    auto file = dir.openFile(fname, options);
    if (file == nullptr) {
      if (missingFileOK) {
        LOG_TRACE("TestOverlayAuxReader::open: file {} missing for overlay '{}', will retry",
                  fname, info.name);
        return nullptr;
      }
      throw std::filesystem::filesystem_error(
        std::format("Missing test overlay file '{}' for overlay '{}'", fname, info.name),
        std::make_error_code(std::errc::no_such_file_or_directory));
    }
    return open(std::move(file), info);
  }

  // Opens the reader over the overlay's file, already open, and checks its
  // bytes; invalid bytes are `segment`'s SegmentCorruptError.
  static std::shared_ptr<TestOverlayAuxReader> open(std::shared_ptr<InputFile> file,
                                                    const luxir::api::AuxIndexInfo& info,
                                                    std::string_view segment = {}) {
    auto reader = std::make_shared<TestOverlayAuxReader>(
      std::string(info.kind), std::string(info.name), info.gen, info.built_core_gen, std::move(file));
    if (std::string_view(reader->bytes) != PAYLOAD) {
      corruptSegment(segment, std::format("overlay '{}': unexpected payload", info.name));
    }
    return reader;
  }
};

} // namespace luxir
