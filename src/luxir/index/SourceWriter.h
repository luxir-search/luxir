// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "luxir/reader/Postings.h"
#include "luxir/reader/StoredChunkCodec.h"
#include "luxir/schema/SourceSettings.h"
#include "luxir/source/SourceFormat.h"
#include "luxir/source/SourceMap.h"
#include "luxir/store/Directory.h"
#include "luxir/store/OutputStream.h"

namespace luxir {

// Streams the bytes of a source file into a directory file.
class SourceFileSink final : public source::Sink {
public:
  SourceFileSink(Directory& dir, const std::string& name, std::optional<uint64_t> expectedSize = std::nullopt)
      : dir(dir) {
    Directory::FileCreateOptions options;
    options.expectedSize = expectedSize;
    file = dir.createFile(name, options);
    if (!file) throw std::runtime_error("cannot create source file " + name);
    out = std::make_unique<OutputStream>(file.get());
  }

  void write(const char* data, size_t len) override { out->write(data, len); }

  // Closes and publishes the file; the descriptor is for the manifest.
  FileDescriptor finish() {
    out->close();
    dir.finishFile(*file);
    return file->descriptor();
  }

private:
  Directory& dir;
  std::unique_ptr<File> file;
  std::unique_ptr<OutputStream> out;
};

// Collects one flushed segment's documents as they are indexed and writes them to
// a source file when the segment flushes.  Record i belongs to doc ID i, so a
// doc without a captured source (indexed without one) gets a placeholder record.
class SourceWriter final {
public:
  // With `dictionary` (prepared for settings.dictionaryFormat()) blocks are
  // compressed with it, and the file carries its bytes, once the documents
  // reach dictionaryPaysFrom().
  SourceWriter(const SourceSettings& settings, std::string_view origin,
               std::shared_ptr<const StoredCompressionDictionary> dictionary = {})
      : dictionary(std::move(dictionary)),
        writer(std::make_unique<source::FileWriter>(sink, settings.writerOptions(), origin, nowMillis())) {
    if (this->dictionary) useDictionary(*writer, this->dictionary.get(), dictionaryPaysFrom(*this->dictionary));
  }

  // The uncompressed bytes from which a file saves about what its own copy of
  // the dictionary costs. Over nine corpora a 64 KiB dictionary broke even
  // between 1 and 4 MiB; blocks written before it is used forgo it, so this
  // takes the low end.
  static uint64_t dictionaryPaysFrom(const StoredCompressionDictionary& dictionary) {
    return 16 * (uint64_t)dictionary.bytes().size();
  }

  // Compresses the blocks of a file just opened with `dictionary` once the
  // file holds `afterRawBytes`.
  static void useDictionary(source::FileWriter& writer, const StoredCompressionDictionary* dictionary,
                            uint64_t afterRawBytes) {
    if (!dictionary) return;
    writer.deferDictionary(source::dictionaryId(dictionary->bytes()), dictionary->bytes(), dictionary->get(),
                           afterRawBytes);
  }

  void add(std::string_view id, std::string_view body, uint64_t version, uint8_t flags) {
    writer->add({id, body, version, flags});
  }

  // Gives every doc below `docs` that has no record a placeholder.
  void padTo(uint32_t docs) {
    while (writer->docCount() < docs) writer->add({{}, {}, 0, source::kFlagMissing});
  }

  uint32_t docCount() const { return writer->docCount(); }

  // Bytes held: the compressed blocks plus the writer's pending records and
  // scratch buffers, whose capacity stays after a block is sealed.
  size_t ramBytes() const { return sink.capacity() + writer->pendingBytes(); }

  // Writes the file as the source file `name`.  The writer is spent afterwards.
  source::Header flush(Directory& dir, const std::string& name, FileDescriptor& descriptor) {
    writer->finish();
    SourceFileSink file(dir, name, sink.size());
    for (const auto& block : sink.blocks) file.write(block.data(), block.size());
    descriptor = file.finish();
    return writer->header();
  }

private:
  // Fixed-size blocks, not one growing string: a segment's compressed sources
  // reach gigabytes, and doubling a string that large copies all of it and
  // briefly holds both copies, outside what the inverter has reserved.
  struct BytesSink final : source::Sink {
    static constexpr size_t BLOCK_BYTES = 4 << 20;
    std::vector<std::string> blocks;
    void write(const char* data, size_t len) override {
      while (len > 0) {
        if (blocks.empty() || blocks.back().size() == BLOCK_BYTES) {
          blocks.emplace_back().reserve(BLOCK_BYTES);
        }
        auto& block = blocks.back();
        size_t n = std::min(len, BLOCK_BYTES - block.size());
        block.append(data, n);
        data += n;
        len -= n;
      }
    }
    size_t size() const {
      return blocks.empty() ? 0 : (blocks.size() - 1) * BLOCK_BYTES + blocks.back().size();
    }
    size_t capacity() const { return blocks.size() * BLOCK_BYTES; }
  };
  BytesSink sink;
  std::shared_ptr<const StoredCompressionDictionary> dictionary;  // outlives the writer, which uses its CDict
  std::unique_ptr<source::FileWriter> writer;

  static uint64_t nowMillis() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
  }
};

}  // namespace luxir
