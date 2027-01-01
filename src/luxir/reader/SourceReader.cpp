// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SourceReader.h"
#include "luxir/store/RequestControl.h"

#include <algorithm>
#include <memory_resource>
#include <tuple>

#include "luxir/api/luxir_types.hpp"
#include "luxir/api/padded_input.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/SourceFiles.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/util/log.h"

namespace luxir {

SourceReader::SourceReader(Directory& dir, std::string mapName, int32_t maxDoc,
                           std::span<const FileDescriptor> segmentFiles, bool bound)
    : mapName(std::move(mapName)), maxDoc(maxDoc) {
  auto open = [&](const std::string& name, uint64_t size) -> std::shared_ptr<InputFile> {
    try {
      auto input = dir.openFile(name, {.allowDeferredMissing = bound && !segmentFiles.empty(), .size = size});
      if (!input) LOG_WARN("source file {} is missing", name);
      if (input && size && input->size() != size) {
        LOG_WARN("source file {} is {} bytes, its manifest records {}", name, input->size(), size);
        return {};
      }
      return input;
    } catch (const std::exception& e) {
      LOG_WARN("source file {} could not be opened: {}", name, e.what());
      return {};
    }
  };
  if (segmentFiles.empty()) {
    // No manifest listing: the map names the files, so it is read now.
    ReadFrameBinding binding(ReadFrame::independent());
    try {
      map = SourceMap::read(dir, this->mapName, maxDoc);
    } catch (const std::exception& e) {
      LOG_WARN("source map unreadable: {}", e.what());
      failed = true;
      return;
    }
    for (const auto& ref : map->files) {
      auto input = open(ref.name, 0);
      opened &= input != nullptr;
      pending.emplace_back(ref.name, std::move(input));
    }
    return;
  }
  bool listed = false;
  for (const auto& file : segmentFiles) {
    if (file.name == this->mapName) {
      listed = true;
      auto input = open(file.name, file.size);
      opened &= input != nullptr;
      mapInput.store(std::move(input));
    } else if (isSourceDataFile(file.name)) {
      auto input = open(file.name, file.size);
      opened &= input != nullptr;
      pending.emplace_back(file.name, std::move(input));
    }
  }
  if (!listed) {
    LOG_WARN("source map {} is not among its segment's files", this->mapName);
    opened = false;
  }
}

void SourceReader::load() const {
  callOnce(loaded, [&] {
    ReadFrameBinding binding(ReadFrame::independent());
    if (!map) {
      if (auto input = mapInput.load()) {
        try {
          map = SourceMap::read(*input, mapName, maxDoc);
        } catch (const ReadRetryExhaustedError&) {
          throw;
        } catch (const ResourceExhaustedError&) {
          throw;  // no memory for it now, which says nothing about the map
        } catch (const std::bad_alloc&) {
          throw;
        } catch (const std::exception& e) {
          LOG_WARN("source map unreadable: {}", e.what());
        }
        mapInput.store({});
      }
      if (!map) {
        failed = true;
        pending.clear();
        return;
      }
    }
    // Published only once complete: a throw here leaves load() to run again.
    std::vector<std::unique_ptr<OpenFile>> table;
    table.reserve(map->files.size());
    for (const auto& ref : map->files) {
      auto& file = *table.emplace_back(std::make_unique<OpenFile>());
      file.readerFailed = &failed;
      auto it = std::ranges::find(pending, ref.name, &std::pair<std::string, std::shared_ptr<InputFile>>::first);
      if (it != pending.end()) file.input = it->second;
      else LOG_WARN("source map {} names {}, which its segment does not list", mapName, ref.name);
      if (!file.input) failed = true;
    }
    files = std::move(table);
    pending.clear();
  });
}

const SourceMap* SourceReader::sourceMap() const {
  try { load(); }
  catch (const ReadRetryExhaustedError&) {
    return nullptr; // Keep the map handle and let the next fetch try again.
  }
  return map ? &*map : nullptr;
}

const SourceMap* SourceReader::mapToPrefetch() const noexcept {
  try { return sourceMap(); }
  catch (const std::exception&) {
    return nullptr;
  }
}

bool SourceReader::readsByRange(InputFile& input) {
  return input.size() > source::FileReader::kIndexHeadBytes + source::FileReader::kIndexTailBytes;
}

std::array<std::pair<uint64_t, uint64_t>, 2> SourceReader::indexRanges(uint64_t size) {
  uint64_t head = std::min(size, source::FileReader::kIndexHeadBytes);
  uint64_t tail = std::min(size, source::FileReader::kIndexTailBytes);
  return {std::pair(uint64_t(0), head), std::pair(size - tail, tail)};
}

std::optional<source::FileReader> SourceReader::openByRange(InputFile& input, ReadScope& scope, std::string* error) {
  auto read = [&](uint64_t offset, uint64_t length) -> std::string_view {
    auto view = scope.pin(ReadPart(input, offset, length, PartKind::HEADER).whole());
    return {view.data(), view.size()};
  };
  return source::FileReader::openIndex(input.size(), read, error);
}

const source::FileReader* SourceReader::OpenFile::get(const std::string& name, ReadScope* seeds) const {
  callOnce(parsed, [&] {
    ReadFrameBinding binding(ReadFrame::independent());
    if (!input) return;
    std::string error;
    if (readsByRange(*input)) {
      OperationReadScope reads;
      reader = openByRange(*input, seeds ? *seeds : reads.scope, &error);
      if (reader) {
        ranged = true;
        return;
      }
      LOG_WARN("source file {} is read whole: {}", name, error);
    }
    whole = std::make_unique<ResourceReadScope>(ReadRole::PERSISTENT);
    auto view = whole->scope.pin(ReadPart::wholeFile(*input, PartKind::STORED).whole());
    reader = source::FileReader::open(std::string_view(view.data(), view.size()), &error);
    if (!reader) {
      LOG_WARN("source file {} is unreadable: {}", name, error);
      whole.reset();
      readerFailed->store(true, std::memory_order_relaxed);
    }
  });
  ready.store(true, std::memory_order_relaxed);
  return reader ? &*reader : nullptr;
}

void SourceReader::prefetch(std::span<const int32_t> docs, Cursor& cursor) const {
  Prefetch segment{this, docs, &cursor};
  prefetch({&segment, 1});
}

// The maps not read yet, in one round.
void SourceReader::loadMaps(std::span<const Prefetch> segments) {
  std::vector<std::shared_ptr<InputFile>> maps;
  for (const auto& segment : segments) {
    if (auto input = segment.docs.empty() ? nullptr : segment.reader->mapInput.load()) maps.push_back(std::move(input));
  }
  OperationReadScope reads;
  if (maps.size() > 1) {
    try {
      ReadRound round(reads.scope);
      for (const auto& input : maps) round.require(ReadPart::wholeFile(*input, PartKind::CONTROL).whole());
      round.submit();
      round.wait();
      round.adopt();
    } catch (const RequestInterrupted&) {
      throw;
    } catch (const std::exception&) {
      // Left for the loads below.
    }
  }
  for (const auto& segment : segments) {
    if (!segment.docs.empty()) segment.reader->mapToPrefetch();
  }
}

// The indexes of files not opened yet: the heads and tails of all of them in
// one round, then what the tails say is missing (see indexRangesAfter).
void SourceReader::openFiles(std::span<const std::pair<const OpenFile*, const std::string*>> unread) {
  struct Range {
    InputFile* input;
    uint64_t offset, length;
    bool suffix;  // reaches the end of the file
  };
  std::vector<Range> ranges;
  for (auto [file, name] : unread) {
    uint64_t size = file->input->size();
    for (auto [offset, length] : indexRanges(size)) {
      ranges.push_back({file->input.get(), offset, length, offset + length == size});
    }
  }
  OperationReadScope seeds;
  try {
    while (!ranges.empty()) {
      ReadRound round(seeds.scope);
      std::vector<size_t> slots;
      for (const auto& range : ranges) {
        slots.push_back(round.require(ReadPart(*range.input, range.offset, range.length, PartKind::HEADER).whole()));
      }
      round.submit();
      round.wait();
      std::vector<Range> more;
      for (size_t i = 0; i < ranges.size(); i++) {
        if (!ranges[i].suffix || !round.ok(slots[i])) continue;  // a failed range is read again below
        auto view = round.view(slots[i]);
        uint64_t size = ranges[i].input->size();
        for (auto [offset, length] : source::FileReader::indexRangesAfter(size, {view.data(), view.size()})) {
          more.push_back({ranges[i].input, offset, length, offset + length == size});
        }
      }
      round.adopt();
      ranges = std::move(more);
    }
  } catch (const RequestInterrupted&) {
    throw;
  } catch (const std::exception&) {
    // Left for the reads below.
  }
  for (auto [file, name] : unread) {
    try {
      file->get(*name, &seeds.scope);
    } catch (const RequestInterrupted&) {
      throw;
    } catch (const std::exception&) {
      // Left for the fetch, which reads the index again.
    }
  }
}

size_t SourceReader::prefetch(std::span<const Prefetch> segments) {
  struct Want {
    size_t segment;
    uint32_t file, ordinal;
  };
  std::vector<Want> wants;
  loadMaps(segments);
  for (size_t s = 0; s < segments.size(); s++) {
    const auto& [reader, docs, cursor] = segments[s];
    cursor->prefetched.clear();
    cursor->pins.reset();
    if (docs.empty() || !reader->mapToPrefetch()) continue;
    size_t run = cursor->run;
    for (int32_t doc : docs) {
      uint32_t fileIndex = 0, ordinal = 0;
      if (!reader->map->locate(doc, run, fileIndex, ordinal)) continue;
      const auto& input = reader->files[fileIndex]->input;
      if (input && readsByRange(*input)) wants.push_back({s, fileIndex, ordinal});
    }
  }
  if (wants.empty()) return segments.size();
  std::ranges::sort(wants, {}, [](const Want& want) { return std::tuple(want.segment, want.file, want.ordinal); });

  struct Touched {
    size_t segment;
    uint32_t index;
    const OpenFile* file;
    const std::string* name;
  };
  std::vector<Touched> touched;
  std::vector<std::pair<const OpenFile*, const std::string*>> unread;
  for (const auto& want : wants) {
    if (!touched.empty() && touched.back().segment == want.segment && touched.back().index == want.file) continue;
    const auto& reader = *segments[want.segment].reader;
    const auto& t = touched.emplace_back(want.segment, want.file, reader.files[want.file].get(),
                                         &reader.map->files[want.file].name);
    if (!t.file->ready.load(std::memory_order_relaxed)) unread.emplace_back(t.file, t.name);
  }
  if (!unread.empty()) openFiles(unread);

  // The blocks, in one round. Later segments are left out once it is large.
  auto pins = std::make_shared<OperationReadScope>();
  struct Slot {
    size_t slot, segment, entry;  // entry of the segment's cursor.prefetched
  };
  std::vector<Slot> slots;
  size_t covered = segments.size();
  uint64_t bytes = 0;
  auto dropAll = [&] {
    for (const auto& segment : segments) segment.cursor->prefetched.clear();
  };
  try {
    ReadRound round(pins->scope);
    size_t first = 0;
    for (size_t i = 0; i < touched.size(); i++) {
      const auto& t = touched[i];
      if (i > 0 && t.segment != touched[i - 1].segment && bytes >= kPrefetchRoundBytes) {
        covered = t.segment;
        break;
      }
      auto& cursor = *segments[t.segment].cursor;
      const source::FileReader* reader = nullptr;
      try {
        reader = t.file->get(*t.name);
      } catch (const RequestInterrupted&) {
        throw;
      } catch (const std::exception&) {
      }
      size_t end = first;
      while (end < wants.size() && wants[end].segment == t.segment && wants[end].file == t.index) end++;
      if (reader && t.file->ranged) {
        int64_t hint = -1;
        for (size_t w = first; w < end; w++) {
          auto block = reader->blockFor(wants[w].ordinal, hint);
          if (block < 0 || block == hint) continue;
          hint = block;
          if (t.index == cursor.file && block == cursor.block) continue;  // decoded already
          auto [offset, length] = reader->blockExtent((size_t)block);
          slots.push_back({round.require(ReadPart(*t.file->input, offset, length, PartKind::STORED).whole()),
                           t.segment, cursor.prefetched.size()});
          cursor.prefetched.push_back({t.index, block, {}});
          bytes += length;
        }
      }
      first = end;
    }
    if (slots.empty()) return covered;
    round.submit();
    round.wait();
    for (const auto& [slot, segment, entry] : slots) {
      if (!round.ok(slot)) continue;
      auto view = round.view(slot);
      segments[segment].cursor->prefetched[entry].bytes = std::string_view(view.data(), view.size());
    }
    round.adopt();
  } catch (const RequestInterrupted&) {
    dropAll();
    throw;
  } catch (const std::exception&) {
    // Left for the fetches, which read their blocks again.
    dropAll();
    return 0;
  }
  for (const auto& segment : segments) {
    if (!segment.cursor->prefetched.empty()) segment.cursor->pins = pins;
  }
  return covered;
}

SourceReader::Status SourceReader::fetch(int32_t doc, Cursor& cursor, source::Record& out) const try {
  if (!sourceMap()) return Status::UNREADABLE;
  uint32_t fileIndex = 0, ordinal = 0;
  if (!map->locate(doc, cursor.run, fileIndex, ordinal)) return Status::NONE;
  const auto& file = *files[fileIndex];
  const auto* reader = file.get(map->files[fileIndex].name);
  if (!reader) return Status::UNREADABLE;
  auto block = reader->blockFor(ordinal, cursor.file == fileIndex ? cursor.block : -1);
  if (block < 0) return Status::UNREADABLE;
  if (cursor.file != fileIndex || cursor.block != block) {
    cursor.file = UINT32_MAX;
    bool read = false;
    if (file.ranged) {
      // The block alone, as prefetch() pinned it or now.
      auto it = std::ranges::find_if(cursor.prefetched, [&](const Cursor::Prefetched& p) {
        return p.file == fileIndex && p.block == block && p.bytes.data();
      });
      auto [offset, length] = reader->blockExtent((size_t)block);
      if (it != cursor.prefetched.end()) {
        read = reader->readBlock((size_t)block, it->bytes, cursor.codecs, cursor.decoded);
      } else {
        OperationReadScope reads;
        auto view = reads.scope.pin(ReadPart(*file.input, offset, length, PartKind::STORED).whole());
        read = reader->readBlock((size_t)block, std::string_view(view.data(), view.size()), cursor.codecs,
                                 cursor.decoded);
      }
    } else {
      read = reader->readBlock((size_t)block, cursor.codecs, cursor.decoded);
    }
    if (!read) {
      LOG_WARN("source block {} of {} is damaged", block, map->files[fileIndex].name);
      return Status::UNREADABLE;
    }
    cursor.file = fileIndex;
    cursor.block = block;
  }
  out = cursor.decoded.record(ordinal - cursor.decoded.firstOrdinal);
  return out.flags & source::kFlagMissing ? Status::NONE : Status::OK;
} catch (const StorageReadExpiredError&) {
  failed = true;
  return Status::UNREADABLE;
} catch (const ReadRetryExhaustedError&) {
  return Status::UNREADABLE;
}

bool SourceReader::renderJson(const source::Record& record, std::string& out) {
  if (record.flags & source::kFlagMissing) return false;
  if (!(record.flags & source::kFlagProtoMap)) {
    out.assign(record.body);
    return true;
  }
  std::pmr::monotonic_buffer_resource arena;
  api::Map map;
  auto bytes = std::as_bytes(std::span(record.body.data(), record.body.size()));
  if (!api::decode(map, api::copyToPaddedInput(bytes, arena), arena)) return false;
  out.clear();
  return api::write_json(map, out);
}

bool SourceReader::Fields::parse(const source::Record& record) {
  map = {};
  arena.release();
  if (!source::holdsFieldValues(record.flags)) return false;
  bool parsed;
  if (record.flags & source::kFlagProtoMap) {
    auto bytes = std::as_bytes(std::span(record.body.data(), record.body.size()));
    parsed = api::decode(map, api::copyToPaddedInput(bytes, arena), arena);
  } else {
    // Use the same parser as ingest.
    parsed = api::read_json(map, record.body, arena);
  }
  if (!parsed) throw std::runtime_error("malformed source document");
  return true;
}

}  // namespace luxir
