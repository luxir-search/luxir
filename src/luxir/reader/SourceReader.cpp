// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SourceReader.h"

#include <algorithm>
#include <memory_resource>

#include "luxir/api/luxir_types.hpp"
#include "luxir/api/padded_input.h"
#include "luxir/store/AcquireJoin.h"
#include "luxir/store/SourceFiles.h"
#include "luxir/util/log.h"

namespace luxir {

SourceReader::SourceReader(Directory& dir, std::string mapName, int32_t maxDoc,
                           std::span<const FileDescriptor> segmentFiles)
    : mapName(std::move(mapName)), maxDoc(maxDoc) {
  auto open = [&](const std::string& name, uint64_t size) -> std::shared_ptr<InputFile> {
    try {
      auto input = dir.openFile(name, {.size = size});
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
      mapInput = open(file.name, file.size);
      opened &= mapInput != nullptr;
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
    if (!map) {
      if (mapInput) {
        try {
          map = SourceMap::read(*mapInput, mapName, maxDoc);
        } catch (const std::exception& e) {
          LOG_WARN("source map unreadable: {}", e.what());
        }
        mapInput.reset();
      }
      if (!map) {
        failed = true;
        pending.clear();
        return;
      }
    }
    files.reserve(map->files.size());
    for (const auto& ref : map->files) {
      auto& file = *files.emplace_back(std::make_unique<OpenFile>());
      auto it = std::ranges::find(pending, ref.name, &std::pair<std::string, std::shared_ptr<InputFile>>::first);
      if (it != pending.end()) file.input = it->second;
      else LOG_WARN("source map {} names {}, which its segment does not list", mapName, ref.name);
      if (!file.input) failed = true;
    }
    pending.clear();
  });
}

const SourceMap* SourceReader::sourceMap() const {
  load();
  return map ? &*map : nullptr;
}

bool SourceReader::readsByRange(InputFile& input) {
  return !input.holdsFree() && input.size() > source::FileReader::kIndexHeadBytes + source::FileReader::kIndexTailBytes;
}

std::array<ByteRange, 2> SourceReader::indexRanges(uint64_t size) {
  uint64_t head = std::min(size, source::FileReader::kIndexHeadBytes);
  uint64_t tail = std::min(size, source::FileReader::kIndexTailBytes);
  return {ByteRange{0, head, ReadClass::METADATA}, ByteRange{size - tail, tail, ReadClass::METADATA}};
}

std::optional<source::FileReader> SourceReader::openByRange(InputFile& input, std::string* error, Holds seeds) {
  auto read = [&](uint64_t offset, uint64_t length) -> std::string_view {
    for (const auto& [at, hold] : seeds) {
      if (offset >= at && offset - at <= hold.getLength() && length <= hold.getLength() - (offset - at)) {
        return {hold.getData() + (offset - at), (size_t)length};
      }
    }
    const auto& [at, hold] = seeds.emplace_back(offset, input.acquire({offset, length, ReadClass::METADATA}));
    return {hold.getData(), (size_t)length};
  };
  return source::FileReader::openIndex(input.size(), read, error);
}

const source::FileReader* SourceReader::OpenFile::get(const std::string& name, Holds seeds) const {
  callOnce(parsed, [&] {
    if (!input) return;
    std::string error;
    if (readsByRange(*input)) {
      reader = openByRange(*input, &error, std::move(seeds));
      if (reader) {
        ranged = true;
        return;
      }
      LOG_WARN("source file {} is read whole: {}", name, error);
    }
    hold = input->acquire({0, input->size()});
    reader = source::FileReader::open(std::string_view(hold.getData(), hold.getLength()), &error);
    if (!reader) {
      LOG_WARN("source file {} is unreadable: {}", name, error);
      hold = {};
    }
  });
  ready.store(true, std::memory_order_relaxed);
  return reader ? &*reader : nullptr;
}

void SourceReader::prefetch(std::span<const int32_t> docs, Cursor& cursor) const {
  cursor.prefetched.clear();
  if (docs.empty() || !sourceMap()) return;
  struct Want {
    uint32_t file, ordinal;
  };
  std::vector<Want> wants;
  size_t run = cursor.run;
  for (int32_t doc : docs) {
    uint32_t fileIndex = 0, ordinal = 0;
    if (!map->locate(doc, run, fileIndex, ordinal)) continue;
    const auto& input = files[fileIndex]->input;
    if (input && readsByRange(*input)) wants.push_back({fileIndex, ordinal});
  }
  if (wants.empty()) return;
  std::ranges::sort(wants, {}, [](const Want& want) { return std::pair(want.file, want.ordinal); });

  // The indexes of the files not read yet, then their blocks: each step one
  // batch per file, issued together.
  std::vector<uint32_t> touched;
  for (const auto& want : wants) {
    if (touched.empty() || touched.back() != want.file) touched.push_back(want.file);
  }
  {
    std::vector<std::pair<uint32_t, Holds>> seeds;
    for (uint32_t fileIndex : touched) {
      if (!files[fileIndex]->ready.load(std::memory_order_relaxed)) seeds.emplace_back(fileIndex, Holds{});
    }
    if (!seeds.empty()) {
      std::vector<std::exception_ptr> failures(seeds.size());
      {
        AcquireJoin join;
        for (size_t i = 0; i < seeds.size(); i++) {
          auto& file = *files[seeds[i].first];
          auto ranges = indexRanges(file.input->size());
          join.acquire(*file.input, ranges, [&seeds, i, ranges](std::vector<HeldRange>&& holds) {
            for (size_t k = 0; k < holds.size(); k++) seeds[i].second.emplace_back(ranges[k].offset, std::move(holds[k]));
          }, &failures[i]);
        }
        join.wait();
      }
      for (auto& [fileIndex, holds] : seeds) {
        try {
          files[fileIndex]->get(map->files[fileIndex].name, std::move(holds));
        } catch (const std::exception&) {
          // Left for the fetch, which reads the index again.
        }
      }
    }
  }

  size_t first = 0;
  std::vector<std::pair<size_t, std::vector<ByteRange>>> batches;  // first entry in `prefetched`, ranges
  for (uint32_t fileIndex : touched) {
    const source::FileReader* reader = nullptr;
    try {
      reader = files[fileIndex]->get(map->files[fileIndex].name);
    } catch (const std::exception&) {
    }
    size_t end = first;
    while (end < wants.size() && wants[end].file == fileIndex) end++;
    if (reader && files[fileIndex]->ranged) {
      size_t base = cursor.prefetched.size();
      std::vector<ByteRange> ranges;
      int64_t hint = -1;
      for (size_t i = first; i < end; i++) {
        auto block = reader->blockFor(wants[i].ordinal, hint);
        if (block < 0 || block == hint) continue;
        hint = block;
        if (fileIndex == cursor.file && block == cursor.block) continue;  // decoded already
        auto [offset, length] = reader->blockExtent((size_t)block);
        ranges.push_back({offset, length});
        cursor.prefetched.push_back({fileIndex, block, {}});
      }
      if (!ranges.empty()) batches.emplace_back(base, std::move(ranges));
    }
    first = end;
  }
  if (batches.empty()) return;
  std::vector<std::exception_ptr> failures(batches.size());
  AcquireJoin join;
  for (size_t i = 0; i < batches.size(); i++) {
    auto& input = *files[cursor.prefetched[batches[i].first].file]->input;
    // Each batch fills its own entries, so completions on other threads never meet.
    join.acquire(input, batches[i].second, [&cursor, base = batches[i].first](std::vector<HeldRange>&& holds) {
      for (size_t k = 0; k < holds.size(); k++) cursor.prefetched[base + k].hold = std::move(holds[k]);
    }, &failures[i]);
  }
  join.wait();
}

SourceReader::Status SourceReader::fetch(int32_t doc, Cursor& cursor, source::Record& out) const {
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
      // The block alone, as prefetch() acquired it or now.
      HeldRange hold;
      auto it = std::ranges::find_if(cursor.prefetched, [&](const Cursor::Prefetched& p) {
        return p.file == fileIndex && p.block == block && p.hold.getData();
      });
      auto [offset, length] = reader->blockExtent((size_t)block);
      if (it != cursor.prefetched.end()) hold = std::move(it->hold);
      else hold = file.input->acquire({offset, length});
      read = reader->readBlock((size_t)block, std::string_view(hold.getData(), (size_t)length), cursor.codecs,
                               cursor.decoded);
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
  if (record.flags & source::kFlagProtoMap) {
    auto bytes = std::as_bytes(std::span(record.body.data(), record.body.size()));
    return api::decode(map, api::copyToPaddedInput(bytes, arena), arena);
  }
  // As the update path parses a document (the same reader, so the same values).
  return api::read_json(map, record.body, arena);
}

}  // namespace luxir
