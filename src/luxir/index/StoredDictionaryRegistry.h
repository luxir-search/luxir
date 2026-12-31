// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <mutex>
#include <optional>
#include "StoredFieldIds.h"
#include "luxir/reader/StoredChunkCodec.h"
#include "luxir/schema/Schema.h"

namespace luxir {

// What the stored fields of a collection's segments share: compression
// dictionaries and field ids. No indexing RAM charge for retained dictionaries.
// This mutex never nests another lock: callers may already hold
// IndexWriter's publication/index locks.
class StoredDictionaryRegistry {
public:
  struct Token {
    uint64_t epoch;
    StoredChunkFormat format;
  };

private:
  struct Slot {
    uint64_t epoch = 0;
    StoredChunkFormat format;
    std::shared_ptr<const StoredDictionary> dictionary;
    uint64_t sample = 0;  // see noteSample()
    std::map<std::pair<int, uint32_t>, std::shared_ptr<const StoredCompressionDictionary>> prepared;
  };
  using Slots = std::map<std::string, Slot, std::less<>>;
  std::mutex mutex;
  Slots slots;
  std::map<std::pair<std::string, std::string>, std::shared_ptr<StoredFieldIds>> fieldIds_;  // by space path and resource
  uint64_t nextEpoch = 0;

  static bool samePolicy(const StoredChunkFormat& a, const StoredChunkFormat& b) {
    return a.codec == b.codec && a.dictionaryBytes == b.dictionaryBytes;
  }

public:
  using SchemaState = Slots;

  // Allocate new resource entries before manifest I/O. Applying this state
  // after the throwing publication steps only moves pointers and map nodes.
  static SchemaState prepareSchema(const Schema& schema) {
    Slots next;
    for (const auto& [name, type] : schema.fieldTypeMap) {
      if (auto* stored = dynamic_cast<const StoredFieldType*>(type.get())) {
        next[name].format = stored->format_;
      }
    }
    // The source store trains its own dictionary under its resource name.
    if (schema.source.enabled) next[std::string(Postings::SOURCE_RESOURCE)].format = schema.source.dictionaryFormat();
    return next;
  }

  void setSchema(SchemaState next) {
    std::lock_guard lock(mutex);
    for (auto& [name, slot] : next) {
      auto old = slots.find(name);
      if (old != slots.end() && samePolicy(old->second.format, slot.format)) {
        slot.epoch = old->second.epoch;
        slot.dictionary = std::move(old->second.dictionary);
        slot.sample = old->second.sample;
        slot.prepared = std::move(old->second.prepared);
      } else {
        slot.epoch = ++nextEpoch;
      }
    }
    // Removed resources disappear; re-adding one gets a fresh epoch, so an
    // old training attempt cannot publish through an A -> B -> A change.
    slots.swap(next);
  }

  std::shared_ptr<StoredFieldIds> fieldIds(std::string_view spacePath, std::string_view resource) {
    std::lock_guard lock(mutex);
    auto& ids = fieldIds_[{std::string(spacePath), std::string(resource)}];
    if (!ids) ids = std::make_shared<StoredFieldIds>();
    return ids;
  }

  // For a collection that starts over without segments.
  void clearFieldIds() {
    std::lock_guard lock(mutex);
    fieldIds_.clear();
  }

  std::optional<Token> token(std::string_view resource, const StoredChunkFormat& format) {
    std::lock_guard lock(mutex);
    auto it = slots.find(resource);
    if (it == slots.end() || it->second.format != format
        || format.codec != StoredChunkFormat::ZSTD || !format.dictionaryBytes) return {};
    return Token{it->second.epoch, format};
  }

  // Publishes the resource's first dictionary, or with `replace` one in place
  // of a smaller one. Writers holding the old one keep it.
  bool publish(std::string_view resource, const Token& expected,
               std::shared_ptr<const StoredDictionary> dictionary, bool replace = false) {
    std::lock_guard lock(mutex);
    auto it = slots.find(resource);
    if (it == slots.end() || it->second.epoch != expected.epoch
        || it->second.format != expected.format
        || !expected.format.dictionaryBytes || !dictionary || dictionary->bytes().empty()) return false;
    auto& current = it->second.dictionary;
    if (current && (!replace || current->bytes().size() >= dictionary->bytes().size())) return false;
    current = std::move(dictionary);
    it->second.prepared.clear();
    return true;
  }

  // The bytes the latest training sampled, whether or not it gave a
  // dictionary. One recovered from a file counts as a hundred times its size.
  void noteSample(std::string_view resource, const Token& expected, uint64_t sample) {
    std::lock_guard lock(mutex);
    auto it = slots.find(resource);
    if (it == slots.end() || it->second.epoch != expected.epoch) return;
    it->second.sample = std::max(it->second.sample, sample);
  }

  uint64_t sampled(std::string_view resource) {
    std::lock_guard lock(mutex);
    auto it = slots.find(resource);
    if (it == slots.end()) return 0;
    uint64_t implied = it->second.dictionary ? 100 * it->second.dictionary->bytes().size() : 0;
    return std::max(it->second.sample, implied);
  }

  // Admission only needs presence, without preparing a CDict before its batch runs.
  bool hasDictionary(std::string_view resource, const StoredChunkFormat& format) {
    std::lock_guard lock(mutex);
    auto it = slots.find(resource);
    return it != slots.end() && samePolicy(it->second.format, format) && it->second.dictionary;
  }

  std::shared_ptr<const StoredCompressionDictionary> lookup(
      std::string_view resource, const StoredChunkFormat& format) {
    std::lock_guard lock(mutex);
    auto it = slots.find(resource);
    if (it == slots.end() || format.codec != StoredChunkFormat::ZSTD || !format.dictionaryBytes
        || !samePolicy(it->second.format, format) || !it->second.dictionary) return {};
    auto& slot = it->second;
    auto key = std::pair(format.zstdLevel, format.chunkTarget);
    // Keep variants pinned by writers, plus the latest requested variant.
    // Repeated level/target edits must not retain unbounded idle CDicts.
    std::erase_if(slot.prepared, [&](const auto& entry) {
      return entry.first != key && entry.second.use_count() == 1;
    });
    auto found = slot.prepared.find(key);
    if (found != slot.prepared.end()) return found->second;
    auto prepared = std::make_shared<const StoredCompressionDictionary>(slot.dictionary, format);
    slot.prepared.emplace(key, prepared);
    return prepared;
  }
};

} // namespace luxir
