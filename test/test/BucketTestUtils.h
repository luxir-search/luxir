// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/server/LuxirNode.h"
#include "luxir/store/object/ObjectUpload.h"
#include "luxir/store/object/S3ObjectStore.h"
#include "luxir/util/Uuid.h"
#include <cstring>
#include <thread>

namespace luxir::test { struct IndexResult; }

namespace luxir::test::bucket_test {

using namespace std::chrono_literals;

std::optional<std::string> readObjectRanges(ObjectStore& store, std::string_view key);
void largeStoredSchema(LuxirNode& node);
IndexResult largeStoredBatch(LuxirNode& node, int first, int count, bool commit, bool withNotes = true);

inline void appendUpload(ObjectUpload& upload, std::string_view data) {
  while (!data.empty()) {
    auto dest = upload.writable(data.size());
    if (dest.empty()) throw std::length_error("object upload has no space left");
    auto count = std::min(dest.size(), data.size());
    std::memcpy(dest.data(), data.data(), count);
    upload.accept(count);
    data.remove_prefix(count);
  }
}

struct Temp {
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("luxir-bucket-" + newUuid());
  ~Temp() { std::filesystem::remove_all(path); }
};

bool poll(auto&& predicate, std::chrono::seconds timeout = 12s) {
  auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(5ms);
  }
  return predicate();
}

struct CleanupTime {
  std::shared_ptr<std::atomic<int64_t>> ms = std::make_shared<std::atomic<int64_t>>(0);

  LuxirNode::Now clock() const {
    return [elapsed = ms, start = LuxirNode::Clock::now()] { return start + std::chrono::milliseconds(elapsed->load()); };
  }
  void advance(int64_t by) { *ms += by; }
};

std::string env(const char* key);
S3Options testS3Options();
bool versityConfigured();
bool inSync(LuxirNode& node);
LuxirConfig writerConfig(const std::filesystem::path& path, std::string prefix, bool s3, int64_t interval = 0);
LuxirConfig readerConfig(const LuxirConfig& writer, bool s3);
LuxirConfig directWriterConfig(const std::filesystem::path& scratch, std::string prefix, std::string endpoint);
std::vector<std::pair<std::string, std::string>> searchRows(LuxirNode& node);
bool add(LuxirNode& node, std::string id);
std::vector<std::string> objects(ObjectStore& store, std::string_view prefix);
void clean(ObjectStore& store, std::string_view prefix);

} // namespace luxir::test::bucket_test
