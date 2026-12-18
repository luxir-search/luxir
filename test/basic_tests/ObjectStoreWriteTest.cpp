// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/store/object/ObjectUpload.h"
#include "luxir/store/object/S3ObjectStore.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/luxir_util.h"
#include "test/RamObjectStore.h"
#include "test/TestUtils.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <future>

namespace luxir::test {
namespace {

using Condition = ObjectStore::Condition;
using Outcome = ObjectStore::Outcome;

std::span<const std::byte> bytes(std::string_view data) { return std::as_bytes(std::span(data)); }

std::string env(const char* name) {
  auto value = std::getenv(name);
  return value ? value : "";
}

void abortTestUpload(ObjectStore& store, const ObjectStore::Upload& upload) {
  try { store.abortUpload(upload); }
  catch (const std::exception& e) { ADD_FAILURE() << e.what(); }
}

enum class Backend { RAM, VERSITY, REAL_S3 };

class ObjectStoreWriteTest : public testing::TestWithParam<Backend> {
protected:
  std::shared_ptr<ObjectStore> store;
  std::string prefix = "luxir-write-" + newUuid() + '/';

  void SetUp() override {
    if (GetParam() == Backend::RAM) {
      store = std::make_shared<RamObjectStore>();
      return;
    }
    bool local = GetParam() == Backend::VERSITY;
    S3Options options;
    options.endpoint = env(local ? "LUXIR_TEST_S3_ENDPOINT" : "LUXIR_TEST_REAL_S3_ENDPOINT");
    options.bucket = env(local ? "LUXIR_TEST_S3_BUCKET" : "LUXIR_TEST_REAL_S3_BUCKET");
    options.pathStyle = local || !options.endpoint.empty();
    auto region = env("AWS_REGION");
    if (region.empty()) region = env("AWS_DEFAULT_REGION");
    if (!region.empty()) options.region = std::move(region);
    if ((local && options.endpoint.empty()) || options.bucket.empty() ||
        env("AWS_ACCESS_KEY_ID").empty() || env("AWS_SECRET_ACCESS_KEY").empty()) {
      GTEST_SKIP() << "object transport fixture variables are unset";
    }
    store = std::make_shared<S3ObjectStore>(std::move(options));
  }

  void TearDown() override {
    if (!store) return;
    try {
      std::vector<std::string> keys;
      std::optional<std::string> next;
      do {
        auto page = store->list(prefix, 0, next);
        for (auto& object : page.objects) keys.push_back(std::move(object.key));
        next = std::move(page.next);
      } while (next);
      for (auto& key : keys) store->remove(key);
    } catch (const std::exception& e) { ADD_FAILURE() << e.what(); }
  }
};

TEST_P(ObjectStoreWriteTest, ConditionalPutAndStoredChecksum) {
  auto key = prefix + "control + space";
  auto create = store->put(key, bytes("123456789"), Condition::createOnly());
  ASSERT_EQ(Outcome::APPLIED, create.outcome);
  auto checksum = store->checksum(key);
  ASSERT_TRUE(checksum);
  EXPECT_EQ(9u, checksum->size);
  EXPECT_EQ(0xae8b14860a799888ULL, checksum->crc64nvme);
  EXPECT_EQ(Outcome::REFUSED, store->put(key, bytes("different"), Condition::createOnly()).outcome);
  auto replaced = store->put(key, bytes("replacement"), Condition::match(create.version));
  ASSERT_EQ(Outcome::APPLIED, replaced.outcome);
  EXPECT_NE(create.version, replaced.version);
  EXPECT_EQ(Outcome::REFUSED, store->put(key, bytes("stale"), Condition::match(create.version)).outcome);
  auto current = store->getWhole(key, 64);
  ASSERT_TRUE(current);
  EXPECT_EQ("replacement", current->bytes);
  EXPECT_EQ(replaced.version, current->version);
  store->remove(key);
  store->remove(key);
  EXPECT_FALSE(store->checksum(key));
  EXPECT_EQ(Outcome::APPLIED, store->put(key, {}, Condition::createOnly()).outcome);
  auto empty = store->checksum(key);
  ASSERT_TRUE(empty);
  EXPECT_EQ(0u, empty->size);
  EXPECT_EQ(0u, empty->crc64nvme);
}

TEST_P(ObjectStoreWriteTest, MultipartValidatesChecksumAndCondition) {
  auto key = prefix + "multipart";
  std::string first(ObjectStore::minPartBytes, 'x');
  std::string last = "tail";
  Crc64Nvme crc;
  crc.update(bytes(first));
  crc.update(bytes(last));
  ObjectStore::Checksum expected{first.size() + last.size(), crc.value()};
  auto upload = store->beginUpload(key);
  auto abort = scope_guard([&] { abortTestUpload(*store, upload); });
  auto later = store->putPart(upload, 2, bytes(last));
  store->putPart(upload, 1, bytes(last));
  std::array parts{store->putPart(upload, 1, bytes(first)), later};
  EXPECT_FALSE(store->probe(key));
  auto bad = expected;
  bad.crc64nvme ^= 1;
  EXPECT_THROW(store->completeUpload(upload, parts, bad), ObjectStoreError);
  EXPECT_FALSE(store->probe(key));

  auto applied = store->completeUpload(upload, parts, expected);
  ASSERT_EQ(Outcome::APPLIED, applied.outcome);
  auto actual = store->checksum(key);
  ASSERT_TRUE(actual);
  EXPECT_EQ(expected.size, actual->size);
  EXPECT_EQ(expected.crc64nvme, actual->crc64nvme);

  auto taken = store->beginUpload(key);
  auto discard = scope_guard([&] { abortTestUpload(*store, taken); });
  std::array takenParts{store->putPart(taken, 1, bytes(last))};
  auto conflict = store->completeUpload(taken, takenParts, {last.size(), Crc64Nvme::digest(bytes(last))});
  EXPECT_EQ(Outcome::REFUSED, conflict.outcome);
  store->abortUpload(upload);
  EXPECT_EQ(applied.version, store->probe(key)->version);
}

TEST_P(ObjectStoreWriteTest, FileUploadVerifiesTakenNames) {
  auto key = prefix + "file";
  std::string data((8 << 20) + 17, 'x');
  RAMDir dir;
  dir.publishFile("one", bytes(data), Directory::PublishMode::CREATE_ONLY);
  auto source = dir.openSource("one");
  std::stop_source stop;
  stop.request_stop();
  EXPECT_THROW(uploadOrReuseObject(*store, key, *source, stop.get_token()), ObjectStoreError);
  EXPECT_FALSE(store->probe(key));
  uploadOrReuseObject(*store, key, *source);
  uploadOrReuseObject(*store, key, *source);
  data.back() = 'y';
  dir.publishFile("two", bytes(data), Directory::PublishMode::CREATE_ONLY);
  try {
    uploadOrReuseObject(*store, key, *dir.openSource("two"));
    ADD_FAILURE() << "expected a taken-name error";
  } catch (const ObjectStoreError& e) {
    EXPECT_EQ(ObjectStoreError::Kind::DAMAGED, e.kind());
    EXPECT_NE(std::string_view(e.what()).find(key), std::string_view::npos);
  }
}

TEST_P(ObjectStoreWriteTest, InvalidSourceHashNeverTakesTheName) {
  RAMDir dir;
  for (auto size : {64, (8 << 20) + 17}) {
    auto name = std::to_string(size);
    auto key = prefix + name;
    std::string data(size, 'x');
    auto hash = XXH3_64bits(data.data(), data.size());
    dir.publishFile(name, bytes(data), Directory::PublishMode::CREATE_ONLY);
    auto source = dir.openSource(name);
    UploadCheck check;
    check.xxh3 = hash ^ 1;
    EXPECT_THROW(uploadOrReuseObject(*store, key, *source, {}, check), ObjectStoreError);
    ASSERT_FALSE(store->probe(key));
    check.xxh3 = hash;
    EXPECT_NO_THROW(uploadOrReuseObject(*store, key, *source, {}, check));
    EXPECT_EQ(data.size(), store->probe(key)->size);
  }
}

TEST_P(ObjectStoreWriteTest, DirectoryPublishesControlFilesOnlyWhenEnabled) {
  ObjectDirFactory reader(store, "test-object", prefix, prefix);
  ObjectDirFactory writer(store, "test-object", prefix, prefix, 64 << 20, ObjectAccess::PUBLISH);
  auto ro = reader.directory(StorageRoot::AUTHORITATIVE, "control");
  auto rw = writer.directory(StorageRoot::AUTHORITATIVE, "control");
  EXPECT_FALSE(rw->capabilities() & Directory::ATOMIC_RENAME);
  EXPECT_THROW(ro->publishFile("STATE", bytes("one"), Directory::PublishMode::CREATE_ONLY), ReadOnlyError);
  EXPECT_THROW(rw->deleteFile("STATE"), ReadOnlyError);
  auto first = rw->publishFile("STATE", bytes("one"), Directory::PublishMode::REPLACE);
  ASSERT_TRUE(first);
  EXPECT_FALSE(rw->publishFile("STATE", bytes("two"), Directory::PublishMode::CREATE_ONLY));
  auto second = rw->publishFile("STATE", bytes("two"), Directory::PublishCondition::match(*first));
  ASSERT_TRUE(second);
  EXPECT_FALSE(rw->publishFile("STATE", bytes("stale"), Directory::PublishCondition::match(*first)));
  EXPECT_TRUE(rw->publishFile("STATE", bytes("three"), Directory::PublishMode::REPLACE));
  auto applied = ro->readPublished("STATE");
  ASSERT_TRUE(applied);
  EXPECT_EQ("three", applied->bytes);
}

TEST(ObjectUploadTest, SmallPutCanAllocateWhileBulkHoldsItsFullBudget) {
  UploadBudget budget(64, 8);
  auto multipart = budget.allocate(56, {});
  std::stop_source stop;
  auto small = std::async(std::launch::async, [&] { return budget.allocate(8, stop.get_token(), true); });
  auto cancel = scope_guard([&] { stop.request_stop(); });
  ASSERT_EQ(std::future_status::ready, small.wait_for(std::chrono::seconds(2)));
  EXPECT_TRUE(small.get());
}

TEST(ObjectUploadTest, CompletedMultipartIsVerifiedWithoutResendingParts) {
  RamObjectStore store;
  RAMDir dir;
  std::string data((8 << 20) + 5, 'a');
  dir.publishFile("source", bytes(data), Directory::PublishMode::CREATE_ONLY);
  auto source = dir.openSource("source");
  UploadBudget onePart(objectUploadPartBytes(data.size())); // Serializes the parts.
  UploadCheck check;
  check.budget = &onePart;
  std::vector<uint64_t> confirmed;
  check.confirmed = [&](uint64_t size) { confirmed.push_back(size); };
  uploadOrReuseObject(store, "file", *source, {}, check);
  EXPECT_EQ((std::vector<uint64_t>{8 << 20, 5}), confirmed);
  store.takeRequests();
  confirmed.clear();
  uploadOrReuseObject(store, "file", *source, {}, check);
  const auto requests = store.takeRequests();
  ASSERT_EQ(1u, requests.size());
  EXPECT_EQ(RamObjectStore::CHECKSUM, requests.front().operation);
  EXPECT_EQ((std::vector<uint64_t>{data.size()}), confirmed);
}

TEST(ObjectUploadTest, ReadsBackOnlySmallObjectsWithoutAChecksum) {
  RamObjectStore store(std::chrono::milliseconds(0), 1000, false);
  RAMDir dir;
  dir.publishFile("small", bytes("small"), Directory::PublishMode::CREATE_ONLY);
  auto small = dir.openSource("small");
  uploadOrReuseObject(store, "small", *small);
  store.takeRequests();
  uploadOrReuseObject(store, "small", *small);
  EXPECT_TRUE(std::ranges::any_of(store.takeRequests(), [](const auto& request) {
    return request.operation == RamObjectStore::WHOLE;
  }));

  dir.publishFile("large", bytes(std::string((8 << 20) + 1, 'x')), Directory::PublishMode::CREATE_ONLY);
  auto large = dir.openSource("large");
  uploadOrReuseObject(store, "large", *large);
  store.takeRequests();
  EXPECT_THROW(uploadOrReuseObject(store, "large", *large), ObjectStoreError);
  EXPECT_FALSE(std::ranges::any_of(store.takeRequests(), [](const auto& request) {
    return request.operation == RamObjectStore::WHOLE;
  }));
}

TEST(ObjectUploadTest, FreshPositionalSourceUsesExactPartExtentsAndNoPreflight) {
  RamObjectStore store;
  for (uint64_t size : {(uint64_t)0, objectSinglePutBytes - 1, objectSinglePutBytes, objectSinglePutBytes + 1,
                      2 * objectSinglePutBytes, 3 * objectSinglePutBytes}) {
    SCOPED_TRACE(size);
    auto key = std::to_string(size);
    std::string data(size, 'x');
    for (size_t i = 0; i < size; i += objectSinglePutBytes) data[i] = (char)('a' + i / objectSinglePutBytes);
    auto hash = XXH3_64bits(data.data(), size);
    std::vector<std::pair<uint64_t, size_t>> reads;
    auto fill = [&](uint64_t offset, std::span<std::byte> dest, std::stop_token) {
      reads.emplace_back(offset, dest.size());
      std::memcpy(dest.data(), data.data() + offset, dest.size());
    };
    createObject(store, key, size, fill, hash);
    auto requests = store.takeRequests();
    EXPECT_TRUE(std::ranges::none_of(requests, [](const auto& request) {
      return request.operation == RamObjectStore::CHECKSUM || request.operation == RamObjectStore::PROBE;
    }));
    if (size <= objectSinglePutBytes) {
      ASSERT_EQ(1u, requests.size());
      EXPECT_EQ(RamObjectStore::PUT, requests[0].operation);
      EXPECT_EQ(size, requests[0].length);
      EXPECT_EQ(size == 0 ? 0u : 1u, reads.size());
    } else {
      auto count = (size + objectSinglePutBytes - 1) / objectSinglePutBytes;
      ASSERT_EQ(count, reads.size());
      ASSERT_EQ(count + 2, requests.size());
      EXPECT_EQ(RamObjectStore::BEGIN_UPLOAD, requests.front().operation);
      EXPECT_EQ(RamObjectStore::COMPLETE_UPLOAD, requests.back().operation);
      auto parts = std::span(requests).subspan(1, count);
      std::ranges::sort(parts, {}, &RamObjectStore::Request::offset);
      for (size_t i = 0; i < count; ++i) {
        auto offset = i * objectSinglePutBytes;
        auto length = std::min<uint64_t>(size - offset, objectSinglePutBytes);
        EXPECT_EQ(std::pair(offset, length), reads[i]);
        EXPECT_EQ(RamObjectStore::PUT_PART, parts[i].operation);
        EXPECT_EQ(i + 1, parts[i].offset);
        EXPECT_EQ(length, parts[i].length);
      }
    }
    auto object = store.getWhole(key, size);
    ASSERT_TRUE(object);
    EXPECT_TRUE(data == object->bytes);
    store.takeRequests();
  }
}

TEST(ObjectUploadTest, PartWidthAndObjectLimits) {
  constexpr uint64_t knee = objectSinglePutBytes * ObjectStore::maxParts;
  for (uint64_t size : {knee - 1, knee, knee + 1, knee + ObjectStore::maxParts, knee + ObjectStore::maxParts + 1,
                        ObjectStore::maxObjectBytes}) {
    SCOPED_TRACE(size);
    auto width = objectUploadPartBytes(size);
    auto count = (size + width - 1) / width;
    EXPECT_LE(count, ObjectStore::maxParts);
    EXPECT_EQ(ObjectStore::maxParts, count);
    EXPECT_GT(size - (count - 1) * width, 0u);
    if (size > knee) {
      EXPECT_GT(size, (width - 1) * ObjectStore::maxParts);
    } else {
      EXPECT_EQ(objectSinglePutBytes, width);
    }
  }
  EXPECT_EQ(549755814u, objectUploadPartBytes(ObjectStore::maxObjectBytes));
  EXPECT_THROW(objectUploadPartBytes(ObjectStore::maxObjectBytes + 1), std::invalid_argument);
  RamObjectStore store;
  EXPECT_THROW(createObject(store, "oversize", ObjectStore::maxObjectBytes + 1, {}, 0), std::invalid_argument);
  EXPECT_TRUE(store.takeRequests().empty());
}

TEST(ObjectUploadTest, FreshUploadRejectsEqualAndUnequalCollisionsAndBadSources) {
  RamObjectStore store;
  for (uint64_t size : {objectSinglePutBytes, objectSinglePutBytes + 1}) {
    SCOPED_TRACE(size);
    auto key = std::to_string(size);
    std::string data(size, 'a');
    auto fill = [&](uint64_t offset, std::span<std::byte> dest, std::stop_token) {
      std::memcpy(dest.data(), data.data() + offset, dest.size());
    };
    auto hash = XXH3_64bits(data.data(), data.size());
    EXPECT_THROW(createObject(store, key, size, fill, hash ^ 1), ObjectStoreError);
    auto requests = store.takeRequests();
    EXPECT_TRUE(std::ranges::none_of(requests, [](const auto& request) {
      return request.operation == RamObjectStore::PUT || request.operation == RamObjectStore::COMPLETE_UPLOAD;
    }));
    EXPECT_FALSE(store.probe(key));
    ASSERT_NO_THROW(createObject(store, key, size, fill, hash));
    for (bool equal : {true, false}) {
      SCOPED_TRACE(equal);
      if (!equal) data.back() = 'b';
      store.takeRequests();
      try {
        createObject(store, key, size, fill, XXH3_64bits(data.data(), data.size()));
        ADD_FAILURE() << "expected a definite name conflict";
      } catch (const ObjectStoreError& e) { EXPECT_EQ(ObjectStoreError::Kind::VERSION_CHANGED, e.kind()); }
      EXPECT_TRUE(std::ranges::none_of(store.takeRequests(), [](const auto& request) {
        return request.operation == RamObjectStore::CHECKSUM || request.operation == RamObjectStore::WHOLE;
      }));
      auto stored = store.getWhole(key, size);
      ASSERT_TRUE(stored);
      EXPECT_EQ('a', stored->bytes.back());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Transport, ObjectStoreWriteTest,
    testing::Values(Backend::RAM, Backend::VERSITY, Backend::REAL_S3), [](const auto& info) {
      switch (info.param) {
      case Backend::RAM: return "RAM";
      case Backend::VERSITY: return "Versity";
      case Backend::REAL_S3: return "RealS3";
      }
      std::terminate();
    });

} // namespace
} // namespace luxir::test
