// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "BucketTestUtils.h"
#include "luxir/server/BucketSyncer.h"
#include "CollectionHelper.h"
#include "LocalReq.h"
#include "SchemaBuilder.h"
#include <cstdlib>

namespace luxir::test::bucket_test {

std::optional<std::string> readObjectRanges(ObjectStore& store, std::string_view key) {
  class RangeDone final : public ObjectStore::Completion {
    std::promise<std::exception_ptr> done;
  public:
    std::future<std::exception_ptr> result() { return done.get_future(); }
    void complete(std::exception_ptr error) noexcept override {
      auto notify = std::move(done);
      delete this;
      notify.set_value(std::move(error));
    }
  };
  auto found = store.probe(key);
  if (!found) return {};
  std::string bytes(found->size, '\0');
  auto width = store.rangeShape().maxBytes;
  for (uint64_t offset = 0; offset < found->size;) {
    auto count = width ? std::min(width, found->size - offset) : found->size - offset;
    auto done = std::make_unique<RangeDone>();
    auto result = done->result();
    store.getRange({key, found->version, found->size, {offset, count, bytes.data() + offset}},
                   std::move(done));
    if (auto error = result.get()) std::rethrow_exception(error);
    offset += count;
  }
  return bytes;
}

std::string env(const char* key) {
  auto* value = std::getenv(key);
  return value ? value : "";
}

bool inSync(LuxirNode& node) {
  return poll([&] { return node.getBucketSyncer()->status().state == "in sync"; });
}

S3Options testS3Options() {
  S3Options options;
  options.endpoint = env("LUXIR_TEST_S3_ENDPOINT");
  options.bucket = env("LUXIR_TEST_S3_BUCKET");
  options.pathStyle = true;
  if (auto region = env("AWS_REGION"); !region.empty()) options.region = region;
  return options;
}

bool versityConfigured() {
  return !env("LUXIR_TEST_S3_ENDPOINT").empty() && !env("LUXIR_TEST_S3_BUCKET").empty() &&
         !env("AWS_ACCESS_KEY_ID").empty() && !env("AWS_SECRET_ACCESS_KEY").empty();
}

LuxirConfig writerConfig(const std::filesystem::path& path, std::string prefix, bool s3, int64_t interval) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path;
  config.bucket_sync.interval_ms = interval;
  config.bucket_sync.options = {{"bucket", "fixture"}, {"prefix", std::move(prefix)}};
  if (s3) {
    auto options = testS3Options();
    config.bucket_sync.options["bucket"] = options.bucket;
    config.bucket_sync.options["endpoint"] = options.endpoint;
    config.bucket_sync.options["region"] = options.region;
    config.bucket_sync.options["path-style"] = "true";
  }
  return config;
}

LuxirConfig readerConfig(const LuxirConfig& writer, bool s3) {
  LuxirConfig config;
  config.read_only = true;
  config.store.backend = s3 ? "s3" : "bucket_sync_ram";
  config.store.layers = {"cache"};
  config.store.options["cache"]["bytes"] = "32MiB";
  if (s3) config.store.options["s3"] = writer.bucket_sync.options;
  else config.store.options["bucket_sync_ram"]["prefix"] = writer.bucket_sync.options.at("prefix");
  return config;
}

LuxirConfig directWriterConfig(const std::filesystem::path& scratch, std::string prefix, std::string endpoint) {
  auto config = readerConfig(writerConfig(scratch, std::move(prefix), true), true);
  config.read_only = false;
  config.node.id = "direct-fixture";
  config.store.data_dir = scratch;
  config.store.options["s3"]["endpoint"] = std::move(endpoint);
  config.store.options["s3"]["write"] = "true";
  return config;
}

std::vector<std::pair<std::string, std::string>> searchRows(LuxirNode& node) {
  auto req = localReq(node.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("text_w", "needle").fields({"id", "title_s"}).limit(-1);
  req->execute(-2);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  std::vector<std::pair<std::string, std::string>> rows;
  for (const auto& doc : req->getAllDocs()) {
    auto* id = find(doc, "id");
    auto* title = find(doc, "title_s");
    if (id && title) rows.emplace_back(std::get<std::string>(*id), std::get<std::string>(*title));
  }
  std::ranges::sort(rows);
  return rows;
}

void largeStoredSchema(LuxirNode& node) {
  SchemaBuilder schema;
  for (std::string_view name : {"_body_", "_notes_"}) {
    schema.storedResource(name).max_docs_per_chunk = 1;
    auto& field = schema.field(name == "_body_" ? "body_text" : "notes_text");
    field.type = api::FieldDef::FieldClass::TEXT;
    field.index = api::FieldDef::IndexMode::NONE;
    field.stored = true;
    field.stored_resource = name;
  }
  schema.set(*node.getCollection("main"));
}

IndexResult largeStoredBatch(LuxirNode& node, int first, int count, bool commit, bool withNotes) {
  CollectionHelper::UpdateBuilder update;
  uint32_t state = first + 1;
  for (int i = first; i < first + count; ++i) {
    std::string data(256 << 10, ' ');
    for (auto& c : data) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      c = (char)('a' + state % 26);
    }
    auto doc = flatdoc("id", std::to_string(i), "text_w", "needle", "title_s", std::to_string(i), "body_text", data);
    if (withNotes) doc.push_back({"notes_text", std::move(data)});
    update.add(doc);
  }
  if (commit) update.commit();
  return CollectionHelper(node).submit(update);
}

bool add(LuxirNode& node, std::string id) {
  return CollectionHelper(node).index(flatdoc("id", id, "text_w", "needle thread", "title_s", "stored " + id),
                                      UpdateMessage::COMMIT).success;
}

std::vector<std::string> objects(ObjectStore& store, std::string_view prefix) {
  std::vector<std::string> result;
  std::optional<std::string> token;
  do {
    auto page = store.list(prefix, 0, token);
    for (auto& object : page.objects) result.push_back(std::move(object.key));
    token = std::move(page.next);
  } while (token);
  return result;
}

void clean(ObjectStore& store, std::string_view prefix) {
  try { for (const auto& object : objects(store, prefix)) store.remove(object); }
  catch (const std::exception& error) { ADD_FAILURE() << error.what(); }
}

} // namespace luxir::test::bucket_test
