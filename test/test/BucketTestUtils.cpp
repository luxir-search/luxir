// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "BucketTestUtils.h"
#include "luxir/server/BucketSyncer.h"
#include "luxir/reader/SegmentCore.h"
#include "CollectionHelper.h"
#include "LocalReq.h"
#include "SchemaBuilder.h"
#include <cstdlib>

namespace luxir::test::bucket_test {

namespace {

uint32_t nextRandom(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

std::string storedPayload(size_t bytes, uint32_t& state) {
  std::string data(bytes, ' ');
  for (auto& c : data) c = (char)('a' + nextRandom(state) % 26);
  return data;
}

// A discrete Zipf distribution, sampled from a fixed table so corpus generation
// spends its time on strings. Ranks 1 through 8 are common in almost every row.
struct ZipfText {
  std::array<uint16_t, 1 << 16> ranks;
  std::vector<std::string> words = {"the ", "of ", "and ", "to ", "in ", "a ", "is ", "that "};

  ZipfText() {
    double total = 0;
    for (size_t i = 0; i < 4096; ++i) {
      total += 1.0 / (i + 1);
      if (i >= words.size()) words.push_back("word" + std::to_string(i) + ' ');
    }
    size_t next = 0;
    double mass = 0;
    for (size_t i = 0; i < words.size(); ++i) {
      mass += 1.0 / (i + 1);
      auto end = i + 1 == words.size() ? ranks.size() : (size_t)(ranks.size() * mass / total);
      std::fill(ranks.begin() + next, ranks.begin() + end, (uint16_t)i);
      next = end;
    }
  }

  std::string row(uint32_t& state) const {
    auto count = 512 + nextRandom(state) % 6913;
    std::string text;
    text.reserve(count * 6);
    for (uint32_t i = 0; i < count; ++i) text += words[ranks[nextRandom(state) & (ranks.size() - 1)]];
    return text;
  }
};

std::string_view partGroup(PartKind kind) {
  switch (kind) {
    case PartKind::TERM_BLOCKS: case PartKind::TERM_OFFSETS: case PartKind::TERM_TRIE: case PartKind::TERM_GUIDE:
      return "terms";
    case PartKind::DOCS: case PartKind::DOCS_BITMAP: case PartKind::NORMS: return "postings";
    case PartKind::POSITIONS: return "positions";
    case PartKind::STORED: case PartKind::STORED_INDEX: return "stored";
    case PartKind::VECTORS: case PartKind::VECTOR_LISTS: return "vectors";
    case PartKind::COLUMN: case PartKind::COLUMN_INDEX: case PartKind::POINTS: case PartKind::POINTS_INDEX:
      return "columns";
    default: return "metadata";
  }
}

} // namespace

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
  return poll([&] { return node.getBucketSyncer()->status().state == "in sync"; }, 60s);
}

S3Options testS3Options() {
  S3Options options;
  options.endpoint = env("LUXIR_TEST_S3_ENDPOINT");
  options.bucket = env("LUXIR_TEST_S3_BUCKET");
  options.pathStyle = env("LUXIR_TEST_S3_PATH_STYLE") != "false";
  options.caFile = env("LUXIR_TEST_S3_CA_FILE");
  if (auto region = env("AWS_REGION"); !region.empty()) options.region = region;
  return options;
}

bool versityConfigured() {
  return !env("LUXIR_TEST_S3_ENDPOINT").empty() && !env("LUXIR_TEST_S3_BUCKET").empty() &&
         !env("AWS_ACCESS_KEY_ID").empty() && !env("AWS_SECRET_ACCESS_KEY").empty();
}

bool proxyOrigin() {
  auto options = testS3Options();
  return options.endpoint.starts_with("http://") && options.pathStyle;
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
    config.bucket_sync.options["path-style"] = options.pathStyle ? "true" : "false";
    config.bucket_sync.options["ca-file"] = options.caFile;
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
    auto data = storedPayload(256 << 10, state);
    auto doc = flatdoc("id", std::to_string(i), "text_w", "needle", "title_s", std::to_string(i), "body_text", data);
    if (withNotes) doc.push_back({"notes_text", std::move(data)});
    update.add(doc);
  }
  if (commit) update.commit();
  return CollectionHelper(node).submit(update);
}

void buildMergeCorpus(LuxirNode& node, MergeCorpus corpus, int extraTerms, std::string_view collection, bool sorted) {
  CollectionHelper helper(node, collection);
  bool small = corpus == MergeCorpus::SMALL;
  bool postings = corpus == MergeCorpus::POSTINGS;
  SchemaBuilder schema;
  if (!postings) {
    schema.storedResource("_body_").max_docs_per_chunk = 1;
    auto& body = schema.field("body_text");
    body.type = api::FieldDef::FieldClass::TEXT;
    body.index = api::FieldDef::IndexMode::NONE;
    body.stored = true;
    body.stored_resource = "_body_";
  }
  auto& text = schema.field("phrase_text");
  text.type = api::FieldDef::FieldClass::TEXT;
  text.index_options = api::FieldDef::IndexOptions::POSITIONS;
  text.stored = false;
  auto& rank = schema.field("rank_i");
  rank.type = api::FieldDef::FieldClass::INT;
  rank.column = true;
  auto& tag = schema.field("tag_s");
  tag.type = api::FieldDef::FieldClass::STRING;
  tag.column = true;
  auto& vector = schema.field("cold_v");
  vector.type = api::FieldDef::FieldClass::VECTOR;
  vector.column = true;
  vector.metric = api::VectorMetric::L2;
  vector.dims = 3;
  if (sorted) schema.indexSort("rank_i");
  schema.set(helper.collection());

  static const ZipfText zipf;
  uint32_t random = 20261220;
  int segments = small ? 3 : 8;
  int rows = small ? 8 : postings ? 768 : 24;
  int termsPerRow = (corpus == MergeCorpus::STORED ? 48000 : extraTerms) / rows;
  for (int seg = 0; seg < segments; ++seg) {
    CollectionHelper::UpdateBuilder update;
    for (int row = 0; row < rows; ++row) {
      int id = seg * rows + row;
      auto stored = storedPayload(postings ? 0 : small ? 256 : 896 << 10, random);
      std::string words = postings ? zipf.row(random) : id % 2 ? "cold other merge" : "cold merge";
      if (!seg) {
        for (int term = 0; term < termsPerRow; ++term) {
          words.push_back(' ');
          for (int letter = 0; letter < 96; ++letter) words.push_back((char)('a' + nextRandom(random) % 26));
        }
      }
      auto doc = flatdoc("id", std::to_string(id), "phrase_text", std::move(words), "rank_i", id,
                         "tag_s", std::to_string(id % 3), "cold_v", std::vector<float>{(float)id, 1, 2});
      if (!postings) doc.push_back({"body_text", std::move(stored)});
      update.add(doc);
    }
    auto result = helper.submit(update.commit());
    ASSERT_TRUE(result.success) << result.error_message;
  }
}

IndexResult forceMerge(LuxirNode& node, std::string_view collection) {
  CollectionHelper::UpdateBuilder update;
  return CollectionHelper(node, collection).submit(update.commit(true, 1));
}

InputInventory inputInventory(LuxirNode& writer, std::string_view bucket, std::string_view prefix,
                              std::string_view collection) {
  auto& snapshots = writer.getCollection(collection)->getShard()->getSnapshots();
  auto root = snapshots.snapshot();
  InputInventory out;
  out.tree = std::format("/{}/{}t/t0/i/{}/", bucket, prefix, root->id.incarnation);
  for (const auto& f : root->files) {
    auto kind = f.name == root->schema->file.name ? "schema" : "other";
    if (out.files.emplace(f.name, InputInventory::File{f.size, kind}).second) out.bytes += f.size;
  }
  auto reader = snapshots.readers.getReader();
  for (auto& seg : reader->segments()) {
    auto& core = seg.segmentCore();
    std::map<uint32_t, std::map<std::string_view, uint64_t>> parts;
    core.listParts([](auto, auto) { return true; }, [&](const SegmentCore::ListedPart& part) {
      auto group = partGroup(part.kind);
      parts[part.slice.location.filenum()][group] += part.slice.bytes;
      if ((part.kind == PartKind::TERM_BLOCKS || part.kind == PartKind::POSITIONS || part.kind == PartKind::DOCS)
          && part.slice.bytes > out.largestRun) {
        out.largestRun = part.slice.bytes;
        out.largestKind = group;
      }
    });
    core.forEachBaseFile([&](uint32_t number, uint64_t) {
      auto& amounts = parts.at(number);
      auto group = std::ranges::max_element(amounts, {}, [](const auto& entry) { return entry.second; })->first;
      out.files.at(Postings::getIndexFileName(core.segmentName(), number)).kind =
          std::string(number == Postings::PRIMARY_FILE ? "primary/" : "spill/") + std::string(group);
    });
  }
  return out;
}

InputReads inputReads(const InputInventory& inputs, std::span<const S3FaultProxy::Request> requests) {
  InputReads out;
  std::map<std::string_view, std::vector<std::pair<uint64_t, uint64_t>>> spans;
  for (const auto& [_, f] : inputs.files) out.kinds[f.kind].inputBytes += f.bytes;
  out.total.inputBytes = inputs.bytes;
  for (const auto& req : requests) {
    auto path = std::string_view(req.path);
    auto file = path.starts_with(inputs.tree) ? path.substr(inputs.tree.size()) : std::string_view();
    if (req.method == "HEAD") ++out.heads;
    auto input = inputs.files.find(file);
    if (input == inputs.files.end()) {
      if (req.method == "PUT") {
        if (file.starts_with(Postings::PREFIX_FNAME)) ++out.outputPuts;
        else ++out.controlPuts;
      }
      continue;
    }
    if (req.method != "GET") continue;
    if (req.upstreamStatus != 206 && req.upstreamStatus != 200) {
      ++out.incompleteGets;
      continue;
    }
    auto bytes = req.range ? req.range->length : input->second.bytes;
    auto offset = req.range ? req.range->offset : 0;
    EXPECT_LE(offset + bytes, input->second.bytes);
    spans[file].emplace_back(offset, offset + bytes);
    auto bin = bytes <= 64 * 1024 ? 0 : bytes <= 256 * 1024 ? 1 : bytes <= 1024 * 1024 ? 2 : 3;
    auto& kind = out.kinds[input->second.kind];
    ++kind.sizes[bin];
    kind.getBytes += bytes;
    ++out.total.sizes[bin];
    out.total.getBytes += bytes;
  }
  uint64_t unique = 0;
  for (auto& [_, intervals] : spans) {
    std::ranges::sort(intervals);
    uint64_t end = 0;
    for (const auto& [first, last] : intervals) {
      if (last > end) unique += last - std::max(first, end);
      end = std::max(end, last);
    }
  }
  out.repeatedBytes = out.total.getBytes - unique;
  return out;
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
