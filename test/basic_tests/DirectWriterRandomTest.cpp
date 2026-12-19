// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/server/Stats.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/store/object/S3List.h"
#include "test/ColdMergeFixture.h"
#include "test/CollectionHelper.h"
#include "test/NestedTestData.h"
#include "test/QueryBuild.h"
#include "test/S3TestAccess.h"
#include "test/SchemaBuilder.h"

#include <iostream>
#include <random>
#include <set>

namespace luxir::test {
namespace {

using namespace bucket_test;
using Mode = LuxirNode::Mode;
using Builder = CollectionHelper::UpdateBuilder;

constexpr int64_t retentionMs = 30'000; // On the test clock, which only the test advances.

void randomSchema(LuxirNode& node) {
  SchemaBuilder schema;
  using Type = api::FieldDef::FieldClass;
  schema.storedResource("_body_").max_docs_per_chunk = 1;
  auto& body = schema.field("body_text");
  body.type = Type::TEXT;
  body.index = api::FieldDef::IndexMode::NONE;
  body.stored = true;
  body.stored_resource = "_body_";
  auto& phrase = schema.field("phrase_text");
  phrase.type = Type::TEXT;
  phrase.index_options = api::FieldDef::IndexOptions::POSITIONS;
  auto& rank = schema.field("rank_i");
  rank.type = Type::INT;
  rank.column = true;
  auto& tag = schema.field("tag_s");
  tag.type = Type::STRING;
  tag.column = true;
  tag.stored = true;
  auto& vector = schema.field("value_v");
  vector.type = Type::VECTOR;
  vector.column = true;
  vector.metric = api::VectorMetric::L2;
  vector.dims = 3;
  schema.field("items").type = Type::NESTED;
  schema.field("items.color").type = Type::STRING;
  schema.set(CollectionHelper(node).collection());
}

enum class View { ALL, PHRASE, NUMERIC, STRING, KNN, NESTED, TAG };

struct SearchResult {
  int64_t found;
  std::vector<Doc> docs;
  std::string error = {};
};

std::string idOf(const Doc& doc) {
  auto* id = find(doc, "id");
  return id ? std::get<std::string>(*id) : std::string();
}

SearchResult search(LuxirNode& node, View view, std::string_view tag = {}) {
  auto req = localReq(node.getSearchEngine());
  auto& top = req->collection("main").topDocs().fields({"id"}).countLimit().limit(-1);
  switch (view) {
    case View::ALL: top.fields({"body_text", "tag_s"}); break;
    case View::PHRASE: top.phraseQuery("phrase_text", {"cold", "merge"}); break;
    case View::NUMERIC: qb::sort(top, "rank_i", qb::DESC); break;
    case View::STRING: qb::sort(top, "tag_s", qb::ASC); break;
    case View::KNN:
      top.rawQuery() = qb::knn(top.mr(), "value_v", {0.25f, 1, 2}, 7, 0, true);
      top.limit(7).getScores();
      break;
    case View::NESTED: top.exprQuery("items.color:blue"); break;
    case View::TAG: top.matchQuery("tag_s", tag); break;
  }
  if (view != View::KNN) qb::sort(top, "id", qb::ASC);
  req->execute(-2);
  if (!req->ok()) return {0, {}, req->errorCode() + ' ' + req->errorMsg()};
  return {req->getMatchCount(), req->getAllDocs()};
}

void compare(const SearchResult& expected, const SearchResult& actual) {
  ASSERT_TRUE(expected.error.empty()) << "FS: " << expected.error;
  ASSERT_TRUE(actual.error.empty()) << "bucket: " << actual.error;
  ASSERT_EQ(expected.found, actual.found);
  ASSERT_EQ(expected.docs.size(), actual.docs.size());
  for (size_t i = 0; i < expected.docs.size(); ++i) {
    ASSERT_TRUE(docEquals(expected.docs[i], actual.docs[i]))
        << "row " << i << " expected id " << idOf(expected.docs[i]) << " actual id " << idOf(actual.docs[i]);
  }
}

std::shared_ptr<IndexWriter> indexOf(LuxirNode& node) {
  return node.getCollection("main")->getShard()->requireIndexWriter();
}

void refresh(LuxirNode& node) {
  node.collections().refreshSharedStorage(node.getControlExecutor()).get();
}

// A poll that meets a publication in flight (a background merge) observes nothing. A serving node polls again.
void observe(LuxirNode& writer) {
  auto shard = writer.getCollection("main")->getShard();
  auto observations = [&] { return shard->getReaderManager().freshnessStats().observations; };
  ASSERT_TRUE(poll([&, before = observations()] { refresh(writer); return observations() > before; }));
}

// A drained writer holds no scratch, reservation or upload capacity, and no merge failed. Returns its staged merges.
uint64_t checkIdle(LuxirNode& writer) {
  auto index = indexOf(writer);
  index->testDrain();
  auto failure = index->testLastMergeFailure();
  EXPECT_FALSE(failure) << failure->phase << ' ' << failure->message;
  auto stage = writer.collections().objectMergeStageStats().value();
  EXPECT_EQ(0u, stage.reserved_bytes);
  EXPECT_EQ(0u, stage.failures + stage.mismatches + stage.cleanup_errors);
  EXPECT_TRUE(std::filesystem::is_empty(index->dir.privateTemps));
  api::StatsResponse stats;
  std::pmr::monotonic_buffer_resource memory;
  gatherStats(writer, {}, stats, memory);
  EXPECT_EQ(0u, stats.object_upload_tail_bytes);
  EXPECT_EQ(0u, stats.object_upload_flight_bytes);
  EXPECT_EQ(0, writer.getIndexRamBudget().pendingMergeDemandBytes());
  return stage.staged;
}

// A Begin whose reply was lost leaves an empty upload, which the bucket's lifecycle rule aborts in production.
void abortLostBegins(ColdMergeBucket& bucket) {
  auto trace = bucket.proxy.trace();
  for (const auto& begin : trace) {
    if (!begin.lostReply || begin.initiatedId.empty()) continue;
    auto used = [&](const auto& request) { return request.uploadId == s3::encode(begin.initiatedId); };
    EXPECT_TRUE(std::ranges::none_of(trace, used)) << begin.path;
    bucket.origin.abortUpload({begin.path.substr(bucket.options.bucket.size() + 2), begin.initiatedId});
  }
}

// Once the retention window has passed, the bucket holds the current commit and nothing else.
void checkBucket(ColdMergeBucket& bucket, LuxirNode& writer, CleanupTime& time) {
  auto index = indexOf(writer);
  time.advance(retentionMs);
  index->snapshots.expire();
  auto current = index->snapshots.snapshot();
  auto tree = "t/t0/i/" + current->id.incarnation + '/';
  std::set<std::string> expected = {"LAYOUT", std::string(ObjectDirFactory::writerReservation), "t/t0/CATALOG",
      tree + "STATE", tree + current->manifestName()};
  for (const auto& file : current->files) expected.insert(tree + file.name);
  std::vector<std::string> keys;
  // Retirement is queued.
  poll([&] { return (keys = objects(bucket.origin, bucket.prefix)).size() <= expected.size(); });
  for (auto& key : keys) key.erase(0, bucket.prefix.size());
  EXPECT_EQ(std::vector<std::string>(expected.begin(), expected.end()), keys);
  EXPECT_TRUE(S3TestAccess::noMultipartUploads(bucket.origin, bucket.prefix));
}

// One failure of one request, which a writer rides out without an error: its S3 client repeats a refused request,
// and a write whose reply was lost is repeated and then found to be in place.
struct Transient {
  const char* name;
  S3FaultProxy::Fault fault;
  S3FaultProxy::Match match; // Unused when `put` selects the request.
  std::string_view put = {}; // The first letters of a PUT's file name.
  int armed = 0;
  int met = 0; // Armed failures that a request ran into.
};

constexpr size_t multipartTransients = 6; // The last entries, which only the upload of a large row can meet.

std::vector<Transient> transients() {
  using enum S3FaultProxy::Fault;
  return {
      {"503 on a ranged GET", UNAVAILABLE, {.method = "GET", .ranged = true}},
      {"503 on a single PUT", UNAVAILABLE, {.method = "PUT", .partNumber = 0}},
      {"lost reply to a segment PUT", LOSE_REPLY, {}, "s"}, // The schema file shares the first letter.
      {"lost reply to a manifest PUT", LOSE_REPLY, {}, Manifest::kPrefix},
      {"lost reply to the STATE write", LOSE_REPLY, {}, "STATE"},
      {"503 on a part PUT", UNAVAILABLE, {.method = "PUT", .partNumber = 1}},
      {"429 on Begin", THROTTLED, {.method = "POST", .uploads = true}},
      {"503 on Begin", UNAVAILABLE, {.method = "POST", .uploads = true}},
      // The repeated Begin opens a second upload, and the first stays empty (see abortLostBegins).
      {"lost reply to Begin", LOSE_REPLY, {.method = "POST", .uploads = true}},
      {"503 on Complete", UNAVAILABLE, {.method = "POST", .uploads = false}},
      {"lost reply to Complete", LOSE_REPLY, {.method = "POST", .uploads = false}}};
}

enum class Op { ADD, OVERWRITE, DELETE_ID, DELETE_QUERY, COMMIT, WAIT, MERGE, REOPEN, TAKEOVER, LARGE };

// The same seeded operations go to a direct bucket writer and to a local one, and every commit and reopen must
// leave both answering alike. --gtest_random_seed or LUXIR_DIRECT_RANDOM_SEED picks the sequence, and
// LUXIR_DIRECT_RANDOM_OPS its length (a soak). With transient errors the operations are the same, and every
// few steps the proxy fails one request of the bucket side.
void randomDifferential(bool transientErrors) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (transientErrors && !proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  auto seedEnv = env("LUXIR_DIRECT_RANDOM_SEED"), opsEnv = env("LUXIR_DIRECT_RANDOM_OPS");
  uint64_t seed = seedEnv.empty() ? LuxirTest::global_random_seed : std::stoull(seedEnv);
  std::array deck = {Op::ADD, Op::ADD, Op::ADD, Op::ADD, Op::ADD, Op::OVERWRITE, Op::DELETE_ID,
      Op::DELETE_QUERY, Op::COMMIT, Op::WAIT, Op::MERGE, Op::REOPEN, Op::TAKEOVER, Op::LARGE};
  size_t ops = opsEnv.empty() ? (size_t)LuxirTest::scaleTestWork(2 * deck.size()) : std::stoull(opsEnv);
  auto run = std::format("LUXIR_DIRECT_RANDOM_SEED={} LUXIR_DIRECT_RANDOM_OPS={}", seed, ops);
  std::cout << run << std::endl;
  SCOPED_TRACE(run);
  std::mt19937_64 rng(seed), faultRng(~seed); // Separate, so that both variants run the same operations.
  ColdMergeBucket bucket;
  CleanupTime time;
  Temp localScratch;
  LuxirConfig fs;
  fs.store.backend = "fs";
  fs.store.data_dir = localScratch.path;
  fs.index.merge_factor = 3;
  fs.index.max_inverter_ram_mb = 1;
  LuxirNode local(fs, Mode::PULL);
  auto open = [&](const Temp& scratch) {
    auto config = bucket.config(scratch, 24 * MiB, 96 * MiB);
    config.index.merge_factor = fs.index.merge_factor;
    config.index.max_inverter_ram_mb = fs.index.max_inverter_ram_mb;
    config.store.retention_ms = retentionMs;
    return std::make_unique<LuxirNode>(config, Mode::PULL, time.clock());
  };
  auto scratch = std::make_unique<Temp>();
  auto writer = open(*scratch);
  randomSchema(local);
  randomSchema(*writer);

  int commits = 0, uniqueId = 0, serial = 0;
  std::vector<std::string> ids; // Live at the last check.
  bool dirty = false;
  uint64_t staged = 0;
  auto faults = transients();
  Transient* waiting = nullptr; // The armed failure, until a request meets it. There is one at a time.
  size_t armedAt = 0, nextFault = 0;
  std::string lastMet = "none";
  auto settle = [&] {
    if (!waiting || bucket.proxy.pending()) return;
    lastMet = std::format("{} (armed at step {})", waiting->name, armedAt);
    ++std::exchange(waiting, nullptr)->met;
  };
  auto both = [&](Builder& request) {
    for (auto* node : {&local, writer.get()}) {
      SCOPED_TRACE(node == &local ? "FS" : "bucket");
      auto result = CollectionHelper(*node).submit(request);
      ASSERT_TRUE(result.success) << result.error_code << ' ' << result.error_message;
      ASSERT_EQ(0, result.total_errors);
    }
  };
  auto check = [&](bool independent) {
    std::unique_ptr<LuxirNode> reader;
    if (independent) {
      auto config = readerConfig(writerConfig({}, bucket.prefix, true), true);
      config.store.options["s3"]["endpoint"] = bucket.endpoint();
      config.store.retention_ms = retentionMs;
      reader = std::make_unique<LuxirNode>(config, Mode::PULL, time.clock());
    }
    for (auto view : {View::ALL, View::PHRASE, View::NUMERIC, View::STRING, View::KNN, View::NESTED}) {
      SCOPED_TRACE((int)view);
      auto expected = search(local, view);
      ASSERT_NO_FATAL_FAILURE(compare(expected, search(*writer, view)));
      if (reader) {
        ASSERT_NO_FATAL_FAILURE(compare(expected, search(*reader, view)));
      }
      if (view == View::ALL) {
        ASSERT_EQ(expected.found, (int64_t)expected.docs.size());
        ids.clear();
        for (const auto& doc : expected.docs) ids.push_back(idOf(doc));
      }
    }
  };
  auto commit = [&](bool wait, uint32_t target = 0) {
    Builder request;
    ASSERT_NO_FATAL_FAILURE(both(request.commit(wait, target)));
    dirty = false;
    ASSERT_NO_FATAL_FAILURE(check(++commits % 4 == 1));
  };
  auto reopen = [&](bool takeover) {
    // The local writer stays open, so the bucket writer may not lose uncommitted work here.
    if (dirty) {
      ASSERT_NO_FATAL_FAILURE(commit(false));
    }
    staged += checkIdle(*writer);
    auto freshScratch = std::make_unique<Temp>();
    if (takeover) {
      auto next = open(*freshScratch);
      auto old = indexOf(*writer);
      refresh(*writer);
      ASSERT_TRUE(old->isClosed());
      old.reset();
      writer = std::move(next);
    } else {
      writer.reset();
      writer = open(*freshScratch);
    }
    scratch = std::move(freshScratch);
    ASSERT_NO_FATAL_FAILURE(check(true));
  };

  for (size_t step = 0; step < ops; ++step) {
    size_t card = step % deck.size();
    if (!card) std::shuffle(deck.begin(), deck.end(), rng);
    auto op = deck[card];
    bool large = op == Op::LARGE && (step / deck.size()) % 5 == 0; // Otherwise the card is one more add.
    // Old commits retire while the operations run. The refresh stands in for the serving node's poll.
    time.advance((int64_t)(rng() % retentionMs));
    ASSERT_NO_FATAL_FAILURE(observe(*writer));
    settle();
    if (transientErrors && !waiting && (large || step >= nextFault)) {
      size_t general = faults.size() - multipartTransients;
      waiting = &faults[large ? general + faultRng() % multipartTransients : faultRng() % general];
      if (waiting->put.empty()) bucket.proxy.next(waiting->match, waiting->fault);
      else bucket.proxy.nextPut(waiting->put, waiting->fault);
      ++waiting->armed;
      armedAt = step;
      nextFault = step + 1 + faultRng() % 5;
    }
    SCOPED_TRACE(std::format("step {} op {}, armed failure: {}, last met: {}", step, (int)op,
        waiting ? waiting->name : "none", lastMet));
    if (op == Op::COMMIT || op == Op::WAIT || op == Op::MERGE) {
      ASSERT_NO_FATAL_FAILURE(commit(op != Op::COMMIT, op == Op::MERGE ? 1 + rng() % 3 : 0));
    } else if (op == Op::REOPEN || op == Op::TAKEOVER) {
      ASSERT_NO_FATAL_FAILURE(reopen(op == Op::TAKEOVER));
    } else {
      Builder request;
      if (op == Op::DELETE_QUERY) {
        // There is no delete-by-query update. Compare both searches, then remove the matched ids.
        auto tag = std::to_string(rng() % 7);
        auto found = search(local, View::TAG, tag);
        ASSERT_NO_FATAL_FAILURE(compare(found, search(*writer, View::TAG, tag)));
        for (const auto& doc : found.docs) request.remove(idOf(doc));
      } else if (op == Op::DELETE_ID && !ids.empty()) {
        request.remove(ids[rng() % ids.size()]);
      } else {
        int count = large || op == Op::OVERWRITE ? 1 : 1 + rng() % 20;
        for (int row = 0; row < count; ++row) {
          auto id = large ? "oversize" : op == Op::OVERWRITE && !ids.empty() ?
              ids[rng() % ids.size()] : std::to_string(++uniqueId);
          int value = ++serial;
          if (!large && value % 9 == 0) {
            nested_test::add(request, std::format(R"({{"id":"{}","body_text":"nested {}","tag_s":"{}","rank_i":{},"items":[{{"color":"blue"}},{{"color":"red"}}]}})",
                id, value, value % 7, value % 13));
            continue;
          }
          std::string body(large ? 9 * MiB : 16 + rng() % 1200, ' ');
          for (auto& c : body) c = (char)(' ' + rng() % 95);
          request.add(flatdoc("id", id, "body_text", std::move(body),
              "phrase_text", value % 3 ? "cold merge" : "cold other merge", "rank_i", (int64_t)(rng() % 13),
              "tag_s", std::to_string(rng() % 7), "value_v", std::vector<float>{(float)value, 1, 2}));
        }
      }
      ASSERT_NO_FATAL_FAILURE(both(request));
      dirty = true;
      if (large) {
        ASSERT_NO_FATAL_FAILURE(commit(true));
        Builder remove;
        ASSERT_NO_FATAL_FAILURE(both(remove.remove("oversize")));
        dirty = true;
      }
    }
    ASSERT_FALSE(writer->getCollection("main")->isFailed());
    ASSERT_FALSE(indexOf(*writer)->isClosed());
  }
  ASSERT_NO_FATAL_FAILURE(commit(true, 1));
  staged += checkIdle(*writer);
  abortLostBegins(bucket);
  ASSERT_NO_FATAL_FAILURE(checkBucket(bucket, *writer, time));
  if (ops >= 2 * deck.size()) {
    // Two decks are certain to have uploaded the large row in parts, and all but certain to have merged.
    EXPECT_GT(staged, 0u);
    auto part = [](const auto& request) { return request.partNumber && request.upstreamStatus == 200; };
    EXPECT_TRUE(!proxyOrigin() || std::ranges::any_of(bucket.proxy.trace(), part));
  }
  if (!transientErrors) return;
  settle();
  int met = 0;
  std::string summary = "transient errors, armed/met:";
  for (const auto& fault : faults) {
    summary += std::format(" [{}] {}/{}", fault.name, fault.armed, fault.met);
    met += fault.met;
  }
  std::cout << summary << std::endl;
  if (ops >= 2 * deck.size()) {
    EXPECT_GE(met, 3); // A run that injects nothing proves nothing.
  }
}

TEST(DirectWriterTest, VersityRandomDifferential) { randomDifferential(false); }

TEST(DirectWriterTest, VersityRandomDifferentialWithTransientErrors) { randomDifferential(true); }

} // namespace
} // namespace luxir::test
