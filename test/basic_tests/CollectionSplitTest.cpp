// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <set>
#include <gtest/gtest.h>
#include <format>
#include <memory_resource>
#include <xxhash.h>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <thread>
#include "luxir/api/luxir_types.hpp"
#include "luxir/server/HttpServer.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/HttpReq.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/StorageTestUtils.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

std::vector<std::string> idsOf(LuxirNode& node, std::string_view collection) {
  auto request = localReq(node.getSearchEngine());
  request->collection(std::string(collection)).topDocs("q").allQuery().fields({"id"}).limit(-1);
  request->execute();
  std::vector<std::string> ids;
  for (const auto& doc : request->getDocs()) {
    if (auto* value = find(doc, "id")) ids.push_back(std::get<std::string>(*value));
  }
  std::ranges::sort(ids);
  return ids;
}

class CollectionSplitTest : public LuxirTest {
protected:
  LuxirNode node;
  CollectionHelper big{node, "big"};
  std::vector<std::string> all;

  // Four committed segments of 4, 3, 2 and 1 documents.
  void SetUp() override {
    int next = 0;
    for (int size : {4, 3, 2, 1}) {
      std::vector<Doc> docs;
      for (int i = 0; i < size; i++) {
        all.push_back(std::format("d{:02}", next));
        docs.push_back(flatdoc("id", all.back(), "n_i", next++));
      }
      ASSERT_TRUE(big.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    std::ranges::sort(all);
    ASSERT_EQ(4u, big.collection().getReaderManager().getReader()->segments().size());
  }

  std::vector<Collections::SplitPart> split(std::initializer_list<std::string_view> names) {
    std::vector<CollectionId> to;
    for (auto name : names) to.push_back(CollectionId::of(name));
    return node.splitCollection(CollectionId::of("big"), to);
  }
};

}

TEST_F(CollectionSplitTest, partsDivideTheDocumentsBySegment) {
  auto parts = split({"left", "right"});
  ASSERT_EQ(2u, parts.size());
  // Largest first, each to the lighter part: 4+1 and 3+2.
  EXPECT_EQ(5u, parts[0].docs); EXPECT_EQ(2u, parts[0].segments);
  EXPECT_EQ(5u, parts[1].docs); EXPECT_EQ(2u, parts[1].segments);

  auto left = idsOf(node, "left"), right = idsOf(node, "right");
  EXPECT_EQ(5u, left.size()); EXPECT_EQ(5u, right.size());
  std::vector<std::string> both;
  std::ranges::set_union(left, right, std::back_inserter(both));
  EXPECT_EQ(all, both);
  EXPECT_EQ(all, idsOf(node, "big"));  // the source is unchanged

  // A part is an ordinary writer that continues the source's versions: an
  // update replaces the copied document rather than losing to it.
  CollectionHelper part(node, "left");
  ASSERT_TRUE(part.index(flatdoc("id", left[0], "n_i", 100), UpdateMessage::COMMIT).success);
  EXPECT_EQ(left, idsOf(node, "left"));
}

TEST_F(CollectionSplitTest, partsOutliveTheSource) {
  split({"left", "right"});
  node.collections().remove(CollectionId::of("big"));
  EXPECT_EQ(5u, idsOf(node, "left").size());
  EXPECT_EQ(5u, idsOf(node, "right").size());
}

TEST_F(CollectionSplitTest, requestNamesPartsByCount) {
  std::pmr::monotonic_buffer_resource arena;
  api::SplitCollectionRequest request;
  request.from = "big";
  request.parts = 3;
  auto response = node.splitCollection(request, arena);
  ASSERT_EQ(3u, response.parts.size());
  uint64_t docs = 0;
  for (size_t i = 0; i < 3; i++) {
    EXPECT_EQ(std::format("big_{}", i), response.parts[i].name);
    EXPECT_EQ(response.parts[i].docs, idsOf(node, response.parts[i].name).size());
    docs += response.parts[i].docs;
  }
  EXPECT_EQ(all.size(), docs);
}

TEST_F(CollectionSplitTest, refusalsCreateNothing) {
  EXPECT_THROW(split({"only"}), RequestError);
  EXPECT_THROW(split({"a", "a"}), RequestError);
  EXPECT_THROW(split({"a", "big"}), RequestError);
  EXPECT_THROW(split({"a", "b", "c", "d", "e"}), RequestError);  // four segments
  EXPECT_THROW(node.splitCollection(CollectionId::of("absent"), std::vector{CollectionId::of("a"), CollectionId::of("b")}),
               CollectionNotFoundError);

  // A taken name fails the split after earlier parts exist; they are removed.
  CollectionHelper taken(node, "taken");
  EXPECT_THROW(split({"first", "taken"}), CollectionExistsError);
  EXPECT_THROW(node.getCollection("first"), CollectionNotFoundError);
  EXPECT_FALSE(node.collections().catalog().find("first"));

  std::pmr::monotonic_buffer_resource arena;
  api::SplitCollectionRequest request;
  request.from = "big";
  request.parts = 2;
  std::string_view names[] = {"x", "y"};
  request.to = names;
  EXPECT_THROW(node.splitCollection(request, arena), RequestError);
}

TEST(CollectionSplitStorageTest, httpSplitLinksFilesAndSurvivesRestart) {
  auto path = std::filesystem::temp_directory_path() /
      std::format("luxir_split_{}", std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  {
    LuxirNode node(config);
    CollectionHelper big(node, "big");
    for (int i = 0; i < 2; i++) {
      ASSERT_TRUE(big.indexAll({flatdoc("id", std::format("a{}", i)), flatdoc("id", std::format("b{}", i))},
                               UpdateMessage::COMMIT).success);
    }
    HttpServer server(node, 1, 0); server.start();
    auto response = httpRequest(server.getPort(), http::verb::post, "/collections/_split", R"({"from":"big","parts":2})");
    ASSERT_EQ(200, response.result_int()) << response.body();
    EXPECT_EQ(R"({"from":"big","parts":[{"name":"big_0","docs":2,"segments":1},{"name":"big_1","docs":2,"segments":1}]})" "\n",
              response.body());
    EXPECT_EQ(409, httpRequest(server.getPort(), http::verb::post, "/collections/_split", R"({"from":"big","parts":2})").result_int());
    EXPECT_EQ(400, httpRequest(server.getPort(), http::verb::post, "/collections/_split", R"({"from":"big","parts":3})").result_int());
    EXPECT_EQ(404, httpRequest(server.getPort(), http::verb::post, "/collections/_split", R"({"from":"none","parts":2})").result_int());
  }
  // Segment files are shared with the source, not copied.
  size_t linked = 0;
  for (const auto& entry : std::filesystem::directory_iterator(incarnationPath(path, "big_0"))) {
    if (entry.is_regular_file() && std::filesystem::hard_link_count(entry.path()) > 1) linked++;
  }
  EXPECT_GT(linked, 0u);
  {
    LuxirNode node(config);
    EXPECT_EQ(2u, idsOf(node, "big_0").size());
    EXPECT_EQ(2u, idsOf(node, "big_1").size());
    EXPECT_EQ(4u, idsOf(node, "big").size());
    // Parts hiding rows with their own live docs reopen as they were split.
    std::vector<CollectionId> to{CollectionId::of("k0"), CollectionId::of("k1")};
    node.splitCollection(CollectionId::of("big"), to, "id");
  }
  LuxirNode node(config);
  auto k0 = idsOf(node, "k0"), k1 = idsOf(node, "k1");
  EXPECT_EQ(4u, k0.size() + k1.size());
  for (const auto& id : k0) EXPECT_EQ(0u, XXH3_64bits_withSeed(id.data(), id.size(), 1) % 2) << id;
  for (const auto& id : k1) EXPECT_EQ(1u, XXH3_64bits_withSeed(id.data(), id.size(), 1) % 2) << id;
}

// A step that outlasts the pin idle timeout (a part copied byte by byte from
// an object store) must not expire the snapshot being split. A delayed catalog
// publication inside each part's copy stands in for the slow copy.
TEST_F(CollectionSplitTest, slowPartOutlastsThePinIdleTimeout) {
  using namespace std::chrono_literals;
  big.collection().getShard()->getSnapshots().setPolicy({200ms, 1024ULL * 1024 * 1024});
  // Shared, so a late emit cannot touch a dead local.
  auto delays = std::make_shared<std::atomic<int>>(0);
  Signal::listen("catalogPublished", [delays](void*, void*, void*) -> void* {
    if (delays->fetch_add(1, std::memory_order_relaxed) < 3) std::this_thread::sleep_for(400ms);
    return nullptr;
  });
  auto parts = split({"left", "right"});
  Signal::unlisten("catalogPublished");
  EXPECT_GT(delays->load(), 0);
  ASSERT_EQ(2u, parts.size());
  EXPECT_EQ(all.size(), idsOf(node, "left").size() + idsOf(node, "right").size());
}

TEST_F(CollectionSplitTest, catalogActivatesPartsTogether) {
  auto& storage = node.collections().catalog();
  auto a = storage.reserve("ra", {}, true), b = storage.reserve("rb", {}, true);
  // One taken name refuses the whole update.
  std::vector<std::pair<std::string, std::string>> names{{"ra", a}, {"big", b}};
  EXPECT_THROW(storage.activate(names), CollectionExistsError);
  EXPECT_EQ("reserved", storage.owned(a).state);
  names = {{"ra", a}, {"rb", b}};
  storage.activate(names);
  EXPECT_EQ("active", storage.owned(a).state);
  EXPECT_EQ("active", storage.owned(b).state);
}

namespace {
size_t partOf(std::string_view value, size_t parts) { return XXH3_64bits_withSeed(value.data(), value.size(), 1) % parts; }
}

TEST_F(CollectionSplitTest, keyRoutesEachDocumentByItsHash) {
  ASSERT_TRUE(big.deleteById("d03", UpdateMessage::COMMIT).success);
  std::erase(all, "d03");
  std::vector<CollectionId> to{CollectionId::of("p0"), CollectionId::of("p1"), CollectionId::of("p2")};
  auto parts = node.splitCollection(CollectionId::of("big"), to, "id");
  ASSERT_EQ(3u, parts.size());
  std::vector<std::string> both;
  for (size_t i = 0; i < 3; i++) {
    auto ids = idsOf(node, to[i].name);
    EXPECT_EQ(parts[i].docs, ids.size());
    for (const auto& id : ids) EXPECT_EQ(i, partOf(id, 3)) << id;
    both.insert(both.end(), ids.begin(), ids.end());
  }
  std::ranges::sort(both);
  EXPECT_EQ(all, both);

  // The masked copies stay deleted, and an update replaces its document.
  auto id = idsOf(node, "p1").front();
  CollectionHelper part(node, "p1");
  ASSERT_TRUE(part.index(flatdoc("id", id, "n_i", 100), UpdateMessage::COMMIT).success);
  EXPECT_EQ(parts[1].docs, idsOf(node, "p1").size());
  ASSERT_TRUE(part.index(flatdoc("id", "zz"), UpdateMessage::COMMIT, 1).success);  // a forced merge drops the masked rows
  EXPECT_EQ(parts[1].docs + 1, idsOf(node, "p1").size());
  auto reader = part.collection().getReaderManager().getReader();
  EXPECT_EQ(reader->liveDocs(), reader->maxDoc());
}

TEST_F(CollectionSplitTest, keyFieldValuesAndMissingValues) {
  ASSERT_TRUE(big.indexAll({flatdoc("id", "t1", "tag_s", "red"), flatdoc("id", "t2", "tag_s", "blue")},
                           UpdateMessage::COMMIT).success);
  std::vector<CollectionId> to{CollectionId::of("p0"), CollectionId::of("p1")};
  node.splitCollection(CollectionId::of("big"), to, "tag_s");
  auto first = idsOf(node, "p0"), second = idsOf(node, "p1");
  // Documents without the key go to the first part.
  for (const auto& id : all) EXPECT_TRUE(std::ranges::binary_search(first, id)) << id;
  EXPECT_EQ(partOf("red", 2) == 0, std::ranges::binary_search(first, std::string("t1")));
  EXPECT_EQ(partOf("blue", 2) == 1, std::ranges::binary_search(second, std::string("t2")));
  EXPECT_EQ(all.size() + 2, first.size() + second.size());

  EXPECT_THROW(node.splitCollection(CollectionId::of("big"), std::vector{CollectionId::of("q0"), CollectionId::of("q1")}, "n_i"),
               RequestError);
  EXPECT_THROW(node.splitCollection(CollectionId::of("big"), std::vector{CollectionId::of("q0"), CollectionId::of("q1")}, "absent_x"),
               RequestError);
  EXPECT_FALSE(node.collections().catalog().find("q0"));
}

// A key a client cannot route by is refused: a flattened field indexes key
// paths with its leaves, and a segment written before the key was indexed
// would send all its documents to the first part.
TEST_F(CollectionSplitTest, keyWithoutRoutableTermsIsRefused) {
  std::vector<CollectionId> to{CollectionId::of("q0"), CollectionId::of("q1")};
  SchemaBuilder flat;
  flat.field("labels").type = api::FieldDef::FieldClass::FLATTENED;
  flat.set(big.collection());
  EXPECT_THROW(node.splitCollection(CollectionId::of("big"), to, "labels"), RequestError);

  auto define = [&](api::FieldDef::IndexMode index) {
    SchemaBuilder b;
    auto& k = b.field("k");
    k.type = api::FieldDef::FieldClass::STRING;
    k.index = index;
    k.column = true;
    b.set(big.collection());
  };
  define(api::FieldDef::IndexMode::NONE);
  ASSERT_TRUE(big.indexAll({flatdoc("id", "u1", "k", "red"), flatdoc("id", "u2", "k", "blue")}, UpdateMessage::COMMIT).success);
  define(api::FieldDef::IndexMode::MATCH);
  ASSERT_TRUE(big.indexAll({flatdoc("id", "u3", "k", "red")}, UpdateMessage::COMMIT).success);
  EXPECT_THROW(node.splitCollection(CollectionId::of("big"), to, "k"), RequestError);
  EXPECT_FALSE(node.collections().catalog().find("q0"));
}

// The keys routed to one part of 256 still differ in the low byte of their
// seed-0 hash, which the dictionary's check byte and the id filter use.
TEST(CollectionSplitRoutingTest, routingIsIndependentOfTheTermCheckByte) {
  std::set<uint8_t> checks;
  for (int i = 0; checks.size() < 200 && i < 1000000; i++) {
    auto key = "d" + std::to_string(i);
    if (partOf(key, 256) == 0) checks.insert((uint8_t)XXH3_64bits(key.data(), key.size()));
  }
  EXPECT_GE(checks.size(), 200u);
}
