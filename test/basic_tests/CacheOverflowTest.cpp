// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
// Searches whose reads do not fit the range cache: they are served from a scratch file, more slowly,
// and never fail because the cache is full.
#include <random>
#include <thread>

#include "luxir/store/cache/CacheDirFactory.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"

namespace luxir::test {
namespace {

constexpr int DOCS = 10'000;
constexpr int TERMS = 8;  // Per document, nearly all of them unique.

LuxirConfig cached(const std::filesystem::path& path, std::string_view bytes, bool headroom) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.node.id = "overflow-test";
  config.store.layers = {"cache"};
  config.store.options = {{"cache", {{"bytes", std::string(bytes)}, {"headroom", headroom ? "true" : "false"},
      {"overflow-bytes", "1GiB"}}}};  // Said, so that a temporary directory on tmpfs does too.
  config.server.http.port = 0;
  return config;
}

// One segment whose string dictionary alone is larger than the cache the searches get.
void buildIndex(const std::filesystem::path& path) {
  LuxirNode node(cached(path, "256MiB", true), LuxirNode::Mode::PULL);
  CollectionHelper helper(node, CollectionId::of("main"));
  std::mt19937_64 random(7);
  std::vector<Doc> docs;
  for (int i = 0; i < DOCS; ++i) {
    std::vector<std::string> terms;
    for (int t = 0; t < TERMS; ++t) {
      std::string term = t ? "" : "aa";
      while (term.size() < 26) term += (char)('a' + random() % 26);
      terms.push_back(std::move(term));
    }
    docs.push_back(flatdoc("id", std::to_string(i), "keys_ss", terms, "n_i", (int64_t)i));
  }
  ASSERT_TRUE(helper.indexAll(docs).success);
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
}

int64_t countPrefix(LuxirNode& node, std::string_view prefix, std::string& error) {
  auto req = localReq(node.getSearchEngine());
  req->collection("main");
  req->topDocs("q").prefixQuery("keys_ss", prefix).withStats().limit(3);
  req->execute(false);
  if (!req->ok()) {
    error = req->errorMsg();
    return -1;
  }
  return req->responses[0]->proto.ops.at("q")->docList()->found.value();
}

}  // namespace

class CacheOverflow : public LuxirTest, public ::testing::WithParamInterface<bool> {};

TEST_P(CacheOverflow, SearchOverADictionaryLargerThanTheCacheSucceeds) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-cache-overflow-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  buildIndex(path);
  LuxirNode node(cached(path, "1MiB", GetParam()), LuxirNode::Mode::PULL);
  std::string error;
  for (int round = 0; round < 3; ++round) {
    EXPECT_EQ(DOCS, countPrefix(node, "aa", error)) << error;
    EXPECT_LT(0, countPrefix(node, "bq", error)) << error;
  }
  auto facets = localReq(node.getSearchEngine());
  facets->collection("main");
  facets->facet("keys", "keys_ss").limit(5);
  facets->execute(false);
  EXPECT_TRUE(facets->ok()) << facets->errorMsg();

  std::atomic<int> failures = 0;
  std::vector<std::jthread> clients;
  for (int t = 0; t < 4; ++t) {
    clients.emplace_back([&] {
      std::string failed;
      for (int i = 0; i < 3; ++i) failures += countPrefix(node, "aa", failed) != DOCS;
    });
  }
  clients.clear();
  EXPECT_EQ(0, failures.load());
}

INSTANTIATE_TEST_SUITE_P(Headroom, CacheOverflow, ::testing::Bool());

}  // namespace luxir::test
