// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Queries over a sparse column whose docs bitmap holds full, run, array and
// bitmap buckets: exists filters (bulk counting and domain building), int
// facets over every doc and under a filter, and a filtered sum, with and
// without deletes, checked against counts kept while indexing.

#include <gtest/gtest.h>

#include <map>
#include <random>
#include <string>
#include <vector>

#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class PresenceRunsTest : public LuxirTest {};

// Bucket 0 full, bucket 1 a few runs, bucket 2 scattered (array), bucket 3
// every other doc (bitmap), and a run that crosses into the tail.
bool present(int32_t doc) {
  int32_t bucket = doc >> 16, low = doc & 0xffff;
  switch (bucket) {
    case 0: return true;
    case 1: return (low >= 100 && low < 9000) || (low >= 20000 && low < 20005) || low >= 60000;
    case 2: return low < 3000 || low % 37 == 0;
    case 3: return low % 2 == 0;
    default: return low < 1500;
  }
}

struct Expected {
  int64_t exists = 0;
  std::map<int64_t, int64_t> catOfPresent;   // cat_i facet under runs_i:*
  std::map<int64_t, int64_t> values;         // runs_i facet over every doc
  std::map<int64_t, int64_t> filteredValues; // runs_i facet under cat_i:[0 TO 1]
  int64_t filteredSum = 0;
};

std::map<int64_t, int64_t> facetCounts(LocalReq& req) {
  std::map<int64_t, int64_t> out;
  const auto* facet = req.docList()->ops.at("f")->facetResult();
  const auto& ids = std::get<api::ColInt>(facet->bucket_ids->kind).v;
  for (size_t i = 0; i < facet->counts.size(); i++) out[ids[i]] = facet->counts[i];
  return out;
}

void check(CollectionHelper& helper, const Expected& expected) {
  auto run = [&](std::string_view query, auto&& configure) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("presence_runs");
    auto& docs = req->topDocs("q").exprQuery(query).limit(0).countLimit();
    configure(docs);
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return req;
  };
  auto exists = run("runs_i:*", [](OpCursor&) {});
  EXPECT_EQ(expected.exists, exists->getMatchCount());
  auto existsFacet = run("runs_i:*", [](OpCursor& docs) { docs.facet("f", "cat_i").limit(-1); });
  EXPECT_EQ(expected.catOfPresent, facetCounts(*existsFacet));
  auto all = run("*:*", [](OpCursor& docs) { docs.facet("f", "runs_i").limit(-1); });
  EXPECT_EQ(expected.values, facetCounts(*all));
  auto filtered = run("cat_i:[0 TO 1]", [](OpCursor& docs) { docs.facet("f", "runs_i").limit(-1); });
  EXPECT_EQ(expected.filteredValues, facetCounts(*filtered));
  auto sum = run("cat_i:[0 TO 1]", [](OpCursor& docs) { docs.sum("s", "runs_i"); });
  EXPECT_EQ(expected.filteredSum, sum->docList()->ops.at("s")->asInt());
}

TEST_F(PresenceRunsTest, queriesOverEveryContainerKind) {
  CollectionHelper helper("presence_runs");
  int32_t maxDoc = 4 * 65536 + 3000;
  Expected before, after;
  auto writer = helper.getIndexWriter();
  auto& inv = writer->obtainInverter();
  auto& id = inv.getIndexHandler("id");
  auto& runs = inv.getIndexHandler("runs_i");
  auto& cat = inv.getIndexHandler("cat_i");
  auto deleted = [](int32_t doc) { return doc % 1000 == 7; };
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    int64_t value = doc % 7, category = (doc / 3) % 4;
    inv.startDoc();
    id.index(inv, std::to_string(doc));
    if (present(doc)) runs.index(inv, value);
    cat.index(inv, category);
    inv.finishDoc();
    for (Expected* e : {&before, &after}) {
      if (e == &after && deleted(doc)) continue;
      if (!present(doc)) continue;
      e->exists++;
      e->catOfPresent[category]++;
      e->values[value]++;
      if (category <= 1) {
        e->filteredValues[value]++;
        e->filteredSum += value;
      }
    }
  }
  writer->releaseInverter(inv, true);
  helper.commit();
  ASSERT_EQ(1u, writer->snapshots.readers.getReader()->segments().size());
  check(helper, before);

  std::vector<std::string> ids;
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    if (deleted(doc)) ids.push_back(std::to_string(doc));
  }
  ASSERT_TRUE(helper.deleteByIds(ids, UpdateMessage::COMMIT).success);
  check(helper, after);
}

} // namespace
