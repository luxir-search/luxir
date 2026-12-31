// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// An update response names its update by (writer_epoch, update_version), and
// the writer's stats report how far that writer's durable version has reached.

#include <gtest/gtest.h>

#include <filesystem>
#include <memory_resource>

#include "luxir/server/Stats.h"
#include "luxir/util/Uuid.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

class UpdateDurabilityTest : public LuxirTest {
protected:
  static api::IndexStats indexStats(LuxirNode& node, std::pmr::memory_resource& resource) {
    api::StatsRequest request;
    request.collections = true;
    api::StatsResponse response;
    gatherStats(node, request, response, resource);
    return response.collections[0].shards[0].index;
  }
};

TEST_F(UpdateDurabilityTest, responseTokenComparesAgainstWriterStats) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto added = helper.index(flatdoc("id", "a"));
  ASSERT_TRUE(added.success);
  std::pmr::monotonic_buffer_resource resource;
  auto pending = indexStats(node, resource);
  EXPECT_GT(added.writerEpoch, 0u);
  EXPECT_EQ(added.writerEpoch, pending.writer_epoch);
  EXPECT_GE(pending.accepted_update_version, added.updateVersion);
  EXPECT_EQ(pending.accepted_update_version, pending.update_version);
  EXPECT_LT(pending.durable_update_version, added.updateVersion);
  EXPECT_EQ(pending.accepted_update_version - pending.durable_update_version, pending.pending_update_version);

  helper.commit();
  auto durable = indexStats(node, resource);
  EXPECT_EQ(added.writerEpoch, durable.writer_epoch);
  EXPECT_GE(durable.durable_update_version, added.updateVersion);
  EXPECT_EQ(0u, durable.pending_update_version);
}

// A reopened writer skips versions; those are not pending updates.
TEST_F(UpdateDurabilityTest, reopenedWriterHasNothingPending) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-durability-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path;
  {
    LuxirNode node(config);
    CollectionHelper helper(node);
    ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  }
  LuxirNode node(config);
  CollectionHelper helper(node);
  helper.getIndexWriter();
  std::pmr::monotonic_buffer_resource resource;
  EXPECT_EQ(0u, indexStats(node, resource).pending_update_version);
  ASSERT_TRUE(helper.index(flatdoc("id", "b")).success);
  EXPECT_EQ(1u, indexStats(node, resource).pending_update_version);
}
