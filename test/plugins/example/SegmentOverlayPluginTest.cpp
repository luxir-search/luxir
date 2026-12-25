// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Plugin segment overlays (SchemaDef.segment_overlays) through the registry,
// with the example plugin's example_field_list kinds.

#include <gtest/gtest.h>

#include <format>
#include <set>

#include "luxir/index/IndexWriter.h"
#include "luxir/plugin/Registries.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/search/IndexReader.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/ExamplePluginHooks.h"
#include "test/LuxirTest.h"
#include "test/SignalGate.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

void exampleFailOverlayBuilds(int count, bool expired = false);
void exampleSetOverlayVersion(uint32_t version);
std::string exampleFieldListText(const AuxReader& reader);

namespace {

constexpr std::string_view OVERLAY = "example_field_list.fields";
constexpr std::string_view FIELDS =
    R"({"segment_overlays":[{"name":"fields","kind":"example_field_list","fields":["a_s"]}]})";

class SegmentOverlayPluginTest : public LuxirTest {
protected:
  void SetUp() override { initPlugins(addConfiguredPlugins); }

  static api::SchemaDef parse(std::string_view json, std::pmr::memory_resource& arena) {
    api::SchemaDef def;
    EXPECT_TRUE(api::read_json(def, json, arena)) << json;
    return def;
  }

  static void setSchema(CollectionHelper& helper, std::string_view json) {
    std::pmr::monotonic_buffer_resource arena;
    helper.collection().updateSchema(parse(json, arena), api::SchemaRequest_::Mode::SET);
  }

  // One flushed segment of `docs` documents, committed.
  static void addSegment(CollectionHelper& helper, std::string_view prefix, int docs) {
    std::vector<Doc> batch;
    for (int i = 0; i < docs; i++) batch.push_back(flatdoc("id", std::format("{}{}", prefix, i), "a_s", "x", "b_s", "y"));
    ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  }

  static void forceMerge(CollectionHelper& helper) {
    CollectionHelper::UpdateBuilder merge;
    ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  }

  // How many segments of the durable manifest carry the overlay, of how many.
  static std::pair<int, int> covered(CollectionHelper& helper, std::string_view name = OVERLAY) {
    auto info = readDurableIndexInfo(helper.getIndexWriter()->dir);
    int with = 0;
    for (const auto& segment : info->segments) {
      with += std::ranges::any_of(segment.overlays, [&](const auto& overlay) { return overlay.name == name; });
    }
    return {with, (int)info->segments.size()};
  }

  // The files the durable manifest names for overlays of the example kinds.
  static std::set<std::string> overlayFiles(CollectionHelper& helper) {
    std::set<std::string> files;
    auto info = readDurableIndexInfo(helper.getIndexWriter()->dir);
    for (const auto& segment : info->segments) {
      for (const auto& overlay : segment.overlays) {
        for (const auto& file : overlay.files) files.insert(std::string(file.name));
      }
    }
    return files;
  }

  static std::string hashOf(std::string_view json) {
    std::pmr::monotonic_buffer_resource arena;
    auto def = parse(json, arena);
    return SegmentOverlayRegistry::global().make(def.segment_overlays[0])->definitionHash;
  }
};

}  // namespace

TEST_F(SegmentOverlayPluginTest, kindsAreRowsOfTheKindTable) {
  const auto* row = findOverlayKind("example_field_list");
  ASSERT_NE(nullptr, row);
  EXPECT_EQ(SegmentOverlayRegistry::global().find("example_field_list"), row->plugin);
  EXPECT_EQ(OverlayPolicy::ADVISORY, row->policy);
  EXPECT_EQ(nullptr, row->openAux);
  EXPECT_EQ(OverlayPolicy::REQUIRED, findOverlayKind("example_field_list_required")->policy);
  EXPECT_EQ(nullptr, findOverlayKind("vector_faiss")->plugin);
  EXPECT_TRUE(SegmentOverlayRegistry::global().frozen());

  SegmentOverlayRegistry local;
  SegmentOverlayKindInfo info{*SegmentOverlayRegistry::global().find("example_field_list")};
  EXPECT_THROW(local.add("example_field_list", info), std::invalid_argument);
  EXPECT_THROW(local.add("vector_faiss", info), std::invalid_argument);
  EXPECT_THROW(local.add("Bad-Name", info), std::invalid_argument);
  auto noOpener = info;
  noOpener.open = nullptr;
  EXPECT_THROW(local.add("no_opener", noOpener), std::invalid_argument);
  // Their names would equal built-in ones: vec.title_v, test.overlay.
  EXPECT_THROW(local.add("vec", info), std::invalid_argument);
  EXPECT_THROW(local.add("test", info), std::invalid_argument);
  // A registry other than the global one adds no row to the kind table.
  local.add("local_only", info);
  EXPECT_NE(nullptr, local.find("local_only"));
  EXPECT_EQ(nullptr, findOverlayKind("local_only"));
  local.freeze();
  EXPECT_THROW(local.add("later", info), std::logic_error);
}

// Reordering fields or params, renaming and min_docs leave the hash alone;
// a param value or the kind's version changes it.
TEST_F(SegmentOverlayPluginTest, definitionHashIsCanonical) {
  auto base = hashOf(R"({"segment_overlays":[{"name":"f","kind":"example_field_list",
      "fields":["a_s","b_s"],"params":{"label":"x","note":"n"}}]})");
  EXPECT_EQ(base, hashOf(R"({"segment_overlays":[{"name":"g","kind":"example_field_list",
      "fields":["b_s","a_s","a_s"],"params":{"note":"n","label":"x"},"min_docs":5}]})"));
  EXPECT_NE(base, hashOf(R"({"segment_overlays":[{"name":"f","kind":"example_field_list",
      "fields":["a_s","b_s"],"params":{"label":"y","note":"n"}}]})"));
  EXPECT_NE(base, hashOf(R"({"segment_overlays":[{"name":"f","kind":"example_field_list_required",
      "fields":["a_s","b_s"],"params":{"label":"x","note":"n"}}]})"));
  exampleSetOverlayVersion(2);
  auto reset = scope_guard([] { exampleSetOverlayVersion(1); });
  EXPECT_NE(base, hashOf(R"({"segment_overlays":[{"name":"f","kind":"example_field_list",
      "fields":["a_s","b_s"],"params":{"label":"x","note":"n"}}]})"));
}

// Flushed segments get no overlay; the merge output does, and readers serve it.
TEST_F(SegmentOverlayPluginTest, builtAtMergeAndServed) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_merge");
  setSchema(helper, FIELDS);
  addSegment(helper, "a", 3);
  addSegment(helper, "b", 3);
  EXPECT_EQ((std::pair{0, 2}), covered(helper));
  forceMerge(helper);
  EXPECT_EQ((std::pair{1, 1}), covered(helper));
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto aux = reader->segments()[0].getAuxReader(OVERLAY);
  ASSERT_NE(nullptr, aux);
  EXPECT_EQ("fields\na_s\n", exampleFieldListText(*aux));
}

TEST_F(SegmentOverlayPluginTest, minDocsAndUncoveredFieldsBuildNothing) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_skip");
  setSchema(helper, R"({"segment_overlays":[
      {"name":"big","kind":"example_field_list","fields":["a_s"],"min_docs":100},
      {"name":"none","kind":"example_field_list","fields":["missing_*"]}]})");
  addSegment(helper, "a", 2);
  addSegment(helper, "b", 2);
  forceMerge(helper);
  EXPECT_EQ(1, covered(helper).second);
  EXPECT_TRUE(overlayFiles(helper).empty());
}

// A build that throws leaves the output without the overlay, and the next merge builds it.
TEST_F(SegmentOverlayPluginTest, failedBuildIsRetriedAtTheNextMerge) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_retry");
  setSchema(helper, FIELDS);
  addSegment(helper, "a", 2);
  addSegment(helper, "b", 2);
  exampleFailOverlayBuilds(1);
  auto reset = scope_guard([] { exampleFailOverlayBuilds(0); });
  forceMerge(helper);
  EXPECT_EQ((std::pair{0, 1}), covered(helper));
  EXPECT_EQ(4, helper.getIndexWriter()->snapshots.readers.getReader()->liveDocs());
  addSegment(helper, "c", 2);
  forceMerge(helper);
  EXPECT_EQ((std::pair{1, 1}), covered(helper));
}

// An expired read of the merge's private output is no failed build: the merge
// fails as retryable, and its retry builds the overlay.
TEST_F(SegmentOverlayPluginTest, expiredReadDuringBuildRetriesTheMerge) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_expired");
  setSchema(helper, FIELDS);
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  addSegment(helper, "a", 2);
  addSegment(helper, "b", 2);
  exampleFailOverlayBuilds(1, true);
  auto reset = scope_guard([] { exampleFailOverlayBuilds(0); });
  SignalGate retry("sortWake", 1), swapped("mergeSwap");
  writer->setMergeFactor(2);
  ASSERT_TRUE(retry.wait());
  auto failure = writer->testLastMergeFailure();
  ASSERT_TRUE(failure);
  EXPECT_EQ("merge_plugin_overlays", failure->phase);
  EXPECT_FALSE(failure->outputPublished);
  retry.open();
  ASSERT_TRUE(swapped.wait());
  writer->testDrain();
  EXPECT_EQ((std::pair{1, 1}), covered(helper));
}

TEST_F(SegmentOverlayPluginTest, invalidDefinitionsFailTheSchemaRequest) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_bad");
  auto expectError = [&](std::string_view json, std::string_view message) {
    try {
      setSchema(helper, json);
      ADD_FAILURE() << json;
    } catch (const SchemaError& e) {
      EXPECT_NE(std::string::npos, std::string(e.what()).find(message)) << e.what();
    }
  };
  expectError(R"({"segment_overlays":[{"name":"f","kind":"nope","fields":["a_s"]}]})",
              "unknown segment overlay kind 'nope'; valid kinds: example_absent_prefix, example_field_list, example_field_list_required");
  expectError(R"({"segment_overlays":[{"name":"F","kind":"example_field_list","fields":["a_s"]}]})", "invalid overlay name");
  expectError(R"({"segment_overlays":[{"name":"f","kind":"example_field_list"}]})", "names no fields");
  expectError(R"({"segment_overlays":[{"name":"f","kind":"example_field_list","fields":["a_s"],"params":{"x":1}}]})",
              "unknown parameter 'x'");
  expectError(R"({"segment_overlays":[{"name":"f","kind":"example_field_list","fields":["a_s"]},
      {"name":"f","kind":"example_field_list","fields":["b_s"]}]})", "duplicate overlay 'f'");
  EXPECT_TRUE(helper.collection().getSchema()->segmentOverlays.empty());
}

// A stored definition whose kind is missing loads with a warning. Nothing
// builds it, and its built overlays stay, while those of a removed definition go.
TEST_F(SegmentOverlayPluginTest, missingKindWarnsOnLoadAndKeepsItsOverlays) {
  std::pmr::monotonic_buffer_resource arena;
  auto def = parse(R"({"templates":{"_s":{"type":"string"}},
      "segment_overlays":[{"name":"x","kind":"nope","fields":["a_s"]}]})", arena);
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(def, bytes));
  api::SchemaInfo info;
  info.source_def = bytes;
  ExpectLog warning("Stored segment overlay 'x' is not built");
  auto loaded = Schema::fromStored(info, SchemaBinding(api::SchemaReference{"t0", "", {0, 0, 7, 1}}));
  EXPECT_EQ(1u, warning.suppressed());
  EXPECT_TRUE(loaded->segmentOverlays.empty());
  EXPECT_EQ((std::vector<std::string>{"nope.x"}), loaded->unavailableOverlays);

  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_missing_kind");
  helper.collection().setSchema(loaded);
  // An update that leaves the entry alone keeps it without rechecking it.
  setSchema(helper, R"({"fields":{"title":{"type":"string"}}})");
  EXPECT_EQ(loaded->unavailableOverlays, helper.collection().getSchema()->unavailableOverlays);

  addSegment(helper, "a", 2);
  auto writer = helper.getIndexWriter();
  for (std::string_view name : {"nope.x", "nope.y"}) {  // the writer is idle between commits
    AuxInfo built;
    built.kind = "nope";
    built.name = std::string(name);
    built.definition_hash = "1234";
    writer->segInfos.begin()->second->auxOverlays.push_back(std::move(built));
  }
  addSegment(helper, "b", 2);
  EXPECT_EQ(1, covered(helper, "nope.x").first);
  EXPECT_EQ(0, covered(helper, "nope.y").first);
}

// The next commit drops overlays whose definition changed or went, and later
// merges build the new definition. Reordering params changes nothing.
TEST_F(SegmentOverlayPluginTest, staleDefinitionsAreDroppedAtTheNextCommit) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_stale");
  setSchema(helper, R"({"segment_overlays":[{"name":"fields","kind":"example_field_list","fields":["a_s"],
      "params":{"label":"one","note":"n"}}]})");
  addSegment(helper, "a", 2);
  addSegment(helper, "b", 2);
  forceMerge(helper);
  auto built = overlayFiles(helper);
  ASSERT_EQ(1u, built.size());

  setSchema(helper, R"({"segment_overlays":[{"name":"fields","kind":"example_field_list","fields":["a_s"],
      "params":{"note":"n","label":"one"},"min_docs":1}]})");
  addSegment(helper, "c", 2);
  EXPECT_EQ((std::pair{1, 2}), covered(helper));
  EXPECT_EQ(built, overlayFiles(helper));

  setSchema(helper, R"({"segment_overlays":[{"name":"fields","kind":"example_field_list","fields":["a_s"],
      "params":{"label":"two"}}]})");
  addSegment(helper, "d", 2);
  EXPECT_EQ((std::pair{0, 3}), covered(helper));
  forceMerge(helper);
  EXPECT_EQ((std::pair{1, 1}), covered(helper));
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_EQ("two\na_s\n", exampleFieldListText(*reader->segments()[0].getAuxReader(OVERLAY)));
  std::vector<Directory::FileInfo> listed;
  helper.getIndexWriter()->dir.listFiles(listed);
  for (const auto& file : listed) EXPECT_FALSE(built.contains(file.name)) << file.name;

  setSchema(helper, R"({"segment_overlays":[{"name":"fields"}]})");
  EXPECT_TRUE(helper.collection().getSchema()->segmentOverlays.empty());
  addSegment(helper, "e", 2);
  EXPECT_EQ((std::pair{0, 2}), covered(helper));
}

// An overlay no manifest named yet, dropped as stale: its files retire without
// a manifest diff, also when the commit that drops it fails.
TEST_F(SegmentOverlayPluginTest, unpublishedStaleOverlayIsRetired) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_unpublished");
  setSchema(helper, FIELDS);
  addSegment(helper, "a", 2);
  auto writer = helper.getIndexWriter();
  auto& dir = writer->dir;
  auto& seg = *writer->segInfos.begin()->second;  // the writer is idle between commits
  std::string name = seg.name() + ".stale_overlay";
  auto file = dir.createFile(name);
  dir.finishFile(*file);
  file.reset();
  AuxInfo stale;
  stale.kind = "example_field_list";
  stale.name = std::string(OVERLAY);
  stale.definition_hash = "1234";
  stale.files.push_back({name});
  seg.auxOverlays.push_back(std::move(stale));
  seg.unsyncedFiles.push_back(name);
  auto exists = [&] {
    std::vector<Directory::FileInfo> listed;
    dir.listFiles(listed);
    return std::ranges::any_of(listed, [&](const auto& info) { return info.name == name; });
  };
  ASSERT_TRUE(exists());

  Signal::listen("commitDataSync", [](void*, void*, void*) -> void* { throw std::runtime_error("sync failed"); });
  auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
  EXPECT_FALSE(helper.indexAll({flatdoc("id", "b0", "a_s", "x")}, UpdateMessage::COMMIT).success);
  Signal::unlisten("commitDataSync");
  addSegment(helper, "c", 1);
  EXPECT_EQ(0, covered(helper).first);
  EXPECT_FALSE(exists());
}

// A new kind version recompiles the definition to a new hash: the next commit
// drops the old overlays, and the next merge builds them again.
TEST_F(SegmentOverlayPluginTest, versionBumpRebuilds) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_version");
  setSchema(helper, FIELDS);
  addSegment(helper, "a", 2);
  addSegment(helper, "b", 2);
  forceMerge(helper);
  ASSERT_EQ((std::pair{1, 1}), covered(helper));
  auto before = overlayFiles(helper);

  exampleSetOverlayVersion(2);
  auto reset = scope_guard([] { exampleSetOverlayVersion(1); });
  setSchema(helper, FIELDS);  // as a restart on the new binary would
  addSegment(helper, "c", 2);
  EXPECT_EQ((std::pair{0, 2}), covered(helper));
  forceMerge(helper);
  EXPECT_EQ((std::pair{1, 1}), covered(helper));
  EXPECT_NE(before, overlayFiles(helper));
}

TEST_F(SegmentOverlayPluginTest, failedOpensFollowThePolicy) {
  CollectionHelper helper(*LuxirTest::luxirNode, "overlay_open_fails");
  setSchema(helper, R"({"segment_overlays":[
      {"name":"soft","kind":"example_field_list","fields":["a_s"]},
      {"name":"hard","kind":"example_field_list_required","fields":["a_s"]}]})");
  addSegment(helper, "a", 2);
  addSegment(helper, "b", 2);
  forceMerge(helper);
  auto& dir = helper.getIndexWriter()->dir;
  constexpr std::string_view SOFT = "example_field_list.soft", HARD = "example_field_list_required.hard";
  auto reset = scope_guard([] { exampleSetOverlayOpenMode(0); });
  // Invalid bytes, or an open that returns nothing: absent for an advisory
  // kind, an error naming the segment for a required one, at every use.
  for (int mode : {1, 3}) {
    exampleSetOverlayOpenMode(mode);
    IndexReader reader(dir);
    const auto& segment = reader.segments()[0];
    for (int use = 0; use < 2; use++) {
      EXPECT_EQ(nullptr, segment.getAuxReader(SOFT));
      EXPECT_THROW(segment.getAuxReader(HARD), SegmentCorruptError);
    }
    for (const auto& overlay : segment.overlays()) EXPECT_EQ(overlay->name() == SOFT, overlay->isUnusable());
  }
  // Any other failure passes through under either policy and is not kept.
  exampleSetOverlayOpenMode(2);
  IndexReader reader(dir);
  const auto& segment = reader.segments()[0];
  for (auto name : {SOFT, HARD}) {
    try {
      segment.getAuxReader(name);
      ADD_FAILURE() << name << " opened";
    } catch (const SegmentCorruptError& e) {
      ADD_FAILURE() << e.what();
    } catch (const std::runtime_error& e) {
      EXPECT_STREQ("example_field_list: storage failure", e.what());
    }
  }
  exampleSetOverlayOpenMode(0);
  EXPECT_NE(nullptr, segment.getAuxReader(SOFT));
  EXPECT_NE(nullptr, segment.getAuxReader(HARD));
}
