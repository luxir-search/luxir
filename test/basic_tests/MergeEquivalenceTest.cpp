// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// A merge copies encoded data where its inputs allow it. The result must read
// like the same documents indexed together, whatever the inputs look like.
// Vectors, nested documents and _source_ have merge tests of their own.
// Raise --effort for a longer run; --gtest_random_seed replays one.

#include <future>
#include <ranges>

#include "luxir/util/Signal.h"
#include "test/CanonicalJson.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/SignalGate.h"
#include "test/TestUtils.h"
#include "test/TestReadScope.h"
#include "test/TextValueEndsTest.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class MergeEquivalenceTest : public LuxirTest {
protected:
  static constexpr std::array COPIES{"storedExtentChunksCopied", "mergePositionBlocksCopied", "mergeNumericBlocksCopied"};
  std::map<std::string, int64_t> copied;
  int copiedAroundDeletes = 0;  // stored sources that were copied in part

  void SetUp() override {
    for (auto name : COPIES) {
      Signal::listen(name, [this, name](void* count, void* total, void*) -> void* {
        static std::mutex mutex;
        std::lock_guard lock(mutex);
        if (name == std::string_view("storedExtentChunksCopied")) {
          int32_t chunks = *(int32_t*)count;
          copied[name] += chunks;
          copiedAroundDeletes += chunks && chunks < *(int32_t*)total;
        } else copied[name] += *(int64_t*)count;
        return nullptr;
      });
    }
  }
  void TearDown() override {
    for (auto name : COPIES) Signal::unlisten(name);
  }

  static std::string word(int64_t n) { return "w" + std::to_string(n); }

  // Field presence, vocabulary and field order all vary by segment.
  struct SegmentShape {
    uint64_t fields = rng.rlong();
    int64_t vocabulary = rng.rint(3) ? 0 : rng.rint(1000);  // shifts the terms away from other segments
    bool dense = rng.rbool();
    bool shuffled = rng.rbool();
  };

  static Doc randomDoc(int id, const SegmentShape& shape) {
    Doc fields;
    int bit = 0;
    auto add = [&](const char* name, auto&& value) {
      if ((shape.fields >> bit++ & 1) && (shape.dense || rng.rint(8))) fields.push_back({name, value()});
    };
    auto term = [&](int distinct) { return word(shape.vocabulary + rng.rint(distinct)); };
    auto terms = [&](int distinct, int max) {
      std::vector<std::string> out((size_t)rng.rint(max + 1));
      for (auto& t : out) t = term(distinct);
      return out;
    };
    add("body_t", [&] {
      std::string text = "common";
      for (int n = (int)rng.rint(12); n > 0; --n) text += ' ' + term(40);
      return text;
    });
    add("note_t", [&] { return rng.rint(10) ? term(5) : std::string(); });
    add("n_i", [&] { return (int64_t)rng.rint(10000); });
    add("ns_is", [&] { return std::vector<int64_t>{(int64_t)rng.rint(100), (int64_t)rng.rint(100)}; });
    add("d_d", [&] { return (double)rng.rint(100000) / 100; });
    add("when_dt", [&] { return (int64_t)1700000000000 + id * 1000; });
    add("cat_s", [&] { return term(6); });
    add("key_s", [&] { return word(id * 7919 % 100003); });
    add("tags_ss", [&] { return terms(20, 3); });
    add("raw_sc", [&] { return "plain " + term(30); });
    if (shape.shuffled) for (size_t i = fields.size(); i > 1; --i) std::swap(fields[i - 1], fields[(size_t)rng.rint(i)]);
    fields.insert(fields.begin() + (shape.shuffled ? (int64_t)rng.rint(fields.size() + 1) : 0),
                  {"id", std::to_string(id)});
    return fields;
  }

  static std::vector<int> randomDeletes(int size) {
    std::vector<int> out;
    int mode = (int)rng.rint(7), cut = 1 + (int)rng.rint(size);
    for (int i = 0; i < size; ++i) {
      bool gone = mode == 1 ? i == cut - 1 : mode == 2 ? rng.rint(20) == 0 : mode == 3 ? i < cut
          : mode == 4 ? i >= cut : mode == 5 && rng.rint(3) == 0;
      if (gone) out.push_back(i);
    }
    return out;
  }

  static std::string ask(CollectionHelper& h, std::string_view request) {
    auto req = localReq(h.getSearchEngine());
    EXPECT_TRUE(api::read_json(req->rawRequest(), request, req->mr)) << request;
    req->collection(h.collection().getId().name);
    req->execute();
    EXPECT_OK(req);
    std::string out;
    for (auto* response : req->responses) {
      response->proto.commit = {};
      std::string part;
      EXPECT_TRUE(api::write_json(response->proto, part));
      out += canonicalJsonText(part) + '\n';
    }
    return out;
  }

  static std::vector<std::string> idsInOrder(CollectionHelper& h) {
    std::vector<std::string> ids;
    auto req = localReq(h.getSearchEngine());
    req->collection(h.collection().getId().name).topDocs("q").allQuery().fields({"id"}).limit(-1);
    req->execute();
    for (const auto& doc : req->getAllDocs()) ids.push_back(std::get<std::string>(*find(doc, "id")));
    return ids;
  }

  // Queries without scores do not see the deletes a merged segment still has.
  static void expectSameValues(CollectionHelper& merged, CollectionHelper& fresh) {
    for (auto request : {R"({"ops":{"q":{"top_docs":{"query":{"all":true},"limit":-1}}}})", FACETS}) {
      EXPECT_EQ(ask(fresh, request), ask(merged, request)) << request;
    }
  }

  static constexpr const char* FACETS =
      R"j({"ops":{"cat":{"field_facet":{"field":"cat_s","limit":-1,"missing":true}},
          "tags":{"field_facet":{"field":"tags_ss","limit":-1}},"n":{"field_facet":{"field":"n_i","limit":-1}},
          "min":"min(d_d)","max":"max(when_dt)","sum":"sum(n_i)"}})j";

  static void expectSameReads(CollectionHelper& merged, CollectionHelper& fresh) {
    expectSameValues(merged, fresh);
    auto top = [](std::string_view query) {
      return std::format(R"({{"ops":{{"q":{{"top_docs":{{"query":{},"limit":-1,"count_limit":-1,"get_scores":true,"fields":["id"]}}}}}}}})", query);
    };
    std::vector<std::string> requests;
    for (auto query : {R"("body_t:w3")", R"("body_t:(w1 OR w2) AND NOT body_t:w5")", R"("body_t:\"common w4\"")",
                       R"("note_t:w1 OR cat_s:w2")", R"("n_i:[100 TO 4000]")", R"("ns_is:[10 TO 40]")", R"("d_d:[100 TO 400]")",
                       R"("when_dt:[2023-11-14T22:14:00Z TO 2023-11-14T23:50:00Z]")",
                       R"("tags_ss:w1*")", R"("key_s:[w2 TO w5]")", R"("raw_sc:* AND NOT d_d:*")"}) {
      requests.push_back(top(query));
    }
    for (const auto& request : requests) EXPECT_EQ(ask(fresh, request), ask(merged, request)) << request;

    TestReadScope scope;
    auto a = fresh.getIndexWriter()->snapshots.readers.getReader();
    auto b = merged.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, a->segments().size());
    ASSERT_EQ(1u, b->segments().size());
    auto& pa = a->segments()[0].postingsReader();
    auto& pb = b->segments()[0].postingsReader();
    for (auto name : {"body_t", "note_t"}) {
      SCOPED_TRACE(name);
      auto* x = pa.fieldInfo(name);
      auto* y = pb.fieldInfo(name);
      // A field that only deleted documents had can stay, without rows.
      if (x) {
        ASSERT_TRUE(y);
        expectTextParity(pa, *x, pb, *y);
      }
    }
  }

  static void forceMerge(CollectionHelper& h) {
    CollectionHelper::UpdateBuilder request;
    request.commit(true, 1);
    ASSERT_TRUE(h.submit(request).success);
  }

  // The first segments have the given sizes and every field. They have no
  // deletes, or with `holes` a run of them.
  void round(bool sorted, std::vector<int> whole, bool holes) {
    CollectionHelper merged("merge_equivalence"), fresh("merge_equivalence_fresh");
    auto reset = [&](CollectionHelper& h) {
      h.clear();
      h.getIndexWriter()->setMergeFactor(1000);
      if (!sorted) return;
      SchemaBuilder schema;
      schema.indexSort("n_i");
      schema.set(h.collection());
    };
    reset(merged);
    std::map<std::string, Doc> docs;  // the live ones
    int nextId = 0;
    bool intact = !whole.empty() && !holes;
    auto remove = [&](const std::vector<std::string>& ids) {
      if (ids.empty()) return;
      ASSERT_TRUE(merged.deleteByIds(ids, UpdateMessage::COMMIT).success);
      for (const auto& id : ids) docs.erase(id);
    };
    auto someIds = [&](int max) {
      std::vector<std::string> ids;
      for (int n = (int)rng.rint(max + 1); n > 0 && !docs.empty(); --n) {
        auto it = docs.lower_bound(std::to_string(rng.rint(nextId + 1)));
        if (it != docs.end() && isdigit(it->first[0]) && !std::ranges::contains(ids, it->first)) ids.push_back(it->first);
      }
      return ids;
    };
    auto overwrite = [&](const std::vector<std::string>& ids) {
      if (ids.empty()) return;
      std::vector<Doc> batch;
      for (const auto& id : ids) batch.push_back(docs[id] = randomDoc(std::stoi(id), {}));
      ASSERT_TRUE(merged.indexAll(batch, UpdateMessage::COMMIT).success);
    };
    auto expectLiveDocs = [&] {
      auto ids = idsInOrder(merged);
      std::ranges::sort(ids);
      EXPECT_TRUE(std::ranges::equal(ids, docs | std::views::keys));
    };
    auto addSegments = [&](int count) {
      for (; count > 0; --count) {
        int around = rng.rint(12) == 0 ? 4096 : rng.rint(2) ? 128 : 2;
        int size = around + (int)rng.rint(3) - 1;
        SegmentShape shape;
        bool complete = !whole.empty();
        if (complete) {
          size = whole.front();
          whole.erase(whole.begin());
          shape.fields = ~0ULL;
          shape.dense = true;
        }
        std::vector<Doc> batch;
        std::vector<std::string> ids, deletes;
        int hole = (int)rng.rint(size), holeEnd = holes && complete ? hole + 1 + (int)rng.rint(size / 2) : 0;
        for (int i = 0; i < size; ++i) {
          int id = nextId++;
          batch.push_back(randomDoc(id, shape));
          ids.push_back(std::to_string(id));
          if (i >= hole && i < holeEnd) {
            // Every other segment has a field that only deleted documents use.
            if (count % 2) batch.back().push_back({"gone_t", "gone"});
            deletes.push_back(ids.back());
          }
          docs[ids.back()] = batch.back();
        }
        ASSERT_TRUE(merged.indexAll(batch, UpdateMessage::COMMIT).success);
        if (!complete) for (int i : randomDeletes(size)) deletes.push_back(ids[(size_t)i]);
        remove(deletes);
        if (!complete && !intact && rng.rint(3) == 0) overwrite(someIds(5));
      }
    };
    // The second pass merges the first output again. With large segments that is left to more effort.
    int passes = whole.empty() || effort > 1 ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
      addSegments((int)whole.size() + 2 + (int)rng.rint(pass ? 3 : 8));
      ASSERT_TRUE(merged.index(flatdoc("id", "last" + std::to_string(pass)), UpdateMessage::COMMIT).success);
      docs["last" + std::to_string(pass)] = flatdoc("id", "last" + std::to_string(pass));
      expectLiveDocs();
      intact = false;
      if (rng.rbool()) {
        // Documents go away while a merge has already read them, or is about to.
        SignalGate gate(rng.rbool() ? "mergeStart" : "mergeLiveDocsDiff", 1, 1);
        auto merge = std::async(std::launch::async, [&] { forceMerge(merged); });
        ASSERT_TRUE(gate.wait());
        remove(someIds(200));
        overwrite(someIds(5));
        gate.open();
        merge.get();
        expectLiveDocs();
        reset(fresh);
        std::vector<Doc> batch;
        for (const auto& id : idsInOrder(merged)) batch.push_back(docs.at(id));
        if (!sorted) {
          ASSERT_TRUE(fresh.indexAll(batch, UpdateMessage::COMMIT).success);
          expectSameValues(merged, fresh);
        }
        // What is left to merge below.
        ASSERT_TRUE(merged.index(flatdoc("id", "next" + std::to_string(pass)), UpdateMessage::COMMIT).success);
        docs["next" + std::to_string(pass)] = flatdoc("id", "next" + std::to_string(pass));
      }
      auto before = idsInOrder(merged);
      forceMerge(merged);
      expectLiveDocs();
      auto order = idsInOrder(merged);
      if (sorted) {
        std::ranges::sort(before);
        auto after = order;
        std::ranges::sort(after);
        ASSERT_EQ(before, after);
      } else {
        ASSERT_EQ(before, order);
      }
      reset(fresh);
      std::vector<Doc> batch;
      for (const auto& id : order) batch.push_back(docs.at(id));
      ASSERT_TRUE(fresh.indexAll(batch, UpdateMessage::COMMIT).success);
      expectSameReads(merged, fresh);
      if (HasFailure()) return;
    }
  }
};

TEST_F(MergeEquivalenceTest, mergedSegmentsReadLikeFreshOnes) {
  for (int i = 0; i < (int)scaleTestWork(5); ++i) {
    SCOPED_TRACE(i);
    // Whole numeric blocks, first at a block boundary of the output and then
    // off it, and then whole stored chunks around deletes.
    bool holes = i == 2;
    round(i % 4 == 3, i == 0 || holes ? std::vector{4096, 4096} : i == 1 ? std::vector{100, 4096} : std::vector<int>{}, holes);
    if (HasFailure()) return;
  }
  // Without these the comparison would pass by never copying anything.
  for (auto name : COPIES)
    EXPECT_GT(copied[name], 0) << name;
  EXPECT_GT(copiedAroundDeletes, 0);
}

} // namespace
