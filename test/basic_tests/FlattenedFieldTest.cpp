// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// FLATTENED fields: a JSON object indexed into one string field, queried,
// faceted and retrieved by key path.

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <string>

#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

namespace luxir::test {

using FieldClass = api::FieldDef::FieldClass;

class FlattenedFieldTest : public LuxirTest {
protected:
  // labels: flattened, rebuilt from its column. attrs: flattened with a
  // stored copy, a depth limit of 2 and ignore_above 5. items.tags: flattened
  // inside a nested path.
  static void setSchema(CollectionHelper& helper) {
    SchemaBuilder b;
    b.field("labels").type = FieldClass::FLATTENED;
    auto& attrs = b.field("attrs");
    attrs.type = FieldClass::FLATTENED;
    attrs.stored = true;
    attrs.depth_limit = 2;
    attrs.ignore_above = 5;
    b.field("items").type = FieldClass::NESTED;
    b.field("items.tags").type = FieldClass::FLATTENED;
    b.set(helper.collection());
  }

  static IndexResult indexJson(CollectionHelper& helper, std::initializer_list<std::string_view> docs) {
    CollectionHelper::UpdateBuilder builder;
    for (std::string_view json : docs) {
      builder.addRaw([&](api::Map& doc, std::pmr::memory_resource& mr) {
        EXPECT_TRUE(api::read_json(doc, json, mr)) << json;
      });
    }
    builder.commit();
    return helper.submit(builder);
  }

  static void indexLabels(CollectionHelper& helper) {
    setSchema(helper);
    auto result = indexJson(helper, {
        R"({"id":"d1","labels":{"app":"web","env":"prod","tier":{"zone":"a"}},"items":[{"tags":{"k":"x"}}]})",
        R"({"id":"d2","labels":{"app":"db","env":"prod","port":5432,"tags":["x","y"],"app.kubernetes.io/name":"pg"}})",
        R"({"id":"d3","labels":{"app":"web","env":"dev"},"attrs":{"n":1,"s":"abcdefgh"},"items":[{"tags":{"k":"y"}}]})"});
    ASSERT_TRUE(result.success) << result.error_message;
    ASSERT_EQ(0, result.total_errors);
  }

  static LocalReqHandle run(CollectionHelper& helper, std::string_view ops) {
    auto request = localReq(helper.getSearchEngine());
    // The parsed request views its body, so the body lives in the request arena.
    auto body = api::build::arenaStr(request->mr, R"({"collection":"main","ops":)" + std::string(ops) + "}");
    parseQueryRequest(body, request->rawRequest(), request->mr);
    request->execute();
    return request;
  }

  static std::vector<std::string> ids(CollectionHelper& helper, std::string_view query) {
    std::string json = query.starts_with('{') ? std::string(query) : glzString(query);
    auto request = run(helper, R"({"q":{"top_docs":{"query":)" + json + R"(,"fields":["id"],"limit":-1}}})");
    EXPECT_TRUE(request->ok()) << query << ": " << request->errorMsg();
    std::vector<std::string> out;
    for (const auto& doc : request->getDocs()) out.push_back(std::get<std::string>(doc[0].val));
    std::sort(out.begin(), out.end());
    return out;
  }

  static std::string glzString(std::string_view text) {
    std::string out = "\"";
    for (char c : text) {
      if (c == '"' || c == '\\') out.push_back('\\');
      out.push_back(c);
    }
    return out + "\"";
  }

  // The JSON of one document's returned field in the given document format.
  static std::string retrieved(CollectionHelper& helper, std::string_view id, std::string_view field,
                               std::string_view format = "rows") {
    auto request = run(helper, R"({"q":{"top_docs":{"query":"id:)" + std::string(id) + R"(","fields":[")"
                                   + std::string(field) + R"("],"document_format":")" + std::string(format)
                                   + R"("}}})");
    EXPECT_TRUE(request->ok()) << request->errorMsg();
    const auto* docs = request->docList();
    if (docs == nullptr) return "<no docs>";
    std::string json;
    if (format == "rows") {
      if (docs->docs.size() != 1) return "<no doc>";
      const auto* val = docs->docs[0].fields.find(field);
      if (val == nullptr || !api::write_json(**val, json)) return "<missing>";
    } else {
      const auto* col = docs->columns.find(field);
      const auto* vals = col ? std::get_if<api::ColVal>(&col->kind) : nullptr;
      if (vals == nullptr) return "<not col_val>";
      for (const auto& val : vals->v) {
        std::string one = "null";
        if (!val.isNull() && !api::write_json(val, one)) return "<unwritable>";
        json += (json.empty() ? "[" : ",") + one;
      }
      json += "]";
    }
    return json;
  }

  static std::map<std::string, int64_t> buckets(const LocalReq& request, std::string_view name) {
    const auto& result = *request.responses[0]->proto.ops.at(name)->facetResult();
    std::map<std::string, int64_t> out;
    const auto& keys = std::get<api::ColStr>(result.bucket_ids->kind).v;
    for (size_t i = 0; i < keys.size(); i++) out[std::string(keys[i])] = result.counts[i];
    return out;
  }
};

TEST_F(FlattenedFieldTest, keyPathQueries) {
  CollectionHelper helper;
  indexLabels(helper);
  using V = std::vector<std::string>;
  EXPECT_EQ((V{"d1", "d3"}), ids(helper, "labels.app:web"));
  EXPECT_EQ((V{"d1"}), ids(helper, "labels.tier.zone:a"));
  EXPECT_EQ((V{"d2"}), ids(helper, "labels.port:5432"));
  EXPECT_EQ((V{"d2"}), ids(helper, "labels.tags:y"));
  // The key path is everything after the field, dots and slashes included.
  EXPECT_EQ((V{"d2"}), ids(helper, R"({"any_of":{"field":"labels.app.kubernetes.io/name","values":["pg"]}})"));
  EXPECT_EQ((V{"d1", "d2", "d3"}), ids(helper, "labels.app:=(web, db)"));
  // A bare root matches a leaf value under any key.
  EXPECT_EQ((V{"d1", "d2"}), ids(helper, "labels:prod"));
  EXPECT_EQ((V{"d2"}), ids(helper, "labels:=y"));
  EXPECT_EQ((V{"d1", "d2"}), ids(helper, "labels.env:pr*"));
  // Ranges compare as strings and stay inside the key path.
  EXPECT_EQ((V{"d2"}), ids(helper, "labels.app:[a TO e]"));
  EXPECT_EQ((V{"d1", "d3"}), ids(helper, "labels.app:>=w"));
  EXPECT_EQ((V{"d2"}), ids(helper, "labels.app:<e"));
  EXPECT_EQ((V{"d2"}), ids(helper, "labels.port:*"));
  EXPECT_EQ((V{"d1", "d2", "d3"}), ids(helper, "labels:*"));
  // A key path names leaves: tier holds an object, not a value.
  EXPECT_EQ((V{}), ids(helper, "labels.tier:*"));
  EXPECT_EQ((V{}), ids(helper, "labels." + std::string(400, 'x') + ":*"));  // longer than any term
  EXPECT_EQ((V{}), ids(helper, "labels.env:web"));
  // attrs.s is longer than ignore_above, so it was not indexed.
  EXPECT_EQ((V{"d3"}), ids(helper, "attrs.n:1"));
  EXPECT_EQ((V{}), ids(helper, "attrs.s:abcdefgh"));
  // A flattened field inside a nested path, from the root.
  EXPECT_EQ((V{"d3"}), ids(helper, "items.tags.k:y"));
}

TEST_F(FlattenedFieldTest, keyPathFacets) {
  CollectionHelper helper;
  indexLabels(helper);
  auto request = run(helper, R"({"app":{"field_facet":{"field":"labels.app"}},)"
                             R"("env":{"field_facet":{"field":"labels.env","mincount":0,"limit":-1}},)"
                             R"("root":{"field_facet":{"field":"labels","limit":2,"missing":true}},)"
                             R"("pre":{"field_facet":{"field":"labels.app","term_filter":{"prefix":"w"}}},)"
                             R"("inc":{"field_facet":{"field":"labels.app","term_filter":{"include":["db","dev"]}}},)"
                             R"("page":{"field_facet":{"field":"labels.app","sort":["val"],"after":"db"}}})");
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  using M = std::map<std::string, int64_t>;
  EXPECT_EQ((M{{"web", 2}, {"db", 1}}), buckets(*request, "app"));
  EXPECT_EQ((M{{"prod", 2}, {"dev", 1}}), buckets(*request, "env"));
  // The root counts leaf values under every key.
  EXPECT_EQ((M{{"web", 2}, {"prod", 2}}), buckets(*request, "root"));
  EXPECT_EQ(0, *request->responses[0]->proto.ops.at("root")->facetResult()->missing);
  EXPECT_EQ((M{{"web", 2}}), buckets(*request, "pre"));
  EXPECT_EQ((M{{"db", 1}}), buckets(*request, "inc"));
  EXPECT_EQ((M{{"web", 2}}), buckets(*request, "page"));
  // The next page starts after the bare value, as the bucket reports it.
  EXPECT_EQ("web", std::get<std::string_view>(
      request->responses[0]->proto.ops.at("page")->facetResult()->next_after->kind));
}

TEST_F(FlattenedFieldTest, retrievalReturnsTheObject) {
  CollectionHelper helper;
  indexLabels(helper);
  // Without a stored copy the object is rebuilt from the terms, leaves as
  // strings, keys sorted. A dotted key reads as nesting; beside a leaf of the
  // same name it is spelled out, so no term is lost.
  EXPECT_EQ(R"({"app":"db","app.kubernetes":{"io/name":"pg"},"env":"prod","port":"5432","tags":["x","y"]})",
            retrieved(helper, "d2", "labels"));
  EXPECT_EQ(R"({"app":"web","env":"prod","tier":{"zone":"a"}})", retrieved(helper, "d1", "labels"));
  // A stored copy returns the object as indexed, including ignored leaves.
  EXPECT_EQ(R"({"n":1,"s":"abcdefgh"})", retrieved(helper, "d3", "attrs"));
  // Column format: one object per document, unset where there is none.
  EXPECT_EQ(R"([{"n":1,"s":"abcdefgh"}])", retrieved(helper, "d3", "attrs", "columns"));
  EXPECT_EQ(R"([null])", retrieved(helper, "d1", "attrs", "columns"));
  // Through a nested path.
  EXPECT_EQ(R"([{"tags":{"k":"y"}}])", retrieved(helper, "d3", "items"));
  // A key path is not a retrievable field.
  auto request = run(helper, R"({"q":{"top_docs":{"fields":["labels.app"]}}})");
  EXPECT_FALSE(request->ok());
  EXPECT_NE(std::string::npos, request->errorMsg().find("retrieve 'labels' instead")) << request->errorMsg();
}

TEST_F(FlattenedFieldTest, rejectsInvalidValuesAndOperations) {
  CollectionHelper helper;
  setSchema(helper);
  auto result = indexJson(helper, {R"({"id":"a","labels":"web"})",
                                   R"({"id":"b","attrs":{"x":{"y":{"z":1}}}})",
                                   R"({"id":"c","labels":{"":1}})"});
  EXPECT_EQ(3, result.total_errors);
  for (std::string_view ops : {
           R"({"q":{"top_docs":{"query":{"wildcard":{"field":"labels.app","pattern":"w*b"}}}}})",
           R"({"q":{"top_docs":{"query":"labels.app:web~1"}}})",
           R"({"q":{"top_docs":{"sort":"labels"}}})",
           R"({"f":{"field_facet":{"field":"labels.app","missing":true}}})",
           R"({"f":{"field_facet":{"field":"labels.app","term_filter":{"regex":"w.*"}}}})",
           R"({"q":{"top_docs":{"query":"id.x:1"}}})"}) {
    auto request = run(helper, ops);
    EXPECT_FALSE(request->ok()) << ops;
  }
  auto request = run(helper, R"({"q":{"top_docs":{"sort":"labels"}}})");
  EXPECT_NE(std::string::npos, request->errorMsg().find("flattened field 'labels'")) << request->errorMsg();

  auto schemaError = [](auto&& configure) {
    SchemaBuilder b;
    configure(b);
    EXPECT_THROW(b.build(), SchemaError);
  };
  schemaError([](SchemaBuilder& b) {
    auto& f = b.field("bad");
    f.type = FieldClass::FLATTENED;
    f.index = api::FieldDef::IndexMode::NONE;
  });
  schemaError([](SchemaBuilder& b) {
    auto& f = b.field("bad");
    f.type = FieldClass::FLATTENED;
    f.column = false;
  });
  schemaError([](SchemaBuilder& b) {
    auto& f = b.field("bad");
    f.type = FieldClass::FLATTENED;
    f.multi = api::FieldDef::MultiMode::SINGLE;
  });
  schemaError([](SchemaBuilder& b) {
    auto& f = b.field("bad");
    f.type = FieldClass::FLATTENED;
    b.variant(f, "raw").type = FieldClass::STRING;
  });
  schemaError([](SchemaBuilder& b) {
    auto& f = b.field("bad");
    f.type = FieldClass::STRING;
    f.depth_limit = 3;
  });
  // A flattened field has no declared children.
  schemaError([](SchemaBuilder& b) {
    b.field("bad").type = FieldClass::FLATTENED;
    b.field("bad.app").type = FieldClass::STRING;
  });
}

} // namespace luxir::test
