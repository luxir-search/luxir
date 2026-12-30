// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <gtest/gtest.h>

#include "luxir/schema/Schema.h"
#include "luxir/query/ParseView.h"
#include "luxir/schema/FieldType.h"
#include "luxir/store/InputStream.h"
#include "luxir/store/OutputStream.h"
#include "luxir/reader/Postings.h"
#include "luxir/api/padded_input.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/api/luxir_types.hpp"
#include "test/SchemaBuilder.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestUtils.h"

#include <glaze/glaze.hpp>
#include <memory_resource>
#include <span>
#include <tuple>

using namespace luxir;
using namespace luxir::test;

namespace api = luxir::api;
using FieldClass = luxir::api::FieldDef::FieldClass;
using IndexMode = luxir::api::FieldDef::IndexMode;

class SchemaTest : public LuxirTest {};


TEST_F(SchemaTest, defaultSchema) {
  auto schema = Schema::createDefaultSchema();

  // Concrete fields should be found by exact name
  ASSERT_NE(nullptr, schema->getFieldTypePtr("id"));
  ASSERT_NE(nullptr, schema->getFieldTypePtr("_version_"));
  EXPECT_EQ(FieldType::ID, schema->getFieldTypePtr("id")->type());
  EXPECT_EQ(FieldType::INT, schema->getFieldTypePtr("_version_")->type());
  EXPECT_FALSE(schema->getFieldTypePtr("id")->isAbstract());
  EXPECT_FALSE(schema->getFieldTypePtr("_version_")->isAbstract());

  // Templates should NOT be found by exact name
  ASSERT_EQ(nullptr, schema->getFieldTypePtr("_s"));
  ASSERT_EQ(nullptr, schema->getFieldTypePtr("_w"));
  ASSERT_EQ(nullptr, schema->getFieldTypePtr("_un"));
  ASSERT_EQ(nullptr, schema->getFieldTypePtr("_i"));

  // But suffix matching should work
  ASSERT_NE(nullptr, schema->getFieldTypePtr("title_s"));
  ASSERT_NE(nullptr, schema->getFieldTypePtr("body_w"));
  ASSERT_NE(nullptr, schema->getFieldTypePtr("body_un"));
  ASSERT_NE(nullptr, schema->getFieldTypePtr("count_i"));
  EXPECT_EQ(FieldType::STRING, schema->getFieldTypePtr("title_s")->type());
  EXPECT_EQ(FieldType::TEXT, schema->getFieldTypePtr("body_w")->type());
  EXPECT_EQ(FieldType::INT, schema->getFieldTypePtr("count_i")->type());
}


TEST_F(SchemaTest, collectionHelperClearRestoresDefaultSchema) {
  CollectionHelper ch;

  SchemaBuilder b;
  b.field("custom_text").type = FieldClass::TEXT;
  b.set(ch.collection());
  ASSERT_NE(nullptr, ch.collection().getSchema()->getFieldTypePtr("custom_text"));

  ch.clear();

  auto resetSchema = ch.collection().getSchema();
  EXPECT_EQ(nullptr, resetSchema->getFieldTypePtr("custom_text"));
  EXPECT_NE(nullptr, resetSchema->getFieldTypePtr("id"));
  EXPECT_NE(nullptr, resetSchema->getFieldTypePtr("body_w"));
}


TEST_F(SchemaTest, collectionHelperClearSkipsDefaultSchemaReset) {
  CollectionHelper ch;

  auto schema = ch.collection().getSchema();
  uint64_t nextGen = ch.collection().getSchema()->gen_;

  ch.clear();

  EXPECT_EQ(nextGen, ch.collection().getSchema()->gen_);
  EXPECT_EQ(schema.get(), ch.collection().getSchema().get());
}


TEST_F(SchemaTest, fromProtoBasic) {
  SchemaBuilder b;
  auto& f = b.field("title");
  f.type = FieldClass::TEXT;
  f.index = IndexMode::MATCH;
  b.analyzer(f, "whitespace", {"lowercase"});
  auto& f2 = b.field("price");
  f2.type = FieldClass::INT;
  f2.column = true;

  auto schema = b.build();

  auto* title = schema->getFieldTypePtr("title");
  ASSERT_NE(nullptr, title);
  EXPECT_EQ(FieldType::TEXT, title->type());
  EXPECT_TRUE(title->indexed());
  EXPECT_FALSE(title->isAbstract());

  auto* price = schema->getFieldTypePtr("price");
  ASSERT_NE(nullptr, price);
  EXPECT_EQ(FieldType::INT, price->type());
  EXPECT_TRUE(price->hasColumn());
}


TEST_F(SchemaTest, inheritance) {
  SchemaBuilder b;
  auto& parent = b.templ("_un");
  parent.type = FieldClass::TEXT;
  parent.index = IndexMode::MATCH;
  b.analyzer(parent, "whitespace", {"lowercase"});
  b.field("title").parent = "_un";

  auto schema = b.build();

  // title should inherit TEXT type and analyzer from _un
  auto* title = schema->getFieldTypePtr("title");
  ASSERT_NE(nullptr, title);
  EXPECT_EQ(FieldType::TEXT, title->type());
  EXPECT_TRUE(title->indexed());
  EXPECT_FALSE(title->isAbstract());

  // _un is a template, should not be found by exact name
  EXPECT_EQ(nullptr, schema->getFieldTypePtr("_un"));
  // But suffix matching should work
  EXPECT_NE(nullptr, schema->getFieldTypePtr("body_un"));
}


TEST_F(SchemaTest, inheritanceOverride) {
  SchemaBuilder b;
  auto& parent = b.templ("_un");
  parent.type = FieldClass::TEXT;
  parent.index = IndexMode::MATCH;
  b.analyzer(parent, "whitespace", {"lowercase"});
  // Child overrides the analyzer
  auto& child = b.field("title");
  child.parent = "_un";
  b.analyzer(child, "keyword");

  auto schema = b.build();

  auto* title = schema->getFieldTypePtr("title");
  ASSERT_NE(nullptr, title);
  EXPECT_EQ(FieldType::TEXT, title->type());

  // Check that the analyzer was overridden
  auto* textFt = (TextFieldType*)(title);
  EXPECT_EQ("keyword", textFt->analyzer_->tokenizer->name);
  EXPECT_TRUE(textFt->analyzer_->filters.empty());  // override is atomic, so parent's filters are not kept
}


TEST_F(SchemaTest, circularInheritance) {
  SchemaBuilder b;
  auto& a = b.field("a");
  a.parent = "b";
  a.type = FieldClass::STRING;
  auto& c = b.field("b");
  c.parent = "a";
  c.type = FieldClass::STRING;

  EXPECT_THROW(b.build(), SchemaError);
}


TEST_F(SchemaTest, setMode) {
  SchemaBuilder baseB;
  auto& f1 = baseB.field("title");
  f1.type = FieldClass::TEXT;
  f1.index = IndexMode::MATCH;
  baseB.analyzer(f1, "whitespace");
  baseB.field("author").type = FieldClass::STRING;
  auto baseSchema = baseB.build();

  // Merge: add a new field, existing "author" should survive
  SchemaBuilder mergeB;
  auto& f3 = mergeB.field("price");
  f3.type = FieldClass::INT;
  f3.column = true;
  auto mergedSchema = mergeB.build(baseSchema.get());

  // All three fields should exist
  EXPECT_NE(nullptr, mergedSchema->getFieldTypePtr("title"));
  EXPECT_NE(nullptr, mergedSchema->getFieldTypePtr("author"));
  EXPECT_NE(nullptr, mergedSchema->getFieldTypePtr("price"));
}


TEST_F(SchemaTest, setWithParentFromBase) {
  auto baseSchema = Schema::createDefaultSchema();

  // Merge: add "title" that inherits from "_un" in the base schema
  SchemaBuilder b;
  b.field("title").parent = "_un";
  auto merged = b.build(baseSchema.get());

  // "title" should inherit TEXT type and analyzer from base's _un
  auto* title = merged->getFieldTypePtr("title");
  ASSERT_NE(nullptr, title);
  EXPECT_EQ(FieldType::TEXT, title->type());
  EXPECT_TRUE(title->indexed());
  EXPECT_FALSE(title->isAbstract());

  auto* textFt = (TextFieldType*)(title);
  EXPECT_EQ("unicode_word", textFt->analyzer_->tokenizer->name);  // inherited from _un
  ASSERT_EQ(1, textFt->analyzer_->filters.size());
  EXPECT_EQ("nfkc_cf", textFt->analyzer_->filters[0]->name);

  // Base fields should still be present
  ASSERT_NE(nullptr, merged->getFieldTypePtr("id"));
  ASSERT_NE(nullptr, merged->getFieldTypePtr("title_s"));
}


TEST_F(SchemaTest, setReResolvesDescendants) {
  // Replacing a template through MERGE re-resolves fields that inherit from
  // it (the whole merged source graph is rebuilt, not just the new entries).
  SchemaBuilder baseB;
  auto& tmpl = baseB.templ("_body");
  tmpl.type = FieldClass::TEXT;
  baseB.analyzer(tmpl, "whitespace");
  baseB.field("title").parent = "_body";
  auto base = baseB.build();
  EXPECT_EQ("whitespace", ((TextFieldType*)base->getFieldTypePtr("title"))->analyzer_->tokenizer->name);

  SchemaBuilder mergeB;
  auto& newTmpl = mergeB.templ("_body");
  newTmpl.type = FieldClass::TEXT;
  mergeB.analyzer(newTmpl, "keyword");
  auto merged = mergeB.build(base.get());

  EXPECT_EQ("keyword", ((TextFieldType*)merged->getFieldTypePtr("title"))->analyzer_->tokenizer->name)
    << "descendants must pick up the replaced template";
}


TEST_F(SchemaTest, replaceMode) {
  SchemaBuilder baseB;
  auto& f1 = baseB.field("title");
  f1.type = FieldClass::TEXT;
  f1.index = IndexMode::MATCH;
  baseB.analyzer(f1, "whitespace");
  baseB.field("author").type = FieldClass::STRING;
  auto baseSchema = baseB.build();

  // Replace: only "price" (plus the materialized reserved fields) remains
  SchemaBuilder replaceB;
  auto& f3 = replaceB.field("price");
  f3.type = FieldClass::INT;
  f3.column = true;
  auto replacedSchema = replaceB.build();  // no base = replace

  EXPECT_EQ(nullptr, replacedSchema->getFieldTypePtr("title"));
  EXPECT_EQ(nullptr, replacedSchema->getFieldTypePtr("author"));
  EXPECT_NE(nullptr, replacedSchema->getFieldTypePtr("price"));
}


TEST_F(SchemaTest, replaceMaterializesReservedFields) {
  // A replace that never mentions id/_version_ still gets working ones: the
  // engine keys overwrite/delete on them, so their absence is not expressible.
  SchemaBuilder b;
  b.field("price").type = FieldClass::INT;
  auto schema = b.build();

  auto* id = schema->getFieldTypePtr("id");
  ASSERT_NE(nullptr, id);
  EXPECT_EQ(FieldType::ID, id->type());
  EXPECT_TRUE(id->indexed());
  EXPECT_TRUE(id->hasColumn());

  auto* version = schema->getFieldTypePtr("_version_");
  ASSERT_NE(nullptr, version);
  EXPECT_EQ(FieldType::INT, version->type());
  EXPECT_FALSE(version->hasColumn());
}


TEST_F(SchemaTest, reservedFieldValidation) {
  for (int setting = 0; setting < 3; setting++) {
    SchemaBuilder b;
    auto& version = b.field("_version_");
    version.type = FieldClass::INT;
    if (setting == 0) version.column = true;
    else if (setting == 1) version.stored = true;
    else version.index = api::FieldDef::IndexMode::RANGE;
    EXPECT_THROW(b.build(), SchemaError);
  }

  {
    SchemaBuilder b;
    b.field("id").type = FieldClass::STRING;  // id must be type id
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    b.field("_version_").type = FieldClass::STRING;  // _version_ must be int
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    b.field("other_id").type = FieldClass::ID;  // only "id" may be ID-class
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    b.templ("id").type = FieldClass::ID;  // reserved names cannot be templates
    EXPECT_THROW(b.build(), SchemaError);
  }
}


TEST_F(SchemaTest, fieldAndTemplateNameCollision) {
  SchemaBuilder b;
  b.field("thing").type = FieldClass::STRING;
  b.templ("thing").type = FieldClass::INT;
  EXPECT_THROW(b.build(), SchemaError);
}


TEST_F(SchemaTest, suffixMatchingIsTemplateOnly) {
  // A CONCRETE field cannot even be named like a suffix: the leading
  // underscore namespace is reserved, so nothing concrete can shadow
  // template resolution.
  SchemaBuilder b;
  b.field("_w").type = FieldClass::STRING;
  EXPECT_THROW(b.build(), SchemaError);
}


TEST_F(SchemaTest, nameRules) {
  {
    SchemaBuilder b;
    b.field("9lives").type = FieldClass::STRING;
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    b.field("bad-name").type = FieldClass::STRING;
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    b.templ("noUnderscore").type = FieldClass::STRING;
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    // Field names land in filenames, so length is bounded.
    SchemaBuilder b;
    b.field(std::string(128, 'a')).type = FieldClass::STRING;
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    // Mixed case is fine for fields; _version_ passes as the one reserved
    // name; 127 bytes is the length bound.
    SchemaBuilder b;
    b.field("camelCase").type = FieldClass::STRING;
    b.field(std::string(127, 'a')).type = FieldClass::STRING;
    auto s = b.build();
    EXPECT_NE(nullptr, s->getFieldTypePtr("camelCase"));
    EXPECT_NE(nullptr, s->getFieldTypePtr("_version_"));
  }
}


TEST_F(SchemaTest, caseFoldedDuplicateRejected) {
  // Two names differing only by case are a typo, not two fields.
  SchemaBuilder b;
  b.field("Title").type = FieldClass::STRING;
  b.field("title").type = FieldClass::STRING;
  EXPECT_THROW(b.build(), SchemaError);
}


TEST_F(SchemaTest, analyzerComponentValidation) {
  {
    SchemaBuilder b;
    auto& f = b.field("title");
    f.type = FieldClass::TEXT;
    b.analyzer(f, "standard");  // unknown tokenizer
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    auto& f = b.field("title");
    f.type = FieldClass::TEXT;
    b.analyzer(f, "whitespace", {"stemmer"});  // unknown filter
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    // The old "nocopy_whitespace" alias is gone.
    SchemaBuilder b;
    auto& f = b.field("title");
    f.type = FieldClass::TEXT;
    b.analyzer(f, "nocopy_whitespace");
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    // Parameters on a component that takes none: teaching error naming them.
    std::pmr::monotonic_buffer_resource mr;
    api::SchemaDef def;
    std::string err;
    ASSERT_TRUE(api::read_json(def,
        R"({"fields":{"t":{"type":"text","analyzer":{"filters":[{"name":"lowercase","params":{"lang":"en"}}]}}}})",
        mr, &err)) << err;
    try {
      Schema::fromProto(def);
      FAIL() << "params on a parameterless filter must be rejected";
    } catch (const SchemaError& e) {
      EXPECT_NE(std::string::npos,
                std::string(e.what()).find("filter 'lowercase' takes no parameters (got: lang) (field: t)"))
          << e.what();
    }
  }
  {
    // A tokenizer component without a name is an error, not a silent
    // whitespace default: params-only input must not be discarded.
    std::pmr::monotonic_buffer_resource mr;
    api::SchemaDef def;
    std::string err;
    ASSERT_TRUE(api::read_json(def,
        R"({"fields":{"t":{"type":"text","analyzer":{"tokenizer":{"params":{"x":1}}}}}})", mr, &err)) << err;
    try {
      Schema::fromProto(def);
      FAIL() << "nameless tokenizer accepted";
    } catch (const SchemaError& e) {
      EXPECT_NE(std::string::npos, std::string(e.what()).find("tokenizer component has no name")) << e.what();
    }
  }
  {
    // Tokenizer params are validated too, including on the fused
    // unicode_word + nfkc_cf pair (fusion happens after validation).
    std::pmr::monotonic_buffer_resource mr;
    api::SchemaDef def;
    std::string err;
    ASSERT_TRUE(api::read_json(def,
        R"({"fields":{"t":{"type":"text","analyzer":{"tokenizer":{"name":"unicode_word","params":{"max":5}},"filters":["nfkc_cf"]}}}})",
        mr, &err)) << err;
    try {
      Schema::fromProto(def);
      FAIL() << "tokenizer params accepted";
    } catch (const SchemaError& e) {
      EXPECT_NE(std::string::npos,
                std::string(e.what()).find("tokenizer 'unicode_word' takes no parameters (got: max)")) << e.what();
    }
  }
}

TEST_F(SchemaTest, analyzerPresenceSemantics) {
  // An analyzer that says nothing inherits; one that names a tokenizer or any
  // filter replaces the parent's whole analyzer (filters-only gets whitespace).
  SchemaBuilder b;
  auto& parent = b.templ("_body");
  parent.type = FieldClass::TEXT;
  b.analyzer(parent, "unicode_word", {"nfkc_cf"});
  auto& inherits = b.field("inherits");
  inherits.parent = "_body";
  inherits.analyzer.emplace();  // {}
  auto& filtersOnly = b.field("filters_only");
  filtersOnly.parent = "_body";
  b.analyzer(filtersOnly, std::nullopt, {"lowercase"});
  auto schema = b.build();

  auto analyzerOf = [&](const char* name) {
    return ((TextFieldType*)schema->getFieldTypePtr(name))->analyzer_;
  };
  EXPECT_EQ("unicode_word", analyzerOf("inherits")->tokenizer->name);
  ASSERT_EQ(1u, analyzerOf("inherits")->filters.size());
  EXPECT_EQ("whitespace", analyzerOf("filters_only")->tokenizer->name);
  ASSERT_EQ(1u, analyzerOf("filters_only")->filters.size());
  EXPECT_EQ("lowercase", analyzerOf("filters_only")->filters[0]->name);
}

TEST_F(SchemaTest, analyzerCompiledOncePerDefinition) {
  // Fields resolving to the same authored definition share one compiled
  // Analyzer; an identical definition authored separately is its own.
  SchemaBuilder b;
  auto& tmpl = b.templ("_body");
  tmpl.type = FieldClass::TEXT;
  b.analyzer(tmpl, "unicode_word", {"nfkc_cf", "fold"});
  b.field("a").parent = "_body";
  b.field("b").parent = "_body";
  auto& own = b.field("c");
  own.type = FieldClass::TEXT;
  b.analyzer(own, "unicode_word", {"nfkc_cf", "fold"});
  auto schema = b.build();

  auto analyzerOf = [&](const char* name) {
    return ((TextFieldType*)schema->getFieldTypePtr(name))->analyzer_;
  };
  EXPECT_EQ(analyzerOf("a"), analyzerOf("b"));
  EXPECT_NE(analyzerOf("a"), analyzerOf("c"));
  EXPECT_TRUE(analyzerOf("c")->fusedHead);
  EXPECT_TRUE(analyzerOf("c")->stateful);
}


TEST_F(SchemaTest, unknownEnumValuesRejected) {
  // The JSON reader accepts bare integers for enums (and gRPC can carry
  // unknown values), so out-of-range values must die in validation, not be
  // persisted or silently drive flag construction.
  {
    SchemaBuilder b;
    auto& f = b.field("x");
    f.type = FieldClass::STRING;
    f.index = (IndexMode)99;
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    auto& f = b.field("v");
    f.type = FieldClass::VECTOR;
    f.metric = (api::VectorMetric)99;
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    b.field("y").type = (FieldClass)99;
    EXPECT_THROW(b.build(), SchemaError);
  }
}


TEST_F(SchemaTest, directPropertyTypeValidation) {
  {
    SchemaBuilder b;
    auto& f = b.field("price");
    f.type = FieldClass::INT;
    b.analyzer(f, "whitespace");  // analyzer on a non-text field
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    auto& f = b.field("title");
    f.type = FieldClass::TEXT;
    f.dims = 4;  // vector property on a non-vector field
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    auto& f = b.field("title");
    f.type = FieldClass::TEXT;
    f.column = true;  // the full-text handler does not write a value column
    EXPECT_THROW(b.build(), SchemaError);
  }
  {
    SchemaBuilder b;
    auto& f = b.field("vec");
    f.type = FieldClass::VECTOR;
    f.dims = -1;
    EXPECT_THROW(b.build(), SchemaError);
  }
}


TEST_F(SchemaTest, inheritStoredFromParent) {
  // A child field that inherits from a STORED parent picks up the STORED
  // flag, and the resulting FieldType has STORED set.
  SchemaBuilder b;
  auto& parent = b.templ("_body_");
  parent.type = FieldClass::TEXT;
  parent.index = IndexMode::MATCH;
  parent.stored = true;
  b.analyzer(parent, "whitespace");

  // Child: no explicit stored flag; should inherit true.
  b.field("title").parent = "_body_";

  // Child that explicitly disables stored (override wins).
  auto& child2 = b.field("summary");
  child2.parent = "_body_";
  child2.stored = false;

  auto schema = b.build();

  auto* title = schema->getFieldTypePtr("title");
  ASSERT_NE(nullptr, title);
  EXPECT_TRUE(title->isStored()) << "child should inherit STORED from parent";

  auto* summary = schema->getFieldTypePtr("summary");
  ASSERT_NE(nullptr, summary);
  EXPECT_FALSE(summary->isStored()) << "explicit stored=false overrides parent";
}

TEST_F(SchemaTest, defaultTSuffixIsStored) {
  // _t dynamic fields should pick up STORED from the default schema.
  auto schema = Schema::createDefaultSchema();
  auto* ft = schema->getFieldTypePtr("anything_t");
  ASSERT_NE(nullptr, ft);
  EXPECT_EQ(FieldType::TEXT, ft->type());
  EXPECT_TRUE(ft->isStored());
  EXPECT_TRUE(ft->indexed());
}

TEST_F(SchemaTest, storedRoundtripsThroughProto) {
  // Build a schema with STORED on TEXT and STRING, serialize, deserialize,
  // and verify STORED survives.
  SchemaBuilder b;
  auto& t = b.field("body");
  t.type = FieldClass::TEXT;
  t.index = IndexMode::MATCH;
  t.stored = true;
  auto& s = b.field("tag");
  s.type = FieldClass::STRING;
  s.index = IndexMode::MATCH;
  s.column = false;
  s.stored = true;
  // A non-stored field for contrast.
  auto& p = b.field("plain");
  p.type = FieldClass::TEXT;
  p.index = IndexMode::MATCH;
  p.stored = false;

  auto original = b.build();
  EXPECT_TRUE(original->getFieldTypePtr("body")->isStored());
  EXPECT_TRUE(original->getFieldTypePtr("tag")->isStored());
  EXPECT_FALSE(original->getFieldTypePtr("plain")->isStored());

  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef round;
  original->toProto(&round, arena);
  auto loaded = Schema::fromProto(round);
  EXPECT_TRUE(loaded->getFieldTypePtr("body")->isStored());
  EXPECT_TRUE(loaded->getFieldTypePtr("tag")->isStored());
  EXPECT_FALSE(loaded->getFieldTypePtr("plain")->isStored());
}

TEST_F(SchemaTest, storedResourceRoundtripsThroughProto) {
  // A custom stored_resource survives toProto -> fromProto; unset fields
  // keep the default "_stored_".
  SchemaBuilder b;
  b.storedResource("_stored_embeddings_");
  auto& custom = b.field("paragraphs");
  custom.type = FieldClass::TEXT;
  custom.index = IndexMode::MATCH;
  custom.stored = true;
  custom.stored_resource = "_stored_embeddings_";

  auto& defaulted = b.field("body");
  defaulted.type = FieldClass::TEXT;
  defaulted.index = IndexMode::MATCH;
  defaulted.stored = true;

  auto s1 = b.build();
  EXPECT_EQ("_stored_embeddings_", s1->getFieldTypePtr("paragraphs")->storedResource_);
  EXPECT_EQ("_stored_", s1->getFieldTypePtr("body")->storedResource_);

  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef round;
  s1->toProto(&round, arena);
  auto s2 = Schema::fromProto(round);
  EXPECT_EQ("_stored_embeddings_", s2->getFieldTypePtr("paragraphs")->storedResource_);
  EXPECT_EQ("_stored_", s2->getFieldTypePtr("body")->storedResource_);
}

TEST_F(SchemaTest, storedResourceInheritedFromParent) {
  // A child inheriting from a parent with a non-default stored_resource
  // picks up the parent's choice.  Explicit override on the child wins.
  SchemaBuilder b;
  b.storedResource("_stored_embeddings_");
  b.storedResource("_stored_captions_");
  auto& parent = b.templ("_emb_");
  parent.type = FieldClass::TEXT;
  parent.index = IndexMode::MATCH;
  parent.stored = true;
  parent.stored_resource = "_stored_embeddings_";

  b.field("paragraphs").parent = "_emb_";

  auto& override_ = b.field("captions");
  override_.parent = "_emb_";
  override_.stored_resource = "_stored_captions_";

  auto s = b.build();
  EXPECT_EQ("_stored_embeddings_", s->getFieldTypePtr("paragraphs")->storedResource_);
  EXPECT_EQ("_stored_captions_", s->getFieldTypePtr("captions")->storedResource_);
}

TEST_F(SchemaTest, setPreservesStoredResource) {
  // MERGE rebuilds the whole graph from the AUTHORED source, so a base
  // field's proto-declared stored_resource must carry through a merge that
  // doesn't mention the field.  (Programmatic FieldType mutations are NOT
  // preserved: the source def is the single source of truth.)
  SchemaBuilder baseB;
  baseB.storedResource("_stored_embeddings_");
  auto& body = baseB.field("body");
  body.type = FieldClass::TEXT;
  body.index = IndexMode::MATCH;
  body.stored = true;
  body.stored_resource = "_stored_embeddings_";
  auto base = baseB.build();
  ASSERT_EQ("_stored_embeddings_", base->getFieldTypePtr("body")->storedResource_);

  SchemaBuilder mergeB;
  mergeB.field("price").type = FieldClass::INT;
  auto merged = mergeB.build(base.get());
  EXPECT_EQ("_stored_embeddings_", merged->getFieldTypePtr("body")->storedResource_);
  EXPECT_NE(nullptr, merged->getFieldTypePtr("price"));
}


TEST_F(SchemaTest, roundtrip) {
  auto original = Schema::createDefaultSchema();

  // Serialize to proto
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  original->toProto(&def, arena);

  // Deserialize back
  auto roundtripped = Schema::fromProto(def);

  // All fields from the original should be present with the same types and flags
  for (auto& [name, ft] : original->fieldTypeMap) {
    auto it = roundtripped->fieldTypeMap.find(name);
    ASSERT_NE(it, roundtripped->fieldTypeMap.end()) << "Missing field: " << name;
    EXPECT_EQ(ft->type(), it->second->type()) << "Type mismatch for field: " << name;
    EXPECT_EQ(ft->flags_, it->second->flags_) << "Flags mismatch for field: " << name;
    EXPECT_EQ(ft->isAbstract(), it->second->isAbstract()) << "Abstract mismatch for field: " << name;
  }

  // Same number of fields
  EXPECT_EQ(original->fieldTypeMap.size(), roundtripped->fieldTypeMap.size());
}


TEST_F(SchemaTest, toProtoEmitsAuthoredSourceDeterministically) {
  // toProto echoes the AUTHORED def: sparse presence, parent references, and
  // deterministic order (fields: id, _version_, then alpha; templates alpha).
  SchemaBuilder b;
  auto& z = b.field("zebra");
  z.type = FieldClass::INT;
  b.field("apple").parent = "_un";
  auto schema = b.build(Schema::createDefaultSchema().get());

  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef out;
  schema->toProto(&out, arena);

  ASSERT_GE(out.fields.size(), 4u);
  EXPECT_EQ("id", out.fields[0].first);
  EXPECT_EQ("_version_", out.fields[1].first);
  EXPECT_EQ("apple", out.fields[2].first);
  EXPECT_EQ("zebra", out.fields[3].first);

  // Sparse: zebra only authored `type`; nothing else materialized.
  const api::FieldDef* zebra = out.fields.at("zebra").operator->();
  ASSERT_NE(nullptr, zebra);
  EXPECT_TRUE(zebra->type.has_value());
  EXPECT_FALSE(zebra->index.has_value());
  EXPECT_FALSE(zebra->column.has_value());

  // Parent reference preserved (not resolved away).
  const api::FieldDef* apple = out.fields.at("apple").operator->();
  ASSERT_NE(nullptr, apple);
  EXPECT_EQ("_un", apple->parent);

  // Templates carried in their own map, alpha-ordered.
  ASSERT_GT(out.templates.size(), 0u);
  for (std::size_t i = 1; i < out.templates.size(); i++) {
    EXPECT_LT(out.templates[i - 1].first, out.templates[i].first);
  }
  EXPECT_NE(nullptr, out.templates.find("_un"));
}


TEST_F(SchemaTest, indexAndSearchWithExplicitField) {
  CollectionHelper ch;

  // Merge an explicit "title" TEXT field (whitespace+lowercase) onto the default schema.
  SchemaBuilder b;
  auto& titleField = b.field("title");
  titleField.type = FieldClass::TEXT;
  titleField.index = IndexMode::MATCH;
  b.analyzer(titleField, "whitespace", {"lowercase"});
  b.set(ch.collection());

  // Verify the collection has the new schema
  auto collSchema = ch.collection().getSchema();
  ASSERT_NE(nullptr, collSchema->getFieldTypePtr("title"));
  ASSERT_EQ(FieldType::TEXT, collSchema->getFieldTypePtr("title")->type());

  // Index a doc with the explicit "title" field
  Doc doc1 = {{"id", std::string("1")}, {"title", std::string("hello world")}};
  ch.index(doc1);
  ch.commit();

  // Search for "hello" should match
  auto& engine = ch.getSearchEngine();
  auto req = localReq(engine);
  req->collection("main")
     .topDocs("q")
     .matchQuery("title", "hello")
     .limit(10)
     .withStats();
  req->execute();

  ASSERT_OK(req);
  EXPECT_EQ(1, req->getMatchCount());

  // Clean up
  ch.collection().setSchema(Schema::createDefaultSchema());
}


TEST_F(SchemaTest, fieldClassDefaults) {
  SchemaBuilder b;
  // STRING field with no explicit flags - should get default index=MATCH, column=true
  b.field("str_field").type = FieldClass::STRING;
  // INT field with no explicit flags - should get default index=NONE, column=true
  b.field("int_field").type = FieldClass::INT;
  // TEXT field with no explicit flags - should get default index=MATCH, column=false
  b.field("text_field").type = FieldClass::TEXT;

  auto schema = b.build();

  auto* str = schema->getFieldTypePtr("str_field");
  ASSERT_NE(nullptr, str);
  EXPECT_TRUE(str->indexed());
  EXPECT_TRUE(str->hasColumn());

  auto* intF = schema->getFieldTypePtr("int_field");
  ASSERT_NE(nullptr, intF);
  EXPECT_FALSE(intF->indexed());
  EXPECT_TRUE(intF->hasColumn());

  auto* text = schema->getFieldTypePtr("text_field");
  ASSERT_NE(nullptr, text);
  EXPECT_TRUE(text->indexed());
  EXPECT_FALSE(text->hasColumn());
}


// RANGE and MATCH support numeric columns; GEO_POINT supports only RANGE.
// Absence = the type default.
TEST_F(SchemaTest, indexModeValidation) {
  auto trySchema = [](const char* name, FieldClass fc, std::optional<IndexMode> mode) {
    SchemaBuilder b;
    auto& f = b.field(name);
    f.type = fc;
    f.index = mode;
    return b.build();
  };

  EXPECT_TRUE(trySchema("price", FieldClass::INT, IndexMode::RANGE)->getFieldTypePtr("price")->rangeIndexed());
  EXPECT_TRUE(trySchema("score", FieldClass::FLOAT, IndexMode::RANGE)->getFieldTypePtr("score")->rangeIndexed());
  EXPECT_TRUE(trySchema("score", FieldClass::DOUBLE, IndexMode::RANGE)->getFieldTypePtr("score")->rangeIndexed());
  EXPECT_TRUE(trySchema("when", FieldClass::DATE, IndexMode::RANGE)->getFieldTypePtr("when")->rangeIndexed());
  EXPECT_TRUE(trySchema("location", FieldClass::GEO_POINT, IndexMode::RANGE)->getFieldTypePtr("location")->rangeIndexed());
  EXPECT_THROW(trySchema("title", FieldClass::TEXT, IndexMode::RANGE), SchemaError);
  EXPECT_THROW(trySchema("tag", FieldClass::STRING, IndexMode::RANGE), SchemaError);
  for (auto type : {FieldClass::INT, FieldClass::FLOAT, FieldClass::DOUBLE, FieldClass::DATE}) {
    auto schema = trySchema("value", type, IndexMode::MATCH);
    auto* field = schema->getFieldTypePtr("value");
    EXPECT_TRUE(field->indexed());
    EXPECT_TRUE(field->hasColumn());
    EXPECT_FALSE(field->rangeIndexed());
    EXPECT_FALSE(trySchema("value", type, std::nullopt)->getFieldTypePtr("value")->indexed());
    SchemaBuilder bad;
    auto& f = bad.field("value");
    f.type = type;
    f.index = IndexMode::MATCH;
    f.column = false;
    EXPECT_THROW(bad.build(), SchemaError);
  }
  EXPECT_THROW(trySchema("location", FieldClass::GEO_POINT, IndexMode::MATCH), SchemaError);
  EXPECT_THROW(trySchema("emb", FieldClass::VECTOR, IndexMode::MATCH), SchemaError);

  // Accepted modes map onto the internal flags
  EXPECT_TRUE(trySchema("tag", FieldClass::STRING, IndexMode::MATCH)->getFieldTypePtr("tag")->indexed());
  EXPECT_FALSE(trySchema("tag", FieldClass::STRING, IndexMode::NONE)->getFieldTypePtr("tag")->indexed());
  EXPECT_FALSE(trySchema("price", FieldClass::INT, IndexMode::NONE)->getFieldTypePtr("price")->indexed());

  // Absent: the type default applies
  EXPECT_TRUE(trySchema("tag", FieldClass::STRING, std::nullopt)->getFieldTypePtr("tag")->indexed());
  EXPECT_FALSE(trySchema("price", FieldClass::INT, std::nullopt)->getFieldTypePtr("price")->indexed());
}

TEST_F(SchemaTest, geoPointRoundTripsAndSurvivesMergeReconstruction) {
  SchemaBuilder b;
  auto& loc = b.field("location");
  loc.type = FieldClass::GEO_POINT;
  loc.index = IndexMode::RANGE;
  loc.multi = api::FieldDef::MultiMode::DEFAULT;

  auto schema = b.build();
  FieldType* location = schema->getFieldTypePtr("location");
  ASSERT_NE(nullptr, location);
  EXPECT_EQ(FieldType::GEO_POINT, location->type());
  EXPECT_TRUE(location->rangeIndexed());
  EXPECT_TRUE(location->hasColumn());
  EXPECT_TRUE(location->multiValued());

  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef persisted;
  schema->toProto(&persisted, arena);
  auto roundTripped = Schema::fromProto(persisted);
  EXPECT_EQ(FieldType::GEO_POINT,
            roundTripped->getFieldTypePtr("location")->type());
  EXPECT_TRUE(roundTripped->getFieldTypePtr("location")->rangeIndexed());

  SchemaBuilder mergeB;
  mergeB.field("quantity").type = FieldClass::INT;
  auto merged = mergeB.build(schema.get());
  FieldType* mergedLocation = merged->getFieldTypePtr("location");
  ASSERT_NE(nullptr, mergedLocation);
  EXPECT_EQ(FieldType::GEO_POINT, mergedLocation->type());
  EXPECT_TRUE(mergedLocation->rangeIndexed());
  EXPECT_TRUE(mergedLocation->multiValued());
}

TEST_F(SchemaTest, rangeRoundTripsAndRequiresColumn) {
  SchemaBuilder b;
  auto& price = b.field("price");
  price.type = FieldClass::INT;
  price.index = IndexMode::RANGE;
  auto schema = b.build();
  ASSERT_TRUE(schema->getFieldTypePtr("price")->rangeIndexed());
  ASSERT_TRUE(schema->getFieldTypePtr("price")->hasColumn());

  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef roundTrip;
  schema->toProto(&roundTrip, arena);
  auto roundTripped = Schema::fromProto(roundTrip);
  EXPECT_TRUE(roundTripped->getFieldTypePtr("price")->rangeIndexed());

  SchemaBuilder mergeB;
  mergeB.field("quantity").type = FieldClass::INT;
  auto merged = mergeB.build(schema.get());
  EXPECT_TRUE(merged->getFieldTypePtr("price")->rangeIndexed());

  SchemaBuilder badB;
  auto& bad = badB.field("bad");
  bad.type = FieldClass::DOUBLE;
  bad.index = IndexMode::RANGE;
  bad.column = false;
  EXPECT_THROW(badB.build(), SchemaError);
}


// toProto echoes the authored def: an explicitly-set index mode survives, an
// unset one stays absent (the type default is applied at resolve time, not
// materialized into the source).
TEST_F(SchemaTest, indexModeToProto) {
  SchemaBuilder b;
  auto& tag = b.field("tag");
  tag.type = FieldClass::STRING;
  tag.index = IndexMode::MATCH;
  b.field("price").type = FieldClass::INT;

  auto schema = b.build();
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef out;
  schema->toProto(&out, arena);

  const api::FieldDef* tagOut = out.fields.at("tag").operator->();
  ASSERT_NE(nullptr, tagOut);
  ASSERT_TRUE(tagOut->index.has_value());
  EXPECT_EQ(IndexMode::MATCH, *tagOut->index);

  const api::FieldDef* priceOut = out.fields.at("price").operator->();
  ASSERT_NE(nullptr, priceOut);
  EXPECT_FALSE(priceOut->index.has_value()) << "unset index stays absent in the authored echo";
}


TEST_F(SchemaTest, missingFieldClass) {
  SchemaBuilder b;
  // Field with no type and no parent - should error
  b.field("broken");
  EXPECT_THROW(b.build(), SchemaError);
}


TEST_F(SchemaTest, schemaPersistence) {
  CollectionHelper ch;

  // Set a custom schema with an explicit "title" field
  SchemaBuilder b;
  auto& titleField = b.field("title");
  titleField.type = FieldClass::TEXT;
  titleField.index = IndexMode::MATCH;
  b.analyzer(titleField, "whitespace", {"lowercase"});
  b.set(ch.collection());

  // Verify gen was assigned
  auto schema = ch.collection().getSchema();
  EXPECT_GT(schema->gen_, (uint64_t)0);
  uint64_t gen = schema->gen_;

  auto& dir = *ch.collection().getShard()->getDirectory();
  auto manifest = readDurableIndexInfo(dir);
  ASSERT_TRUE(manifest->schema);
  EXPECT_EQ(gen, manifest->schema->version.generation());
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef persistedDef;
  auto persistedSchema = SchemaCache{}.load(dir, *manifest);
  persistedSchema->toProto(&persistedDef, arena);

  // The persisted def should contain "title" field
  const api::FieldDef* title = persistedDef.fields.at("title").operator->();
  ASSERT_NE(nullptr, title) << "Persisted schema should contain 'title' field";
  EXPECT_EQ(FieldClass::TEXT, *title->type);

  ch.collection().setSchema(Schema::createDefaultSchema());
}


TEST_F(SchemaTest, schemaGenIncrements) {
  CollectionHelper ch;

  // Set schema first time
  SchemaBuilder b1;
  b1.field("field1").type = FieldClass::STRING;
  b1.set(ch.collection());
  uint64_t gen1 = ch.collection().getSchema()->gen_;

  // Set schema second time
  SchemaBuilder b2;
  b2.field("field2").type = FieldClass::INT;
  b2.set(ch.collection());
  uint64_t gen2 = ch.collection().getSchema()->gen_;

  EXPECT_GT(gen2, gen1) << "Schema gen should increment on each setSchema";

  auto manifest = readDurableIndexInfo(*ch.collection().getShard()->getDirectory());
  EXPECT_EQ(gen2, manifest->schema->version.generation());

  ch.collection().setSchema(Schema::createDefaultSchema());
}


TEST_F(SchemaTest, schemaGenWrittenToIndexInfo) {
  CollectionHelper ch;

  // Set a custom schema
  SchemaBuilder b;
  auto& f = b.field("title");
  f.type = FieldClass::TEXT;
  f.index = IndexMode::MATCH;
  b.analyzer(f, "whitespace");
  b.set(ch.collection());
  uint64_t expectedGen = ch.collection().getSchema()->gen_;

  // Index a doc and commit so IndexInfo gets written
  Doc doc = {{"id", std::string("1")}, {"title_s", std::string("test")}};
  ch.index(doc);
  ch.commit();

  // Read IndexInfo directly and check schema_gen
  auto& dir = *ch.collection().getShard()->getDirectory();
  auto stored = test::readDurableIndexInfo(dir);
  const auto& indexInfo = *stored;
  EXPECT_EQ(expectedGen, indexInfo.schema->version.generation()) << "IndexInfo should contain the current schema_gen";

  // Check that SegmentInfo also has schema_gen
  ASSERT_GT(indexInfo.segments.size(), 0u);
  EXPECT_EQ(expectedGen, indexInfo.segments[0].schema.version.generation()) << "SegmentInfo should have schema_gen";

  ch.collection().setSchema(Schema::createDefaultSchema());
}


TEST_F(SchemaTest, schemaLoadOnRestart) {
  LuxirConfig config;
  config.store.backend = "ram";
  LuxirNode node(config);
  CollectionHelper ch(node);

  // Set a custom schema with "title" field
  SchemaBuilder b;
  auto& f = b.field("title");
  f.type = FieldClass::TEXT;
  f.index = IndexMode::MATCH;
  b.analyzer(f, "whitespace", {"lowercase"});
  b.set(ch.collection());
  uint64_t schemaGen = ch.collection().getSchema()->gen_;

  // Index and commit so IndexInfo has schema_gen
  Doc doc = {{"id", std::string("1")}, {"title_s", std::string("test")}};
  ch.index(doc);
  ch.commit();

  ch.getIndexWriter()->close();
  CommitSnapshotRegistry reopenedSnapshots(*ch.collection().getShard()->getDirectory());
  IndexWriter reopened(reopenedSnapshots);
  auto loadedSchema = reopened.getSchema();
  EXPECT_EQ(schemaGen, loadedSchema->gen_);

  // The loaded schema should have the "title" field
  auto* titleFt = loadedSchema->getFieldTypePtr("title");
  ASSERT_NE(nullptr, titleFt) << "Loaded schema should contain 'title' field";
  EXPECT_EQ(FieldType::TEXT, titleFt->type());

  // It should also have default fields that were merged in
  EXPECT_NE(nullptr, loadedSchema->getFieldTypePtr("id"));
  EXPECT_NE(nullptr, loadedSchema->getFieldTypePtr("title_s"));
}

TEST_F(SchemaTest, sourceDef) {
  // Verify that sourceDef_ preserves the original SchemaDef (including parent
  // references and the fields/templates split).
  SchemaBuilder b;
  auto& parent = b.templ("_un");
  parent.type = FieldClass::TEXT;
  parent.index = IndexMode::MATCH;
  b.analyzer(parent, "whitespace", {"lowercase"});
  b.field("title").parent = "_un";

  auto schema = b.build();
  ASSERT_FALSE(schema->sourceDef_.empty());

  // Parse back the sourceDef and verify it has parent references
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef roundtripped;
  std::span<const char> sourceBytes(schema->sourceDef_.data(), schema->sourceDef_.size());
  auto paddedSourceBytes = api::copyToPaddedInput(std::as_bytes(sourceBytes), arena);
  ASSERT_TRUE(api::decode(roundtripped, paddedSourceBytes, arena));

  const api::FieldDef* title = roundtripped.fields.at("title").operator->();
  ASSERT_NE(nullptr, title);
  EXPECT_EQ("_un", title->parent) << "sourceDef should preserve parent references";
  EXPECT_NE(nullptr, roundtripped.templates.find("_un"))
    << "templates persist in their own map";
}


// Keep the parser, schema compiler, and persisted source on the same path in
// these fixtures. Returned schemas own all resolved state after this arena dies.
static std::shared_ptr<Schema> schemaJson(std::string_view json, const Schema* base = nullptr) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string error;
  if (!api::read_json(def, json, arena, &error)) throw std::runtime_error(error);
  return Schema::fromProto(def, base);
}

static std::string authoredJson(const Schema& schema) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  schema.toProto(&def, arena);
  std::string json;
  if (!api::write_json(def, json)) throw std::runtime_error("schema JSON encode failed");
  return json;
}

TEST_F(SchemaTest, multiModesJsonBinaryAndViews) {
  auto schema = schemaJson(R"({"templates":{
    "_array":{"type":"int","multi":"array","variants":{"d":"double"}}
  },"fields":{
    "n":{"type":"int","multi":"set"}, "a":{"parent":"_array"},
    "t":{"type":"text","multi":true,"variants":{"n":"int"}},
    "f":{"type":"float","multi":true}, "dt":{"type":"date","multi":"array"},
    "s":{"type":"string","multi":true},
    "indexed_array":{"type":"string","multi":"array"},
    "text_array":{"type":"text","multi":"array","variants":{"s":"string"}},
    "c":{"type":"string","index":"none","multi":"array"},
    "v":{"type":"vector","multi":"array"}, "g":{"type":"geo_point","multi":true},
    "one":{"type":"double","multi":false}
  }})");
  for (auto name : {"n", "f", "s", "t__n"}) EXPECT_TRUE(schema->physical(name)->multiSet()) << name;
  for (auto name : {"a", "a__d", "t", "dt", "c", "v", "g", "indexed_array", "text_array", "text_array__s"}) {
    EXPECT_TRUE(schema->physical(name)->multiArray()) << name;
  }
  EXPECT_FALSE(schema->physical("one")->multiValued());
  EXPECT_TRUE(schema->physical("x_array__d")->multiArray());
  auto json = authoredJson(*schema);
  EXPECT_NE(std::string::npos, json.find(R"("multi":"set")"));
  auto sameProperties = [&](const Schema& copy) {
    auto before = schema->signatures(true), after = copy.signatures(true);
    ASSERT_EQ(before.size(), after.size());
    for (const auto& [name, sig] : before) EXPECT_EQ(sig.properties, after.at(name).properties) << name;
  };
  sameProperties(*schemaJson(json));
  EXPECT_EQ(schema->sourceDef_, schemaJson(json)->sourceDef_);
  std::pmr::monotonic_buffer_resource arena;
  sameProperties(*Schema::fromStored(schema->storedInfo(arena), schema->binding));
  EXPECT_EQ("true", schema->signatures().at("n").properties.at("multi"));
  EXPECT_EQ("true", schema->signatures().at("t").properties.at("multi"));
  EXPECT_EQ("true", schema->signatures().at("t__n").properties.at("multi"));
  auto defaults = Schema::createDefaultSchema();
  for (auto suffix : {"x_is", "x_fs", "x_ds", "x_dts", "x_ss"}) {
    EXPECT_TRUE(defaults->physical(suffix)->multiSet()) << suffix;
  }
  EXPECT_TRUE(defaults->physical("x_vs")->multiArray());
  EXPECT_TRUE(defaults->physical("author_names")->multiArray());
  EXPECT_TRUE(defaults->physical("author_names__s")->multiSet());
  EXPECT_EQ(defaults->sourceDef_, schemaJson(authoredJson(*defaults))->sourceDef_);
}

TEST_F(SchemaTest, declaredModesSurviveTypeChangingInheritance) {
  auto original = schemaJson(R"({"templates":{
    "_default":{"type":"text","multi":true,"variants":{"s":"string"}},
    "_set":{"type":"int","multi":"set","variants":{"t":"text"}},
    "_array":{"type":"text","multi":"array"}
  },"fields":{
    "n":{"parent":"_default","type":"int"},
    "s":{"parent":"_set","type":"string"},
    "a":{"parent":"_array","type":"double"}
  }})");
  auto json = authoredJson(*original);
  auto copy = schemaJson(json);
  EXPECT_EQ(original->sourceDef_, copy->sourceDef_);
  for (auto name : {"n", "n__s", "s"}) EXPECT_TRUE(copy->physical(name)->multiSet()) << name;
  for (auto name : {"s__t", "a"}) EXPECT_TRUE(copy->physical(name)->multiArray()) << name;
  EXPECT_THROW(schemaJson(R"({"fields":{"s":{"parent":"_set","type":"text"}}})", copy.get()), SchemaError);
  EXPECT_TRUE(schemaJson(R"({"fields":{"s":{"parent":"_array","type":"string"}}})", copy.get())->physical("s")->multiArray());
}

TEST_F(SchemaTest, multiModeValidationAndHistory) {
  for (auto type : {"text", "vector", "geo_point"}) {
    EXPECT_THROW(schemaJson(std::format(R"({{"fields":{{"f":{{"type":"{}","multi":"set"}}}}}})", type)), SchemaError);
  }
  EXPECT_TRUE(schemaJson(R"({"fields":{"s":{"type":"string","multi":"array"}}})")->physical("s")->multiArray());
  EXPECT_TRUE(schemaJson(R"({"fields":{"n":{"type":"int","multi":"set","variants":{"t":"text"}}}})")->physical("n__t")->multiArray());
  for (auto value : {"null", "1", "{}", R"("default")", R"("unknown")"}) {
    EXPECT_THROW(schemaJson(std::format(R"({{"fields":{{"f":{{"type":"int","multi":{}}}}}}})", value)), std::runtime_error);
  }
  SchemaBuilder invalid;
  invalid.field("f").type = FieldClass::INT;
  auto& bad = invalid.field("bad");
  bad.multi = (api::FieldDef::MultiMode)99;
  bad.type = FieldClass::INT;
  EXPECT_THROW(invalid.build(), SchemaError);
  auto before = schemaJson(R"({"fields":{"f":{"type":"int","multi":true,"variants":{"d":"double"}}}})")->withHistory(SchemaBinding(api::SchemaReference{"t0", "", {0, 0, 10, 1}}), nullptr);
  auto same = schemaJson(R"({"fields":{"f":{"type":"int","multi":"set","variants":{"d":"double"}}}})")->withHistory(SchemaBinding(api::SchemaReference{"t0", "", {0, 0, 11, 1}}), before.get());
  EXPECT_EQ(10u, same->introduction("f"));
  auto after = schemaJson(R"({"fields":{"f":{"type":"int","multi":"array","variants":{"d":"double"}}}})")->withHistory(SchemaBinding(api::SchemaReference{"t0", "", {0, 0, 12, 1}}), same.get());
  EXPECT_EQ(12u, after->introduction("f"));
  EXPECT_EQ(12u, after->introduction("f__d"));
}

TEST_F(SchemaTest, identicalDefinitionsKeepIntroductionHistory) {
  constexpr auto def = R"({"fields":{"title":"text","tags":{"type":"string","multi":"array"}}})";
  SchemaBinding firstVersion(api::SchemaReference{"t0", "", {0, 0, 10, 1}});
  SchemaBinding nextVersion(api::SchemaReference{"t0", "", {0, 0, 11, 1}});
  auto first = schemaJson(def)->withHistory(firstVersion, nullptr);
  auto next = schemaJson(def)->withHistory(nextVersion, first.get());
  EXPECT_EQ(10u, next->introduction("title"));
  EXPECT_EQ(first->introducedGen, next->introducedGen);
  EXPECT_EQ(first->sourceDef_, next->sourceDef_);
  std::pmr::monotonic_buffer_resource arena;
  auto reopened = Schema::fromStored(next->storedInfo(arena), nextVersion);
  EXPECT_EQ(next->introducedGen, reopened->introducedGen);
}

// A name that is no longer declared gets the definition of a template, however old that is.
TEST_F(SchemaTest, droppedDeclarationHasTheTemplateSinceThen) {
  constexpr std::string_view TEMPLATE = R"("templates":{"_t":{"type":"text","analyzer":"whitespace","variants":{"e":{"type":"text","analyzer":"english","endpos":true}}}})";
  auto binding = [](uint64_t gen) { return SchemaBinding(api::SchemaReference{"t0", "", {0, 0, gen, 1}}); };
  auto define = [&](uint64_t gen, std::string_view fields, const Schema* previous) {
    return schemaJson(std::format("{{{}{}}}", TEMPLATE, fields))->withHistory(binding(gen), previous);
  };
  auto declared = define(10, R"(,"fields":{"title_t":{"type":"text","analyzer":"english"},"same_t":{"parent":"_t"}})", nullptr);
  auto dropped = define(11, "", declared.get());
  auto later = define(12, "", dropped.get());
  std::pmr::monotonic_buffer_resource arena;
  auto reopened = Schema::fromStored(later->storedInfo(arena), binding(12));
  auto again = define(13, R"(,"fields":{"title_t":{"parent":"_t"}})", reopened.get());
  EXPECT_EQ(10u, declared->introduction("title_t"));
  for (const auto& schema : {dropped, later, reopened, again}) {
    for (auto name : {"title_t", "title_t__e", "title_t__e__endpos_"}) EXPECT_EQ(11u, schema->introduction(name)) << name << " in " << schema->gen_;
    for (auto name : {"same_t", "same_t__e", "same_t__e__endpos_", "other_t", "other_t__e"}) EXPECT_EQ(10u, schema->introduction(name)) << name << " in " << schema->gen_;
  }
  EXPECT_EQ(14u, define(14, R"(,"fields":{"title_t":{"type":"text","analyzer":"english"}})", again.get())->introduction("title_t"));

  // Without its parent, a name has no definition for a while.
  auto items = define(20, R"(,"fields":{"items":"nested","items.title_t":{"type":"text","analyzer":"english"}})", nullptr);
  auto none = define(21, "", items.get());
  EXPECT_EQ(nullptr, none->getFieldTypePtr("items.title_t"));
  reopened = Schema::fromStored(none->storedInfo(arena), binding(21));
  EXPECT_EQ(22u, define(22, R"(,"fields":{"items":"nested"})", reopened.get())->introduction("items.title_t"));
}

TEST_F(SchemaTest, dateUnitsInheritanceAndWirePresence) {
  auto schema = schemaJson(R"({"templates":{
    "_ns":{"type":"date","unit":"ns"}, "_child":{"parent":"_ns"}
  },"fields":{
    "plain":"date", "inherited":{"parent":"_child"},
    "millis":{"parent":"_ns","unit":"ms"},
    "with_variant":{"type":"date","variants":{"ns":{"parent":"_ns"}}}
  }})");
  for (auto name : {"inherited", "dynamic_child", "with_variant__ns"}) {
    EXPECT_EQ(DateUnit::NANOS, ((DateFieldType*)schema->physical(name))->unit) << name;
  }
  for (auto name : {"plain", "millis", "with_variant"}) {
    EXPECT_EQ(DateUnit::MILLIS, ((DateFieldType*)schema->physical(name))->unit) << name;
  }
  auto signatures = schema->signatures(true);
  EXPECT_EQ("\"ms\"", signatures.at("plain").properties.at("unit"));
  EXPECT_EQ("\"ns\"", signatures.at("inherited").properties.at("unit"));
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef source;
  schema->toProto(&source, arena);
  EXPECT_FALSE(source.fields.at("inherited")->unit);
  EXPECT_EQ(api::FieldDef::DateUnit::MS, source.fields.at("millis")->unit);
  EXPECT_EQ(api::FieldDef::DateUnit::NS, source.templates.at("_ns")->unit);
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(source, bytes));
  api::SchemaDef decoded;
  ASSERT_TRUE(api::decode(decoded, api::copyToPaddedInput(bytes, arena), arena));
  EXPECT_EQ(schema->sourceDef_, Schema::fromProto(decoded)->sourceDef_);
  auto json = authoredJson(*schema);
  EXPECT_NE(std::string::npos, json.find("\"unit\":\"ns\""));
  EXPECT_NE(std::string::npos, json.find("\"unit\":\"ms\""));
  EXPECT_EQ(schema->sourceDef_, schemaJson(json)->sourceDef_);
}

TEST_F(SchemaTest, dateUnitRequiresDateAndKnownUnit) {
  for (auto json : {
      R"({"fields":{"bad":{"type":"int","unit":"ms"}}})",
      R"({"fields":{"bad":{"type":"date","unit":77}}})",
      R"({"fields":{"bad":{"type":"date","unit":"us"}}})"}) {
    EXPECT_THROW(schemaJson(json), std::exception) << json;
  }
  SchemaBuilder invalid;
  auto& field = invalid.field("bad");
  field.type = FieldClass::DATE;
  field.unit = (api::FieldDef::DateUnit)77;
  EXPECT_THROW(invalid.build(), SchemaError);
}

TEST_F(SchemaTest, dateUnitChangesAreRejectedWithoutInspectingData) {
  CollectionHelper helper;
  SchemaBuilder original;
  auto& parent = original.templ("_ns");
  parent.type = FieldClass::DATE;
  parent.unit = api::FieldDef::DateUnit::NS;
  auto& owner = original.field("when_dt");
  owner.parent = "_ns";
  original.variant(owner, "copy").parent = "_ns";
  original.set(helper.collection()); // new declaration can replace a suffix-template instance
  for (bool withData : {false, true}) {
    if (withData) {
      ASSERT_TRUE(helper.index(flatdoc("id", "one", "when_dt", 1), UpdateMessage::COMMIT).success);
    }
    SchemaBuilder change;
    auto& inherited = change.templ("_ns");
    inherited.type = FieldClass::DATE;
    inherited.unit = api::FieldDef::DateUnit::MS;
    EXPECT_THROW(change.set(helper.collection()), SchemaError);
    SchemaBuilder direct;
    auto& field = direct.field("when_dt");
    field.type = FieldClass::DATE;
    field.unit = api::FieldDef::DateUnit::MS;
    EXPECT_THROW(direct.set(helper.collection()), SchemaError);
    EXPECT_THROW(direct.replaceAll(helper.collection()), SchemaError);
    EXPECT_EQ(DateUnit::NANOS, ((DateFieldType*)helper.collection().getSchema()->physical("when_dt"))->unit);
  }
  SchemaBuilder variantChange;
  auto& sameOwner = variantChange.field("when_dt");
  sameOwner.parent = "_ns";
  auto& variant = variantChange.variant(sameOwner, "copy");
  variant.type = FieldClass::DATE;
  variant.unit = api::FieldDef::DateUnit::MS;
  EXPECT_THROW(variantChange.set(helper.collection()), SchemaError);
  EXPECT_NO_THROW(original.set(helper.collection()));
}

TEST_F(SchemaTest, longTermsInheritanceAndWirePresence) {
  auto s = schemaJson(R"({"templates":{
    "_strict":{"type":"string","long_terms":"reject"},
    "_child":{"parent":"_strict"},
    "_loose":{"parent":"_child","long_terms":"truncate"},
    "_hash":{"parent":"_child","long_terms":"hash128"}
  },"fields":{
    "plain":"string", "text":"text", "column":{"type":"string","index":"none"},
    "inherited":{"parent":"_child"},
    "title":{"type":"text","long_terms":"reject","defaults":{"value":"self"},"variants":{
      "s":{"parent":"_child"}, "loose":{"parent":"_child","long_terms":"truncate"}, "raw":"string"
    }}
  }})");
  for (auto name : {"inherited", "title", "title__s", "dynamic_child"}) {
    EXPECT_EQ(TermPolicy::REJECT, s->physical(name)->longTerms) << name;
  }
  for (auto name : {"plain", "text", "column", "title__raw", "dynamic_hash", "id"}) {
    EXPECT_EQ(TermPolicy::HASH128, s->physical(name)->longTerms) << name;
  }
  for (auto name : {"title__loose", "dynamic_loose"}) {
    EXPECT_EQ(TermPolicy::TRUNCATE, s->physical(name)->longTerms) << name;
  }
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef out;
  s->toProto(&out, arena);
  EXPECT_FALSE(out.fields.at("plain")->long_terms);
  EXPECT_FALSE(out.fields.at("inherited")->long_terms);
  EXPECT_EQ(api::FieldDef::LongTerms::TRUNCATE, out.templates.at("_loose")->long_terms);
  EXPECT_EQ(api::FieldDef::LongTerms::HASH128, out.templates.at("_hash")->long_terms);
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(out, bytes));
  api::SchemaDef decoded;
  ASSERT_TRUE(api::decode(decoded, api::copyToPaddedInput(bytes, arena), arena));
  EXPECT_EQ(s->sourceDef_, Schema::fromProto(decoded)->sourceDef_);
  auto json = authoredJson(*s);
  EXPECT_NE(std::string::npos, json.find("\"long_terms\":\"truncate\""));
  EXPECT_NE(std::string::npos, json.find("\"long_terms\":\"reject\""));
  EXPECT_NE(std::string::npos, json.find("\"long_terms\":\"hash128\""));
  EXPECT_EQ(s->sourceDef_, schemaJson(json)->sourceDef_);
}

TEST_F(SchemaTest, longTermsRequiresEligibleTypeAndKnownPolicy) {
  for (auto policy : {"hash128", "truncate", "reject"}) {
    for (auto type : {"int", "float", "double", "date", "vector", "geo_point"}) {
      auto json = std::format(R"({{"fields":{{"{}":{{"type":"{}","long_terms":"{}"}}}}}})",
                              "bad", type, policy);
      SCOPED_TRACE(json);
      EXPECT_THROW(schemaJson(json), SchemaError);
    }
    EXPECT_NO_THROW(schemaJson(std::format(
        R"({{"fields":{{"id":{{"type":"id","long_terms":"{}"}}}}}})", policy)));
    EXPECT_THROW(schemaJson(std::format(
        R"({{"fields":{{"bad":{{"type":"string","index":"none","long_terms":"{}"}}}}}})", policy)), SchemaError);
  }
  for (auto json : {
      R"({"templates":{"_s":{"type":"string","long_terms":"reject"}},"fields":{"bad":{"parent":"_s","index":"none"}}})",
      R"({"templates":{"_s":{"type":"string","long_terms":"reject"}},"fields":{"bad":{"parent":"_s","type":"int"}}})",
      R"({"fields":{"bad":{"type":"text","variants":{"s":{"type":"string","index":"none","long_terms":"truncate"}}}}})"}) {
    SCOPED_TRACE(json);
    EXPECT_THROW(schemaJson(json), SchemaError);
  }
  EXPECT_THROW(schemaJson(R"({"fields":{"bad":{"type":"string","long_terms":"unknown"}}})"), std::runtime_error);
  EXPECT_THROW(schemaJson(R"({"fields":{"bad":{"type":"string","long_terms":99}}})"), std::runtime_error);
  SchemaBuilder b;
  b.field("bad").type = FieldClass::TEXT;
  b.field("bad").long_terms = (api::FieldDef::LongTerms)-1;
  EXPECT_THROW(b.build(), SchemaError);
  // TEXT accepts the policy independently of its index mode.
  EXPECT_NO_THROW(schemaJson(R"({"fields":{"body":{"type":"text","index":"none","long_terms":"reject"}}})"));
}

TEST_F(SchemaTest, indexOptionsAndNormsMapToPostingFlags) {
  auto s = schemaJson(R"({"templates":{"_m":{"type":"text","index_options":"docs","norms":false}},
    "fields":{
      "body":"text",
      "docs":{"type":"text","index_options":"docs"},
      "freqs":{"type":"text","index_options":"freqs","norms":false},
      "lean":{"type":"text","norms":false},
      "child":{"parent":"_m","index_options":"positions"}
    }})");
  auto flags = [&](std::string_view name) { return s->physical(name)->segmentFlags(); };
  EXPECT_TRUE(FieldType::hasPositions(flags("body")));
  EXPECT_TRUE(FieldType::hasNorms(FieldType::TEXT, flags("body")));
  EXPECT_FALSE(FieldType::hasFreqs(flags("docs")));
  EXPECT_FALSE(FieldType::hasNorms(FieldType::TEXT, flags("docs")));
  EXPECT_FALSE(FieldType::hasFreqs(flags("log_m")));
  // norms: false adds nothing at docs, so both fields are physically identical.
  EXPECT_EQ(flags("docs"), flags("log_m"));
  EXPECT_TRUE(FieldType::hasFreqs(flags("freqs")));
  EXPECT_FALSE(FieldType::hasPositions(flags("freqs")));
  EXPECT_FALSE(FieldType::hasNorms(FieldType::TEXT, flags("freqs")));
  EXPECT_TRUE(FieldType::hasPositions(flags("lean")));
  EXPECT_FALSE(FieldType::hasNorms(FieldType::TEXT, flags("lean")));
  EXPECT_TRUE(FieldType::hasPositions(flags("child")));
  EXPECT_FALSE(FieldType::hasNorms(FieldType::TEXT, flags("child")));
  EXPECT_EQ("\"docs\"", s->signatures().at("docs").properties.at("index_options"));
  EXPECT_EQ("false", s->signatures().at("lean").properties.at("norms"));
  EXPECT_NE(schemaJson(R"({"fields":{"body":"text"}})")->signatures().at("body").properties,
            schemaJson(R"({"fields":{"body":{"type":"text","norms":false}}})")->signatures().at("body").properties);

  auto json = authoredJson(*s);
  EXPECT_NE(std::string::npos, json.find("\"index_options\":\"docs\""));
  EXPECT_NE(std::string::npos, json.find("\"norms\":false"));
  EXPECT_EQ(s->sourceDef_, schemaJson(json)->sourceDef_);
}

TEST_F(SchemaTest, indexOptionsAndNormsAreTextOnly) {
  for (auto property : {R"("index_options":"docs")", R"("norms":false)", R"("offsets":false)", R"("stored_phrases":false)"}) {
    for (auto type : {"string", "int", "date", "vector", "geo_point"}) {
      auto json = std::format(R"({{"fields":{{"bad":{{"type":"{}",{}}}}}}})", type, property);
      SCOPED_TRACE(json);
      EXPECT_THROW(schemaJson(json), SchemaError);
    }
  }
  EXPECT_THROW(schemaJson(R"({"fields":{"bad":{"type":"text","index_options":"docs","norms":true}}})"),
               SchemaError);
  EXPECT_THROW(schemaJson(R"({"fields":{"bad":{"type":"text","index_options":"offsets"}}})"),
               std::runtime_error);
  SchemaBuilder b;
  b.field("bad").type = FieldClass::TEXT;
  b.field("bad").index_options = (api::FieldDef::IndexOptions) 7;
  EXPECT_THROW(b.build(), SchemaError);
}

TEST_F(SchemaTest, offsetsInherit) {
  auto schema = schemaJson(R"({"templates":{"_text":{"type":"text","offsets":false}},
    "fields":{"off":{"parent":"_text"},"on":{"parent":"_text","offsets":true},"default":"text"}})");
  auto signatures = schema->signatures();
  EXPECT_EQ("false", signatures.at("off").properties.at("offsets"));
  EXPECT_EQ("true", signatures.at("on").properties.at("offsets"));
  EXPECT_EQ("true", signatures.at("default").properties.at("offsets"));
  EXPECT_EQ(schema->sourceDef_, schemaJson(authoredJson(*schema))->sourceDef_);
}

TEST_F(SchemaTest, storedPhrasesInheritAndAffectOnlyTheSchemaSignature) {
  const auto enabled = R"({"templates":{"_text":{"type":"text","index_options":"freqs","stored_phrases":true}},
    "fields":{"msg":{"parent":"_text"},"off":{"parent":"_text","stored_phrases":false},"default":"text",
              "raw":{"type":"string","stored":true,"variants":{"text":{"parent":"_text"}}}}})";
  auto schema = schemaJson(enabled);
  auto properties = schema->signatures();
  EXPECT_EQ("true", properties.at("msg").properties.at("stored_phrases"));
  EXPECT_EQ("true", properties.at("raw__text").properties.at("stored_phrases"));
  EXPECT_EQ("false", properties.at("off").properties.at("stored_phrases"));
  EXPECT_EQ("false", properties.at("default").properties.at("stored_phrases"));
  auto changed = schemaJson(R"({"fields":{"msg":{"type":"text","index_options":"freqs"}}})", schema.get());
  EXPECT_EQ(schema->physical("msg")->segmentFlags(), changed->physical("msg")->segmentFlags());
  EXPECT_NE(properties.at("msg").properties, changed->signatures().at("msg").properties);
  EXPECT_EQ(schema->sourceDef_, schemaJson(authoredJson(*schema))->sourceDef_);
}

TEST_F(SchemaTest, storedPhrasesRequireTheLogicalStoredSource) {
  for (auto json : {
      R"({"fields":{"msg":{"type":"text","stored":false,"stored_phrases":true}}})",
      R"({"fields":{"raw":{"type":"string","variants":{"text":{"type":"text","stored_phrases":true}}}}})",
  }) {
    EXPECT_THROW(schemaJson(json), SchemaError) << json;
  }
  CollectionHelper target("stored_phrases_schema");
  SchemaBuilder schema;
  auto& field = schema.field("msg");
  field.type = api::FieldDef::FieldClass::TEXT;
  field.stored = false;
  field.stored_phrases = true;
  EXPECT_THROW(schema.set(target.collection()), SchemaError);
}

TEST_F(SchemaTest, indexSortValidationRoundTripAndSetSemantics) {
  auto s = schemaJson(R"({"templates":{"_i":"int","_nested":"nested"},"fields":{"ts":"date","name":"string","price":"float",
    "body":"text","loc":"geo_point","vec":{"type":"vector","dims":2},"raw":{"type":"string","index":"none"}},
    "index_sort":{"keys":[{"field":"ts"}]}})");
  EXPECT_EQ("ts", describe(s->indexSort));
  auto json = authoredJson(*s);
  EXPECT_NE(std::string::npos, json.find(R"("index_sort":{"keys":[{"field":"ts"}]})"));
  EXPECT_EQ(s->sourceDef_, schemaJson(json)->sourceDef_);
  std::pmr::monotonic_buffer_resource arena;
  EXPECT_EQ("ts", describe(Schema::fromStored(s->storedInfo(arena), s->binding)->indexSort));

  // Several keys with orders and missing modes round-trip.
  auto multi = schemaJson(R"({"index_sort":{"keys":[{"field":"name","missing":"first"},
    {"field":"ts","order":"desc"},{"field":"price"},{"field":"loc","order":"hilbert"}]}})", s.get());
  EXPECT_EQ("name:missing_first,ts:desc,price,loc:hilbert", describe(multi->indexSort));
  EXPECT_EQ(describe(multi->indexSort),
            describe(Schema::fromStored(multi->storedInfo(arena), multi->binding)->indexSort));
  EXPECT_EQ(*multi->indexSort, *Schema::fromStored(multi->storedInfo(arena), multi->binding)->indexSort);
  auto nanos = schemaJson(R"({"fields":{"ts":{"type":"date","unit":"ns"}}})", s.get());
  EXPECT_NE(*s->indexSort, *nanos->indexSort);
  EXPECT_NE(std::string::npos, authoredJson(*multi).find(R"("order":"desc")")) << authoredJson(*multi);

  // A SET without index_sort keeps it, a template instance is accepted, and
  // one without keys clears it.
  EXPECT_EQ("ts", describe(schemaJson(R"({"fields":{"n":"int"}})", s.get())->indexSort));
  EXPECT_EQ("n_i", describe(schemaJson(R"({"index_sort":{"keys":[{"field":"n_i"}]}})", s.get())->indexSort));
  auto cleared = schemaJson(R"({"index_sort":{}})", s.get());
  EXPECT_EQ(nullptr, cleared->indexSort);
  EXPECT_EQ(std::string::npos, authoredJson(*cleared).find("index_sort"));
  EXPECT_EQ(nullptr, schemaJson(R"({"fields":{"n":"int"}})", cleared.get())->indexSort);

  ASSERT_NE(nullptr, s->getFieldTypePtr("items_nested.price_i"));
  for (auto keys : {R"({"field":"missing"})", R"({"field":"_i"})", R"({"field":"body"})", R"({"field":"vec"})", R"({"field":"raw"})",
                    R"({"field":"ts","order":256})", R"({"field":"ts","missing":9})", R"({"field":"items_nested.price_i"})",
                    R"({"field":"loc"})", R"({"field":"ts","order":"hilbert"})", R"({"field":""})",
                    R"({"field":"ts"},{"field":"ts","order":"desc"})",
                    R"({"field":"loc","order":"hilbert"},{"field":"ts"})",
                    R"({"field":"ts"},{"field":"k_i"},{"field":"price"},{"field":"n_i"},{"field":"m_i"})"}) {
    SCOPED_TRACE(keys);
    EXPECT_THROW(schemaJson(std::string(R"({"index_sort":{"keys":[)") + keys + "]}}", s.get()), SchemaError);
  }
  // Retyping the sort field away from a sortable column must also clear or
  // move the index sort; int <-> date stays valid.
  EXPECT_THROW(schemaJson(R"({"fields":{"ts":"text"}})", s.get()), SchemaError);
  EXPECT_THROW(schemaJson(R"({"fields":{"ts":{"type":"date","column":false}}})", s.get()), SchemaError);
  EXPECT_EQ("ts", describe(schemaJson(R"({"fields":{"ts":"int"}})", s.get())->indexSort));
  // Nested row spaces do not reorder, so the two settings exclude each other.
  EXPECT_THROW(schemaJson(R"({"fields":{"items":{"type":"nested"}}})", s.get()), SchemaError);
  EXPECT_NO_THROW(schemaJson(R"({"templates":{"_kids":{"type":"nested"}}})", s.get()));
  // REPLACE_ALL compiles without a base, so an omitted index_sort is cleared.
  EXPECT_EQ(nullptr, schemaJson(R"({"fields":{"ts":"date"}})")->indexSort);
}

TEST_F(SchemaTest, persistedInvalidIndexSortClearsOnlyTheLayoutSetting) {
  auto schema = schemaJson(R"({"fields":{"ts":"date"},"index_sort":{"keys":[{"field":"ts"}]}})");
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  schema->toProto(&def, arena);
  using Sort = api::SchemaDef::IndexSort;
  Sort::Key key{"ts", (Sort::Order)256};
  def.index_sort = Sort{{&key, 1}};
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(def, bytes));
  auto stored = schema->storedInfo(arena);
  stored.source_def = bytes;
  ExpectLog quiet("Clearing the stored index_sort");
  auto reopened = Schema::fromStored(stored, schema->binding);
  EXPECT_FALSE(reopened->indexSort);
  EXPECT_EQ(std::string::npos, authoredJson(*reopened).find("index_sort"));
  ASSERT_NE(nullptr, reopened->getFieldTypePtr("ts"));
  EXPECT_EQ(FieldType::DATE, reopened->getFieldTypePtr("ts")->type());
}

TEST_F(SchemaTest, indexSortSurvivesRestart) {
  LuxirConfig config;
  config.store.backend = "ram";
  LuxirNode node(config);
  CollectionHelper ch(node);
  SchemaBuilder b;
  b.indexSort("ts_dt");
  b.set(ch.collection());
  ch.index(flatdoc("id", "1", "ts_dt", (int64_t)1000));
  ch.commit();

  ch.getIndexWriter()->close();
  CommitSnapshotRegistry reopenedSnapshots(*ch.collection().getShard()->getDirectory());
  IndexWriter reopened(reopenedSnapshots);
  EXPECT_EQ("ts_dt", describe(reopened.getSchema()->indexSort));
}

// REPLACE_ALL rebuilds the schema from the request: leaving index_sort out
// clears it, and the update's response carries a warning saying so.
TEST_F(SchemaTest, replaceAllWithoutIndexSortWarns) {
  CollectionHelper ch("schema_replace_sort");
  ch.clear();
  auto replace = [&](std::string_view json) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    EXPECT_TRUE(api::read_json(def, json, arena));
    auto snapshot = ch.collection().updateSchema(def, api::SchemaRequest_::Mode::REPLACE_ALL);
    std::vector<std::string> codes;
    for (const auto& warning : snapshot->schema->responseWarnings(arena)) codes.emplace_back(warning.code);
    return codes;
  };
  EXPECT_TRUE(replace(R"({"fields":{"ts":"int"},"index_sort":{"keys":[{"field":"ts"}]}})").empty());
  EXPECT_TRUE(replace(R"({"fields":{"ts":"int"},"index_sort":{"keys":[{"field":"ts"}]}})").empty());
  EXPECT_EQ((std::vector<std::string>{"index_sort_cleared"}), replace(R"({"fields":{"ts":"int"}})"));
  EXPECT_EQ(nullptr, ch.collection().getSchema()->indexSort);
  EXPECT_TRUE(replace(R"({"fields":{"ts":"int"}})").empty());  // nothing left to clear
}

static const StoredFieldType& storedType(const Schema& s, std::string_view name) {
  auto* type = dynamic_cast<const StoredFieldType*>(s.getFieldTypePtr(name));
  if (!type) throw std::runtime_error("no stored resource " + std::string(name));
  return *type;
}

TEST_F(SchemaTest, storedResourcesRoundTripAndSetMerge) {
  auto s = schemaJson(R"({"fields":{"msg":{"type":"text","stored_resource":"_stored_logs_"}},
    "stored_resources":{"_stored_logs_":{"codec":"zstd","zstd_level":9,"chunk_size_bytes":65536,
      "max_docs_per_chunk":1024}}})");
  EXPECT_EQ((StoredChunkFormat{StoredChunkFormat::ZSTD, 9, 65536, 1024}), storedType(*s, "_stored_logs_").format_);
  EXPECT_EQ(StoredChunkFormat{}, storedType(*s, "_stored_").format_);

  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef out;
  s->toProto(&out, arena);
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(out, bytes));
  api::SchemaDef decoded;
  ASSERT_TRUE(api::decode(decoded, api::copyToPaddedInput(bytes, arena), arena));
  EXPECT_EQ(s->sourceDef_, Schema::fromProto(decoded)->sourceDef_);
  auto json = authoredJson(*s);
  EXPECT_NE(std::string::npos, json.find("\"codec\":\"zstd\""));
  EXPECT_EQ(s->sourceDef_, schemaJson(json)->sourceDef_);

  // mode=set replaces named entries and keeps the rest; replace_all drops them.
  auto set = schemaJson(R"({"stored_resources":{"_stored_":{"codec":"zstd"}}})", s.get());
  // zstd without chunk limits takes its own defaults: 64KB, 1024 docs.
  EXPECT_EQ((StoredChunkFormat{StoredChunkFormat::ZSTD, 3, 65536, 1024}), storedType(*set, "_stored_").format_);
  EXPECT_EQ(9, storedType(*set, "_stored_logs_").format_.zstdLevel);
  EXPECT_EQ(nullptr, schemaJson(R"({"fields":{}})")->getFieldTypePtr("_stored_logs_"));

  auto dict = schemaJson(R"({"stored_resources":{"_stored_":{"codec":"zstd","zstd_dictionary":true},
    "_stored_small_":{"codec":"zstd","zstd_dictionary":true,"zstd_dictionary_bytes":16384}}})");
  EXPECT_EQ(65536u, storedType(*dict, "_stored_").format_.dictionaryBytes);
  EXPECT_EQ(16384u, storedType(*dict, "_stored_small_").format_.dictionaryBytes);
  EXPECT_EQ(dict->sourceDef_, schemaJson(authoredJson(*dict))->sourceDef_);
}

TEST_F(SchemaTest, storedResourcesValidation) {
  for (auto json : {
      R"({"stored_resources":{"_stored_":{"zstd_level":3}}})",
      R"({"stored_resources":{"_stored_":{"codec":"zstd","zstd_level":0}}})",
      R"({"stored_resources":{"_stored_":{"codec":"zstd","zstd_level":23}}})",
      R"({"stored_resources":{"_stored_":{"chunk_size_bytes":1023}}})",
      R"({"stored_resources":{"_stored_":{"chunk_size_bytes":4194305}}})",
      R"({"stored_resources":{"_stored_":{"max_docs_per_chunk":0}}})",
      R"({"stored_resources":{"_stored_":{"max_docs_per_chunk":65537}}})",
      R"({"stored_resources":{"_stored_":{"zstd_dictionary":true}}})",
      R"({"stored_resources":{"_stored_":{"codec":"zstd","zstd_dictionary_bytes":4096}}})",
      R"({"stored_resources":{"_stored_":{"codec":"zstd","zstd_dictionary":true,"zstd_dictionary_bytes":1023}}})",
      R"({"stored_resources":{"_stored_":{"codec":"zstd","zstd_dictionary":true,"zstd_dictionary_bytes":262145}}})",
      R"({"stored_resources":{"bad-name":{}}})",
      // Names must be '_name_': neither a field name nor a suffix template.
      R"({"stored_resources":{"cold":{}}})",
      R"({"stored_resources":{"_cold":{}}})",
      R"({"templates":{"_cold_":{"type":"text"}},"stored_resources":{"_cold_":{}}})",
      // References must name a declared resource.
      R"({"fields":{"body":{"type":"text","stored_resource":"_cold_"}}})",
      R"({"templates":{"_t":{"type":"text","stored_resource":"_cold_"}}})"}) {
    SCOPED_TRACE(json);
    EXPECT_THROW(schemaJson(json), SchemaError);
  }
  EXPECT_THROW(schemaJson(R"({"stored_resources":{"_stored_":{"codec":"gzip"}}})"), std::runtime_error);
}

TEST_F(SchemaTest, storedResourcesSurviveRestart) {
  LuxirConfig config;
  config.store.backend = "ram";
  LuxirNode node(config);
  CollectionHelper ch(node);
  {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    ASSERT_TRUE(api::read_json(def, R"({"stored_resources":{"_stored_":{"codec":"zstd","chunk_size_bytes":32768}}})", arena));
    ch.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }
  ch.index(Doc{{"id", std::string("1")}, {"title_t", std::string("hello")}});
  ch.commit();

  ch.getIndexWriter()->close();
  CommitSnapshotRegistry reopenedSnapshots(*ch.collection().getShard()->getDirectory());
  IndexWriter reopened(reopenedSnapshots);
  auto& stored = storedType(*reopened.getSchema(), "_stored_");
  EXPECT_EQ((StoredChunkFormat{StoredChunkFormat::ZSTD, 3, 32768, 1024}), stored.format_);
}

TEST_F(SchemaTest, variantsResolveByOperationAndExplicitSelectors) {
  auto s = schemaJson(R"({"fields":{
    "author":{"type":"text","variants":{"s":"string"}},
    "genre":{"type":"string","variants":{"t":"text"}},
    "edition":{"type":"int","index":"range","variants":{"label":"string"}},
    "self":"string", "f_":{"type":"text","variants":{"s":"string"}}
  }})");
  auto input = s->resolveInput("author");
  EXPECT_EQ("author", input.logicalName);
  EXPECT_EQ("author", input.physicalName);
  EXPECT_EQ(FieldRole::PRIMARY, input.role);
  EXPECT_EQ(input.fieldType, input.owner->primary.get());
  EXPECT_TRUE(input.fieldType->isStored());
  EXPECT_EQ(LogicalField::Shape::SCALAR, input.owner->shape);
  EXPECT_EQ("author", s->resolveFor("author", OpClass::SEARCH).physicalName);
  EXPECT_EQ("author__s", s->resolveFor("author", OpClass::VALUE).physicalName);
  EXPECT_EQ("genre__t", s->resolveFor("genre", OpClass::SEARCH).physicalName);
  EXPECT_EQ("genre", s->resolveFor("genre", OpClass::VALUE).physicalName);
  EXPECT_EQ("edition", s->resolveFor("edition", OpClass::VALUE).physicalName);
  EXPECT_EQ(FieldType::STRING, s->physical("edition__label")->type());
  for (auto op : {OpClass::SEARCH, OpClass::VALUE, OpClass::EXISTS, OpClass::RETRIEVE}) {
    EXPECT_EQ("author", s->resolveFor("author__self", op).physicalName);
    auto variant = s->resolveFor("author__s", op);
    EXPECT_EQ("author__s", variant.physicalName);
    EXPECT_EQ(FieldRole::VARIANT, variant.role);
    EXPECT_EQ(input.owner, variant.owner);
    EXPECT_EQ(variant.fieldType, variant.owner->variants.at("s").get());
    if (op == OpClass::RETRIEVE) EXPECT_EQ("_version_", s->resolveFor("_version___self", op).physicalName);
    else EXPECT_THROW(s->resolveFor("_version___self", op), RequestError);
    EXPECT_EQ("self", s->resolveFor("self__self", op).physicalName);
    EXPECT_EQ("f___s", s->resolveFor("f___s", op).physicalName);
  }
  EXPECT_EQ("author", s->resolveFor("author", OpClass::EXISTS).physicalName);
  EXPECT_EQ("author", s->resolveFor("author", OpClass::RETRIEVE).physicalName);
  auto* derived = s->physical("author__s");
  EXPECT_TRUE(derived->isDerived());
  EXPECT_FALSE(derived->isAbstract());
  EXPECT_FALSE(derived->isStored());
  EXPECT_EQ(derived, s->fieldTypeMap.at("author__s").get());
  EXPECT_EQ(derived, s->getFieldTypePtr("author__s"));
  EXPECT_EQ(input.fieldType, s->physical("author")); // physical never follows a binding
  EXPECT_THROW(s->physical("author__self"), RequestError);
  EXPECT_EQ(nullptr, s->getFieldTypePtr("author__self"));
  EXPECT_FALSE(s->fieldTypeMap.contains("author__self"));
}

TEST_F(SchemaTest, ambiguousVariantBindingsRequireExplicitChoice) {
  for (auto primary : {FieldClass::TEXT, FieldClass::STRING}) {
    bool text = primary == FieldClass::TEXT;
    std::string key = text ? "value" : "search";
    SCOPED_TRACE(key);
    SchemaBuilder b;
    auto& field = b.field("choice");
    field.type = primary;
    for (auto label : {"first", "second"}) {
      b.variant(field, label).type = text ? FieldClass::STRING : FieldClass::TEXT;
    }
    try {
      b.build();
      FAIL() << "ambiguous binding accepted";
    } catch (const SchemaError& e) {
      std::string message = e.what();
      for (auto part : {"defaults." + key, std::string("choice"),
                        std::string("first"), std::string("second")}) {
        EXPECT_NE(std::string::npos, message.find(part)) << message;
      }
    }
    auto& defaults = field.defaults.emplace();
    EXPECT_THROW(b.build(), SchemaError); // {} restores inference
    (text ? defaults.search : defaults.value) = "self";
    EXPECT_THROW(b.build(), SchemaError); // the other binding does not resolve ambiguity
    b.field("inherited").parent = "choice";
    for (auto label : {"SELF", "second"}) {
      (text ? defaults.value : defaults.search) = label;
      auto s = b.build();
      for (auto name : {"choice", "inherited"}) {
        std::string expected = std::string(name) + (label == std::string_view("SELF") ? "" : "__second");
        EXPECT_EQ(expected, s->resolveFor(name, text ? OpClass::VALUE : OpClass::SEARCH).physicalName);
      }
    }
  }
}

TEST_F(SchemaTest, variantInferenceUsesResolvedTypesAndSurvivesRoundTrips) {
  auto s = schemaJson(R"({"templates":{
    "_whole":{"type":"string"},
    "_words":{"type":"text","variants":{"raw":{"parent":"_whole"}}}
  },"fields":{
    "author":{"parent":"_words"},
    "replaced":{"parent":"_words","variants":{"whole":{"parent":"_whole"}}},
    "genre":{"type":"string","variants":{"words":{"parent":"_words"}}},
    "numeric":{"parent":"_words","type":"int"}
  }})");
  auto json = authoredJson(*s);
  EXPECT_EQ(std::string::npos, json.find("\"defaults\"")); // inferred choices stay out of authored definitions
  std::pmr::monotonic_buffer_resource storedArena;
  auto stored = s->storedInfo(storedArena);
  for (const auto& copy : {s, schemaJson(json), Schema::fromStored(stored, s->binding)}) {
    EXPECT_EQ(s->sourceDef_, copy->sourceDef_);
    EXPECT_EQ("author__raw", copy->resolveFor("author", OpClass::VALUE).physicalName);
    EXPECT_EQ("book_words__raw", copy->resolveFor("book_words", OpClass::VALUE).physicalName);
    EXPECT_EQ("replaced__whole", copy->resolveFor("replaced", OpClass::VALUE).physicalName);
    EXPECT_EQ("genre__words", copy->resolveFor("genre", OpClass::SEARCH).physicalName);
    EXPECT_EQ("numeric", copy->resolveFor("numeric", OpClass::VALUE).physicalName);
  }
  auto changed = schemaJson(R"({"templates":{"_whole":{"type":"int"}}})", s.get());
  EXPECT_EQ("author", changed->resolveFor("author", OpClass::VALUE).physicalName);
  EXPECT_EQ("book_words", changed->resolveFor("book_words", OpClass::VALUE).physicalName);
}

TEST_F(SchemaTest, variantInferenceLeavesOtherTypeCombinationsOnPrimary) {
  auto s = schemaJson(R"({"fields":{
    "words":{"type":"text","variants":{"alternate":"text","number":"int"}},
    "whole":{"type":"string","variants":{"raw":"string","number":"int"}},
    "number":{"type":"int","variants":{"raw":"string","words":"text"}},
    "fraction":{"type":"float","variants":{"raw":"string","words":"text"}},
    "precise":{"type":"double","variants":{"raw":"string","words":"text"}},
    "when":{"type":"date","variants":{"raw":"string","words":"text"}}
  }})");
  for (auto name : {"words", "whole", "number", "fraction", "precise", "when"}) {
    for (auto op : {OpClass::SEARCH, OpClass::VALUE}) {
      EXPECT_EQ(name, s->resolveFor(name, op).physicalName);
    }
  }
}

TEST_F(SchemaTest, variantSelectorErrorsAndInputSeparation) {
  auto s = schemaJson(R"({"templates":{"_t":{"type":"text","variants":{"s":"int"}}},
                         "fields":{"a":{"parent":"_t"}}})");
  for (auto name : {"a__s", "a__self", "_version___self", "a__", "external__a"}) {
    SCOPED_TRACE(name);
    EXPECT_THROW(s->resolveInput(name), RequestError);
  }
  for (auto name : {"missing", "missing__s", "a__missing", "a__S", "a__", "a__1s",
                    "a__s__s", "a__s_!", "a__*", "_t", "_t__s", "_t__self", "_stored_"}) {
    SCOPED_TRACE(name);
    EXPECT_THROW(s->resolveFor(name, OpClass::SEARCH), RequestError);
  }
  EXPECT_EQ("a", s->resolveFor("a__SeLf", OpClass::SEARCH).physicalName);
  EXPECT_EQ(nullptr, s->getFieldTypePtr("a__missing"));
}

TEST_F(SchemaTest, variantsTemplateInstancesResolveRootBeforeSuffix) {
  auto base = Schema::createDefaultSchema();
  auto s = schemaJson(R"({"templates":{
    "_t":{"type":"text","variants":{"s":"int"},"defaults":{"value":"s"}},
    "_ts":{"parent":"_t","multi":true}
  },"fields":{"concrete_t":"string"}})", base.get());
  auto variant = s->resolveFor("book_t__s", OpClass::VALUE);
  EXPECT_EQ(FieldType::INT, variant.fieldType->type());
  EXPECT_EQ("book_t", variant.logicalName);
  EXPECT_EQ("book_t__s", variant.physicalName);
  EXPECT_EQ("_t__s", variant.fieldType->name());
  EXPECT_TRUE(variant.fieldType->isDerived());
  EXPECT_TRUE(variant.fieldType->isAbstract());
  EXPECT_EQ(variant.fieldType, s->physical("book_t__s"));
  EXPECT_EQ(variant.fieldType, s->getFieldTypePtr("book_t__s"));
  EXPECT_EQ(variant.fieldType, s->resolveFor("book_t", OpClass::VALUE).fieldType);
  EXPECT_EQ("book_t", s->resolveInput("book_t").physicalName);
  EXPECT_EQ("book_t", s->resolveFor("book_t__self", OpClass::VALUE).physicalName);
  EXPECT_TRUE(s->resolveFor("book_ts__s", OpClass::VALUE).fieldType->multiValued());
  EXPECT_EQ(FieldType::STRING, s->physical("other_s")->type());
  EXPECT_THROW(s->resolveFor("concrete_t__s", OpClass::VALUE), RequestError);
  EXPECT_EQ(nullptr, s->getFieldTypePtr("unknown__s")); // never falls through to _s
  EXPECT_EQ(nullptr, s->getFieldTypePtr("_t__s"));
  EXPECT_FALSE(s->fieldTypeMap.contains("book_t"));
  EXPECT_EQ("_t", variant.owner->name);
  EXPECT_EQ(variant.fieldType, variant.owner->variants.at("s").get());
  auto other = s->resolveFor("other_t", OpClass::VALUE);
  EXPECT_EQ("other_t", other.logicalName);
  EXPECT_EQ("other_t__s", other.physicalName);
  EXPECT_EQ(variant.owner, other.owner);
  EXPECT_EQ(variant.fieldType, other.fieldType);
  auto input = s->resolveInput("book_t");
  EXPECT_EQ(variant.owner, input.owner);
  EXPECT_EQ(s->fieldTypeMap.at("_t").get(), input.fieldType);
  EXPECT_EQ("_t", input.fieldType->name());
  EXPECT_TRUE(input.fieldType->isAbstract());
}

TEST_F(SchemaTest, variantsAtomicInheritanceAndDefaultsClearing) {
  auto s = schemaJson(R"({"templates":{
    "_base":{"type":"text","multi":true,"variants":{"s":"string","i":"int"},
             "defaults":{"search":"s","value":"i"}},
    "_child":{"parent":"_base"}
  },"fields":{
    "inherited":{"parent":"_child"},
    "replaced":{"parent":"_base","variants":{"x":"float"},"defaults":{}},
    "cleared":{"parent":"_base","variants":{},"defaults":{}},
    "partial":{"parent":"_base","defaults":{"value":"s"}},
    "inferred":{"parent":"_base","defaults":{}},
    "searchOnly":{"parent":"_base","defaults":{"search":"s"}},
    "pinned":{"parent":"_base","defaults":{"value":"self"}},
    "pinnedChild":{"parent":"pinned"}
  }})");
  EXPECT_EQ("inherited__s", s->resolveFor("inherited", OpClass::SEARCH).physicalName);
  EXPECT_EQ("inherited__i", s->resolveFor("inherited", OpClass::VALUE).physicalName);
  EXPECT_TRUE(s->physical("inherited__s")->multiValued());
  EXPECT_EQ(1u, s->resolveInput("replaced").owner->variants.size());
  EXPECT_EQ(nullptr, s->getFieldTypePtr("replaced__s"));
  EXPECT_EQ("replaced", s->resolveFor("replaced", OpClass::VALUE).physicalName);
  EXPECT_TRUE(s->resolveInput("cleared").owner->variants.empty());
  EXPECT_EQ("cleared", s->resolveFor("cleared", OpClass::SEARCH).physicalName);
  EXPECT_EQ("partial", s->resolveFor("partial", OpClass::SEARCH).physicalName);
  EXPECT_EQ("partial__s", s->resolveFor("partial", OpClass::VALUE).physicalName);
  EXPECT_EQ("inferred", s->resolveFor("inferred", OpClass::SEARCH).physicalName);
  EXPECT_EQ("inferred__s", s->resolveFor("inferred", OpClass::VALUE).physicalName);
  EXPECT_EQ("searchOnly__s", s->resolveFor("searchOnly", OpClass::SEARCH).physicalName);
  EXPECT_EQ("searchOnly__s", s->resolveFor("searchOnly", OpClass::VALUE).physicalName);
  EXPECT_EQ("pinnedChild", s->resolveFor("pinnedChild", OpClass::VALUE).physicalName);
}

TEST_F(SchemaTest, variantParentsBorrowOnlyPhysicalSettings) {
  auto s = schemaJson(R"({"templates":{
    "_strings":{"type":"string","multi":true,"stored":true,"stored_resource":"_cold_",
                "normalizer":["lowercase"],"variants":{"i":"int"},"defaults":{"value":"i"}},
    "_text":{"type":"text","multi":true,"stored":true,"analyzer":{"filters":["fold"]}}
  },"fields":{
    "a":{"type":"text","variants":{"s":{"parent":"_strings"},"t":{"parent":"_text"}}},
    "b":{"type":"string","multi":true,"variants":{"t":{"parent":"_text"}}},
    "c":{"type":"text","variants":{"again":{"parent":"c"}}}
  },"stored_resources":{"_cold_":{}}})");
  auto input = s->resolveInput("a");
  EXPECT_TRUE(input.fieldType->isStored());
  EXPECT_FALSE(input.owner->multi);
  for (const auto& [label, ft] : input.owner->variants) {
    EXPECT_FALSE(ft->multiValued()) << label;
    EXPECT_FALSE(ft->isStored()) << label;
    EXPECT_EQ("_stored_", ft->storedResource_);
    EXPECT_EQ(input.owner, s->resolveFor("a__" + label, OpClass::VALUE).owner);
  }
  EXPECT_EQ(2u, input.owner->variants.size());
  EXPECT_TRUE(s->physical("b__t")->multiValued());
  EXPECT_FALSE(s->physical("b__t")->isStored()); // TEXT type default belongs to owner
  EXPECT_EQ("a__s", s->resolveFor("a", OpClass::VALUE).physicalName);
  auto* str = (StrFieldType*)s->physical("a__s");
  std::string value = "Whole VALUE";
  str->normalize(value);
  EXPECT_EQ("whole value", value);
  EXPECT_EQ(((TextFieldType*)s->physical("c"))->analyzer_,
            ((TextFieldType*)s->physical("c__again"))->analyzer_); // no spurious owner cycle
}

TEST_F(SchemaTest, variantOwnershipAndDepthErrors) {
  for (auto property : {R"("multi":false)", R"("multi":true)", R"("multi":"set")",
                        R"("multi":"array")", R"("stored":false)",
                        R"("stored":true)", R"("stored_resource":"cold")", R"("stored_resource":"")",
                        R"("variants":{})", R"("variants":{"nested":"string"})", R"("defaults":{})",
                        R"("defaults":{"value":"self"})"}) {
    SCOPED_TRACE(property);
    EXPECT_THROW(schemaJson(std::string(R"({"fields":{"a":{"type":"text","variants":{"s":{"type":"string",)") +
                            property + "}}}}}"), SchemaError);
  }
  EXPECT_THROW(schemaJson(R"({"fields":{"a":{"type":"text","variants":{"s":"id"}}}})"), SchemaError);
  EXPECT_THROW(schemaJson(R"({"fields":{"a":{"type":"text","variants":{"s":{"parent":"id"}}}}})"), SchemaError);
  for (auto name : {"id", "_version_"}) {
    SCOPED_TRACE(name);
    std::string type = std::string(name) == "id" ? "id" : "int";
    EXPECT_THROW(schemaJson("{\"fields\":{\"" + std::string(name) + "\":{\"type\":\"" + type +
                            "\",\"variants\":{\"s\":\"string\"}}}}"), SchemaError);
    EXPECT_THROW(schemaJson("{\"templates\":{\"_base\":{\"type\":\"int\",\"variants\":{\"s\":\"string\"}}},"
                            "\"fields\":{\"" + std::string(name) + "\":{\"parent\":\"_base\",\"type\":\"" + type + "\"}}}"), SchemaError);
  }
}

TEST_F(SchemaTest, variantShapeFamiliesAndVectorDimensions) {
  for (auto primary : {"text", "string", "int", "float", "double", "date"}) {
    SCOPED_TRACE(primary);
    auto s = schemaJson(std::string(R"({"fields":{"a":{"type":")") + primary +
      R"(","variants":{"t":"text","s":"string","i":"int","f":"float","d":"double","dt":"date"}}}})");
    EXPECT_EQ(6u, s->resolveInput("a").owner->variants.size());
  }
  auto s = schemaJson(R"({"templates":{"_v":{"type":"vector","dims":3,"metric":"cosine"}},"fields":{
    "v":{"parent":"_v","multi":true,"variants":{"l2":{"type":"vector","dims":3,"metric":"l2"},
                                                   "same":{"parent":"_v"}}},
    "g":{"type":"geo_point","multi":true,"variants":{"range":{"type":"geo_point","index":"range"}}}
  }})");
  EXPECT_EQ(LogicalField::Shape::VECTOR, s->resolveInput("v").owner->shape);
  EXPECT_EQ(3, ((VectorFieldType*)s->physical("v__same"))->storedDims());
  EXPECT_TRUE(s->physical("v__l2")->multiValued());
  EXPECT_EQ(LogicalField::Shape::GEO, s->resolveInput("g").owner->shape);
  EXPECT_TRUE(s->physical("g__range")->rangeIndexed());
  for (auto field : {
      R"({"type":"vector","dims":2,"variants":{"s":"string"}})",
      R"({"type":"string","variants":{"v":{"type":"vector","dims":2}}})",
      R"({"type":"geo_point","variants":{"s":"int"}})",
      R"({"type":"text","variants":{"g":"geo_point"}})",
      R"({"type":"vector","dims":2,"variants":{"g":"geo_point"}})",
      R"({"type":"vector","variants":{"v":{"type":"vector","dims":2}}})",
      R"({"type":"vector","dims":0,"variants":{"v":{"type":"vector","dims":0}}})",
      R"({"type":"vector","dims":2,"variants":{"v":{"type":"vector"}}})",
      R"({"type":"vector","dims":2,"variants":{"v":{"type":"vector","dims":3}}})",
      R"({"type":"vector","dims":2,"variants":{"v":{"type":"vector","dims":-1}}})"}) {
    SCOPED_TRACE(field);
    EXPECT_THROW(schemaJson(std::string("{\"fields\":{\"a\":") + field + "}}"), SchemaError);
  }
}

TEST_F(SchemaTest, vectorAnnSettings) {
  auto s = schemaJson(R"({"templates":{"_e":{"type":"vector","dims":8,"metric":"l2",
      "ann":{"codec":"pq","nlist":16,"pq":{"m":4,"bits":6}}}},"fields":{
    "plain":{"type":"vector","dims":8,"metric":"ip"},
    "rbq":{"type":"vector","dims":8,"metric":"ip","ann":{"codec":"rabitq","rabitq":{"bits":4,"query_bits":0}}},
    "inherits":{"parent":"_e"},
    "replaces":{"parent":"_e","ann":{"nlist":4}}}})");
  auto ann = [&](std::string_view name) { return ((VectorFieldType*)s->physical(name))->ann(); };
  EXPECT_EQ(VectorAnnConfig::RABITQ, ann("plain").codec);
  EXPECT_EQ(0, ann("plain").nlist);
  EXPECT_EQ(0, ann("plain").rabitqBits);
  EXPECT_EQ(4, ann("plain").rabitqQueryBits);
  EXPECT_EQ(4, ann("rbq").rabitqBits);
  EXPECT_EQ(0, ann("rbq").rabitqQueryBits);
  EXPECT_EQ(VectorAnnConfig::PQ, ann("inherits").codec);
  EXPECT_EQ(16, ann("inherits").nlist);
  EXPECT_EQ(4, ann("inherits").pqM);
  EXPECT_EQ(6, ann("inherits").pqBits);
  // An authored ann replaces the parent's whole definition.
  EXPECT_EQ(VectorAnnConfig::RABITQ, ann("replaces").codec);
  EXPECT_EQ(4, ann("replaces").nlist);
  EXPECT_NE(std::string::npos, authoredJson(*s).find(R"("pq":{"m":4,"bits":6})"));

  for (auto field : {
      R"({"type":"string","ann":{}})",
      R"({"type":"vector","ann":{"codec":"pq","rabitq":{"bits":2}}})",
      R"({"type":"vector","ann":{"codec":"rabitq","pq":{"m":4}}})",
      R"({"type":"vector","ann":{"codec":"rabitq","rabitq":{"bits":-1}}})",
      R"({"type":"vector","ann":{"codec":"rabitq","rabitq":{"bits":10}}})",
      R"({"type":"vector","ann":{"codec":"rabitq","rabitq":{"query_bits":9}}})",
      R"({"type":"vector","ann":{"codec":"pq","pq":{"bits":9}}})",
      R"({"type":"vector","dims":8,"ann":{"codec":"pq","pq":{"m":3}}})",
      R"({"type":"vector","ann":{"nlist":-1}})",
      R"({"type":"vector","ann":{"nlist":65537}})"}) {
    SCOPED_TRACE(field);
    EXPECT_THROW(schemaJson(std::string("{\"fields\":{\"a\":") + field + "}}"), SchemaError);
  }
  EXPECT_ANY_THROW(schemaJson(R"({"fields":{"a":{"type":"vector","ann":{"codec":"hnsw"}}}})"));
  EXPECT_ANY_THROW(schemaJson(R"({"fields":{"a":{"type":"vector","ann":{"bits":1}}}})"));
}

TEST_F(SchemaTest, vectorAnnCodecDefaultsAndPresence) {
  auto s = schemaJson(R"({"fields":{
    "absent":{"type":"vector"}, "empty":{"type":"vector","ann":{}},
    "lists":{"type":"vector","ann":{"nlist":7}},
    "pqSettings":{"type":"vector","dims":8,"ann":{"codec":"pq","nlist":12,"pq":{"m":2,"bits":6}}},
    "pq":{"type":"vector","ann":{"codec":"pq"}},
    "rq":{"type":"vector","ann":{"codec":"rabitq"}}
  }})");
  // The authored protobuf and JSON must preserve explicit enum zero (RaBitQ).
  auto roundtrip = schemaJson(authoredJson(*s));
  for (const auto& schema : {s, roundtrip}) {
    for (auto name : {"absent", "empty", "lists", "pqSettings", "pq", "rq"}) {
      SCOPED_TRACE(name);
      const auto& ann = dynamic_cast<VectorFieldType&>(*schema->physical(name)).ann();
      EXPECT_EQ((name == std::string_view("pq") || name == std::string_view("pqSettings")) ? VectorAnnConfig::PQ : VectorAnnConfig::RABITQ, ann.codec);
      EXPECT_EQ(name == std::string_view("lists") ? 7 : name == std::string_view("pqSettings") ? 12 : 0, ann.nlist);
      EXPECT_EQ(name == std::string_view("pqSettings") ? 2 : 0, ann.pqM);
      EXPECT_EQ(name == std::string_view("pqSettings") ? 6 : 8, ann.pqBits);
    }
  }
  EXPECT_NO_THROW(schemaJson(R"({"fields":{"v":{"type":"vector","ann":{"rabitq":{"bits":0}}}}})"));
  EXPECT_THROW(schemaJson(R"({"fields":{"v":{"type":"vector","ann":{"pq":{}}}}})"), SchemaError);

}

TEST_F(SchemaTest, vectorPqMUsesEffectiveDimensions) {
  const std::string templ = R"({"templates":{"_e":{"type":"vector","dims":8,
    "ann":{"codec":"pq","pq":{"m":4}}}},"fields":)";
  auto s = schemaJson(templ + R"({
    "inherits":{"parent":"_e"},
    "resized":{"parent":"_e","dims":12},
    "replaces":{"parent":"_e","dims":6,"ann":{"codec":"pq","pq":{"m":3}}},
    "inferred":{"parent":"_e","dims":0,"ann":{"codec":"pq","pq":{"m":0}}},
    "automatic":{"type":"vector","ann":{"codec":"pq"}},
    "branches":{"parent":"_e","variants":{"p":{"parent":"_e"},
      "q":{"parent":"_e","ann":{"codec":"pq","pq":{"m":2}}}}}
  }})");
  for (auto [name, dims, m] : {std::tuple{"inherits", 8, 4}, {"resized", 12, 4},
       {"replaces", 6, 3}, {"inferred", 0, 0}, {"automatic", 0, 0},
       {"branches__p", 8, 4}, {"branches__q", 8, 2}}) {
    auto* v = dynamic_cast<VectorFieldType*>(s->physical(name));
    ASSERT_NE(v, nullptr);
    EXPECT_EQ(dims, v->storedDims());
    EXPECT_EQ(m, v->ann().pqM);
  }
  for (auto field : {
      R"({"type":"vector","ann":{"codec":"pq","pq":{"m":4}}})",
      R"({"type":"vector","dims":0,"ann":{"codec":"pq","pq":{"m":4}}})",
      R"({"parent":"_e","dims":0})",
      R"({"parent":"_e","dims":6})",
      R"({"parent":"_e","ann":{"codec":"pq","pq":{"m":3}}})",
      R"({"parent":"_e","variants":{"p":{"parent":"_e","ann":{"codec":"pq","pq":{"m":3}}}}})",
      R"({"parent":"_e","dims":6,"ann":{"codec":"pq"},"variants":{"p":{"parent":"_e","dims":6}}})"}) {
    SCOPED_TRACE(field);
    EXPECT_THROW(schemaJson(templ + "{\"a\":" + field + "}}"), SchemaError);
  }
  EXPECT_THROW(schemaJson(R"({"templates":{"_e":{"type":"vector","ann":{"codec":"pq","pq":{"m":4}}}}})"), SchemaError);
  // Replacing a parent revalidates a child's authored m against its new dims.
  auto before = schemaJson(templ + R"({"a":{"parent":"_e","ann":{"codec":"pq","pq":{"m":4}}}}})");
  EXPECT_THROW(schemaJson(R"({"templates":{"_e":{"type":"vector","dims":6,
    "ann":{"codec":"pq","pq":{"m":3}}}}})", before.get()), SchemaError);
}

TEST_F(SchemaTest, variantLabelGrammarAndReservedDelimiter) {
  for (auto label : {"", "_s", "1s", "s__x", "Self", "SELF", "self", "s-x", "s.x", "s!", "\xc3\xa9"}) {
    SCOPED_TRACE(label);
    EXPECT_FALSE(Schema::validVariantLabel(label));
    EXPECT_THROW(schemaJson(std::string("{\"fields\":{\"a\":{\"type\":\"text\",\"variants\":{\"") +
                            label + "\":\"string\"}}}}"), SchemaError);
  }
  for (auto label : {"s", "S1", "my_label"}) EXPECT_TRUE(Schema::validDeclaredVariantLabel(label));
  for (auto label : {"x_", "endpos_", "cgram_"}) {
    SCOPED_TRACE(label);
    EXPECT_TRUE(Schema::validVariantLabel(label));
    EXPECT_FALSE(Schema::validDeclaredVariantLabel(label));
    try {
      schemaJson(std::format(R"({{"fields":{{"a":{{"type":"text","variants":{{"{}":"string"}}}}}}}})", label));
      FAIL() << "declared a reserved label";
    } catch (const SchemaError& e) {
      EXPECT_TRUE(std::string_view(e.what()).contains("reserved for generated fields")) << e.what();
    }
  }
  for (auto label : {"en__endpos_", "endpos__cgram_"}) {
    EXPECT_TRUE(Schema::validVariantLabel(label));
    EXPECT_FALSE(Schema::validDeclaredVariantLabel(label));
  }
  for (auto label : {"en__s", "en___endpos_", "endpos___cgram_", "a__b__endpos_", "__endpos_", "self__endpos_"})
    EXPECT_FALSE(Schema::validVariantLabel(label)) << label;
  EXPECT_THROW(schemaJson(R"({"fields":{"a":{"type":"text","variants":{"s":"int","S":"string"}}}})"), SchemaError);
  EXPECT_THROW(schemaJson(R"({"fields":{"a":{"type":"text","variants":{"s":"int","s":"string"}}}})"), SchemaError);
  EXPECT_FALSE(Schema::validFieldName("a__s"));
  EXPECT_FALSE(Schema::validTemplateName("__s"));
  EXPECT_FALSE(Schema::validTemplateName("_t__s"));
  EXPECT_TRUE(Schema::validFieldName("self"));
  EXPECT_THROW(schemaJson(R"({"fields":{"a__s":"string"}})"), SchemaError);
  EXPECT_THROW(schemaJson(R"({"templates":{"__s":"string"}})"), SchemaError);
  EXPECT_THROW(schemaJson(R"({"templates":{"_t__s":"string"}})"), SchemaError);
}

TEST_F(SchemaTest, variantParentsMustBeAuthoredAndDefaultsMustExist) {
  for (auto field : {R"({"type":"text","defaults":{"value":"s"}})",
                     R"({"type":"text","defaults":{"search":"missing"}})",
                     R"({"type":"text","defaults":{"value":""}})",
                     R"({"type":"text","variants":{"s":"string"},"defaults":{"value":"S"}})",
                     R"({"parent":"a__s"})",
                     R"({"type":"text","variants":{"s":{"parent":"a__self"}}})",
                     R"({"type":"text","variants":{"s":{"parent":"unknown"}}})",
                     R"({"type":"text","variants":{"s":{}}})"}) {
    SCOPED_TRACE(field);
    EXPECT_THROW(schemaJson(std::string("{\"fields\":{\"a\":") + field + "}}"), SchemaError);
  }
  auto base = schemaJson(R"({"templates":{"_t":{"type":"text","variants":{"s":"string"},
                                               "defaults":{"value":"s"}}}})");
  for (auto variants : {"{}", R"({"x":"int"})"}) {
    EXPECT_THROW(schemaJson(std::string(R"({"fields":{"a":{"parent":"_t","variants":)") +
                            variants + "}}}", base.get()), SchemaError);
  }
  auto explicitSelf = schemaJson(R"({"fields":{"a":{"type":"string","defaults":{"search":"SELF","value":"self"}}}})");
  EXPECT_EQ("a", explicitSelf->resolveFor("a", OpClass::SEARCH).physicalName);
}

TEST_F(SchemaTest, variantPhysicalLengthsAndUnboundedSelfSelector) {
  const std::string root(124, 'a');
  auto s = schemaJson("{\"fields\":{\"" + root + "\":{\"type\":\"text\",\"variants\":{\"s\":\"string\"}}}}");
  EXPECT_EQ(127u, s->resolveFor(root + "__s", OpClass::VALUE).physicalName.size());
  EXPECT_THROW(schemaJson("{\"fields\":{\"" + root + "b\":{\"type\":\"text\",\"variants\":{\"s\":\"string\"}}}}"), SchemaError);
  auto templ = schemaJson(R"({"templates":{"_t":{"type":"text","variants":{"short":"string","longest":"int"}}}})");
  std::string dynamic = std::string(116, 'a') + "_t"; // 127 - 2 - 7 = 118
  EXPECT_EQ(127u, templ->resolveFor(dynamic + "__longest", OpClass::VALUE).physicalName.size());
  dynamic = "a" + dynamic;
  EXPECT_THROW(templ->resolveInput(dynamic), RequestError);
  EXPECT_EQ(dynamic + "__short", templ->resolveFor(dynamic + "__short", OpClass::VALUE).physicalName);
  EXPECT_THROW(templ->resolveFor(dynamic + "__longest", OpClass::VALUE), RequestError);
  EXPECT_TRUE(templ->getFieldTypePtr(dynamic));
  SchemaBuilder b;
  std::string longRoot(127, 'x');
  b.field(longRoot).type = FieldClass::STRING;
  auto longSchema = b.build();
  EXPECT_EQ(longRoot, longSchema->resolveFor(longRoot + "__self", OpClass::VALUE).physicalName);

  auto generated = schemaJson(R"({"templates":{"_t":{"type":"text",
      "variants":{"v":{"type":"text","endpos":true}}}}})");
  std::string withEnds = std::string(113, 'x') + "_t";
  EXPECT_NO_THROW(generated->resolveInput(withEnds));
  EXPECT_EQ(127u, generated->resolveFor(withEnds + "__v__endpos_", OpClass::VALUE).physicalName.size());
  EXPECT_THROW(generated->resolveInput("x" + withEnds), RequestError);
}

TEST_F(SchemaTest, variantSparseJsonAndProtobufRoundTrips) {
  auto s = schemaJson(R"({"templates":{
    "_name":{"type":"text","variants":{"z":"int","s":{"type":"string","normalizer":["nfkc_cf","fold"]}},
             "defaults":{"value":"s"}},
    "_names":{"parent":"_name","multi":true}
  },"fields":{
    "author":{"parent":"_names"},
    "clear":{"parent":"_name","variants":{},"defaults":{}},
    "raw":{"type":"string","normalizer":[],"stored_resource":""}
  }})");
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef out;
  s->toProto(&out, arena);
  const auto& author = *out.fields.at("author");
  EXPECT_EQ("_names", author.parent);
  EXPECT_FALSE(author.type);
  EXPECT_FALSE(author.variants);
  EXPECT_FALSE(author.defaults);
  const auto& clear = *out.fields.at("clear");
  ASSERT_TRUE(clear.variants);
  EXPECT_TRUE(clear.variants->entries.empty());
  ASSERT_TRUE(clear.defaults);
  EXPECT_FALSE(clear.defaults->search);
  EXPECT_FALSE(clear.defaults->value);
  const auto& labels = out.templates.at("_name")->variants->entries;
  ASSERT_EQ(2u, labels.size());
  EXPECT_EQ("s", labels[0].first);
  EXPECT_EQ("z", labels[1].first);
  ASSERT_TRUE(out.fields.at("raw")->normalizer);
  EXPECT_TRUE(out.fields.at("raw")->normalizer->filters.empty());
  ASSERT_TRUE(out.fields.at("raw")->stored_resource);
  EXPECT_TRUE(out.fields.at("raw")->stored_resource->empty());
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(out, bytes));
  api::SchemaDef decoded;
  ASSERT_TRUE(api::decode(decoded, api::copyToPaddedInput(bytes, arena), arena));
  auto protoRound = Schema::fromProto(decoded);
  EXPECT_EQ(s->sourceDef_, protoRound->sourceDef_);
  std::string json = authoredJson(*s);
  EXPECT_NE(std::string::npos, json.find("\"variants\":{}"));
  EXPECT_NE(std::string::npos, json.find("\"defaults\":{}"));
  EXPECT_NE(std::string::npos, json.find("\"normalizer\":[]"));
  auto jsonRound = schemaJson(json);
  EXPECT_EQ(s->sourceDef_, jsonRound->sourceDef_);
  auto postedGet = schemaJson(json, s.get());
  EXPECT_EQ(s->sourceDef_, postedGet->sourceDef_);
  EXPECT_EQ("author__s", postedGet->resolveFor("author", OpClass::VALUE).physicalName);
  EXPECT_TRUE(postedGet->resolveInput("clear").owner->variants.empty());
  EXPECT_EQ("book_name__s", postedGet->resolveFor("book_name", OpClass::VALUE).physicalName);
}

TEST_F(SchemaTest, variantSetRecompilesParentsAndReplacesWholeDefinitions) {
  auto s = schemaJson(R"({"templates":{
    "_s":{"type":"string","normalizer":["lowercase"]},
    "_t":{"type":"text","variants":{"s":{"parent":"_s"}},"defaults":{"value":"s"}}
  },"fields":{"author":{"parent":"_t"}}})");
  auto changed = schemaJson(R"({"templates":{"_s":{"type":"int"}}})", s.get());
  EXPECT_EQ(FieldType::INT, changed->physical("author__s")->type());
  EXPECT_EQ(FieldType::INT, changed->physical("book_t__s")->type());
  auto cleared = schemaJson(R"({"templates":{"_t":{"type":"text"}}})", changed.get());
  EXPECT_TRUE(cleared->resolveInput("author").owner->variants.empty());
  EXPECT_EQ("author", cleared->resolveFor("author", OpClass::VALUE).physicalName);
  auto invalidBase = schemaJson(R"({"templates":{"_t":{"type":"text","variants":{"s":"string"}}},
                                  "fields":{"author":{"parent":"_t","defaults":{"value":"s"}}}})");
  EXPECT_THROW(schemaJson(R"({"templates":{"_t":{"type":"text","variants":{}}}})", invalidBase.get()), SchemaError);
}

TEST_F(SchemaTest, stringNormalizerInheritanceWholeValueAndClearing) {
  auto s = schemaJson(R"({"templates":{"_s":{"type":"string","normalizer":["nfkc_cf","fold"]}},
    "fields":{"a":{"parent":"_s"},"b":{"parent":"_s"},"raw":{"parent":"_s","normalizer":[]},
              "t":{"parent":"_s","type":"text"},
              "owner":{"type":"text","variants":{"s":{"parent":"_s"}}}}})");
  auto* a = (StrFieldType*)s->physical("a");
  EXPECT_EQ(a->normalizer, ((StrFieldType*)s->physical("b"))->normalizer);
  EXPECT_EQ(a->normalizer, ((StrFieldType*)s->physical("owner__s"))->normalizer);
  EXPECT_EQ(a->normalizer, ((StrFieldType*)s->physical("dynamic_s"))->normalizer);
  EXPECT_EQ("keyword", a->normalizer->tokenizer->name);
  std::string value = "LE GUIN Caf\xc3\xa9";
  a->normalize(value);
  EXPECT_EQ("le guin cafe", value);
  value.clear();
  a->normalize(value);
  EXPECT_TRUE(value.empty());
  value = "KEEP Case";
  ((StrFieldType*)s->physical("raw"))->normalize(value);
  EXPECT_EQ("KEEP Case", value);
  StrFieldType identity("identity");
  identity.normalize(value);
  EXPECT_EQ("KEEP Case", value);
}

TEST_F(SchemaTest, stringNormalizerSchemaValidation) {
  for (auto field : {
      R"({"type":"text","normalizer":[]})", R"({"type":"int","normalizer":["lowercase"]})",
      R"({"type":"string","normalizer":["whitespace"]})", R"({"type":"string","normalizer":["keyword"]})",
      R"({"type":"string","normalizer":["unicode_word"]})", R"({"type":"string","normalizer":["unknown"]})",
      R"({"type":"string","normalizer":[{}]})",
      R"({"type":"string","normalizer":["kstem"]})",
      R"({"type":"string","normalizer":["english_possessive"]})",
      R"({"type":"string","normalizer":[{"name":"kstem","params":{"possessive":true}}]})",
      R"({"type":"string","normalizer":[{"name":"fold","params":{"invalid":true}}]})",
      R"({"type":"string","analyzer":{"tokenizer":"keyword"}})",
      R"({"type":"text","variants":{"s":{"type":"string","normalizer":["keyword"]}}})"}) {
    SCOPED_TRACE(field);
    EXPECT_THROW(schemaJson(std::string("{\"fields\":{\"a\":") + field + "}}"), SchemaError);
  }
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  EXPECT_FALSE(api::read_json(def, R"({"fields":{"a":{"type":"string","normalizer":{"tokenizer":"keyword"}}}})", arena));
}

TEST_F(SchemaTest, storedResourceEmptyStillInheritsOnPrimary) {
  auto s = schemaJson(R"({"templates":{"_t":{"type":"text","stored_resource":"_cold_"}},
                         "fields":{"a":{"parent":"_t","stored_resource":""}},
                         "stored_resources":{"_cold_":{}}})");
  EXPECT_EQ("_cold_", s->physical("a")->storedResource_);
  EXPECT_EQ("_cold_", schemaJson(authoredJson(*s))->physical("a")->storedResource_);
}

TEST_F(SchemaTest, resolvedHandlesUseHandBuiltFieldTypesWithoutOwners) {
  Schema s;
  auto concrete = std::make_shared<TextFieldType>("different_type_name");
  auto prototype = std::make_shared<StrFieldType>("_s", FieldType::INDEX_DOCS | FieldType::ABSTRACT);
  s.fieldTypeMap["plain"] = concrete;
  s.fieldTypeMap["_s"] = prototype;
  for (auto name : {"plain", "dynamic_s"}) {
    SCOPED_TRACE(name);
    auto input = s.resolveInput(name);
    EXPECT_EQ(nullptr, input.owner);
    EXPECT_EQ(name, input.logicalName);
    EXPECT_EQ(name, input.physicalName);
    EXPECT_EQ(FieldRole::PRIMARY, input.role);
    EXPECT_EQ(s.getFieldTypePtr(name), input.fieldType);
    for (auto op : {OpClass::SEARCH, OpClass::VALUE, OpClass::EXISTS, OpClass::RETRIEVE}) {
      auto bare = s.resolveFor(name, op);
      auto explicitSelf = s.resolveFor(std::string(name) + "__self", op);
      EXPECT_EQ(nullptr, bare.owner);
      EXPECT_EQ(nullptr, explicitSelf.owner);
      EXPECT_EQ(input.fieldType, bare.fieldType);
      EXPECT_EQ(input.fieldType, explicitSelf.fieldType);
      EXPECT_EQ(name, bare.physicalName);
      EXPECT_EQ(name, explicitSelf.physicalName);
      EXPECT_THROW(s.resolveFor(std::string(name) + "__x", op), RequestError);
    }
  }
  EXPECT_EQ(concrete, s.getFieldTypeEx("plain"));
  EXPECT_EQ(prototype, s.getFieldTypeOrNull("dynamic_s"));
  EXPECT_EQ(nullptr, s.getFieldTypePtr("dynamic_s__x"));
  EXPECT_EQ(nullptr, s.getFieldTypePtr("_s"));
  EXPECT_EQ(nullptr, s.getFieldTypeOrNull("missing"));
  EXPECT_THROW(s.getFieldTypeEx("missing"), RequestError);
}

TEST_F(SchemaTest, resolvedHandleNamesSurviveCopiesAndMoves) {
  auto s = schemaJson(R"({"templates":{"_t":{"type":"text","variants":{"s":"string"},
                                               "defaults":{"value":"s"}}}})");
  for (auto name : {"short_t", "longer_than_small_string_storage_t"}) {
    auto handle = [&] {
      std::string selector = std::string(name) + "__s";
      return s->resolveFor(selector, OpClass::VALUE);
    }();
    auto copy = handle;
    auto moved = std::move(handle);
    EXPECT_EQ(name, copy.logicalName);
    EXPECT_EQ(name, moved.logicalName);
    EXPECT_EQ(std::string(name) + "__s", copy.physicalName);
    EXPECT_EQ(copy.physicalName, moved.physicalName);
    EXPECT_EQ(copy.fieldType, moved.fieldType);
    EXPECT_EQ(copy.owner, moved.owner);
  }
}


TEST_F(SchemaTest, concurrentSchemaTransactionsCompose) {
  CollectionHelper helper("schema_transactions");
  tbb::task_arena arena(2);
  arena.execute([&] {
    tbb::parallel_for(0, 8, [&](int i) {
      SchemaBuilder builder;
      builder.field("field" + std::to_string(i)).type = FieldClass::STRING;
      builder.set(helper.collection());
    });
  });
  auto schema = helper.collection().getSchema();
  for (int i = 0; i < 8; i++) EXPECT_NE(nullptr, schema->getFieldTypePtr("field" + std::to_string(i)));
  auto manifest = readDurableIndexInfo(helper.getIndexWriter()->dir);
  auto stored = SchemaCache{}.load(helper.getIndexWriter()->dir, *manifest);
  EXPECT_EQ(schema->introducedGen, stored->introducedGen);
  EXPECT_TRUE(manifest->segments.empty());
}

// The resolved view reports the expanded analyzer (never just a name) and, for a
// named analyzer, the name it came from; the authored schema keeps the name.
TEST_F(SchemaTest, namedAnalyzerResolvedView) {
  CollectionHelper helper;
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "named":{"type":"text","analyzer":"english"},
    "ex":{"type":"text","analyzer":{"name":"example"}},
    "authored":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf","fold","kstem"]}}
  }})", arena, &error)) << error;
  auto schema = helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET)->schema;

  glz::generic_sorted_u64 json;
  ASSERT_FALSE(glz::read_json(json, helper.getIndexWriter()->snapshots.readers.resolvedSchema()));
  auto self = [&](std::string_view field, std::string_view property) {
    return glz::write_json(json["fields"][field]["representations"]["self"][property]).value();
  };
  constexpr std::string_view english =
      R"({"char_filters":[],"filters":["nfkc_cf","fold","kstem"],"tokenizer":"unicode_word"})";
  EXPECT_EQ(english, self("named", "analyzer"));
  EXPECT_EQ(R"("english")", self("named", "analyzer_preset"));
  EXPECT_EQ(R"({"char_filters":["strip_x"],"filters":["lowercase","example_reverse"],"tokenizer":"whitespace"})",
            self("ex", "analyzer"));
  EXPECT_EQ(R"("example")", self("ex", "analyzer_preset"));
  // an authored equivalent shows the same expansion and no preset
  EXPECT_EQ(english, self("authored", "analyzer"));
  auto* namedAnalyzer = ((TextFieldType*)schema->getFieldTypePtr("named"))->analyzer_.get();
  auto* authoredAnalyzer = ((TextFieldType*)schema->getFieldTypePtr("authored"))->analyzer_.get();
  EXPECT_EQ(namedAnalyzer->canonical, authoredAnalyzer->canonical);
  auto signatures = schema->signatures();
  EXPECT_EQ(signatures.at("named").properties, signatures.at("authored").properties);
  EXPECT_FALSE(json["fields"]["authored"]["representations"]["self"].get<glz::generic_sorted_u64::object_t>()
                   .contains("analyzer_preset"));

  // the sparse authored view keeps what was written
  EXPECT_NE(std::string::npos, authoredJson(*schema).find(R"("analyzer":{"name":"english"})"));
  // a named analyzer is a field-level unit for inheritance like any other analyzer
  auto inherited = schemaJson(R"({"templates":{"_e":{"type":"text","analyzer":"english"}},"fields":{"a":{"parent":"_e"}}})");
  EXPECT_EQ("english", ((TextFieldType*)inherited->getFieldTypePtr("a"))->analyzer_->presetName);
  // char filters alone keep the inherited named analyzer, replacing its char filters
  auto cleaned = schemaJson(R"({"templates":{"_e":{"type":"text","analyzer":"english"}},
    "fields":{"a":{"parent":"_e","analyzer":{"char_filters":["html_strip"]}}}})");
  auto* cleanedAnalyzer = ((TextFieldType*)cleaned->getFieldTypePtr("a"))->analyzer_.get();
  EXPECT_EQ("english", cleanedAnalyzer->presetName);
  EXPECT_EQ(std::string(english).replace(16, 2, R"(["html_strip"])"), cleanedAnalyzer->canonical);
  // a named analyzer on a non-text field is rejected like any analyzer
  EXPECT_THROW(schemaJson(R"({"fields":{"n":{"type":"int","analyzer":"english"}}})"), SchemaError);
  // unknown names and mixed forms fail with the teaching message and the field
  try {
    schemaJson(R"({"fields":{"t":{"type":"text","analyzer":"klingon"}}})");
    FAIL() << "unknown analyzer accepted";
  } catch (const SchemaError& e) {
    EXPECT_NE(std::string::npos, std::string(e.what()).find("unknown analyzer 'klingon'; valid analyzers: ")) << e.what();
    EXPECT_NE(std::string::npos, std::string(e.what()).find("(field: t)")) << e.what();
  }
  EXPECT_THROW(schemaJson(R"({"fields":{"t":{"type":"text","analyzer":{"name":"english","filters":["fold"]}}}})"),
               SchemaError);
}

TEST_F(SchemaTest, nestedNamesProveEveryContainingComponent) {
  auto s = schemaJson(R"({"fields":{"items":"nested","items.parts":"nested",
    "items.title":{"type":"text","variants":{"s":"string"}}},
    "templates":{"_s":"string","_nested":"nested"}})");
  EXPECT_EQ(FieldType::NESTED, s->resolveInput("items").fieldType->type());
  EXPECT_EQ("items.parts", s->resolveInput("items.parts.code_s").path);
  EXPECT_EQ("items.title__s", s->resolveFor("items.title", OpClass::VALUE).physicalName);
  EXPECT_EQ("items.title", s->resolveFor("items.title__self", OpClass::SEARCH).physicalName);
  EXPECT_EQ(FieldType::STRING, s->physical("lines_nested.parts_nested.code_s")->type());
  EXPECT_NO_THROW(s->requirePath("lines_nested.parts_nested"));
  for (auto name : {"unknown.code_s", "items.title.code_s", "items__s.title", "items._version_"}) {
    EXPECT_THROW(s->resolveFor(name, OpClass::PRIMARY), RequestError) << name;
    EXPECT_EQ(nullptr, s->getFieldTypePtr(name)) << name;
  }
  EXPECT_THROW(schemaJson(R"({"fields":{"missing.color":"string"}})"), SchemaError);
  EXPECT_THROW(schemaJson(R"({"fields":{"items":"string","items.color":"string"}})"), SchemaError);
  auto defaults = Schema::createDefaultSchema();
  EXPECT_EQ(FieldType::NESTED, defaults->resolveInput("lines_nested").fieldType->type());
}

TEST_F(SchemaTest, nestedPathRejectsValueSettings) {
  for (auto option : {R"("multi":false)", R"("stored":false)", R"("column":false)",
                      R"("index":"none")", R"("variants":{})", R"("defaults":{})",
                      R"("dims":0)", R"("truncate_dims":0)", R"("stored_resource":"")",
                      R"("analyzer":{})", R"("normalizer":[])", R"("long_terms":"truncate")"}) {
    EXPECT_THROW(schemaJson("{\"fields\":{\"items\":{\"type\":\"nested\"," + std::string(option) + "}}}"), SchemaError)
        << option;
  }
  EXPECT_THROW(schemaJson(R"({"fields":{"items":{"type":"nested","parent":"_scalar"}},
    "templates":{"_scalar":{"type":"string","column":true}}})"), SchemaError);
}

TEST_F(SchemaTest, relativeResolutionMemosAreScopedAndRestoreTheirView) {
  auto s = schemaJson(R"({"fields":{"items":"nested","items.parts":"nested",
    "items.code":"string","items.parts.code":"int","code":"text"}})");
  ParseView view(*s);
  auto& fields = view.fields;
  auto* root = &fields.resolve("code", OpClass::PRIMARY);
  {
    auto scope = view.scoped("items");
    auto* item = &fields.resolve("code", OpClass::PRIMARY);
    EXPECT_EQ("items.code", item->physicalName);
    EXPECT_NE(root, item);
    EXPECT_EQ("items.parts.code", fields.resolve("parts.code", OpClass::PRIMARY).physicalName);
    EXPECT_THROW(fields.resolveLocal("parts.code", OpClass::PRIMARY), RequestError);
    {
      auto deeper = view.scoped("items.parts");
      EXPECT_EQ("items.parts.code", fields.resolve("code", OpClass::PRIMARY).physicalName);
      auto copy = fields.resolve("code", OpClass::PRIMARY);
      EXPECT_EQ("items.parts", copy.path);
    }
    EXPECT_EQ(item, &fields.resolve("code", OpClass::PRIMARY));
    EXPECT_EQ("_version_", fields.resolve("_version_", OpClass::RETRIEVE).physicalName);
    try {
      fields.resolve("items.code", OpClass::SEARCH);
      FAIL() << "absolute field spelling accepted inside child view";
    } catch (const RequestError& e) {
      EXPECT_NE(std::string::npos, std::string(e.what()).find("view 'items'"));
    }
  }
  EXPECT_EQ(root, &fields.resolve("code", OpClass::PRIMARY));
}

TEST_F(SchemaTest, nestedSchemaHistoryPersistsAndReportsStructuralPaths) {
  CollectionHelper helper;
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{"items":"nested","items.color_s":"string"}})", arena));
  auto first = helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET)->schema;
  EXPECT_EQ("\"nested\"", first->signatures().at("items").properties.at("type"));
  EXPECT_TRUE(first->isNestedPath("items"));
  EXPECT_TRUE(first->isNestedPath("lines_nested"));
  EXPECT_FALSE(first->isNestedPath("items.color_s"));
  EXPECT_FALSE(first->isNestedPath("unknown"));
  EXPECT_EQ(FieldType::NESTED, first->resolveFor("items", OpClass::RETRIEVE).fieldType->type());
  ASSERT_TRUE(api::read_json(def, R"({"fields":{"items.parts_nested.weight_i":"int"}})", arena));
  auto next = helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET)->schema;
  EXPECT_EQ(first->introduction("items"), next->introduction("items"));
  auto manifest = readDurableIndexInfo(helper.getIndexWriter()->dir);
  auto stored = SchemaCache{}.load(helper.getIndexWriter()->dir, *manifest);
  EXPECT_EQ(FieldType::INT, stored->resolveFor("items.parts_nested.weight_i", OpClass::VALUE).fieldType->type());
  EXPECT_EQ(next->introducedGen, stored->introducedGen);
  glz::generic_sorted_u64 json;
  ASSERT_FALSE(glz::read_json(json, helper.getIndexWriter()->snapshots.readers.resolvedSchema()));
  EXPECT_EQ("\"nested\"", glz::write_json(json["fields"]["items"]["type"]).value());
  EXPECT_THROW(helper.collection().updateSchema(def, api::SchemaRequest_::Mode::REPLACE_ALL), SchemaError);
}

TEST_F(SchemaTest, qualifiedNamesRemainOpaqueInOverlayFilenames) {
  auto name = Postings::getSegmentOverlayFileName(1, "vec.items.Parts.embedding_v__raw", 3, 0, 1, 2);
  EXPECT_TRUE(Manifest::indexFile(name));
  EXPECT_EQ(2u, Manifest::fileEpoch(name));
  EXPECT_NE(name, Postings::getSegmentOverlayFileName(1, "vec.items.parts.embedding_v__raw", 3, 0, 1, 2));
}

TEST_F(SchemaTest, nestedReverseMapIsAnInheritedWriteSetting) {
  auto schema = schemaJson(R"({"templates":{"_nested":{"type":"nested","reverse_map":false}},
    "fields":{"items":{"parent":"_nested"},"items.parts":"nested",
      "enabled":{"parent":"_nested","reverse_map":true}}})");
  auto enabled = [&](std::string_view name) {
    return ((const NestedFieldType*)schema->resolveInput(name).fieldType)->reverseMap;
  };
  EXPECT_FALSE(enabled("items")); EXPECT_TRUE(enabled("items.parts")); EXPECT_TRUE(enabled("enabled"));
  EXPECT_FALSE(enabled("dynamic_nested")); EXPECT_FALSE(enabled("items.dynamic_nested"));
  EXPECT_TRUE(((const NestedFieldType*)Schema::createDefaultSchema()->resolveInput("dynamic_nested").fieldType)->reverseMap);
  auto serialized = authoredJson(*schema);
  EXPECT_NE(std::string::npos, serialized.find("\"reverse_map\":false"));
  auto roundTrip = schemaJson(serialized);
  EXPECT_FALSE(((const NestedFieldType*)roundTrip->resolveInput("dynamic_nested").fieldType)->reverseMap);
  for (auto type : {"string","int","text","geo_point"}) {
    try {
      schemaJson("{\"fields\":{\"value\":{\"type\":\"" + std::string(type) + "\",\"reverse_map\":false}}}");
      FAIL() << type;
    } catch (const SchemaError& e) {
      EXPECT_NE(std::string::npos, std::string(e.what()).find("reverse_map"));
      EXPECT_NE(std::string::npos, std::string(e.what()).find("value"));
    }
  }
  EXPECT_THROW(schemaJson(R"({"fields":{"value":{"type":"string","variants":{"s":{"type":"string","reverse_map":true}}}}})"), SchemaError);
}

TEST_F(SchemaTest, changingNestedReverseMapPreservesIntroductionAndPersists) {
  CollectionHelper helper;
  SchemaBuilder initial;
  initial.field("items").type = api::FieldDef::FieldClass::NESTED;
  auto first = initial.set(helper.collection());
  SchemaBuilder change;
  auto& path = change.field("items"); path.type = api::FieldDef::FieldClass::NESTED; path.reverse_map = false;
  auto next = change.set(helper.collection());
  EXPECT_EQ(first->introduction("items"), next->introduction("items"));
  EXPECT_EQ(first->signatures().at("items").properties, next->signatures().at("items").properties);
  auto manifest = readDurableIndexInfo(helper.getIndexWriter()->dir);
  auto stored = SchemaCache{}.load(helper.getIndexWriter()->dir, *manifest);
  EXPECT_FALSE(((const NestedFieldType*)stored->resolveInput("items").fieldType)->reverseMap);
  glz::generic_sorted_u64 json;
  ASSERT_FALSE(glz::read_json(json, helper.getIndexWriter()->snapshots.readers.resolvedSchema()));
  EXPECT_EQ("false", glz::write_json(json["fields"]["items"]["reverse_map"]).value());
}
