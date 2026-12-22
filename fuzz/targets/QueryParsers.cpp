// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The query-string dialects end users type: simple_query and expr.

#include <memory>
#include <memory_resource>
#include <string_view>
#include <vector>

#include "FuzzTarget.h"
#include "luxir/query/ExprParser.h"
#include "luxir/query/SimpleQueryLowering.h"
#include "luxir/schema/Schema.h"

namespace {

using namespace luxir;

// A schema with one field of each kind the parsers pick arms for.
Schema* fuzzSchema() {
  static std::shared_ptr<Schema> schema = [] {
    auto s = Schema::createDefaultSchema();
    s->fieldTypeMap["title"] = std::make_shared<TextFieldType>("title");
    s->fieldTypeMap["body"] = std::make_shared<TextFieldType>("body");
    s->fieldTypeMap["status"] = std::make_shared<StrFieldType>("status");
    s->fieldTypeMap["count"] = std::make_shared<IntFieldType>("count");
    s->fieldTypeMap["rating"] = std::make_shared<FloatFieldType>("rating");
    s->fieldTypeMap["created"] = std::make_shared<DateFieldType>("created");
    return s;
  }();
  return schema.get();
}

}  // namespace

LUXIR_FUZZ_TARGET(simple_query) {
  static const std::vector<api::WeightedField> fields{{"title", 2.0f}, {"body", {}}};
  static const std::vector<api::WeightedField> count{{"count", {}}};
  static const std::pair<std::string_view, api::Qualifier> any[] = {{"*", {}}};
  static const std::pair<std::string_view, api::Qualifier> own[] = {{"title", {fields}}, {"n", {count, true}}, {"*t*", {{}, true}}};
  std::pmr::monotonic_buffer_resource arena;
  SimpleQueryOptions options(CoerceContext{});
  options.fields = fields;
  options.schema = fuzzSchema();
  options.qualifiers = any;
  (void)parseSimpleQuery(luxir::fuzz::text(data, size), options, arena);
  options.qualifiers = own;
  (void)parseSimpleQuery(luxir::fuzz::text(data, size), options, arena);
}

LUXIR_FUZZ_TARGET(expr) {
  std::pmr::monotonic_buffer_resource arena;
  ExprOptions options;
  options.schema = fuzzSchema();
  (void)parseExpr(luxir::fuzz::text(data, size), options, arena);
}
