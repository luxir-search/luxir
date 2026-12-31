// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The query-string dialects end users type: simple_query and expr.

#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <memory_resource>
#include <string_view>
#include <vector>

#include "FuzzTarget.h"
#include "luxir/query/ExprParser.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/server/ProtoUpdateMessage.h"

namespace {

using namespace luxir;

template <class Message>
Message fromJson(std::string_view json, std::pmr::memory_resource& arena) {
  Message message;
  std::string error;
  if (!api::read_json(message, json, arena, &error)) {
    fprintf(stderr, "bad fuzz setup: %s\n", error.c_str());
    abort();
  }
  return message;
}

// A field of each kind that the parsers pick arms for.
constexpr std::string_view FIELDS = R"({"fields":{"title":{"type":"text"},"body":{"type":"text"},"status":{"type":"string"},
    "count":{"type":"int"},"rating":{"type":"float"},"created":{"type":"date"},"tags":{"type":"text","index_options":"freqs"},
    "sku":{"type":"string","long_terms":"reject"},"attrs":{"type":"flattened"}}})";

Schema* fuzzSchema() {
  static std::shared_ptr<Schema> schema = [] {
    std::pmr::monotonic_buffer_resource arena;
    return Schema::fromProto(fromJson<api::SchemaDef>(FIELDS, arena), nullptr);
  }();
  return schema.get();
}

// An engine with a few documents, which stays from one input to the next.
class Engine {
  static LuxirConfig config() {
    LuxirConfig config;
    config.search.multiterm_min_prefix_length = 3;
    return config;
  }

  LuxirNode node{config()};

public:
  Engine() {
    std::pmr::monotonic_buffer_resource arena;
    auto collection = node.getOrCreateCollection(CollectionId::of("typed"));
    collection->updateSchema(fromJson<api::SchemaDef>(FIELDS, arena), api::SchemaRequest_::Mode::SET);
    auto update = fromJson<api::UpdateRequest>(R"({"collection":"typed","commit":{},"docs":[
        {"id":"1","title":"hello world","body":"foo bar","tags":"red blue","sku":"a-1","count":1,"attrs":{"k":"v"}},
        {"id":"2","title":"hello","body":"world foo","status":"new","count":2,"created":"2024-01-01T00:00:00Z"}]})", arena);
    struct Message : ProtoUpdateMessage {
      using ProtoUpdateMessage::ProtoUpdateMessage;
      std::promise<bool> finished;
      void done(IndexWriter&) override { finished.set_value(finishResponse()->status == ResponseStatus::OK); }
    } message(&update);
    if (!collection->getShard()->getIndexWriter()->submitUpdate(&message) || !message.finished.get_future().get()) {
      fprintf(stderr, "bad fuzz setup: documents\n");
      abort();
    }
  }

  // Nothing that is typed may fail.
  void search(const api::Query& query) {
    struct Request : SearchRequest {
      using SearchRequest::SearchRequest;
      ReplyStatus reply(SearchResponse& response) override {
        if (!response.proto.error) return ReplyStatus::OK;
        fprintf(stderr, "a query refused its input: %.*s\n", (int)response.proto.error->message.size(),
                response.proto.error->message.data());
        abort();
      }
      void done() override {}
    };
    api::TopDocs top;
    top.query = &query;
    top.count_limit = -1;
    api::SearchOp op;
    op.kind = top;
    std::pair<std::string_view, hpp_proto::indirect_view<api::SearchOp>> ops[] = {{"q", &op}};
    ReqProto request;
    request.collection = "typed";
    request.ops = ops;
    google::protobuf::Arena arena;
    node.getSearchEngine().submit(*luxir::arenaCreate<Request>(arena, node.getSearchEngine(), request, arena), 1);
  }
};

}  // namespace

LUXIR_FUZZ_TARGET(simple_query) {
  static Engine engine;
  static const std::vector<api::WeightedField> fields{{"title", 2.0f}, {"body", {}}, {"tags", {}}, {"sku", {}}};
  static const auto simpleFields = [] {
    std::vector<api::SimpleField> result;
    for (const auto& field : fields) result.push_back({field.field, field.weight});
    return result;
  }();
  static const std::vector<api::InstantField> byOrder{{"title", {}}, {"body", {}}, {"tags", {}}, {"sku", {}}};
  static const std::vector<api::WeightedField> count{{"count", {}}}, sku{{"sku", {}}, {"rating", {}}};
  static const std::pair<std::string_view, api::Qualifier> any[] = {{"*", {}}};
  static const std::pair<std::string_view, api::Qualifier> own[] = {{"title", {fields}}, {"n", {count, true}}, {"sku", {sku, true}}, {"*t*", {{}, true}}};
  for (int kind = 0; kind < 6; kind++) {
    api::Query query;
    auto fill = [&](auto& typed, const auto& fields) {
      typed.q = luxir::fuzz::text(data, size);
      typed.fields = fields;
      typed.qualifiers = any;
      if (kind % 2 == 0) return;
      typed.qualifiers = own;
      typed.operator_ = api::Match_::Operator::AND;
    };
    if (kind < 4) {
      auto& typed = query.kind.emplace<api::SimpleQuery>();
      fill(typed, simpleFields);
      if (kind >= 2) typed.typos.emplace();
    } else {
      auto& typed = query.kind.emplace<api::InstantQuery>();
      fill(typed, byOrder);
      if (kind == 4) {
        auto& relax = typed.relax.emplace();
        relax.typos_below.emplace().kind = int64_t{1};
        relax.missing_below.emplace().kind = int64_t{1};
      }
    }
    engine.search(query);
  }
}

LUXIR_FUZZ_TARGET(expr) {
  std::pmr::monotonic_buffer_resource arena;
  ExprOptions options;
  options.schema = fuzzSchema();
  (void)parseExpr(luxir::fuzz::text(data, size), options, arena);
}
