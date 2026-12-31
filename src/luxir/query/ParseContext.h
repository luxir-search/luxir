// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <unordered_map>

#include <google/protobuf/arena.h>

#include "luxir/api/luxir_types.hpp"
#include "luxir/query/ParseView.h"
#include "luxir/query/Warnings.h"
#include "luxir/util/Clock.h"
#include "luxir/util/MemPool.h"

namespace luxir {

class CollapsePlan;
class IndexReader;
class LuxirNode;
class SearchRequest;
class Query;
class FirstFoundQuery;

// A named clause (api::Query.name) of one result list. Each list has its own
// names: a TopDocs its query and filters, a Fusion its sources' and its own
// filters. Other queries parsed in the same scope (operation domains) still
// claim their name, with `inList` false.
struct NamedClause {
  Query* query;
  const api::TopDocs* list;  // the TopDocs whose query or filter holds it; null for a fusion filter
  std::string path;
  bool prohibited;
  bool inList;
  bool inFilter;  // within a filter of its list, not its query
};
using NamedClauses = std::unordered_map<std::string_view, NamedClause>;

// A simple_query or an instant_query of a list, as its match keys see it (see MatchKeys).
struct TypedBox {
  Query* query = nullptr;  // null if what was typed says nothing
  bool instant = false;
  bool relaxes = false;    // the steps of the list are its own
  bool required = false;   // every result of the list matches it
  std::span<const api::TypedValue> values = {};
  std::span<FirstFoundQuery* const> choices = {};  // parallel to values when any reading needs a dictionary
  std::optional<size_t> caretValue = {};
  std::span<const size_t> joinedValues = {};
};

// Request-scoped context threaded through query parsing and building: the
// pool the query tree is built into, the schema, the warnings sink (declared
// degradations, surfaced as SearchResponse.warnings), and the shared nesting
// budget and operator rules. This is the request-scoped parse/build context
// from the query-string design; the limits-config snapshot joins it later.
struct ParseContext {
  std::optional<NamedClauses> localNames;
  NamedClauses* names = nullptr;
  const api::TopDocs* list = nullptr;
  bool fusionFilter = false;  // parsing a Fusion's own filters
  bool inFilter = false;      // parsing a list's filters
  bool prohibited = false;
  // Gets the boxes that say something about the results of a list: those in its query, but
  // not in a filter, an exclusion or another path.
  std::vector<TypedBox>* boxes = nullptr;
  const CollapsePlan* collapse = nullptr;
  // Null for offline parsing; request parsers pass their engine's node.
  LuxirNode* node = nullptr;
  MemPool& pool;
  Schema& schema;
  google::protobuf::Arena& arena;
  // Warning message views must outlive response serialization; warn() copies
  // the message into the pool (whose lifetime spans the request).  May be
  // null when there is nowhere to surface warnings (direct engine tests).
  std::vector<api::Warning>* warnings = nullptr;
  // Top-level operation owning this parse. Warning text uses it to identify
  // the affected request path.
  std::string_view opName;

  // ONE nesting budget for everything recursive a request can stack: the
  // structured-query walk and any string parse it triggers (expr, including
  // re-entrant parses mid-walk) debit the same counter, so nesting one
  // parser inside another cannot reset the available depth.  Request-shape
  // limit: deterministic for a given request, so exceeding it errors freely.
  // Only what is typed into a simple_query has an allowance of its own.
  // The value is a generous default until the limits-config snapshot exists.
  int nestingBudget = 128;
  // Operator rule for unbounded prefix, wildcard, and regex queries; zero is off.
  int32_t minLiteralPrefix = 0;

  // Stable across every short-lived QueryBuilder participating in this parse.
  // Request-facing constructors require this explicitly so adding a parser
  // call site cannot silently fall back to UTC.
  CoerceContext coerceContext;
  std::optional<ParseView> localView;
  ParseView& view;
  FieldResolver& fields;
  std::map<const api::Val*, std::pair<std::string_view, size_t>> exactSources;

  ParseContext(MemPool& pool, Schema& schema, google::protobuf::Arena& arena,
               const CoerceContext& coerceContext,
               std::string_view opName,
               std::vector<api::Warning>* warnings = nullptr,
               ParseView* view = nullptr, LuxirNode* node = nullptr)
    : node(node), pool(pool), schema(schema), arena(arena), warnings(warnings), opName(opName),
      coerceContext(coerceContext),
      localView(view ? std::nullopt : std::optional<ParseView>(std::in_place, schema)),
      view(view ? *view : *localView),
      fields(this->view.fields) {}

  // code must be a string with static storage duration (a literal).
  // Repeats are dropped.
  void warn(std::string_view code, std::string_view message) {
    if (warnings != nullptr) addWarning(*warnings, pool, code, message);
  }
};

// RAII debit of the shared nesting budget for one recursion level.  The check
// precedes the debit: a throwing ctor runs no dtor, and the budget must
// balance on unwind (it is shared across the request).
struct NestingScope {
  ParseContext& context;
  explicit NestingScope(ParseContext& context) : context(context) {
    if (context.nestingBudget <= 0) {
      throw std::runtime_error("request nesting exceeds the supported depth");
    }
    --context.nestingBudget;
  }
  ~NestingScope() { ++context.nestingBudget; }
};

} // namespace luxir
