// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luxir {

class LuxirNode;

// One request to a plugin HTTP route. Views are valid for the handler call.
struct HttpPluginRequest {
  LuxirNode& node;
  std::string_view method;  // "GET", "POST", ...
  std::string_view path;    // without the query string
  // The default tenant: plugin routes are not reachable under /tenants/{t}/.
  std::string_view tenant;
  std::string_view body;
  // {name} segments of the route pattern, by name.
  std::vector<std::pair<std::string, std::string>> pathParams;
  // URL query parameters in order (a repeated key appears more than once).
  std::vector<std::pair<std::string, std::string>> queryParams;

  const std::string* pathParam(std::string_view name) const;
  // The last value of a query parameter, or null.
  const std::string* queryParam(std::string_view name) const;
};

// The handler's answer: a body, or a search to run in its place.
struct HttpPluginResponse {
  int status = 200;
  std::string contentType = "application/json";
  std::string body;
  // When set, the server runs this search request body (JSON) against
  // `searchCollection` as a search with default URL options and answers as
  // POST /collections/{searchCollection}/_search would (streaming, errors and
  // all). The request's own URL parameters are not applied to it; they reach
  // the handler as queryParams.
  std::optional<std::string> searchBody;
  std::string searchCollection;
};

// Runs where the route's HttpRouteExecutor says. Throw RequestError (or any
// ApiError) to answer with that error; anything else thrown answers 500.
using HttpHandler = std::function<void(HttpPluginRequest& request, HttpPluginResponse& response)>;

// Where a route's handler runs. Each choice trades isolation for promptness:
// pick the one that matches what the handler waits on.
enum class HttpRouteExecutor {
  // A worker of the node's search arena (the default): for work that
  // computes, as a search does. Searches, update submission and, through
  // the shared worker pool, indexing and commits use the same workers, so
  // the handler can queue behind them, and a handler that blocks holds a
  // worker they need.
  ARENA,
  // A plugin control thread (LuxirNode::getPluginControlExecutor,
  // server.plugin_control_threads): for a handler that waits on storage, a
  // writer's close or a lock. A long wait there takes no worker from
  // searches or indexing, and no thread from the engine's own control work;
  // the handler can queue behind other plugin control routes.
  CONTROL,
  // The connection's I/O thread, without a hop: for a cheap handler that
  // only reads in-memory state (a status) and must answer while every
  // worker and control thread is busy. It must not block: while it runs,
  // the other connections on that thread wait.
  IO,
};

struct HttpRoute {
  std::string method;
  std::string pattern;
  std::vector<std::string> segments;  // pattern split on '/', "{name}" for a capture
  HttpHandler handler;
  bool mutating = false;  // refused on a read-only node
  bool admin = false;     // served only on admin listeners
  HttpRouteExecutor executor = HttpRouteExecutor::ARENA;
};

// Plugin HTTP routes. A pattern is either under /_plugins/ (node level) or
// under /collections/{collection}/ (collection level; the collection must be
// captured by that name). Built-in endpoints always win, so a collection
// pattern may not end in a built-in endpoint name (_search, _update, _schema,
// _stats) or use _snapshot. Patterns may not overlap: two patterns with the
// same segment count must differ at some position where both are literals.
class HttpRouteRegistry {
  std::vector<HttpRoute> list;
  std::map<std::string, std::string, std::less<>> allowByPattern;
  bool isFrozen = false;

public:
  struct Match {
    std::vector<const HttpRoute*> routes;  // every method registered for the path
    std::vector<std::pair<std::string, std::string>> params;
    std::string_view allow;  // the methods, as an Allow header value
  };

  HttpRouteRegistry();
  static HttpRouteRegistry& global();

  // Throws std::invalid_argument on a bad method, pattern, duplicate or
  // overlapping pattern, or a null handler, std::logic_error after freeze.
  // admin: served only on admin listeners (see ListenerRole).
  void add(std::string method, std::string pattern, HttpHandler handler, bool mutating = false,
           bool admin = false, HttpRouteExecutor executor = HttpRouteExecutor::ARENA);
  // The routes whose pattern matches `path`, or nullopt.
  std::optional<Match> match(std::string_view path) const;
  const std::vector<HttpRoute>& routes() const { return list; }
  bool frozen() const { return isFrozen; }
  void freeze() { isFrozen = true; }
};

}  // namespace luxir
