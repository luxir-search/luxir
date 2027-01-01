// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/query/ExecutionProfile.h"
#include "luxir/query/ExecutionWarnings.h"
#include "luxir/query/MultiTermBudget.h"
#include "luxir/search/IndexReader.h"

namespace luxir {

class SearchRequest;

// What an operation at the root of a request, with everything below it, has
// used and reported: all that belongs to its results rather than to the
// request. A list that runs again starts over with a new one, and the response
// tells of the last. Running tasks add to it under the request's mutex.
class OpRecord final : public ExecutionWarnings, public ExecutionProfileSink {
  SearchRequest& req;

public:
  const std::string_view name;
  // Every query tree of the operation draws on it for its
  // prefix/wildcard/regex/range/fuzzy dictionary work.
  MultiTermBudget budget;
  // Declared degradations accumulated during parse/build (see ParseContext).
  // Message views point into the request's pool.
  std::vector<api::Warning> warnings;
  // Empty, with no backing allocation, unless an instrumented op observes
  // proto.profile=true during parsing.
  std::vector<std::unique_ptr<ExecutionProfileOpState>> profileOps;
  // One run per calculator that actually skips segments.
  std::vector<std::unique_ptr<ExecutionProfileRun>> pruned;

  // The budget counts toward `whole` as well.
  OpRecord(SearchRequest& req, std::string_view name, MultiTermBudget* whole);

  std::string_view opName() const {
    auto separator = name.find('/');
    return separator == std::string_view::npos ? name : name.substr(separator + 1);
  }

  void warnOnce(std::string_view code, std::string_view message) override;

  ExecutionProfileOpState* addExecutionProfileOp(std::string_view name);
  ExecutionProfileRun* addExecutionProfileRun(ExecutionProfileOpState* opState);
  ExecutionProfileRun* addQueryProfile(std::string_view name) override {
    return addExecutionProfileRun(addExecutionProfileOp(name));
  }
  void recordPrunedSegment(ExecutionProfileRun*& run, IndexReader::Segment& segment,
                           std::vector<std::string> details);
};

} // namespace luxir
