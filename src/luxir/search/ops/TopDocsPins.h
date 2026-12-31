// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/search/DocSet.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/search/SegDoc.h"

namespace luxir {

class IndexReader;
class SearchRequest;
struct CollapseKey;
enum class TermPolicy;

class TopDocsPins {
public:
  using DropReason = api::PinResult::DropReason;

  struct Located {
    segdoc doc;
    size_t index;
  };

  struct Hit {
    DropReason dropped = DropReason::UNAVAILABLE;
    bool passesFilters = false;
    bool matches = false;
    bool complete = false;
    std::optional<float> score;

    bool eligible() const { return dropped == DropReason::NONE; }
    bool organicMatch() const { return passesFilters && matches; }
  };

  struct Counts {
    int64_t added = 0;
    int64_t complete = 0;
  };

  struct Row {
    segdoc doc;
    std::optional<float> score;
    bool pinned;
    const CollapseKey* key = nullptr;
  };

  class Splice {
    friend class TopDocsPins;
    struct Piece {
      size_t end;
      size_t organic;
      std::optional<Row> pin;
    };
    RequestMemResource memory;
    std::pmr::vector<Piece> pieces{&memory};
    size_t length = 0;

  public:
    explicit Splice(RequestMemTracker& tracker) : memory(tracker, "pin splice", "result list") {}
    size_t size() const { return length; }
    Row row(size_t rank, std::function_ref<Row(size_t)> organicRow) const;
  };

private:
  std::span<const api::Pin> written;
  RequestMemResource retainedMemory;
  std::pmr::vector<std::pmr::string> terms;
  std::pmr::vector<Located> located;   // In segment and document order.
  bool resolved = false;

  std::pmr::map<uint64_t, size_t> place(std::span<const Hit> hits, SearchRequest& req,
                                      std::pmr::memory_resource& memory) const;
  static void reportPlaces(const std::pmr::map<uint64_t, size_t>& placed,
                           std::span<api::PinResult> results);

public:
  TopDocsPins(SearchRequest& req, std::string_view list, std::span<const api::Pin> pins, TermPolicy policy);

  static int64_t rankingDepth(std::span<const api::Pin> pins, int64_t pageEnd, int64_t maxDoc);

  void resolve(SearchRequest& req, IndexReader& reader);
  std::span<const api::Pin> pins() const { return written; }
  std::span<const std::pmr::string> indexedIds() const { return terms; }
  std::span<const Located> resolvedPins() const { return located; }
  std::span<const Located> inSegment(int32_t segment) const;
  DomainHandle include(int32_t segment, int32_t maxDoc, DomainHandle organic,
                       std::span<const Hit> hits) const;
  static Counts additions(std::span<const Hit> hits);
  std::span<api::PinResult> results(SearchRequest& req, std::span<const Hit> hits, bool reservedOnly) const;
  Splice* splice(SearchRequest& req, std::span<const Hit> hits, size_t organicSize, size_t pageEnd,
                 std::function_ref<Row(size_t)> organicRow,
                 std::span<api::PinResult> results, std::span<const CollapseKey> keys = {}) const;
};

struct TopDocsPinPlans {
  std::vector<std::pair<const api::TopDocs*, TopDocsPins*>> lists;
  TopDocsPins* get(SearchRequest& req, const api::TopDocs& list, std::string_view name);
};

} // namespace luxir
