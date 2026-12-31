// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>
#include "luxir/query/Query.h"
#include "luxir/util/ParamReader.h"

namespace luxir {
class SearchRequest;
class segdoc;
struct ParseContext;

// A decorator adds a column to emitted rows without changing ranking or membership.
// A call gets sorted rows of one segment. Stored inputs can split that
// segment into several calls; calls may run concurrently.
// Mutable readers/iterators must be call-local: the next batch can have lower doc IDs.
class HitDecorator {
public:
  // Original ranking query (null for browse) and its execution context.
  struct QuerySource { const Query* query; Query::Context& context; };

  virtual ~HitDecorator() = default;
  virtual std::string_view columnName() const = 0;

  // Runs once, serially, after materialization and before execution. Inspect
  // queries with Query::visit here and copy any borrowed data needed later.
  // Query parsing belongs to the maker. The source span is call-local.
  virtual void bind(std::span<const QuerySource> sources) { unused(sources); }

  // Called once just after bind, including for an empty page. Names are
  // view-relative, in the same order used by the input accessor.
  virtual std::span<const std::string_view> storedInputs() const { return {}; }

  // The row indexes the batch, just as it does in docs and out. The views
  // are call-local. An empty span is missing; a present "" has one value.
  using StoredValues = std::function_ref<std::span<const std::string_view>(size_t input, uint32_t row)>;

  // May run concurrently. Query::visit is only valid during serial planning.
  virtual void decorate(std::span<const segdoc> docs, std::span<const uint32_t> rows,
                        StoredValues stored, std::span<api::Val> out, std::pmr::memory_resource& mr) const = 0;
};

struct HitDecoratorPlan {
  struct Input {
    std::string name;
    std::string_view resource;
    FieldType* type;
    IndexReader::FieldSegments infos;
    IndexReader::FieldSegments storedInfos;
  };
  std::string_view name;  // Registered name, for request errors.
  std::shared_ptr<HitDecorator> decorator;
  std::vector<Input> inputs;

  void bind(IndexReader& reader, std::span<const HitDecorator::QuerySource> sources);
};

// Makers run in the logical phase. They validate parameters and fix
// columnName() before binding. This context and its source span are call-local.
struct DecoratorContext {
  SearchRequest& req;
  ParseContext& parse;
  // Original ranking queries, before separately supplied filters are folded in.
  // Null query means browse.
  struct QuerySource { const Query* query; Query::PlanningContext& planning; };
  std::span<const QuerySource> queries;
};

class HitDecoratorRegistry {
public:
  using Maker = std::function<std::shared_ptr<HitDecorator>(DecoratorContext&, const ParamReader&)>;
private:
  std::map<std::string, Maker, std::less<>> makers;
  bool frozen = false;
public:
  static HitDecoratorRegistry& global() { static HitDecoratorRegistry registry; return registry; }
  bool contains(std::string_view name) const { return makers.contains(name); }
  void freeze() { frozen = true; }
  void add(std::string name, Maker maker) {
    if (frozen) throw std::logic_error("hit decorator registry is frozen");
    if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos)
      throw std::invalid_argument("invalid hit decorator name: " + name);
    if (!maker || !makers.emplace(name, std::move(maker)).second)
      throw std::invalid_argument("invalid or duplicate hit decorator: " + name);
  }
  std::vector<HitDecoratorPlan> make(ParamReader::Entries specs, DecoratorContext& ctx) const {
    std::vector<HitDecoratorPlan> result;
    std::set<std::string_view> names, columns;
    for (const auto& [name, value] : specs) {
      if (!names.insert(name).second) throw RequestError("duplicate decorator '" + std::string(name) + "'");
      auto found = makers.find(name);
      if (found == makers.end()) throw RequestError("unknown hit decorator '" + std::string(name) + "'");
      const auto* params = std::get_if<api::Map>(&value->kind);
      if (!params) throw RequestError("decorator '" + std::string(name) + "' requires an object");
      ParamReader reader("decorate." + std::string(name), *params);
      auto decorator = found->second(ctx, reader);
      reader.rejectUnknown();
      if (!decorator || decorator->columnName().empty() || !columns.insert(decorator->columnName()).second)
        throw std::logic_error("decorators must produce unique nonempty columns");
      if (decorator->columnName() == "_pinned_") {
        throw RequestError("Decorator column '_pinned_' conflicts with a reserved output name");
      }
      result.push_back({found->first, std::move(decorator), {}});
    }
    return result;
  }
};
} // namespace luxir
