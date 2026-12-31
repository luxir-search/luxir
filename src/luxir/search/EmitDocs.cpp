// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "EmitDocs.h"
#include "luxir/analysis/PositionCheckpoints.h"
#include <set>

namespace luxir {
namespace {

constexpr int32_t RETRIEVAL_BATCH_ROWS = 256;

api::DocList mappedDocuments(SearchResponse& response, MappedReturnFields& selection,
                             std::span<const segdoc> docs, uint64_t flags, RequestMemResource& mr) {
  api::DocList result;
  result.row_count = (int32_t)docs.size();
  DocBatchScratch scratch;
  loadDocuments(response, selection.target, docs, selection.fields, result, mr,
      {flags, {}, api::DocFormat::ROWS, selection.fields.size() + 1, 0, false, &mr},
      [](int64_t) { return 0.0f; }, scratch);
  if (result.docs.empty()) build::allocArray(result.docs, docs.size(), mr);
  return result;
}

void mergeFields(std::vector<ReturnField>& fields, std::span<const ReturnField> additions) {
  for (const auto& field : additions) {
    auto found = std::ranges::find(fields, field.outputKey, &ReturnField::outputKey);
    if (found == fields.end()) fields.push_back(field);
    else if (field.kind == ReturnField::Kind::MAPPED && found->kind == field.kind) {
      mergeFields(found->source.mapped->fields, field.source.mapped->fields);
    }
  }
}

[[noreturn]] void selectorError(std::string_view selector, std::string_view message) {
  throw RequestError("Returned-field selector '" + std::string(selector) + "': " + std::string(message));
}

} // namespace

void HitDecoratorPlan::bind(IndexReader& reader, std::span<const HitDecorator::QuerySource> sources) {
  decorator->bind(sources);
  auto names = decorator->storedInputs();
  if (names.empty()) return;
  FieldResolver resolver(*reader.schema(), nullptr, reader.path());
  inputs.reserve(names.size());
  for (auto input : names) {
    try {
      if (input.starts_with('/') || input.starts_with("..") || input.find_first_of("*?") != std::string_view::npos) {
        throw RequestError("expected a single field in the list's row space");
      }
      const bool binary = PositionCheckpoints::isEntry(input);
      const auto& field = resolver.resolveLocal(binary ? PositionCheckpoints::fieldOf(input) : input, OpClass::RETRIEVE);
      auto* type = binary ? reader.schema()->physical(field.logicalName) : field.fieldType;
      if (!type->hasStoredPhraseSource() || flattenedType(type) || type->isPluginOutput()) {
        throw RequestError("expected a stored TEXT, STRING or ID field");
      }
      auto resource = std::string_view(type->storedResource_);
      auto infos = !binary && type->type() != FieldType::TEXT
          ? reader.field(field.physicalName) : IndexReader::FieldSegments();
      infos.requireRetrievable(*type);
      auto storedName = binary ? PositionCheckpoints::storedName(field.physicalName) : field.physicalName;
      static StoredFieldType checkpointType("checkpoints");
      if (binary) type = &checkpointType;
      inputs.push_back({std::move(storedName), resource, type, infos, reader.field(resource)});
    } catch (const RequestError& error) {
      throw RequestError(std::format("Decorator '{}' stored input '{}': {}", name, input, error.what()),
                         "invalid_field");
    }
  }
}

void decorateStored(SearchRequest& req, const DocLoadFanout& fanout,
                    std::span<const segdoc> docs, SegmentRuns runs,
                    std::span<const StoredDecoration> decorations, std::pmr::memory_resource& mr) {
  auto inputBytes = [](const StoredDecoration& decoration, RowIndex row) {
    uint64_t bytes = 0;
    for (const auto& input : decoration.inputs) {
      for (auto value : input.values(row)) bytes += value.size();
    }
    return bytes;
  };
  uint64_t totalBytes = 0;
  for (const auto& decoration : decorations) {
    for (RowIndex row = 0; row < docs.size(); ++row) totalBytes += inputBytes(decoration, row);
  }
  uint64_t targetBytes = std::max<uint64_t>(64 * 1024, totalBytes / 128);
  struct Job {
    const StoredDecoration& decoration;
    std::span<const RowIndex> rows;
    uint64_t bytes;
  };
  std::vector<Job> jobs;
  for (const auto& decoration : decorations) {
    for (auto run : runs) {
      size_t first = 0;
      uint64_t bytes = 0;
      for (size_t i = 0; i < run.size(); ++i) {
        uint64_t rowBytes = inputBytes(decoration, run[i]);
        if (i > first && bytes + rowBytes > targetBytes) {
          jobs.push_back({decoration, run.subspan(first, i - first), bytes});
          first = i;
          bytes = 0;
        }
        bytes += rowBytes;
      }
      jobs.push_back({decoration, run.subspan(first), bytes});
    }
  }

  std::optional<FanoutScope> scope;
  auto* tasks = fanout.policy ? &scope.emplace(fanout.arena, *fanout.policy, true) : nullptr;
  try {
    auto published = task_group_fanout(tasks, jobs.size(), FanoutKind::EXHAUSTIVE,
        [&](size_t i) { return FanoutSize{std::max<uint64_t>(1, jobs[i].bytes)}; },
        [&](size_t i) {
      return [&, i] {
        req.control.check();
        const auto& job = jobs[i];
        const auto& decoration = job.decoration;
        auto stored = [&](size_t input, uint32_t row) { return decoration.inputs[input].values(row); };
        decoration.plan.decorator->decorate(docs, job.rows, stored, decoration.output, mr);
      };
    });
    if (tasks) {
      Signal::emit("emitDocsDecoratorsWait", &req, tasks, &published);
      tasks->join();
    }
  } catch (const RequestInterrupted& stop) {
    req.control.taskFailed(stop);
    throw;
  } catch (...) {
    req.control.taskFailed(std::current_exception());
    throw;
  }
}

void loadMappedFields(SearchResponse& response, const ReturnField& field,
                      std::span<const segdoc> docs, std::span<RowIndex> rows,
                      api::DocList& output, uint64_t flags, RequestMemResource& mr) {
  auto& selection = *field.source.mapped;
  int32_t leaf = docs[rows.front()].segment();
  auto* shape = selection.target.segments()[leaf].segmentCore().ownership(selection.target.path());
  if (!shape) return;
  auto& column = std::get<api::ColVal>(build::columnSlot(output.columns, 0, field.outputKey, mr).kind);
  auto* target = const_cast<api::Val*>(column.v.data());
  RequestMemResource scratch(response.req.memoryTracker, "mapped returned rows", "returned fields");
  std::pmr::vector<segdoc> mapped(&scratch);
  std::pmr::vector<api::Val*> destinations(&scratch);
  mapped.reserve(RETRIEVAL_BATCH_ROWS);
  destinations.reserve(RETRIEVAL_BATCH_ROWS);
  auto flush = [&] {
    if (mapped.empty()) return;
    auto loaded = mappedDocuments(response, selection, mapped, flags, mr);
    for (size_t i = 0; i < mapped.size(); i++) destinations[i]->kind = loaded.docs[i];
    mapped.clear();
    destinations.clear();
  };
  for (auto row : rows) {
    auto [first, end] = shape->range(docs[row].docId());
    if (first == end) continue;
    auto& array = target[row].kind.emplace<api::ArrVal>();
    auto* values = build::allocArray(array.v, (size_t)(end - first), mr);
    for (int32_t child = first; child < end; child++) {
      mapped.emplace_back(leaf, child);
      destinations.push_back(&values[child - first]);
      if (mapped.size() == RETRIEVAL_BATCH_ROWS) flush();
    }
  }
  flush();
}

bool appendMappedSelector(SearchRequest& req, IndexReader& reader, std::string_view selector,
                          std::vector<ReturnField>& picked, bool discover) {
  ArenaResource mr(&req.arena);
  std::string_view name = selector, path = reader.path();
  if (name.starts_with('/') || name.starts_with("..")) {
    std::string_view prefix;
    if (name.starts_with('/')) { path = {}; name.remove_prefix(1); }
    else {
      while (name.starts_with("../")) {
        if (path.empty()) selectorError(selector, "cannot ascend above the root view");
        path = spaceParentPath(path);
        name.remove_prefix(3);
      }
    }
    prefix = selector.substr(0, selector.size() - name.size());
    if (prefix.empty() || name.empty() || name.find('/') != std::string_view::npos) {
      selectorError(selector, "expected '../name', '../../name', or '/name' (or '*' in place of name)");
    }
    if (name.find('.') != std::string_view::npos) selectorError(selector, "up then down is not supported; select the ancestor's own fields");
    if (name == "_score_") selectorError(selector, "an ancestor has no score in this result");
    if (name == "_sort_") selectorError(selector, "an ancestor has no sort values in this result");
    if (matchKeyNamed(name)) selectorError(selector, "it is about the documents of the list");
    auto& target = *req.pinView(path);
    std::vector<ReturnField> inner;
    std::string_view selectors[]{name};
    appendReturnFields(req, target, selectors, inner, {}, discover);
    AncestorRows* mapping = nullptr;
    for (const auto& field : picked) {
      if (field.rows && &field.rows->reader == &target) mapping = field.rows;
    }
    for (auto field : inner) {
      if (field.kind == ReturnField::Kind::MAPPED) selectorError(selector, "up then down is not supported; select the ancestor's own fields");
      field.outputKey = build::arenaStr(mr, std::string(prefix) + std::string(field.outputKey));
      if (std::ranges::find(picked, field.outputKey, &ReturnField::outputKey) != picked.end()) continue;
      if (&reader == &target) { picked.push_back(field); continue; }
      if (!mapping) mapping = arenaCreate<AncestorRows>(req.arena, reader, target);
      field.rows = mapping;
      picked.push_back(field);
    }
    return true;
  }
  auto dot = name.find('.');
  auto first = name.substr(0, dot);
  // A representation selector can only occur on the final field component.
  if (dot != std::string_view::npos && first.find("__") != std::string_view::npos) return false;
  MappedReturnFields* mapping = nullptr;
  for (const auto& field : picked) {
    if (field.outputKey == first && field.kind == ReturnField::Kind::MAPPED) mapping = field.source.mapped;
  }
  IndexReader* destination = mapping ? &mapping->target : nullptr;
  if (!destination) {
    FieldResolver resolver(*req.schema, req.resolvedFields, reader.path());
    const auto& nested = resolver.resolvePath(first);
    destination = req.pinView(nested.physicalName).get();
  }
  auto& child = *destination;
  if (!mapping) {
    mapping = arenaCreate<MappedReturnFields>(req.arena, child);
    ReturnField outer{build::arenaStr(mr, first), {}, nullptr, ReturnField::Kind::MAPPED, false};
    outer.source.mapped = mapping;
    picked.push_back(outer);
  }
  if (dot != std::string_view::npos) {
    auto inner = name.substr(dot + 1);
    if (inner == "_score_") selectorError(selector, "a child row has no score in this result");
    if (inner == "_sort_") selectorError(selector, "a child row has no sort values in this result");
    if (matchKeyNamed(inner)) selectorError(selector, "it is about the documents of the list");
    std::string_view selectors[]{inner};
    std::vector<ReturnField> additions;
    appendReturnFields(req, child, selectors, additions, {}, discover);
    mergeFields(mapping->fields, additions);
  } else if (discover) {
    std::string_view own[]{"*"};
    std::vector<ReturnField> additions;
    appendReturnFields(req, child, own, additions);
    mergeFields(mapping->fields, additions);
    std::set<std::string_view> paths;
    for (const auto& leaf : child.segments()) {
      for (const auto& space : leaf.segmentCore().spaces()) {
        if (spaceParentPath(space.path) == child.path()) paths.emplace(space.path);
      }
    }
    for (auto path : paths) {
      std::string_view local[]{path.substr(child.path().size() + 1)};
      additions.clear();
      appendReturnFields(req, child, local, additions);
      mergeFields(mapping->fields, additions);
    }
  }
  return true;
}

} // namespace luxir
