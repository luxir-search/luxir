// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <stop_token>
#include <memory_resource>
#include <algorithm>
#include <limits>
#include <optional>
#include <string>

#include "luxir/index/UpdateMessage.h"
#include "CommitWaits.h"
#include "UpdateAdmission.h"
#include "luxir/api/build.h"
#include "luxir/util/Clock.h"
#include "luxir/util/InflightRegistry.h"

namespace luxir {

class LuxirNode;

class ProtoUpdateMessage : public UpdateMessage {
public:
  using RequestProto = luxir::api::UpdateRequest;
  using ResponseProto = luxir::api::UpdateResponse;
  using ResponseStatus = luxir::api::UpdateResponse_::Status;
  using DocError = luxir::api::UpdateResponse_::DocError;

private:
  // response is created on-demand.
  std::unique_ptr<ResponseProto> ownedResponse;
  ResponseProto* response = nullptr;
  // The response is NON-OWNING; its message data (request_id, error strings, ids) and the
  // variable-count errors/ids arrays are backed by this monotonic arena. Only the thread
  // handling the message writes it (a split message's chunks buffer their outcomes and
  // merge them afterwards), so a plain monotonic resource suffices.
  std::unique_ptr<std::pmr::monotonic_buffer_resource> mr_ = std::make_unique<std::pmr::monotonic_buffer_resource>();
  luxir::api::build::SpanBuilder<DocError> errors_{*mr_};
  luxir::api::build::SpanBuilder<std::string_view> ids_{*mr_};

  void initResponse(ResponseProto* rsp) {
    rsp->request_id = luxir::api::build::arenaStr(*mr_, req->request_id);
    rsp->status = ResponseStatus::OK;  // default status
  }

public:
  // Build-side helpers: errors/ids accumulate at unknown count; finishResponse() seals them
  // into the response spans. Transient strings are copied into the response arena.
  std::pmr::memory_resource& responseArena() { return *mr_; }
  DocError& addError() { return errors_.emplace_back(); }
  void addId(std::string_view id) { ids_.push_back(luxir::api::build::arenaStr(*mr_, id)); }
  void clearIds() { ids_.clear(); }

  const RequestProto* req;  // The request object may become unavailable after the callback is called
  bool addsDocuments() const override {
    return req != nullptr && (!req->docs.empty() || std::ranges::any_of(req->patches, [](const auto& patch) {
      return !patch.delete_doc;
    }));
  }
  // The bytes each of req->docs arrived as (JSON), when the transport kept them
  // for a collection that stores its source; empty otherwise, or when the count
  // does not match. They must outlive handle().
  std::span<const std::string_view> rawDocs;
  // The collection the transport resolved and submitted to; replica waits
  // target it rather than re-resolving req->collection.
  CollectionId target;
  // The update's slot in the node's in-flight table, from admission until
  // takeCompletion() (or the message's destruction).
  InflightRegistry::Entry inflight;
  // Called with the target's writer just before submission.
  virtual void prepare(IndexWriter&) {}
  // The clock NOW-relative date values resolve against; the current time
  // unless the caller supplies one.
  const int64_t dateMathNowEpochMillis;
  // The transport's node-wide admission slot (UpdateAdmission).  It goes
  // with the message, so whichever path ends it - done(), or deleting it
  // after a failed submission - releases the slot exactly once.
  UpdateAdmission::Ticket admission;
  // The transport has already partitioned a record stream into update messages.
  bool preBatched : 1 = false;
  explicit ProtoUpdateMessage(const RequestProto* req,
                              std::optional<int64_t> forcedDateMathNowEpochMillis = std::nullopt)
    : req(req), dateMathNowEpochMillis(forcedDateMathNowEpochMillis.value_or(currentEpochMillis())) {
    fromRequest = true;
    result.context = {"update", {}, req->collection, req->request_id};
    if (req->commit.has_value()) {
      commit = COMMIT;
      const auto& params = *req->commit;
      commit_within_ms = (int64_t)std::min<uint64_t>(
          params.commit_within_ms, (uint64_t)std::numeric_limits<int64_t>::max());
      if (params.wait_for_replicas) ReplicationSource::validate(*params.wait_for_replicas);
      if (params.wait_for_replicas || params.wait_for_bucket) commit_within_ms = 0;
      waitForMerges = params.wait_for_merges;
      constexpr uint32_t maxInt32 = (uint32_t)std::numeric_limits<int32_t>::max();
      maxSegments = params.max_segments > maxInt32
                      ? std::numeric_limits<int32_t>::max()
                      : (int32_t)params.max_segments;
      respectMergeCaps = params.respect_merge_caps;
      buildAuxIndexes.reserve(params.build_aux_indexes.size());
      for (const auto& name : params.build_aux_indexes) {
        buildAuxIndexes.emplace_back(name);
      }
    } else {
      commit = NO_COMMIT;
    }
    if (!req->patches.empty()) {
      // A patch is resolved by its own message's commit, and its outcome is
      // known only then: a request with patches always commits before it responds.
      patches = req->patches;
      commit = COMMIT;
      commit_within_ms = 0;
      dateMathNowMillis = dateMathNowEpochMillis;
    }
  }

  ResponseProto* getResponse() {
    if (response == nullptr) {
      ownedResponse = std::make_unique<ResponseProto>();
      response = ownedResponse.get();
      initResponse(response);
    }
    return response;
  }

  // Folds the update version and any message-level error (commit pipeline failures,
  // unexpected exceptions caught by the update graph) into the response.  Doc-level
  // errors are already recorded during handle().  Call once processing is complete,
  // typically from done().
  ResponseProto* finishResponse() {
    auto* rsp = getResponse();
    rsp->update_version = updateVersion;
    rsp->writer_epoch = writerEpoch;
    if (resultingCommit) rsp->commit = api::build::arenaStr(*mr_, resultingCommit->token());
    if (result.errored()) {
      rsp->status = ResponseStatus::ERROR;
      rsp->error = luxir::api::build::arenaError(*mr_, result.info());
    }
    // Seal the accumulated errors/ids into the non-owning response spans.
    rsp->errors = errors_.finish();
    rsp->total_errors = (int64_t)rsp->errors.size();
    rsp->ids = ids_.finish();
    // Patch outcomes exist once the resolving commit ran; a failed request
    // reports none (its patches had no effect).
    if (!req->patches.empty() && !result.errored() && patchOutcomes.size() == req->patches.size()) {
      // Failed patches count like failed documents: the request is PARTIAL,
      // or ERROR when nothing in it took effect.
      size_t failedPatches = (size_t)std::ranges::count_if(patchOutcomes, [](const auto& outcome) {
        return outcome.status == luxir::api::PatchResult::Status::ERROR;
      });
      if (failedPatches > 0 || !rsp->errors.empty()) {
        bool anyEffect = failedPatches < patchOutcomes.size() || !req->delete_ids.empty() ||
                         rsp->errors.size() < req->docs.size();
        rsp->status = anyEffect ? ResponseStatus::PARTIAL : ResponseStatus::ERROR;
      }
      auto* results = api::build::allocArray(rsp->patch_results, patchOutcomes.size(), *mr_);
      for (size_t i = 0; i < patchOutcomes.size(); i++) {
        auto& out = results[i];
        const auto& outcome = patchOutcomes[i];
        out.id = luxir::api::build::arenaStr(*mr_, req->patches[i].id);
        out.index = (int32_t)i;
        out.status = outcome.status;
        out.version = outcome.version;
        if (!outcome.error.empty()) {
          out.error = luxir::api::build::arenaError(*mr_, ErrorInfo::of(ErrorKind::INVALID_REQUEST, outcome.error));
        }
      }
    }
    return rsp;
  }

  std::span<const DocError> docErrors() const { return errors_.finish(); }
  // The kind of a failed update (status ERROR): its own error, else its first
  // document's (an all_or_none rollback or every document rejected).
  static ErrorKind failureKind(const ResponseProto& response) {
    if (response.error) return (ErrorKind)response.error->kind;
    for (const auto& doc : response.errors) {
      if (doc.error) return (ErrorKind)doc.error->kind;
    }
    return ErrorKind::INVALID_REQUEST;
  }
  bool metricFailed() const { return response && response->status == ResponseStatus::ERROR; }

  // This owns only response data and a copied wait specification. The transport
  // releases its request and message before starting publication waits.
  struct Completion : std::enable_shared_from_this<Completion> {
    std::unique_ptr<std::pmr::monotonic_buffer_resource> arena;
    ResponseProto response;
    std::optional<CommitId> commit;
    std::optional<CommitWaits::Publication> wait;
    void await(LuxirNode& node, std::function<void(std::shared_ptr<Completion>)> delivery, std::stop_token stop = {});
  };
  std::shared_ptr<Completion> takeCompletion(LuxirNode& node);

  // Claims the update's in-flight slot. Call once target is set, before
  // submitting the message to its writer.
  void track(LuxirNode& node, InflightTransport transport);

  // For now, we will allow the handler to obtain/release an inverter.  We could also optionally pass it
  // as a param in the future if obtain/release becomes more complex.
  virtual void handle(IndexWriter& iw);
  void indexPatchedDocs(IndexWriter& iw, Inverter& inverter) override;

  // This defaults to messages allocated with new, but can be overridden to use a pool or other allocator.
  virtual void done(IndexWriter& iw) {
    unused(iw);
    delete this;
  }

  virtual ~ProtoUpdateMessage() = default;
};

} // namespace luxir
