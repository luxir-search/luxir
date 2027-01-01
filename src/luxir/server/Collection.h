// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "luxir/util/ApiError.h"
#include "luxir/store/Directory.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/store/CollectionId.h"

namespace luxir {

class Collection;
class Collections;
class SearchEngine;

// Resolving a request's collection target failed.  The concrete subclasses fix
// the classification; the base is thrown directly only for internal invariants
// and requires an explicit kind.
class CollectionResolutionError : public ApiError {
public:
  using ApiError::ApiError;
};

// The name cannot denote a collection on any route (INVALID_REQUEST).
class InvalidCollectionNameError : public CollectionResolutionError {
public:
  explicit InvalidCollectionNameError(const std::string& message)
    : CollectionResolutionError(ErrorKind::INVALID_REQUEST, "invalid_collection_name", message) {}
};

class CollectionNotFoundError : public CollectionResolutionError {
public:
  explicit CollectionNotFoundError(const std::string& message)
    : CollectionResolutionError(ErrorKind::NOT_FOUND, "collection_not_found", message) {}
};

// The collection exists but cannot serve: being deleted, a delete failed
// partway, or it failed to load at startup (UNAVAILABLE).
class CollectionUnavailableError : public CollectionResolutionError {
public:
  explicit CollectionUnavailableError(const std::string& message)
    : CollectionResolutionError(ErrorKind::UNAVAILABLE, "collection_unavailable", message) {}
};

class CollectionServedByError : public CollectionUnavailableError {
public:
  explicit CollectionServedByError(std::string_view node)
    : CollectionUnavailableError("served by " + std::string(node.empty() ? "(unassigned)" : node)) {}
};

class NodeSupersededError : public CollectionUnavailableError {
public:
  explicit NodeSupersededError(std::string_view node)
    : CollectionUnavailableError("process for node '" + std::string(node) + "' was superseded") {}
};

class CollectionExistsError : public ApiError {
public:
  explicit CollectionExistsError(const std::string& message)
    : ApiError(ErrorKind::ALREADY_EXISTS, "collection_exists", message) {}
};

class Shard {
  Collection& collection; // hard reference to the collection that owns this shard
  std::shared_ptr<Directory> dir;  // does this need to be shared_ptr?  Perhaps not if we have a shared ptr to a parent object (Shard or Collection?)
  std::unique_ptr<CommitSnapshotRegistry> snapshots;
  std::shared_ptr<IndexWriter> iw; // absent on read-only collections
  // Set by Collections::demote: the writer is closed, the collection serves reads only.
  std::atomic<bool> readOnly{false};

public:
  explicit Shard(Collection& collection) : collection(collection) {
    unused(this->collection);
    // dir = std::make_shared<RAMDir>();
    // iw = std::make_shared<IndexWriter>(*dir);
  }
  // TODO: we don't want to be in the position of having more than ine IW pointing at the index/dir... this suggests that instead of
  // having the ability for it to come and go, it should be a singleton (which could still be created on demand) that
  // can dump most of it's state for low memory usage?  Then this method would not return a shared_ptr, but a simple reference.
  std::shared_ptr<IndexWriter> getIndexWriter() {
    return iw;
  }

  ~Shard() {
    if (iw) iw->close();
    if (snapshots) snapshots->close();
  }
  ReaderManager& getReaderManager() const { return snapshots->readers; }
  CommitSnapshotRegistry& getSnapshots() const { return *snapshots; }
  std::shared_ptr<IndexWriter> requireIndexWriter() {
    if (!iw || readOnly.load(std::memory_order_acquire)) throw ReadOnlyError("collection has no index writer");
    return iw;
  }
  // A demoted writer (Collections::demote): its writer is committed and
  // closed, searches go on, updates are refused as read-only.
  bool isReadOnly() const { return !iw || readOnly.load(std::memory_order_acquire); }

  std::shared_ptr<Directory> getDirectory() {
    return dir;
  }

  // TODO: if a shard isn't currently "loaded", should it be removed from the map, or just it's size cut down?

  friend class Collection;
  friend class Collections;
};

class Schema;

namespace api { struct SchemaDef; }
namespace api::SchemaRequest_ { enum class Mode; }

// A single logical collection of docs which may
// consist of multiple shards.
class Collection {
  CollectionId id;
  mutable std::mutex idMutex;
  std::shared_ptr<Shard> shard;
  std::vector<std::shared_ptr<Shard>> shards;
  // Set once, by placeholder() or fail(): resolution then rejects the
  // collection with `failure`.
  std::atomic<bool> failed{false};
  mutable std::mutex failureMutex;
  std::string failure;
  // Shared with the writer, whose work can outlive this object.
  std::shared_ptr<CollectionMetrics> metrics = std::make_shared<CollectionMetrics>();
public:
  CollectionId getId() const { std::lock_guard lock(idMutex); return id; }
  void setId(CollectionId next) { std::lock_guard lock(idMutex); id = std::move(next); }
  CollectionMetrics& getMetrics() const { return *metrics; }
  const std::shared_ptr<CollectionMetrics>& sharedMetrics() const { return metrics; }
  std::string getUnavailableReason() const;
  // The one way a collection becomes unavailable while registered: a
  // placeholder's reason, or a failure found while serving (a scrub mismatch).
  // A placeholder can update its reason after a failed open. On a writer the
  // first reason sticks and the IndexWriter fails too, so nothing
  // more is read from or published over its files. `superseded`: the writer
  // failed because another took over (IndexWriter::wasSuperseded).
  void fail(const std::string& reason, bool superseded = false);
  bool isFailed() const { return failed.load(std::memory_order_acquire); }
  // An unavailable entry: a failed load, delete or create, or a deletion in
  // progress. Resolution rejects it with `reason`.
  static std::shared_ptr<Collection> placeholder(CollectionId id, std::string reason);

  std::shared_ptr<Shard> getShard() const {
    return shard;
  }

  ReaderManager& getReaderManager() const { return shard->getReaderManager(); }

  // Returns the latest published schema for administration and stats.
  std::shared_ptr<Schema> getSchema() {
    return getReaderManager().getSchema();
  }

  // The schema mutation transaction: applies `def` to the current schema
  // (SET) or replaces it (REPLACE_ALL), persists, swaps, and returns the
  // published snapshot. Concurrent calls serialize per collection. The engine
  // checks the stored search settings; LuxirNode::updateSchema passes it.
  std::shared_ptr<const CommitSnapshot> updateSchema(const api::SchemaDef& def, api::SchemaRequest_::Mode mode,
                                                     std::optional<uint64_t> expectedGeneration = {},
                                                     SearchEngine* engine = nullptr);

  // Publishes a copy of this schema over the last committed physical snapshot.
  void setSchema(std::shared_ptr<Schema> newSchema);


  friend class Collections;
};

}
