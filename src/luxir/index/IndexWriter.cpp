// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/ReadAdvice.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/reader/SegmentCore.h"
#include "IndexWriter.h"
#include "MergeStage.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/FileIOException.h"

#include <algorithm>
#include <chrono>
#include <typeinfo>
#include <utility>

#include <boost/unordered/unordered_flat_set.hpp>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_group.h>
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/api/padded_input.h"
#include "luxir/store/OutputStream.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/InputStream.h"
#include "LiveDocsWriter.h"
#include "luxir/schema/Schema.h"

#include "luxir/index/AuxInfo.h"
#include "luxir/index/IndexSortKeys.h"
#include <memory_resource>
#include <numeric>
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/thread.h"
#include "SegmentMerger.h"
#include "SourceMerge.h"
#include "SourceWriter.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/source/SourcePatch.h"
#include <boost/unordered/unordered_flat_map.hpp>
#include "luxir/store/SourceFiles.h"
#include "VectorIndexBuilder.h"
#include "luxir/reader/TestOverlayAuxReader.h"
#include "luxir/index/SegmentOverlayRegistry.h"


namespace luxir {

namespace {

class MergeOutputDirectory final : public DelegatingDirectory {
public:
  explicit MergeOutputDirectory(Directory& inner) : DelegatingDirectory(inner) {}

  std::unique_ptr<File> createFile(std::string_view name) override { return createFile(name, {}); }
  std::unique_ptr<File> createFile(std::string_view name, FileCreateOptions options) override {
    options.mergeOutput = true;
    return delegate->createFile(name, options);
  }
};

// A segment's on-disk size, for log lines: base files, live docs and overlays.
uint64_t segmentBytes(const SegInfo& seg) {
  uint64_t bytes = seg.liveFile ? seg.liveFile->size : 0;
  for (const auto& file : seg.segmentFiles()) bytes += file.size;
  for (const auto& overlay : seg.auxOverlays) {
    for (const auto& file : overlay.files) bytes += file.size;
  }
  return bytes;
}

} // namespace

// The files a segment lists that are not under its own name prefix: held by
// reference, so a merge output may list them too (see SegInfo::sharedFiles).
static std::vector<FileDescriptor> sharedFilesOf(uint64_t segId, uint64_t creatorEpoch, const std::vector<FileDescriptor>& files) {
  std::string prefix = Postings::getIndexFileNamePrefix(segId, creatorEpoch);
  std::vector<FileDescriptor> out;
  for (const auto& file : files) {
    if (!file.name.starts_with(prefix)) out.push_back(file);
  }
  return out;
}


std::vector<FileDescriptor> SegInfo::segmentFiles() const {
  if (!patchedSourceMap && patchedSourceFiles.empty()) return baseFiles;
  std::string mapPrefix = std::string(Postings::PREFIX_FNAME) + Postings::segmentKey(segId, creatorEpoch) + "__S";
  std::vector<FileDescriptor> out;
  out.reserve(baseFiles.size() + patchedSourceFiles.size() + 1);
  for (const auto& file : baseFiles) {
    if (!patchedSourceMap || !file.name.starts_with(mapPrefix)) out.push_back(file);
  }
  if (patchedSourceMap) out.push_back(*patchedSourceMap);
  out.insert(out.end(), patchedSourceFiles.begin(), patchedSourceFiles.end());
  return out;
}

namespace {

void setException(ErrorHolder& result, const std::exception_ptr& failure) {
  if (result.errored()) return;
  try {
    std::rethrow_exception(failure);
  } catch (const std::exception& e) {
    result.setException(e);
  } catch (...) {
    std::runtime_error error("Unknown non-standard exception while writing segment");
    result.setException(error);
  }
}

std::string failureMessage(const std::exception_ptr& failure) {
  try {
    std::rethrow_exception(failure);
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "unknown non-standard exception";
  }
}

// A classified cause keeps its kind, code and text. Otherwise the client
// learns that its data commit succeeded and the merge did not publish, and the
// cause, whose text can name paths, goes to the log only.
void setForceMergeError(UpdateMessage& origin, std::string_view detail, const ApiError* cause = nullptr) {
  std::string message =
    "Data commit succeeded, but the merged layout was not durably published";
  if (cause && !cause->redact) {
    message.append(": ").append(detail);
    setException(origin.result, std::make_exception_ptr(ApiError(cause->kind, cause->code, message)));
    return;
  }
  LOG_ERROR("{}: {}", message, detail);
  message.append(" (see server log)");
  setException(origin.result,
               std::make_exception_ptr(ApiError(ErrorKind::INTERNAL, "merge_not_published", message)));
}

bool mayApplyDeletes(const SegInfo& seg, const SortedDeletes& packet) {
  if (seg.minVersion >= packet.getLargestVersion()) return false;
  auto range = seg.idRange.load();
  if (!range) return true;
  for (auto span : packet.lists()) {
    if (!span.empty() && range->overlaps((std::string_view)span.front(), (std::string_view)span.back())) return true;
  }
  return false;
}

bool mayApplyDeletes(const SegInfo& seg, const MultiDeletesData& deletes) {
  for (const auto& packet : deletes.deletes) if (mayApplyDeletes(seg, *packet)) return true;
  return false;
}

uint64_t deleteFacts(const SortedDeletes& packet) {
  uint64_t count = 0;
  for (auto span : packet.lists()) count += span.size();
  return count;
}

SortedDeletes::EntrySpan clipDeletes(SortedDeletes::EntrySpan span, const IdRange& range) {
  if (range.empty) return {};
  auto first = std::lower_bound(span.begin(), span.end(), std::string_view(range.min),
      [](const auto& entry, std::string_view id) { return (std::string_view)entry < id; });
  auto last = std::upper_bound(first, span.end(), std::string_view(range.max),
      [](std::string_view id, const auto& entry) { return id < (std::string_view)entry; });
  return span.subspan((size_t)(first - span.begin()), (size_t)(last - first));
}

} // namespace


class IndexWriter::DeletePassMessage final : public UpdateMessage {
public:
  DeletePassMessage() { applyOnly = true; }
  void handle(IndexWriter&) override {}
  void done(IndexWriter& writer) override {
    auto self = std::unique_ptr<DeletePassMessage>(this);
    writer.deletePassFinished(!result.errored());
  }
};

// Goals of the TBB flow graph for updates:
//   - make sure that a commit waits for all update messages to be processed (in the same stream at least)
//   - make sure that a commit waits for all inverters to flush before writing commit info
//   - make sure that commits are finished in order (i.e. indexinfo is written in-order)
// Implementation strategy:
//  - each update message is processed by a serial node that assigns a sequence number
//    - if the update has a commit, it is assigned a commit sequence number
//  - updates are processed in parallel
//  - a sequencer node makes sure that updates are finished in order, thus insuring that update messages
//    are done before a commit is processed.
// Processing a commit after the sequencer node (i.e. all update requests have processed):
//  - note all inverters currently in use.  They all must be flushed before commit info can be written.
//  - when a segment finishes flushing, it minimally decrements the number of segments left to flush on
//    the corresponding commit.
//    - this could be implemented via sending a message to a node, or a quick synchronized block.
//  - when there are no more segments left to flush, send a message to a commit sequencer node
//    to ensure commits are finished in order.
//  - Merges:
//    - assuming segment merges can be kicked off asynchronously, we need to make sure that this
//      doesn't mess up commits. Strategy?
//      - Answer: to finish a commit, we just grab the latest list of flushed/completed segments... it doesn't matter
//        if some merges have completed or some merges are ongoing.  That does mean we need the segments list
//        to be kept up-to-date in realtime.  We need this anyway when opening new readers.
// See TBBTest.cpp for a test of the TBB parts of this strategy.
//
// Failures:
//  - TODO: if something fails, we need to still flow it through the graph so the sequencers are updated.
//
// Deletes strategy:
//  - Each inverter has its own delete queue.
//  - A flush publishes its segment and immutable delete batch together.
//  - A commit snapshots both, applies the deletes, and retires batches only
//    when every request through their largest version has finished and flushed.
//    - applying deletes to segments doesn't work well with concurrent segment merges.
//      See see finishCommitBody() for how we handle this.
//
// Why applying a delete once is not enough (versions assigned at intake):
//  1. Index seed@1, then receive commit C@2, overwrite x@3, and overwrite x@4.
//  2. C pauses before selecting inverters; x@3 stalls before obtaining one.
//     x@4 runs first and reuses the seed's inverter.
//  3. C resumes and flushes that inverter because its minVersion is 1. This
//     publishes x@4 and applies its delete (ID x with version < 4), but x@3
//     has not been indexed yet, so the delete cannot reach it.
//  4. x@3 resumes into another inverter and is flushed by a later commit.
//     If C discarded x@4's delete, both docs survive: x@3's own delete only
//     removes versions < 3 and correctly leaves x@4 alone.
// Keep x@4's delete through C@2. A successful normal commit with cutoff >= 4
// flushes the older work and applies the retained delete before retiring it.
// Covered by IndexWriterTest.overwriteSurvivesCommitAheadOfOlderUpdate.

IndexWriter::IndexWriter(CommitSnapshotRegistry& snapshots, std::shared_ptr<Schema> schema,
                         IndexRamBudget* sharedIndexRamBudget, int mergeFactor, std::string initialIncarnation,
                         oneapi::tbb::task_arena* arena, std::optional<WriterOpen> opened,
                         std::shared_ptr<MergeStagePool> stagePool)
  : dir(snapshots.dir), uploadAge(dir.uploadMaxAge()),
    mergeStagePool(std::move(stagePool)),
    mergeStageStop(mergeStagePool && mergeStagePool->limit ? std::stop_source() : std::stop_source(std::nostopstate)),
    privateIndexRamBudget(sharedIndexRamBudget == nullptr ? std::make_unique<IndexRamBudget>() : nullptr),
    indexRamBudget(sharedIndexRamBudget == nullptr ? privateIndexRamBudget.get() : sharedIndexRamBudget),
    snapshots(snapshots) {
  ReadFrameBinding binding(ReadFrame::independent());
  this->mergeFactor = std::max(2, mergeFactor);
  bool openedHere = !opened;
  if (!opened) opened.emplace(dir, IncarnationState::claim(dir));
  writerState = std::move(opened->state);
  writerEpoch = writerState.value.epoch;
  idGenerator.reset(writerEpoch, 0);
  auto& manifest = opened->manifest;
  if (manifest.bytes && manifest.generation != manifest.highestGeneration) {
    throw std::runtime_error("snapshot fallback requires recovery into a new incarnation");
  }
  nextManifestGen = manifest.highestGeneration;
  manifestNames = std::move(manifest.names);
  if (!manifest.bytes) {
    incarnation = initialIncarnation.empty() ? CommitId::newIncarnation() : std::move(initialIncarnation);
    lastSegId = 0;
  } else {
    std::pmr::monotonic_buffer_resource iiArena;
    auto indexInfo = Manifest::decode(manifest.bytes, iiArena);
    if (!indexInfo.schema || indexInfo.incarnation.empty()) throw std::runtime_error("Incomplete commit manifest");
    if (schema) throw std::invalid_argument("Initial schema supplied when reopening an index");
    incarnation = indexInfo.incarnation;
    lastSegId = indexInfo.last_seg_id;
    nextSourceSeq = indexInfo.next_source_seq;
    lastCommitTime = indexInfo.commit_time;
    indexGen = indexInfo.index_gen;
    coreGen = indexInfo.core_gen;
    schemaGen_ = indexInfo.schema->version.generation();
    nextSchemaVersion = indexInfo.schema->version.local;
    // Versions acknowledged by earlier opens and lost with them are not in
    // this manifest. Each open since it starts one gap further, so within an
    // incarnation no version is handed out twice and a version a client holds
    // (Patch.if_version) names one document state.
    openingVersion = indexInfo.update_version + writerState.value.opens * VERSION_CLAIM_GAP;
    updateNumber.store(openingVersion, std::memory_order_relaxed);
    idGenerator.reset(writerEpoch, indexInfo.id_clock_ms);
    completedUpdateVersion = indexInfo.update_version;
    durableUpdateVersion = indexInfo.update_version;
    durableThroughVersion = indexInfo.update_version;
    segInfos.reserve(indexInfo.segments.size());
    lastCommittedSegIds.reserve(indexInfo.segments.size());

    // TODO: maybe maintain segment order by recording ord in segments file.
    for (const auto& segment : indexInfo.segments) {
      auto segId = segment.seg_id;
      lastSegId = std::max(lastSegId.load(std::memory_order::relaxed), segId);
      int32_t nDocs = segment.max_doc;
      // having ndocs in the list of segments is redundant with info in the segment itself and may be removed later.
      // for now it makes it easy to populate nDocs for merge decisions.
      auto [iter, success] = segInfos.emplace(segId, std::make_unique<SegInfo>(segId, segment.creator_epoch, nDocs));
      assert(success); // should be no repeated segments
      auto& seg = *iter->second;
      seg.liveGen = seg.publishedLiveGen = seg.initialLiveGen = segment.live_gen;
      seg.initialLiveEpoch = segment.live_epoch;
      seg.sourceGen = segment.source_gen;
      seg.sourceVersions = segment.source_versions;
      seg.minVersion = segment.min_version;
      seg.maxVersion = segment.max_version;
      seg.liveDocs = segment.live_docs;
      seg.mergeRows = segment.merge_rows.value_or(segment.max_doc);
      seg.schema = SchemaBinding(segment.schema);
      seg.sort = indexSortFromManifest(segment.index_sort);
      seg.liveFile = SegmentLive::splitFiles(segment, seg.baseFiles);
      seg.catalog = catalogRangeFromManifest(segment.catalog);
      seg.sharedFiles = sharedFilesOf(seg.segId, seg.creatorEpoch, seg.baseFiles);
      seg.firstCommitTime = segment.commit_time;  // firstCommitTime is stored in the segment meta.
      seg.lastCommitTime = indexInfo.commit_time; // not stored in the segment meta, so use index meta.
      seg.nextOverlayGen = segment.next_overlay_gen;
      seg.auxOverlays.reserve(segment.overlays.size());
      for (const auto& overlay : segment.overlays) {
        seg.auxOverlays.push_back(fromWire(overlay));
        currentSegmentOverlays_.push_back({segId, fromWire(overlay)});
      }
      lastCommittedSegIds.push_back(segId);
    }
    // Sort to ensure consistent ordering for comparison (currently not needed since we sort when doing commit)
    // std::sort(lastCommittedSegIds.begin(), lastCommittedSegIds.end());

    // Pull aux indexes forward so the next commit can carry them and so we
    // know which files the previous commit referenced (for orphan cleanup).
    currentAuxIndexes_.reserve(indexInfo.aux_indexes.size());
    for (const auto& aux : indexInfo.aux_indexes) {
      currentAuxIndexes_.push_back(fromWire(aux));
    }
    lastSnapshot.store(snapshots.resolve(manifest.bytes));
    snapshots.publish(lastSnapshot.load());
  }
  if (!manifest.bytes) {
    api::IndexInfo initial;
    std::pmr::monotonic_buffer_resource arena;
    publish(initial, arena, schema ? schema : Schema::createDefaultSchema());
  }
  // Listing an object store takes a request per thousand objects, one after
  // another, and retired files can outnumber live ones by far. A healthy open
  // needs none of it, so the writer accepts updates first and sweeps then.
  bool sweepLater = manifest.bytes && manifest.avoidListing(dir);
  auto openedSnapshot = sweepLater ? snapshots.snapshot() : nullptr;
  if (!sweepLater) snapshots.sweepOrphans(manifest, writerEpoch);
  storedDictionaries.setSchema(StoredDictionaryRegistry::prepareSchema(*getSchema()));
  // Only manifest-live segments can seed a resource. Own the winning bytes;
  // later retirement of its segment must not affect inverter/merge writers.
  for (const auto& [name, type] : getSchema()->fieldTypeMap) {
    auto* stored = dynamic_cast<const StoredFieldType*>(type.get());
    if (!stored || !stored->format_.dictionaryBytes) continue;
    auto token = storedDictionaries.token(name, stored->format_);
    if (!token) continue;
    // The winner is chosen from catalog records alone; only its dictionary
    // is read, so a writer over remote segments fetches one per field.
    std::shared_ptr<SegmentCore> bestCore;
    field_parts::Slice bestDictionary;
    int64_t bestBytes = -1;
    uint64_t bestSegId = 0;
    // A dictionary only saves training a new one: a segment that cannot be read
    // for it is skipped, not a reason to fail the open.
    auto warn = [&](uint64_t id, const std::exception& e) {
      LOG_WARN("segment {} could not be read for the dictionary of field {}: {}", id, name, e.what());
    };
    for (const auto& [id, seg] : segInfos) {
      try {
        Signal::emit("seedStoredDictionary", seg.get());
        auto readerCore = getSegmentCore(*seg);
        for (const auto& space : readerCore->spaces()) {
          auto* reader = readerCore->spaceReader(space.path);
          const auto* field = reader->fieldInfo(name);
          const auto* part = field ? field->stored() : nullptr;
          if (!part || !part->dictionaryBytes) continue;
          auto bytes = part->chunksBytes;
          if (bytes > bestBytes || (bytes == bestBytes && id < bestSegId)) {
            bestBytes = bytes;
            bestSegId = id;
            bestCore = readerCore;
            bestDictionary = part->dictionary();
          }
        }
      } catch (const std::exception& e) { warn(id, e); }
    }
    if (!bestCore) continue;
    try {
      OperationReadScope reads;
      auto dictionary = reads.scope.pin(bestCore->part(bestDictionary, PartKind::STORED).whole());
      if (dictionary.empty()) continue;
      storedDictionaries.publish(name, *token,
          std::make_shared<const StoredDictionary>(std::string(dictionary.data(), dictionary.size())));
    } catch (const std::exception& e) { warn(bestSegId, e); }
  }
  if (getSchema()->source.enabled) {
    sourceSeedToken = storedDictionaries.token(Postings::SOURCE_RESOURCE, getSchema()->source.dictionaryFormat());
  }
  {
    std::lock_guard lock(indexMutex);
    seedActiveVectorOverlayNamesFromManifestLocked();
  }

  if (arena) arena->execute([this] { updateGraph.emplace(updateContext); });
  else updateGraph.emplace(updateContext);

  // Create the updateGraph.  Start with a serial node that assigns an order to each update command
  // This could be done in a quick synchronized block instead... and could then be safely inspected by the client
  // if necessary before submitting to the actual processing graph.
  startUpdateNode = std::make_unique<UpdateMessageMultiFunc>(*updateGraph, 1,
    [this](UpdateMessage* msg,
    UpdateMessageMultiFunc::output_ports_type& op) {
      ReadFrameBinding binding(ReadFrame::independent());
      try {
        this->startUpdateBody(*msg);
      } catch (const std::exception& e) {
        // A closed writer, or a request refused at admission.  The message took no
        // sequence number, so it must complete here rather than flow on to the
        // sequencer nodes.
        msg->result.setException(e);
        msg->done(*this);
        return;
      }
      std::get<0>(op).try_put(msg);
    });

  // next, the node to actually process the update, indexing documents, etc.
  processUpdateNode = std::make_unique<UpdateMessageFunc>(*updateGraph, tbb::flow::unlimited,
    [this](UpdateMessage* msg) -> HandledUpdate {
      ReadFrameBinding binding(ReadFrame::independent());
      TimedMutex::Site site("update");
      // exceptions handled in processUpdateBody()
      return this->processUpdateBody(*msg);
    });

  // then make sure that the updates are finished in order so all updates are done before a commit is processed.
  updateSequencerNode = std::make_unique<tbb::flow::sequencer_node<HandledUpdate>>(*updateGraph,
    [](const HandledUpdate& handled) -> size_t {
      INDEX_DEBUG("updateSequencerNode: updateVersion={} updateOrdinal={}", handled.version, handled.ordinal);
      return handled.ordinal;
    });

  // updates flow into the updateFinishNode in order which is single threaded and ensures that updates are finished in order.
  updateFinishNode = std::make_unique<UpdateFinishFunc>(*updateGraph, 1,
    [this](const HandledUpdate& handled,
    UpdateFinishFunc::output_ports_type& op) {
      ReadFrameBinding binding(ReadFrame::independent());
      TimedMutex::Site site("update_finish");
      unused(op);
      // exceptions handled in finishUpdateBody()
      this->finishUpdateBody(handled);
      // std::get<0>(op).try_put(msg);
    });

  // connect the update nodes
  tbb::flow::make_edge(tbb::flow::output_port<0>(*startUpdateNode), *processUpdateNode);
  tbb::flow::make_edge(*processUpdateNode, *updateSequencerNode);
  tbb::flow::make_edge(*updateSequencerNode, *updateFinishNode);

  // now the commit nodes.  Flushes and merges run at a higher graph priority
  // than update batches: a prioritized graph task is submitted as a critical
  // task in the graph's arena, so workers take it ahead of any queued batch.
  // A flush frees inverter RAM while every queued batch adds to it, so under a
  // firehose (hundreds of batches in flight) a flush that waited its turn
  // behind them would let the budget overshoot by the whole queue; a merge
  // that waited would let segments pile up for the commit to pay for.
  segmentFlushNode = std::make_unique<InverterMultiFunc>(*updateGraph, tbb::flow::unlimited,
    [this](Inverter* inverter,
    InverterMultiFunc::output_ports_type& op) {
      ReadFrameBinding binding(ReadFrame::independent());
      TimedMutex::Site site("flush");
      unused(op);
      // TODO: handle exceptions
      this->segmentFlushBody(*inverter);
    }, FLUSH_PRIORITY);

  // Budget and merge/delete timer callbacks only signal this graph.
  wakeNode = std::make_unique<WakeNode>(*updateGraph, 1,
    [this](WriterWake reason, WakeNode::output_ports_type&) {
      if (reason == WriterWake::PRESSURE) {
        pressureCheckBody();
      } else if (reason == WriterWake::DELETE_RETRY) {
        Signal::emit("deleteRetryWake", this);
        const std::lock_guard lock(indexMutex);
        if (takeDueDeleteRetry(deletePassRetryDue, DeadlineScheduler::Clock::now())) requestDeletePassLocked();
        else if (deletePassRetryDue) DeadlineScheduler::global().arm(deletePassRetrySlot, *deletePassRetryDue);
      } else {
        Signal::emit("sortWake", this);
        const std::lock_guard lock(indexMutex);
        _requestMergeCheckLocked();
      }
    }, FLUSH_PRIORITY);

  // Retries batches held by submitUpdate once budget capacity is released.
  // Capacity callbacks only queue this node; its body takes admissionMutex.
  admissionNode = std::make_unique<ContinueMultiFunc>(*updateGraph, 1,
    [this](tbb::flow::continue_msg,
           ContinueMultiFunc::output_ports_type& op) {
      unused(op);
      this->admitHeldUpdates();
    }, FLUSH_PRIORITY);

  segmentReleaseNode = std::make_unique<ContinueMultiFunc>(*updateGraph, 1,
    [this](tbb::flow::continue_msg,
           ContinueMultiFunc::output_ports_type& op) {
      unused(op);
      std::vector<std::unique_ptr<SegInfo>> released;
      {
        const std::lock_guard lock(retiredMutex);
        released.swap(retiredSegments);
      }
    });

  commitSequencerNode = std::make_unique<tbb::flow::sequencer_node<UpdateMessage*>>(*updateGraph,
    [](UpdateMessage* msg) -> size_t {
      INDEX_DEBUG("commitSequencerNode: msg={} commitNum={}", (void*)&msg, msg->commitNum);
      return msg->commitNum;
    });

  // must be single-threaded
  commitFinishNode = std::make_unique<UpdateMessageMultiFunc>(*updateGraph, 1,
    [this](UpdateMessage* msg,
    UpdateMessageMultiFunc::output_ports_type& op) {
      ReadFrameBinding binding(ReadFrame::independent());
      unused(op);
      bool dispatchCompletion = true;
      // Delete passes and merge layout publications share this serial node
      // with commits, not their metrics: COMMIT counts whole commits.
      auto stage = msg->applyOnly ? MetricStage::DELETE_PASS
          : msg->publishOnly ? MetricStage::MERGE_PUBLISH : MetricStage::COMMIT;
      TimedMutex::Site site(msg->applyOnly ? "delete_pass" : msg->publishOnly ? "merge_publish" : "commit");
      MetricScope metric(*metrics, metricActivity(stage));
      // Read before the body: a max_segments commit hands msg to the force
      // merge, which may complete and free it concurrently.
      bool forceIntent = !msg->applyOnly && !msg->publishOnly && msg->maxSegments > 0;
      try {
        if (msg->applyOnly) this->deletePassBody();
        else if (auto* layout = dynamic_cast<MergeCommitMessage*>(msg); layout && layout->origMessage->publishesIdleLayout)
          publishIdleReplacements(*msg);
        else dispatchCompletion = this->finishCommitBody(*msg);
      }
      catch (std::exception& e) {
        LOG_ERROR("finishCommitBody Exception Caught: exception={}",
          e.what());
        msg->result.setException(e);
      }
      catch (...) {
        // Escaping the node would cancel the graph and strand this commit.
        std::runtime_error error("Unknown non-standard exception while committing");
        LOG_ERROR("finishCommitBody Exception Caught: exception={}", error.what());
        msg->result.setException(error);
      }
      if (!dispatchCompletion) Signal::emit("forceEnqueued", this);
      if (forceIntent && dispatchCompletion) {
        // The data commit failed before ownership reached the force queue.
        const std::lock_guard lock(indexMutex);
        forceMergeIntents--;
        _requestMergeCheckLocked();
      }

      auto outcome = dispatchCompletion && msg->result.errored() ? MetricOutcome::ERROR : MetricOutcome::OK;
      auto nanos = metric.finish(outcome);
      if (stage == MetricStage::COMMIT) collectionMetrics->commit(outcome, nanos);
      if (logs::slow(logs::settings().slowIndexMs, nanos)) {
        LOG_INFO("slow {}: collection='{}' took={:.0f}ms errored={}",
                 stage == MetricStage::DELETE_PASS ? "delete pass" : stage == MetricStage::MERGE_PUBLISH ? "merge publication" : "commit",
                 logName, logs::millis(nanos), outcome == MetricOutcome::ERROR);
      }
      if (dispatchCompletion) {
        unpinPatches(*msg);
        try {
          msg->done(*this);
        }
        catch (std::exception& e2) {
          LOG_ERROR("finishCommitBody completion threw: exception={}",
            e2.what());
        }
      }
    });

  tbb::flow::make_edge(*commitSequencerNode, *commitFinishNode);

  // must be single-threaded
  mergeSegmentsNode = std::make_unique<MergeMessageMultiFunc>(*updateGraph, 1,
    [this](MergeMessage* msg,
    MergeMessageMultiFunc::output_ports_type& op) {
      ReadFrameBinding binding(ReadFrame::independent());
      TimedMutex::Site site("merge");
      unused(op);
      INDEX_DEBUG("mergeSegmentsNode: msg={}", (void*)&msg,  msg->commitNum);
      SelectionFailures skipped;
      MergeNext next;
      do {
        next = mergeSegmentsBody(*msg, skipped);
      } while (next == MergeNext::SELECT);
      bool dispatchCompletion = next == MergeNext::DONE || submitMergeCommit(*msg, msg->forcedBy || msg->publishesIdleLayout);
      if (dispatchCompletion) {
        try {
          msg->done(*this);
        } catch (std::exception& e2) {
          LOG_ERROR("mergeSegmentsNode completion threw: exception={}", e2.what());
        }
      }
    }, MERGE_PRIORITY);

  pressureRegistration = indexRamBudget->registerPressureListener([this]() noexcept {
    requestPressureCheck();
  });
  parkedPlans = indexRamBudget->registerMergeDemand([this] {
    postDeadlineWake(WriterWake::SORT, sortPassSlot);
  });
  capacityRegistration = indexRamBudget->registerCapacityListener([this]() noexcept {
    requestAdmission();
  });
  openingCommit = lastSnapshot.load()->id;
  if (openedHere) activateQuietMerges();
  if (uploadAge.count()) {
    dir.watchUploadFailures([this] {
      DeadlineScheduler::global().arm(completionReclaimSlot, DeadlineScheduler::Clock::now());
    });
  }
  if (sweepLater) {
    // Last: it runs beside the caller from here on. close() joins it with the graph.
    orphanSweepNode = std::make_unique<OrphanSweepNode>(*updateGraph, 1,
        [this, opened = std::move(openedSnapshot)](tbb::flow::continue_msg) {
      Signal::emit("orphanSweep", this);
      if (isClosed()) return;
      try {
        this->snapshots.sweepOrphans(*opened, writerEpoch);
      } catch (const std::exception& e) {
        LOG_WARN("files of older writers under incarnation {} stay until the next open: {}", incarnation, e.what());
      }
      Signal::emit("orphanSweepDone", this);
    });
    orphanSweepNode->try_put(tbb::flow::continue_msg());
  }
}

void IndexWriter::activateQuietMerges() {
  std::lock_guard lock(indexMutex);
  auto ms = sortPassIdleMs.load();
  if (ms >= 0 && !segInfos.empty() && getSchema()->indexSort)
    DeadlineScheduler::global().arm(sortPassSlot, lastFlush + std::chrono::milliseconds(ms));
  // A collection that opens with a small-segment tail and is never written
  // again would otherwise never ask for its idle merge.
  int64_t idleMs = _mergeLimitsLocked().idleMergeAfterMs;
  if (idleMs > 0 && segInfos.size() >= 2)
    DeadlineScheduler::global().arm(sortPassSlot, std::max(lastFlush, lastIdleMerge) + std::chrono::milliseconds(idleMs));
}

IndexWriter::~IndexWriter() {
  close();
  // Detach the deferred-commit slot BEFORE the final drain: after detach() no
  // timer callback can start, and a submit a racing callback already made is a
  // graph task covered by the wait below.  (Completion-side re-arms are guarded
  // by `closed`, which close() published before draining the graph.)
  DeadlineScheduler::global().detach(autoCommitSlot);
  // A submit racing close() is rejected by startUpdateNode, but that rejection is
  // still a graph task; wait for it before the nodes are destroyed.
  updateGraph->wait_for_all();
  idleInverters.clear();
  busyInverters.clear();
  flushingInverters.clear();
}

void IndexWriter::fail(std::string reason, bool superseded) {
  std::lock_guard publicationLock(publicationMutex);
  if (failed.load(std::memory_order_acquire)) return;
  if (superseded) supersededFailure.store(true, std::memory_order_release);
  LOG_ERROR("collection '{}': index writer failed: {}", logName, reason);
  failLocked(std::make_shared<const std::string>(std::move(reason)));
}

void IndexWriter::latchFailureLocked(const std::shared_ptr<const std::string>& reason) noexcept {
  if (failed.load(std::memory_order_acquire)) return;
  failureReason = reason;
  failed.store(true, std::memory_order_release);
  if (mergeStagePool) mergeStageStop.request_stop();
  dir.stopWrites();
}

void IndexWriter::latchSupersededLocked(const std::shared_ptr<const std::string>& reason) noexcept {
  supersededFailure.store(true, std::memory_order_release);
  latchFailureLocked(reason);
}

void IndexWriter::failLocked(const std::shared_ptr<const std::string>& reason) noexcept {
  latchFailureLocked(reason);
  snapshots.fail();
}

void IndexWriter::close() {
  Signal::emit("writerClosing", this);
  // Fatal publication can happen inside a graph task. Drain here even when
  // already marked, never recursively from the publishing task itself.
  std::lock_guard closeLock(closeMutex);
  if (!closed.load(std::memory_order_relaxed)) {
    if (mergeStagePool) mergeStageStop.request_stop();
    // The directory can disappear after the shard's first close.
    if (uploadAge.count()) dir.watchUploadFailures({});
    DeadlineScheduler::global().detach(deletePassRetrySlot);
    DeadlineScheduler::global().detach(sortPassSlot);
    DeadlineScheduler::global().detach(completionReclaimSlot);
    std::lock_guard publicationLock(publicationMutex);
    std::lock_guard lock(indexMutex);
    closed.store(true, std::memory_order_release);
  }

  // Stop new budget callbacks before draining the graph.  Registration reset
  // synchronizes with a callback already copied out of the budget; any task it
  // queued before reset is included in wait_for_all below.
  pressureRegistration.reset();
  {
    const std::lock_guard lock(indexMutex);
    parkedPlans.reset();
  }
  capacityRegistration.reset();
  // Held batches enter the graph now (closed admits everything), where the
  // closed writer completes them with an error.
  admitHeldUpdates();

  Signal::emit("writerCloseDrain", this);
  // without this, in gcc release mode we can get a crash when the IndexWriter is destroyed, even when
  // the graph wasn't used. Presumably because the test was so fast and there was some async initialization
  // of the graph still going on?
  updateGraph->wait_for_all();

  Inverters discarded;
  std::vector<UpdateMessage*> abandoned;
  {
    const std::lock_guard lock(indexMutex);
    if (uploadAge.count()) discarded.swap(idleInverters);
    abandoned.reserve(pendingForceMerges.size() + (activeForceMerge == nullptr ? 0 : 1));
    if (activeForceMerge != nullptr) {
      abandoned.push_back(activeForceMerge);
      activeForceMerge = nullptr;
    }
    while (!pendingForceMerges.empty()) {
      abandoned.push_back(pendingForceMerges.front());
      pendingForceMerges.pop_front();
    }
  }
  discarded.clear();

  for (auto* origin : abandoned) {
    setForceMergeError(*origin, "IndexWriter shut down before publication");
  }
  completeForceMergeOrigins(abandoned);
}

void IndexWriter::ForceMergeMessage::done(IndexWriter& iw) {
  iw.completeForceMerge(*this);
  delete this;
}

void IndexWriter::MergeCommitMessage::done(IndexWriter& iw) {
  MergeMessage* mergeMessage = origMessage;
  if (result.errored() && mergeMessage->forcedBy != nullptr) {
    std::string detail = "publish commit failed: ";
    detail.append(result.what());
    setForceMergeError(*mergeMessage->forcedBy, detail);
  }
  if (mergeMessage->forcedBy && resultingCommit) {
    mergeMessage->forcedBy->resultingCommit = resultingCommit;
  }
  if (!mergeMessage->forcedBy) iw.finishLayoutPublication(mergeMessage->publishesIdleLayout, !result.errored());
  delete this;
  mergeMessage->done(iw);
}

void IndexWriter::flushPatchedDocs(UpdateMessage& msg) {
  // The current schema, like any new document. A fresh inverter: a pooled one
  // holds later messages' documents and deletes, which this commit must not
  // publish ahead of their own.
  Inverter* inverter;
  {
    const std::lock_guard lock(indexMutex);
    inverter = &newInverterLocked(msg.updateVersion, getSchema());
  }
  inverter->overwrite = true;
  inverter->coerceContext.dateMathNowEpochMillis = msg.dateMathNowMillis;
  try {
    msg.indexPatchedDocs(*this, *inverter);
  } catch (...) {
    inverter->fail(std::current_exception());
    if (releaseInverter(*inverter, true, true)) segmentFlushBody(*inverter, {}, true);
    throw;
  }
  // A writer that failed meanwhile destroyed the inverter at release.
  if (!releaseInverter(*inverter, true, true)) throw IndexWriterClosedError("index writer has failed");
  if (auto failure = segmentFlushBody(*inverter, {}, true)) std::rethrow_exception(failure);
}

void IndexWriter::pinPatches(UpdateMessage& msg) {
  const std::lock_guard lock(indexMutex);
  if (msg.patchPinned) return;
  pinnedPatchVersions.insert(msg.updateVersion);
  msg.patchPinned = true;
}

void IndexWriter::unpinPatches(UpdateMessage& msg) {
  if (!msg.patchPinned) return;
  // Every patch message completes through here exactly once: count outcomes.
  if (msg.result.errored() || msg.patchOutcomes.size() != msg.patches.size()) {
    metrics->add(MetricCounter::PATCHES_FAILED, msg.patches.size());
  } else {
    using Status = api::PatchResult::Status;
    for (const auto& outcome : msg.patchOutcomes) {
      switch (outcome.status) {
        case Status::UPDATED:
        case Status::CREATED:
        case Status::DELETED: metrics->add(MetricCounter::PATCHES_WRITTEN); break;
        case Status::ERROR:
        case Status::UNKNOWN: metrics->add(MetricCounter::PATCHES_FAILED); break;
        default: metrics->add(MetricCounter::PATCHES_UNCHANGED); break;
      }
    }
  }
  const std::lock_guard lock(indexMutex);
  if (auto it = pinnedPatchVersions.find(msg.updateVersion); it != pinnedPatchVersions.end()) {
    pinnedPatchVersions.erase(it);
  }
  msg.patchPinned = false;
  markRetirableLocked();
  requestDeletePassLocked();
}

namespace {

// Whether indexing `value` (JSON; nullopt when the key is gone) under document
// key `key` writes nothing a segment keeps: a STRING-like field with no index,
// column, stored copy or variant, which ingest validates only for its shape.
// Such a field lives only in the source.
bool sourceOnlyField(const Schema& schema, std::string_view key, const std::optional<std::string>& value) {
  // A dotted key can name a field under a nested path, which a root document
  // may not hold: ingest decides.
  if (key.find('.') != std::string_view::npos) return false;
  std::optional<ResolvedFieldHandle> resolved;
  try {
    resolved = schema.resolveInput(key);
  } catch (const std::exception&) {
    return false;
  }
  const auto& type = resolved->owner ? resolved->owner->primary : schema.getFieldTypeEx(resolved->physicalName);
  if (!type || FieldType::storage(type->type()) != FieldType::Storage::TERMS || type->type() == FieldType::ID) {
    return false;
  }
  if (type->indexed() || type->hasColumn() || type->isStored()) return false;
  if (resolved->owner && (!resolved->owner->variants.empty() || resolved->owner->shape != LogicalField::Shape::SCALAR)) {
    return false;
  }
  if (!value) return true;
  // The checks ingest makes of a scalar field (Inverter::InputHandler::checkShape);
  // a value failing them is left to reindexing, which reports the error.
  bool multi = resolved->owner ? resolved->owner->multi : type->multiValued();
  auto shape = source::valueShape(*value);
  return !shape.nestedArray && (multi || shape.values <= 1);
}

// Whether `before` and `after` differ only in source-only fields.
bool sourceOnlyChange(const Schema& schema, std::string_view before, std::string_view after) {
  if (!schema.source.enabled) return false;
  std::vector<source::ChangedKey> changed;
  try {
    changed = source::changedKeys(before, after);
  } catch (const std::exception&) {
    return false;
  }
  if (changed.empty()) return false;
  for (const auto& [key, value] : changed) {
    if (!sourceOnlyField(schema, key, value)) return false;
  }
  return true;
}

// One id's patches (`indexes`, in request order) applied to its base, each
// to the previous result.
struct AppliedPatches {
  std::vector<UpdateMessage::PatchOutcome> outcomes;  // parallel to `indexes`
  std::optional<std::string> current;
  bool changed = false;
  std::vector<uint32_t> patchIndexes;  // from the first patch that changed it on
};

AppliedPatches applyIdPatches(const UpdateMessage& msg, std::span<const uint32_t> indexes,
                              const std::optional<std::string>& base, uint64_t baseVersion) {
  using Status = api::PatchResult::Status;
  AppliedPatches out;
  out.current = base;
  uint64_t currentVersion = base ? baseVersion : 0;
  out.outcomes.reserve(indexes.size());
  for (uint32_t i : indexes) {
    auto applied = source::applyPatch(msg.patches[i], out.current, currentVersion);
    auto& outcome = out.outcomes.emplace_back();
    outcome.status = applied.status;
    outcome.error = std::move(applied.error);
    switch (applied.status) {
      case Status::UPDATED:
      case Status::CREATED:
        out.current = std::move(applied.body);
        currentVersion = msg.updateVersion;
        out.changed = true;
        break;
      case Status::DELETED:
        out.current.reset();
        currentVersion = 0;
        out.changed = true;
        break;
      default:
        break;
    }
    outcome.version = currentVersion;
    if (out.changed) out.patchIndexes.push_back(i);
  }
  return out;
}

bool holdsBytes(const api::Val& val) {
  if (auto* map = std::get_if<api::Map>(&val.kind)) {
    return std::ranges::any_of(map->fields, [](const auto& field) { return holdsBytes(*field.second); });
  }
  if (auto* list = std::get_if<api::ArrVal>(&val.kind)) return std::ranges::any_of(list->v, holdsBytes);
  return std::holds_alternative<::hpp_proto::bytes_view>(val.kind) || std::holds_alternative<api::ArrBin>(val.kind);
}

// The JSON of a fetched base record, or an error naming why it cannot be patched.
std::string baseJson(const source::Record& record, SourceReader::Status status) {
  if (status == SourceReader::Status::UNREADABLE) throw std::runtime_error("the document's source is unreadable");
  if (status != SourceReader::Status::OK || (record.flags & source::kFlagMissing)) {
    throw std::runtime_error("the document has no stored source");
  }
  if (record.flags & source::kFlagFiltered) {
    throw std::runtime_error("the document's source was narrowed by includes or excludes");
  }
  if (record.flags & source::kFlagMapped) {
    throw std::runtime_error("the document's source keys were renamed by a field_map");
  }
  if (record.flags & source::kFlagProtoMap) {
    std::pmr::monotonic_buffer_resource arena;
    api::Val val;
    auto bytes = std::as_bytes(std::span(record.body.data(), record.body.size()));
    if (!api::decode(val.kind.emplace<api::Map>(), api::copyToPaddedInput(bytes, arena), arena)) {
      throw std::runtime_error("the document's source is unreadable");
    }
    // JSON would turn them into base64 text, which indexes differently.
    if (holdsBytes(val)) throw std::runtime_error("the document's source holds bytes values, which JSON cannot carry");
  }
  std::string json;
  if (!source::holdsFieldValues(record.flags) || !SourceReader::renderJson(record, json)) {
    throw std::runtime_error("the document has no stored source");
  }
  return json;
}

// Groups the patches of `msg` by id, ids in first-patch order.
void patchesById(const UpdateMessage& msg, std::vector<std::string_view>& ids,
                 boost::unordered_flat_map<std::string_view, std::vector<uint32_t>>& byId) {
  for (uint32_t i = 0; i < (uint32_t)msg.patches.size(); i++) {
    auto& indexes = byId[msg.patches[i].id];
    if (indexes.empty()) ids.push_back(msg.patches[i].id);
    indexes.push_back(i);
  }
}

}  // namespace

void IndexWriter::writeSourcePatches(UpdateMessage& msg, const Schema& schema, std::vector<SourceOnlyPatch>& patches) {
  std::ranges::sort(patches, [](const SourceOnlyPatch& a, const SourceOnlyPatch& b) {
    return std::pair(a.seg->segId, a.doc) < std::pair(b.seg->segId, b.doc);
  });
  // A merge reading a segment would not carry a new map into its output, and
  // a merged segment is on its way out: their patches are reindexed instead.
  auto merging = [](const SegInfo* seg) { return seg->merging || seg->mergedIntoSegId != 0; };
  std::vector<bool> reindex(patches.size(), false);
  {
    const std::lock_guard lock(indexMutex);
    for (size_t i = 0; i < patches.size(); i++) reindex[i] = merging(patches[i].seg);
  }

  struct Staged {
    SegInfo* seg;
    uint64_t gen;
    FileDescriptor map;
    std::vector<std::string> files;  // the source files the map names
  };
  std::vector<Staged> staged;
  std::optional<FileDescriptor> file;
  std::vector<std::string> created;
  // Files of a failed write, maps a merge overtook, and replaced maps.
  std::vector<std::string> obsolete;
  try {
    std::vector<size_t> order;
    for (size_t i = 0; i < patches.size(); i++) {
      if (!reindex[i]) order.push_back(i);
    }
    if (!order.empty()) {
      // No dictionary: a file carries the one it uses, which would outweigh a
      // few patched records. A merge relocates them into a file that has it.
      SourceWriter writer(schema.source, "patch");
      std::string name = Postings::getSourceFileName(nextSourceSeq.fetch_add(1), writerEpoch);
      // The records' count and size are known once all are added; the maps
      // name the file by placeholder until then.
      SourceFileRef ref{name, 0, 0};
      size_t maxFiles = std::max<uint32_t>(schema.source.maxFiles, 1);
      uint32_t records = 0;
      struct Group {
        SegInfo* seg;
        SourceMap map;
      };
      std::vector<Group> groups;
      for (size_t k = 0; k < order.size();) {
        SegInfo* seg = patches[order[k]].seg;
        size_t end = k;
        while (end < order.size() && patches[order[end]].seg == seg) end++;
        auto mapName = Postings::getSourceMapFileName(Postings::segmentKey(seg->segId, seg->creatorEpoch), seg->sourceGen);
        try {
          auto map = SourceMap::read(dir, mapName, seg->maxDoc);
          uint32_t fileIndex = map.fileIndex(ref);
          std::vector<SourceReplacement> replaced;
          replaced.reserve(end - k);
          for (size_t j = k; j < end; j++) replaced.push_back({patches[order[j]].doc, fileIndex, records + (uint32_t)(j - k), msg.updateVersion});
          map.replace(replaced);
          map.dropUnreferencedFiles();
          // Each commit that patches a segment adds a file to its map. Past
          // twice the files a merge leaves a segment, the records of the files
          // it uses least move into this commit's file too (a fold), down to
          // max_files, keeping their versions.
          std::vector<SourceReplacement> folded;
          std::vector<source::Record> foldedRecords;
          std::vector<std::string> foldedBytes;
          if (map.files.size() > 2 * maxFiles) {
            fileIndex = map.fileIndex(ref);
            std::vector<int64_t> uses(map.files.size(), 0);
            for (const auto& run : map.runs) uses[run.file] += run.count;
            std::vector<uint32_t> byUse;
            for (uint32_t f = 0; f < map.files.size(); f++) {
              if (f != fileIndex) byUse.push_back(f);
            }
            std::ranges::sort(byUse, {}, [&](uint32_t f) { return uses[f]; });
            std::vector<bool> fold(map.files.size(), false);
            for (size_t n = 0; n + maxFiles < map.files.size(); n++) fold[byUse[n]] = true;
            // Fetched in file order, so each block is decompressed once.
            struct At {
              uint32_t file, ordinal;
              int32_t doc;
            };
            std::vector<At> at;
            for (const auto& run : map.runs) {
              if (!fold[run.file]) continue;
              for (int32_t doc = run.docStart; doc < run.docStart + run.count; doc++) {
                at.push_back({run.file, run.ordinal + (uint32_t)(doc - run.docStart), doc});
              }
            }
            std::ranges::sort(at, [](const At& a, const At& b) { return std::pair(a.file, a.ordinal) < std::pair(b.file, b.ordinal); });
            SourceReader reader(dir, mapName, seg->maxDoc, seg->segmentFiles());
            SourceReader::Cursor cursor;
            foldedBytes.reserve(at.size() * 2);
            for (const auto& where : at) {
              source::Record record;
              if (reader.fetch(where.doc, cursor, record) != SourceReader::Status::OK) {
                throw std::runtime_error("source record " + std::to_string(where.doc) + " cannot be read to fold it");
              }
              foldedBytes.emplace_back(record.id);
              foldedBytes.emplace_back(record.body);
              foldedRecords.push_back({{}, {}, record.version, record.flags});
              folded.push_back({where.doc, fileIndex, 0, 0});  // 0: the doc keeps its recorded version
            }
          }
          // Nothing failed: the records join the file.
          for (size_t j = k; j < end; j++) {
            auto& patch = patches[order[j]];
            writer.add(patch.recordId, patch.patched.body, msg.updateVersion, source::kFlagMinifiedJson);
          }
          records += (uint32_t)(end - k);
          // Added in doc order, so neighbouring docs join one run and a fold
          // also compacts the map.
          std::vector<size_t> byDoc(folded.size());
          std::iota(byDoc.begin(), byDoc.end(), 0);
          std::ranges::sort(byDoc, {}, [&](size_t f) { return folded[f].doc; });
          for (size_t f : byDoc) {
            writer.add(foldedBytes[2 * f], foldedBytes[2 * f + 1], foldedRecords[f].version, foldedRecords[f].flags);
            folded[f].ordinal = records++;
          }
          if (!folded.empty()) {
            std::ranges::sort(folded, {}, &SourceReplacement::doc);
            map.replace(folded);
            map.dropUnreferencedFiles();
          }
          groups.push_back({seg, std::move(map)});
        } catch (const std::exception& e) {
          LOG_WARN("Source-only patches of segment {} are reindexed instead: {}", seg->name(), e.what());
          for (size_t j = k; j < end; j++) reindex[order[j]] = true;
        }
        k = end;
      }
      if (!groups.empty()) {
        FileDescriptor descriptor;
        created.push_back(name);
        writer.flush(dir, name, descriptor);
        file = descriptor;
        for (auto& group : groups) {
          auto named = std::ranges::find(group.map.files, name, &SourceFileRef::name);
          named->docs = records;
          named->bytes = descriptor.size;
          uint64_t gen = group.seg->sourceGen + 1;
          std::string mapName =
              Postings::getSourceMapFileName(Postings::segmentKey(group.seg->segId, group.seg->creatorEpoch), gen);
          std::vector<FileDescriptor> descriptors;
          created.push_back(mapName);
          group.map.write(dir, mapName, nullptr, &descriptors);
          std::vector<std::string> files;
          for (const auto& listed : group.map.files) files.push_back(listed.name);
          staged.push_back({group.seg, gen, descriptors.front(), std::move(files)});
        }
      }
    }
  } catch (const std::exception& e) {
    LOG_WARN("Source-only patches of {} documents are reindexed instead: {}", patches.size(), e.what());
    staged.clear();
    file.reset();
    obsolete = created;
    std::ranges::fill(reindex, true);
  }

  size_t installed = 0;
  {
    const std::lock_guard lock(indexMutex);
    for (auto& stage : staged) {
      SegInfo* seg = stage.seg;
      if (merging(seg)) {
        obsolete.push_back(stage.map.name);
        for (size_t i = 0; i < patches.size(); i++) {
          if (patches[i].seg == seg) reindex[i] = true;
        }
        continue;
      }
      // The replaced map and dropped patch files go once no snapshot lists
      // them; one never published needs no sync.
      if (seg->patchedSourceMap) {
        std::erase(seg->unsyncedFiles, seg->patchedSourceMap->name);
        seg->obsoleteSourceFiles.push_back(seg->patchedSourceMap->name);
      }
      seg->patchedSourceMap = stage.map;
      seg->sourceGen = stage.gen;
      seg->sourceVersions = true;
      // An earlier patch file whose records were all replaced again is not
      // listed any more; a published one is retired by the next commit.
      std::vector<std::string> dropped;
      for (const auto& patched : seg->patchedSourceFiles) {
        if (!std::ranges::contains(stage.files, patched.name)) dropped.push_back(patched.name);
      }
      auto isDropped = [&](const FileDescriptor& listed) { return std::ranges::contains(dropped, listed.name); };
      std::erase_if(seg->sharedFiles, isDropped);
      std::erase_if(seg->patchedSourceFiles, isDropped);
      for (const auto& name : dropped) std::erase(seg->unsyncedFiles, name);
      seg->obsoleteSourceFiles.insert(seg->obsoleteSourceFiles.end(), dropped.begin(), dropped.end());
      seg->patchedSourceFiles.push_back(*file);
      seg->sharedFiles.push_back(*file);
      seg->unsyncedFiles.push_back(stage.map.name);
      seg->unsyncedFiles.push_back(file->name);
      installed++;
    }
  }
  if (file && installed == 0) obsolete.push_back(file->name);
  for (const auto& name : obsolete) {
    try {
      dir.deleteFile(name);
    } catch (const std::exception& e) {
      LOG_WARN("Failed to delete unused source patch file {}: {}", name, e.what());
    } catch (...) {
      LOG_WARN("Failed to delete unused source patch file {}", name);
    }
  }

  size_t written = 0;
  for (size_t i = 0; i < patches.size(); i++) {
    auto& patch = patches[i];
    if (!reindex[i]) {
      // Later patches of the chain may have found nothing left to change.
      written += std::ranges::count_if(patch.patched.patchIndexes, [&](uint32_t p) {
        using Status = api::PatchResult::Status;
        auto status = msg.patchOutcomes[p].status;
        return status == Status::UPDATED || status == Status::CREATED;
      });
      continue;
    }
    msg.patchedDocs.push_back(std::move(patch.patched));
  }
  metrics->add(MetricCounter::PATCHES_SOURCE_ONLY, written);
}

void IndexWriter::speculatePatches(UpdateMessage& msg) {
  msg.patchSpeculations.clear();
  msg.patchSpeculationSchema.reset();
  if (msg.patches.empty()) return;
  try {
    speculatePatchesOf(msg);
  } catch (...) {
    // The commit resolves every patch itself.
    msg.patchSpeculations.clear();
    msg.patchSpeculationSchema.reset();
  }
}

std::shared_ptr<IndexReader> IndexWriter::patchReader() {
  auto& readers = snapshots.readers;
  if (auto reader = readers.indexReader.load(std::memory_order_acquire)) return reader;
  // An idle collection keeps no reader, and patches are not searches: open one
  // without installing it, which would hold the segments commits retire. The
  // requests handled at once share it.
  const std::lock_guard lock(sharedPatchReaderMutex);
  auto snapshot = readers.snapshot();
  auto reader = sharedPatchReader.lock();
  if (!reader || reader->commitId() != snapshot->id.index_gen || reader->incarnation() != snapshot->id.incarnation) {
    reader = readers.prepare(*snapshot);
    sharedPatchReader = reader;
  }
  return reader;
}

void IndexWriter::speculatePatchesOf(UpdateMessage& msg) {
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  auto reader = patchReader();
  if (reader->incarnation() != lastSnapshot.load()->id.incarnation) return;
  auto schema = getSchema();
  const uint64_t version = msg.updateVersion;

  std::vector<std::string_view> ids;
  boost::unordered_flat_map<std::string_view, std::vector<uint32_t>> byId;
  patchesById(msg, ids, byId);
  auto segments = reader->segments();
  struct Base {
    std::string_view id;
    size_t segment = SIZE_MAX;  // none: the id has no document
    int32_t doc = -1;
    uint64_t birth = 0;
  };
  std::vector<Base> bases;
  bases.reserve(ids.size());
  for (auto id : ids) {
    try {
      Base base{id};
      bool superseded = false;
      for (size_t ord = 0; ord < segments.size() && !superseded; ord++) {
        const auto& segment = segments[ord];
        auto& core = segment.segmentCore();
        const auto* field = core.rootReader().fieldInfo("id");
        if (!field) continue;
        if (auto filter = core.idFilter(); filter && !filter->mayContain(id)) continue;
        auto guard = MemPool::threadLocalPoolGuard();
        TermsEnum terms(guard.pool(), core.rootReader(), *field);
        if (!terms.seek(id)) continue;
        const LiveDocs* live = segment.liveDocs();
        VersionRuns::Cursor versions(core.versionRuns());
        DocsOnlyEnum docs(terms);
        for (int32_t doc = docs.next(); doc != DocsEnumMeta::END; doc = docs.next()) {
          if (live && !live->bitset().get(doc)) continue;
          uint64_t birth = versions.birth(doc);
          if (birth >= version) {
            superseded = true;
            break;
          }
          if (base.segment == SIZE_MAX || birth > base.birth) {
            base.segment = ord;
            base.doc = doc;
            base.birth = birth;
          }
        }
      }
      // A newer write of the id: the commit reports it.
      if (!superseded) bases.push_back(base);
    } catch (const std::exception&) {
      // Left to the commit, which reports what fails.
    }
  }

  // In segment and doc order, so each window's records are read in one round.
  std::ranges::sort(bases, {}, [](const Base& base) { return std::pair(base.segment, base.doc); });
  std::vector<int32_t> window;
  for (size_t begin = 0, end; begin < bases.size(); begin = end) {
    const size_t ord = bases[begin].segment;
    window.clear();
    for (end = begin; end < bases.size() && bases[end].segment == ord && window.size() < SourceReader::kPrefetchDocs; end++) {
      window.push_back(bases[end].doc);
    }
    const auto* source = ord == SIZE_MAX ? nullptr : segments[ord].source();
    if (ord != SIZE_MAX && !source) continue;
    SourceReader::Cursor cursor;
    if (source) source->prefetch(window, cursor);
    for (size_t i = begin; i < end; i++) {
      const auto& found = bases[i];
      try {
        UpdateMessage::PatchSpeculation speculation;
        std::optional<std::string> base;
        if (source) {
          speculation.hasBase = true;
          speculation.birth = speculation.version = found.birth;
          if (segments[ord].segInfo.source_versions) {
            const SourceMap* map = source->sourceMap();
            if (!map) continue;
            if (uint64_t patched = map->version(found.doc)) speculation.version = patched;
          }
          source::Record record;
          auto status = source->fetch(found.doc, cursor, record);
          base = baseJson(record, status);
          speculation.recordId = std::string(record.id);
        }
        auto applied = applyIdPatches(msg, byId[found.id], base, speculation.version);
        speculation.outcomes = std::move(applied.outcomes);
        // A document created and deleted within the request leaves nothing to do.
        speculation.changed = applied.changed && (applied.current || base);
        if (speculation.changed) {
          auto& patched = speculation.patched;
          patched.id = std::string(found.id);
          patched.deleted = !applied.current;
          if (applied.current) patched.body = std::move(*applied.current);
          patched.patchIndexes = std::move(applied.patchIndexes);
          speculation.sourceOnly = base && !patched.deleted && sourceOnlyChange(*schema, *base, patched.body);
        }
        msg.patchSpeculations.emplace(std::string(found.id), std::move(speculation));
      } catch (const std::exception&) {
        // Left to the commit, which reports what fails.
      }
    }
  }
  if (!msg.patchSpeculations.empty()) msg.patchSpeculationSchema = std::move(schema);
}

// Each patched id's base is its newest live document born before msg's
// version, among the segments this commit applied every earlier update to.
// A live document born after it means a newer write of the id already
// replaced it. Newer writes still in inverters need no check: the packets that
// carry them outlive msg's pin and reach the document indexed for the patch.
// An id whose base is the one speculatePatches found (same birth and version)
// takes the speculation's outcomes and document.
void IndexWriter::resolvePatches(UpdateMessage& msg, DeleteApplication& app) {
  using Status = api::PatchResult::Status;
  const uint64_t version = msg.updateVersion;
  Signal::emit("resolvingPatches", &msg);
  msg.patchOutcomes.assign(msg.patches.size(), {});
  msg.patchedDocs.clear();
  // Id lookups, version runs and live docs read segment parts, which on
  // cached storage need a bound scope; the pins last for the resolution.
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));

  std::vector<std::string_view> ids;
  boost::unordered_flat_map<std::string_view, std::vector<uint32_t>> byId;
  patchesById(msg, ids, byId);

  struct Source {
    std::shared_ptr<SourceReader> reader;
    SourceReader::Cursor cursor;
  };
  boost::unordered_flat_map<SegInfo*, std::unique_ptr<Source>> sources;
  auto sourceOf = [&](SegInfo* seg) -> Source& {
    auto& slot = sources[seg];
    if (!slot) {
      if (seg->sourceGen == 0) throw std::runtime_error("the document has no stored source");
      slot = std::make_unique<Source>();
      // The published reader's, when it reads the same map: its map and file
      // indexes are read already.
      std::shared_ptr<IndexReader> reader;
      const auto* published = publishedSegment(*seg, reader);
      if (published && published->segInfo.source_gen == seg->sourceGen) slot->reader = published->sourceShared();
      if (!slot->reader) {
        slot->reader = std::make_shared<SourceReader>(
            dir, Postings::getSourceMapFileName(Postings::segmentKey(seg->segId, seg->creatorEpoch), seg->sourceGen),
            seg->maxDoc, seg->segmentFiles());
      }
    }
    return *slot;
  };
  auto schema = getSchema();
  // Speculation is valid only under the schema it judged source-only changes by.
  bool speculated = !msg.patchSpeculations.empty() && msg.patchSpeculationSchema == schema;
  std::vector<SourceOnlyPatch> sourceOnly;
  // Live docs as this commit left them, read once per segment.
  boost::unordered_flat_map<SegInfo*, std::shared_ptr<LiveDocs>> liveDocs;
  auto liveOf = [&](SegInfo* seg) -> const LiveDocs* {
    auto [it, inserted] = liveDocs.try_emplace(seg);
    if (inserted) {
      SegInfo::LiveRecord record;
      {
        const std::lock_guard lock(indexMutex);
        record = seg->liveRecord();
      }
      if (record.gen > 0) {
        it->second = loadLiveDocs(*seg, record);
        if (!it->second) throw std::runtime_error("live docs of segment " + seg->name() + " are unreadable");
      }
    }
    return it->second.get();
  };

  for (auto id : ids) {
    const auto& indexes = byId[id];
    SegInfo* baseSeg = nullptr;
    int32_t baseDoc = -1;
    uint64_t baseBirth = 0;
    uint64_t baseVersion = 0;
    bool superseded = false;
    std::optional<std::string> base;
    std::string recordId;
    UpdateMessage::PatchSpeculation* speculation = nullptr;
    std::string failure;
    try {
      for (SegInfo* seg : app.segs) {
        auto core = getSegmentCore(*seg);
        const auto* field = core->rootReader().fieldInfo("id");
        if (!field) continue;
        if (auto filter = core->idFilter(); filter && !filter->mayContain(id)) continue;
        auto guard = MemPool::threadLocalPoolGuard();
        TermsEnum terms(guard.pool(), core->rootReader(), *field);
        if (!terms.seek(id)) continue;
        const LiveDocs* live = liveOf(seg);
        VersionRuns::Cursor versions(core->versionRuns());
        DocsOnlyEnum docs(terms);
        for (int32_t doc = docs.next(); doc != DocsEnumMeta::END; doc = docs.next()) {
          if (live && !live->bitset().get(doc)) continue;
          uint64_t birth = versions.birth(doc);
          if (birth >= version) {
            superseded = true;
          } else if (!baseSeg || birth > baseBirth) {
            baseSeg = seg;
            baseDoc = doc;
            baseBirth = birth;
          }
        }
      }
      baseVersion = baseBirth;
      // A record a source-only patch replaced carries that patch's version.
      if (baseSeg && !superseded && baseSeg->sourceVersions) {
        const SourceMap* map = sourceOf(baseSeg).reader->sourceMap();
        if (!map) throw std::runtime_error("the document's source is unreadable");
        if (uint64_t patched = map->version(baseDoc)) baseVersion = patched;
      }
      if (speculated && !superseded) {
        if (auto it = msg.patchSpeculations.find(std::string(id)); it != msg.patchSpeculations.end()) {
          auto& candidate = it->second;
          bool same = candidate.hasBase == (baseSeg != nullptr)
                      && (!baseSeg || (candidate.birth == baseBirth && candidate.version == baseVersion));
          if (same) speculation = &candidate;
        }
      }
      if (baseSeg && !superseded && !speculation) {
        auto& source = sourceOf(baseSeg);
        source::Record record;
        auto status = source.reader->fetch(baseDoc, source.cursor, record);
        base = baseJson(record, status);
        recordId = std::string(record.id);
      }
    } catch (const std::exception& e) {
      failure = e.what();
    }

    if (!failure.empty() || superseded) {
      for (uint32_t i : indexes) {
        auto& outcome = msg.patchOutcomes[i];
        outcome.status = superseded && failure.empty() ? Status::SUPERSEDED : Status::ERROR;
        outcome.error = failure;
      }
      continue;
    }

    if (speculation) {
      for (size_t k = 0; k < indexes.size(); k++) msg.patchOutcomes[indexes[k]] = std::move(speculation->outcomes[k]);
      if (!speculation->changed) continue;
      if (speculation->sourceOnly && baseSeg) {
        sourceOnly.push_back({baseSeg, baseDoc, std::move(speculation->recordId), std::move(speculation->patched)});
      } else {
        msg.patchedDocs.push_back(std::move(speculation->patched));
      }
      continue;
    }

    auto applied = applyIdPatches(msg, indexes, base, baseVersion);
    for (size_t k = 0; k < indexes.size(); k++) msg.patchOutcomes[indexes[k]] = std::move(applied.outcomes[k]);
    // A document created and deleted within the request leaves nothing to do.
    if (!applied.changed || (!applied.current && !base)) continue;
    UpdateMessage::PatchedDoc patched;
    patched.id = std::string(id);
    patched.deleted = !applied.current;
    if (applied.current) patched.body = std::move(*applied.current);
    patched.patchIndexes = std::move(applied.patchIndexes);
    // A change to source-only fields of a segment document replaces its
    // record and leaves the index as it is.
    if (baseSeg && base && !patched.deleted && sourceOnlyChange(*schema, *base, patched.body)) {
      sourceOnly.push_back({baseSeg, baseDoc, std::move(recordId), std::move(patched)});
      continue;
    }
    msg.patchedDocs.push_back(std::move(patched));
  }
  msg.patchSpeculations.clear();
  if (!sourceOnly.empty()) writeSourcePatches(msg, *schema, sourceOnly);
}

// Caller must hold indexMutex.
void IndexWriter::_addMergeWaiterHoldsLocked() {
  for (auto* waitingMsg : waitingForMerges) {
    assert(waitingMsg->commitInfo);
    waitingMsg->commitInfo->leftToFlush++;
  }
}

// Caller must hold indexMutex.
void IndexWriter::_releaseMergeWaiterHoldsLocked() {
  for (size_t i = 0; i < waitingForMerges.size();) {
    auto* waitingMsg = waitingForMerges[i];
    assert(waitingMsg->commitInfo);
    assert(waitingMsg->commitInfo->leftToFlush > 0);
    if (--waitingMsg->commitInfo->leftToFlush == 0) {
      _releaseToCommitSequencer(waitingMsg); // removes it from waitingForMerges
    } else {
      ++i;
    }
  }
}

// Caller must hold indexMutex.  Admission and waiter accounting are one
// transaction so a rejected graph submission cannot strand a wait_for_merges
// commit or leave the policy throttle engaged.
bool IndexWriter::_submitMergeLocked(MergeMessage* msg) {
  outstandingMerges++;
  _addMergeWaiterHoldsLocked();

  auto rollback = [&]() {
    assert(outstandingMerges > 0);
    outstandingMerges--;
    _releaseMergeWaiterHoldsLocked();
  };

  bool accepted;
  try {
    accepted = !Signal::emit("rejectMergeSubmit", this, msg) && mergeSegmentsNode->try_put(msg);
  } catch (...) {
    rollback();
    throw;
  }
  if (!accepted) {
    rollback();
  }
  return accepted;
}

// Caller must hold indexMutex.  Rejected origins are returned to the caller so
// their potentially re-entrant done() callbacks run after releasing the lock.
void IndexWriter::_activateNextForceMergeLocked(std::vector<UpdateMessage*>& rejectedOrigins) {
  while (activeForceMerge == nullptr && !pendingForceMerges.empty()) {
    UpdateMessage* origin = pendingForceMerges.front();
    pendingForceMerges.pop_front();

    auto failAdmission = [&](std::string_view detail) {
      std::string message = "merge admission failed: ";
      message.append(detail);
      setForceMergeError(*origin, message);
      rejectedOrigins.push_back(origin);
    };

    std::unique_ptr<ForceMergeMessage> mergeMessage;
    try {
      mergeMessage = std::make_unique<ForceMergeMessage>();
      mergeMessage->maxSegments = origin->maxSegments;
      mergeMessage->respectMergeCaps = origin->respectMergeCaps;
      mergeMessage->forcedBy = origin;
      if (!_submitMergeLocked(mergeMessage.get())) {
        failAdmission("merge graph rejected the request");
        continue;
      }
    } catch (const std::exception& e) {
      failAdmission(e.what());
      continue;
    } catch (...) {
      failAdmission("unknown exception");
      continue;
    }

    activeForceMerge = origin;
    mergeMessage.release();
  }
}

void IndexWriter::completeForceMergeOrigins(const std::vector<UpdateMessage*>& origins) {
  for (auto* origin : origins) {
    try {
      origin->done(*this);
    } catch (const std::exception& e) {
      LOG_ERROR("Force-merge origin completion threw: exception={}", e.what());
    } catch (...) {
      LOG_ERROR("Force-merge origin completion threw: unknown exception");
    }
  }
}

void IndexWriter::enqueueForceMerge(UpdateMessage& origin) {
  std::vector<UpdateMessage*> rejectedOrigins;
  {
    const std::lock_guard lock(indexMutex);
    rejectedOrigins.reserve(pendingForceMerges.size() + 1);
    pendingForceMerges.push_back(&origin);
    _activateNextForceMergeLocked(rejectedOrigins);
    assert(forceMergeIntents > 0);
    --forceMergeIntents;
    if (!rejectedOrigins.empty()) _requestMergeCheckLocked();
  }

  completeForceMergeOrigins(rejectedOrigins);
}

void IndexWriter::completeForceMerge(MergeMessage& msg) {
  UpdateMessage* origin = msg.forcedBy;
  assert(origin != nullptr);

  std::vector<UpdateMessage*> completedOrigins;
  {
    const std::lock_guard lock(indexMutex);
    completedOrigins.reserve(pendingForceMerges.size() + 1);
    completedOrigins.push_back(origin);
    assert(activeForceMerge == origin);
    activeForceMerge = nullptr;
    _activateNextForceMergeLocked(completedOrigins);
    // The physical tail already handed off policy selection. Only a queued
    // force that blocked that handoff and then failed admission needs a wake.
    if (completedOrigins.size() > 1) _requestMergeCheckLocked();
  }

  completeForceMergeOrigins(completedOrigins);
}

class IndexWriter::PolicySegmentSummary final : public MergeSegmentSummary {
  IndexWriter& iw;
  SegInfo& seg;
  mutable std::shared_ptr<SegmentCore> core;

public:
  PolicySegmentSummary(IndexWriter& iw, SegInfo& seg) : iw(iw), seg(seg) {}

  std::optional<FieldRecordHeader> field(std::string_view name) const override {
    try {
      // Pin the catalog for the call even if another thread fills the slot.
      if (!core) core = iw.cacheSegmentCore(seg);
      const auto& reader = core->rootReader();
      int32_t ordinal = reader.findOrdinal(name);
      if (ordinal < 0) return std::nullopt;
      return reader.fieldHeader(ordinal);
    } catch (const std::exception& e) {
      LOG_WARN("Merge policy summary unavailable for seg={}: {}", seg.segId, e.what());
      return std::nullopt;
    }
  }
};

namespace {

MergeSegment mergeSegmentOf(const SegInfo& seg, const MergeSegmentSummary& summary, const MergeLimits& limits) {
  MergeSegment out;
  out.segId = seg.segId;
  out.maxDoc = seg.maxDoc;
  out.liveDocs = seg.liveDocs;
  out.rows = seg.mergeRows;
  out.bytes = seg.mergeBytes();
  out.minVersion = seg.minVersion;
  out.maxVersion = seg.maxVersion;
  out.firstCommitTime = seg.firstCommitTime;
  out.terminal = limits.terminal(out.liveBytes(), out.liveDocs);
  out.summary = &summary;
  return out;
}

bool hasVectorField(const Schema* schema) {
  if (!schema) return false;
  return std::ranges::any_of(schema->fieldTypeMap, [](const auto& entry) {
    return entry.second && entry.second->type() == FieldType::VECTOR;
  });
}

class PolicyMergeMessage : public MergeMessage {
public:
  void handle(IndexWriter& iw) override { unused(iw); }
  void done(IndexWriter& iw) override {
    unused(iw);
    delete this;
  }
};

}  // namespace

void IndexWriter::setMergeFactor(int32_t factor) {
  const std::lock_guard lock(indexMutex);
  factor = std::max(2, factor);
  if (mergeFactor == factor) return;
  mergeFactor = factor;
  ++policyInputsGeneration;
  _requestMergeCheckLocked();
}

void IndexWriter::setAutomaticMerges(bool enabled) {
  const std::lock_guard lock(indexMutex);
  if (automaticMerges == enabled) return;
  automaticMerges = enabled;
  ++policyInputsGeneration;
  if (enabled) _requestMergeCheckLocked();
}

void IndexWriter::setMergeLimitDefaults(const MergeLimitDefaults& defaults) {
  const std::lock_guard lock(indexMutex);
  mergeLimitDefaults = defaults;
  std::erase_if(stalledMerges, [](const StalledMerge& stall) { return stall.proposal; });
  activeMergePolicy.policy.reset();  // rebuilt with the new limits
  ++policyInputsGeneration;
}

MergePolicy& IndexWriter::_mergePolicyLocked() {
  auto snapshot = lastSnapshot.load();
  std::shared_ptr<const Schema> schema = snapshot ? snapshot->schema : nullptr;
  auto& active = activeMergePolicy;
  if (active.policy && active.schema == schema && active.nodeMergeFactor == mergeFactor) return *active.policy;
  std::shared_ptr<const MergePolicySpec> spec = schema ? schema->mergePolicy : nullptr;
  bool vectors = hasVectorField(schema.get());
  active.schema = schema;
  if (!active.policy || active.spec != spec || active.vectors != vectors || active.nodeMergeFactor != mergeFactor) {
    MergeLimits limits = resolveMergeLimits(spec ? &spec->def : nullptr,
                                            (dir.capabilities() & Directory::REMOTE) != 0, vectors, mergeLimitDefaults);
    std::unique_ptr<MergePolicy> policy;
    try {
      policy = MergePolicyRegistry::global().make(spec.get(), mergeFactor, limits);
    } catch (const std::exception& e) {
      // The schema was validated when it was set; a maker can still refuse
      // it later (a plugin changed between restarts). Keep merging.
      LOG_ERROR("Merge policy '{}' could not be built; using the default: {}", spec ? spec->def.name : "",
                e.what());
      policy = std::make_unique<LogMergePolicy>(mergeFactor, limits);
    }
    // Admission depends on the limits: let proposals it could not use try
    // again.
    if (active.policy) std::erase_if(stalledMerges, [](const StalledMerge& stall) { return stall.proposal; });
    active.spec = std::move(spec);
    active.vectors = vectors;
    active.nodeMergeFactor = mergeFactor;
    active.limits = limits;
    active.policy = std::move(policy);
  }
  return *active.policy;
}

namespace {
// STORE_RETRY: the object store did not answer within its retry budget.
enum class MergeFailureKind { TERMINAL, RETRY, STORE_RETRY, CACHE_LIMIT, ORDER, SCRATCH_FULL, SCRATCH_EOF, WORKSPACE_LIMIT };

MergeFailureKind classifyMergeFailure(std::exception_ptr& error, MergeReadOrigin origin = MergeReadOrigin::NONE) {
  try {
    std::rethrow_exception(error);
  } catch (const MergeInspectionFailure& read) {
    // Copy the cause while the wrapper is still alive.
    auto source = read.origin;
    error = read.cause;
    return classifyMergeFailure(error, source);
  } catch (const ScratchReadError& e) {
    if (!e.error) return MergeFailureKind::SCRATCH_EOF;
    return e.kind == ErrorKind::UNAVAILABLE ? MergeFailureKind::RETRY : MergeFailureKind::TERMINAL;
  } catch (const IndexSortViolation&) {
    return MergeFailureKind::ORDER;
  } catch (const MergeBudgetLimit&) {
    return MergeFailureKind::WORKSPACE_LIMIT;
  } catch (const ReadRetryExhaustedError&) {
    return MergeFailureKind::STORE_RETRY;
  } catch (const ApiError& e) {
    if (auto* file = dynamic_cast<const FileIOException*>(&e); file && file->retry == FileIOException::Retry::FRESH_OUTPUT)
      return MergeFailureKind::STORE_RETRY;
    // A retry writes and verifies a new output file. The captured inputs
    // would still be opened at their original identities.
    if (e.code == "merge_run_fan_in" || e.code == "merge_posting_workspace_limit") return MergeFailureKind::WORKSPACE_LIMIT;
    if (e.code == "merge_scratch_full") return MergeFailureKind::SCRATCH_FULL;
    if (e.code == "storage_read_expired" && origin == MergeReadOrigin::PRIVATE_OUTPUT) return MergeFailureKind::RETRY;
    if (e.code == "cache_memory_limit") return MergeFailureKind::CACHE_LIMIT;
    if (e.code == "index_sort_inspection_budget" || e.code == "index_sort_order_budget")
      return MergeFailureKind::RETRY;
    return MergeFailureKind::TERMINAL;
  } catch (const std::system_error& e) {
    if (e.code() == std::errc::resource_unavailable_try_again || e.code() == std::errc::interrupted ||
        e.code() == std::errc::timed_out || e.code() == std::errc::io_error) return MergeFailureKind::RETRY;
    return MergeFailureKind::TERMINAL;
  } catch (const std::nested_exception& wrapped) {
    // Segment open adds its name to the error; retain that context for diagnostics.
    auto cause = wrapped.nested_ptr();
    if (cause) return classifyMergeFailure(cause, origin);
    return MergeFailureKind::TERMINAL;
  } catch (...) {
    return origin != MergeReadOrigin::NONE ? MergeFailureKind::RETRY : MergeFailureKind::TERMINAL;
  }
}

} // namespace

namespace {
// Retry the policy or force selection under the lock after its membership
// evidence changed. Never record this as a failed proposal.
struct MergeSelectionChanged {};
}

struct IndexWriter::MergeCandidate {
  struct Contribution {
    size_t field;
    int32_t ordinal;
    MergeFieldSignature signature;
  };
  MergeSource source;
  std::vector<Contribution> contributions;
  boost::unordered_flat_set<std::string_view> deadFields;

  bool compatibleWith(std::span<const MergeFieldSignature> signatures) const {
    return std::ranges::all_of(contributions, [&](const auto& entry) {
      return signatures[entry.field].compatibleWith(entry.signature);
    });
  }

  void addTo(std::span<MergeFieldSignature> signatures) const {
    for (const auto& entry : contributions) signatures[entry.field].add(entry.signature);
  }
};

struct IndexWriter::MergeCandidates {
  using FieldKey = std::pair<std::string_view, std::string_view>;
  struct Field {
    FieldKey key;
    MergeFieldSignature signature{};
    MergeFieldSignature incompatibleType{};
    int32_t floatDims = 0;
    int32_t bitDims = 0;
    bool layoutConflict = false;
    bool vectorDimensionConflict = false;

    bool disputed() const { return layoutConflict || vectorDimensionConflict || !incompatibleType.empty(); }
  };

  std::vector<MergeCandidate> candidates;
  std::vector<Field> fields;

  void observe(size_t field, const MergeFieldSignature& signature) {
    auto& entry = fields[field];
    if (signature.vectorEncoding && signature.vectorDims) {
      // Bit and float merges are independent. Check dimensions within each side.
      auto& dims = *signature.vectorEncoding == VectorEncoding::BIT ? entry.bitDims : entry.floatDims;
      entry.vectorDimensionConflict |= dims && dims != signature.vectorDims;
      dims = signature.vectorDims;
    }
    if (entry.signature.compatibleWith(signature)) {
      entry.signature.add(signature);
    } else if (compatiblePersistedType(entry.signature, signature)) {
      entry.layoutConflict = true;
    } else if (entry.incompatibleType.empty()) {
      entry.incompatibleType = signature;
    }
  }

  void compactDisputedFields() {
    std::vector<size_t> ids(fields.size());
    size_t count = 0;
    for (size_t i = 0; i < fields.size(); ++i) {
      if (!fields[i].disputed()) {
        ids[i] = fields.size();
        continue;
      }
      ids[i] = count;
      fields[count++] = fields[i];
    }
    for (auto& candidate : candidates) {
      std::erase_if(candidate.contributions, [&](const auto& entry) { return ids[entry.field] == fields.size(); });
      for (auto& entry : candidate.contributions) entry.field = ids[entry.field];
    }
    fields.resize(count);
  }

  // Keep only one group at a time. Coverage determines which candidate seeds
  // the next group. A covered candidate can still join another group.
  void forEachGroup(const Schema& schema, auto&& visit) const {
    std::vector<const MergeCandidate*> group;
    group.reserve(candidates.size());
    if (fields.empty()) {
      for (const auto& candidate : candidates) group.push_back(&candidate);
      visit(group, 0u);
      return;
    }

    std::vector<MergeFieldSignature> preferred;
    preferred.reserve(fields.size());
    for (const auto& field : fields) {
      preferred.push_back(MergeFieldSignature::fromSchema(schema.getFieldTypePtr(field.key.second)));
    }
    std::vector<MergeFieldSignature> signatures(fields.size());
    std::vector<bool> covered(candidates.size());
    for (size_t seed = 0; seed < candidates.size(); ++seed) {
      if (covered[seed]) continue;
      group.clear();
      std::ranges::fill(signatures, MergeFieldSignature{});
      candidates[seed].addTo(signatures);
      for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& candidate = candidates[i];
        if (!candidate.compatibleWith(signatures)) continue;
        group.push_back(&candidate);
        covered[i] = true;
        candidate.addTo(signatures);
      }
      size_t agreement = 0;
      for (size_t i = 0; i < fields.size(); ++i) {
        const auto& signature = signatures[i];
        const auto& want = preferred[i];
        agreement += !signature.empty() && !want.empty() && signature.compatibleWith(want);
      }
      visit(group, agreement);
    }
  }
};

IndexWriter::MergeCandidates IndexWriter::_collectMergeCandidatesLocked(std::span<SegInfo* const> segs) {
  MergeCandidates result;
  boost::unordered_flat_map<MergeCandidates::FieldKey, size_t> fields;
  result.candidates.reserve(segs.size());
  for (auto* seg : segs) {
    auto& candidate = result.candidates.emplace_back(MergeCandidate{{seg, getSegmentCore(*seg), seg->liveRecord()}, {}, {}});
    if (segs.size() == 1) break;
    auto& core = *candidate.source.core;
    for (const auto& space : core.spaces()) {
      auto& reader = *core.spaceReader(space.path);
      for (int32_t ordinal = 0; ordinal < reader.numFields(); ++ordinal) {
        auto header = reader.fieldHeader(ordinal);
        if (!header.docsWithField || header.type == FieldType::BIN) continue;
        auto signature = MergeFieldSignature::classify(header, reader, ordinal);
        MergeCandidates::FieldKey key{space.path, std::string_view(header.name)};
        auto [it, inserted] = fields.try_emplace(key, result.fields.size());
        if (inserted) result.fields.push_back({key});
        candidate.contributions.push_back({it->second, ordinal, signature});
        result.observe(it->second, signature);
      }
    }
  }
  result.compactDisputedFields();
  return result;
}

namespace {
bool hasLiveContribution(SegmentCore& core, std::string_view path, PostingsReader& reader,
                         const DecodedFieldRecord& field, int32_t numLive, const auto& rootLive) {
  if (path.empty()) return hasLiveFieldValue(reader, field, numLive, rootLive);
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  std::vector<OwnershipShape::Cursor> parents;
  for (; !path.empty(); path = spaceParentPath(path)) parents.emplace_back(*core.ownership(path));
  DocsReader docs(reader, field);
  auto it = docs.bitmapIterator();
  for (int32_t rank = 0; rank < docs.docsWithField(); ++rank) {
    int32_t root = docs.allRows() ? rank : it.next();
    for (auto& parent : parents) root = parent.owner(root).owner;
    if (rootLive(root)) return true;
  }
  return false;
}
}  // namespace

void IndexWriter::_resolveLiveContributions(std::unique_lock<TimedMutex>& lock, bool& retire, MergeCandidates& selection) {
  auto needsInspection = [](const MergeCandidate& candidate) {
    return candidate.source.initial.numLive != candidate.source.seg->maxDoc
        && !candidate.contributions.empty();
  };
  if (std::ranges::none_of(selection.candidates, needsInspection)) return;

  auto schema = getSchema();
  auto factor = mergeFactor;
  auto defaults = mergeLimitDefaults;
  auto forcePending = _forceMergePendingLocked();
  auto outstanding = outstandingMerges;
  for (auto& candidate : selection.candidates) {
    auto* seg = candidate.source.seg;
    ++seg->preparationPins;
    assert(seg->mergeDiffLiveGen == -1);
    seg->mergeDiffLiveGen = (int64_t)candidate.source.initial.gen;
  }
  auto release = scope_guard([&] {
    if (!lock.owns_lock()) lock.lock();
    for (const auto& candidate : selection.candidates) {
      auto* seg = candidate.source.seg;
      retire |= !segInfos.contains(seg->segId) || seg->mergeDiffLiveGen != (int64_t)seg->liveGen;
      --seg->preparationPins;
      seg->mergeDiffLiveGen = -1;
    }
  });
  std::exception_ptr failure;
  lock.unlock();
  try {
    Signal::emit("inspectMergeMembership", this);
    for (auto& candidate : selection.candidates) {
      if (!needsInspection(candidate)) continue;
      auto* seg = candidate.source.seg;
      auto& core = *candidate.source.core;
      const auto& captured = candidate.source.initial;
      MergeReservations shape(*indexRamBudget);
      std::shared_ptr<LiveDocs> live;
      auto rootLive = [&](int32_t doc) {
        if (!live) live = loadLiveDocs(*seg, captured, [&](size_t bytes) {
          shape.require(shape.liveInputs, bytes, "index_sort_inspection_budget");
        });
        return live->bitset().get(doc);
      };
      std::erase_if(candidate.contributions, [&](const auto& entry) {
        const auto* dead = inspectMergeRead(MergeReadOrigin::INPUT, [&]() -> const DecodedFieldRecord* {
          auto path = selection.fields[entry.field].key.first;
          auto& reader = *core.spaceReader(path);
          auto* field = reader.fieldInfo(entry.ordinal);
          return hasLiveContribution(core, path, reader, *field, captured.numLive, rootLive) ? nullptr : field;
        });
        if (dead) candidate.deadFields.insert(std::string_view(dead->name));
        return dead != nullptr;
      });
    }
  } catch (...) {
    failure = std::current_exception();
  }
  lock.lock();
  if (isClosed()) throw IndexWriterClosedError("Writer closed during merge selection");
  if (factor != mergeFactor || defaults != mergeLimitDefaults ||
      schema != getSchema() || forcePending != _forceMergePendingLocked() || outstanding != outstandingMerges)
    throw MergeSelectionChanged{};
  for (const auto& candidate : selection.candidates) {
    auto* seg = candidate.source.seg;
    auto source = segInfos.find(seg->segId);
    if (source == segInfos.end() || source->second.get() != seg || seg->liveGen != candidate.source.initial.gen)
      throw MergeSelectionChanged{};
  }
  if (failure) std::rethrow_exception(failure);

  for (auto& field : selection.fields) field = {field.key};
  for (const auto& candidate : selection.candidates) {
    for (const auto& entry : candidate.contributions) selection.observe(entry.field, entry.signature);
  }
  selection.compactDisputedFields();
}

int64_t IndexWriter::_mergeWorkingSetLimit() const {
  return maxMergeWorkingSetBytes > 0 ? maxMergeWorkingSetBytes
      : indexRamBudget != nullptr ? indexRamBudget->totalBytes() : 0;
}

struct IndexWriter::MergeAdmission {
  enum class Result { ADMITTED, SKIPPED, STOPPED };

  const IndexWriter& writer;
  const std::shared_ptr<const Schema> schema;
  const MergeLimits limits;
  const int64_t workingSetLimit;
  const bool force;
  const bool filesystemTemps;
  std::vector<MergeSource> sources;
  std::vector<MergeFieldSignature> signatures;
  bool sawCompatiblePair = false;

  // Segment-local ords are signed int32. Admit only sources whose summed
  // per-field term dictionaries remain below the flush-side limit. Text
  // dictionaries are exempt because they do not produce an ord column.
  // Doc ids carry the same shape of limit: the merged segment's maxDoc
  // (the live docs the merger copies) must stay below MAX_SEGMENT_DOCS.
  // Vector fields are summed by values (deleted ones included) against
  // MAX_SEGMENT_VECTORS, which multi-valued fields can reach before the
  // doc cap.
  //
  // A policy merge also respects the collection's MergeLimits, taking
  // sources in order and stopping at the first that would carry the output
  // past a cap (a later, smaller source would leapfrog it and interleave the
  // segments' version ranges), and the merge working-set limit on its most
  // expensive field. A client force merge is warned about instead. The first
  // source always enters: rewriting it alone does not grow it.
  int64_t workingSet = 0;
  uint64_t mergedBytes = 0;
  int64_t mergedDocs = 0;
  boost::unordered_flat_map<std::string, int64_t> ordTermSums;
  boost::unordered_flat_map<std::string, int64_t> vectorSums;
  boost::unordered_flat_map<std::string, int64_t> pathRows;
  // Admitted sources' field infos per (row space path, field), to price each
  // field's merge working set as candidates join. The records live in the
  // candidates' cores.
  boost::unordered_flat_map<std::string, std::vector<SegmentMerger::FieldCostSource>> sourceInfos;
  MergeAdmission(const IndexWriter& writer, size_t count, size_t disputedFields, const MergeLimits& limits,
                 int64_t workingSetLimit, bool force = false)
      : writer(writer), schema(writer.getSchema()), limits(limits), workingSetLimit(workingSetLimit), force(force),
        filesystemTemps(!writer.dir.privateTemps.empty()), signatures(disputedFields) {
    sources.reserve(count);
  }

  Result offer(const MergeCandidate& candidate) {
    if (!candidate.compatibleWith(signatures)) return Result::SKIPPED;
    sawCompatiblePair |= !sources.empty();
    auto* seg = candidate.source.seg;
    if (!MergeCostModel::docsFit(mergedDocs, seg->liveDocs)) {
      INDEX_DEBUG("mergeSegmentsBody: skipping segment {} because the merged segment would exceed MAX_SEGMENT_DOCS",
                  seg->name());
      return Result::SKIPPED;
    }
    uint64_t segBytes = seg->liveMergeBytes();
    if (!force && !sources.empty() && !limits.fits(mergedBytes + segBytes, mergedDocs + seg->liveDocs)) {
      INDEX_DEBUG("mergeSegmentsBody: stopping before segment {} because the merged segment would exceed the merge caps",
                  seg->name());
      return Result::STOPPED;
    }
    const auto& postingsReaderCore = candidate.source.core;
    boost::unordered_flat_map<std::string, int64_t> additions;
    boost::unordered_flat_map<std::string, int64_t> vectorAdditions;
    std::vector<std::pair<std::string, SegmentMerger::FieldCostSource>> candidateInfos;
    auto fieldsFit = [&](PostingsReader& reader, std::string_view path, int32_t rows) {
      for (int32_t ordinal = 0; ordinal < reader.numFields(); ++ordinal) {
        auto header = reader.fieldHeader(ordinal);
        bool text = header.type == FieldType::TEXT;
        if (header.type != FieldType::BIN && (text || !candidate.deadFields.contains(std::string_view(header.name)))) {
          const auto* record = text ? nullptr : reader.fieldInfo(ordinal);
          std::string key(path);
          key += '\0';
          key += std::string_view(header.name);
          // Bound TEXT even when it has only dead rows. A live column of
          // another type with this name is priced independently.
          if (text) key += '\0';
          candidateInfos.emplace_back(std::move(key),
              SegmentMerger::FieldCostSource{record, header.numValues, rows, false, header});
        }
        if (FieldType::storage(header.type) == FieldType::Storage::VECTOR) {
          std::string name(std::string_view(header.name));
          int64_t next = vectorAdditions[name] + header.numValues;
          if (!MergeCostModel::vectorsFit(vectorSums[name], next)) {
            return false;
          }
          vectorAdditions[name] = next;
          continue;
        }
        if (FieldType::storage(header.type) != FieldType::Storage::TERMS || !(header.flags & FieldType::INDEX_DOCS)
            || !(header.flags & FieldType::MULTI_VALUED)) {
          continue;
        }
        std::string name(std::string_view(header.name));
        int64_t next = additions[name] + header.indexedTotals.numTerms;
        if (!MergeCostModel::ordTermsFit(ordTermSums[name], next)) {
          return false;
        }
        additions[name] = next;
      }
      return true;
    };
    bool fits = fieldsFit(postingsReaderCore->rootReader(), {}, seg->maxDoc);
    std::vector<std::pair<std::string, int64_t>> nextRows;
    for (size_t j = 1; fits && j < postingsReaderCore->spaces().size(); j++) {
      const auto& space = postingsReaderCore->spaces()[j];
      // Physical rows bound the merged space from above: rows of deleted
      // roots still count, so a merge that would fit once they are dropped
      // can be skipped.
      int64_t next = pathRows[std::string(space.path)] + space.maxDoc;
      fits = MergeCostModel::docsFit(0, next)
          && fieldsFit(*postingsReaderCore->spaceReader(space.path), space.path, space.maxDoc);
      nextRows.emplace_back(space.path, next);
    }
    if (!fits) {
      INDEX_DEBUG("mergeSegmentsBody: skipping segment {} because a merged row space, ord dictionary or vector field would exceed the safety limit",
                  seg->name());
      return Result::SKIPPED;
    }
    int64_t candidateWorkingSet = workingSet;
    // Only the budget keeps a client force merge from building an index.
    const int64_t buildLimit = force && writer.indexRamBudget ? writer.indexRamBudget->totalBytes() : workingSetLimit;
    std::vector<SegmentMerger::FieldCostSource> fieldSources;
    for (const auto& [key, info] : candidateInfos) {
      std::string_view path(key.data(), key.find('\0'));
      auto rows = std::ranges::find(nextRows, path, &std::pair<std::string, int64_t>::first);
      int64_t spaceDocs = path.empty() ? mergedDocs + seg->liveDocs
          : rows != nextRows.end() ? rows->second : pathRows[std::string(path)];
      auto admittedInfos = sourceInfos.find(key);
      fieldSources.clear();
      if (admittedInfos != sourceInfos.end()) fieldSources = admittedInfos->second;
      fieldSources.push_back(info);
      SegmentMerger::FieldCostContext context;
      context.currentType = schema->getFieldTypePtr(std::string_view(info.header.name));
      context.mergedMaxDoc = spaceDocs;
      context.rootSpace = path.empty();
      context.rootMaxDoc = mergedDocs + seg->liveDocs;
      context.filesystemTemps = filesystemTemps;
      context.ordMapSpillMinBytes = writer.ordMapSpillMinBytes;
      context.idFilter = writer.idFilterOptions;
      if (info.header.type == FieldType::TEXT) {
        // An index sort can interleave the sources even without local reordering.
        context.reorder = bool(schema->indexSort);
        context.keepValueEnds = SegmentMerger::targetEnablesValueEnds(context.currentType)
            && std::ranges::any_of(fieldSources, [](const auto& f) {
              return f.header.columnKind() == field_parts::ColumnKind::VALUE_ENDS;
            });
      }
      candidateWorkingSet = std::max(candidateWorkingSet,
          SegmentMerger::estimateFieldCostWithin(fieldSources, context, buildLimit));
    }
    if (!force && workingSetLimit > 0 && !sources.empty() && candidateWorkingSet > workingSetLimit) {
      INDEX_DEBUG("mergeSegmentsBody: skipping segment {} because the merge working set would reach {} bytes, over {}",
                  seg->name(), candidateWorkingSet, workingSetLimit);
      return Result::SKIPPED;
    }
    for (auto& [key, info] : candidateInfos) sourceInfos[key].push_back(info);
    workingSet = candidateWorkingSet;
    for (const auto& [field, terms] : additions) ordTermSums[field] += terms;
    for (const auto& [field, vectors] : vectorAdditions) vectorSums[field] += vectors;
    for (const auto& [path, rows] : nextRows) pathRows[path] = rows;
    mergedBytes += segBytes;
    mergedDocs += seg->liveDocs;
    sources.push_back(candidate.source);
    candidate.addTo(signatures);
    return Result::ADMITTED;
  }

  std::vector<MergeSource> finish(bool singleton) {
    if (force && sources.size() > 1) {
      if (!limits.fits(mergedBytes, mergedDocs)) {
        LOG_WARN("Force merge builds a segment of {} live docs and about {} live bytes, over the collection's merge caps ({} docs, {} bytes; 0 is unlimited)",
                 mergedDocs, mergedBytes, limits.maxMergedSegmentDocs, limits.maxMergedSegmentBytes);
      }
      if (workingSetLimit > 0 && workingSet > workingSetLimit) {
        LOG_WARN("Force merge has an estimated per-field working set of {} bytes, over {}", workingSet, workingSetLimit);
      }
    }
    if (sources.size() < 2 && !singleton) sources.clear();
    std::ranges::sort(sources, {}, [](const MergeSource& source) { return source.seg->segId; });
    return std::move(sources);
  }
};

std::vector<IndexWriter::MergeSource> IndexWriter::_admitForceMergeLocked(
    std::unique_lock<TimedMutex>& lock, bool& retire, std::span<SegInfo* const> segs, bool pack) {
  if (segs.empty()) return {};
  auto selection = _collectMergeCandidatesLocked(segs);
  _resolveLiveContributions(lock, retire, selection);
  // Check persisted types, then string layouts, then vector dimensions.
  for (const auto& field : selection.fields) {
    if (!field.incompatibleType.empty())
      requireCompatibleType(field.key.second, field.signature, field.incompatibleType);
  }
  for (const auto& field : selection.fields) {
    if (field.layoutConflict && FieldType::storage(field.signature.type) == FieldType::Storage::TERMS)
      throw mixedStringStorage(field.key.second);
  }
  for (const auto& field : selection.fields) {
    if (field.vectorDimensionConflict) throw mixedVectorDimensions(field.key.second);
  }

  std::vector<const MergeCandidate*> best;
  size_t bestAgreement = 0;
  selection.forEachGroup(*getSchema(), [&](const auto& group, size_t agreement) {
    if (std::pair(group.size(), agreement) > std::pair(best.size(), bestAgreement)) {
      best = group;
      bestAgreement = agreement;
    }
  });
  MergeAdmission admission(*this, best.size(), selection.fields.size(), _mergeLimitsLocked(), _mergeWorkingSetLimit(), !pack);
  for (const auto* candidate : best) {
    if (admission.offer(*candidate) == MergeAdmission::Result::STOPPED) break;
  }
  return admission.finish(segs.size() == 1 && !pack);
}

std::vector<IndexWriter::MergeSource> IndexWriter::_selectPackingMergeLocked(
    std::unique_lock<TimedMutex>& lock, size_t target, bool& retire, std::vector<uint64_t>& attempted) {
  // First fit in segId order, stopping before the first segment that would
  // carry the output past a cap, as a policy merge does. Any two non-terminal
  // segments fit together, so a run stops only once it holds over half a cap:
  // the output is terminal, and the steps end with at most one non-terminal
  // segment left. Later starts cover runs the working-set gate cuts short.
  // Admission can release the lock, so each start reads segInfos afresh.
  std::optional<uint64_t> after;
  for (;;) {
    // Each step can be a cap-sized merge: a closing writer does not start another.
    if (isClosed()) throw IndexWriterClosedError("Writer closed during force merge selection");
    std::vector<SegInfo*> live;
    for (const auto& [id, seg] : segInfos) if (seg->liveDocs) live.push_back(seg.get());
    if (live.size() <= target) return {};
    // One merge never needs more sources than it takes to reach the target.
    const size_t maxRun = live.size() - target + 1;
    const MergeLimits limits = _mergeLimitsLocked();
    std::erase_if(live, [&](const SegInfo* seg) {
      return limits.terminal(seg->liveMergeBytes(), seg->liveDocs) || (after && seg->segId <= *after);
    });
    if (live.size() < 2) return {};
    std::ranges::sort(live, {}, &SegInfo::segId);
    std::vector<SegInfo*> run{live.front()};
    uint64_t bytes = live.front()->liveMergeBytes();
    int64_t docs = live.front()->liveDocs;
    for (size_t i = 1; i < live.size() && run.size() < maxRun; i++) {
      uint64_t nextBytes = bytes + live[i]->liveMergeBytes();
      int64_t nextDocs = docs + live[i]->liveDocs;
      if (!limits.fits(nextBytes, nextDocs)) break;
      bytes = nextBytes;
      docs = nextDocs;
      run.push_back(live[i]);
    }
    after = live.front()->segId;
    if (run.size() < 2) continue;
    attempted.clear();
    for (auto* seg : run) attempted.push_back(seg->segId);
    auto sources = _admitForceMergeLocked(lock, retire, run, true);
    if (sources.size() >= 2) return sources;
  }
}

void IndexWriter::admitStage(MergeStage& stage, std::span<const MergeSource> sources) {
  uint64_t bytes = 0;
  for (const auto& source : sources) {
    source.core->forEachBaseFile([&](uint32_t, uint64_t size) {
      if (size > UINT64_MAX - bytes) throw SegmentCorruptError("merge staging input size overflow");
      bytes += size;
    });
  }
  stage.admit(bytes);
}

IndexWriter::PolicyMergeSelection IndexWriter::_admitPolicyProposalLocked(
    std::unique_lock<TimedMutex>& lock, bool& retire, std::span<SegInfo* const> segs,
    SelectionFailures& skipped, MergeStage& stage, bool reclaim, const MergeSourceSet** blockedInputs) {
  const bool singleton = segs.size() == 1 || reclaim;
  MergeSourceSet proposal;
  for (auto* seg : segs) proposal.emplace_back(seg->segId, seg->liveGen);
  std::ranges::sort(proposal);
  if ((!singleton && std::ranges::contains(skipped.noCompatiblePair, proposal)) ||
      std::ranges::contains(skipped.proposals, proposal)) return {};

  auto schema = getSchema();
  const MergeLimits limits = _mergeLimitsLocked();
  int64_t workingSetLimit = _mergeWorkingSetLimit();
  auto blocked = [&](const StalledMerge& stall) {
    return !stall.proposal && (!stall.order || (schema->indexSort && *schema->indexSort == *stall.order)) &&
           skipped.blockedBy(stall);
  };
  auto identity = [](SegInfo* seg) { return std::pair{seg->segId, seg->liveGen}; };
  for (const auto& stall : stalledMerges) {
    // A proposal stall parks this exact proposal. A vote names the stalled set
    // this proposal admitted under the same schema and limits.
    bool hit = stall.proposal ? stall.sources == proposal
        : !reclaim && stall.voteSchema.lock() == schema && stall.voteLimits == limits &&
          stall.voteWorkingSetLimit == workingSetLimit && std::ranges::equal(segs, stall.votedProposal, {}, identity) &&
          blocked(stall);
    if (!hit) continue;
    if (blockedInputs) *blockedInputs = &stall.sources;
    Signal::emit("mergeStalledInputs", this);
    return {};
  }

  bool noCompatiblePair = !singleton;
  bool canMemoize = !reclaim;
  StalledMerge* stalledOutcome = nullptr;
  // Reported only on the clean exit: a failure below can add stalls.
  const StalledMerge* firstStall = nullptr;
  try {
    auto selection = _collectMergeCandidatesLocked(segs);
    _resolveLiveContributions(lock, retire, selection);
    workingSetLimit = _mergeWorkingSetLimit();
    auto candidates = std::span(selection.candidates);
    const bool disputed = !selection.fields.empty();
    size_t starts = singleton ? 1 : candidates.size() - 1;
    for (size_t seed = 0; seed < starts; ++seed) {
      auto suffix = candidates.subspan(seed);
      MergeAdmission admission(*this, suffix.size(), selection.fields.size(), limits, workingSetLimit);
      bool seeded = admission.offer(suffix.front()) == MergeAdmission::Result::ADMITTED;
      if (reclaim && !seeded) return {};
      for (const auto& candidate : suffix.subspan(1)) {
        if (admission.offer(candidate) == MergeAdmission::Result::STOPPED) break;
      }
      // Cache structural incompatibility only if every seed entered and
      // every offer after it was incompatible, regardless of resource gates.
      noCompatiblePair &= seeded && !admission.sawCompatiblePair;
      auto sources = admission.finish(singleton);
      if (sources.empty()) continue;

      MergeSourceSet admitted;
      for (const auto& source : sources) admitted.emplace_back(source.seg->segId, source.initial.gen);
      if (std::ranges::contains(skipped.reads, admitted)) {
        canMemoize = false;
        if (!disputed) break;
        continue;
      }
      auto stall = std::ranges::find_if(stalledMerges, [&](const auto& entry) {
        return entry.sources == admitted && blocked(entry);
      });
      if (stall != stalledMerges.end()) {
        canMemoize &= !stalledOutcome || stalledOutcome->sources == admitted;
        stalledOutcome = &*stall;
        if (!firstStall) firstStall = &*stall;
        Signal::emit("mergeStalledInputs", this);
        if (!disputed) break;
        continue;
      }
      if (stage.enabled()) {
        admitStage(stage, sources);
        if (stage.busy()) {
          // Like a read skip: the set runs once staging space frees.
          stage.defer();
          skipped.reads.push_back(std::move(admitted));
          skipped.retryAtCutoff = true;
          canMemoize = false;
          if (!disputed) break;
          continue;
        }
      }
      // The failure tail can install a stall after releasing its source marks.
      stalledMerges.reserve(stalledMerges.size() + 1);
      return {std::move(sources), std::move(admitted), singleton && !reclaim, reclaim};
    }
  } catch (const MergeSelectionChanged&) {
    throw;
  } catch (const IndexWriterClosedError&) {
    throw;
  } catch (...) {
    auto error = std::current_exception();
    auto kind = classifyMergeFailure(error);
    if (kind == MergeFailureKind::STORE_RETRY) std::rethrow_exception(error); // The merge worker holds automatic merges.
    MetricWork failed(*metrics, MetricStage::MERGE);
    failed.failed = true;
    auto& failure = lastMergeFailure.emplace();
    for (auto* seg : segs) failure.sourceSegIds.push_back(seg->segId);
    failure.phase = "admit_sources";
    try {
      std::rethrow_exception(error);
    } catch (const std::exception& e) {
      failure.exceptionType = typeid(e).name();
      failure.message = e.what();
      LOG_ERROR("Could not admit merge starting at segment {}: {}", proposal.front().first, e.what());
      if (auto* limit = dynamic_cast<const MergeBudgetLimit*>(&e)) {
        ScratchBackoff parked{std::nullopt, DeadlineScheduler::Clock::time_point::max(), limit->required, {}};
        stalledMerges.emplace_back(std::move(proposal), true, getSchema()->indexSort, parked);
        return {};
      }
      if (auto* busy = dynamic_cast<const MergeBudgetBusy*>(&e)) {
        skipped.proposals.push_back(proposal);
        if (!skipped.minimumFree || busy->minimum < skipped.minimumFree) {
          skipped.minimumFree = busy->minimum;
          skipped.capacityDemand = busy->demand;
          skipped.capacitySources = std::move(proposal);
          skipped.capacityOrder = getSchema()->indexSort;
        }
        return {};
      }
    } catch (...) {
      failure.exceptionType = failure.message = "unknown";
      LOG_ERROR("Unknown failure admitting merge starting at segment {}", proposal.front().first);
    }
    if (kind == MergeFailureKind::RETRY) {
      skipped.proposals.push_back(std::move(proposal));
      skipped.retryAtCutoff = true;
      return {};
    }
    stalledMerges.emplace_back(std::move(proposal), true, nullptr);
    return {};
  }
  if (noCompatiblePair) skipped.noCompatiblePair.push_back(std::move(proposal));
  if (blockedInputs && firstStall) *blockedInputs = &firstStall->sources;
  if (canMemoize && stalledOutcome) {
    stalledOutcome->votedProposal.clear();
    for (auto* seg : segs) stalledOutcome->votedProposal.push_back(identity(seg));
    stalledOutcome->voteSchema = schema;
    stalledOutcome->voteLimits = limits;
    stalledOutcome->voteWorkingSetLimit = workingSetLimit;
  }
  return {};
}

bool IndexWriter::_reapAffordableMergeStallsLocked() {
  bool reaped = false;
  for (;;) {
    int64_t required = 0;
    for (const auto& stalled : stalledMerges) {
      if (stalled.scratch && stalled.scratch->requiredLimit &&
          (!required || required > stalled.scratch->requiredLimit)) required = stalled.scratch->requiredLimit;
    }
    auto cap = parkedPlans ? parkedPlans.watchLimit(required) : indexRamBudget->totalBytes();
    if (!required || (cap && cap < required)) return reaped;
    reaped |= std::erase_if(stalledMerges, [&](const auto& stalled) {
      return stalled.scratch && stalled.scratch->requiredLimit && (!cap || cap >= stalled.scratch->requiredLimit);
    }) != 0;
  }
}

std::optional<IndexWriter::PolicyMergeSelection> IndexWriter::_selectOrdinaryMergeLocked(std::unique_lock<TimedMutex>& lock, bool& retire,
                                                                                          SelectionFailures& skipped, MergeStage& stage,
                                                                                          bool idle) {
  std::erase_if(stalledMerges, [&](const StalledMerge& stalled) {
    if (stalled.scratch && stalled.scratch->policyGeneration &&
        *stalled.scratch->policyGeneration != policyInputsGeneration) return true;
    return std::ranges::any_of(stalled.sources, [&](const auto& source) {
      const auto& [id, liveGen] = source;
      auto it = segInfos.find(id);
      return it == segInfos.end() || it->second->liveDocs == 0 || it->second->liveGen != liveGen;
    });
  });
  _reapAffordableMergeStallsLocked();

  std::vector<SegInfo*> live;
  live.reserve(segInfos.size());
  for (auto& [segId, seg] : segInfos) {
    unused(segId);
    live.push_back(seg.get());
  }
  std::ranges::sort(live, {}, &SegInfo::segId);
  auto& policy = _mergePolicyLocked();
  const MergeLimits& limits = activeMergePolicy.limits;
  std::vector<PolicySegmentSummary> summaries;
  summaries.reserve(live.size());
  std::vector<MergeSegment> segments;
  segments.reserve(live.size());
  for (SegInfo* seg : live) {
    summaries.emplace_back(*this, *seg);
    segments.push_back(mergeSegmentOf(*seg, summaries.back(), limits));
  }

  const auto generation = policyInputsGeneration;
  for (;;) {
    std::vector<MergeSpec> merges;
    try {
      Signal::emit(idle ? "idleMergePolicyCall" : "mergePolicyCall", this);
      merges = idle ? policy.findIdleMerges(segments) : policy.findMerges(segments);
    } catch (const std::exception& e) {
      auto error = std::current_exception();
      auto kind = classifyMergeFailure(error);
      if (kind == MergeFailureKind::STORE_RETRY) throw;
      skipped.retryAtCutoff |= kind == MergeFailureKind::RETRY;
      LOG_ERROR("Merge policy failed to choose merges: {}", e.what());
      return {};
    } catch (...) {
      auto error = std::current_exception();
      if (classifyMergeFailure(error) == MergeFailureKind::STORE_RETRY) throw;
      LOG_ERROR("Merge policy failed to choose merges: unknown exception");
      return {};
    }

    std::vector<uint64_t> blocked;
    for (const auto& spec : merges) {
      std::vector<SegInfo*> candidates;
      candidates.reserve(std::min(spec.size(), segments.size()));
      for (uint64_t id : spec) {
        auto it = segInfos.find(id);
        if (it == segInfos.end()) continue;
        if (segments.size() != live.size() && !std::ranges::binary_search(segments, id, {}, &MergeSegment::segId)) continue;
        auto* seg = it->second.get();
        if (seg->liveDocs && !seg->merging && !std::ranges::contains(candidates, seg)) candidates.push_back(seg);
      }
      if (candidates.size() < 2) continue;
      const MergeSourceSet* stall = nullptr;
      auto admitted = _admitPolicyProposalLocked(lock, retire, candidates, skipped, stage, false, blocked.empty() ? &stall : nullptr);
      if (!admitted.segments.empty()) return admitted;
      // Later admission can change stalledMerges. Copy the first blocker's IDs now.
      if (stall) {
        blocked.reserve(stall->size());
        for (const auto& source : *stall) blocked.push_back(source.first);
      }
    }
    // A flush can join our counted opportunity while merge membership is read.
    if (generation != policyInputsGeneration) throw MergeSelectionChanged{};
    if (blocked.empty()) return PolicyMergeSelection{};
    // Each replan removes a different stalled set from this policy view.
    std::erase_if(segments, [&](const MergeSegment& seg) {
      return std::ranges::contains(blocked, seg.segId);
    });
    if (segments.size() < 2) return PolicyMergeSelection{};
  }
}

IndexSortEligibility IndexWriter::inspectIndexSort(SegInfo& seg, const SegInfo::LiveRecord& live, const IndexSortPtr& keys,
                                                  SegmentCore& core, const LiveDocs* captured) {
  const auto& cached = seg.sortInspection;
  if (cached && cached->liveGen == live.gen && (cached->keys == keys || *cached->keys == *keys)) return cached->result;
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  std::optional<IndexRamBudget::Guard> inspectionRam;
  std::shared_ptr<LiveDocs> loaded;
  auto membership = [&]() -> const LiveDocs& {
    if (!captured) {
      assert(live.gen);
      Signal::emit("inspectLiveBitmap", this);
      inspectionRam = indexRamBudget->tryAcquireGuard(sizeof(LiveDocs) + FixedBitSet::sizeInWords(seg.maxDoc) * sizeof(uint64_t));
      if (!inspectionRam) throw ResourceExhaustedError("insufficient RAM to inspect index sort eligibility", "index_sort_inspection_budget");
      loaded = loadLiveDocs(seg, live);
      if (!loaded) throw std::runtime_error("missing pinned live generation for index sort inspection");
      captured = loaded.get();
    }
    return *captured;
  };
  auto result = classifyIndexSort(core, live.numLive, *keys, membership);
  seg.sortInspection.emplace(live.gen, keys, result);
  return result;
}

std::optional<bool> IndexWriter::inspectSortCandidate(std::unique_lock<TimedMutex>& lock, SegInfo& seg,
                                                       const IndexSortPtr& keys, bool& retire) {
  const auto live = seg.liveRecord();
  const auto achieved = seg.sort;
  if (achieved && achieved->startsWith(keys->keys)) return false;
  ++seg.preparationPins;
  // The serial merge worker owns this file pin, both here and in swap diff.
  assert(seg.mergeDiffLiveGen == -1);
  seg.mergeDiffLiveGen = (int64_t)live.gen;
  auto release = scope_guard([&] {
    if (!lock.owns_lock()) lock.lock();
    seg.mergeDiffLiveGen = -1;
    --seg.preparationPins;
    retire |= seg.liveGen != live.gen || !segInfos.contains(seg.segId);
  });
  lock.unlock();
  Signal::emit("inspectSortCandidate", this, &seg, (void*)live.gen);
  auto core = cacheSegmentCore(seg);
  auto result = inspectIndexSort(seg, live, keys, *core, nullptr);
  auto prefix = std::span(keys->keys).first(result.prefix);
  bool eligible = !prefix.empty() && (!achieved || !achieved->startsWith(prefix));
  lock.lock();
  auto current = getSchema()->indexSort;
  if (!segInfos.contains(seg.segId) || seg.liveGen != live.gen || !current || *current != *keys) return {};
  return eligible;
}

bool IndexWriter::_sortPassQuietLocked() {
  int64_t ms = sortPassIdleMs.load();
  if (ms < 0 || !getSchema()->indexSort) return false;
  if (!busyInverters.empty() || !flushingInverters.empty()) {
    sortWaitingForInverters = true;
    return false;
  }
  sortWaitingForInverters = false;
  auto due = lastFlush + std::chrono::milliseconds(ms);
  if (due <= DeadlineScheduler::Clock::now()) return true;
  DeadlineScheduler::global().arm(sortPassSlot, due);
  return false;
}

bool IndexWriter::_idleMergeQuietLocked() {
  int64_t ms = _mergeLimitsLocked().idleMergeAfterMs;
  if (ms <= 0 || segInfos.size() < 2) return false;
  // Before the quiet time is up the timer asks again, whatever the inverters
  // do: asking for a wake at their drain would add a merge check per flush to
  // every collection that is being written.
  auto due = std::max(lastFlush, lastIdleMerge) + std::chrono::milliseconds(ms);
  if (due > DeadlineScheduler::Clock::now()) {
    DeadlineScheduler::global().arm(sortPassSlot, due);
    return false;
  }
  if (!busyInverters.empty() || !flushingInverters.empty()) {
    sortWaitingForInverters = true;
    return false;
  }
  return true;
}

void IndexWriter::_wakeQuietSortLocked() {
  if (sortWaitingForInverters && busyInverters.empty() && flushingInverters.empty()) {
    sortWaitingForInverters = false;
    _requestMergeCheckLocked();
  }
}

IndexWriter::PolicyMergeSelection IndexWriter::selectPolicyMerge(std::unique_lock<TimedMutex>& lock, bool& retire,
                                                               SelectionFailures& skipped, MergeStage& stage) {
  // A second counted message on this serial node is a force awaiting its
  // physical turn. A force that only owns publication no longer blocks us.
  auto maySelect = [&] {
    return automaticMerges && !isClosed() && !_forceMergePendingLocked() && outstandingMerges == 1;
  };
  if (!maySelect() || segInfos.empty()) return {};
  // Every automatic merge waits out a store outage: each would fail the same way after paying
  // for staging and a rebuild. Flushes, budget changes and stale timers also wake selection.
  if (DeadlineScheduler::Clock::now() < storeRetryDue) {
    DeadlineScheduler::global().arm(sortPassSlot, storeRetryDue);
    return {};
  }
  skipped.scratchWake = DeadlineScheduler::Clock::time_point::max();
  auto ordinary = _selectOrdinaryMergeLocked(lock, retire, skipped, stage);
  if (!ordinary || !ordinary->segments.empty()) return std::move(ordinary).value_or(PolicyMergeSelection{});
  // No policy merge is due: rewrite segments the policy no longer merges if
  // enough of them is deleted. Even one source: rewriting it drops its deletes.
  const auto generation = policyInputsGeneration;
  if (auto reclaim = _selectReclaimMergeLocked(); !reclaim.empty()) {
    auto admitted = _admitPolicyProposalLocked(lock, retire, reclaim, skipped, stage, true);
    if (!admitted.segments.empty()) return admitted;
    if (generation != policyInputsGeneration) throw MergeSelectionChanged{};
    if (!maySelect()) return {};
  }
  // The collection went quiet: merge what ordinary merges leave waiting for
  // peers that are not coming, one idle merge per quiet period.
  if (_idleMergeQuietLocked()) {
    auto idle = _selectOrdinaryMergeLocked(lock, retire, skipped, stage, true);
    if (!idle) return {};
    if (!idle->segments.empty()) {
      lastIdleMerge = DeadlineScheduler::Clock::now();
      return std::move(*idle);
    }
    if (!maySelect()) return {};
  }
  while (_sortPassQuietLocked()) {
    const auto keys = getSchema()->indexSort;
    std::vector<std::pair<int32_t, uint64_t>> candidates;
    for (const auto& [id, seg] : segInfos) {
      if (!seg->merging && seg->liveDocs && !std::ranges::contains(skipped.probes, id, &SelectionFailures::Probe::id) &&
          !std::ranges::any_of(stalledMerges, [&](const StalledMerge& stall) {
            return stall.sources.size() == 1 && stall.sources.front() == std::pair{id, seg->liveGen} && skipped.blockedBy(stall);
          })) {
        candidates.emplace_back(-seg->liveDocs, id);
      }
    }
    std::ranges::sort(candidates);
    bool changed = false;
    for (auto [priority, id] : candidates) {
      auto* seg = segInfos.at(id).get();
      auto generation = policyInputsGeneration;
      auto liveGen = seg->liveGen;
      std::optional<bool> eligible = false; // a failed read skips this candidate
      try {
        eligible = inspectSortCandidate(lock, *seg, keys, retire);
      } catch (...) {
        auto error = std::current_exception();
        auto kind = classifyMergeFailure(error, MergeReadOrigin::INPUT);
        if (kind == MergeFailureKind::STORE_RETRY) std::rethrow_exception(error);
        try { std::rethrow_exception(error); }
        catch (const std::exception& e) { LOG_WARN("Sort inspection failed for segment {}: {}", id, e.what()); }
        catch (...) { LOG_WARN("Sort inspection failed for segment {}: unknown exception", id); }
        if (kind == MergeFailureKind::RETRY) {
          skipped.probes.push_back({id, true});
        } else {
          auto order = kind == MergeFailureKind::CACHE_LIMIT ? keys : nullptr;
          auto current = getSchema()->indexSort;
          if (!order || (current && *current == *order))
            stalledMerges.emplace_back(MergeSourceSet{{id, liveGen}}, false, std::move(order));
        }
      }
      if (!maySelect()) return {};
      changed = generation != policyInputsGeneration;
      // Restart from current policy inputs and keys. The caller bounds reselection.
      if (changed) throw MergeSelectionChanged{};
      if (!_sortPassQuietLocked()) return {};
      if (eligible.value_or(false)) {
        Signal::emit("admitSortCandidate", this, (void*)id);
        auto admitted = _admitPolicyProposalLocked(lock, retire, std::span(&seg, 1), skipped, stage);
        if (!admitted.segments.empty()) return admitted;
      }
      if (!eligible) {
        changed = true;
        break;
      }
    }
    if (!changed) return {};
  }
  return {};
}

std::vector<SegInfo*> IndexWriter::selectForceMerge(std::unique_lock<TimedMutex>& lock, size_t target, bool& retire) {
  for (;;) {
    std::vector<SegInfo*> segs;
    for (const auto& [id, seg] : segInfos) if (seg->liveDocs) segs.push_back(seg.get());
    if (segs.size() > target) {
      std::ranges::sort(segs, {}, [](const SegInfo* seg) {
        return std::pair(seg->estimatedLiveMergeRows(), seg->segId);
      });
      segs.resize(segs.size() - target + 1);
      return segs;
    }
    if (target != 1 || segs.size() != 1) return {};
    auto* seg = segs.front();
    auto keys = getSchema()->indexSort;
    if (keys) {
      auto eligible = inspectSortCandidate(lock, *seg, keys, retire);
      if (isClosed()) throw IndexWriterClosedError("Writer closed during force merge selection");
      if (!eligible || (segInfos.size() > 1 && std::ranges::any_of(segInfos, [seg](const auto& entry) {
        return entry.second.get() != seg && entry.second->liveDocs > 0;
      }))) continue;
      if (*eligible) return segs;
    }
    return seg->liveDocs < seg->maxDoc ? segs : std::vector<SegInfo*>{};
  }
}

void IndexWriter::postDeadlineWake(WriterWake reason, DeadlineScheduler::Slot& slot) {
  try {
    if (!Signal::emit("rejectDeadlineWake", this, &slot) && wakeNode->try_put(reason)) return;
  } catch (const std::exception& e) {
    LOG_WARN("Deadline wake submission failed: {}", e.what());
  } catch (...) {
    LOG_WARN("Deadline wake submission failed: unknown exception");
  }
  // Firing disarms the slot. detach() excludes a rearm racing close.
  if (!isClosed() || (reason == WriterWake::PRESSURE && uploadAge.count() && !closed.load(std::memory_order_relaxed))) {
    DeadlineScheduler::global().arm(slot, DeadlineScheduler::Clock::now() + std::chrono::milliseconds(100));
  }
}

int32_t IndexWriter::_mergeLevelLocked(SegInfo& seg) {
  PolicySegmentSummary summary(*this, seg);
  auto& policy = _mergePolicyLocked();
  return policy.level(mergeSegmentOf(seg, summary, activeMergePolicy.limits));
}

std::vector<SegInfo*> IndexWriter::_selectReclaimMergeLocked() {
  const MergeLimits& limits = _mergeLimitsLocked();
  // A rewrite reads the whole segment: on a REMOTE directory that is a fetch
  // of cold data.
  // TODO: reclaim resident segments once the writer can tell which are.
  if (limits.deletesPctAllowed >= 100 || (dir.capabilities() & Directory::REMOTE) != 0) return {};
  std::vector<SegInfo*> live;
  live.reserve(segInfos.size());
  for (auto& [segId, seg] : segInfos) {
    unused(segId);
    if (seg->liveDocs > 0) live.push_back(seg.get());
  }
  std::ranges::sort(live, {}, &SegInfo::segId);
  struct Candidate {
    SegInfo* seg;
    MergeSegment view;
    bool eligible;
  };
  std::vector<PolicySegmentSummary> summaries;
  summaries.reserve(live.size());
  std::vector<Candidate> candidates;
  candidates.reserve(live.size());
  for (SegInfo* seg : live) {
    summaries.emplace_back(*this, *seg);
    MergeSegment view = mergeSegmentOf(*seg, summaries.back(), limits);
    int64_t deleted = (int64_t)view.maxDoc - view.liveDocs;
    // A segment that is not terminal drops its deletes in policy merges.
    bool eligible = view.terminal && !seg->merging && !reclaimFailedSegIds.contains(seg->segId)
        && deleted * 100 > (int64_t)limits.deletesPctAllowed * view.maxDoc;
    candidates.push_back({seg, view, eligible});
  }
  auto deadBytes = [](const MergeSegment& view) { return view.bytes - view.liveBytes(); };
  size_t best = candidates.size();
  for (size_t i = 0; i < candidates.size(); i++) {
    if (!candidates[i].eligible) continue;
    if (best == candidates.size() || deadBytes(candidates[i].view) > deadBytes(candidates[best].view)) best = i;
  }
  if (best == candidates.size()) return {};
  std::vector<SegInfo*> selected{candidates[best].seg};
  // Extend from the winner on both sides in segId order while the output fits.
  uint64_t bytes = candidates[best].view.liveBytes();
  int64_t docs = candidates[best].view.liveDocs;
  size_t lo = best, hi = best;
  auto tryJoin = [&](size_t i) {
    if (!candidates[i].eligible) return false;
    uint64_t nextBytes = bytes + candidates[i].view.liveBytes();
    int64_t nextDocs = docs + candidates[i].view.liveDocs;
    if (!limits.fits(nextBytes, nextDocs)) return false;
    bytes = nextBytes;
    docs = nextDocs;
    selected.push_back(candidates[i].seg);
    return true;
  };
  for (bool grew = true; grew;) {
    grew = false;
    if (lo > 0 && tryJoin(lo - 1)) { lo--; grew = true; }
    if (hi + 1 < candidates.size() && tryJoin(hi + 1)) { hi++; grew = true; }
  }
  return selected;
}

void IndexWriter::_armMergeRetryLocked() {
  if (isClosed()) return;
  try {
    DeadlineScheduler::global().arm(sortPassSlot, DeadlineScheduler::Clock::now() + std::chrono::milliseconds(100));
  } catch (const std::exception& e) {
    LOG_ERROR("Failed to arm merge retry: {}", e.what());
  }
}

void IndexWriter::_requestMergeCheckLocked() {
  if (!mergeSegmentsNode || isClosed() || outstandingMerges > 0 || _forceMergePendingLocked()) return;
  try {
    // A lone segment can still need a sort pass or a delete reclaim.
    if (!ordinaryLayoutDue && !idleLayoutDue && (segInfos.empty() || (segInfos.size() == 1 && (sortPassIdleMs.load() < 0 || !getSchema()->indexSort)
                                                                      && _selectReclaimMergeLocked().empty()))) return;
    auto msg = std::make_unique<PolicyMergeMessage>();
    if (_submitMergeLocked(msg.get())) {
      msg.release();
      return;
    }
  } catch (const std::exception& e) {
    LOG_ERROR("Policy merge submission failed: exception={}", e.what());
  } catch (...) {
    LOG_ERROR("Policy merge submission failed: unknown exception");
  }
  _armMergeRetryLocked();
}

// Returns true when the merge message itself should be completed by the merge
// node.  An accepted commit takes over that completion and calls it from done().
bool IndexWriter::submitMergeCommit(MergeMessage& msg, bool publishOnly) {
  try {
    auto commitMessage = std::make_unique<MergeCommitMessage>();
    commitMessage->commit = UpdateMessage::COMMIT;
    commitMessage->publishOnly = publishOnly;
    commitMessage->origMessage = &msg;
    Signal::emit("submitMergePublication", this, &msg);
    if (!submitUpdate(commitMessage.get())) throw std::runtime_error("merge publication submission rejected");
    commitMessage.release();
    return false;
  } catch (const std::exception& e) {
    if (msg.forcedBy) setForceMergeError(*msg.forcedBy, e.what());
    else msg.result.setException(e);
  } catch (...) {
    std::runtime_error error("unknown exception submitting merge publication");
    if (msg.forcedBy) setForceMergeError(*msg.forcedBy, error.what());
    else msg.result.setException(error);
  }
  if (!msg.forcedBy) finishLayoutPublication(msg.publishesIdleLayout, false);
  return true;
}

void IndexWriter::finishLayoutPublication(bool idleOnly, bool published) {
  std::lock_guard lock(indexMutex);
  layoutPublishing = false;
  if (!published && idleOnly && !idleReplacements.empty()) idleLayoutDue = true;
  if (!ordinaryLayoutDue && !idleLayoutDue) return;
  if (published) _requestMergeCheckLocked();
  else _armMergeRetryLocked();
}

void IndexWriter::setSchema(std::shared_ptr<Schema> schema) {
  updateSchema([schema = std::move(schema)](const Schema*) { return schema; });
}

std::shared_ptr<const CommitSnapshot> IndexWriter::updateSchema(
    std::function<std::shared_ptr<Schema>(const Schema*)> change, bool request) {
  std::unique_lock lock(publicationMutex);
  if (isClosed()) throw IndexWriterClosedError("index writer is closed");
  resolvePublicationLocked();
  if (request) checkAdmission();
  auto previous = getSchema();
  auto schema = change(previous.get());
  if (!schema) throw std::invalid_argument("Schema change returned no schema");
  auto before = previous->signatures(true);
  auto after = schema->signatures(true);
  bool scanVectorColumns = false;
  for (const auto& [name, signature] : after) {
    auto old = before.find(name);
    if (signature.vectorEncoding && (old == before.end() || !old->second.vectorEncoding
        || !vcodec::convertible(*old->second.vectorEncoding, *signature.vectorEncoding))) {
      scanVectorColumns = true;
    }
    if (old == before.end()) continue;
    auto* type = schema->getFieldTypePtr(name);
    auto oldUnit = old->second.properties.find("unit");
    auto newUnit = signature.properties.find("unit");
    if (oldUnit != old->second.properties.end() && newUnit != signature.properties.end()
        && oldUnit->second != newUnit->second) {
      throw SchemaError(std::format("Cannot change unit of existing date field '{}': {} -> {}",
          name, oldUnit->second, newUnit->second));
    }
    // Existing segments hold only the postings of an indexed string written
    // without a column, and ARRAY sequences cannot be rebuilt from those.
    auto oldColumn = old->second.properties.find("column");
    if (type && FieldType::storage(type->type()) == FieldType::Storage::TERMS && type->indexed()
        && type->hasColumn() && oldColumn != old->second.properties.end()
        && oldColumn->second == "false") {
      throw SchemaError(std::format(
          "Cannot add a column to existing indexed string field '{}'; reindex into a new field",
          name));
    }
  }
  if (!scanVectorColumns) {
    // Removing a vector definition can expose a different template.
    scanVectorColumns = std::ranges::any_of(before, [&](const auto& entry) {
      if (!entry.second.vectorEncoding) return false;
      auto next = after.find(entry.first);
      return next == after.end() || !next->second.vectorEncoding;
    });
  }
  // A plugin field whose new definition does not read what an earlier one
  // wrote changes only while no published segment holds its outputs.
  std::map<std::string, std::string, std::less<>> refusedPlugins;
  for (const auto& [name, identities] : previous->pluginIdentities) {
    const auto* plugin = schema->pluginField(name);
    if (!plugin || !plugin->registered) continue;
    for (const auto& identity : identities) {
      if (!plugin->registered->accepts(identity)) {
        refusedPlugins.emplace(name, identity.json() + " -> " + plugin->registered->identity.json());
        break;
      }
    }
  }
  std::pmr::monotonic_buffer_resource arena;
  api::IndexInfo info;
  if (!api::decode(info, api::copyToPaddedInput(*lastSnapshot.load()->bytes, arena), arena)) {
    throw std::runtime_error("Failed to decode published manifest");
  }
  if (scanVectorColumns || !refusedPlugins.empty()) {
    // Unpublished rows may retain their old encoding, and merge admission keeps the two sides apart.
    std::vector<SegInfo*> published;
    published.reserve(info.segments.size());
    {
      // publicationMutex keeps published segments alive even if a merge
      // moves them to segmentsToDelete after we release indexMutex.
      std::lock_guard indexLock(indexMutex);
      for (const auto& segment : info.segments) {
        if (auto it = segInfos.find(segment.seg_id); it != segInfos.end()) {
          published.push_back(it->second.get());
        } else {
          auto retired = std::ranges::find_if(segmentsToDelete,
              [&](const auto& seg) { return seg->segId == segment.seg_id; });
          if (retired == segmentsToDelete.end()) throw std::logic_error("Published segment has no writer state");
          published.push_back(retired->get());
        }
      }
    }
    for (auto* seg : published) {
      auto core = acquireSegmentCore(*seg);
      for (const auto& space : core->spaces()) {
        auto& reader = *core->spaceReader(space.path);
        for (int32_t ordinal = 0; ordinal < reader.numFields(); ++ordinal) {
          auto header = reader.fieldHeader(ordinal);
          std::string_view name(header.name);
          if (auto split = name.rfind("__"); !refusedPlugins.empty() && split != std::string_view::npos) {
            const auto* owner = previous->logicalOwner(name.substr(0, split));
            auto refused = owner && owner->plugin ? refusedPlugins.find(owner->name) : refusedPlugins.end();
            if (refused != refusedPlugins.end()) {
              throw SchemaError(std::format(
                  "Cannot change field type definition of field '{}' ({}): the type does not read the data "
                  "existing segments hold; reindex into a new field", owner->name, refused->second));
            }
          }
          if (!scanVectorColumns) continue;
          if (FieldType::storage(header.type) != FieldType::Storage::VECTOR || header.numValues == 0) continue;
          auto* type = dynamic_cast<const VectorFieldType*>(schema->getFieldTypePtr(name));
          if (!type) continue;
          const auto* record = reader.fieldInfo(ordinal);
          if (!record->bytesColumn()) continue;
          auto encoding = VectorReader::encodingOf(*record);
          if (!vcodec::convertible(encoding, type->encoding())) {
            auto* oldType = dynamic_cast<const VectorFieldType*>(previous->getFieldTypePtr(name));
            if (oldType && !vcodec::convertible(encoding, oldType->encoding())) continue;
            throw SchemaError(std::format(
                "Cannot change encoding of existing vector field '{}' between {} and {}; reindex into a new field",
                name, vcodec::name(encoding), vcodec::name(type->encoding())));
          }
        }
      }
    }
  }
  publish(info, arena, std::move(schema));
  auto published = lastSnapshot.load();
  lock.unlock();
  tryDeleteSegments();
  return published;
}

Inverter& IndexWriter::obtainInverter(uint64_t updateVersion, std::shared_ptr<Schema> pinned) {
  // Reuse the idle inverter with the lowest minVersion, so the oldest work fills
  // and flushes. A stable pick (map order) would leave the others idle, holding
  // their minVersion and the delete retention it implies indefinitely.
  Inverter* inverter = nullptr;
  std::lock_guard lock(indexMutex);
  auto current = getSchema();
  if (!pinned) pinned = current;
  for (auto it = idleInverters.begin(); it != idleInverters.end();) {
    auto* idle = (it++)->first;
    if (idle->schema != current) {
      if (!startIdleFlushLocked(*idle, IdleFlush::EXPLICIT)) {
        throw std::runtime_error("Segment flush node rejected a stale inverter");
      }
    } else if (idle->schema == pinned && (!inverter || idle->minVersion < inverter->minVersion)) {
      inverter = idle;
    }
  }
  if (!inverter) return newInverterLocked(updateVersion, std::move(pinned));
  inverter->updateVersions(updateVersion);
  auto it = idleInverters.find(inverter);
  busyInverters.emplace(inverter, std::move(it->second));
  idleInverters.erase(it);
  // Coercion context never leaks across update-message acquisitions. The
  // normal protobuf path immediately installs its request clock; custom/test
  // messages without one fall back to call-time DATE coercion.
  inverter->coerceContext = {};
  inverter->acquisitionMaxDoc = inverter->getMaxDoc();
  return *inverter;
}

Inverter& IndexWriter::newInverterLocked(uint64_t updateVersion, std::shared_ptr<Schema> schema) {
  auto newInverter = std::make_unique<Inverter>(
      dir, ++lastSegId, writerEpoch, std::move(schema), indexRamBudget,
      [this](std::string_view resource, const StoredChunkFormat& format) {
        return storedDictionaries.lookup(resource, format);
      });
  newInverter->storedFieldIds = [this](std::string_view spacePath, std::string_view resource) {
    return storedDictionaries.fieldIds(spacePath, resource);
  };
  newInverter->sourceSeq = &nextSourceSeq;
  newInverter->existingField = [this](std::string_view name) {
    auto reader = snapshots.readers.getReader();
    auto path = spaceParentPath(name);
    if (!path.empty()) reader = reader->view(path);
    return reader->hasPhysicalField(name);
  };
  newInverter->getPostingsWriter().idFilterOptions = idFilterOptions;
  Inverter& inverter = *newInverter;
  inverter.updateVersions(updateVersion);
  busyInverters.emplace(&inverter, std::move(newInverter));
  inverter.acquisitionMaxDoc = inverter.getMaxDoc();
  return inverter;
}


bool IndexWriter::admissionHeldFor(const UpdateMessage& msg) const {
  return msg.addsDocuments() && !isClosed() && indexRamBudget->admissionHeld();
}

bool IndexWriter::submitUpdate(UpdateMessage* msg) {
  msg->submitted = std::chrono::steady_clock::now();
  const std::lock_guard<std::mutex> lock(admissionMutex);
  if (heldUpdates.empty() && !admissionHeldFor(*msg)) return startUpdateNode->try_put(msg);
  heldUpdates.push_back(msg);
  heldUpdateCount.store(heldUpdates.size(), std::memory_order_seq_cst);
  ++heldUpdateTotal;
  metrics->add(MetricCounter::UPDATE_BATCHES_HELD, 1);
  // One line per stall, not per batch: the first batch held after none were.
  if (heldUpdates.size() == 1) {
    LOG_INFO("indexing RAM budget full: holding update batches until flushes drain; budget reserved {:.0f} of {:.0f}MiB, "
             "draining {:.0f}MiB",
             (double)std::max<int64_t>(0, indexRamBudget->reservedBytes()) / (1024.0 * 1024.0),
             (double)std::max<int64_t>(0, indexRamBudget->totalBytes()) / (1024.0 * 1024.0),
             (double)std::max<int64_t>(0, indexRamBudget->drainingBytesCount()) / (1024.0 * 1024.0));
  }
  // A release between the check above and the count store may have skipped
  // this writer (requestAdmission saw no held batch): look again.
  if (!admissionHeldFor(*heldUpdates.front())) requestAdmission();
  return true;
}

void IndexWriter::requestAdmission() noexcept {
  if (heldUpdateCount.load(std::memory_order_seq_cst) == 0) return;
  bool expected = false;
  if (!admissionQueued.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
  try {
    if (!admissionNode->try_put(tbb::flow::continue_msg{})) {
      admissionQueued.store(false, std::memory_order_release);
    }
  } catch (...) {
    admissionQueued.store(false, std::memory_order_release);
  }
}

// Moves held batches into the graph, in order, until the head is a document
// batch the budget still holds.
void IndexWriter::admitHeldUpdates() {
  // Clear at entry, as pressureCheckBody does: a release during this pass
  // queues one more.
  admissionQueued.store(false, std::memory_order_release);
  std::vector<UpdateMessage*> rejected;
  {
    const std::lock_guard<std::mutex> lock(admissionMutex);
    while (!heldUpdates.empty()) {
      UpdateMessage* msg = heldUpdates.front();
      if (admissionHeldFor(*msg)) break;
      heldUpdates.pop_front();
      uint64_t waited = nanosSince(msg->submitted) / 1000;
      heldUpdateMaxWaitMicros = std::max(heldUpdateMaxWaitMicros, waited);
      metrics->add(MetricCounter::UPDATE_HELD_MICROS, waited);
      bool accepted = false;
      try {
        accepted = startUpdateNode->try_put(msg);
      } catch (...) {
      }
      if (!accepted) rejected.push_back(msg);
    }
    heldUpdateCount.store(heldUpdates.size(), std::memory_order_seq_cst);
  }
  for (auto* msg : rejected) {
    msg->result.setException(std::runtime_error("update was not admitted"));
    msg->done(*this);
  }
}

void IndexWriter::requestPressureCheck() noexcept {
  bool expected = false;
  if (!pressureCheckQueued.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    return;
  }
  postDeadlineWake(WriterWake::PRESSURE, completionReclaimSlot);
}

void IndexWriter::pressureCheckBody() {
  // Clear at entry: a notification concurrent with this check queues one more
  // pass, while a notification before entry is covered by this pass.  This is
  // the coalescing boundary that avoids both lost wakeups and self-requeue loops
  // when this writer has no eligible victim.
  pressureCheckQueued.store(false, std::memory_order_release);
  if (isClosed()) {
    if (uploadAge.count() && failed.load(std::memory_order_acquire)) {
      // Aborting uploads can wait. Destroy the fenced writer's idle files outside indexMutex.
      {
        Inverters discarded;
        const std::lock_guard lock(indexMutex);
        discarded.swap(idleInverters);
      }
      Signal::emit("fencedIdleInvertersDiscarded", this);
    }
    return;
  }

  const std::lock_guard lock(indexMutex);
  if (uploadAge.count()) {
    using Clock = DeadlineScheduler::Clock;
    auto now = Clock::now();
    auto next = Clock::time_point::max();
    for (auto it = idleInverters.begin(); it != idleInverters.end();) {
      auto& inverter = *(it++)->second;
      next = std::min(next, reclaimUploadLocked(inverter, now));
    }
    if (next != Clock::time_point::max()) DeadlineScheduler::global().arm(completionReclaimSlot, next);
    Signal::emit("idleUploadReclaimScanned", this);
  }
  flushPinningInverterLocked();
  pressureShedIdleLocked();
}

DeadlineScheduler::Clock::time_point IndexWriter::reclaimUploadLocked(
    Inverter& inverter, DeadlineScheduler::Clock::time_point now) {
  using Clock = DeadlineScheduler::Clock;
  auto output = inverter.getPostingsWriter().pendingOutput();
  auto deadline = output.began ? *output.began + uploadAge : Clock::time_point::max();
  if (output.began) Signal::emit("idleUploadDeadline", this, &deadline);
  if (!output.error && now < deadline) return deadline;
  // Leave the error with its file for the flush to distinguish from a rejected request.
  startIdleFlushLocked(inverter, IdleFlush::AUTOMATIC);
  return Clock::time_point::max(); // Submission arms its own retry if needed.
}

// Caller holds indexMutex.  A pressure claim and the budget's global draining
// increment are one transaction, so concurrent writers may all inspect local
// victims but only still-needed victims transition to flushing.
bool IndexWriter::startIdleFlushLocked(Inverter& inverter, IdleFlush mode) {
  using Clock = DeadlineScheduler::Clock;
  if (mode != IdleFlush::EXPLICIT && automaticFlushRetry != Clock::time_point()) {
    if (Clock::now() < automaticFlushRetry) {
      DeadlineScheduler::global().arm(completionReclaimSlot, automaticFlushRetry);
      return false;
    }
    automaticFlushRetry = {};
  }
  if (mode == IdleFlush::PRESSURE) {
    if (!inverter.ramGuard.tryMarkDrainingForPressure((int64_t)inverter.retainedDeleteBytes())) return false;
  } else {
    inverter.ramGuard.markDraining((int64_t)inverter.retainedDeleteBytes());
  }

  std::exception_ptr error;
  try {
    if (queueFlushLocked(idleInverters, inverter)) return true;
  } catch (...) {
    error = std::current_exception();
  }
  automaticFlushRetry = Clock::now() + std::chrono::milliseconds(100);
  DeadlineScheduler::global().arm(completionReclaimSlot, automaticFlushRetry);
  // Clearing draining can itself wake pressure reclaim, so set the retry first.
  inverter.ramGuard.clearDraining();
  Signal::emit("automaticFlushRetry", this, &automaticFlushRetry);
  if (error && mode == IdleFlush::EXPLICIT) std::rethrow_exception(error);
  return false;
}

bool IndexWriter::queueFlushLocked(Inverters& source, Inverter& inverter, bool submit) {
  auto it = source.find(&inverter);
  assert(it != source.end());
  Signal::emit("beforeFlushQueueReserve", this, &inverter);
  auto [flushingIt, inserted] = flushingInverters.try_emplace(&inverter);
  assert(inserted);
  // Keep the source slot so a rejected submission restores ownership without allocating.
  flushingIt->second = std::move(it->second);
  bool accepted = false;
  auto restore = scope_guard([&] {
    if (accepted) return;
    it->second = std::move(flushingIt->second);
    flushingInverters.erase(flushingIt);
  });
  auto hook = &source == &idleInverters ? "rejectIdleFlushSubmission" : "rejectBusyFlushSubmission";
  accepted = !submit || (!Signal::emit(hook, this, &inverter) && segmentFlushNode->try_put(&inverter));
  if (accepted) source.erase(it);
  return accepted;
}

// Caller holds indexMutex. Largest-relief-first sheds inverters whose flush frees
// RAM at once before any whose RAM is mostly delete bytes, which outlive the
// flush as a packet. Pressure implies a finite budget, which runs delete passes,
// so that packet is retired once the frontier passes it. When no inverter offers
// immediate relief, the oldest at the floor is shed for that deferred relief: it
// pins the frontier, so a younger one's packet would wait for it anyway. Without
// this an id-heavy inverter grows to its own cap. The budget-side claim prevents
// broadcasts to multiple writers from over-shedding once the global pressure
// target is met.
//
// Pressure that only merge demand creates sheds an inverter only once it holds
// a fair share of half the pool (budget / (2 * this writer's active
// inverters)): the demand is waiting for merges that shrink the segment count,
// and a stream of floor-sized flushes would grow it faster than they can.
void IndexWriter::pressureShedIdleLocked() {
  if (!indexRamBudget->pressurePossible()) return;
  size_t floor = pressureFlushFloorBytes;
  if (!idleInverters.empty() && !indexRamBudget->needsImmediateRelief()) {
    size_t active = idleInverters.size() + busyInverters.size();
    floor = std::max(floor, (size_t)indexRamBudget->totalBytes() / (2 * active));
  }
  if (!idleInverters.empty() && busyInverters.empty() && indexRamBudget->needsCompletionSpace()) {
    auto quiet = lastIngest + std::chrono::milliseconds(100);
    if (DeadlineScheduler::Clock::now() >= quiet) floor = 1;
    else DeadlineScheduler::global().arm(completionReclaimSlot, quiet);
  }
  for (;;) {
    Inverter* victim = nullptr;
    Inverter* deferred = nullptr;
    size_t largestRelief = 0, deferredSize = 0;
    for (auto& entry : idleInverters) {
      Inverter* inverter = entry.first;
      // Releasing the guard returns this many bytes to the pool.
      size_t size = (size_t)inverter->ramGuard.size();
      size_t retained = inverter->retainedDeleteBytes();
      assert(size >= retained);
      size_t relief = size - retained;
      if (relief != 0 && relief >= floor) {
        if (relief > largestRelief) {
          victim = inverter;
          largestRelief = relief;
        }
      } else if (retained != 0 && size >= floor
                 && (!deferred || inverter->minDocVersion < deferred->minDocVersion
                     || (inverter->minDocVersion == deferred->minDocVersion && size > deferredSize))) {
        deferred = inverter;
        deferredSize = size;
      }
    }
    if (victim == nullptr) victim = deferred;
    size_t victimBytes = victim ? victim->memSize() : 0;
    if (victim == nullptr) return;
    if (!startIdleFlushLocked(*victim, IdleFlush::PRESSURE)) {
      if (indexRamBudget->needsCompletionSpace() && !isClosed())
        DeadlineScheduler::global().arm(completionReclaimSlot, DeadlineScheduler::Clock::now() + std::chrono::milliseconds(100));
      return;
    }
    INDEX_DEBUG("indexing RAM pressure, flushing idle inverter={}", *victim);
    LOG_LIMITED(LOG_INFO, "indexing RAM pressure: flushing an idle buffer of '{}' early ({:.1f}MiB); "
                "budget reserved {:.0f} of {:.0f}MiB, draining {:.0f}MiB, merge demand {:.0f}MiB", logName,
                logs::mib(victimBytes), logs::mib((uint64_t)std::max<int64_t>(0, indexRamBudget->reservedBytes())),
                logs::mib((uint64_t)std::max<int64_t>(0, indexRamBudget->totalBytes())),
                logs::mib((uint64_t)std::max<int64_t>(0, indexRamBudget->drainingBytesCount())),
                logs::mib((uint64_t)std::max<int64_t>(0, indexRamBudget->pendingMergeDemandBytes())));
  }
}

bool IndexWriter::releaseInverter(Inverter& inverter, bool flush, bool flushHere) {
  assert(flush || !flushHere);
  // The undo scope is the update message that held this inverter; marks must
  // not outlive the release.
  inverter.clearUndoLog();
  Signal::emit("beforeInverterRelease", this, &inverter);

  std::unique_ptr<Inverter> discarded;
  std::unique_lock lock(indexMutex);
  lastIngest = DeadlineScheduler::Clock::now();
  auto it = busyInverters.find(&inverter);
  if (it == busyInverters.end()) {
    LOG_ERROR("Inverter not found in busy list.");
    assert(false); // should never happen
  }
  if (failed.load(std::memory_order_acquire)) {
    // A stopped writer can run its idle sweep before this batch returns.
    discarded = std::move(it->second);
    busyInverters.erase(it);
    if (inverter.minDocVersion == minInverterDocVersion) minInverterDocVersion = minDocumentVersionLocked();
    if (auto* commit = inverter.commitInfo; commit && --commit->leftToFlush == 0) {
      _releaseToCommitSequencer(commit->updateMessage); // The commit body reports the fence.
    }
    return false;
  }

  // Resync this inverter's share of the global indexing RAM budget - once per
  // batch, not per doc. The
  // reservation is held until the inverter is destroyed (after flush), so
  // flushing inverters stay counted until their RAM is actually freed.
  inverter.ramGuard.forceResize((int64_t)inverter.memSize(), (int64_t)inverter.retainedDeleteBytes());
  if (inverter.getMaxDoc() > inverter.acquisitionMaxDoc) {
    inverter.minDocVersion = std::min(inverter.minDocVersion, inverter.currVersion);
    minInverterDocVersion = std::min(minInverterDocVersion, inverter.minDocVersion);
  }
  // A delete-only buffer flushes at the RAM cap or the id dictionary's locality
  // knee, whichever comes first: past the knee, larger packets buy no per-id
  // saving. Below the floor, the knee's sum over segments is not needed.
  if (!flush && inverter.commitInfo == nullptr && inverter.getMaxDoc() == 0
      && inverter.deleteCount() >= deleteOnlyFlushFloor
      && inverter.deleteCount() >= deleteOnlyFlushCapLocked()) {
    flush = true;
    deleteOnlyKneeFlushes++;
  }

  // Size-based auto-flush is driven by the caller (ProtoUpdateMessage::handle passes
  // flush=true at end of batch when inverter.shouldFlush() is true), not decided here:
  // the message handler owns the safe flush point (a closed undo scope). The global
  // budget check below only ever flushes idle inverters.

  // if this inverter is part of a commit, initiate a flush.
  if (inverter.commitInfo != nullptr || flush || inverter.schema != getSchema()) {
    if (inverter.commitInfo) {
      INDEX_DEBUG("inverter={} message={} triggering flush.", inverter,
                  (void*)inverter.commitInfo->updateMessage);
    } else {
      INDEX_DEBUG("inverter={} flush requested.", inverter);
    }
    inverter.ramGuard.markDraining((int64_t)inverter.retainedDeleteBytes());
    try {
      if (!queueFlushLocked(busyInverters, inverter, !flushHere)) {
        throw std::runtime_error("Segment flush node rejected a released inverter");
      }
    } catch (...) {
      auto error = std::current_exception();
      inverter.ramGuard.clearDraining();
      lock.unlock();
      // The busy slot still owns the buffer. Use the normal aborted-flush path
      // to fence lost work and return any attached commit hold.
      segmentFlushBody(inverter, error, flushHere);
      if (flushHere) std::rethrow_exception(error);
      return false;
    }
  }
  else {
    INDEX_DEBUG("releaseInverter: inverter={} adding back to idleInverters.", inverter);
    // return inverter to idle pool
    idleInverters.emplace(&inverter, std::move(it->second));
    busyInverters.erase(it);
    if (uploadAge.count()) {
      auto next = reclaimUploadLocked(inverter, lastIngest);
      if (next != DeadlineScheduler::Clock::time_point::max()) {
        DeadlineScheduler::global().arm(completionReclaimSlot, next);
      }
    }
    // Only the frontier holder going idle can make it worth flushing.
    if (inverter.minDocVersion == minInverterDocVersion) flushPinningInverterLocked();
  }

  // Re-evaluate even when raw reservations fit: pending merge demand may need
  // headroom.  Already-draining guards are discounted globally by the budget,
  // suppressing floor-sized respawn flushes while the current victims drain.
  pressureShedIdleLocked();
  _wakeQuietSortLocked();
  return true;
}


void IndexWriter::commit(std::function<void()>&& callback, UpdateMessage::CommitType commitType) {
  class UpdateMessageWithCallback : public UpdateMessage {
  public:
    std::function<void()> callback;

    void handle(IndexWriter& iw) override {
      unused(iw);
    }

    void done(IndexWriter& iw) override {
      unused(iw);
      std::unique_ptr<UpdateMessageWithCallback> self(this);
      callback();
    }
  };

  auto updateMessage = std::make_unique<UpdateMessageWithCallback>();
  updateMessage->commit = commitType;
  updateMessage->callback = std::move(callback);
  if (!submitUpdate(updateMessage.get())) {
    throw std::runtime_error("Commit admission failed");
  }
  updateMessage.release();
}


// Deferred-commit machinery, all under autoCommitMutex.  Deferred updates fall
// in two groups:
//  - pending: registered since the timer last fired, with the earliest of their
//    windows (autoCommitDeadline) and their highest version;
//  - fired: the highest version of the group the in-flight auto-commit was
//    fired for (0: none).
// Updates register on the serial graph entry (startUpdateBody), so a commit
// publishing at version V covers exactly the updates up to V: a publication
// clears each group it covers and leaves the other alone.  The scheduler slot
// is armed only while no auto-commit is in flight; the completion callback
// re-arms if pending data arrived meanwhile.  A commit slower than the window
// therefore degrades to back-to-back auto-commits, never a growing queue of
// them.
void IndexWriter::deferCommitWithin(int64_t withinMs, uint64_t updateVersion) {
  const auto now = DeadlineScheduler::Clock::now();
  // Saturate: a window past the clock's range would overflow the addition (UB,
  // typically wrapping the deadline into the past).  Stay below the slot's
  // time_point::max() disarmed sentinel.
  const int64_t maxMs = std::chrono::duration_cast<std::chrono::milliseconds>(
      DeadlineScheduler::Clock::time_point::max() - now).count() - 1000;
  auto due = now + std::chrono::milliseconds(std::min(withinMs, maxMs));
  bool arm;
  {
    const std::lock_guard<std::mutex> lock(autoCommitMutex);
    due = std::max(due, autoCommitRetryAt);
    // Reach the (process-global) scheduler only when this update TIGHTENED the
    // window: in a steady stream all carrying the same T, the first update
    // after each commit arms the timer and every later one is just this
    // writer-local lock + compare.
    const bool tightened = !autoCommitPending || due < autoCommitDeadline;
    if (tightened) autoCommitDeadline = due;
    autoCommitPending = true;
    autoCommitMaxVersion = updateVersion;  // monotonic: only the serial entry node calls this
    arm = tightened && !autoCommitInFlight;
    due = autoCommitDeadline;
  }
  // Arm outside the lock: the scheduler callback takes autoCommitMutex.  arm()
  // only tightens, so a racing stale arm can at worst fire early; the callback
  // re-checks the deadline and re-arms.
  if (arm) DeadlineScheduler::global().arm(autoCommitSlot, due);
}

// Called after a commit is durably published, with its watermark.  Clearing on
// publication (not graph entry) means a FAILED commit leaves its group in
// place: the auto-commit retries (paced by autoCommitFinished), and deferred
// data behind a failed explicit commit is still covered by its own timer.
void IndexWriter::deferredCommitPublished(uint64_t highestUpdateVersion) {
  const std::lock_guard<std::mutex> lock(autoCommitMutex);
  autoCommitRetryAt = {};
  if (autoCommitFiredVersion <= highestUpdateVersion) autoCommitFiredVersion = 0;
  // The slot may still fire at the stale deadline; the callback no-ops on
  // !autoCommitPending.
  if (autoCommitMaxVersion <= highestUpdateVersion) autoCommitPending = false;
}

// Runs on the DeadlineScheduler thread.
void IndexWriter::autoCommitTimerFired() {
  DeadlineScheduler::Clock::time_point rearm{};
  {
    const std::lock_guard<std::mutex> lock(autoCommitMutex);
    if (!autoCommitPending || autoCommitInFlight) return;
    if (DeadlineScheduler::Clock::now() < autoCommitDeadline) {
      rearm = autoCommitDeadline;  // spurious early fire (stale tighter arm)
    } else {
      autoCommitInFlight = true;
      autoCommitFiredVersion = autoCommitMaxVersion;
      autoCommitPending = false;
    }
  }
  if (rearm != DeadlineScheduler::Clock::time_point{}) {
    // Must not throw on the scheduler thread; the slot is already registered
    // here so arm() cannot allocate, but stay defensive.
    try {
      DeadlineScheduler::global().arm(autoCommitSlot, rearm);
    } catch (const std::exception& e) {
      LOG_ERROR("deferred-commit re-arm failed: {}", e.what());
    }
    return;
  }
  // Submit outside the lock: try_put may run startUpdateBody inline on this
  // thread, and that takes autoCommitMutex.  On a closed writer the message
  // is rejected at the graph entry and the callback still runs (with closed
  // observed true, so it will not re-arm).
  try {
    commit([this] { autoCommitFinished(); }, UpdateMessage::COMMIT);
  } catch (const std::exception& e) {
    LOG_ERROR("deferred auto-commit submit failed: {}", e.what());
    autoCommitFinished();
  }
}

void IndexWriter::autoCommitFinished() {
  bool arm = false;
  DeadlineScheduler::Clock::time_point due{};
  {
    const std::lock_guard<std::mutex> lock(autoCommitMutex);
    autoCommitInFlight = false;
    if (autoCommitFiredVersion) {
      // No publication covered the group this commit was fired for: it failed.
      // The group rejoins pending and retries in a second, and no window,
      // pending or still to come, fires sooner: a commit pipeline that keeps
      // failing is paced, not spun.
      autoCommitRetryAt = DeadlineScheduler::Clock::now() + std::chrono::seconds(1);
      autoCommitDeadline = autoCommitRetryAt;
      autoCommitMaxVersion = std::max(autoCommitMaxVersion, autoCommitFiredVersion);
      autoCommitFiredVersion = 0;
      autoCommitPending = true;
    }
    // Pending data that arrived while this commit ran keeps its own window,
    // which may already have passed: resume its timer exactly, firing at once
    // if due.
    if (autoCommitPending && !isClosed()) {
      arm = true;
      due = autoCommitDeadline;
    }
  }
  if (arm) {
    try {
      DeadlineScheduler::global().arm(autoCommitSlot, due);
    } catch (const std::exception& e) {
      LOG_ERROR("deferred-commit re-arm failed: {}", e.what());
    }
  }
}

std::optional<CommitId> IndexWriter::commit(UpdateMessage::CommitType commitType) {
  class BlockingUpdateMessage : public UpdateMessage {
  public:
    Blocker blocker;

    void handle(IndexWriter& iw) override {
      unused(iw);
    }

    void done(IndexWriter& iw) override {
      unused(iw);
      blocker.notify();
    }
  };

  // all stack allocated since we will be waiting for completion.
  BlockingUpdateMessage updateMessage;
  updateMessage.commit = commitType;

  INDEX_DEBUG("SYNC_COMMIT_START: msg={}", (void*)&updateMessage);
  if (!submitUpdate(&updateMessage)) {
    throw std::runtime_error("Commit admission failed");
  }

  updateMessage.blocker.wait();
  INDEX_DEBUG("SYNC_COMMIT_END: msg={}", (void*)&updateMessage);
  if (updateMessage.result.errored()) std::rethrow_exception(updateMessage.result.getError()->eptr);
  return updateMessage.resultingCommit;
}


void IndexWriter::completeUpdate(UpdateMessage& msg) {
  unpinPatches(msg);
  try {
    if (msg.result.ok() && failed.load(std::memory_order_acquire)) {
      setException(msg.result, std::make_exception_ptr(IndexWriterClosedError("index writer has failed")));
    }
    msg.done(*this);
  } catch (const std::exception& e) {
    try {
      LOG_ERROR("update completion threw: msg={} exception={}", (void*)&msg, e.what());
    } catch (...) {
    }
  } catch (...) {
    try {
      LOG_ERROR("update completion threw: msg={} unknown exception", (void*)&msg);
    } catch (...) {
    }
  }
}

void IndexWriter::initiateCommit(UpdateMessage& msg) {
  INDEX_DEBUG("initiateCommit: msg={} STARTING", (void*)&msg);
  auto emptyCommitInfo = std::make_unique<CommitInfo>();
  Signal::emit("initiateCommit", &msg);

  {
    const std::lock_guard lock(indexMutex);

    // Finish container growth before transferring commit state.  Once the
    // transfer starts, only graph admission can fail.
    if (!msg.publishOnly) {
      flushingInverters.reserve(flushingInverters.size() + idleInverters.size());
      if (msg.waitForMerges) {
        waitingForMerges.reserve(waitingForMerges.size() + 1);
      }
    }

    // A merge publication must not flush or consume state from later client
    // updates.  It only needs a fresh CommitInfo for generation assignment and
    // durable publication of the segment layout already in segInfos.
    if (msg.publishOnly) {
      msg.commitInfo = std::move(emptyCommitInfo);
      msg.commitInfo->updateMessage = &msg;
      msg.commitNum = commitNumber;
    if (msg.waitForMerges) Signal::emit("commitWaitingForMerges", &msg);
      _releaseToCommitSequencer(&msg);
      commitNumber++;
      return;
    }

    msg.commitInfo = std::move(emptyCommitInfo);
    auto& commitInfo = *msg.commitInfo;
    commitInfo.updateMessage = &msg; // set the update message that triggered this commit

    // Everything below hands pointers into msg to inverters and to the merge
    // waiter list.  The caller completes msg when this throws, which frees
    // commitInfo, so a failure must take those pointers back first: an
    // inverter already flushing then finishes as a plain flush, and the
    // waiter list no longer names a freed message.
    try {
      // Register with one hold for every merge already submitted but not tailed.
      // A later merge submission adds its own hold before entering the graph.
      if (msg.waitForMerges) {
        waitingForMerges.push_back(&msg);
        commitInfo.leftToFlush += (uint32_t)outstandingMerges;
      }

      // first look at any flushing inverters that are not marked for a commit yet
      // and mark them if necessary.
      for (auto it = flushingInverters.begin(); it != flushingInverters.end(); it++) {
        if (it->second->commitInfo == nullptr && it->second->minVersion <= msg.updateVersion) {
          INDEX_DEBUG("\tinitiateCommit: msg={} marking flushing inverter={} for commit", (void*)&msg,
                      *it->second.get());
          it->second->commitInfo = &commitInfo;
          commitInfo.leftToFlush++;
        }
      }

      // now look at all idle inverters and initiate a flush if necessary.
      for (auto it = idleInverters.begin(); it != idleInverters.end();) {
        auto current = it++;
        if (current->second->minVersion <= msg.updateVersion) {
          if (current->second->commitInfo == nullptr) {
            INDEX_DEBUG("\tinitiateCommit: msg={} marking idle inverter={} for commit", (void*)&msg,
                        *current->second.get());
            current->second->commitInfo = &commitInfo;
            commitInfo.leftToFlush++;
          }
          else {
            // this would be a bug since we should never have an idle inverter that is part of a commit.
            LOG_ERROR("Idle inverter is part of another commit.");
          }

          if (!startIdleFlushLocked(*current->second, IdleFlush::EXPLICIT)) {
            throw std::runtime_error("Segment flush node rejected a commit inverter");
          }
        }
      }

      // Any inverters that are busy should be marked so that when they are released they can be flushed.
      for (auto it = busyInverters.begin(); it != busyInverters.end(); it++) {
        if (it->second->commitInfo == nullptr && it->second->minVersion <= msg.updateVersion) {
          INDEX_DEBUG("\tinitiateCommit: msg={} marking busy inverter={} for commit", (void*)&msg,
                      *it->second.get());
          it->second->commitInfo = &commitInfo;
          commitInfo.leftToFlush++;
        }
      }

      INDEX_DEBUG("initiateCommit: msg={} leftToFlush={}", (void*)&msg, msg.commitInfo->leftToFlush);

      // updateFinishNode is serial and segment-flush completion needs indexMutex,
      // so this is the commit's single admission point.  No ordinal is consumed
      // until all state above is installed.  An immediate commit increments the
      // counter only after the sequencer accepts it.
      msg.commitNum = commitNumber;
      if (msg.waitForMerges) Signal::emit("commitWaitingForMerges", &msg);
      // Normally a commit would be kicked off by the last segment flushing.  But if there are no segments to flush,
      // we need to kick it off here.
      if (commitInfo.leftToFlush == 0) {
        _releaseToCommitSequencer(&msg);
      }
    } catch (...) {
      auto disown = [&](auto& inverters) {
        for (auto& entry : inverters) {
          if (entry.second->commitInfo == &commitInfo) entry.second->commitInfo = nullptr;
        }
      };
      disown(flushingInverters);
      disown(idleInverters);
      disown(busyInverters);
      std::erase(waitingForMerges, &msg);
      msg.commitInfo.reset();
      throw;
    }
    commitNumber++;
    // Flushes this commit started complete under indexMutex, so none can
    // reach the merge policy before the intent is visible.
    if (msg.maxSegments > 0) forceMergeIntents++;
  } // end mutex protected section
}

// Caller must hold indexMutex.
void IndexWriter::_releaseToCommitSequencer(UpdateMessage* msg) {
  if (!commitSequencerNode->try_put(msg)) {
    throw std::runtime_error("Commit sequencer rejected an admitted commit");
  }
  if (!msg->waitForMerges) return;

  auto it = std::find(waitingForMerges.begin(), waitingForMerges.end(), msg);
  if (it != waitingForMerges.end()) {
    waitingForMerges.erase(it);
  }
}

uint64_t IndexWriter::minDocumentVersionLocked() const {
  uint64_t minimum = UINT64_MAX;
  auto include = [&](const auto& inverters) {
    for (const auto& [inverter, _] : inverters) minimum = std::min(minimum, inverter->minDocVersion);
  };
  include(busyInverters);
  include(idleInverters);
  include(flushingInverters);
  return minimum;
}

// The delete frontier. A packet whose largest version V is at or below it has
// no live inverter holding a document born before V and no older request in
// flight. Completion is ordered: a request's documents are recorded under
// indexMutex at release before completedUpdateVersion can pass its version.
// Only request completion and flush registration raise the frontier, so
// passes are requested there; a release cannot, since it lowers
// minInverterDocVersion only to a request still in flight. Cached inputs are
// lowered eagerly and raised only by a recompute, so a stale one can delay a
// pass but never retire a packet early.
uint64_t IndexWriter::deleteFrontierLocked() const {
  return std::min({completedUpdateVersion, minInverterDocVersion, patchPinFloorLocked()});
}

uint64_t IndexWriter::deleteOnlyFlushCapLocked() const {
  uint64_t blocks = 0;
  for (const auto& [_, seg] : segInfos) {
    auto count = seg->idDictionaryBlocks.load();
    // Reopened segments and merge outputs without a finalized id dictionary
    // count slots until a reader supplies the exact count (including partial
    // blocks at partition boundaries).
    if (count == UINT64_MAX) count = ((uint64_t)seg->maxDoc + Postings::TERMS_BLOCK_SIZE - 1) / Postings::TERMS_BLOCK_SIZE;
    blocks += count;
  }
  return std::max(deleteOnlyFlushFloor, blocks);
}

// The oldest inverter holding documents pins the frontier; flush it once idle
// if the pending batches it holds back are at least its size. Releases of other
// inverters cannot make that true, so it is checked when a batch registers,
// when the holder goes idle, and on a pressure check.
void IndexWriter::flushPinningInverterLocked() noexcept {
  // Only a finite budget runs passes. A pin below completedUpdateVersion must
  // hold back a pending batch.
  if (indexRamBudget->totalBytes() == 0 || minInverterDocVersion >= completedUpdateVersion
      || pendingDeletes.between(minInverterDocVersion, completedUpdateVersion).empty()) return;
  Inverter* oldest = nullptr;
  uint64_t first = UINT64_MAX, next = completedUpdateVersion;
  auto include = [&](const auto& inverters) {
    for (const auto& [inverter, _] : inverters) {
      auto version = inverter->minDocVersion;
      if (version == UINT64_MAX) continue;
      if (version < first) {
        next = std::min(next, first);
        first = version;
        oldest = inverter;
      } else next = std::min(next, version);
    }
  };
  include(busyInverters);
  include(idleInverters);
  include(flushingInverters);
  if (!oldest || next <= first || !idleInverters.contains(oldest)) return;
  uint64_t released = 0;
  for (const auto& batch : pendingDeletes.between(first, next)) released += batch->memSize();
  try {
    if (released >= oldest->memSize() && startIdleFlushLocked(*oldest, IdleFlush::AUTOMATIC)) {
      pinningInverterFlushes++;
      Signal::emit("pinningInverterFlush", oldest, (void*)released);
    }
  } catch (...) {
    // A flush that fails to start leaves the inverter idle for the next check.
  }
}

// A pass takes a packet once every request through its largest version has
// flushed and no outstanding commit has claimed it.
bool IndexWriter::passMayRetireLocked(const SortedDeletes& packet, uint64_t frontier) const {
  return packet.getLargestVersion() <= frontier && packet.commitClaim <= completedCommitVersion;
}

// Visits each packet a pass would take now, pending batches first, as
// visit(packet, fromPending); stops and returns false once visit does. The
// pass trigger and the pass's capture both select here. Pending batches are
// ordered by largest version, so the walk stops at the first past the frontier.
template <class Visit>
bool IndexWriter::forEachPassPacketLocked(uint64_t frontier, Visit&& visit) {
  for (const auto& packet : pendingDeletes.deletes) {
    if (packet->getLargestVersion() > frontier) break;
    if (passMayRetireLocked(*packet, frontier) && !visit(packet, true)) return false;
  }
  if (!carriedDeletes) return true;
  bool carried = false;
  for (const auto& [_, seg] : segInfos) {
    for (const auto& packet : seg->personalDeletes.deletes) {
      carried = true;
      if (passMayRetireLocked(*packet, frontier) && !visit(packet, false)) return false;
    }
  }
  carriedDeletes = carried;
  return true;
}

// Any packet a pass may take starts one, so the final commit inherits only the
// last generation. One outstanding message keeps a commit behind at most one
// pass; its finish asks again. This runs for every request, so it reads only
// pending batches at or below the frontier, and carried packets while a merge
// output holds some.
void IndexWriter::requestDeletePassLocked() noexcept {
  if (deletePassQueued || deletePassRetryDue || isClosed() || indexRamBudget->totalBytes() == 0) return;
  try {
    if (forEachPassPacketLocked(deleteFrontierLocked(), [](const auto&, bool) { return false; })) return;
    auto message = std::make_unique<DeletePassMessage>();
    if (!Signal::emit("rejectDeletePassSubmission", this) && commitFinishNode->try_put(message.get())) {
      deletePassQueued = true;
      message.release();
      return;
    }
  } catch (const std::exception& e) {
    LOG_WARN("Delete pass submission failed: {}", e.what());
  } catch (...) {
    LOG_WARN("Delete pass submission failed: unknown exception");
  }
  armDeletePassRetryLocked();
}

void IndexWriter::armDeletePassRetryLocked() noexcept {
  if (isClosed()) return;
  deletePassBackoff = deletePassBackoff.count() == 0 ? DELETE_PASS_RETRY_MIN
                                                      : std::min(2 * deletePassBackoff, DELETE_PASS_RETRY_MAX);
  deletePassRetryDue = DeadlineScheduler::Clock::now() + deletePassBackoff;
  DeadlineScheduler::global().arm(deletePassRetrySlot, *deletePassRetryDue);
}

// A batch the frontier has passed leaves pressure: a pass, or the commit that
// claimed it, reclaims it. Runs where the frontier can move, and marks only the
// batches between the last frontier it saw and this one.
void IndexWriter::markRetirableLocked() {
  uint64_t frontier = deleteFrontierLocked();
  if (frontier <= retirableThrough) return;
  for (const auto& batch : pendingDeletes.between(retirableThrough, frontier)) {
    if (batch->ramGuard) batch->ramGuard.markRetirable();
  }
  retirableThrough = frontier;
}

void IndexWriter::checkFreeDisk() const {
  if (!minFreeDiskBytes) return;
  auto available = dir.availableBytes();
  if (!available || *available >= minFreeDiskBytes) return;
  throw ApiError(ErrorKind::UNAVAILABLE, "disk_full", std::format(
      "not accepting documents: {} MiB free on the data disk, below the {} MiB floor",
      *available >> 20, minFreeDiskBytes >> 20));
}

void IndexWriter::deletePassFinished(bool succeeded) {
  uint64_t prepared;
  {
    const std::lock_guard lock(indexMutex);
    prepared = preparedDeleteVersion;
    deletePassQueued = false;
    if (succeeded) deletePassBackoff = {};
    else armDeletePassRetryLocked();
    requestDeletePassLocked();
  }
  Signal::emit("deletePassFinished", this, (void*)prepared);
}

// A rejected submission still owns its inverter in busyInverters. Otherwise
// the inverter is in flushingInverters. Either path removes it on completion.
std::exception_ptr IndexWriter::segmentFlushBody(Inverter& inverter, std::exception_ptr submissionFailure, bool inCommit) {
  MetricWork metric(*metrics, MetricStage::FLUSH);
  auto flushStarted = std::chrono::steady_clock::now();
  INDEX_DEBUG("segmentFlushBody: inverter={}", inverter);
  // Test seam; emitted before any lock so a blocking listener can hold flushes
  // in flight without stalling releaseInverter.
  Signal::emit("segmentFlushBody", &inverter);

  std::vector<std::string> flushedFiles;
  std::vector<FileDescriptor> descriptors;
  bool success = false;
  CatalogRange catalog;
  std::optional<FileDescriptor> liveFile;
  bool requestFailed = inverter.failed();
  if (submissionFailure && !requestFailed) inverter.fail(submissionFailure);
  bool aborted = inverter.failed();
  if (!aborted) {
    try {
      // uncomment to serialize inverter flushing (for testing purposes)
      // const std::lock_guard lock(indexMutex);
      success = inverter.flush(&flushedFiles, &descriptors);
      if (success) {
        catalog = inverter.getPostingsWriter().catalogRange();
        // The inverter writes any initial live-docs file before the base files.
        if (inverter.liveGen) {
          liveFile = std::move(descriptors.front());
          descriptors.erase(descriptors.begin());
        }
      }
    } catch (const std::exception& e) {
      LOG_ERROR("Exception caught while flushing inverter: {}", e.what());
      inverter.fail(std::current_exception());
      aborted = true;
      success = false;
    } catch (...) {
      LOG_ERROR("Unknown non-standard exception caught while flushing inverter");
      inverter.fail(std::current_exception());
      aborted = true;
      success = false;
    }
  }

  // An aborted inverter is never published, but other requests that shared it
  // were already acknowledged. Fail the writer so no later commit can succeed
  // without their updates. A request that failed on an inverter only it
  // acquired (each acquisition records its unique version) loses nothing that
  // was acknowledged, and its own error reports the loss. Fail before the
  // commit below is released so it cannot publish either. A request split
  // across inverters is not alone in one: it rolls its other inverters back
  // when it fails while indexing, but once indexed they flush on their own and
  // may already be installed, so a failed flush of one of them fails the writer.
  bool reportFlushError = false;
  if (aborted) {
    bool soleRequest = false;
    {
      // Commit admission can attach or disown this still-registered inverter.
      const std::lock_guard lock(indexMutex);
      bool ownVersion = requestFailed ? inverter.currVersion != 0
          : inverter.commitInfo && inverter.commitInfo->updateMessage->updateVersion == inverter.maxVersion
              && inverter.splitVersion != inverter.maxVersion;
      soleRequest = inCommit || inverter.maxVersion == 0 || (inverter.minVersion == inverter.maxVersion && ownVersion);
    }
    // An adopting commit only waits for cleanup when the sole request already failed.
    // A later commit can adopt an inCommit inverter too: it is not that
    // commit's failure.
    reportFlushError = !inCommit && (!requestFailed || !soleRequest);
    if (!soleRequest) {
      LOG_ERROR("Aborted segment s{} with acknowledged updates: {}",
                Postings::segmentKey(inverter.getPostingsWriter().segId, writerEpoch), failureMessage(inverter.failure()));
      fail("a flush lost acknowledged updates");
    }
  }

  metric.failed = aborted;
  std::unique_ptr<SegInfo> segInfo;
  if (!aborted) {
    segInfo = std::make_unique<SegInfo>(inverter.getPostingsWriter().segId,
                                        inverter.getPostingsWriter().creatorEpoch,
                                        inverter.getPostingsWriter().getMaxDoc(SpaceOrdinal::ROOT));
    segInfo->mergeRows = inverter.getPostingsWriter().getMaxSpaceRows();
    segInfo->unsyncedFiles = std::move(flushedFiles);
    segInfo->baseFiles = std::move(descriptors);
    segInfo->catalog = catalog;
    segInfo->liveFile = std::move(liveFile);
    segInfo->minVersion = inverter.minVersion;
    segInfo->maxVersion = inverter.maxVersion;
    segInfo->schema = inverter.schema->binding;
    segInfo->sourceGen = inverter.sourceGen;
    if (segInfo->sourceGen) segInfo->sharedFiles = sharedFilesOf(segInfo->segId, segInfo->creatorEpoch, segInfo->baseFiles);
    segInfo->sort = flushedIndexSort(*segInfo, *inverter.schema);
    auto& postings = inverter.getPostingsWriter();
    if (auto& range = postings.idRange) segInfo->idRange.store(std::make_shared<const IdRange>(std::move(*range)));
    segInfo->idDictionaryBlocks.store(postings.idDictionaryBlocks.value_or(0));
    // Set liveDocs + liveGen for deleted docs from errors during indexing
    if (inverter.liveGen > 0) {
      liveDocsBytesWritten += inverter.liveDocsBytes;
      segInfo->liveGen = inverter.liveGen;
      segInfo->liveDocs = inverter.liveDocs;
      assert(segInfo->liveDocs <= segInfo->maxDoc);
      // We still need to carry over deletes-by-string-id even if liveDocs == 0.
    } else {
      segInfo->liveDocs = segInfo->maxDoc;
    }
  }
  if (auto nanos = nanosSince(flushStarted); logs::slow(logs::settings().slowIndexMs, nanos)) {
    LOG_INFO("slow flush: collection='{}' seg={} docs={} size={:.1f}MiB took={:.0f}ms aborted={}", logName,
             segInfo ? segInfo->name() : std::string("-"), segInfo ? segInfo->maxDoc : 0,
             logs::mib(segInfo ? segmentBytes(*segInfo) : 0), logs::millis(nanos), aborted);
  }

  // A segment born with no live docs never becomes visible. Route it straight
  // to segmentsToDelete so its files get removed after the commit.
  if (success && segInfo->liveDocs == 0) {
    INDEX_DEBUG("segmentFlushBody: inverter {} produced empty segment {}; dropping",
                (void*)&inverter, *segInfo);
    success = false;
    const std::lock_guard lock(indexMutex);
    segmentsToDelete.push_back(std::move(segInfo));
  }

  std::unique_ptr<Inverter> inverterPtr;
  std::shared_ptr<SortedDeletes> deletes;
  if (!aborted && inverter.hasDeletions()) {
    auto& batch = *inverter.sortedDeletes;
    int64_t actual = (int64_t)batch.memSize();
    assert(actual == inverter.ramGuard.nonDrainingSize());
    batch.ramGuard = inverter.ramGuard.transferToRetainedDeletes(actual);
    deletes = std::move(inverter.sortedDeletes);
  }

  Signal::emit("beforeFlushInstall", &inverter);
  {
    const std::lock_guard lock(indexMutex);
    INDEX_DEBUG("segmentFlushBody: inverter {} flushed. Adding {}", (void*)&inverter,
                segInfo ? format_as(*segInfo)
                        : std::string(aborted ? "(aborted segment)" : "(empty segment, dropped)"));

    // Reserve the segment map, then register deletes before exposing the segment.
    // The delete-set insertion may allocate. Holding indexMutex across both
    // registrations keeps segment snapshots consistent with their deletes.
    if (success) segInfos.reserve(segInfos.size() + 1);
    if (deletes) {
      if (segInfo) deletes->sourceSegId = segInfo->segId;
      // An adopting commit retires the packet unless it holds a newer request,
      // and must not race a pass for it. No commit adopts the inverter once it
      // leaves flushingInverters below, and a commit that fails to start
      // disowns its inverters before it completes.
      if (auto* commit = inverter.commitInfo) {
        uint64_t version = commit->updateMessage->updateVersion;
        if (deletes->getLargestVersion() <= version) deletes->commitClaim = version;
      }
      if (deletes->getLargestVersion() <= retirableThrough && deletes->ramGuard) deletes->ramGuard.markRetirable();
      pendingDeletes.deletes.insert(std::move(deletes));
    }

    // segments are flushed in parallel, so the segids are not in order... (or in the completed order.) should be fine.
    if (success) {
      ++policyInputsGeneration;
      lastFlush = DeadlineScheduler::Clock::now();
      [[maybe_unused]] bool inserted = segInfos.emplace(segInfo->segId, std::move(segInfo)).second;
      assert(inserted); // should never already exist
    }

    // Keep the inverter alive until the function exits and releases indexMutex.
    auto& owners = submissionFailure ? busyInverters : flushingInverters;
    auto it = owners.find(&inverter);
    if (it == owners.end()) {
      assert(false);
    }
    inverterPtr = std::move(it->second);
    owners.erase(it);
    // The cached minimum rises only when the inverter holding it leaves.
    if (inverterPtr->minDocVersion != UINT64_MAX && inverterPtr->minDocVersion == minInverterDocVersion) {
      minInverterDocVersion = minDocumentVersionLocked();
    }
    markRetirableLocked();
    requestDeletePassLocked();
    flushPinningInverterLocked();

    // Ask before dropping the flush hold. _requestMergeCheckLocked adds a
    // merge hold to each registered waiter before submitting the merge.
    if (success) {
      sortWaitingForInverters = false;
      _requestMergeCheckLocked();
    } else {
      _wakeQuietSortLocked();
    }

    // The mutex protects against races in the setting of inverter.updateMessage as well as leftToFlush.
    // Higher level logical races protected against would be kicking off a segment flush and then that completing and
    // kicking off a commit before the next segment flush is kicked off.
    // Release inside the same lock block so a concurrent _requestMergeCheckLocked
    // can't bump leftToFlush back up between our 0-check and the try_put.
    if (inverter.commitInfo != nullptr) {
      if (reportFlushError) {
        setException(inverter.commitInfo->updateMessage->result, inverter.failure());
      }
      if (--inverter.commitInfo->leftToFlush == 0) {
        _releaseToCommitSequencer(inverter.commitInfo->updateMessage);
      }
    }
  }

  if (success) Signal::emit("flushInstalled", this);
  // Destroy before removing an aborted segment's files.
  uint64_t segId = inverterPtr->getPostingsWriter().segId;
  std::exception_ptr failure = aborted ? inverterPtr->failure() : nullptr;
  inverterPtr.reset();
  if (aborted) {
    try {
      dir.abandonPrefix(Postings::getIndexFileNamePrefix(segId, writerEpoch));
    } catch (const std::exception& e) {
      LOG_ERROR("Failed to clean files for aborted segment s{}: {}", Postings::segmentKey(segId, writerEpoch), e.what());
    }
  }
  return failure;
}

void IndexWriter::DeleteApplication::select(const std::shared_ptr<const SortedDeletes>& packet, bool fromPending) {
  selected.deletes.insert(packet);
  if (fromPending) pending.deletes.insert(packet);
}

void IndexWriter::DeleteApplication::unpin() {
  if (!pinned) return;
  const std::lock_guard lock(writer.indexMutex);
  for (auto* seg : segs) --seg->preparationPins;
  pinned = false;
}

// Caller holds indexMutex. Pins every registered segment across application
// and concurrent merge replacement, and picks those a selected packet may touch.
void IndexWriter::pinSnapshotLocked(DeleteApplication& app) {
  app.segs.reserve(segInfos.size());
  app.targets.reserve(segInfos.size());
  app.pinned = true;
  for (auto& [segId, seg] : segInfos) {
    app.segs.push_back(seg.get());
    ++seg->preparationPins;
    bool carried = std::ranges::any_of(seg->personalDeletes.deletes, [&](const auto& packet) {
      return app.selected.deletes.contains(packet) && mayApplyDeletes(*seg, *packet);
    });
    if (carried || mayApplyDeletes(*seg, app.pending)) app.targets.push_back(seg.get());
  }
}

// A running merge carries completed applications by liveDocs diff. Only an
// application finishing after the swap needs a packet carry to the output.
void IndexWriter::reconcileDeletes(const DeleteApplication& app) {
  const std::lock_guard lock(indexMutex);
  for (auto* seg : app.segs) {
    if (!seg->merging && seg->mergedLiveGen >= 0 && seg->mergedLiveGen != (int64_t)seg->liveGen) {
      // Swaps keep mergedIntoSegId on the latest output. An output that is
      // no longer live has nothing left to delete.
      if (auto it = segInfos.find(seg->mergedIntoSegId); it != segInfos.end()) {
        auto& target = *it->second;
        // The output is newer than this snapshot. Attach before clearing
        // the source so an allocation failure keeps the packets.
        assert(std::ranges::find(app.segs, &target) == app.segs.end());
        uint64_t carriedBytes = 0;
        auto carry = [&](const auto& packet) {
          if (target.personalDeletes.deletes.insert(packet).second) carriedBytes += packet->memSize();
          carriedDeletes = true;
        };
        for (const auto& packet : seg->personalDeletes.deletes) {
          if (app.selected.deletes.contains(packet)) carry(packet);
        }
        // Batches this application does not retire reach the output from pending.
        for (const auto& batch : app.pending.deletes) {
          if (batch->getLargestVersion() <= app.retireThrough) carry(batch);
        }
        Signal::emit("mergeDeleteCarry", this, (void*)carriedBytes, seg);
      }
    }
    if (!seg->personalDeletes.empty()) {
      boost::container::erase_if(seg->personalDeletes.deletes,
                                 [&](const auto& packet) { return app.selected.deletes.contains(packet); });
    }
  }
}

// Retires the application's pending batches through retireThrough; merge
// carries keep their own references. Returns the bytes removed from pending.
uint64_t IndexWriter::retirePendingLocked(const DeleteApplication& app) {
  uint64_t bytes = 0;
  for (const auto& batch : app.pending.deletes) {
    if (batch->getLargestVersion() > app.retireThrough || !pendingDeletes.deletes.erase(batch)) continue;
    preparedDeleteVersion = std::max(preparedDeleteVersion, batch->getLargestVersion());
    bytes += batch->memSize();
  }
  return bytes;
}

static std::vector<std::string> collectVectorSelectors(const std::vector<std::string>& buildAuxIndexes) {
  std::vector<std::string> selectors;
  boost::unordered_flat_set<std::string> seen;
  for (const auto& selector : buildAuxIndexes) {
    if (selector == "*" || selector.starts_with(VectorIndexBuilder::NAME_PREFIX)) {
      if (seen.emplace(selector).second) {
        selectors.push_back(selector);
      }
    }
  }
  return selectors;
}

void IndexWriter::collectSyncDependencies(std::span<SegInfo* const> segs, std::vector<std::string>& filesToSync) {
  // Collect unsynced segment data, liveDocs, and overlay files.  Keep them on
  // the segment until sync succeeds so a failed commit (sync failure or a
  // build exception later in this function) can retry durability on a later
  // commit attempt.  applyDeletes above routes liveDocs filenames through
  // seg->unsyncedFiles for exactly this reason.
  // Shared files follow manifest references across merges. The last published
  // inventory proves which names are durable even if the original owners
  // have been replaced. Add each new dependency once.
  std::shared_ptr<const CommitSnapshot> previous;
  boost::unordered_flat_set<std::string_view> shared;
  for (auto seg : segs) {
    if (!seg->unsyncedFiles.empty()) {
      filesToSync.insert(filesToSync.end(),
                         seg->unsyncedFiles.begin(), seg->unsyncedFiles.end());
    }
    if (seg->sharedFiles.empty()) continue;
    if (!previous) {
      previous = lastSnapshot.load();
      for (const auto& file : previous->files) shared.insert(file.name);
    }
    for (const auto& file : seg->sharedFiles) {
      if (shared.insert(file.name).second) filesToSync.push_back(file.name);
    }
  }
}

// This applies deletes and writes out the new segments file.
// called from the commitFinishNode which has concurrency==1 (single-threaded)
bool IndexWriter::finishCommitBody(UpdateMessage& msg) {
  INDEX_DEBUG("finishCommitBody: msg={}", (void*)&msg);
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  // A commit's claims end with it on every path; packets it did not retire
  // return to passes.
  auto endClaims = scope_guard([this, version = msg.updateVersion] {
    const std::lock_guard lock(indexMutex);
    completedCommitVersion = std::max(completedCommitVersion, version);
    requestDeletePassLocked();
  });
  if (msg.result.errored()) return true;
  if (failed.load(std::memory_order_acquire)) throw IndexWriterClosedError("index writer has failed");
  {
    // Settle an earlier commit whose STATE swap is unresolved before this one
    // reads the published state (coreGen, lastCommittedSegIds) it builds on.
    std::lock_guard publicationLock(publicationMutex);
    resolvePublicationLocked();
  }
  // TODO: if nothing actually changed, we could skip writing a new commit at this point.
  // Not for a commit that waits for replicas: that wait relies on a generation
  // newer than any follower has acknowledged, even after a follower restart.

  // Pin the application snapshot through publication. A concurrent merge
  // diffs source liveDocs before swapping; applications finishing after that
  // swap forward their packets to its output for the next application.
  DeleteApplication app(*this);
  size_t coveredReplacements;
  uint64_t coveredOrdinaryLayout;
  uint64_t longHoldsBefore = 0, waitNanosBefore = 0;
  const uint64_t opensBefore = segmentOpens.load(std::memory_order_relaxed);
  // Serial node: at most one commit holds this intent, and it ends on every path.
  auto vectorSelectors = collectVectorSelectors(msg.buildAuxIndexes);
  auto endVectorIntent = scope_guard([this, active = !vectorSelectors.empty()] {
    if (!active) return;
    const std::lock_guard lock(indexMutex);
    inFlightVectorSelectors.clear();
  });
  auto captureLocked = [&](DeleteApplication& into) {
    // A commit applies every pending batch and carried packet. publishOnly
    // commits retire nothing; their batches stay pending.
    for (const auto& batch : pendingDeletes.deletes) into.select(batch, true);
    for (const auto& [_, seg] : segInfos) {
      for (const auto& packet : seg->personalDeletes.deletes) into.select(packet, false);
    }
    // A message whose patches are not yet indexed keeps newer packets: they
    // must still reach the documents it will index under its version.
    into.retireThrough = msg.publishOnly ? 0 : std::min(msg.updateVersion, patchPinFloorLocked());
    msg.commitInfo->highestUpdateVersion =
      std::max({msg.commitInfo->highestUpdateVersion, durableUpdateVersion, preparedDeleteVersion, msg.updateVersion,
                into.pending.getLargestVersion()});
    pinSnapshotLocked(into);
    // The published (last) capture covers the physical cut after its swaps.
    coveredReplacements = idleReplacements.size();
    coveredOrdinaryLayout = ordinaryLayoutDue;
  };
  {
    const std::lock_guard lock(indexMutex);
    if (!vectorSelectors.empty()) {
      inFlightVectorSelectors = std::move(vectorSelectors);
    }
    captureLocked(app);
    longHoldsBefore = indexMutex.countsLocked().holds.longCount;
    waitNanosBefore = indexMutex.countsLocked().waits.nanos;
  }

  // If a segmentMerge kicks off here, it could be merging segments without deletes applied yet.
  // We check for that after we finish applying deletes.
  INDEX_DEBUG("finishCommitBody: msg={} applying deletes to {} of {} segments.", (void*)&msg,
              app.targets.size(), app.segs.size());
  auto lookups = applyDeletes(app);
  reconcileDeletes(app);
  // The application this commit publishes: the second one when it indexes
  // patched documents.
  DeleteApplication patchedApp(*this);
  DeleteApplication* application = &app;
  // Every update through this commit's version is applied above, so each
  // patched id's newest document is now known.
  if (!msg.publishOnly && !msg.patches.empty()) {
    resolvePatches(msg, app);
    Signal::emit("patchesResolved", &msg);
    if (!msg.patchedDocs.empty()) {
      // The patched documents are indexed and published by this commit, so
      // the request completes after one sync and publication. Their segment
      // and overwrite deletes (at msg's version) are registered like any
      // flush, so a second application captures them: the overwrite deletes
      // end the base documents, and packets newer than msg's version, which
      // msg's pin kept pending, reach the patched documents. A packet the
      // first application applied to a segment is not applied to it again.
      flushPatchedDocs(msg);
      Signal::emit("patchedDocsFlushed", &msg);
      patchedApp.after = &app;
      {
        const std::lock_guard lock(indexMutex);
        captureLocked(patchedApp);
      }
      lookups += applyDeletes(patchedApp);
      reconcileDeletes(patchedApp);
      application = &patchedApp;
    }
  }
  const auto deletesApplied = Clock::now();

  // Collect filenames that need to be fsynced before the commit point.
  std::vector<std::string> filesToSync;

  CommitInfo& commitInfo = *msg.commitInfo;
  // Check if any of the segments are now empty and remove them from the list.
  std::vector<SegInfo*> segsToKeep;
  std::vector<SegInfo*> toDelete;
  {
    const std::lock_guard lock(indexMutex);
    for (auto* seg : application->segs) {
      if (seg->liveDocs == 0) {
        toDelete.push_back(seg);
      }
      else {
        segsToKeep.push_back(seg);
      }
    }
  }
  // The manifest makes every retained segment durable, including a segment
  // auto-flushed by a later update while this commit was in flight.
  for (auto* seg : segsToKeep) {
    commitInfo.highestUpdateVersion =
      std::max(commitInfo.highestUpdateVersion, seg->maxVersion);
  }
  // Sort segsToKeep by segId now (rather than later in writeIndexInfoFile) so
  // every commit-stage step - buildAuxIndexes, IndexInfo serialization, and
  // future query-time derivation of FAISS-id -> segment mapping - sees the
  // same canonical segment order.
  std::sort(segsToKeep.begin(), segsToKeep.end(),
            [](const SegInfo* a, const SegInfo* b) { return a->segId < b->segId; });

  // Before the sync list is collected: unpublished files of a dropped overlay
  // need no sync. No manifest names them, so no snapshot holds them: they
  // retire after publication, or right away if this commit fails before it.
  auto droppedOverlayFiles = dropStalePluginOverlays(segsToKeep);
  auto retireDropped = scope_guard([&] {
    if (droppedOverlayFiles.empty()) return;
    try {
      std::lock_guard publicationLock(publicationMutex);
      const std::lock_guard lock(indexMutex);
      pendingRetirement.insert(pendingRetirement.end(), droppedOverlayFiles.begin(), droppedOverlayFiles.end());
    } catch (const std::exception& e) {
      LOG_WARN("Could not queue dropped overlay files for retirement: {}", e.what());
    }
  });
  collectSyncDependencies(segsToKeep, filesToSync);

  // Decide physical composition before aux preparation. Snapshot identity and
  // query schema are selected later, under the publication mutex.
  assert(msg.commitInfo);
  {
    const std::lock_guard lock(indexMutex);
    bool segsChanged = (segsToKeep.size() != lastCommittedSegIds.size());
    if (!segsChanged) {
      boost::unordered_flat_set<uint64_t> oldIds(lastCommittedSegIds.begin(),
                                                 lastCommittedSegIds.end());
      for (auto* s : segsToKeep) {
        if (!oldIds.contains(s->segId)) {
          segsChanged = true;
          break;
        }
      }
    }
    msg.commitInfo->coreGen = coreGen + (segsChanged ? 1 : 0);
    if (segsChanged) {
      INDEX_DEBUG("Segment composition changed, next coreGen={}", msg.commitInfo->coreGen);
    }
  }

  // Build aux indexes if requested.  Vector overlays are segment-local and are
  // carried by segment liveness; index-level aux remains for future non-vector
  // kinds only.
  const auto composed = Clock::now();
  auto auxIndexInfos = buildAuxIndexes(msg, segsToKeep, filesToSync);
  buildSegmentOverlays(msg, segsToKeep, filesToSync);

  // Make all dependencies durable before a root can reference them. Keep data
  // I/O outside publicationMutex so schema updates can publish independently.
  const auto prepared = Clock::now();
  Signal::emit("commitDataSync", this);
  if (!filesToSync.empty()) {
    dir.sync(filesToSync);
  }
  const auto synced = Clock::now();
  // Only manifest assembly and publication serialize with schema changes.
  // The schema may have advanced while these segments/overlays were built.
  std::unique_lock publicationLock(publicationMutex);
  CommitId result{incarnation, 0};
  writeIndexInfoFile(segsToKeep, *msg.commitInfo, auxIndexInfos);
  for (auto* seg : segsToKeep) seg->unsyncedFiles.clear();
  result.index_gen = indexGen;
  msg.resultingCommit = std::move(result);
  {
    const std::lock_guard lock(indexMutex);
    // Retire only batches in this snapshot. Later flushes may have registered
    // more while deletes were applied. A second application selected every
    // batch the first did: none retires in between.
    retirePendingLocked(*application);
    publishedThroughLocked(msg);
    pendingRetirement.insert(pendingRetirement.end(), std::make_move_iterator(droppedOverlayFiles.begin()),
                             std::make_move_iterator(droppedOverlayFiles.end()));
    droppedOverlayFiles.clear();
    // This data commit captured the entire physical cut after these swaps.
    idleReplacements.erase(idleReplacements.begin(), idleReplacements.begin() + coveredReplacements);
    if (idleReplacements.empty()) idleLayoutDue = false;
    if (ordinaryLayoutDue == coveredOrdinaryLayout) ordinaryLayoutDue = 0;
    // A published application lifts a failed pass's hold.
    deletePassBackoff = {};
    deletePassRetryDue.reset();
  }
  publicationLock.unlock();
  const auto published = Clock::now();
  // publishOnly commits publish a merge layout without flushing later-arrived
  // inverter state, so they must not satisfy deferred-commit deadlines.
  if (!msg.publishOnly) deferredCommitPublished(msg.updateVersion);

  // Only move the segment to the delete list after the new IndexInfo file is written.
  // This way it should be safe for other threads to also try deletions.
  // NOTE: we did have a call to tryDeleteSegments() from the merge code as well, but
  // there was a race condition: writeIndexInfoFile() was updating the commitTime of
  // the segments before updating lastCommitTime, so a segment could be deleted in that period.
  // Preparation pins now protect that interval; cleanup still follows publication.
  if (!toDelete.empty()) {
    const std::lock_guard lock(indexMutex);
    for (auto& seg : toDelete) {
      moveSegmentToDelete(seg->segId);
      seg->lastCommitTime = 0; // mark as not being part of the last commit so it may be deleted immediately.
    }
  }

  // handling deletions should probably be done asynchronously elsewhere,
  // but we'll just do it here for now.

  // Delete segment files only after the IndexInfo file is written.
  app.unpin();
  patchedApp.unpin();
  tryDeleteSegments();

  const auto finished = Clock::now();
  const auto admitted = msg.commitInfo->admitted;
  auto nanos = [](Clock::time_point from, Clock::time_point to) { return nanosSince(from, to); };
  uint64_t longHolds = 0, lockWaitNanos = 0;
  {
    const std::lock_guard lock(indexMutex);
    auto& phases = commitPhaseStats;
    phases.commits++;
    phases.queuedNanos += nanos(admitted, started);
    phases.deletesNanos += nanos(started, deletesApplied);
    phases.prepareNanos += nanos(deletesApplied, composed);
    phases.overlaysNanos += nanos(composed, prepared);
    phases.syncNanos += nanos(prepared, synced);
    phases.publishNanos += nanos(synced, published);
    phases.cleanupNanos += nanos(published, finished);
    phases.maxNanos = std::max(phases.maxNanos, nanos(admitted, finished));
    phases.syncedFiles += filesToSync.size();
    deleteLookupStats += lookups;
    longHolds = indexMutex.countsLocked().holds.longCount - longHoldsBefore;
    lockWaitNanos = indexMutex.countsLocked().waits.nanos - waitNanosBefore;
  }
  if (logs::slow(logs::settings().slowIndexMs, nanos(admitted, finished))) {
    auto ms = [](Clock::duration d) { return std::chrono::duration_cast<std::chrono::milliseconds>(d).count(); };
    // queued: flushes, merge waits and earlier commits. overlays: aux indexes
    // and segment overlays. publish: manifest write. lookups: delete ids per
    // segment (offered = clipped + unindexed + filtered + probed).
    // segment_opens, long_lock_holds and lock_wait_ms are writer-wide during
    // the commit, so a merge or flush running beside it counts too.
    LOG_INFO("slow commit phases: collection='{}' index_gen={} total_ms={} queued_ms={} deletes_ms={} prepare_ms={} "
             "overlays_ms={} sync_ms={} sync_files={} publish_ms={} cleanup_ms={} delete_segments={} offered={} clipped={} "
             "unindexed={} filtered={} probed={} found={} segment_opens={} long_lock_holds={} lock_wait_ms={}",
             logName, msg.resultingCommit->index_gen, ms(finished - admitted),
             ms(started - admitted), ms(deletesApplied - started), ms(composed - deletesApplied), ms(prepared - composed),
             ms(synced - prepared), filesToSync.size(), ms(published - synced), ms(finished - published),
             lookups.segments, lookups.offered, lookups.clipped, lookups.unindexed, lookups.filtered, lookups.probed,
             lookups.found, segmentOpens.load(std::memory_order_relaxed) - opensBefore, longHolds,
             lockWaitNanos / 1'000'000);
  }

  if (msg.maxSegments > 0) {
    enqueueForceMerge(msg); // completion ownership transfers here; don't access msg below.
    return false;
  }
  return true;
}

// A delete pass applies and retires the packets every request through the
// frontier has flushed, without flushing, syncing or publishing; the next
// commit publishes what it prepared. Capture, application and merge
// reconciliation are a commit's.
void IndexWriter::deletePassBody() {
  if (failed.load(std::memory_order_acquire)) throw IndexWriterClosedError("index writer has failed");
  auto start = std::chrono::steady_clock::now();
  DeleteApplication app(*this);
  {
    const std::lock_guard lock(indexMutex);
    app.retireThrough = deleteFrontierLocked();
    forEachPassPacketLocked(app.retireThrough, [&](const auto& packet, bool fromPending) {
      app.select(packet, fromPending);
      return true;
    });
    // A commit ahead of this message may have retired what triggered it.
    if (app.selected.empty()) return;
    pinSnapshotLocked(app);
    deletePassStats.deletePassCount++;
    for (const auto& packet : app.selected.deletes) deletePassStats.deletePassFacts += deleteFacts(*packet);
    for (const auto& packet : app.pending.deletes) deletePassStats.deletePassNewFacts += deleteFacts(*packet);
  }
  auto timing = scope_guard([&] {
    uint64_t nanos = nanosSince(start);
    const std::lock_guard lock(indexMutex);
    deletePassStats.deletePassNanos += nanos;
    deletePassStats.deletePassMaxNanos = std::max(deletePassStats.deletePassMaxNanos, nanos);
  });
  Signal::emit("deletePassStart", this, (void*)app.retireThrough);
  const auto lookups = applyDeletes(app);
  const uint64_t probes = lookups.probed;
  reconcileDeletes(app);

  {
    const std::lock_guard lock(indexMutex);
    deleteLookupStats += lookups;
    deletePassStats.deletePassProbes += probes;
    deletePassStats.deletePassMaxProbes = std::max(deletePassStats.deletePassMaxProbes, probes);
    deletePassStats.deletePassRetiredBytes += retirePendingLocked(app);
    // The next publication makes the smaller layout visible.
    for (auto* seg : app.segs) {
      if (seg->liveDocs == 0 && !seg->merging) moveSegmentToDelete(seg->segId);
    }
  }
  app.unpin();
  // Reclaims the generations this pass superseded and the segments it emptied.
  tryDeleteSegments();
}

// Collects seg's obsolete liveDocs generations for retirement, keeping the
// current, published and merge-held ones. No sync list holds the others:
// applyDeletes drops a generation from unsyncedFiles when it supersedes it.
void IndexWriter::collectObsoleteLiveDocsLocked(SegInfo& seg, std::vector<std::string>& names) {
  std::erase_if(seg.obsoleteLiveGens, [&](uint64_t gen) {
    if (gen == seg.liveGen || gen == seg.publishedLiveGen
        || (seg.mergedLiveGen > 0 && gen == (uint64_t)seg.mergedLiveGen)
        || (seg.mergeDiffLiveGen > 0 && gen == (uint64_t)seg.mergeDiffLiveGen)) return false;
    names.push_back(Postings::getLiveDocsFileName(Postings::segmentKey(seg.segId, seg.creatorEpoch), gen, seg.liveEpochFor(gen, writerEpoch)));
    return true;
  });
}

void IndexWriter::collectObsoleteSourceFilesLocked(SegInfo& seg, const boost::unordered_flat_set<std::string_view>& listed,
                                                   std::vector<std::string>& names) {
  std::erase_if(seg.obsoleteSourceFiles, [&](const std::string& name) {
    if (listed.contains(name)) return false;
    names.push_back(name);
    return true;
  });
}

// Attempts to actually remove the files for segments in the deletion list.
// Segments that are being merged will not be deleted.
// Segments that are in the last commit will not be deleted.
void IndexWriter::tryDeleteSegments() {
  // Delete segment files only after the IndexInfo file is written.
  // Do not delete any segments that are being merged.
  std::vector<std::unique_ptr<SegInfo>> localDeleteList;
  std::vector<std::string> names;
  try {
    std::vector<std::string> unreferencedSharedFiles;
    {
      std::lock_guard publicationLock(publicationMutex);
      // STATE may name an unresolved candidate that references files the
      // last published snapshot does not: retire nothing until it settles.
      if (unresolvedPublication) return;
      const std::lock_guard lock(indexMutex);
      names.swap(pendingRetirement);
      localDeleteList = takeDeletableSegmentsLocked();
      unreferencedSharedFiles = unreferencedSharedFilesLocked(localDeleteList);
      for (auto& [id, seg] : segInfos) collectObsoleteLiveDocsLocked(*seg, names);
      for (auto& seg : segmentsToDelete) collectObsoleteLiveDocsLocked(*seg, names);
      boost::unordered_flat_set<std::string_view> listed;
      for (const auto& [id, seg] : segInfos) for (const auto& file : seg->sharedFiles) listed.insert(file.name);
      for (const auto& seg : segmentsToDelete) for (const auto& file : seg->sharedFiles) listed.insert(file.name);
      auto published = lastSnapshot.load();
      if (published) for (const auto& file : published->files) listed.insert(file.name);
      for (auto& [id, seg] : segInfos) collectObsoleteSourceFilesLocked(*seg, listed, names);
      for (auto& seg : segmentsToDelete) collectObsoleteSourceFilesLocked(*seg, listed, names);
      for (auto& seg : localDeleteList) if (seg) collectObsoleteSourceFilesLocked(*seg, listed, names);
      // Segments sharing a patch file each list it as obsolete.
      std::ranges::sort(names);
      names.erase(std::unique(names.begin(), names.end()), names.end());
    }

    // No publication or index lock is held during filesystem cleanup.
    retireSegments(localDeleteList, names, std::move(unreferencedSharedFiles));
  } catch (std::exception& e) {
    LOG_ERROR("Exception caught while deleting segments: {}", e.what());
    // Hand back what was taken so the next pass retires it; retiring a name
    // twice is harmless. Without this the files stay until a reopen.
    try {
      std::lock_guard publicationLock(publicationMutex);
      const std::lock_guard lock(indexMutex);
      if (pendingRetirement.empty()) pendingRetirement.swap(names);
      else pendingRetirement.insert(pendingRetirement.end(),
          std::make_move_iterator(names.begin()), std::make_move_iterator(names.end()));
      for (auto& seg : localDeleteList) {
        if (seg) segmentsToDelete.push_back(std::move(seg));
      }
    } catch (const std::exception& again) {
      LOG_ERROR("Failed to requeue segment retirement: {}", again.what());
    }
  }
}

// A file held by reference (SegInfo::sharedFiles) is not under a segment's
// name, so retiring a dead segment by prefix leaves it. It goes with the last
// segment that lists it: of the shared files `dead` lists, those no live or
// pending segment lists and the published snapshot does not. (A file an older
// snapshot still holds is retained by the registry until the snapshot goes;
// one the published snapshot lists is retired by the next commit's set
// difference once nothing lists it.) Call with indexMutex held.
std::vector<std::string> IndexWriter::unreferencedSharedFilesLocked(const std::vector<std::unique_ptr<SegInfo>>& dead) {
  std::vector<std::string> candidates;
  for (const auto& seg : dead) {
    if (!seg) continue;
    for (const auto& file : seg->sharedFiles) candidates.push_back(file.name);
  }
  if (candidates.empty()) return candidates;
  boost::unordered_flat_set<std::string_view> referenced;
  for (const auto& [id, seg] : segInfos) {
    for (const auto& file : seg->sharedFiles) referenced.insert(file.name);
  }
  for (const auto& seg : segmentsToDelete) {
    for (const auto& file : seg->sharedFiles) referenced.insert(file.name);
  }
  if (auto published = lastSnapshot.load()) {
    for (const auto& file : published->files) referenced.insert(file.name);
  }
  std::erase_if(candidates, [&](const std::string& name) { return referenced.contains(name); });
  std::ranges::sort(candidates);
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
  return candidates;
}

std::vector<std::unique_ptr<SegInfo>> IndexWriter::takeDeletableSegmentsLocked() {
  std::vector<std::unique_ptr<SegInfo>> result;
  if (segmentsToDelete.empty()) return result;
  boost::unordered_flat_set<uint64_t> published(lastCommittedSegIds.begin(), lastCommittedSegIds.end());
  auto held = [&](const std::unique_ptr<SegInfo>& seg) {
    return seg->merging || published.contains(seg->segId) || seg->preparationPins != 0;
  };
  auto deletable = (size_t)std::ranges::count_if(segmentsToDelete, [&](const auto& seg) { return !held(seg); });
  if (deletable == 0) return result;
  // All allocation happens before moving segments out of the queue.
  result.reserve(deletable);
  for (auto& seg : segmentsToDelete) if (!held(seg)) result.push_back(std::move(seg));
  std::erase(segmentsToDelete, nullptr);
  return result;
}

void IndexWriter::retireSegments(std::vector<std::unique_ptr<SegInfo>>& segments, std::vector<std::string>& names,
                                 std::vector<std::string> sharedFiles) {
  auto taken = names.size();
  auto restore = scope_guard([&] {
    // The next pass rebuilds names from the requeued segments, which count
    // as listers again when checking shared files.
    if (names.size() > taken) names.resize(taken);
  });
  for (auto& seg : segments) {
    if (!seg) continue;
    INDEX_DEBUG("Deleting files {}", *seg);
    // Files held by reference may still be listed by a live segment; they go
    // with the last one that lists them (unreferencedSharedFilesLocked).
    for (const auto& file : seg->baseFiles) {
      if (std::ranges::find(seg->sharedFiles, file.name, &FileDescriptor::name) == seg->sharedFiles.end()) {
        names.push_back(file.name);
      }
    }
    if (seg->liveFile) names.push_back(seg->liveFile->name);
    if (seg->patchedSourceMap) names.push_back(seg->patchedSourceMap->name);
    for (const auto& overlay : seg->auxOverlays) for (const auto& file : overlay.files) names.push_back(file.name);
    for (auto gen : seg->obsoleteLiveGens) names.push_back(Postings::getLiveDocsFileName(
        Postings::segmentKey(seg->segId, seg->creatorEpoch), gen, seg->liveEpochFor(gen, writerEpoch)));
  }
  names.insert(names.end(), std::make_move_iterator(sharedFiles.begin()), std::make_move_iterator(sharedFiles.end()));
  Signal::emit("segmentRetirement", this);
  snapshots.retire(names);
  names.clear();
  releaseSegments(segments);
}

// Hands segments to segmentReleaseNode, which drops their readers off the
// caller's path.  Once closed, the graph is draining or drained, so they are
// dropped here.
void IndexWriter::releaseSegments(std::vector<std::unique_ptr<SegInfo>>& segments) {
  if (!closed.load(std::memory_order_acquire)) {
    {
      const std::lock_guard lock(retiredMutex);
      for (auto& seg : segments) {
        if (seg) retiredSegments.push_back(std::move(seg));
      }
    }
    segmentReleaseNode->try_put(tbb::flow::continue_msg{});
  }
  segments.clear();
}

// Move a segment from segInfos to segmentsToDelete for deferred deletion
// Call with indexMutex already locked.
void IndexWriter::moveSegmentToDelete(uint64_t segId) {
  auto it = segInfos.find(segId);
  // It's not an error if not found since someone else may have deleted it already.
  if (it != segInfos.end()) {
    INDEX_DEBUG("ToDelete += {}", *it->second);
    // Move the segment to deletion list instead of just erasing it
    segmentsToDelete.push_back(std::move(it->second));
    segInfos.erase(it);
    ++policyInputsGeneration;
  }
}


// Produce the index-level aux list to publish in this commit's IndexInfo.
// Vectors are not built here; they are segment overlays handled by
// buildSegmentOverlays.  The old built_core_gen filter remains only for
// future index-level aux kinds that choose to use it.
std::vector<AuxInfo> IndexWriter::buildAuxIndexes(
    const UpdateMessage& msg,
    std::span<SegInfo*> segsToKeep,
    std::vector<std::string>& outFilesToSync) {
  unused(segsToKeep, outFilesToSync);
  // Physical composition is fixed before aux preparation.
  assert(msg.commitInfo);
  uint64_t newCoreGen = msg.commitInfo->coreGen;

  // Step 1: filter previous list by core gen.  Build a set of "still valid"
  // names (segment-dependent entries whose built_core_gen matches the new
  // core gen) - rebuilding those would produce identical output, so we tell
  // the builder to skip them.
  std::lock_guard lock(indexMutex);
  std::vector<AuxInfo> carried;
  carried.reserve(currentAuxIndexes_.size());
  for (const auto& prev : currentAuxIndexes_) {
    if (prev.kind == VectorIndexBuilder::KIND) {
      continue;
    }
    if (prev.built_core_gen == 0 || prev.built_core_gen == newCoreGen) {
      carried.push_back(prev);
    }
  }

  return carried;
}

namespace {

std::vector<VectorIndexBuilder::SegInput> vectorInputs(SegInfo& seg, SegmentCore& core) {
  std::vector<VectorIndexBuilder::SegInput> inputs;
  inputs.reserve(core.spaces().size());
  for (const auto& space : core.spaces()) inputs.emplace_back(seg.segId, core.spaceReader(space.path), seg.creatorEpoch);
  return inputs;
}

bool eligibleVectorOverlayName(const Schema& schema, std::string_view overlayName) {
  if (!overlayName.starts_with(VectorIndexBuilder::NAME_PREFIX)) return false;
  overlayName.remove_prefix(VectorIndexBuilder::NAME_PREFIX.size());
  auto* ft = schema.getFieldTypePtr(overlayName);
  if (ft == nullptr || ft->type() != FieldType::VECTOR) return false;
  auto* vft = (const VectorFieldType*)ft;
  return vft->annIndexable();
}

std::vector<std::string> collectValidatedExactVectorOverlayNames(
    const std::vector<std::string>& buildAuxIndexes,
    const Schema& schema) {
  std::vector<std::string> names;
  boost::unordered_flat_set<std::string> seen;
  for (const auto& selector : buildAuxIndexes) {
    if (selector.starts_with(VectorIndexBuilder::NAME_PREFIX)) {
      if (!seen.emplace(selector).second) continue;
      if (eligibleVectorOverlayName(schema, selector)) {
        names.push_back(selector);
      } else {
        LOG_WARN("Ignoring vector aux selector {} because it does not resolve to an eligible vector field",
                 selector);
      }
    }
  }
  return names;
}

} // namespace

// Merge admission can acquire a core under indexMutex. The file inventory is
// immutable, so this needs no writer lock and can also be used by schema checks.
std::shared_ptr<SegmentCore> IndexWriter::acquireSegmentCore(const SegInfo& seg) {
  if (auto core = seg.sharedSegmentCore.load()) return core;
  std::shared_ptr<IndexReader> reader;
  if (const auto* published = publishedSegment(seg, reader)) {
    if (auto core = published->segmentCoreShared()) return core;
  }
  auto source = SegmentCore::source(seg.segId, seg.creatorEpoch, seg.catalog, seg.maxDoc, seg.baseFiles);
  segmentOpens.fetch_add(1, std::memory_order_relaxed);
  // An open under indexMutex stalls every commit, flush and batch release
  // behind it when the segment is cold. Known callers that do so: merge
  // admission (_collectMergeCandidatesLocked) and the merge policy's field
  // headers (PolicySegmentSummary::field). Counted rather than asserted until
  // admission stops opening readers under the lock.
  if (!indexMutex.heldByCurrentThread()) return SegmentCore::create(dir, seg.segId, seg.creatorEpoch, source);
  auto start = std::chrono::steady_clock::now();
  auto timing = scope_guard([&] {
    lockedSegmentOpens.fetch_add(1, std::memory_order_relaxed);
    lockedSegmentOpenNanos.fetch_add(nanosSince(start), std::memory_order_relaxed);
  });
  return SegmentCore::create(dir, seg.segId, seg.creatorEpoch, source);
}

// Benign load-then-store race: the commit thread and a merge thread can both
// miss and each create a SegmentCore for a source segment - both are valid,
// one is wasted, last store wins.  Deliberately NOT a lock or CAS; do not
// "fix" this into synchronization.
std::shared_ptr<SegmentCore> IndexWriter::cacheSegmentCore(SegInfo& seg) {
  auto core = seg.sharedSegmentCore.load();
  if (!core) {
    core = acquireSegmentCore(seg);
    seg.sharedSegmentCore.store(core);
  }
  return core;
}

std::shared_ptr<SegmentCore> IndexWriter::getSegmentCore(SegInfo& seg) {
  auto core = cacheSegmentCore(seg);
  auto& pr = core->rootReader();
  bool rangeKnown = seg.idRange.load() != nullptr;
  if (!rangeKnown || seg.idDictionaryBlocks.load() == UINT64_MAX) {
    IdRange range;
    uint64_t blocks = 0;
    if (auto* info = pr.fieldInfo("id"); info && info->terms()) {
      assert(info->type == FieldType::ID);
      blocks = info->termBlockCount();
      if (!rangeKnown) {
        const auto& exact = *info->dictionaryBounds();
        range = IdRange{std::string(std::string_view(exact.lower)), std::string(std::string_view(exact.upper)), false};
      }
    }
    seg.idDictionaryBlocks.store(blocks);
    // A populated range is never replaced.
    if (!rangeKnown) seg.idRange.store(std::make_shared<const IdRange>(std::move(range)));
  }
  return core;
}

// The published reader's segment of the same id is the same physical segment:
// segment ids are never reused within an incarnation (lastSegId persists in
// the manifest, and rewinding it starts a new incarnation and a new reader
// lineage). The reader may lag this writer, never lead it.
const Segment* IndexWriter::publishedSegment(const SegInfo& seg, std::shared_ptr<IndexReader>& reader) {
  reader = snapshots.readers.indexReader.load(std::memory_order_acquire);
  if (!reader || reader->incarnation() != lastSnapshot.load()->id.incarnation) return nullptr;
  const auto* segment = reader->findSegment(seg.segId);
  return segment != nullptr && segment->maxDoc() == seg.maxDoc ? segment : nullptr;
}

std::shared_ptr<LiveDocs> IndexWriter::loadLiveDocs(const SegInfo& seg, const SegInfo::LiveRecord& live,
                                                    const std::function<void(size_t)>& reserve) {
  std::shared_ptr<IndexReader> reader;
  const auto* published = publishedSegment(seg, reader);
  if (published != nullptr && published->segInfo.live_gen == live.gen) {
    if (auto docs = published->liveDocsShared()) return docs;
  }
  return LiveDocs::create(dir, seg.segId, seg.creatorEpoch, live.gen, seg.liveEpochFor(live.gen, writerEpoch),
                          seg.maxDoc, live.numLive, live.size, false, false, reserve);
}

void IndexWriter::seedActiveVectorOverlayNamesFromManifestLocked() {
  activeVectorOverlayNames.clear();
  for (const auto& published : currentSegmentOverlays_) {
    if (published.info.kind == VectorIndexBuilder::KIND) {
      activeVectorOverlayNames.emplace(published.info.name);
    }
  }
}

// Exact vector names are activated only after schema validation.  That
// validation gate is the "pass validation" part of the process-local intent
// contract; "*" still activates only concrete names found on eligible segment
// fields below.
void IndexWriter::activateVectorOverlayNames(std::span<const std::string> names) {
  if (names.empty()) return;
  std::lock_guard lock(indexMutex);
  for (const auto& name : names) {
    activeVectorOverlayNames.emplace(name);
  }
}

// Matching and building use the same schema snapshot. The output is private,
// so attachment needs no writer lock and becomes visible with the swap.
void IndexWriter::prepareMergedVectorOverlays(Directory& outputDir, SegInfo& output, MergeReservations& reservations,
                                             boost::unordered_flat_set<std::string>& attempted,
                                             boost::unordered_flat_set<std::string>& matchedSelectors,
                                             const char*& phase) {
  Signal::emit("mergeVectorOverlayPrepare", &output);
  std::vector<std::string> selectors;
  boost::unordered_flat_set<std::string> wanted;
  {
    std::lock_guard lock(indexMutex);
    for (const auto& selector : inFlightVectorSelectors) {
      if (!matchedSelectors.contains(selector)) selectors.push_back(selector);
    }
    for (const auto& name : activeVectorOverlayNames) {
      if (!attempted.contains(name)) wanted.emplace(name);
    }
  }
  if (wanted.empty() && selectors.empty()) return;
  phase = "schema_snapshot";
  auto schema = getSchema();
  phase = "merged_postings_reader";
  Signal::emit("mergedPostingsReader", &output);
  auto prCore = inspectMergeRead(MergeReadOrigin::PRIVATE_OUTPUT, [&] { return getSegmentCore(output); });
  if (!selectors.empty()) {
    auto matches = inspectMergeRead(MergeReadOrigin::PRIVATE_OUTPUT, [&] {
      auto inputs = vectorInputs(output, *prCore);
      VectorIndexBuilder matcher(dir, inputs, *schema, 0, writerEpoch);
      return matcher.matchingOverlayNames(selectors);
    });
    for (const auto& name : matches) {
      if (!attempted.contains(name)) wanted.emplace(name);
    }
    matchedSelectors.insert(selectors.begin(), selectors.end());
  }
  if (wanted.empty()) return;
  std::vector<std::string> names(wanted.begin(), wanted.end());
  std::sort(names.begin(), names.end());
  // A name is built once even if another delete diff or selector arrives.
  attempted.insert(names.begin(), names.end());
  std::vector<std::string> stagedOverlayFiles;
  auto cleanup = scope_guard([&] { abandonStagedOverlayFiles(stagedOverlayFiles, "merge vector overlay build failure"); });
  std::vector<AuxInfo> built;
  phase = "merge_vector_overlay";
  try {
    built = buildConcreteVectorOverlays(outputDir, output, *prCore, names, *schema,
        VectorIndexBuilder::BuildSite::MERGE, stagedOverlayFiles, &reservations);
  } catch (const StorageReadExpiredError&) {
    throw MergeInspectionFailure{MergeReadOrigin::PRIVATE_OUTPUT, std::current_exception()};
  }
  output.unsyncedFiles.reserve(output.unsyncedFiles.size() + stagedOverlayFiles.size());
  output.auxOverlays.reserve(output.auxOverlays.size() + built.size());
  // Reserved above, so attaching by move cannot throw: the output never holds
  // names of deleted files or part of a build.
  for (auto& file : stagedOverlayFiles) output.unsyncedFiles.push_back(std::move(file));
  stagedOverlayFiles.clear();
  for (auto& info : built) output.auxOverlays.push_back(std::move(info));
}

void IndexWriter::prepareMergedPluginOverlays(Directory& outputDir, SegInfo& output, const char*& phase) {
  auto schema = getSchema();
  if (schema->segmentOverlays.empty()) return;
  phase = "merge_plugin_overlays";
  std::shared_ptr<SegmentCore> core;
  std::vector<AuxInfo> built;
  std::vector<std::string> staged;
  auto cleanup = scope_guard([&] { abandonStagedOverlayFiles(staged, "merge plugin overlay build failure"); });
  // The builders read the output, and readers need a bound read scope.
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  for (const auto& spec : schema->segmentOverlays) {
    if (output.maxDoc < spec->def.min_docs) continue;
    if (!core) core = inspectMergeRead(MergeReadOrigin::PRIVATE_OUTPUT, [&] { return getSegmentCore(output); });
    PostingsReader& reader = core->rootReader();
    auto fields = spec->resolveFields(reader);
    if (fields.empty()) continue;
    // What status reports as the overlay's field.
    std::string covered;
    for (const auto& field : fields) covered += covered.empty() ? field : "," + field;
    uint64_t gen = nextSegmentOverlayGen(output);
    size_t firstFile = staged.size();
    SegmentOverlayBuild request{output.segId, output.maxDoc, reader, std::move(fields), outputDir,
                                [&](uint32_t fnum) {
                                  std::string name = Postings::getSegmentOverlayFileName(
                                      output.segId, spec->overlayName, gen, fnum, output.creatorEpoch, writerEpoch);
                                  staged.push_back(name);
                                  return name;
                                }};
    std::optional<SegmentOverlayOutput> result;
    try {
      result = spec->kind->build(request);
    } catch (const StorageReadExpiredError&) {
      throw MergeInspectionFailure{MergeReadOrigin::PRIVATE_OUTPUT, std::current_exception()};
    } catch (const std::exception& e) {
      LOG_WARN("Overlay '{}' not built for merged seg={}: {}", spec->overlayName, output.name(), e.what());
    } catch (...) {
      LOG_WARN("Overlay '{}' not built for merged seg={}: unknown exception", spec->overlayName, output.name());
    }
    if (!result) {
      // Built nothing, or failed: the files it started go now.
      abandonStagedOverlayFiles(std::span(staged).subspan(firstFile), "plugin overlay build");
      staged.resize(firstFile);
      continue;
    }
    AuxInfo info;
    info.kind = std::string(spec->def.kind);
    info.name = spec->overlayName;
    info.field = std::move(covered);
    info.definition_hash = spec->definitionHash;
    info.gen = gen;
    info.files = std::move(result->files);
    info.opaque_meta = std::move(result->meta);
    built.push_back(std::move(info));
  }
  output.unsyncedFiles.reserve(output.unsyncedFiles.size() + staged.size());
  output.auxOverlays.reserve(output.auxOverlays.size() + built.size());
  // Reserved above, so attaching by move cannot throw.
  for (auto& file : staged) output.unsyncedFiles.push_back(std::move(file));
  staged.clear();
  for (auto& info : built) output.auxOverlays.push_back(std::move(info));
}

std::vector<std::string> IndexWriter::dropStalePluginOverlays(std::span<SegInfo*> segs) {
  std::vector<std::string> unpublished;
  auto schema = getSchema();
  auto current = [&](const AuxInfo& overlay) {
    // Built-in kinds record no definition.
    if (overlay.definition_hash.empty()) return true;
    for (const auto& spec : schema->segmentOverlays) {
      if (spec->overlayName == overlay.name) return spec->definitionHash == overlay.definition_hash;
    }
    return std::ranges::find(schema->unavailableOverlays, overlay.name) != schema->unavailableOverlays.end();
  };
  // Only the commit thread changes a published segment's overlays, so finding
  // none to drop needs no lock (most collections define no overlay).
  if (std::ranges::all_of(segs, [&](const SegInfo* seg) { return std::ranges::all_of(seg->auxOverlays, current); })) {
    return unpublished;
  }
  const std::lock_guard lock(indexMutex);
  for (auto* seg : segs) {
    std::erase_if(seg->auxOverlays, [&](const AuxInfo& overlay) {
      if (current(overlay)) return false;
      INDEX_DEBUG("Dropping overlay '{}' of seg={}: its definition changed or was removed", overlay.name, seg->name());
      for (const auto& file : overlay.files) {
        if (std::erase(seg->unsyncedFiles, file.name)) unpublished.push_back(file.name);
      }
      return true;
    });
  }
  return unpublished;
}

uint64_t IndexWriter::nextSegmentOverlayGen(SegInfo& seg) {
  std::lock_guard lock(indexMutex);
  return seg.nextOverlayGen++;
}

std::vector<AuxInfo> IndexWriter::buildConcreteVectorOverlays(
    Directory& outputDir,
    SegInfo& seg,
    SegmentCore& core,
    std::span<const std::string> overlayNames,
    const Schema& schema,
    VectorIndexBuilder::BuildSite buildSite,
    std::vector<std::string>& outFiles, MergeReservations* reservations) {
  std::vector<AuxInfo> built;
  if (overlayNames.empty()) return built;

  boost::unordered_flat_set<std::string> existingNames;
  for (const auto& overlay : seg.auxOverlays) {
    if (overlay.kind == VectorIndexBuilder::KIND) {
      existingNames.emplace(overlay.name);
    }
  }

  for (const auto& overlayName : overlayNames) {
    if (existingNames.contains(overlayName)) {
      continue;
    }

    auto fieldName = std::string_view(overlayName).substr(VectorIndexBuilder::NAME_PREFIX.size());
    auto* reader = core.spaceReader(spaceParentPath(fieldName));
    if (!reader) continue;
    VectorIndexBuilder::SegInput input{seg.segId, reader, seg.creatorEpoch};
    uint64_t overlayGen = nextSegmentOverlayGen(seg);
    VectorIndexBuilder vb(outputDir, std::span<const VectorIndexBuilder::SegInput>(&input, 1),
                          schema, overlayGen, writerEpoch, indexRamBudget, reservations);
    vb.rabitqBlocks = rabitqBlocks;
    std::vector<std::string> oneSelector{overlayName};
    MetricWork metric(*metrics, MetricStage::VECTOR_BUILD);
    auto started = std::chrono::steady_clock::now();
    auto newlyBuilt = vb.build(oneSelector, existingNames, outFiles, buildSite);
    if (auto nanos = nanosSince(started); logs::slow(logs::settings().slowIndexMs, nanos)) {
      LOG_INFO("slow vector build: collection='{}' seg={} overlay='{}' docs={} took={:.0f}ms built={}", logName,
               seg.name(), overlayName, seg.maxDoc, logs::millis(nanos), newlyBuilt.size());
    }
    for (auto& info : newlyBuilt) {
      existingNames.emplace(info.name);
      built.push_back(std::move(info));
    }
  }
  return built;
}

void IndexWriter::abandonStagedOverlayFiles(std::span<const std::string> files,
                                           std::string_view context) noexcept {
  for (const auto& file : files) {
    try {
      dir.abandonFile(file);
    } catch (const std::exception& e) {
      LOG_ERROR("Failed to abandon staged vector overlay file {} after {}: {}",
                file, context, e.what());
    } catch (...) {
      LOG_ERROR("Failed to abandon staged vector overlay file {} after {}: unknown exception",
                file, context);
    }
  }
}

void IndexWriter::buildSegmentOverlays(const UpdateMessage& msg,
                                       std::span<SegInfo*> segsToKeep,
                                       std::vector<std::string>& outFilesToSync) {
  assert(msg.commitInfo);

  std::vector<std::string> vectorSelectors = collectVectorSelectors(msg.buildAuxIndexes);
  std::shared_ptr<Schema> schema;
  std::vector<std::string> stagedActiveOverlayNames;
  if (!vectorSelectors.empty()) {
    schema = getSchema();
    stagedActiveOverlayNames = collectValidatedExactVectorOverlayNames(msg.buildAuxIndexes, *schema);
  }

  if (segsToKeep.empty()) {
    activateVectorOverlayNames(stagedActiveOverlayNames);
    return;
  }

  auto selectorMatches = [](const std::vector<std::string>& selectors, std::string_view name) {
    for (const auto& s : selectors) {
      if (s == name) return true;
    }
    return false;
  };

  struct StagedOverlay {
    SegInfo* seg;
    AuxInfo info;
  };
  std::vector<StagedOverlay> stagedOverlays;
  std::vector<std::string> stagedFiles;

  try {
    static constexpr std::pair<std::string_view, std::string_view> testOverlays[] = {
      {TestOverlayAuxReader::NAME, TestOverlayAuxReader::KIND},
      {TestOverlayAuxReader::ADVISORY_NAME, TestOverlayAuxReader::ADVISORY_KIND},
    };
    for (auto [testName, testKind] : testOverlays) {
      if (!TestOverlayAuxReader::enabledForTests || !selectorMatches(msg.buildAuxIndexes, testName)) continue;
      for (size_t i = 0; i < segsToKeep.size(); i++) {
        auto* seg = segsToKeep[i];
        bool exists = false;
        for (const auto& overlay : seg->auxOverlays) {
          if (overlay.kind == testKind && overlay.name == testName) {
            exists = true;
            break;
          }
        }
        if (exists) continue;

        auto gen = nextSegmentOverlayGen(*seg);
        std::string fileName = Postings::getSegmentOverlayFileName(
          seg->segId, testName, gen, 0, seg->creatorEpoch, writerEpoch);
        FileDescriptor descriptor;
        {
          auto file = dir.createFile(fileName);
          OutputStream os;
          os.setFile(&*file);
          os.write(TestOverlayAuxReader::PAYLOAD.data(), TestOverlayAuxReader::PAYLOAD.size());
          os.close();
          dir.finishFile(*file);
          descriptor = file->descriptor();
        }
        stagedFiles.push_back(fileName);

        AuxInfo info;
        info.kind = std::string(testKind);
        info.name = std::string(testName);
        info.gen = gen;
        info.files.push_back(std::move(descriptor));
        static constexpr std::string_view testMeta = "test";
        info.opaque_meta.assign((const std::byte*)testMeta.data(),
                                (const std::byte*)testMeta.data() + testMeta.size());
        stagedOverlays.push_back({seg, std::move(info)});
      }
    }

    if (!vectorSelectors.empty() && schema) {
      for (size_t i = 0; i < segsToKeep.size(); i++) {
        auto* seg = segsToKeep[i];
        auto prCore = getSegmentCore(*seg);
        auto inputs = vectorInputs(*seg, *prCore);
        VectorIndexBuilder matcher(dir, inputs, *schema, 0, writerEpoch);
        auto overlayNames = matcher.matchingOverlayNames(vectorSelectors);
        stagedActiveOverlayNames.insert(stagedActiveOverlayNames.end(),
                                        overlayNames.begin(), overlayNames.end());
        auto built = buildConcreteVectorOverlays(dir, *seg, *prCore, overlayNames, *schema,
                                                 VectorIndexBuilder::BuildSite::COMMIT, stagedFiles);
        for (auto& info : built) {
          stagedOverlays.push_back({seg, std::move(info)});
        }
      }
    }
  } catch (...) {
    abandonStagedOverlayFiles(stagedFiles, "segment overlay build failure");
    throw;
  }

  for (auto& file : stagedFiles) {
    outFilesToSync.push_back(file);
  }
  activateVectorOverlayNames(stagedActiveOverlayNames);
  {
    const std::lock_guard lock(indexMutex);
    for (auto& staged : stagedOverlays) {
      for (const auto& file : staged.info.files) {
        staged.seg->unsyncedFiles.push_back(file.name);
      }
      staged.seg->auxOverlays.push_back(std::move(staged.info));
    }
  }
}

// A flushed segment keeps arrival order. When that order already is the
// schema's index sort (documents arriving in time order, say), record it:
// one front-to-back read of the key columns, which stops at the first doc
// out of order, and the core it opens is the one readers share.
IndexSortPtr IndexWriter::flushedIndexSort(SegInfo& seg, const Schema& schema) {
  if (!schema.indexSort || seg.maxDoc == 0) return nullptr;
  try {
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    auto core = cacheSegmentCore(seg);
    if (std::ranges::any_of(core->spaces().subspan(1), [](const auto& space) { return space.maxDoc > 0; })) return {};
    return indexSortPrefix(schema.indexSort, scanIndexSortPrefix(core->rootReader(), schema.indexSort->keys));
  } catch (const std::exception& e) {
    LOG_WARN("Could not check the index sort order of flushed seg={}: {}", seg.segId, e.what());
    return nullptr;
  }
}

// Caller holds publicationMutex (or is constructing this writer).
void IndexWriter::publish(api::IndexInfo& info, std::pmr::memory_resource& arena, std::shared_ptr<Schema> schema) {
  if (failed.load(std::memory_order_acquire)) throw IndexWriterClosedError("index writer has failed");
  // Never publish over an unknown outcome. Callers resolve before assembling
  // info; this one appeared since (a concurrent schema publication).
  if (unresolvedPublication) {
    // The cause can name storage paths: it stays in the log.
    throw FileIOException(ErrorKind::UNAVAILABLE, "publication_unresolved",
                          "an earlier commit's publication is unresolved; see the server log");
  }
  auto previous = lastSnapshot.load();
  auto previousSchema = previous ? previous->schema : nullptr;
  if (schema) {
    SchemaBinding binding = previousSchema ? previousSchema->binding : SchemaBinding{};
    if (binding.scope.empty()) binding.scope = snapshots.schemaScope;
    binding.version.local = ++nextSchemaVersion;
    binding.version.epoch = writerEpoch;
    schema = schema->withHistory(std::move(binding), previousSchema.get());
  } else schema = previousSchema;
  std::optional<StoredDictionaryRegistry::SchemaState> dictionarySlots;
  if (schema != previousSchema) dictionarySlots = StoredDictionaryRegistry::prepareSchema(*schema);
  info.version = IndexFormat::VERSION;
  info.index_gen = ++nextManifestGen;
  info.writer_epoch = writerEpoch;
  info.id_clock_ms = idGenerator.clockMs();
  if (schema != previousSchema) schema = snapshots.schemas->publish(dir, incarnation, std::move(schema));
  info.schema = schema->binding.wire();
  info.schema_file = {schema->file.name, schema->file.size, schema->file.xxh3};
  info.incarnation = incarnation;
  info.last_seg_id = lastSegId.load(std::memory_order_relaxed);
  info.next_source_seq = nextSourceSeq.load(std::memory_order_relaxed);
  auto now = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  info.commit_time = std::max(now, lastCommitTime.load() + 1);

  auto stampAux = [&](std::span<const api::AuxIndexInfo>& entries) {
    auto previous = entries;
    auto* copies = api::build::allocArray(entries, previous.size(), arena);
    for (size_t i = 0; i < previous.size(); i++) {
      copies[i] = previous[i];
      if (copies[i].commit_time == 0) copies[i].commit_time = info.commit_time;
    }
  };
  auto previousSegments = info.segments;
  auto* segments = api::build::allocArray(info.segments, previousSegments.size(), arena);
  for (size_t i = 0; i < previousSegments.size(); i++) {
    segments[i] = previousSegments[i];
    if (segments[i].commit_time == 0) segments[i].commit_time = info.commit_time;
    stampAux(segments[i].overlays);
  }
  stampAux(info.aux_indexes);

  // Allocate owning published state before writing the candidate. Commit timestamps
  // are assigned once and carried forward in both wire and in-memory metadata.
  std::vector<uint64_t> segmentIds;
  std::vector<AuxInfo> auxIndexes;
  std::vector<PublishedOverlay> overlays;
  for (const auto& segment : info.segments) {
    segmentIds.push_back(segment.seg_id);
    for (const auto& overlay : segment.overlays) overlays.push_back({segment.seg_id, fromWire(overlay)});
  }
  for (const auto& aux : info.aux_indexes) auxIndexes.push_back(fromWire(aux));
  std::vector<std::byte> serialized;
  if (!api::encode(info, serialized)) throw std::runtime_error("Failed to serialize IndexInfo");
  auto digest = CommitSnapshot::digestOf(serialized);

  // The segments this writer owns, current or awaiting retirement, and the
  // ones of this snapshot it holds open, for the reader that opens it.
  boost::unordered_flat_map<uint64_t, SegInfo*> ownedSegments;
  std::vector<std::weak_ptr<SegmentCore>> openCores(info.segments.size());
  {
    std::lock_guard lock(indexMutex);
    for (const auto& [id, seg] : segInfos) ownedSegments.emplace(id, seg.get());
    for (const auto& seg : segmentsToDelete) ownedSegments.emplace(seg->segId, seg.get());
    for (size_t i = 0; i < info.segments.size(); i++) {
      auto owned = ownedSegments.find(info.segments[i].seg_id);
      if (owned != ownedSegments.end()) openCores[i] = owned->second->sharedSegmentCore.load();
    }
  }
  auto snapshot = std::make_shared<const CommitSnapshot>(
      std::make_shared<const std::vector<std::byte>>(std::move(serialized)), schema,
      CommitId{incarnation, info.index_gen}, info.commit_time, filesOf(info), CommitSnapshot::populatedOf(info), digest,
      std::move(openCores), CommitSnapshot::segmentKeysOf(info));
  CandidatePublication candidate{snapshot, previous, std::move(dictionarySlots), std::move(segmentIds),
                                 std::move(auxIndexes), std::move(overlays), {},
                                 Manifest::tip(info.index_gen, info.writer_epoch),
                                 info.update_version >= openingVersion, {}};
  if (previous) {
    // A merge may have captured an older liveGen without opening it yet.
    // Segment retirement handles data and liveDocs separately, preserving only
    // published/current liveDocs and the generation a merge actually captured.
    std::pmr::monotonic_buffer_resource retirementArena;
    auto obsolete = Manifest::decode(previous->bytes, retirementArena);
    for (const auto& segment : obsolete.segments) {
      if (ownedSegments.contains(segment.seg_id)) {
        for (const auto& file : segment.files) candidate.retainedFiles.emplace(file.name);
      }
    }
  }
  const auto& tip = candidate.tip;
  manifestNames.push_back(Manifest::name(info.index_gen, info.writer_epoch));
  auto superseded = std::make_shared<const std::string>("index writer was superseded");
  auto failSuperseded = [&] {
    supersededFailure.store(true, std::memory_order_release);
    failLocked(superseded);
    try { if (onSuperseded) onSuperseded(); } catch (...) {}
  };
  bool retainCandidate = false;
  bool advanced = false;
  try {
    Manifest::commit(dir, info.index_gen, *snapshot->bytes, info.writer_epoch);
    retainCandidate = true;
    auto advance = writerState.advance(dir, tip, [&] { latchSupersededLocked(superseded); }, false,
                                       candidate.versionsCovered);
    if (advance.notApplied) {
      retainCandidate = false;
      std::rethrow_exception(advance.notApplied);
    }
    advanced = true;
    if (advance.ownsState) Signal::emit("manifestDurable", this);
    installPublication(candidate, info, advance.ownsState);
    if (!advance.ownsState) {
      failSuperseded();
      return;
    }
  } catch (...) {
    if (retainCandidate) {
      auto cause = std::current_exception();
      if (!advanced && writerState.outcomeUnknown) {
        // The candidate is durable and STATE may name it now or later. Keep
        // it and everything it references until a later commit settles it;
        // until then this writer publishes nothing else.
        try {
          candidate.reason = failureMessage(cause);
          LOG_ERROR("collection '{}': commit {} is written but whether STATE names it is unknown: {}; commits fail "
                    "and file retirement waits until a later commit resolves it",
                    logName, tip, candidate.reason);
          unresolvedPublication.emplace(std::move(candidate));
        } catch (...) {
          failPublicationLocked(cause);
        }
      } else {
        failPublicationLocked(cause);
      }
    } else {
      // A failed candidate can be complete but unacknowledged. Its dependencies
      // are durable, so even a crash during cleanup is recoverable. Never reuse
      // its generation; a later successful publication also cleans its names.
      try {
        auto state = IncarnationState::read(dir);
        if (!state || state->value.epoch != writerState.value.epoch || state->value.owner != writerState.value.owner) {
          failSuperseded();
        }
        if (state && state->value.tip != tip) {
          dir.abandonFile(Manifest::name(info.index_gen, info.writer_epoch));
        }
      } catch (const std::exception& e) {
        LOG_WARN("Failed snapshot cleanup: {}", e.what());
      } catch (...) {
        LOG_WARN("Failed snapshot cleanup: unknown exception");
      }
    }
    throw;
  }
  retirePublication(candidate, info.index_gen);
}

// Caller holds publicationMutex. STATE names candidate durably. When a new
// owner retained the tip (ownsState false), the state is recorded but nothing
// is advertised and no merge is requested: the caller fails as superseded.
void IndexWriter::installPublication(CandidatePublication& candidate, const api::IndexInfo& info, bool ownsState) {
  const auto& snapshot = candidate.snapshot;
  const auto& schema = snapshot->schema;
  const auto& previous = candidate.previous;
  auto previousSchema = previous ? previous->schema : nullptr;
  // Update dictionary formats before making the new schema visible.
  if (candidate.dictionarySlots) {
    storedDictionaries.setSchema(std::move(*candidate.dictionarySlots));
    candidate.dictionarySlots.reset();
  }
  {
    std::lock_guard lock(indexMutex);
    bool policyChanged = false;
    for (const auto& segment : info.segments) {
      SegInfo* seg = nullptr;
      if (auto it = segInfos.find(segment.seg_id); it != segInfos.end()) {
        seg = it->second.get();
        if (seg->firstCommitTime != segment.commit_time) policyChanged = true;
      } else {
        // A concurrent merge can move a still-published source to retirement.
        auto retired = std::ranges::find_if(segmentsToDelete,
            [&](const auto& retiring) { return retiring->segId == segment.seg_id; });
        if (retired != segmentsToDelete.end()) seg = retired->get();
      }
      if (!seg) continue; // initial/reopen publication has no mutable segment state
      seg->lastCommitTime = info.commit_time;
      seg->firstCommitTime = segment.commit_time;
      seg->publishedLiveGen = segment.live_gen;
      for (const auto& overlay : segment.overlays) {
        auto owning = std::ranges::find_if(seg->auxOverlays, [&](const auto& published) {
          return published.name == overlay.name && published.gen == overlay.gen;
        });
        if (owning != seg->auxOverlays.end()) owning->commit_time = overlay.commit_time;
      }
    }
    indexGen = info.index_gen;
    coreGen = info.core_gen;
    schemaGen_ = schema->gen_;
    durableUpdateVersion = info.update_version;
    lastCommittedSegIds.swap(candidate.segmentIds);
    currentAuxIndexes_.swap(candidate.auxIndexes);
    currentSegmentOverlays_.swap(candidate.overlays);
    lastCommitTime = info.commit_time;
    const auto* oldPolicy = previous && previous->schema ? previous->schema->mergePolicy.get() : nullptr;
    bool sortChanged = previousSchema && previousSchema->indexSort != schema->indexSort &&
        (!previousSchema->indexSort || !schema->indexSort || *previousSchema->indexSort != *schema->indexSort);
    if (sortChanged) {
      std::erase_if(stalledMerges, [](const StalledMerge& stalled) { return stalled.order || stalled.scratch; });
    }
    // What a merge needs can change with any definition.
    bool requirementsChanged = schema != previousSchema && std::erase_if(stalledMerges, [](const StalledMerge& stalled) {
      return stalled.scratch && stalled.scratch->requiredLimit;
    }) != 0;
    lastSnapshot.store(snapshot);
    if (ownsState && (policyChanged || oldPolicy != schema->mergePolicy.get() || sortChanged)) {
      ++policyInputsGeneration;
      _requestMergeCheckLocked();
    } else if (ownsState && requirementsChanged) {
      _requestMergeCheckLocked();
    }
  }
  if (!ownsState) return;
  // Open the reader on the publishing thread (the commit node or the schema
  // caller), once durable so a failed publication does not pay for it, and
  // before advertising, so searches find it on their lock-free path. An idle
  // collection skips it, releases the reader it has, and its next search
  // reopens. Best-effort and nothrow: on failure searches reopen, and those
  // that accept the previous reader keep it.
  std::shared_ptr<IndexReader> opened;
  auto& readers = snapshots.readers;
  const bool idle = !readers.searchedRecently();
  if (!readers.isClosed() && !idle) {
    try {
      opened = readers.prepare(*snapshot);
    } catch (const std::exception& e) {
      if (!readers.isClosed()) LOG_WARN("Reader open on publication failed; searches will reopen: {}", e.what());
    } catch (...) {
      if (!readers.isClosed()) LOG_WARN("Reader open on publication failed; searches will reopen: unknown exception");
    }
  }
  snapshots.publish(snapshot, std::move(opened), idle);
}

// Retirement is best-effort after durability. Reappearing obsolete names
// after a crash are harmless; the newest root never references them.
void IndexWriter::retirePublication(const CandidatePublication& candidate, uint64_t indexGen) noexcept {
  try {
    if (candidate.previous) {
      auto names = CommitSnapshotRegistry::obsoleteFiles(*candidate.previous, *candidate.snapshot,
                                                         candidate.retainedFiles);
      pendingRetirement.insert(pendingRetirement.end(),
          std::make_move_iterator(names.begin()), std::make_move_iterator(names.end()));
    }
    std::erase_if(manifestNames, [&](const auto& name) {
      auto gen = Manifest::generationOf(name);
      if (gen == indexGen) return false;
      pendingRetirement.push_back(name);
      return true;
    });
  } catch (const std::exception& e) {
    LOG_WARN("Snapshot cleanup failed: {}", e.what());
  } catch (...) {
    LOG_WARN("Snapshot cleanup failed: unknown exception");
  }
}

// Caller holds publicationMutex.
void IndexWriter::failPublicationLocked(const std::exception_ptr& cause) {
  bool superseded = false;
  try { std::rethrow_exception(cause); } catch (const WriterSupersededError&) {
    superseded = true;
  } catch (...) {}
  if (superseded) {
    LOG_WARN("collection '{}': index writer was superseded by another owner", logName);
    supersededFailure.store(true, std::memory_order_release);
    failLocked(std::make_shared<const std::string>("index writer was superseded"));
    try { if (onSuperseded) onSuperseded(); } catch (...) {}
    return;
  }
  auto reason = "snapshot publication failed: " + failureMessage(cause);
  LOG_ERROR("collection '{}': index writer failed: {}", logName, reason);
  failLocked(std::make_shared<const std::string>(std::move(reason)));
}

void IndexWriter::resolvePublicationLocked() {
  if (!unresolvedPublication) return;
  if (failed.load(std::memory_order_acquire)) throw IndexWriterClosedError("index writer has failed");
  auto& pending = *unresolvedPublication;
  auto superseded = std::make_shared<const std::string>("index writer was superseded");
  IncarnationState::Advance advance;
  try {
    // Resumed: the swap either installs (now or by the earlier request) or
    // stays unknown; it never certifies non-application.
    advance = writerState.advance(dir, pending.tip, [&] { latchSupersededLocked(superseded); }, true,
                                  pending.versionsCovered);
    if (advance.notApplied) std::rethrow_exception(advance.notApplied);
  } catch (...) {
    auto cause = std::current_exception();
    if (writerState.outcomeUnknown) {
      pending.reason = failureMessage(cause);
      LOG_LIMITED(LOG_WARN, "collection '{}': commit {} is still unresolved: {}", logName, pending.tip, pending.reason);
      throw;
    }
    failPublicationLocked(cause);
    throw;
  }
  LOG_INFO("collection '{}': commit {} resolved as published", logName, pending.tip);
  auto candidate = std::move(pending);
  unresolvedPublication.reset();
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(candidate.snapshot->bytes, arena);
  try {
    if (advance.ownsState) Signal::emit("manifestDurable", this);
    installPublication(candidate, info, advance.ownsState);
    // A new owner retained the tip: the candidate is published, by them.
    if (!advance.ownsState) throw WriterSupersededError();
  } catch (...) {
    failPublicationLocked(std::current_exception());
    throw;
  }
  retirePublication(candidate, info.index_gen);
}

void IndexWriter::segmentToWire(const SegInfo& seg, api::SegmentInfo& wire, std::pmr::memory_resource& arena) {
  wire.seg_id = seg.segId;
  wire.creator_epoch = seg.creatorEpoch;
  wire.live_epoch = seg.liveEpochFor(seg.liveGen, writerEpoch);
  wire.max_doc = seg.maxDoc;
  if (seg.mergeRows != seg.maxDoc) wire.merge_rows = seg.mergeRows;
  wire.live_gen = seg.liveGen;
  wire.source_gen = seg.sourceGen;
  wire.min_version = seg.minVersion;
  wire.max_version = seg.maxVersion;
  wire.commit_time = seg.firstCommitTime;
  wire.live_docs = seg.liveDocs;
  wire.schema = seg.schema.wire();
  auto sortToWire = [&](const IndexSortPtr& sort, auto& target) {
    if (!sort) return;
    auto* keys = api::build::allocArray(target, sort->keys.size(), arena);
    for (size_t k = 0; k < sort->keys.size(); k++) {
      const auto& key = sort->keys[k];
      keys[k] = {api::build::arenaStr(arena, key.field), (uint32_t)key.order, key.missingFirst,
                 (uint32_t)key.type, key.typeParameters};
    }
  };
  sortToWire(seg.sort, wire.index_sort);
  wire.next_overlay_gen = seg.nextOverlayGen;
  wire.source_versions = seg.sourceVersions;
  if (seg.patchedSourceMap || !seg.patchedSourceFiles.empty()) {
    // The patched list is a temporary: the wire keeps arena copies of its names.
    auto segFiles = seg.segmentFiles();
    auto* files = api::build::allocArray(wire.files, segFiles.size() + seg.liveFile.has_value(), arena);
    for (const auto& file : segFiles) *files++ = {api::build::arenaStr(arena, file.name), file.size, file.xxh3};
    if (const auto& live = seg.liveFile) *files = {live->name, live->size, live->xxh3};
  } else {
    auto* files = api::build::allocArray(wire.files, seg.baseFiles.size() + seg.liveFile.has_value(), arena);
    for (const auto& file : seg.baseFiles) *files++ = {file.name, file.size, file.xxh3};
    if (const auto& live = seg.liveFile) *files = {live->name, live->size, live->xxh3};
  }
  wire.catalog = catalogRangeToManifest(seg.catalog);
  auto* overlays = api::build::allocArray(wire.overlays, seg.auxOverlays.size(), arena);
  for (size_t j = 0; j < seg.auxOverlays.size(); j++) overlays[j] = toWire(seg.auxOverlays[j], arena);
}

// Called on the serial commit node. Only a data commit may apply deletes,
// advance the update watermark, or introduce a newly flushed segment.
void IndexWriter::publishIdleReplacements(UpdateMessage& msg) {
  auto cleanup = scope_guard([&] { tryDeleteSegments(); });
  std::unique_lock publication(publicationMutex);
  resolvePublicationLocked();
  auto snapshot = lastSnapshot.load();
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(snapshot->bytes, arena);
  std::vector<SegInfo*> pins;
  auto unpin = scope_guard([&] {
    std::lock_guard lock(indexMutex);
    for (auto* seg : pins) --seg->preparationPins;
  });
  std::vector<api::SegmentInfo> segments;
  segments.reserve(info.segments.size());
  boost::unordered_flat_set<uint64_t> installed;
  {
    // Select the entire chain and pin its final output in the same physical
    // cut. Further swaps request another publication. A live-gen mismatch
    // stays pending until a data commit covers it.
    std::lock_guard lock(indexMutex);
    idleLayoutDue = false;
    boost::unordered_flat_map<uint64_t, const IdleReplacement*> next;
    for (const auto& swap : idleReplacements) next.emplace(swap.source, &swap);
    pins.reserve(info.segments.size());
    std::vector<uint64_t> chain;
    for (const auto& original : info.segments) {
      uint64_t id = original.seg_id, gen = original.live_gen;
      chain.clear();
      for (auto it = next.find(id); it != next.end() && it->second->coveredGen == gen; it = next.find(id)) {
        chain.push_back(id);
        gen = it->second->outputGen;
        id = it->second->output;
      }
      if (!chain.empty()) {
        if (!id) {
          installed.insert(chain.begin(), chain.end());
          continue;
        }
        auto it = segInfos.find(id);
        if (it != segInfos.end() && it->second->liveGen == gen) {
          auto* seg = it->second.get();
          pins.push_back(seg);
          ++seg->preparationPins;
          installed.insert(chain.begin(), chain.end());
          continue;
        }
      }
      segments.push_back(original);
    }
  }
  if (!installed.empty()) {
    std::vector<std::string> files;
    collectSyncDependencies(pins, files);
    if (!files.empty()) dir.sync(files);
    for (auto* seg : pins) segmentToWire(*seg, segments.emplace_back(), arena);
    std::ranges::sort(segments, {}, &api::SegmentInfo::seg_id);
    info.segments = segments;
    ++info.core_gen;
    publish(info, arena);
    for (auto* seg : pins) seg->unsyncedFiles.clear();
    std::lock_guard lock(indexMutex);
    std::erase_if(idleReplacements, [&](const auto& edge) { return installed.contains(edge.source); });
  }
  msg.resultingCommit = lastSnapshot.load()->id;
  std::lock_guard lock(indexMutex);
  publishedThroughLocked(msg);
}

void IndexWriter::publishedThroughLocked(const UpdateMessage& msg) {
  // Commits are initiated in update order, so a data commit holds every
  // earlier update that succeeded. A publishOnly commit flushes nothing: it
  // covers its version only when no data update is outside a published commit.
  if (!msg.publishOnly || lastDataVersion.load(std::memory_order_acquire) <= durableThroughVersion) {
    durableThroughVersion = std::max(durableThroughVersion, msg.updateVersion);
  }
}

uint64_t IndexWriter::writeIndexInfoFile(std::span<SegInfo*> segs, CommitInfo& commitInfo,
                                         std::span<AuxInfo> auxIndexes) {
  assert(std::is_sorted(segs.begin(), segs.end(),
                        [](const SegInfo* a, const SegInfo* b) { return a->segId < b->segId; }));
  assert(commitInfo.highestUpdateVersion >= commitInfo.updateMessage->updateVersion);
  std::pmr::monotonic_buffer_resource arena;
  api::IndexInfo info;
  info.update_version = commitInfo.highestUpdateVersion;
  info.core_gen = commitInfo.coreGen;
  auto* segments = api::build::allocArray(info.segments, segs.size(), arena);
  // publish() owns the publication timestamp. New physical objects use the
  // same timestamp, patched there before encoding.
  for (size_t i = 0; i < segs.size(); i++) {
    const auto& seg = *segs[i];
    auto& wire = segments[i];
    segmentToWire(seg, wire, arena);
  }
  auto* aux = api::build::allocArray(info.aux_indexes, auxIndexes.size(), arena);
  for (size_t i = 0; i < auxIndexes.size(); i++) aux[i] = toWire(auxIndexes[i], arena);
  publish(info, arena);
  return info.commit_time;
}

IndexWriter::MergeNext IndexWriter::_drainMergeLocked(MergeMessage& msg) {
  // End coverage in the same critical section as a no-work decision. A
  // later flush charges only waiters still registered (e.g. its own).
  assert(outstandingMerges > 0);
  --outstandingMerges;
  // The force publication can queue behind a commit applying deletes. Its
  // physical successor must be able to run while that publication is pending.
  if (msg.forcedBy) _requestMergeCheckLocked();
  _releaseMergeWaiterHoldsLocked();
  if (msg.forcedBy) return MergeNext::PUBLISH;
  bool full = ordinaryLayoutDue && !outstandingMerges && waitingForMerges.empty() &&
              busyInverters.empty() && flushingInverters.empty() && idleInverters.empty();
  if (!layoutPublishing && (full || idleLayoutDue)) {
    msg.publishesIdleLayout = !full;
    layoutPublishing = true;
    return MergeNext::PUBLISH;
  }
  return MergeNext::DONE;
}

// called from the mergeSegmentsNode which has concurrency==1 (single-threaded)
// Only one merge will be running at a time.
// We do run concurrently with everything else, including commits and segment deletions.
// So we don't delete segments that the commit code is about to use, the commit code marks
// those segments.
// We also mark segments that are going to be merged, so the commit code knows about them.
// Recover the previous source dictionary before training a new one. Retain the
// opening policy token so a later schema change voids this recovery.
void IndexWriter::recoverSourceDictionary() {
  if (!sourceSeedToken) return;
  std::call_once(sourceDictionaryRecovered, [this] {
    std::vector<FileDescriptor> files;
    {
      const std::lock_guard lock(indexMutex);
      for (const auto& [id, seg] : segInfos) {
        if (seg->sourceGen == 0) continue;
        for (const auto& file : seg->baseFiles) {
          if (isSourceDataFile(file.name) && !std::ranges::contains(files, file.name, &FileDescriptor::name)) {
            files.push_back(file);
          }
        }
      }
    }
    seedSourceDictionary(std::move(files));
  });
}

// The source store's dictionary: the latest one in the largest source file
// the segments list carrying one (a file holds the dictionary its blocks were
// last compressed with).
void IndexWriter::seedSourceDictionary(std::vector<FileDescriptor> files) {
  std::ranges::sort(files, [](const FileDescriptor& a, const FileDescriptor& b) {
    return a.size != b.size ? a.size > b.size : a.name < b.name;
  });
  for (const auto& file : files) {
    try {
      auto input = dir.openFile(file.name, {.size = file.size});
      if (!input) continue;
      // Only the dictionaries are needed: a file on remote storage is not read whole.
      OperationReadScope reads;  // outlives `source`, which views the file when it is read whole
      std::optional<source::FileReader> source;
      if (SourceReader::readsByRange(*input)) source = SourceReader::openByRange(*input, reads.scope, nullptr);
      if (!source) {
        auto view = reads.scope.pin(ReadPart::wholeFile(*input, PartKind::STORED).whole());
        source = source::FileReader::open(std::string_view(view.data(), view.size()));
      }
      if (!source || source->dictionaries().empty()) continue;
      storedDictionaries.publish(Postings::SOURCE_RESOURCE, *sourceSeedToken,
                                 std::make_shared<const StoredDictionary>(source->dictionaries().back().second));
      return;
    } catch (const std::exception& e) {
      LOG_WARN("source file {} could not be read for its dictionary: {}", file.name, e.what());
    }
  }
}

// Gives the merged segment its source map. Source files of the inputs are
// referenced rather than copied, except for the ones the merge relocates (see
// mergeSources); the segment lists every source file its map names, so commit
// pinning, retirement and replication follow the files. docMap is the merge's
// own doc mapping.
void IndexWriter::mergeSourceFiles(Directory& outputDir, const std::vector<SegInfo*>& segs,
                                   const MergeOrder& order, MergeReservations& ram,
                                   const Schema& schema, SegInfo& out, std::string& relocatedFile) {
  auto release = scope_guard([&] { ram.returnWork(ram.workspace); });
  int64_t inputBytes = segs.size() * (sizeof(SourceMap) + sizeof(const SourceMap*));
  ram.require(ram.workspace, inputBytes, "merge_source_map_budget");
  size_t maxPieces = 0;
  std::vector<SourceMap> maps(segs.size());
  std::vector<const SourceMap*> inputs(segs.size(), nullptr);
  for (size_t i = 0; i < segs.size(); i++) {
    if (segs[i]->sourceGen == 0) continue;
    // Unreadable must not mean garbage: without its map the merge cannot carry
    // the segment's file references, so it fails here and is retried later.
    auto name = Postings::getSourceMapFileName(Postings::segmentKey(segs[i]->segId, segs[i]->creatorEpoch), segs[i]->sourceGen);
    auto file = dir.openFile(name);
    if (!file) throw std::runtime_error("source map " + name + ": missing");
    // Only this decoder holds a wire view. Its decoded directory survives
    // beside the other inputs through output normalization and serialization.
    const int64_t wire = file->size();
    ram.require(ram.workspace, inputBytes + wire, "merge_source_map_budget");
    maps[i] = SourceMap::read(*file, name, segs[i]->maxDoc, [&](size_t decoded) {
      inputBytes += decoded;
      ram.require(ram.workspace, inputBytes + wire, "merge_source_map_budget");
    });
    ram.require(ram.workspace, inputBytes, "merge_source_map_budget");
    inputs[i] = &maps[i];
    const auto& source = order.source(i);
    if (source.kind != MergeOrder::Class::CONTIGUOUS) {
      maxPieces += std::min<int64_t>(source.numLive, maps[i].coveredDocs());
    } else if (source.numLive == source.maxDoc) {
      maxPieces += maps[i].runs.size();
    } else {
      // Each uninterrupted live subrange of an input run is one piece.
      int nextHole = -1;
      for (const auto& run : maps[i].runs) {
        auto end = run.docStart + run.count;
        for (int doc = run.docStart; doc < end;) {
          doc = source.live->nextSetBit(doc, end);
          if (doc >= end) break;
          ++maxPieces;
          if (nextHole < doc) nextHole = source.live->nextClearBit(doc);
          doc = nextHole;
        }
      }
    }
  }
  int64_t bytes = inputBytes + sourceMapWorkspace(maxPieces, inputs);
  auto minimum = ram.minimum(ram.workspace, bytes);
  Signal::emit("mergeSourceMapMinimum", &ram.budget, &minimum, &maxPieces);
  ram.require(ram.workspace, bytes, "merge_source_map_budget");
  recoverSourceDictionary();
  // The first merge holding enough source trains the store's dictionary, and
  // merges holding much more train larger ones; it compresses what this merge
  // relocates and later flushes.
  auto format = schema.source.dictionaryFormat();
  if (format.dictionaryBytes) {
    if (auto token = storedDictionaries.token(Postings::SOURCE_RESOURCE, format)) {
      auto trained = trainSourceDictionary(dir, schema.source, inputs,
                                           storedDictionaries.sampled(Postings::SOURCE_RESOURCE));
      if (trained.sample) storedDictionaries.noteSample(Postings::SOURCE_RESOURCE, *token, trained.sample);
      if (!trained.bytes.empty()) {
        storedDictionaries.publish(Postings::SOURCE_RESOURCE, *token,
                                   std::make_shared<const StoredDictionary>(std::move(trained.bytes)), true);
      }
    }
  }
  auto dictionary = storedDictionaries.lookup(Postings::SOURCE_RESOURCE, schema.source.mergeDictionaryFormat());
  auto relocation = sourceFormatRelocation(outputDir, schema.source, [&] {
    relocatedFile = Postings::getSourceFileName(nextSourceSeq.fetch_add(1), writerEpoch);
    return relocatedFile;
  }, std::move(dictionary));
  auto merged = mergeSources(schema.source, inputs, [&](size_t i, int32_t local) { return order.mapLocal(i, local); },
                             *relocation, maxPieces);
  for (const auto& name : merged.unreadable) {
    LOG_WARN("source file {} could not be verified; segment {} keeps referencing it as it is", name, out.segId);
  }
  if (merged.map.runs.empty()) {
    relocatedFile.clear();
    return;
  }
  merged.map.write(outputDir, Postings::getSourceMapFileName(Postings::segmentKey(out.segId, out.creatorEpoch), 1),
                   &out.unsyncedFiles, &out.baseFiles);
  out.sourceGen = 1;
  for (const auto& ref : merged.map.files) {
    if (merged.written && ref.name == merged.written->name) {
      out.baseFiles.push_back(*merged.written);
      continue;
    }
    bool found = false;
    for (const SegInfo* seg : segs) {
      auto file = std::ranges::find(seg->sharedFiles, ref.name, &FileDescriptor::name);
      if (file == seg->sharedFiles.end()) continue;
      out.baseFiles.push_back(*file);
      found = true;
      break;
    }
    // A map naming a file no input lists would leave the merged segment pointing at
    // a file that retirement deletes while it is still referenced: fail the merge.
    if (!found) {
      throw std::runtime_error("merged source map names " + ref.name + ", which no input segment lists");
    }
  }
  out.sharedFiles = sharedFilesOf(out.segId, out.creatorEpoch, out.baseFiles);
  out.sourceVersions = !merged.map.versions.empty();
}

IndexWriter::MergeNext IndexWriter::mergeSegmentsBody(MergeMessage& msg, SelectionFailures& skipped) {
  // Started once there are sources to merge (or on a failure), so a pass that
  // finds nothing to merge does not count as a merge.
  std::optional<MetricWork> metric;
  std::chrono::steady_clock::time_point mergeStarted;
  uint64_t mergeInputDocs = 0, mergeInputBytes = 0, mergeOutputDocs = 0, mergeOutputBytes = 0;
  std::string mergeOutputName = "-";
  auto metricFailed = [&] {
    if (!metric) metric.emplace(*metrics, MetricStage::MERGE);
    metric->failed = true;
  };
  // Once admitted, a source's position is its ordinal for both sorting and late deletes.
  MergeStage stage(mergeStagePool.get());
  std::vector<MergeSource> sources;
  std::shared_ptr<Schema> mergeSchema;
  int64_t indexBuildLimit = 0;
  bool retire = false;
  auto cleanup = scope_guard([&] { if (retire) tryDeleteSegments(); });
  std::unique_lock<TimedMutex> tailLock(indexMutex, std::defer_lock);
  MergeSourceSet admittedSources;
  bool clientOrigin = msg.forcedBy != nullptr;
  int32_t mergeLevel = -1;  // the policy level of a policy merge, for the mergeStart signal
  bool sortPass = false;  // a policy-idle rewrite of one segment into index sort order
  bool reclaim = false;   // a delete-reclaim rewrite (_selectReclaimMergeLocked)
  bool outputPublished = false;
  bool swapCommitted = false;
  MergeFailureKind failureKind = MergeFailureKind::TERMINAL;
  bool waitsForCapacity = false;
  bool layoutConflict = false;
  bool checkAfterCutoff = false;
  std::exception_ptr mergeError;
  size_t markedSegmentCount = 0;
  uint64_t outputSegId = 0;
  std::string relocatedSourceFile;  // written by this merge, deleted if it does not publish
  MergeFailureInfo failure;
  int64_t requiredLimit = 0;
  const char* phase = "select_sources";

  // Caller holds indexMutex. A later exception may re-enter cleanup after
  // retirement has reclaimed every source whose mark we already released.
  auto rollbackMarksLocked = [&] {
    assert(!swapCommitted || markedSegmentCount == 0);
    while (markedSegmentCount) {
      auto* seg = sources[markedSegmentCount - 1].seg;
      if (seg->liveDocs && !segInfos.contains(seg->segId)) {
        // Restore a partially swapped live source. A concurrent commit may
        // have retired an empty source; it belongs on the retirement list.
        auto it = std::ranges::find(segmentsToDelete, seg, &std::unique_ptr<SegInfo>::get);
        if (it != segmentsToDelete.end()) {
          auto slot = segInfos.try_emplace(seg->segId).first;
          slot->second = std::move(*it);
          segmentsToDelete.erase(it);
        }
      }
      seg->mergedLiveGen = -1;
      seg->mergeDiffLiveGen = -1;
      seg->mergedIntoSegId = 0;
      seg->merging = false;
      --markedSegmentCount;
    }
  };

  auto sourceSegIdsString = [&]() {
    std::string out;
    for (size_t i = 0; i < failure.sourceSegIds.size(); i++) {
      if (i > 0) out += ',';
      out += std::to_string(failure.sourceSegIds[i]);
    }
    return out;
  };

  try {

    // Select under indexMutex. The merging mark keeps each admitted SegInfo alive through swap.
    {
      Signal::emit("mergeSelection", this);
      TimedMutex::Site selectionSite("merge_selection");
      std::unique_lock lock(indexMutex);
      bool rechecked = false;
      for (;;) {
        try {
          if (clientOrigin) {
            assert(msg.maxSegments > 0);
            failure.sourceSegIds.clear();
            if (msg.respectMergeCaps) {
              sources = _selectPackingMergeLocked(lock, (size_t)msg.maxSegments, retire, failure.sourceSegIds);
            } else {
              auto segs = selectForceMerge(lock, (size_t)msg.maxSegments, retire);
              for (auto* seg : segs) failure.sourceSegIds.push_back(seg->segId);
              sources = _admitForceMergeLocked(lock, retire, segs);
            }
            failure.sourceSegIds.clear();
            if (!sources.empty() && stage.enabled()) admitStage(stage, sources);
          } else {
            auto selection = selectPolicyMerge(lock, retire, skipped, stage);
            sources = std::move(selection.segments);
            admittedSources = std::move(selection.sources);
            sortPass = selection.sortPass;
            reclaim = selection.reclaim;
            if (!sources.empty()) mergeLevel = _mergeLevelLocked(*sources.front().seg);
          }
          break;
        } catch (const MergeSelectionChanged&) {
          if (!clientOrigin && std::exchange(rechecked, true)) {
            // Flush requests coalesced into this opportunity. Release covered
            // waiters before charging a fresh one for the later inputs.
            checkAfterCutoff = true;
            break;
          }
        }
      }
      mergeSchema = getSchema();
      if (!clientOrigin || msg.respectMergeCaps) indexBuildLimit = _mergeWorkingSetLimit();
      if (reclaim && !sources.empty()) reclaimMerges++;
      // Finish selection before marking any segment: the mark pins it through swap.
      for (const auto& source : sources) {
        INDEX_DEBUG("mergeSegmentsBody: will merge {}", *source.seg);
        source.seg->merging = true;
        source.seg->mergedLiveGen = (int64_t)source.initial.gen;
        markedSegmentCount++;
      }
      // Keep the no-work decision locked through the waiter cutoff below.
      if (sources.empty()) tailLock = std::move(lock);
    }

    if (!sources.empty()) {
      if (retire) {
        tryDeleteSegments();
        retire = false;
      }
      metric.emplace(*metrics, MetricStage::MERGE);
      mergeStarted = std::chrono::steady_clock::now();
      for (const auto& source : sources) {
        mergeInputDocs += (uint64_t)source.seg->maxDoc;
        mergeInputBytes += segmentBytes(*source.seg);
      }
      failure.sourceSegIds.reserve(sources.size());
      for (const auto& source : sources) failure.sourceSegIds.push_back(source.seg->segId);

      outputSegId = ++lastSegId;
      failure.outputSegId = outputSegId;
      phase = "merge_start_signal";

      try {
        luxir::Signal::emit("mergeStart", (void*)(int64_t)mergeLevel, (void*)sources.size(), this);
        if (sortPass) luxir::Signal::emit("sortPass", (void*)(int64_t)sources.front().seg->maxDoc);

    phase = "prepare_merge_inputs";
    const boost::unordered_flat_set<uint64_t> sourceIds(failure.sourceSegIds.begin(), failure.sourceSegIds.end());
    phase = "load_live_docs";
    MergeReservations reservations(*indexRamBudget);
    if (!clientOrigin && !parkedSources.empty() && parkedSources == admittedSources &&
        (parkedOrder == mergeSchema->indexSort || (parkedOrder && mergeSchema->indexSort && *parkedOrder == *mergeSchema->indexSort))) {
      Signal::emit("beforeResumeMergePlan", this);
      // Close can reset the registration before draining this worker.
      const std::lock_guard lock(indexMutex);
      if (parkedPlans) reservations.resume(parkedPlans);
    }
    std::vector<std::shared_ptr<SegmentCore>> staged;
    if (stage.enabled()) {
      phase = "stage_inputs";
      if (stage.ready()) {
        std::vector<MergeStage::Input> plan;
        plan.reserve(sources.size());
        for (auto& source : sources) {
          const auto& seg = *source.seg;
          auto layout = SegmentCore::source(seg.segId, seg.creatorEpoch, seg.catalog, seg.maxDoc, seg.baseFiles);
          plan.push_back({seg.segId, seg.creatorEpoch, std::move(layout), seg.baseFiles});
        }
        staged = stage.load(dir, plan, reservations, mergeStageStop.get_token());
      } else {
        stage.useCache();
      }
      if (mergeStageStop.stop_requested()) throw ApiError(ErrorKind::UNAVAILABLE, "request_cancelled", "merge cancelled");
      if (!staged.empty()) stage.handoff();
    }
    phase = "load_live_docs";
    std::vector<MergeInput> inputs;
    inputs.reserve(sources.size());
    const auto& keys = mergeSchema->indexSort;

    for (auto& source : sources) {
      auto& input = inputs.emplace_back(staged.empty() ? std::move(source.core) : std::move(staged[inputs.size()]),
                                       nullptr, source.seg->sort);
      if (source.initial.gen > 0) {
        input.live = inspectMergeRead(MergeReadOrigin::INPUT, [&] {
          auto docs = loadLiveDocs(*source.seg, source.initial, [&](size_t bytes) {
            reservations.require(reservations.liveInputs, reservations.liveInputs.size() + bytes);
          });
          if (!docs) {
            throw std::runtime_error("Failed to load liveDocs for segment " + std::to_string(source.seg->segId) +
                                     " gen=" + std::to_string(source.initial.gen));
          }
          return docs;
        });
      }
      if (keys) {
        input.eligibility = inspectMergeRead(MergeReadOrigin::INPUT, [&] { return inspectIndexSort(*source.seg, source.initial, keys, *input.core, input.live.get()); });
      }
    }

    phase = "prepare_merge_inputs";
    // Merge cursors borrow the space readers from the pinned cores.
    {
      std::optional<MergeOutputDirectory> bulk;
      if (dir.capabilities() & Directory::STREAMING_OUTPUT) bulk.emplace(dir);
      auto& outputDir = bulk ? (Directory&)*bulk : dir;
      PostingsWriter pwriter(outputDir, outputSegId, writerEpoch);
      pwriter.idFilterOptions = idFilterOptions;

      phase = "segment_merge";
      // Do the actual merge.  The current schema chooses each stored-fields
      // resource's output format and the index sort's document order.
      Signal::emit("mergeOrderStart", this);
      SegmentMerger merger(inputs, pwriter, reservations,
                           termPartitionMinBytes, termPartitionMinRangeBytes,
                           termPartitionMaxRanges, *mergeSchema, storedDictionaries,
                           ordMapSpillMinBytes);
      merger.indexBuildLimit = indexBuildLimit;
      bool hasSources = std::ranges::any_of(sources, [](const auto& input) { return input.seg->sourceGen != 0; });
      if (hasSources && !mergeSchema->source.enabled) {
        // Open a discarded source only if a stored resource needs its values.
        merger.openDroppedSource = [&](size_t i) -> std::unique_ptr<SourceReader> {
          const auto& seg = *sources[i].seg;
          if (!seg.sourceGen) return {};
          Signal::emit("mergeOpenOriginal", this, (void*)i);
          return std::make_unique<SourceReader>(dir,
              Postings::getSourceMapFileName(Postings::segmentKey(seg.segId, seg.creatorEpoch), seg.sourceGen),
              seg.maxDoc, seg.segmentFiles());
        };
      }
      auto plan = merger.merge();
      if (mergeStagePool) Signal::emit("mergeInputDone", this);

      phase = "new_segment_info";
      // Create the new SegInfo for the output segment.
      auto newSegInfo = std::make_unique<SegInfo>(pwriter.getSegId(), pwriter.creatorEpoch, pwriter.getMaxDoc(SpaceOrdinal::ROOT));
      newSegInfo->minVersion = sources.front().seg->minVersion;
      newSegInfo->maxVersion = sources.front().seg->maxVersion;
      newSegInfo->schema = sources.front().seg->schema;
      for (const auto& source : sources) {
        newSegInfo->minVersion = std::min(newSegInfo->minVersion, source.seg->minVersion);
        newSegInfo->maxVersion = std::max(newSegInfo->maxVersion, source.seg->maxVersion);
        newSegInfo->schema = std::min(newSegInfo->schema, source.seg->schema);
      }
      phase = "postings_finish";
      pwriter.finish(&newSegInfo->unsyncedFiles, &newSegInfo->baseFiles);
      merger.finishedOutput();
      newSegInfo->catalog = pwriter.catalogRange();
      newSegInfo->mergeRows = pwriter.getMaxSpaceRows();
      if (pwriter.idRange) newSegInfo->idRange.store(std::make_shared<const IdRange>(std::move(*pwriter.idRange)));
      if (pwriter.idDictionaryBlocks) newSegInfo->idDictionaryBlocks.store(*pwriter.idDictionaryBlocks);

      if (hasSources && mergeSchema->source.enabled) {
        phase = "merge_source";
        std::vector<SegInfo*> sourceSegments;
        sourceSegments.reserve(sources.size());
        for (const auto& input : sources) sourceSegments.push_back(input.seg);
        mergeSourceFiles(outputDir, sourceSegments, merger.placement(), reservations, *mergeSchema, *newSegInfo,
                         relocatedSourceFile);
      }
      auto diffGuard = indexRamBudget->forceAcquire(0);
      if (plan && plan->prefix) {
        phase = "verify_index_sort";
        auto verified = inspectMergeRead(MergeReadOrigin::PRIVATE_OUTPUT, [&] {
          Signal::emit("verifyIndexSort", this);
          OperationReadScope reads;
          ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
          auto output = cacheSegmentCore(*newSegInfo);
          return scanIndexSortPrefix(output->rootReader(), std::span(keys->keys).first(plan->prefix), plan->populated);
        });
        if (verified != plan->prefix) throw IndexSortViolation("merged output violates planned index sort");
        newSegInfo->sort = indexSortPrefix(keys, verified);
        Signal::emit("verifiedIndexSort", this);
      }

      prepareMergedPluginOverlays(outputDir, *newSegInfo, phase);
      std::unique_ptr<screaming::RAMFixedBitSet> outputLiveBits;
      boost::unordered_flat_set<std::string> attemptedOverlays, matchedSelectors;
      for (;;) {
        prepareMergedVectorOverlays(outputDir, *newSegInfo, reservations, attemptedOverlays, matchedSelectors, phase);
        {
          const std::lock_guard lock(indexMutex);
          for (auto& source : sources) {
            source.current = source.seg->liveRecord();
            // Pin the generation until it has been loaded outside the lock.
            source.seg->mergeDiffLiveGen = (int64_t)source.current.gen;
          }
        }
        phase = "merge_live_docs_diff";
        bool changed = false;
        for (size_t i = 0; i < sources.size(); i++) {
          auto& source = sources[i];
          if (source.current.gen == source.coveredGen) continue;
          auto* seg = source.seg;
          // Rescan from the merged generation on every retry. Clearing an
          // already-clear output bit is a no-op, so only the generation the
          // diff covered needs to be remembered.
          auto current = loadLiveDocs(*seg, source.current);
          const auto* merged = inputs[i].live ? &inputs[i].live->bitset() : nullptr;
          const auto& now = current->bitset();
          for (int32_t word = 0; word < (int32_t)screaming::FixedBitSet::sizeInWords(seg->maxDoc); word++) {
            uint64_t removed = (merged ? merged->words[word] : ~uint64_t(0)) & ~now.words[word];
            while (removed != 0) {
              int32_t doc = word * 64 + (int32_t)std::countr_zero(removed);
              removed &= removed - 1;
              if (doc >= seg->maxDoc) break;
              int32_t mapped = merger.mapDocId(i, doc);
              assert(mapped >= 0);
              if (!outputLiveBits) {
                outputLiveBits = std::make_unique<screaming::RAMFixedBitSet>(newSegInfo->maxDoc, true);
              }
              if (!outputLiveBits->get(mapped)) continue;
              outputLiveBits->clear(mapped);
              newSegInfo->liveDocs--;
              changed = true;
            }
          }
          source.coveredGen = source.current.gen;
        }
        if (changed) {
          // Each retry writes a new immutable bitmap for this private output.
          newSegInfo->unsyncedFiles.reserve(newSegInfo->unsyncedFiles.size() + 1);
          auto name = Postings::getLiveDocsFileName(Postings::segmentKey(outputSegId, writerEpoch), newSegInfo->liveGen, writerEpoch);
          if (newSegInfo->liveGen) dir.deleteFile(name);
          std::erase(newSegInfo->unsyncedFiles, name);
          auto newLiveGen = newSegInfo->allocateLiveGeneration();
          std::vector<FileDescriptor> descriptors;
          liveDocsBytesWritten += LiveDocsWriter::writeLiveDocs(outputDir, outputSegId, writerEpoch,
              newLiveGen, writerEpoch, *outputLiveBits, newSegInfo->maxDoc, newSegInfo->liveDocs,
              newSegInfo->unsyncedFiles, &descriptors);
          newSegInfo->liveFile = std::move(descriptors.front());
          newSegInfo->liveGen = newLiveGen;
        }
        Signal::emit("mergeLiveDocsDiff", newSegInfo.get());
        phase = "publish_swap_prepare";
        const std::lock_guard lock(indexMutex);
        bool retry = false;
        for (const auto& source : sources) {
          if (source.seg->liveGen != source.coveredGen) retry = true;
        }
        // Atomic with the swap: an output swapped from here on is covered, and
        // one swapped before a commit's capture is in that commit's segments.
        for (const auto& name : activeVectorOverlayNames) {
          if (!attemptedOverlays.contains(name)) retry = true;
        }
        for (const auto& selector : inFlightVectorSelectors) {
          if (!matchedSelectors.contains(selector)) retry = true;
        }
        if (retry) continue;
        const size_t alreadyRetired = segmentsToDelete.size();
        segmentsToDelete.reserve(alreadyRetired + sources.size());
        if (newSegInfo->liveDocs > 0) {
          segInfos.reserve(segInfos.size() + 1);
          // An overlay installed with the output keeps its name active for
          // later merges, as startup seeding from the manifest would. Done
          // here because it can allocate and the swap below must not throw.
          for (const auto& overlay : newSegInfo->auxOverlays) {
            if (overlay.kind == VectorIndexBuilder::KIND) activeVectorOverlayNames.emplace(overlay.name);
          }
        }
        mergeOutputDocs = (uint64_t)newSegInfo->liveDocs;
        mergeOutputBytes = segmentBytes(*newSegInfo);
        mergeOutputName = newSegInfo->name();

        size_t personalDeleteCount = newSegInfo->personalDeletes.size();
        for (const auto& source : sources) {
          personalDeleteCount += source.seg->personalDeletes.size();
        }
        newSegInfo->personalDeletes.deletes.reserve(personalDeleteCount);

        if (sortPass) {
          assert(sources.size() == 1);
          idleReplacements.push_back({sources[0].seg->segId, sources[0].coveredGen,
                                      newSegInfo->liveDocs ? outputSegId : 0, newSegInfo->liveGen});
          idleLayoutDue = true;
        }
        phase = "publish_swap";
        for (const auto& source : sources) {
          auto* segInfo = source.seg;
          segInfo->mergedLiveGen = (int64_t)source.coveredGen;
          segInfo->mergeDiffLiveGen = -1;
          segInfo->merging = false; // mark as no longer merging so it can be removed.
          segInfo->mergedIntoSegId = newSegInfo->segId; // mark the segment as merged into the new segment

          // If the segment had personal deletes, we need to *copy* them to the new segment.
          // The commit code could be in the process of applying deletes to this segment
          // so we don't want to move them.
          // The new segment isn't in the segInfos map yet, so this guarantees that
          // The deletes will be applied before the new segment is used in a commit.
          if (!segInfo->personalDeletes.empty()) {
            INDEX_DEBUG("Will merge personal deletes from {} to {}", *segInfo, *newSegInfo);
            newSegInfo->personalDeletes.addAll(segInfo->personalDeletes);
            carriedDeletes = true;
          }

          // remove from the index: move from segInfos to segmentsToDelete
          moveSegmentToDelete(segInfo->segId);
        }

        // add new segInfo to the index if it has any docs.  Mutations to the
        // private auxOverlays and unsyncedFiles above happen before this
        // mutex-protected transfer, so the commit thread observes them after
        // taking indexMutex.
        //
        // Concurrent applications can delete the entire output during the
        // merge. Still publish source removal when no output survives.
        if (newSegInfo->liveDocs > 0) {
          auto [iter, success] = segInfos.emplace(pwriter.getSegId(), std::move(newSegInfo));
          unused(iter);
          assert(success);
          outputPublished = true;
        }
        // Keep pinned ancestors pointing at the latest output even if an
        // intermediate output is reclaimed before their application finishes.
        for (size_t i = 0; i < alreadyRetired; i++) {
          auto& retired = *segmentsToDelete[i];
          if (sourceIds.contains(retired.mergedIntoSegId)) retired.mergedIntoSegId = outputSegId;
        }
        if (!sortPass && !clientOrigin) ordinaryLayoutDue = outputSegId;
        if (!clientOrigin) {
          storeRetryDue = DeadlineScheduler::Clock::time_point::min();
          storeRetryDelay = std::chrono::milliseconds(0);
        }
        swapCommitted = true;
        markedSegmentCount = 0;
        break;
      } // end swap retry
      Signal::emit("mergeSwap", (void*)outputSegId, this);
      if (auto nanos = nanosSince(mergeStarted); logs::slow(logs::settings().slowIndexMs, nanos)) {
        LOG_INFO("slow merge: collection='{}' sources={} input_docs={} input={:.1f}MiB -> seg={} live_docs={} "
                 "output={:.1f}MiB took={:.0f}ms forced={}", logName, sources.size(), mergeInputDocs,
                 logs::mib(mergeInputBytes), mergeOutputName, mergeOutputDocs,
                 logs::mib(mergeOutputBytes), logs::millis(nanos), clientOrigin);
      }
    }
  } catch (...) {
    mergeError = std::current_exception();
    failureKind = classifyMergeFailure(mergeError);
  }

  if (mergeError) {
    failure.phase = phase;
    if (failure.phase == "stage_inputs") stage.failed();
    failure.outputPublished = outputPublished;
    try {
      std::rethrow_exception(mergeError);
    } catch (const std::exception& e) {
      failure.exceptionType = typeid(e).name();
      failure.message = e.what();
      if (failureKind == MergeFailureKind::CACHE_LIMIT) {
        auto detail = stage.diagnostics();
        if (!detail.empty()) failure.message += std::format("; sources=[{}]{}", sourceSegIdsString(), detail);
      }
      layoutConflict = dynamic_cast<const MixedVectorEncodings*>(&e) != nullptr;
      if (auto* api = dynamic_cast<const ApiError*>(&e)) layoutConflict = api->code == MIXED_STRING_STORAGE;
      if (auto* limit = dynamic_cast<const MergeBudgetLimit*>(&e)) requiredLimit = limit->required;
      if (auto* busy = dynamic_cast<const MergeBudgetBusy*>(&e); busy && !clientOrigin) {
        waitsForCapacity = true;
        skipped.capacityDemand = std::max(skipped.capacityDemand, busy->demand);
        if (!skipped.minimumFree || busy->minimum < skipped.minimumFree) {
          skipped.minimumFree = busy->minimum;
          skipped.capacitySources = admittedSources;
          skipped.capacityOrder = mergeSchema->indexSort;
        }
      }
    } catch (...) {
      failure.exceptionType = "unknown";
      failure.message = "unknown exception";
    }
    metricFailed();
    {
      const std::lock_guard lock(indexMutex);
      lastMergeFailure = failure;

      rollbackMarksLocked();
    }

    if (!outputPublished) {
      try {
        dir.abandonPrefix(Postings::getIndexFileNamePrefix(outputSegId, writerEpoch));
        if (!relocatedSourceFile.empty()) dir.abandonFile(relocatedSourceFile);
      } catch (const std::exception& e) {
        LOG_ERROR("Failed to abandon merged segment files for segId={} after merge failure: {}",
                  outputSegId, e.what());
      } catch (...) {
        LOG_ERROR("Failed to abandon merged segment files for segId={} after merge failure: unknown exception",
                  outputSegId);
      }
    }

    bool parkForCache = failureKind == MergeFailureKind::CACHE_LIMIT && !clientOrigin && !swapCommitted && !admittedSources.empty();
    LOG_ERROR(
      "Merge failed and was contained: sources=[{}] outputSegId={} outputPublished={} phase={}{} exceptionType={} message={}{}",
      sourceSegIdsString(), outputSegId, outputPublished, failure.phase,
      failureKind == MergeFailureKind::STORE_RETRY && !clientOrigin ? " automatic_store_retry=true" : "",
      failure.exceptionType, failure.message,
      parkForCache ? ". Automatic merge parked for these inputs until they change or the writer reopens. If this persists, increase the cache" : "");
    if (clientOrigin) std::rethrow_exception(mergeError);
  } else if (!outputPublished) {
    try {
      // No segment lists a relocated source file of an output that did not survive.
      dir.deletePrefix(Postings::getIndexFileNamePrefix(outputSegId, writerEpoch));
      if (!relocatedSourceFile.empty()) dir.deleteFile(relocatedSourceFile);
    } catch (const std::exception& e) {
      LOG_ERROR("Failed to delete unused merged segment files for segId={}: {}",
                outputSegId, e.what());
    } catch (...) {
      LOG_ERROR("Failed to delete unused merged segment files for segId={}: unknown exception",
                outputSegId);
    }
  }

    }
  } catch (...) {
    metricFailed();
    auto error = std::current_exception();
    failureKind = classifyMergeFailure(error);
    mergeError = error;
    {
      const std::lock_guard lock(indexMutex);
      rollbackMarksLocked();
    }
    const bool recordSelectionFailure = clientOrigin && !outputSegId;
    try {
      std::rethrow_exception(error);
    } catch (const std::exception& e) {
      if (recordSelectionFailure) {
        failure.exceptionType = typeid(e).name();
        failure.message = e.what();
      }
      LOG_ERROR("Merge failed during {}{}: {}", phase,
                failureKind == MergeFailureKind::STORE_RETRY && !clientOrigin ? " automatic_store_retry=true" : "", e.what());
      if (clientOrigin) setForceMergeError(*msg.forcedBy, std::format("merge failed during {}: {}", phase,
                                          failure.message.empty() ? std::string_view(e.what()) : std::string_view(failure.message)),
                                          dynamic_cast<const ApiError*>(&e));
      else msg.result.setException(e);
    } catch (...) {
      if (recordSelectionFailure) failure.exceptionType = failure.message = "unknown";
      LOG_ERROR("Unknown merge failure during {}", phase);
      if (clientOrigin) setForceMergeError(*msg.forcedBy, "unknown merge failure");
      else setException(msg.result, error);
    }
    if (recordSelectionFailure) {
      failure.phase = phase;
      const std::lock_guard lock(indexMutex);
      lastMergeFailure = std::move(failure);
    }
  }

  if (!tailLock.owns_lock()) tailLock.lock();
  if (!clientOrigin) {
    // A store outage is no property of these inputs: hold automatic merges instead of parking the set.
    // The lock stays held through the drain below, so the timer's wake finds no counted merge.
    bool held = failureKind == MergeFailureKind::STORE_RETRY && !swapCommitted;
    if (held) {
      if (!isClosed()) {
        storeRetryDue = holdStoreRetry(storeRetryDelay, DeadlineScheduler::Clock::now());
        DeadlineScheduler::global().arm(sortPassSlot, storeRetryDue);
      }
      skipped = {};
    }
    bool stalled = !held && !swapCommitted && !admittedSources.empty();
    if (stalled) {
      if (failureKind == MergeFailureKind::RETRY) {
        if (sortPass) {
          skipped.probes.push_back({admittedSources.front().first, !waitsForCapacity});
        } else {
          skipped.reads.push_back(std::move(admittedSources));
          skipped.retryAtCutoff |= !waitsForCapacity;
        }
      } else if (failureKind == MergeFailureKind::SCRATCH_FULL || failureKind == MergeFailureKind::SCRATCH_EOF ||
                 failureKind == MergeFailureKind::WORKSPACE_LIMIT) {
        auto current = getSchema()->indexSort;
        auto attempted = mergeSchema->indexSort;
        bool sameOrder = attempted == current || (attempted && current && *attempted == *current);
        bool disk = failureKind == MergeFailureKind::SCRATCH_FULL;
        // A changed definition can lower what the merge needs.
        bool sameRequirement = !requiredLimit || mergeSchema == getSchema();
        if (sameOrder && sameRequirement) {
          bool eof = failureKind == MergeFailureKind::SCRATCH_EOF;
          auto it = std::ranges::find_if(stalledMerges, [&](const auto& s) {
            return s.scratch && s.sources == admittedSources && (bool)s.scratch->truncation == eof;
          });
          bool recheck = (disk && (it == stalledMerges.end() || !it->scratch->policyGeneration)) ||
                         (eof && it == stalledMerges.end());
          auto retry = DeadlineScheduler::Clock::time_point::max();
          if (recheck) retry = DeadlineScheduler::Clock::now() +
              (disk ? scratchRecheckDelay : std::chrono::milliseconds(100));
          ScratchBackoff episode{disk ? std::optional(policyInputsGeneration) : std::nullopt,
                                 retry, requiredLimit, eof ? mergeError : nullptr};
          if (it == stalledMerges.end())
            stalledMerges.emplace_back(std::move(admittedSources), false, attempted, std::move(episode));
          else it->scratch = std::move(episode);
          if (!recheck) Signal::emit("scratchRetryParked", this);
        }
      } else {
        // A reclaim that failed outright would fail the same way on its
        // unchanged sources whatever their later deletes: never select them
        // for a reclaim again.
        if (reclaim && failureKind == MergeFailureKind::TERMINAL && !layoutConflict) {
          for (const auto& source : admittedSources) reclaimFailedSegIds.insert(source.first);
        }
        IndexSortPtr order = failureKind == MergeFailureKind::ORDER ? mergeSchema->indexSort : nullptr;
        auto current = getSchema()->indexSort;
        if (!order || (current && *current == *order))
          stalledMerges.emplace_back(std::move(admittedSources), false, std::move(order));
      }
    }
    // Keep this counted message and its waiter holds through selection of
    // the successor. A clean no-work decision drains them below.
    if (swapCommitted || stalled) return MergeNext::SELECT;
  }
  // A packing force merge runs merge after merge until selection finds none,
  // then publishes once. A failure publishes what the earlier steps built.
  if (clientOrigin && msg.respectMergeCaps && swapCommitted && !mergeError) return MergeNext::SELECT;
  if (!clientOrigin && parkedPlans) {
    parkedSources = std::move(skipped.capacitySources);
    parkedOrder = std::move(skipped.capacityOrder);
    parkedPlans.publish(skipped.capacityDemand, skipped.minimumFree);
  }
  // A wake while this opportunity was still counted could only coalesce.
  // Arm the retry at cutoff, after every usable successor had its turn.
  if (skipped.retryAtCutoff || std::ranges::any_of(skipped.probes, [&](auto probe) {
        return probe.timedRetry && segInfos.contains(probe.id);
      }))
    _armMergeRetryLocked();
  if (skipped.scratchWake != DeadlineScheduler::Clock::time_point::max())
    DeadlineScheduler::global().arm(sortPassSlot, skipped.scratchWake);
  if (!clientOrigin) checkAfterCutoff |= _reapAffordableMergeStallsLocked();
  auto next = _drainMergeLocked(msg);
  if (checkAfterCutoff) _requestMergeCheckLocked();
  return next;
}

// Test-only blocking forceMerge(1), implemented through the client commit path.
void IndexWriter::mergeSegments() {
  class BlockingCommitMessage : public UpdateMessage {
  public:
    Blocker blocker;

    void handle(IndexWriter& iw) override {
      unused(iw);
    }

    void done(IndexWriter& iw) override {
      unused(iw);
      blocker.notify();
    }
  };

  BlockingCommitMessage commitMessage;
  commitMessage.commit = UpdateMessage::COMMIT;
  commitMessage.maxSegments = 1;
  if (!submitUpdate(&commitMessage)) {
    throw std::runtime_error("Force-merge commit admission failed");
  }
  commitMessage.blocker.wait();
}






/// TEST CODE (called from tests)
bool IndexWriter::testIsEmpty() {
  const std::lock_guard lock(indexMutex);
  return segInfos.empty()
         && pendingDeletes.empty()
         && segmentsToDelete.empty()
         && idleInverters.empty()
         && busyInverters.empty()
         && flushingInverters.empty();
}

void IndexWriter::testDeleteAllData() {
  INDEX_DEBUG("testDeleteAllData: deleting all data.");
  // wait for things in the execution graph to finish.
  updateGraph->wait_for_all();
  decltype(idleInverters) discarded;
  std::unique_lock publicationLock(publicationMutex);

  {
    const std::lock_guard lock(indexMutex);
    // check if there are any unflushed segments
    // TODO: just dropping the segments may not be safe in the future, it may leave stuff around in the directory
    // (or even open files in the future).  We should probably do a commit first before we drop?
    if (!busyInverters.empty() || !flushingInverters.empty()) {
      LOG_ERROR("Error trying to clear index. There are busy or flushing inverters!");
      return;
    }
    if (outstandingMerges > 0) {
      LOG_ERROR("Error trying to clear index. There is a merge running!");
      return;
    }

    // drop all idle inverters (unflushed segments)
    idleInverters.swap(discarded);

    // drop all segments
    segInfos.clear();
    stalledMerges.clear();
    storeRetryDue = DeadlineScheduler::Clock::time_point::min();
    storeRetryDelay = std::chrono::milliseconds(0);

    // drop segments to delete
    segmentsToDelete.clear();

    // Revoke snapshot pins before reusing the directory namespace.
    snapshots.testReset();
    pendingRetirement.clear();
    // drop all index files
    std::vector<Directory::FileInfo> files;
    dir.listFiles(files);
    for (const auto& file : files) if (file.name != "STATE" && file.name != getSchema()->file.name) dir.deleteFile(file.name);
    writerState = IncarnationState::claim(dir);
    writerEpoch = writerState.value.epoch;
    idGenerator.reset(writerEpoch, idGenerator.clockMs());

    // Any operation that rewinds seg_id/coreGen/commitTime namespaces MUST
    // swap or epoch the filter cache before reusing those namespaces.
    lastSegId = 0;
    // Keep the directory identity and manifest generations: publication observers
    // must never see a commit token reused. testReset revoked the old pins.
    // nextSourceSeq keeps counting too, and the new epoch makes source names fresh.
    coreGen = 0;
    lastCommittedSegIds.clear();
    currentAuxIndexes_.clear();
    currentSegmentOverlays_.clear();
    activeVectorOverlayNames.clear();
    lastMergeFailure.reset();
    pendingDeletes.clear();
    retirableThrough = 0;
    carriedDeletes = false;
    minInverterDocVersion = UINT64_MAX;
    durableUpdateVersion = 0;
    durableThroughVersion = 0;
    preparedDeleteVersion = 0;
    completedCommitVersion = 0;
    deletePassBackoff = {};
    deletePassRetryDue.reset();
    manifestNames.clear();

    lastCommitTime = 0;
  }
  storedDictionaries.setSchema({});
  storedDictionaries.clearFieldIds();
  storedDictionaries.setSchema(StoredDictionaryRegistry::prepareSchema(*getSchema()));
  std::pmr::monotonic_buffer_resource arena;
  api::IndexInfo initial;
  publish(initial, arena);
  publicationLock.unlock();
  discarded.clear();
  tryDeleteSegments();




  // Don't touch commitNumber or updateOrdinal: the TBB graph relies on exact session-local ordinals.
}

// TEST HOOKS: safe only against a QUIESCED writer. indexMutex excludes overlay
// publication, but the commit body also reads overlay state outside the lock;
// quiesce the writer in the test rather than racing that read.
bool IndexWriter::testDropSegmentOverlay(std::string_view name, size_t segmentOrd) {
  std::lock_guard lock(indexMutex);
  if (segmentOrd >= segInfos.size()) return false;

  std::vector<SegInfo*> ordered;
  ordered.reserve(segInfos.size());
  for (auto& [segId, seg] : segInfos) {
    unused(segId);
    ordered.push_back(seg.get());
  }
  std::sort(ordered.begin(), ordered.end(), [](const SegInfo* a, const SegInfo* b) {
    if (a->firstCommitTime != b->firstCommitTime) {
      return a->firstCommitTime < b->firstCommitTime;
    }
    return a->segId < b->segId;
  });

  auto& overlays = ordered[segmentOrd]->auxOverlays;
  auto oldSize = overlays.size();
  std::erase_if(overlays, [&](const AuxInfo& info) {
    return info.name == name;
  });
  if (overlays.size() == oldSize) return false;
  return true;
}

bool IndexWriter::testActiveVectorOverlayName(std::string_view name) {
  std::lock_guard lock(indexMutex);
  return activeVectorOverlayNames.contains(std::string(name));
}

void IndexWriter::testReseedActiveVectorOverlayNamesFromManifest() {
  std::lock_guard lock(indexMutex);
  seedActiveVectorOverlayNamesFromManifestLocked();
}

bool IndexWriter::testMergeRunning() {
  std::lock_guard lock(indexMutex);
  return outstandingMerges > 0;
}

IndexWriter::MergeHoldState IndexWriter::testMergeHold() {
  std::lock_guard lock(indexMutex);
  auto merging = std::ranges::count_if(segInfos, [](const auto& entry) { return entry.second->merging; });
  return {storeRetryDelay, storeRetryDue, stalledMerges.size(), (size_t)merging};
}

std::optional<IndexWriter::MergeFailureInfo> IndexWriter::testLastMergeFailure() {
  std::lock_guard lock(indexMutex);
  return lastMergeFailure;
}

IndexWriter::Stats IndexWriter::stats(bool includeSegments, bool includeFiles) {
  Stats out;
  std::vector<uint64_t> committedIds;
  std::vector<uint64_t> writerSegmentIds;
  std::vector<std::shared_ptr<SegmentCore>> cores;
  std::vector<SegmentCore::Source> sources;
  auto copyAux = [](const AuxInfo& src) {
    AuxStats dst;
    dst.kind = src.kind;
    dst.field = src.field;
    dst.name = src.name;
    dst.gen = src.gen;
    dst.commitTime = src.commit_time;
    dst.builtCoreGen = src.built_core_gen;
    for (const auto& file : src.files) dst.files.push_back(file.name);
    return dst;
  };
  {
    const std::lock_guard lock(admissionMutex);
    out.heldUpdateBatches = heldUpdates.size();
    out.heldUpdateBatchesTotal = heldUpdateTotal;
    out.heldUpdateLongestWaitMicros = heldUpdateMaxWaitMicros;
    // The queue is first in, first out, so its front has waited longest.
    if (!heldUpdates.empty()) {
      out.heldUpdateLongestWaitMicros =
          std::max(out.heldUpdateLongestWaitMicros, nanosSince(heldUpdates.front()->submitted) / 1000);
    }
  }
  {
    const std::lock_guard lock(indexMutex);
    out.commitTime = lastCommitTime.load(std::memory_order_relaxed);
    out.indexGen = indexGen;
    out.coreGen = coreGen;
    out.updateVersion = updateNumber.load(std::memory_order_relaxed);
    out.schemaGen = schemaGen_;
    out.activeMerges = (uint64_t)outstandingMerges;
    out.reclaimMerges = reclaimMerges;
    out.vectorOverlayBuilds = inFlightVectorSelectors.empty() ? 0 : 1;
    static_cast<DeletePassStats&>(out) = deletePassStats;
    out.indexLock = indexMutex.countsLocked();
    out.commitPhases = commitPhaseStats;
    out.deleteLookups = deleteLookupStats;
    out.segmentOpens = segmentOpens.load(std::memory_order_relaxed);
    out.lockedSegmentOpens = lockedSegmentOpens.load(std::memory_order_relaxed);
    out.lockedSegmentOpenNanos = lockedSegmentOpenNanos.load(std::memory_order_relaxed);
    out.completedUpdateVersion = completedUpdateVersion;
    out.writerEpoch = writerEpoch;
    out.durableUpdateVersion = durableThroughVersion;
    out.openingVersion = openingVersion;
    out.minInverterDocVersion = minInverterDocVersion;
    uint64_t frontier = deleteFrontierLocked();
    out.liveDocsBytesWritten = liveDocsBytesWritten.load(std::memory_order_relaxed);
    out.pinningInverterFlushes = pinningInverterFlushes;
    out.deleteOnlyKneeFlushes = deleteOnlyKneeFlushes;
    out.deleteOnlyFlushCap = deleteOnlyFlushCapLocked();
    boost::unordered_flat_set<const SortedDeletes*> retained;
    for (const auto& batch : pendingDeletes.deletes) {
      retained.insert(batch.get());
      if (batch->getLargestVersion() <= frontier) out.pendingRetirableDeleteBytes += batch->memSize();
      else out.pendingHeldDeleteBytes += batch->memSize();
    }
    auto countCarry = [&](const MultiDeletesData& deletes) {
      for (const auto& batch : deletes.deletes) {
        if (retained.insert(batch.get()).second) out.mergeCarryDeleteBytes += batch->memSize();
      }
    };
    for (const auto& [_, seg] : segInfos) countCarry(seg->personalDeletes);
    for (const auto& seg : segmentsToDelete) countCarry(seg->personalDeletes);
    out.frontierHeldDeleteBytes = out.pendingHeldDeleteBytes;
    out.retainedDeleteBytes = out.pendingRetirableDeleteBytes + out.pendingHeldDeleteBytes + out.mergeCarryDeleteBytes;
    out.segments = segInfos.size();
    out.flushing = flushingInverters.size();
    out.idle = idleInverters.size();
    out.indexing = busyInverters.size();
    out.auxIndexes.reserve(currentAuxIndexes_.size());
    std::ranges::transform(currentAuxIndexes_, std::back_inserter(out.auxIndexes), copyAux);

    committedIds = lastCommittedSegIds;
    if (!includeSegments) writerSegmentIds.reserve(segInfos.size());
    if (includeSegments) { out.segmentStats.reserve(segInfos.size()); cores.reserve(segInfos.size()); }
    for (const auto& [segId, seg] : segInfos) {
      unused(segId);
      if (!includeSegments) writerSegmentIds.push_back(seg->segId);
      out.maxDocs += (uint64_t)seg->maxDoc;
      out.liveDocs += (uint64_t)seg->liveDocs;
      if (!includeSegments) continue;

      auto& dst = out.segmentStats.emplace_back();
      cores.push_back(seg->sharedSegmentCore.load());
      sources.push_back(cores.back() ? SegmentCore::Source{}
          : SegmentCore::source(seg->segId, seg->creatorEpoch, seg->catalog, seg->maxDoc, seg->baseFiles));
      dst.segId = seg->segId;
      dst.creatorEpoch = seg->creatorEpoch;
      dst.liveGen = seg->liveGen;
      dst.minUpdateVersion = seg->minVersion;
      dst.maxUpdateVersion = seg->maxVersion;
      dst.firstCommitTime = seg->firstCommitTime;
      dst.schemaGen = seg->schema.generation();
      dst.indexSort = describe(seg->sort);
      dst.overlays.reserve(seg->auxOverlays.size());
      std::ranges::transform(seg->auxOverlays, std::back_inserter(dst.overlays), copyAux);
      dst.maxDoc = seg->maxDoc;
      dst.liveDocs = seg->liveDocs;
      dst.mergeLevel = std::max(0, _mergeLevelLocked(*seg));
      dst.merging = seg->merging;
      dst.terminal = _mergeLimitsLocked().terminal(seg->liveMergeBytes(), seg->liveDocs);
    }
  }

  for (size_t i = 0; i < cores.size(); i++) {
    auto& segment = out.segmentStats[i];
    if (!cores[i]) cores[i] = SegmentCore::create(dir, segment.segId, segment.creatorEpoch, sources[i], true);
    if (cores[i]) segment.readSpaces(*cores[i]);
  }
  cores.clear();

  boost::unordered_flat_set<uint64_t> committedSet(committedIds.begin(), committedIds.end());
  for (uint64_t segId : writerSegmentIds) {
    if (committedSet.contains(segId)) out.committedSegments++;
  }
  for (auto& segment : out.segmentStats) {
    segment.committed = committedSet.contains(segment.segId);
    if (segment.committed) out.committedSegments++;
  }

  // On-disk bytes, from a single directory listing taken outside indexMutex
  // (never hold indexMutex across statx).  A file that disappeared between the
  // segment snapshot above and this listing simply contributes 0.
  std::vector<Directory::FileInfo> files;
  if (includeFiles) dir.listFiles(files);
  for (const auto& file : files) {
    out.totalBytes += file.size;
  }
  auto fileSize = [&files](const std::string& name) -> uint64_t {
    auto it = std::lower_bound(files.begin(), files.end(), name,
                               [](const Directory::FileInfo& f, const std::string& n) { return f.name < n; });
    return (it != files.end() && it->name == name) ? it->size : 0;
  };
  auto fillAuxBytes = [&fileSize](AuxStats& aux) {
    for (const auto& name : aux.files) {
      aux.bytes += fileSize(name);
    }
  };
  for (auto& aux : out.auxIndexes) fillAuxBytes(aux);
  for (auto& segment : out.segmentStats) {
    // Prefix attribution is unambiguous: the length-prefixed base36 segId
    // encoding means no segId string is a prefix of another, and '_' is not
    // an id character.
    auto prefix = Postings::getIndexFileNamePrefix(segment.segId, segment.creatorEpoch);
    auto it = std::lower_bound(files.begin(), files.end(), prefix,
                               [](const Directory::FileInfo& f, const std::string& p) { return f.name < p; });
    for (; it != files.end() && it->name.starts_with(prefix); ++it) {
      segment.bytes += it->size;
    }
    for (auto& overlay : segment.overlays) fillAuxBytes(overlay);
  }

  snapshots.readers.cacheStats(out);

  std::sort(out.segmentStats.begin(), out.segmentStats.end(),
            [](const SegmentStats& a, const SegmentStats& b) { return a.segId < b.segId; });
  return out;
}

// One target's delete spans and reader state, kept through prefetch and application.
struct IndexWriter::SegmentDeletes {
  SegInfo& seg;
  boost::container::small_vector<SortedDeletes::EntrySpan, 8> spans;
  std::shared_ptr<SegmentCore> core;
  const DecodedFieldRecord* field = nullptr;
  std::optional<IdFilter> filter;
  bool lookup = false;
  std::exception_ptr error;
  DeleteLookupStats counts;  // written only by the task that owns this target

  explicit SegmentDeletes(SegInfo& seg) : seg(seg) {}

  uint64_t entries() const {
    uint64_t n = 0;
    for (auto span : spans) n += span.size();
    return n;
  }

  void clip(const IdRange& range) {
    for (auto& span : spans) span = clipDeletes(span, range);
    auto empty = std::ranges::remove_if(spans, [](auto span) { return span.empty(); });
    spans.erase(empty.begin(), empty.end());
  }

  bool mayHold(const SortedDeletes::Entry& entry) const {
    return entry.val().deleteWatermark != 0 && (!filter || filter->mayContain((std::string_view)entry));
  }
};

// This is where seg.liveGen can change. A snapshot segment's personal deletes
// stay put meanwhile: a merge attaches them to a new output under indexMutex,
// and the snapshot holds that output whole or not at all. Returns the ids
// looked up in segment dictionaries and how the rest were ruled out, summed
// over segments.
// Select spans and prepare cores, prefetch filters, then prefetch lookup parts
// for surviving segments and apply their deletes. Once the cores are open,
// base-file reads have at most two potentially nonempty prefetch rounds, each
// issuing across all segments and waiting once. Every backend runs these stages.
// Files with free views issue nothing. A failed batch is logged and the parts
// it left unheld are acquired on use.
IndexWriter::DeleteLookupStats IndexWriter::applyDeletes(const DeleteApplication& app) {
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  DeleteLookupStats total;
  // Apply deletes to segments in parallel.  Each task writes new liveDocs
  // filenames into its own segment's unsyncedFiles (single owner per task, no
  // synchronization needed); the commit body drains unsyncedFiles into the
  // pre-manifest fsync set and clears them only after sync succeeds, so
  // liveDocs files get the same retry-on-failed-commit durability as segment
  // data and overlay files.
  // The waiting commit thread must not execute an unrelated merge or flush.
  oneapi::tbb::this_task_arena::isolate([&] {
    std::vector<SegmentDeletes> work;
    work.reserve(app.targets.size());
    boost::unordered_flat_set<const SegInfo*> appliedBefore;
    if (app.after) appliedBefore.insert(app.after->segs.begin(), app.after->segs.end());
    for (SegInfo* seg : app.targets) {
      // Packets apply span by span, unmerged: a document goes when any fact for
      // its id outranks its birth, which is what a merged maximum would decide.
      auto& target = work.emplace_back(*seg);
      bool earlier = appliedBefore.contains(seg);
      auto add = [&](const std::shared_ptr<const SortedDeletes>& packet) {
        if (packet->sourceSegId == seg->segId || !mayApplyDeletes(*seg, *packet)) return;
        if (earlier && app.after->selected.deletes.contains(packet)) return;
        for (auto span : packet->lists()) target.spans.push_back(span);
      };
      for (const auto& packet : app.pending.deletes) add(packet);
      for (const auto& packet : seg->personalDeletes.deletes) {
        if (!app.pending.deletes.contains(packet) && app.selected.deletes.contains(packet)) add(packet);
      }
      if (target.spans.empty()) work.pop_back();
    }
    if (work.empty()) return;
    // A core open or filter retry can block. Keep each segment in its own task.
    const oneapi::tbb::simple_partitioner perSegment;
    oneapi::tbb::parallel_for(size_t(0), work.size(), [&](size_t i) {
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      prepareDeletes(work[i]);
    }, perSegment);

    auto frontier = [&](const char* name, auto issue) {
      std::optional<ReadRound> round;
      std::vector<std::pair<SegmentDeletes*, size_t>> slots;
      for (auto& target : work) {
        auto require = [&](field_parts::Slice slice, PartKind kind) {
          if (!slice || ReadAdvice::isDirect(*target.core->getFile(slice.location.filenum()))) return;
          try {
            if (!round) round.emplace(reads.scope);
            auto slot = round->require(target.core->part(slice, kind).whole());
            slots.emplace_back(&target, slot);
          } catch (...) {
            target.error = std::current_exception();
          }
        };
        issue(target, require);
      }
      if (round) {
        round->submit();
        round->wait();
        for (auto [target, slot] : slots) if (!round->ok(slot)) target->error = round->error(slot);
        // Keep successful coverage; failed speculation is retried by the demand pin.
        round->adopt();
      }
      for (auto& target : work) {
        if (target.error) {
          LOG_DEBUG("Delete prefetch ({}) failed for segment {}; retrying needed parts on use", name, target.seg.name());
          target.error = nullptr;
        }
      }
    };
    frontier("filters", [](SegmentDeletes& target, auto&& require) {
      if (target.field) require(target.field->idFilter(), PartKind::ID_FILTER);
    });
    oneapi::tbb::parallel_for(size_t(0), work.size(), [&](size_t i) {
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      auto& target = work[i];
      if (!target.field) return;
      // The id filter proves most absent ids absent: those skip the dictionary,
      // and a segment that can hold none of them is not touched further.
      target.filter = target.core->idFilter();
      target.lookup = std::ranges::any_of(target.spans, [&](auto span) {
        return std::ranges::any_of(span, [&](const auto& entry) { return target.mayHold(entry); });
      });
      if (target.lookup) Signal::emit("deleteLookupInSegment", (void*)(int64_t)target.seg.segId);
      else target.counts.filtered += target.entries();
    }, perSegment);

    frontier("terms", [&](SegmentDeletes& target, auto&& require) {
      if (!target.lookup) return;
      TermsEnum::wholeReadParts(*target.field, require);
      require(target.core->versionRunsPart(), PartKind::VERSIONS);
    });

    oneapi::tbb::task_group tg;
    for (auto& target : work) {
      if (target.lookup) tg.run([this, &target, readScope = &reads.scope] {
        ReadFrameBinding binding(ReadFrame::independent(readScope));
        target.counts += applyDeletes(target);
      });
    }
    tg.wait();
    for (const auto& target : work) total += target.counts;
  });
  return total;
}

void IndexWriter::prepareDeletes(SegmentDeletes& target) {
  auto& seg = target.seg;
  // Test hook: reports each segment selected for delete application this commit.
  // Called in parallel for different segments, so consumers should synchronize when applicable.
  Signal::emit("deleteAppliedToSegment", (void*)(int64_t)seg.segId);
  auto& counts = target.counts;
  counts.segments = 1;
  counts.offered = target.entries();
  auto clip = [&](const IdRange& range) {
    target.clip(range);
    counts.clipped = counts.offered - target.entries();
  };
  auto range = seg.idRange.load();
  if (range) {
    clip(*range);
    if (target.spans.empty()) return;
  }
  target.core = getSegmentCore(seg);
  if (!range) {
    clip(*seg.idRange.load());
    if (target.spans.empty()) return;
  }
  target.field = target.core->rootReader().fieldInfo("id");
  if (!target.field) {
    counts.unindexed = target.entries();
    LOG_WARN("applyDeletes: segment {} has no 'id' field", seg.name());
  }
}

IndexWriter::DeleteLookupStats IndexWriter::applyDeletes(const SegmentDeletes& target) {
  auto& seg = target.seg;
  auto& reader = target.core->rootReader();
  int32_t maxDocId = reader.maxDoc();

  // Load existing LiveDocs if they exist: the published reader's when it
  // holds this generation
  std::shared_ptr<LiveDocs> existingLiveDocs;
  if (seg.liveGen > 0) existingLiveDocs = loadLiveDocs(seg, seg.liveRecord());

  // The new generation's bits: copied from the existing liveDocs at the first
  // delete, or before chunk tasks start so they only clear bits.
  std::unique_ptr<screaming::RAMFixedBitSet> liveBits;
  auto ensureLiveBits = [&] {
    if (liveBits) return;
    liveBits = std::make_unique<screaming::RAMFixedBitSet>(maxDocId, true);
    if (existingLiveDocs) {
      const auto& existingBitset = existingLiveDocs->bitset();
      size_t wordsSize = screaming::FixedBitSet::sizeInWords(maxDocId) * sizeof(uint64_t);
      std::memcpy(liveBits->words, existingBitset.words, wordsSize);
    }
  };

  // currLiveBits is the existing generation, immutable while chunks collect.
  const screaming::FixedBitSet* currLiveBits = existingLiveDocs ? &existingLiveDocs->bitset() : nullptr;
  int32_t numLiveDocs = existingLiveDocs ? existingLiveDocs->numLive() : maxDocId;
  std::atomic<int32_t> newDeletesCount = 0;
  std::atomic<uint64_t> lookups = 0, filtered = 0, found = 0;

  // Each chunk walks its id-sorted piece with seekForward() and collects the
  // live doc for each hit, then gates hits in docId order against request
  // births and clears them. Hits drain whenever they reach the chunk size, so
  // scratch is bounded by the chunk rather than by overlapping packets or
  // duplicate postings. Zero watermarks are inert.
  struct DeleteCandidate {
    int32_t docId;
    uint64_t deleteVersion;
  };
  const size_t chunk = deleteApplyChunkEntries;
  assert(chunk > 0);
  auto drain = [&](std::vector<DeleteCandidate>& hits, IndexRamBudget::Guard& scratch) {
    if (hits.empty()) return;
    scratch.forceResize((int64_t)(hits.capacity() * sizeof(DeleteCandidate)));
    std::sort(hits.begin(), hits.end(),
              [](const DeleteCandidate& a, const DeleteCandidate& b) { return a.docId < b.docId; });
    VersionRuns::Cursor versions(reader.core().versionRuns());
    int32_t cleared = 0;
    for (const auto& hit : hits) {
      // A doc goes when any fact outranks its birth; ties survive.
      if (versions.birth(hit.docId) >= hit.deleteVersion) continue;
      ensureLiveBits();
      // A doc can be hit from several chunks or packets (or by several id values);
      // only the clear that finds its bit set counts it.
      std::atomic_ref<uint64_t> word(liveBits->words[hit.docId >> 6]);
      uint64_t mask = (uint64_t)1 << (hit.docId & 63);
      if (word.fetch_and(~mask, std::memory_order_relaxed) & mask) {
        INDEX_TRACE("applyDeletes: marking docId {} as deleted in segment {}", hit.docId, seg.name());
        cleared++;
      }
    }
    newDeletesCount.fetch_add(cleared, std::memory_order_relaxed);
    hits.clear();
  };
  auto* readScope = currentReadScope();
  auto apply = [&](SortedDeletes::EntrySpan span) {
    ReadFrameBinding binding(ReadFrame::independent(readScope));
    auto guard = MemPool::threadLocalPoolGuard();
    TermsEnum termsEnum(guard.pool(), reader, *target.field);
    std::vector<DeleteCandidate> hits;
    auto scratch = indexRamBudget->forceAcquire(0);
    uint64_t probed = 0, skipped = 0, hitIds = 0;
    for (auto& entry : span) {
      if (!target.mayHold(entry)) {
        skipped++;
        continue;
      }
      probed++;
      uint64_t deleteVersion = entry.val().deleteWatermark;
      std::string_view deleteId = (std::string_view)entry;

      INDEX_TRACE("applyDeletes: looking up term '{}' with version {} in segment {}",
               deleteId, deleteVersion, seg.name());

      if (termsEnum.seekForward(deleteId)) {
        hitIds++;
        // Found the ID term, now get documents containing this ID
        DocsOnlyEnum docsEnum(termsEnum);

        for (int32_t docId = docsEnum.next(); docId != DocsEnumMeta::END; docId = docsEnum.next()) {
          if (currLiveBits && !currLiveBits->get(docId)) {
            continue;
          }
          hits.push_back({docId, deleteVersion});
          if (hits.size() >= chunk) drain(hits, scratch);
        }
      } // end if termsEnum.seek()
    }
    drain(hits, scratch);
    lookups.fetch_add(probed, std::memory_order_relaxed);
    filtered.fetch_add(skipped, std::memory_order_relaxed);
    found.fetch_add(hitIds, std::memory_order_relaxed);
  };
  // Split large spans into id-ordered chunks so a few big segments still use every
  // worker; each chunk seeks forward from its own enum.
  boost::container::small_vector<SortedDeletes::EntrySpan, 8> pieces;
  for (auto span : target.spans) {
    for (size_t at = 0; at < span.size(); at += chunk) {
      pieces.push_back(span.subspan(at, std::min(chunk, span.size() - at)));
    }
  }
  if (pieces.size() == 1) {
    apply(pieces[0]);
  } else {
    ensureLiveBits();
    oneapi::tbb::task_group tg;
    for (auto piece : pieces) {
      tg.run([&, piece] { apply(piece); });
    }
    tg.wait();
  }

  // If we found any new documents to delete, write a new delete generation
  if (int32_t deleted = newDeletesCount.load(std::memory_order_relaxed); deleted > 0) {
    auto newLiveGen = seg.allocateLiveGeneration();
    numLiveDocs -= deleted;

    auto newLiveFile = Postings::getLiveDocsFileName(Postings::segmentKey(seg.segId, seg.creatorEpoch), newLiveGen, writerEpoch);
    std::optional<FileDescriptor> oldLiveFile;
    try {
      std::vector<FileDescriptor> descriptors;
      liveDocsBytesWritten += LiveDocsWriter::writeLiveDocs(dir, seg.segId, seg.creatorEpoch, newLiveGen, writerEpoch,
                                                           *liveBits, maxDocId, numLiveDocs, seg.unsyncedFiles, &descriptors);
      Signal::emit("liveDocsInstall", this);
      INDEX_DEBUG("Applied {} new deletes to segment {} (new delete generation: {}, total live docs: {})",
                  deleted, seg.name(), newLiveGen, numLiveDocs);

      const std::lock_guard lock(indexMutex);
      assert(seg.liveGen < newLiveGen);
      if (seg.liveGen > 0) seg.obsoleteLiveGens.push_back(seg.liveGen);
      oldLiveFile = std::exchange(seg.liveFile, std::move(descriptors.front()));
      seg.liveDocs = numLiveDocs;
      seg.liveGen = newLiveGen;
      ++policyInputsGeneration;
      if (getSchema()->indexSort) _requestMergeCheckLocked();
    } catch (...) {
      try { dir.abandonFile(newLiveFile); } catch (...) {}
      std::erase(seg.unsyncedFiles, newLiveFile);
      throw;
    }
    if (oldLiveFile) std::erase(seg.unsyncedFiles, oldLiveFile->name);
  }
  DeleteLookupStats counts;
  counts.filtered = filtered.load(std::memory_order_relaxed);
  counts.probed = lookups.load(std::memory_order_relaxed);
  counts.found = found.load(std::memory_order_relaxed);
  return counts;
}

} // end namespace luxir
