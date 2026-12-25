// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "MergePostings.h"

#include "DestinationRuns.h"

namespace luxir {
namespace {

template<DocsEnumTier Tier>
struct PostingCursor {
  BasicDocsEnum<Tier> docs;
  std::conditional_t<Tier == DocsEnumTier::POSITIONS, std::optional<PosEnum>, std::monostate> positions;
  const MergeOrder::Source& placement;
  int32_t dest = INT_MAX;
  int32_t visits = 0;

  explicit PostingCursor(const PostingSource& source) : docs(source.state), placement(*source.placement) {
    if constexpr (Tier == DocsEnumTier::POSITIONS) positions.emplace(docs);
  }
  bool next() {
    for (int32_t local = docs.nextDoc(); local != INT_MAX; local = docs.nextDoc()) {
      ++visits;
      dest = placement.mapLocal(local);
      if (dest >= 0) return true;
    }
    dest = INT_MAX;
    return false;
  }
  void visit(auto accept) {
    if constexpr (Tier == DocsEnumTier::POSITIONS) visitPositionDeltas(*positions, accept);
  }
};

struct Doc {
  int32_t dest;
  size_t payloadBytes() const { return 0; }
};
struct Freq {
  int32_t dest, tf;
  size_t payloadBytes() const { return 0; }
};
struct Positions {
  int32_t dest, tf;
  uint64_t offset;
  size_t payloadBytes() const { return tf > 2 ? (size_t)tf * sizeof(int32_t) : 0; }
};

template<DocsEnumTier Tier>
using PostingRecord = std::conditional_t<Tier == DocsEnumTier::POSITIONS, Positions,
                     std::conditional_t<Tier == DocsEnumTier::FREQS, Freq, Doc>>;

template<class Record>
auto planPostings(size_t docs, size_t deltas, size_t limit, bool resident) {
  return DestinationRuns<Record>::Plan::make(docs, deltas * sizeof(int32_t),
      std::max<size_t>(1, limit / sizeof(Record)), limit, resident,
      std::max<size_t>(4096, limit), std::min<size_t>(65536, limit));
}

template<DocsEnumTier Tier>
constexpr size_t headBytes = sizeof(PostingCursor<Tier>) + 2 * sizeof(PostingCursor<Tier>*);

template<DocsEnumTier Tier>
class PostingRuns {
  using Record = PostingRecord<Tier>;
  DestinationRuns<Record> runs;
  uint64_t gathered = 0;

public:
  PostingRuns(const std::filesystem::path& path, typename DestinationRuns<Record>::Plan plan)
      : runs(path, plan, "postings") {}

  void gather(PostingCursor<Tier>& cursor) {
    Record record{};
    record.dest = cursor.dest;
    ++gathered;
    if constexpr (Tier != DocsEnumTier::DOCS) record.tf = cursor.docs.termFreq();
    if constexpr (Tier == DocsEnumTier::POSITIONS) {
      if (record.tf <= 2) {
        std::array<int32_t, 2> deltas{};
        size_t pos = 0;
        cursor.visit([&](std::span<const int32_t> span) {
          assert(span.size() <= deltas.size() - pos);
          std::ranges::copy(span, deltas.begin() + pos);
          pos += span.size();
        });
        memcpy(&record.offset, deltas.data(), sizeof(record.offset));
      }
    }
    runs.add(record, [&](auto append) {
      cursor.visit([&](std::span<const int32_t> span) { append({(const char*)span.data(), span.size_bytes()}); });
    });
  }
  void seal(MergePostingStats& stats, const std::filesystem::path& path) {
    runs.finish([&](const auto& file) { Signal::emit("postingDescriptorsSealed", (void*)&path, (void*)&file); });
    stats.ranges = runs.runCount();
    stats.descriptorBytes = stats.ranges ? gathered * sizeof(Record) : 0;
    stats.payloadBytes = runs.scratchBytes() - stats.descriptorBytes;
  }
  int32_t dest() const { return runs.empty() ? INT_MAX : runs.head().dest; }

  void writeNext(TextWriter& writer, OrdCollector* ords, uint32_t ord) {
    auto record = runs.head();
    int32_t tf = 1;
    if constexpr (Tier != DocsEnumTier::DOCS) tf = record.tf;
    writeMergedPosting<Tier>(writer, record.dest, tf, ords, ord, [&](auto accept) {
      if constexpr (Tier == DocsEnumTier::POSITIONS) {
        if (tf <= 2) {
          std::array<int32_t, 2> inlineDeltas;
          memcpy(inlineDeltas.data(), &record.offset, sizeof(record.offset));
          accept(std::span(inlineDeltas).first(tf));
          return;
        }
        runs.pop([&](std::span<const char> bytes) {
          assert(bytes.size() % sizeof(int32_t) == 0);
          accept(std::span((const int32_t*)bytes.data(), bytes.size() / sizeof(int32_t)));
        });
      }
    });
    if (record.payloadBytes() == 0) runs.pop([](auto) {});
  }
};

} // namespace

int64_t postingWorkspaceBytes(int flags, size_t orderedHeads, int64_t docs, int64_t positionDeltas,
                              size_t batchBytes, bool resident) {
  bool pos = FieldType::hasPositions(flags), freqs = FieldType::hasFreqs(flags);
  size_t heads = pos ? headBytes<DocsEnumTier::POSITIONS> : freqs ? headBytes<DocsEnumTier::FREQS> : headBytes<DocsEnumTier::DOCS>;
  size_t workspace = pos ? planPostings<Positions>(docs, positionDeltas, batchBytes, resident).workspace()
      : freqs ? planPostings<Freq>(docs, 0, batchBytes, resident).workspace()
              : planPostings<Doc>(docs, 0, batchBytes, resident).workspace();
  return (int64_t)(workspace + orderedHeads * heads);
}

template<DocsEnumTier Tier>
MergePostingStats mergePostingStreams(TextWriter& writer, std::span<const PostingSource> sources,
    OrdCollector* ords, uint32_t ord, const std::filesystem::path& privateTemps,
    int64_t workspace, size_t runBytes) {
  MergePostingStats stats;
  using Cursor = PostingCursor<Tier>;
  auto writeLive = [&](Cursor& cursor) {
    int32_t tf = 1;
    if constexpr (Tier != DocsEnumTier::DOCS) tf = cursor.docs.termFreq();
    writeMergedPosting<Tier>(writer, cursor.dest, tf, ords, ord,
        [&](auto accept) { cursor.visit(accept); });
  };
  if (sources.size() == 1 && (sources.front().state.docFreq == 1 ||
                             sources.front().placement->kind != MergeOrder::Class::ARBITRARY)) {
    Cursor cursor(sources.front());
    while (cursor.next()) writeLive(cursor);
    stats.visits = cursor.visits;
    return stats;
  }

  int64_t maxDocs = 0, maxTF = 0;
  size_t ordered = 0;
  auto arbitrary = [](const PostingSource& source) {
    return source.state.docFreq > 1 && source.placement->kind == MergeOrder::Class::ARBITRARY;
  };
  for (const auto& source : sources) {
    if (arbitrary(source)) {
      maxDocs += std::min(source.state.docFreq, source.placement->numLive);
      maxTF += externalPositionBound(source.state.docFreq, source.state.totalTermFreq);
    } else ++ordered;
  }
  auto layout = planPostings<PostingRecord<Tier>>(maxDocs, Tier == DocsEnumTier::POSITIONS ? maxTF : 0,
                                                  runBytes, privateTemps.empty());
  size_t needed = layout.workspace() + ordered * headBytes<Tier>;
  if (needed > (size_t)workspace)
    throw ResourceExhaustedError(std::format("posting term needs {} bytes with {} admitted ({})", needed, workspace,
        privateTemps.empty() ? "RAM-only" : "filesystem"), "merge_posting_workspace_limit");
  std::vector<std::unique_ptr<Cursor>> cursors;
  std::vector<Cursor*> active;
  cursors.reserve(ordered);
  active.reserve(ordered);
  std::optional<PostingRuns<Tier>> runs;
  if (maxDocs) runs.emplace(privateTemps, layout);
  for (const auto& source : sources) {
    if (arbitrary(source)) {
      Cursor cursor(source);
      while (cursor.next()) {
        runs->gather(cursor);
        ++stats.gathered;
      }
      stats.visits += cursor.visits;
    } else {
      auto& cursor = *cursors.emplace_back(std::make_unique<Cursor>(source));
      if (cursor.next()) active.push_back(&cursor);
    }
  }
  if (runs) runs->seal(stats, privateTemps);
  auto later = [](const Cursor& a, const Cursor& b) { return a.dest > b.dest; };
  IndirectPQ<Cursor, decltype(later)> heads(active);
  for (int32_t staged = runs ? runs->dest() : INT_MAX; heads.size() || staged != INT_MAX;) {
    if (!heads.size() || staged < heads.top().dest) {
      runs->writeNext(writer, ords, ord);
      staged = runs->dest();
    } else {
      auto& cursor = heads.top();
      writeLive(cursor);
      if (cursor.next()) heads.updateTop();
      else heads.removeTop();
    }
  }
  for (const auto& cursor : cursors) stats.visits += cursor->visits;
  return stats;
}

#define INSTANTIATE_STREAMS(tier) template MergePostingStats mergePostingStreams<DocsEnumTier::tier>( \
    TextWriter&, std::span<const PostingSource>, OrdCollector*, uint32_t, const std::filesystem::path&, int64_t, size_t);
INSTANTIATE_STREAMS(DOCS)
INSTANTIATE_STREAMS(FREQS)
INSTANTIATE_STREAMS(POSITIONS)
#undef INSTANTIATE_STREAMS

} // namespace luxir
