// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/query/FieldResolver.h"
#include "luxir/query/MatchCounts.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/search/AncestorRows.h"
#include "luxir/search/HitDecorator.h"

// Field loading + streaming response emission for an already-ranked list of
// (segdoc, score) pairs.  Used by TopDocsReq (after collector sort) and by
// FusionOp (after RRF merge); both share the same segment-grouped column
// loader, batched assembly, and streaming reply path.
//
// Response columns are built NON-OWNING via build-by-backing: every column's
// storage is allocated from the response's arena (SearchResponse::mr, a
// thread-safe pmr view over the request arena), and the concrete column's span
// members point at it.  Single-valued columns are pre-sized in the dispatching
// thread (allocArray(columnSize)) and the parallel per-segment tasks fill
// distinct slots by index.  Multi-valued sub-arrays and copied string values
// are allocated inside the tasks (concurrently) - safe because the arena is
// thread-safe.  String values are copied into the arena (arenaStr) since their
// source views (TermsEnum / column / stored-field readers) are transient.

#include <algorithm>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <ranges>
#include <span>
#include <variant>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/schema/Flattened.h"
#include "luxir/reader/VectorReader.h"
#include "luxir/search/Collector.h"
#include "luxir/search/RetrievalBatch.h"
#include "luxir/search/RetrievalNumericArrayPlan.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/search/ValueOutput.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/Once.h"
#include "luxir/util/StrRef.h"
#include "luxir/util/geo.h"
#include "luxir/util/Signal.h"
#include "luxir/schema/FieldPattern.h"
#include "luxir/util/luxir_util.h"
#include "luxir/util/thread.h"

namespace luxir {

// Batch-local row index and segment run length. One batch holds at most
// INT32_MAX rows (the DocList row_count is an int32); the same width serves
// the segment-sorted permutation and the per-segment run lengths.
using RowIndex = uint32_t;
using SegmentRuns = std::span<const std::span<RowIndex>>;
using FieldLoaders = std::vector<std::function<void(std::span<RowIndex>)>>;

template <typename F>
void addFieldLoader(FieldLoaders* loaders, SegmentRuns runs, F body) {
  if (loaders) loaders->emplace_back(std::move(body));
  else for (auto run : runs) body(run);
}

inline void loadFields(FanoutScope* tg, FieldLoaders& loaders, SegmentRuns runs) {
  task_group_fanout(tg, loaders.size() * runs.size(), [&](size_t i) {
    size_t loader = i / runs.size();
    auto run = runs[i % runs.size()];
    return [&loaders, loader, run]() { loaders[loader](run); };
  });
}


// How an op's ranked list reaches the client. STREAM: transport batches of
// bounded size, every batch but the last sent as it completes (the emitter
// may pause on backpressure and outlive the request body). FINAL_RESPONSE:
// one batch holding every row, assembled into the request's final response.
// Required beneath a facet bucket slot: an intermediate response there would
// carry only a skeletal facet path, and a bucket binding does not outlive its
// bucket, so nothing may pause.
enum class DocEmission : uint8_t {
  STREAM,
  FINAL_RESPONSE
};

// Exact missing_val support for single-valued columns.  The sentinel
// contract (v[i] != missing_val) is only 100% if the filler provably does
// not occur as a real value in the batch, so the filler is chosen per
// column per batch: per-segment load tasks mark the slots they fill, and
// after the batch's task-group wait a finish pass picks a filler absent
// from the loaded values, writes it into the unfilled slots, and sets
// missing_val.  Multi-valued columns signal missing structurally (empty
// array) and are not tracked.
// Tasks write distinct bytes of present, so no synchronization is needed
// beyond the task-group wait; the deque keeps element addresses stable
// while tasks hold present.data().
struct PendingCol {
  std::vector<uint8_t> present;
  std::function<void(std::span<const uint8_t>)> finish;
};
using PendingCols = std::deque<PendingCol>;

// Run the finish passes.  Call after the batch's load tasks complete.
inline void finishPendingCols(PendingCols& pendingCols) {
  for (auto& p : pendingCols) {
    p.finish(p.present);
  }
}

// Pick a filler value that does not occur among the present slot values,
// working in the Emit's encoded (order-preserving int64) space.  Preference
// order: 0 (cheapest varint for ints), then the low and high extremes, then
// any unused value.  Emits with foldZeros (floats/doubles) treat +0.0 and
// -0.0 as one value, since clients compare with ==; NaN is never chosen (it
// lies outside [encLo, encHi]).  No sorting: the common path is a single
// scan testing three candidates, and the rare fallback uses pigeonhole.
template <typename Emit>
typename Emit::value_type pickMissingVal(std::span<const typename Emit::value_type> vals,
                                         std::span<const uint8_t> present) {
  using V = typename Emit::value_type;
  const int64_t encLo = Emit::encLo();
  const int64_t encHi = Emit::encHi();

  // One scan testing only the three preferred fillers.  encodeVal((V)0) is 0
  // for every type, so the zero test is e == 0; for floats a present -0.0
  // (which encodes to -1) also blocks the +0.0 filler since they compare ==.
  bool zeroTaken = false, loTaken = false, hiTaken = false;
  for (size_t i = 0; i < vals.size(); i++) {
    if (!present[i]) continue;
    int64_t e = Emit::encodeVal(vals[i]);
    if (e == 0 || (Emit::foldZeros && e == -1)) zeroTaken = true;
    if (e == encLo) loTaken = true;
    if (e == encHi) hiTaken = true;
  }
  if (!zeroTaken) return (V)0;
  if (!loTaken) return Emit::decodeEnc(encLo);
  if (!hiTaken) return Emit::decodeEnc(encHi);

  // Degenerate batch: it holds 0 and both extremes.  Among the n+1
  // consecutive encodings [encLo, encLo+n] (n = present count) at most n can
  // be present, so one is free.  Mark the in-window values and return the
  // first hole - O(n), no sort.
  int64_t n = 0;
  for (size_t i = 0; i < present.size(); i++) n += present[i] ? 1 : 0;
  std::vector<char> taken(n + 1, 0);
  for (size_t i = 0; i < vals.size(); i++) {
    if (!present[i]) continue;
    // Unsigned: for the int column encLo is INT64_MIN, so encodeVal - encLo
    // overflows signed int64 (UB, miscompiled at -O2) for any value above
    // encLo.  In unsigned arithmetic the window [encLo, encLo+n] maps to
    // off in [0, n]; everything outside wraps to a large value that the
    // single off <= n test rejects.
    uint64_t off = (uint64_t)Emit::encodeVal(vals[i]) - (uint64_t)encLo;
    if (off <= (uint64_t)n) taken[off] = 1;
  }
  for (int64_t j = 0; j <= n; j++) {
    if (!taken[j]) return Emit::decodeEnc(encLo + j);
  }
  return Emit::decodeEnc(encLo);  // unreachable by pigeonhole
}

// Slots shared by a stored request and the decorators that read it.
struct StoredTarget {
  std::span<std::string_view> starget;
  std::span<api::ArrStr> mtarget;
  uint8_t* present = nullptr;  // Single-valued presence, including "".

  std::span<const std::string_view> values(size_t row) const {
    if (!mtarget.empty()) return mtarget[row].v;
    if (present && present[row]) return starget.subspan(row, 1);
    return {};
  }
};

// One destination for a field in a stored resource. The group shares its chunk decode.
struct StoredReq {
  std::string_view fieldName;
  FieldType* fieldType;
  IndexReader::FieldSegments infos;
  StoredTarget target;
  std::pmr::memory_resource& memory;
};

// Allocate the output Column (col_s or multi_s) for a TEXT/STRING field and
// return mutable spans into its arena storage.  Used by both column retrieval
// (loadStrCol) and stored retrieval - the output shape is identical.  Leaves
// spans empty when columnSize is 0.  Returns the presence slots for a
// single-valued column (null for multi, which signals missing structurally).
inline uint8_t* allocStringColumn(luxir::api::Column& fieldCol, size_t columnSize, bool multi,
                                  std::span<std::string_view>& starget,
                                  std::span<luxir::api::ArrStr>& mtarget,
                                  PendingCols& pendingCols, std::pmr::memory_resource& mr)
{
  if (columnSize == 0) return nullptr;
  if (!multi) {
    auto& strCol = fieldCol.kind.emplace<luxir::api::ColStr>();
    starget = std::span<std::string_view>(build::allocArray(strCol.v, columnSize, mr), columnSize);

    auto& pending = pendingCols.emplace_back();
    pending.present.assign(columnSize, 0);
    pending.finish = [&strCol, &mr](std::span<const uint8_t> present) {
      auto v = std::span<std::string_view>(const_cast<std::string_view*>(strCol.v.data()), strCol.v.size());
      // "" is the default filler; only when a real empty string occurs must
      // a different filler be used: one byte past the largest present value
      // is greater than every present value, so it cannot collide.
      bool emptyPresent = false;
      for (size_t i = 0; i < present.size(); i++) {
        if (present[i] && v[i].empty()) {
          emptyPresent = true;
          break;
        }
      }
      if (!emptyPresent) return;
      std::string_view maxStr;
      for (size_t i = 0; i < present.size(); i++) {
        if (present[i] && v[i] > maxStr) maxStr = v[i];
      }
      std::string filler = std::string(maxStr) + '\0';
      strCol.missing_val = build::arenaStr(mr, filler);  // copy filler into the arena
      for (size_t i = 0; i < present.size(); i++) {
        if (!present[i]) v[i] = strCol.missing_val;
      }
    };
    return pending.present.data();
  } else {
    auto& strCol = fieldCol.kind.emplace<luxir::api::ArrArrStr>();
    mtarget = std::span<luxir::api::ArrStr>(build::allocArray(strCol.v, columnSize, mr), columnSize);
    return nullptr;
  }
}

// Per-segment body of loadStrCol.  Reads the field's column for one
// segment and writes values into starget (single) or mtarget (multi).
// No-op if the field isn't in the segment.  Extracted so the stored-fields
// path can fall back here when a segment predates the STORED flag.
namespace retrieval {
template<class Output>
void loadMappedOrdinalArrays(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& field,
    std::span<const RowIndex> rows, std::span<const segdoc> docs, std::span<api::ArrStr> multiple,
    std::pmr::memory_resource& memory, const Output& output);

template<class Output>
void loadMappedRankOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& field,
    std::span<const RowIndex> rows, std::span<const segdoc> docs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& memory, const Output& output);
}


template <typename Output>
inline void loadMappedStrColForSegment(PostingsReader& postingsReader, const DecodedFieldRecord& info, FieldType& fieldType,
    std::span<RowIndex> idxSpan, std::span<const segdoc> segDocs, std::span<std::string_view> starget,
    std::span<api::ArrStr> mtarget, uint8_t* present, std::pmr::memory_resource& mr, const Output& output) {
  const auto* ord = info.ordColumn();
  if (!ord && !info.bytesColumn()) return;
  auto sortedDocs = idxSpan | std::views::transform([segDocs](RowIndex row) { return segDocs[row].docId(); });
  auto poolGuard = MemPool::threadLocalPoolGuard();

  if (!fieldType.multiValued()) {
    if (ord) {
      TermsEnum tenum(poolGuard.pool(), postingsReader, info);
      auto valHandler = [&](size_t idx, int32_t doc, int32_t val) {
        assert(segDocs[idxSpan[idx]].docId() == doc && val > 0);
        tenum.seekOrd((int32_t) val - 1);
        starget[idxSpan[idx]] = outputTerm((std::string_view)tenum.term(), mr, output);
        if (present) present[idxSpan[idx]] = 1;
      };
      OrdColReader::getSingleValues(postingsReader, info, sortedDocs, valHandler);
    } else {
      auto valHandler = [&](size_t idx, int32_t doc, std::string_view val) {
        assert(segDocs[idxSpan[idx]].docId() == doc);
        starget[idxSpan[idx]] = outputTerm(val, mr, output);
        if (present) present[idxSpan[idx]] = 1;
      };
      StrColReader::getValues(poolGuard.pool(), postingsReader, info, sortedDocs, valHandler);
    }
  } else {
    if (ord) {
      TermsEnum tenum(poolGuard.pool(), postingsReader, info);
      auto valHandler = [&](size_t idx, int32_t doc, int32_t val) {
        assert(segDocs[idxSpan[idx]].docId() == doc && val > 0);
        auto& target = mtarget[idxSpan[idx]];
        tenum.seekOrd(val - 1);
        *build::allocArray(target.v, 1, mr) = outputTerm((std::string_view)tenum.term(), mr, output);
      };
      OrdColReader::getSingleValues<true>(postingsReader, info, sortedDocs, valHandler);
    } else {
      auto valHandler = [&](size_t idx, int32_t doc, std::string_view val, int64_t valIdx, int64_t numValues) {
        assert(segDocs[idxSpan[idx]].docId() == doc);
        luxir::api::ArrStr& target = mtarget[idxSpan[idx]];
        if (valIdx == 0) build::allocArray(target.v, numValues, mr);
        const_cast<std::string_view*>(target.v.data())[valIdx] = outputTerm(val, mr, output);
      };
      StrColReader::getMultiValues(poolGuard.pool(), postingsReader, info, sortedDocs, valHandler);
    }
  }
}

template <typename Output>
inline void loadStrColForSegment(SearchRequest& req, IndexReader& reader, const DecodedFieldRecord* info, FieldType& fieldType,
    std::span<RowIndex> rows, std::span<const segdoc> docs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr, const Output& output) {
  if (!info) return;
  auto& postings = reader.segments()[docs[rows.front()].segment()].postingsReader();
  auto* column = info->ordColumn();
  if (column && info->endValueRanks() && fieldType.multiValued()) [[unlikely]] {
    retrieval::loadMappedOrdinalArrays(req, postings, *info, rows, docs, multiple, mr, output);
    return;
  }
  if (column && !info->endValueRanks() && info->docsWithField != postings.maxDoc() &&
      column->indexing == field_parts::OrdIndexing::RANK) [[unlikely]] {
    retrieval::loadMappedRankOrdinals(req, postings, *info, rows, docs, single, multiple, present, mr, output);
    return;
  }
  loadMappedStrColForSegment(postings, *info, fieldType, rows, docs, single, multiple, present, mr, output);
}

// The same load for a reader with cached images: dictionary lookups go through the batch.
// Defined in EmitCachedDocs.cpp so the direct loaders above compile without it.
template <typename Output>
void loadCachedStrColForSegment(SearchRequest& req, IndexReader& reader,
    const DecodedFieldRecord* info, FieldType& fieldType, std::span<RowIndex> rows,
    std::span<const segdoc> segDocs, std::span<std::string_view> single, std::span<api::ArrStr> multiple,
    uint8_t* present, std::pmr::memory_resource& mr, const Output& output, RetrievalBatch& retrieval);

inline void loadStrColForSegment(SearchRequest& req, IndexReader& reader, const DecodedFieldRecord* info, FieldType& fieldType,
    std::span<RowIndex> idxSpan, std::span<const segdoc> segDocs,
    std::span<std::string_view> starget, std::span<api::ArrStr> mtarget,
    uint8_t* present, std::pmr::memory_resource& mr, uint64_t flags, RetrievalBatch* retrieval) {
  withNatureOutput<std::string_view>(fieldType.valueNature(), flags, mr, [&] { return fieldType.name(); }, [&](auto output) {
    if (retrieval) {
      loadCachedStrColForSegment(req, reader, info, fieldType, idxSpan, segDocs, starget, mtarget,
                                 present, mr, output, *retrieval);
    } else {
      loadStrColForSegment(req, reader, info, fieldType, idxSpan, segDocs, starget, mtarget, present, mr, output);
    }
  });
}

// loadStrCol when the output spans are already allocated (by the caller's
// earlier allocStringColumn).  Dispatches one per-segment task per run.
inline void loadStrColWithTargets(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos, FieldType& fieldType,
                                  std::span<std::string_view> starget, std::span<luxir::api::ArrStr> mtarget,
                                  uint8_t* present,
                                  std::span<const segdoc> segDocs, SegmentRuns runs, FieldLoaders* loaders,
                                  std::pmr::memory_resource& mr, uint64_t flags, RetrievalBatch* retrieval)
{
  withNatureOutput<std::string_view>(fieldType.valueNature(), flags, mr, [&] { return fieldType.name(); }, [&](auto output) {
    if (retrieval) {
      addFieldLoader(loaders, runs, [&req, &reader, infos, &fieldType, segDocs, starget, mtarget, present, &mr, output, retrieval](std::span<RowIndex> idxSpan) {
        loadCachedStrColForSegment(req, reader, infos.at(segDocs[idxSpan[0]].segment()), fieldType,
                                   idxSpan, segDocs, starget, mtarget, present, mr, output, *retrieval);
      });
    } else {
      addFieldLoader(loaders, runs, [&req, &reader, infos, &fieldType, segDocs, starget, mtarget, present, &mr, output](std::span<RowIndex> idxSpan) {
        loadStrColForSegment(req, reader, infos.at(segDocs[idxSpan[0]].segment()), fieldType, idxSpan, segDocs, starget, mtarget, present, mr, output);
      });
    }
  });
}

inline void loadStrCol(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos, FieldType& fieldType,
                       std::span<const segdoc> segDocs, SegmentRuns runs,
                       luxir::api::Column& fieldCol,
                       FieldLoaders* loaders, PendingCols& pendingCols, std::pmr::memory_resource& mr, uint64_t flags,
                       RetrievalBatch* retrieval)
{
  auto columnSize = segDocs.size();
  if (columnSize == 0) return;
  std::span<std::string_view> starget;
  std::span<luxir::api::ArrStr> mtarget;
  uint8_t* present = allocStringColumn(fieldCol, columnSize, fieldType.multiValued(),
                                       starget, mtarget, pendingCols, mr);
  loadStrColWithTargets(req, reader, infos, fieldType, starget, mtarget, present, segDocs, runs, loaders, mr, flags, retrieval);
}

// The rows of one segment whose _source_ records are read, and how many of the
// first of them prefetchSourceRuns() covered.
struct SourceRows {
  const SourceReader* source = nullptr;
  std::span<RowIndex> rows;
  // Released when the rows are read: it holds pins and decompression buffers.
  std::optional<SourceReader::Cursor> cursor{std::in_place};
  std::vector<int32_t> window;  // the docs of the rows being read
  size_t prefetched = 0;
};

// Prefetches the first rows of every segment together, so a page of hits
// spread over many segments waits for the rounds of one and not for those of
// each in turn. window(run, start, count) sets run.window to the docs to read
// of those rows. One segment is left to its own loop, which prefetches the same.
template <class Window>
void prefetchSourceRuns(std::span<SourceRows> runs, Window&& window) {
  if (runs.size() < 2) return;
  size_t left = SourceReader::kPrefetchRoundDocs;
  std::vector<SourceReader::Prefetch> segments;
  std::vector<std::pair<SourceRows*, size_t>> counts;
  for (auto& run : runs) {
    if (!run.source) continue;
    size_t count = std::min({run.rows.size(), SourceReader::kPrefetchDocs, left});
    if (count == 0) break;
    window(run, (size_t)0, count);
    segments.push_back({run.source, run.window, &*run.cursor});
    counts.emplace_back(&run, count);
    left -= count;
  }
  size_t n = SourceReader::prefetch(segments);
  for (auto [run, count] : std::span(counts).first(n)) run->prefetched = count;
}

// The _source_ pseudo-field: each document as it was submitted, from the
// segment's source store. A string column holding raw JSON text (the JSON
// response splices it in unquoted); docs without a stored source stay missing,
// or fail the request when it requires every hit's source (an export).
inline void loadSource(SearchRequest& req, IndexReader& reader, std::span<const segdoc> segDocs, SegmentRuns runs,
                       luxir::api::Column& fieldCol, FieldLoaders* loaders, PendingCols& pendingCols,
                       std::pmr::memory_resource& mr)
{
  auto columnSize = segDocs.size();
  if (columnSize == 0) return;
  std::span<std::string_view> starget;
  std::span<luxir::api::ArrStr> mtarget;
  uint8_t* present = allocStringColumn(fieldCol, columnSize, false, starget, mtarget, pendingCols, mr);
  auto window = [segDocs](SourceRows& run, size_t start, size_t count) {
    run.window.clear();
    for (RowIndex idx : run.rows.subspan(start, count)) run.window.push_back(segDocs[idx].docId());
  };
  // Shared by the loaders, one of which runs for each segment.
  struct Sources {
    OnceFlag prefetched;  // by the first loader, so other fields load meanwhile
    std::vector<SourceRows> runs;
  };
  auto sources = std::make_shared<Sources>();
  sources->runs = std::vector<SourceRows>(runs.size());
  for (size_t i = 0; i < runs.size(); i++) {
    sources->runs[i].source = reader.segments()[segDocs[runs[i][0]].segment()].source();
    sources->runs[i].rows = runs[i];
  }
  addFieldLoader(loaders, runs, [&req, &reader, segDocs, starget, present, &mr, sources, window](std::span<RowIndex> idxSpan) {
    const auto& segment = reader.segments()[segDocs[idxSpan[0]].segment()];
    callOnce(sources->prefetched, [&] { prefetchSourceRuns(sources->runs, window); });
    auto& run = *std::ranges::find(sources->runs, idxSpan.data(), [](const SourceRows& r) { return r.rows.data(); });
    auto* source = run.source;
    auto missing = [&](RowIndex idx, const char* why) {
      if (!req.requireSource) return;
      throw RequestError(std::format("document {} of segment {} has {} stored source; source=true needs every "
                                     "hit stored (fetch _source_ without it to get null for such documents)",
                                     segDocs[idx].docId(), segment.segInfo.seg_id, why), "missing_source");
    };
    if (!source) {
      missing(idxSpan[0], "no");
      return;
    }
    source::Record record;
    std::string json;
    // idxSpan is in doc order, so consecutive docs share a decompressed block.
    for (size_t start = 0, count = 0; start < idxSpan.size(); start += count) {
      if (start == 0 && run.prefetched) {
        count = run.prefetched;
      } else {
        count = std::min(SourceReader::kPrefetchDocs, idxSpan.size() - start);
        window(run, start, count);
        source->prefetch(run.window, *run.cursor);
      }
      for (RowIndex idx : idxSpan.subspan(start, count)) {
        auto status = source->fetch(segDocs[idx].docId(), *run.cursor, record);
        if (status != SourceReader::Status::OK) {
          missing(idx, status == SourceReader::Status::NONE ? "no" : "an unreadable");
          continue;
        }
        if (!SourceReader::renderJson(record, json)) {
          missing(idx, "an undecodable");
          continue;
        }
        starget[idx] = build::arenaStr(mr, json);
        present[idx] = 1;
      }
    }
    run.cursor.reset();
  });
}

// Per-type policies for emitting numeric columns.  INT columns hold the
// value directly; FLOAT/DOUBLE columns hold sortable bits (see
// util/NumericUtils.h) that decode() turns back into the client-facing
// floating point value.  encodeVal/decodeEnc map client-facing values to
// the order-preserving int64 space pickMissingVal searches in (identity
// for ints, sortable bits for floats/doubles).
template <typename T> struct ColEmit;

template <> struct ColEmit<int64_t> {
  using value_type = int64_t;
  using arr_type = luxir::api::ArrInt;
  static constexpr bool foldZeros = false;
  static auto& singleCol(luxir::api::Column& col) { return col.kind.emplace<luxir::api::ColInt>(); }
  static auto& multiCol(luxir::api::Column& col) { return col.kind.emplace<luxir::api::ArrArrInt>(); }
  static int64_t decode(int64_t raw) { return raw; }
  static int64_t encodeVal(int64_t v) { return v; }
  static int64_t decodeEnc(int64_t e) { return e; }
  static int64_t encLo() { return std::numeric_limits<int64_t>::min(); }
  static int64_t encHi() { return std::numeric_limits<int64_t>::max(); }
};

template <> struct ColEmit<float> {
  using value_type = float;
  using arr_type = luxir::api::ArrFloat;
  static constexpr bool foldZeros = true;
  static auto& singleCol(luxir::api::Column& col) { return col.kind.emplace<luxir::api::ColFloat>(); }
  static auto& multiCol(luxir::api::Column& col) { return col.kind.emplace<luxir::api::ArrArrFloat>(); }
  static float decode(int64_t raw) { return sortableInt32ToFloat((int32_t)raw); }
  static int64_t encodeVal(float v) { return (int64_t)floatToSortableInt32(v); }
  static float decodeEnc(int64_t e) { return sortableInt32ToFloat((int32_t)e); }
  static int64_t encLo() { return (int64_t)floatToSortableInt32(-std::numeric_limits<float>::infinity()); }
  static int64_t encHi() { return (int64_t)floatToSortableInt32(std::numeric_limits<float>::infinity()); }
};

template <> struct ColEmit<double> {
  using value_type = double;
  using arr_type = luxir::api::ArrDouble;
  static constexpr bool foldZeros = true;
  static auto& singleCol(luxir::api::Column& col) { return col.kind.emplace<luxir::api::ColDouble>(); }
  static auto& multiCol(luxir::api::Column& col) { return col.kind.emplace<luxir::api::ArrArrDouble>(); }
  static double decode(int64_t raw) { return sortableInt64ToDouble(raw); }
  static int64_t encodeVal(double v) { return doubleToSortableInt64(v); }
  static double decodeEnc(int64_t e) { return sortableInt64ToDouble(e); }
  static int64_t encLo() { return doubleToSortableInt64(-std::numeric_limits<double>::infinity()); }
  static int64_t encHi() { return doubleToSortableInt64(std::numeric_limits<double>::infinity()); }
};

template <> struct ColEmit<std::string_view> {
  using value_type = std::string_view;
  using arr_type = luxir::api::ArrStr;
};

template <> struct ColEmit<bool> {
  using value_type = api::Val;
  using arr_type = api::ArrVal;
};

template <typename Emit>
struct ColumnDecode {
  auto operator()(int64_t raw) const { return Emit::decode(raw); }
};

template<class Emit, class Decode>
struct NumericArrayOutput {
  using Element = typename Emit::value_type;
  std::span<Element> scalar; // Holds array variants for generic value output.
  std::span<typename Emit::arr_type> arrays;
  std::pmr::memory_resource& memory;
  Decode decode;

  typename Emit::arr_type& target(size_t row) const {
    if constexpr (std::is_same_v<Element, api::Val>) return std::get<api::ArrVal>(scalar[row].kind);
    else return arrays[row];
  }

  Element* allocate(size_t count) const {
    std::span<const Element> unpublished;
    return build::allocArray(unpublished, count, memory);
  }

  void write(Element* values, size_t offset, int64_t raw) const {
    if constexpr (std::is_same_v<Element, api::Val>) values[offset].kind = decode(raw);
    else values[offset] = decode(raw);
  }

  void write(Element* values, size_t offset, std::span<const int64_t> raw) const {
    for (auto value : raw) write(values, offset++, value);
  }

  void writeDirect(size_t row, int64_t value, int64_t offset, int64_t count) const {
    auto& output = target(row);
    if (offset == 0) build::allocArray(output.v, count, memory);
    write(const_cast<Element*>(output.v.data()), (size_t)offset, value);
  }

  void publish(size_t row, const Element* values, size_t count) const {
    target(row).v = std::span(values, count);
  }
};

// One segment's rows from a cached single-valued int64 column through the
// dense or sparse ranged path. False leaves them to the whole reader.
template<class Writer>
inline bool loadCachedPoints(RetrievalBatch& retrieval, PostingsReader& postings, const DecodedFieldRecord& info,
                             std::span<RowIndex> rows, std::span<const segdoc> docs, Writer write) {
  if (RetrievalBatch::cachedNumericPoints(postings, info)) {
    auto source = retrieval.numericSource(postings, info, rows, docs);
    if (const auto& views = source.whole) {
      auto sortedDocs = rows | std::views::transform([docs](auto row) { return docs[row].docId(); });
      IntColReader::projectDense((*views)[0], (*views)[1], postings.maxDoc(), sortedDocs,
                                 [&](size_t i, int32_t, int64_t value) { write(rows[i], value); });
    } else {
      retrieval.loadNumericPoints(postings, info, rows, docs, source.local, std::move(write));
    }
    return true;
  }
  if (RetrievalBatch::cachedSparseNumericPoints(postings, info)) {
    retrieval.loadSparseNumericPoints(postings, info, rows, docs, std::move(write));
    return true;
  }
  return false;
}

// The same for an int64 column read as per-document arrays.
template<class Writer>
inline bool loadCachedArrays(RetrievalBatch& retrieval, PostingsReader& postings, const DecodedFieldRecord& info,
                             std::span<RowIndex> rows, std::span<const segdoc> docs, Writer writer) {
  if (!RetrievalBatch::cachedNumericArrays(postings, info)) return false;
  retrieval.loadNumericArrays(postings, info, rows, docs, std::move(writer));
  return true;
}

// The caller finishes the batch and waits before releasing loader resources.
template <typename Emit, typename Decode = ColumnDecode<Emit>>
inline void loadNumCol(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos, FieldType& fieldType,
                       std::span<const segdoc> segDocs, SegmentRuns runs,
                       luxir::api::Column& fieldCol,
                       FieldLoaders* loaders, PendingCols& pendingCols, std::pmr::memory_resource& mr,
                       RetrievalBatch* retrieval, Decode decode = {})
{
  std::span<typename Emit::value_type> starget; // single valued target
  std::span<typename Emit::arr_type> mtarget;   // multi-valued target
  uint8_t* present = nullptr;
  auto columnSize = segDocs.size();

  if (columnSize == 0) {
    return;
  }

  if constexpr (std::is_same_v<typename Emit::value_type, api::Val>) {
    auto& col = fieldCol.kind.emplace<api::ColVal>();
    starget = {build::allocArray(col.v, columnSize, mr), columnSize};
    if (fieldType.multiValued()) {
      for (auto& value : starget) value.kind.template emplace<api::ArrVal>();
    }
  } else if constexpr (std::is_same_v<typename Emit::value_type, std::string_view>) {
    present = allocStringColumn(fieldCol, columnSize, fieldType.multiValued(),
                                starget, mtarget, pendingCols, mr);
  } else if (!fieldType.multiValued()) {
    auto& numCol = Emit::singleCol(fieldCol);
    starget = std::span<typename Emit::value_type>(build::allocArray(numCol.v, columnSize, mr), columnSize);

    auto& pending = pendingCols.emplace_back();
    pending.present.assign(columnSize, 0);
    present = pending.present.data();
    pending.finish = [&numCol](std::span<const uint8_t> present) {
      auto* data = const_cast<typename Emit::value_type*>(numCol.v.data());
      size_t n = present.size();
      auto filler = pickMissingVal<Emit>({data, n}, present);
      numCol.missing_val = filler;
      for (size_t i = 0; i < n; i++) {
        if (!present[i]) data[i] = filler;
      }
    };
  } else {
    auto& numCol = Emit::multiCol(fieldCol);
    mtarget = std::span<typename Emit::arr_type>(build::allocArray(numCol.v, columnSize, mr), columnSize);
  }
  auto load = [&reader, infos, &fieldType, segDocs, starget, mtarget, present, &mr, decode]
      <bool Cached>(std::span<RowIndex> idxSpan, RetrievalBatch* retrieval) {
    auto sortedSegDocs = idxSpan | std::views::transform([&segDocs](auto idx) { return segDocs[idx]; });
    auto segNum = sortedSegDocs[0].segment();
    auto sortedDocs = sortedSegDocs | std::views::transform([](const auto& sd) { return sd.docId(); });

    auto* info = infos.at(segNum);
    const auto* number = info ? info->numberColumn() : nullptr;
    if (!number) return;
    auto& postingsReader = reader.segments()[segNum].postingsReader();
    auto poolGuard = MemPool::threadLocalPoolGuard();

    if (!fieldType.multiValued()) {
      auto write = [starget, present, decode](RowIndex row, int64_t val) {
        if constexpr (std::is_same_v<typename Emit::value_type, api::Val>) {
          starget[row].kind = decode(val);
        } else {
          starget[row] = decode(val);
          present[row] = 1;
        }
      };
      auto valHandler = [&](size_t idx, int32_t doc, int64_t val) {
        assert(segDocs[idxSpan[idx]].docId() == doc);
        write(idxSpan[idx], val);
      };
      if constexpr (Cached) {
        if (loadCachedPoints(*retrieval, postingsReader, *info, idxSpan, segDocs, write)) return;
      }
      IntColReader::getSingleValues(poolGuard.pool(), postingsReader, *info, sortedDocs, valHandler);
    } else {
      if constexpr (Cached) {
        if (loadCachedArrays(*retrieval, postingsReader, *info, idxSpan, segDocs,
                             NumericArrayOutput<Emit, Decode>{starget, mtarget, mr, decode})) return;
      }
      IntColReader column(postingsReader, *info);
      projectNumericArrayRows(column, idxSpan, segDocs, NumericArrayOutput<Emit, Decode>{starget, mtarget, mr, decode});
    }
  };
  if (retrieval) {
    addFieldLoader(loaders, runs, [load, retrieval](auto rows) { load.template operator()<true>(rows, retrieval); });
  } else {
    addFieldLoader(loaders, runs, [load](auto rows) { load.template operator()<false>(rows, nullptr); });
  }
}

// A range field's values as a Column.col_val, one Val per output row:
// {"gte": min, "lte": max} through the element output policy, with an open
// end omitted. Rows without a value stay unset.
// There is no typed column arm for intervals; placeBatchColumns moves the
// column to the row maps when the placement asks for rows.
template<class Output>
struct IntervalValues {
  using Element = int64_t;
  std::span<luxir::api::Val> target;
  const RangeFieldType& fieldType;
  std::pmr::memory_resource& memory;
  Output output;
  mutable int64_t min = 0; // The whole reader's pending low end.

  void render(luxir::api::Val& value, int64_t low, int64_t high) const {
    auto& map = value.kind.emplace<luxir::api::Map>();
    auto setBound = [&](std::string_view key, int64_t encoded) {
      auto* bound = build::mapSlot<luxir::api::Val>(map.fields, 2, key, memory);
      if (fieldType.elementType() == FieldType::DOUBLE) bound->kind = sortableInt64ToDouble(encoded);
      else bound->kind = encoded;
      renderValue(*bound, output);
    };
    auto domain = fieldType.domainBounds();
    if (low != domain.lo) setBound("gte", low);
    if (high != domain.hi) setBound("lte", high);
  }

  // Single-valued: the doc's first pair is its interval.
  void writeDirect(size_t row, int64_t value, int64_t offset, int64_t) const {
    if (offset == 0) min = value;
    else if (offset == 1) render(target[row], min, value);
  }

  Element* allocate(size_t count) const {
    std::span<const Element> unpublished;
    return build::allocArray(unpublished, count, memory);
  }
  void write(Element* values, size_t offset, std::span<const int64_t> raw) const {
    std::ranges::copy(raw, values + offset);
  }
  void publish(size_t row, const Element* values, size_t count) const {
    if (count >= 2) render(target[row], values[0], values[1]);
  }
};

inline void loadRangeVals(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos,
                          RangeFieldType& fieldType, uint64_t flags, std::span<const segdoc> segDocs,
                          SegmentRuns runs, luxir::api::Column& fieldCol,
                          FieldLoaders* loaders, std::pmr::memory_resource& mr, RetrievalBatch* retrieval)
{
  auto& col = fieldCol.kind.emplace<luxir::api::ColVal>();
  if (segDocs.empty()) return;
  auto* vals = build::allocArray(col.v, segDocs.size(), mr);
  std::span<luxir::api::Val> target(vals, segDocs.size());
  withNatureOutput(fieldType.element->valueNature(), flags, mr, [&] { return fieldType.name(); }, [&](auto output) {
    addFieldLoader(loaders, runs, [&req, &reader, infos, &fieldType, segDocs, target, &mr, output, retrieval](std::span<RowIndex> idxSpan) {
      auto sortedSegDocs = idxSpan | std::views::transform([&segDocs](auto idx) { return segDocs[idx]; });
      auto segNum = sortedSegDocs[0].segment();
      auto sortedDocs = sortedSegDocs | std::views::transform([](const auto& sd) { return sd.docId(); });
      auto* info = infos.at(segNum);
      const auto* number = info ? info->numberColumn() : nullptr;
      if (!number) return;

      auto& postingsReader = reader.segments()[segNum].postingsReader();
      IntervalValues<decltype(output)> values{target, fieldType, mr, output};
      // Every interval column has end-value ranks, so it always reads as arrays.
      if (retrieval && loadCachedArrays(*retrieval, postingsReader, *info, idxSpan, segDocs, values)) return;
      auto poolGuard = MemPool::threadLocalPoolGuard();
      IntColReader::getValues(poolGuard.pool(), postingsReader, *info, sortedDocs,
          [&](size_t idx, int32_t doc, int64_t val, int64_t valIdx, int64_t numValues) {
            assert(segDocs[idxSpan[idx]].docId() == doc);
            unused(doc);
            values.writeDirect(idxSpan[idx], val, valIdx, numValues);
          });
    });
  });
}

// Decode a GEO_POINT column as col_val in the ingest shape, so returned
// points index back unchanged: a single-valued field gives each document
// [lon, lat] and a multi-valued one [[lon, lat], ...], by the field's
// cardinality rather than the document's point count. A missing document
// leaves the kind unset.
struct GeoPointValues {
  using Element = luxir::api::Val;
  std::span<luxir::api::Val> target;
  std::pmr::memory_resource& memory;

  void render(luxir::api::Val& point, int64_t value) const {
    double* lonLat = build::allocArray(point.kind.emplace<luxir::api::ArrDouble>().v, 2, memory);
    lonLat[0] = geo::decodeLongitude(geo::unpackLongitude(value));
    lonLat[1] = geo::decodeLatitude(geo::unpackLatitude(value));
  }

  // Single-valued rows.
  void operator()(RowIndex row, int64_t value) const { render(target[row], value); }

  void writeDirect(size_t row, int64_t value, int64_t offset, int64_t count) const {
    auto& points = target[row];
    if (offset == 0) build::allocArray(points.kind.emplace<luxir::api::ArrVal>().v, (size_t)count, memory);
    auto& array = std::get<luxir::api::ArrVal>(points.kind);
    render(const_cast<luxir::api::Val&>(array.v[(size_t)offset]), value);
  }

  Element* allocate(size_t count) const {
    std::span<const Element> unpublished;
    return build::allocArray(unpublished, count, memory);
  }
  void write(Element* values, size_t offset, std::span<const int64_t> raw) const {
    for (auto value : raw) render(values[offset++], value);
  }
  void publish(size_t row, const Element* values, size_t count) const {
    if (count) target[row].kind.emplace<luxir::api::ArrVal>().v = std::span(values, count);
  }
};

inline void loadGeoCol(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos, FieldType& fieldType,
                       std::span<const segdoc> segDocs, SegmentRuns runs,
                       luxir::api::Column& fieldCol,
                       FieldLoaders* loaders, std::pmr::memory_resource& mr, RetrievalBatch* retrieval)
{
  auto columnSize = segDocs.size();
  if (columnSize == 0) return;
  auto& geoCol = fieldCol.kind.emplace<luxir::api::ColVal>();
  std::span<luxir::api::Val> target(build::allocArray(geoCol.v, columnSize, mr), columnSize);
  bool multi = fieldType.multiValued();
  addFieldLoader(loaders, runs, [&req, &reader, infos, segDocs, target, multi, &mr, retrieval](std::span<RowIndex> idxSpan) {
    auto sortedSegDocs = idxSpan | std::views::transform([&segDocs](auto idx) { return segDocs[idx]; });
    auto segNum = sortedSegDocs[0].segment();
    auto sortedDocs = sortedSegDocs | std::views::transform([](const auto& sd) { return sd.docId(); });
    auto* info = infos.at(segNum);
    const auto* number = info ? info->numberColumn() : nullptr;
    if (!number) return;
    auto& postingsReader = reader.segments()[segNum].postingsReader();
    GeoPointValues values{target, mr};
    if (retrieval) {
      if (multi ? loadCachedArrays(*retrieval, postingsReader, *info, idxSpan, segDocs, values)
                : loadCachedPoints(*retrieval, postingsReader, *info, idxSpan, segDocs, values)) return;
    }
    auto poolGuard = MemPool::threadLocalPoolGuard();
    IntColReader::getValues(poolGuard.pool(), postingsReader, *info, sortedDocs,
        [&](size_t idx, int32_t doc, int64_t val, int64_t valIdx, int64_t numValues) {
          assert(segDocs[idxSpan[idx]].docId() == doc);
          unused(doc);
          if (multi) values.writeDirect(idxSpan[idx], val, valIdx, numValues);
          else values(idxSpan[idx], val);
        });
  });
}

inline void loadVersionRuns(SearchRequest& req, IndexReader& reader, std::span<const segdoc> segDocs, SegmentRuns runs,
                            luxir::api::Column& fieldCol, FieldLoaders* loaders,
                            PendingCols& pendingCols, std::pmr::memory_resource& mr) {
  auto& col = fieldCol.kind.emplace<luxir::api::ColInt>();
  auto* target = build::allocArray(col.v, segDocs.size(), mr);
  auto& pending = pendingCols.emplace_back();
  pending.present.assign(segDocs.size(), 1);
  pending.finish = [&col](std::span<const uint8_t> present) {
    col.missing_val = pickMissingVal<ColEmit<int64_t>>(col.v, present);
  };
  addFieldLoader(loaders, runs, [&req, &reader, segDocs, target](std::span<RowIndex> indices) {
    auto segment = segDocs[indices[0]].segment();
    auto& seg = reader.segments()[segment];
    auto& core = seg.segmentCore();
    VersionRuns::Cursor cursor(core.versionRuns());
    // A doc whose record a patch replaced without reindexing it has the
    // patch's version, which its source map records.
    const SourceMap* patched = seg.segInfo.source_versions && seg.source() ? seg.source()->sourceMap() : nullptr;
    auto version = [&](int32_t doc) {
      uint64_t recorded = patched ? patched->version(doc) : 0;
      return (int64_t)(recorded ? recorded : cursor.birth(doc));
    };
    if (reader.path().empty()) {
      for (auto index : indices) target[index] = version(segDocs[index].docId());
    } else {
      OwnershipMapper mapper(core, "", reader.path());
      MemPool pool;
      OwnershipMapper::Cursor owners(mapper, pool);
      for (auto index : indices) target[index] = version(owners.owner(segDocs[index].docId()).owner);
    }
  });
}

// Decode one stored vector value (in its segment's encoding) into a
// Vector.f32's arena float buffer.  Decoding copies, which sidesteps alignment
// of the source bytes (column storage is byte-packed and not guaranteed
// 4-byte aligned).
inline void fillVectorF32(luxir::api::Vector& vec, std::string_view bytes, VectorEncoding encoding,
                          std::pmr::memory_resource& mr) {
  int32_t dims = vcodec::dimsFromBytes(encoding, (int32_t)bytes.size());
  assert(dims >= 0);
  vec.f32.emplace();
  float* fs = build::allocArray(vec.f32->v, dims, mr);
  vcodec::decode(encoding, bytes.data(), dims, fs);
}

inline void loadVectorColForSegmentSingle(SearchRequest& req, IndexReader& reader, const DecodedFieldRecord* info,
                                          std::span<RowIndex> idxSpan,
                                          std::span<const segdoc> segDocs,
                                          std::span<luxir::api::Vector> target, std::pmr::memory_resource& mr)
{
  auto sortedSegDocs = idxSpan | std::views::transform([&segDocs](auto idx) { return segDocs[idx]; });
  auto segNum = sortedSegDocs[0].segment();
  auto sortedDocs = sortedSegDocs | std::views::transform([](const auto& sd) { return sd.docId(); });

  const auto* bytes = info ? info->bytesColumn() : nullptr;
  if (!bytes) return;
  auto& postingsReader = reader.segments()[segNum].postingsReader();
  auto poolGuard = MemPool::threadLocalPoolGuard();
  auto encoding = VectorReader::encodingOf(*info);

  auto valHandler = [&](size_t idx, int32_t doc, std::string_view bytes) {
    assert(segDocs[idxSpan[idx]].docId() == doc);
    unused(doc);
    fillVectorF32(target[idxSpan[idx]], bytes, encoding, mr);
  };
  StrColReader::getValues(poolGuard.pool(), postingsReader, *info, sortedDocs, valHandler);
}

inline void loadVectorColForSegmentMulti(SearchRequest& req, IndexReader& reader, const DecodedFieldRecord* info,
                                         std::span<RowIndex> idxSpan,
                                         std::span<const segdoc> segDocs,
                                         std::span<luxir::api::ArrVector> target, std::pmr::memory_resource& mr)
{
  auto sortedSegDocs = idxSpan | std::views::transform([&segDocs](auto idx) { return segDocs[idx]; });
  auto segNum = sortedSegDocs[0].segment();
  auto sortedDocs = sortedSegDocs | std::views::transform([](const auto& sd) { return sd.docId(); });

  const auto* bytes = info ? info->bytesColumn() : nullptr;
  if (!bytes) return;
  auto& postingsReader = reader.segments()[segNum].postingsReader();
  auto poolGuard = MemPool::threadLocalPoolGuard();
  auto encoding = VectorReader::encodingOf(*info);

  // Multi-valued vectors: each doc's ArrVector holds numValues Vectors. numValues
  // is known at valIdx==0, so the inner Vector span is allocArray'd then filled
  // by index (recovered via the span's data() across valHandler calls).
  auto valHandler = [&](size_t idx, int32_t doc, std::string_view bytes, int64_t valIdx, int64_t numValues) {
    assert(segDocs[idxSpan[idx]].docId() == doc);
    unused(doc);
    luxir::api::ArrVector& outer = target[idxSpan[idx]];
    if (valIdx == 0) build::allocArray(outer.v, numValues, mr);
    fillVectorF32(const_cast<luxir::api::Vector*>(outer.v.data())[valIdx], bytes, encoding, mr);
  };
  StrColReader::getMultiValues(poolGuard.pool(), postingsReader, *info, sortedDocs, valHandler);
}

// Decode a VECTOR column's bytes back to floats in the response.
//
// Single-valued output: Column.col_vec - one Vector per doc; missing docs
// leave the slot's kind oneof unset.
// Multi-valued output:  Column.multi_vec - one ArrVector per doc; missing
// docs (or docs that indexed an empty list) leave an empty ArrVector.
inline void loadVectorCol(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos, FieldType& fieldType,
                          std::span<const segdoc> segDocs, SegmentRuns runs,
                          luxir::api::Column& fieldCol,
                          FieldLoaders* loaders, std::pmr::memory_resource& mr)
{
  auto columnSize = segDocs.size();
  if (columnSize == 0) return;

  if (!fieldType.multiValued()) {
    auto& vecCol = fieldCol.kind.emplace<luxir::api::ColVector>();
    std::span<luxir::api::Vector> target(build::allocArray(vecCol.v, columnSize, mr), columnSize);

    addFieldLoader(loaders, runs, [&req, &reader, infos, segDocs, target, &mr](std::span<RowIndex> idxSpan) {
      loadVectorColForSegmentSingle(req, reader, infos.at(segDocs[idxSpan[0]].segment()), idxSpan, segDocs, target, mr);
    });
  } else {
    auto& arrVecCol = fieldCol.kind.emplace<luxir::api::MultiVector>();
    std::span<luxir::api::ArrVector> target(build::allocArray(arrVecCol.v, columnSize, mr), columnSize);

    addFieldLoader(loaders, runs, [&req, &reader, infos, segDocs, target, &mr](std::span<RowIndex> idxSpan) {
      loadVectorColForSegmentMulti(req, reader, infos.at(segDocs[idxSpan[0]].segment()), idxSpan, segDocs, target, mr);
    });
  }
}

// Copy stored values for one doc into a request's output slot.
inline void storeValuesInReq(const StoredReq& r, size_t slot, std::span<const std::string_view> values) {
  if (values.empty()) return;
  if (r.target.mtarget.empty()) {
    r.target.starget[slot] = build::arenaStr(r.memory, values[0]);
    if (r.target.present) r.target.present[slot] = 1;
  } else {
    luxir::api::ArrStr& target = r.target.mtarget[slot];
    std::string_view* dst = build::allocArray(target.v, values.size(), r.memory);
    for (size_t i = 0; i < values.size(); i++) {
      dst[i] = build::arenaStr(r.memory, values[i]);
    }
  }
}

// Source-backed fields a doc's stored fields lack: its _source_ record holds
// them when it holds its field values at all (source::holdsFieldValues), and
// they are read back out of it as ingest stored them.  A doc whose record does
// not hold them had them stored, so it has none.
struct SourceBackedRun {
  std::vector<const StoredReq*> reqs;
  std::span<const segdoc> segDocs;

  // The docs of `count` rows that lack a value, whose records are read.
  void window(SourceRows& run, size_t start, size_t count) const {
    run.window.clear();
    for (RowIndex idx : run.rows.subspan(start, count)) {
      if (std::ranges::any_of(reqs, [&](const StoredReq* r) { return r->target.values(idx).empty(); })) {
        run.window.push_back(segDocs[idx].docId());
      }
    }
  }
};

inline void loadSourceBackedValues(const SourceBackedRun& backed, SourceRows& run) {
  const auto& [reqs, segDocs] = backed;
  const auto& source = *run.source;
  auto idxSpan = run.rows;
  auto& cursor = *run.cursor;
  SourceReader::Fields fields;
  source::Record record;
  size_t next = run.prefetched;  // the first row no prefetch covered
  for (size_t i = 0; i < idxSpan.size(); i++) {
    RowIndex idx = idxSpan[i];
    if (i == next) {
      size_t count = std::min(SourceReader::kPrefetchDocs, idxSpan.size() - i);
      backed.window(run, i, count);
      source.prefetch(run.window, cursor);
      next += count;
    }
    bool parsed = false;
    for (auto* r : reqs) {
      if (!r->target.values(idx).empty()) continue;
      if (!parsed) {
        // idxSpan is in doc order, so consecutive docs share a decompressed block.
        auto status = source.fetch(segDocs[idx].docId(), cursor, record);
        if (status == SourceReader::Status::UNREADABLE) {
          throw std::runtime_error(std::format("stored field {} of doc {} may live in unreadable source {}",
                                              r->fieldName, segDocs[idx].docId(), source.name()));
        }
        if (status != SourceReader::Status::OK) break;
        if (!fields.parse(record)) break;
        parsed = true;
      }
      fields.values(r->fieldName, [&](std::span<const std::string_view> values) {
        storeValuesInReq(*r, idx, values);
      });
    }
  }
}
void loadCachedStoredFields(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos,
                            const std::vector<StoredReq>& reqs, std::span<const segdoc> segDocs, SegmentRuns runs,
                            FieldLoaders* loaders, uint64_t flags,
                            RetrievalBatch& retrieval);

// A source-only field (STRING-like with no index, column or stored copy) is
// read from each doc's _source_ record, as a source-backed one is.
inline void loadSourceOnlyValues(IndexReader& reader, StoredReq r, std::span<const segdoc> segDocs, SegmentRuns runs,
                                 FieldLoaders* loaders) {
  addFieldLoader(loaders, runs, [&reader, r, segDocs](std::span<RowIndex> idxSpan) {
    // A segment flushed without the store has no source: its docs have no value.
    SourceRows run;
    run.source = reader.segments()[segDocs[idxSpan[0]].segment()].source();
    run.rows = idxSpan;
    if (run.source) loadSourceBackedValues({{&r}, segDocs}, run);
  });
}

// Dispatch stored-fields retrieval for all fields that share one
// resource.  Each segment run launches a single task that opens one
// StoredFieldsReader and decodes every field in the group from the
// shared decompressed chunk.
//
// Per-segment the group is partitioned into (a) fields that exist in the
// segment's stored-fields resource - served from the chunk - and
// (b) fields that don't - served from their column as a fallback, or
// left empty if the field also lacks a column.  This handles both
// pre-STORED segments (no SFR at all) and partial-stored segments (SFR
// present but missing a specific field added later).
inline void loadStoredFieldsForSegment(SearchRequest& req, IndexReader& reader, size_t segNum,
                                       const DecodedFieldRecord* info, const std::vector<StoredReq>& reqs,
                                       std::span<RowIndex> idxSpan, std::span<const segdoc> segDocs,
                                       uint64_t flags, RetrievalBatch* retrieval) {
  auto sfr = info && info->stored() ? std::make_unique<StoredFieldsReader>(reader.segments()[segNum].postingsReader(), *info)
                  : nullptr;

  // Partition reqs: sfrReqs serve from SFR, colReqs fall back to
  // column.  The fallback is attempted for any STRING/ID field type
  // (not just fields whose current schema sets hasColumn): older
  // segments predating a schema change may still have the ord/value
  // column on disk, and loadStrColForSegment no-ops gracefully if the
  // field is actually absent.  TEXT fields have no retrievable column
  // - they stay empty when missing from the segment's SFR.
  std::vector<const StoredReq*> sfrReqs;
  std::vector<const StoredReq*> colReqs;
  sfrReqs.reserve(reqs.size());
  for (const auto& r : reqs) {
    if (sfr && sfr->hasField(r.fieldName)) {
      sfrReqs.push_back(&r);
      continue;
    }
    auto t = r.fieldType->type();
    if (FieldType::storage(t) == FieldType::Storage::TERMS) {
      colReqs.push_back(&r);
    }
  }

  for (auto* r : colReqs) {
    loadStrColForSegment(req, reader, r->infos.at(segNum), *r->fieldType, idxSpan, segDocs,
                         r->target.starget, r->target.mtarget, r->target.present, r->memory, flags, retrieval);
  }

  if (sfrReqs.empty()) return;

  if (sfrReqs.size() == 1) {
    // Single-field fast path: readFieldById skips other stored
    // fields in each doc without materializing their value views.
    // Resolve fid once per segment rather than on every doc call.
    auto* r = sfrReqs[0];
    int32_t fid = sfr->fieldId(r->fieldName);
    assert(fid >= 0);  // partitioning above guarantees presence
    for (int32_t i = 0; i < (int32_t)idxSpan.size(); i++) {
      int32_t doc = segDocs[idxSpan[i]].docId();
      sfr->readFieldById(doc, fid, [&](std::span<const std::string_view> values) {
        storeValuesInReq(*r, idxSpan[i], values);
      });
    }
  } else {
    // Multi-field path: one readDoc pass per doc, matching each
    // entry against the sfr-backed request list.  Typical size is
    // small so a linear scan is fine.
    for (int32_t i = 0; i < (int32_t)idxSpan.size(); i++) {
      int32_t doc = segDocs[idxSpan[i]].docId();
      sfr->readDoc(doc, [&](std::string_view name, std::span<const std::string_view> values) {
        for (auto* r : sfrReqs) {
          if (r->fieldName == name) {
            storeValuesInReq(*r, idxSpan[i], values);
          }
        }
      });
    }
  }
}

inline void loadStoredFields(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos,
                             const std::vector<StoredReq>& reqs,
                             std::span<const segdoc> segDocs, SegmentRuns runs, FieldLoaders* loaders,
                             uint64_t flags, RetrievalBatch* retrieval)
{
  if (retrieval) {
    loadCachedStoredFields(req, reader, infos, reqs, segDocs, runs, loaders, flags, *retrieval);
    return;
  }
  addFieldLoader(loaders, runs, [&req, &reader, infos, &reqs, segDocs, flags](std::span<RowIndex> idxSpan) {
    auto segNum = segDocs[idxSpan.front()].segment();
    loadStoredFieldsForSegment(req, reader, segNum, infos.at(segNum), reqs, idxSpan, segDocs, flags, nullptr);
  });
}

// Row placement: scatter columns into per-doc field maps (DocList.docs).
// The loaders always fill column-shaped storage (pre-sized spans, filled in
// parallel per segment); placeBatchColumns takes the columns that belong in
// rows out of the response, and this pass moves their values into rows.
// Presence follows the column contracts (see forEachPresent).  Missing = key
// absent; no sentinels in rows.  Values share the arena-backed spans and
// string views with the moved columns - nothing is copied.
//
// Returns the mutable row array so the caller can add pseudo-fields
// (_score_).  rowCaps[i] is row i's exact map capacity: its present values
// plus the pseudo-fields the caller will add.
inline luxir::api::Map* scatterColumnsToRows(const SearchResponse::ColumnsType& cols,
                                             luxir::api::DocList& docListProto,
                                             size_t numDocs, std::span<const uint32_t> rowCaps,
                                             std::pmr::memory_resource& mr)
{
  using luxir::api::Val;
  luxir::api::Map* rows = build::allocArray(docListProto.docs, numDocs, mr);
  for (const auto& [field, col] : cols) {
    auto slot = [&](size_t i) -> Val& {
      return *build::mapSlot<Val>(rows[i].fields, rowCaps[i], field, mr);
    };
    if (auto* c = std::get_if<luxir::api::ColStr>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (c->v[i] != c->missing_val) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ColInt>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (c->v[i] != c->missing_val) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ColFloat>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (c->v[i] != c->missing_val) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ColDouble>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (c->v[i] != c->missing_val) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ArrArrStr>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (!c->v[i].v.empty()) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ArrArrInt>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (!c->v[i].v.empty()) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ArrArrFloat>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (!c->v[i].v.empty()) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ArrArrDouble>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (!c->v[i].v.empty()) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ColVal>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (!c->v[i].isNull()) slot(i) = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::ColVector>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (c->v[i].f32.has_value()) slot(i).kind = c->v[i];
    } else if (auto* c = std::get_if<luxir::api::MultiVector>(&col.kind)) {
      for (size_t i = 0; i < numDocs; i++)
        if (!c->v[i].v.empty()) slot(i).kind = c->v[i];
    }
    // monostate can't occur here (loaders always emplace a kind when
    // numDocs > 0).
  }
  return rows;
}

// One resolved returned-field entry (see resolveReturnFields). The output key
// retains the request spelling; physicalName + fieldType identify the source.
// fieldType is resolved from the request schema at selector resolution, so explicit-name
// errors surface before any batch is assembled and the emit loop does no
// per-batch schema lookups; kind selects the physical, score, version, extra, or _source_
// (the document as submitted, as raw JSON) source.
// discovered: from an empty or wildcard selector (COLUMNS leaves such a column
// out of a batch where it has no value).  infos and storedInfos are bound with the
// first rows (see resolveReturnFieldMetadata), so a count-only response never
// looks them up.
// A per-document value the caller computes, returned beside the fields (an
// operation's synthetic output such as a hop count). value(i, out, mr) fills
// the value of ranked document i (absolute rank, like getDoc) and leaves out
// unset for none; mr backs any strings or arrays it allocates.
// batchValue(response, docs, rows, scores, values, mr), when set, fills
// values[row] for the rows of one segment run (ascending documents); docs and
// scores are the batch's, indexed by row.
struct ExtraColumn {
  std::string_view name;
  std::function<void(int64_t i, luxir::api::Val& out, std::pmr::memory_resource& mr)> value;
  std::function<void(SearchResponse&, std::span<const segdoc>, std::span<const uint32_t>,
                     std::span<const float>, std::span<api::Val>, RequestMemResource&)> batchValue = {};
  bool requiresMatch = false;
};

struct SortPlan;

// The synthetic _sort_ column (CollapseMembers.cpp): each returned document's
// values under `sort`, one per clause, as the list ranked it; the score alone
// for a list ranked by score (null or clause-less sort). The plan and the
// reader must outlive the emission (the request's do).
ExtraColumn sortValuesColumn(const SortPlan* sort, IndexReader& reader, uint64_t flags);

// The value of a plugin-typed field, by its type's project() over the
// outputs it reads. The reader must outlive the emission.
ExtraColumn pluginProjectionColumn(std::string_view outputKey, const ResolvedFieldHandle& field, IndexReader& reader);

// Whether the selectors name _sort_, which is returned only when named.
inline bool sortValuesRequested(std::span<const std::string_view> fields) {
  return std::ranges::find(fields, std::string_view("_sort_")) != fields.end();
}

struct MappedReturnFields;

struct ReturnField {
  enum class Kind { PHYSICAL, SCORE, VERSION, EXTRA, DECORATOR, MAPPED, SOURCE };

  std::string_view outputKey;
  std::string_view physicalName;
  FieldType* fieldType;
  Kind kind;
  bool discovered;
  IndexReader::FieldSegments infos{};
  IndexReader::FieldSegments storedInfos{};
  union Source {
    const ExtraColumn* extra;    // Kind::EXTRA only
    const HitDecoratorPlan* decorator; // Kind::DECORATOR only
    MappedReturnFields* mapped;  // Kind::MAPPED only
    constexpr Source() : extra(nullptr) {}
  };
  Source source{};
  AncestorRows* rows = nullptr;
};

struct MappedReturnFields {
  IndexReader& target;
  std::vector<ReturnField> fields;

  explicit MappedReturnFields(IndexReader& target) : target(target) {}
};

void loadMappedFields(SearchResponse& response, const ReturnField& field,
                      std::span<const segdoc> docs, std::span<RowIndex> rows,
                      api::DocList& output, uint64_t flags, RequestMemResource& mr);
bool appendMappedSelector(SearchRequest& req, IndexReader& reader, std::string_view selector,
                          std::vector<ReturnField>& picked, bool discover);


inline void resolveReturnFieldMetadata(IndexReader& reader, std::span<ReturnField> fields) {
  boost::unordered_flat_map<std::pair<IndexReader*, std::string_view>, IndexReader::FieldSegments> resources;
  for (auto& rf : fields) {
    if (rf.kind != ReturnField::Kind::PHYSICAL) {
      if (rf.kind == ReturnField::Kind::MAPPED) resolveReturnFieldMetadata(rf.source.mapped->target, rf.source.mapped->fields);
      continue;
    }
    auto& source = rf.rows ? rf.rows->reader : reader;
    if (rf.fieldType->type() != FieldType::TEXT) rf.infos = source.field(rf.physicalName);
    if (rf.fieldType->isStored()) {
      auto [it, inserted] = resources.try_emplace(
          std::pair<IndexReader*, std::string_view>{&source, rf.fieldType->storedResource_});
      if (inserted) it->second = source.field(it->first.second);
      rf.storedInfos = it->second;
    }
  }
}

// Calls f(i) for each slot i of col that holds a value: single-valued
// columns by missing_val (exact after finishPendingCols), multi-valued ones
// by a non-empty array, vector and value columns by a set oneof.  present,
// when non-null, is the column's PendingCol slot tracker (1 = filled), which
// finishPendingCols makes equivalent; scanning it skips the value compares.
template <typename F>
inline void forEachPresent(const luxir::api::Column& col, const uint8_t* present, F&& f) {
  using namespace luxir::api;
  std::visit([&](const auto& c) {
    using T = std::decay_t<decltype(c)>;
    if constexpr (std::is_same_v<T, std::monostate>) {
      return;
    } else {
      for (size_t i = 0; i < c.v.size(); i++) {
        bool has;
        if constexpr (std::is_same_v<T, ColStr> || std::is_same_v<T, ColInt>
                      || std::is_same_v<T, ColFloat> || std::is_same_v<T, ColDouble>) {
          has = present != nullptr ? present[i] != 0 : c.v[i] != c.missing_val;
        } else if constexpr (std::is_same_v<T, ColVal>) {
          has = !c.v[i].isNull();
        } else if constexpr (std::is_same_v<T, ColVector>) {
          has = c.v[i].f32.has_value();
        } else {
          has = !c.v[i].v.empty();
        }
        if (has) f(i);
      }
    }
  }, col.kind);
}

// Wire size of v as a protobuf varint.
inline size_t varintSize(uint64_t v) {
  size_t n = 1;
  while (v >= 0x80) {
    v >>= 7;
    n++;
  }
  return n;
}

// The wire bytes one missing slot of col costs: zigzag varint of missing_val
// for packed sint64, 4/8 for packed float/double, tag + varint(len) + len of
// missing_val for repeated string, and tag + zero length for an element
// message (multi-valued, vector and value columns).
inline size_t missingSlotBytes(const luxir::api::Column& col) {
  using namespace luxir::api;
  return std::visit([](const auto& c) -> size_t {
    using T = std::decay_t<decltype(c)>;
    if constexpr (std::is_same_v<T, ColStr>) {
      return 1 + varintSize(c.missing_val.size()) + c.missing_val.size();
    } else if constexpr (std::is_same_v<T, ColInt>) {
      int64_t m = (int64_t)c.missing_val;
      return varintSize(((uint64_t)m << 1) ^ (uint64_t)(m >> 63));
    } else if constexpr (std::is_same_v<T, ColFloat>) {
      return 4;
    } else if constexpr (std::is_same_v<T, ColDouble>) {
      return 8;
    } else {
      return 2;
    }
  }, col.kind);
}

// A flattened field returns its object, not its stored values or terms:
// after the loads, replace each flattened field's string column with a
// Column.col_val holding the object each document's values describe (unset =
// missing), so placeBatchColumns handles ROWS, COLUMNS and ADAPTIVE as for any
// value column. columnFields and columnPresent are as for placeBatchColumns; a
// replaced column's tracker is cleared, since col_val presence is its set oneof.
inline void finishFlattenedColumns(std::span<const ReturnField* const> columnFields,
                                   std::span<const uint8_t*> columnPresent,
                                   SearchResponse::ColumnsType& columns,
                                   std::pmr::memory_resource& mr)
{
  using Pair = std::pair<std::string_view, luxir::api::Column>;
  auto* arr = const_cast<Pair*>(columns.data());
  size_t count = std::min(columns.size(), columnFields.size());
  for (size_t i = 0; i < count; i++) {
    const ReturnField& rf = *columnFields[i];
    if (rf.kind != ReturnField::Kind::PHYSICAL || !flattenedType(rf.fieldType)) continue;
    luxir::api::Column& col = arr[i].second;
    // Flattened fields are always multi-valued: their values load as ArrArrStr.
    auto* c = std::get_if<luxir::api::ArrArrStr>(&col.kind);
    if (c == nullptr) continue;
    std::span<const luxir::api::Val> vals;
    luxir::api::Val* out = build::allocArray(vals, c->v.size(), mr);
    for (size_t r = 0; r < c->v.size(); r++) {
      if (!c->v[r].v.empty()) out[r] = flattened::retrieved(c->v[r].v, mr);
    }
    col.kind.emplace<luxir::api::ColVal>().v = vals;
    columnPresent[i] = nullptr;
  }
}

// Settle one batch's placement after finishPendingCols.  columnFields[i] is
// the ReturnField behind response column i and columnPresent[i] its slot
// tracker (null when untracked, see forEachPresent); later columns (_score_)
// always stay.  ROWS moves every column to docs, _source_ included, so a
// document without a stored source has no _source_ key in its row.  Under
// ADAPTIVE and COLUMNS a requested _source_ is never dropped or moved: it stays
// a column and a missing one renders as null.  COLUMNS leaves out a
// discovered column with no present value; a named one is always present.
// ADAPTIVE leaves out every column with no present value and moves a column
// to docs when its missing slots cost more than per-document entries for its
// present values would ((n - p) * missingSlotBytes > p * (key + 4)).  The
// response column map is compacted in place and the moved columns land in
// moved (exact capacity) for scatterColumnsToRows.  rowCaps receives each
// row's map capacity: its moved values plus one for a row-placed _score_
// (scoreRows); it is left empty when no row map is needed.  fate is
// caller-owned scratch reused across batches.
inline void placeBatchColumns(luxir::api::DocFormat placement,
                              std::span<const ReturnField* const> columnFields,
                              std::span<const uint8_t* const> columnPresent,
                              SearchResponse::ColumnsType& columns,
                              SearchResponse::ColumnsType& moved,
                              size_t numDocs, bool scoreRows, std::vector<uint8_t>& fate,
                              std::vector<uint32_t>& rowCaps,
                              std::pmr::memory_resource& mr)
{
  enum : uint8_t { KEEP, DROP, MOVE };
  using Pair = std::pair<std::string_view, luxir::api::Column>;
  auto* arr = const_cast<Pair*>(columns.data());
  size_t count = std::min(columns.size(), columnFields.size());
  fate.assign(columns.size(), KEEP);
  size_t changed = 0, numMoved = 0;
  for (size_t i = 0; i < count; i++) {
    const ReturnField& rf = *columnFields[i];
    if (placement == luxir::api::DocFormat::ROWS) {
      fate[i] = MOVE;
    } else if (rf.kind == ReturnField::Kind::SOURCE) {
      // A requested _source_ stays a column under ADAPTIVE and COLUMNS, so a
      // missing one renders as null; only ROWS moves it into docs with the rest.
    } else if (placement == luxir::api::DocFormat::ADAPTIVE || rf.discovered) {
      size_t p = 0;
      forEachPresent(arr[i].second, columnPresent[i], [&p](size_t) { p++; });
      if (p == 0) {
        fate[i] = DROP;
      } else if (placement == luxir::api::DocFormat::ADAPTIVE
                 && (numDocs - p) * missingSlotBytes(arr[i].second) > p * (rf.outputKey.size() + 4)) {
        fate[i] = MOVE;
      }
    }
    if (fate[i] != KEEP) changed++;
    if (fate[i] == MOVE) numMoved++;
  }
  rowCaps.clear();
  if (numMoved > 0 || scoreRows) rowCaps.assign(numDocs, scoreRows ? 1 : 0);
  if (changed == 0) return;
  Pair* out = nullptr;
  if (numMoved > 0) {
    out = (Pair*)mr.allocate(sizeof(Pair) * numMoved, alignof(Pair));
    std::uninitialized_value_construct_n(out, numMoved);
  }
  size_t kept = 0, m = 0;
  for (size_t i = 0; i < columns.size(); i++) {
    if (fate[i] == MOVE) {
      forEachPresent(arr[i].second, columnPresent[i], [&rowCaps](size_t row) { rowCaps[row]++; });
      out[m++] = std::move(arr[i]);
    } else if (fate[i] == KEEP) {
      if (kept != i) arr[kept] = std::move(arr[i]);
      kept++;
    }
  }
  columns = SearchResponse::ColumnsType(std::span<const Pair>(arr, kept));
  moved = SearchResponse::ColumnsType(std::span<const Pair>(out, numMoved));
}

struct DocBatchScratch {
  // Placement scratch reused across batches. Column pointers refer to this
  // batch's ReturnFields and presence slots; the other vectors serve scatter.
  std::vector<const ReturnField*> columnFields;
  std::vector<const uint8_t*> columnPresent;
  std::vector<uint8_t> columnFate;
  std::vector<uint32_t> rowCaps;
};

// A scope's configuration. Emitters snapshot it because the request scope
// ends before a paused emitter resumes.
struct DocLoadFanout {
  oneapi::tbb::task_arena* arena = nullptr;
  std::optional<FanoutPolicy> policy;

  DocLoadFanout() = default;
  explicit DocLoadFanout(FanoutScope* scope)
      : arena(scope ? scope->getArena() : nullptr),
        policy(scope ? std::optional(scope->getPolicy()) : std::nullopt) {}
};

struct StoredDecoration {
  const HitDecoratorPlan& plan;
  std::span<api::Val> output;
  std::vector<StoredTarget> inputs;
};

void decorateStored(SearchRequest& req, const DocLoadFanout& fanout,
                    std::span<const segdoc> docs, SegmentRuns runs,
                    std::span<const StoredDecoration> decorations, std::pmr::memory_resource& mr);

struct DocBatchOptions {
  uint64_t flags;
  DocLoadFanout fanout;
  api::DocFormat placement;
  size_t colCap;
  int64_t start;
  bool scores;
  RequestMemResource* retained = nullptr;
};

// Load and place one view's document batch. Mapped selections use the same
// column and stored-resource loaders as ordinary ranked hits.
template <typename GetScore>
void loadDocuments(SearchResponse& response, IndexReader& reader,
                   std::span<const segdoc> segDocs, std::span<ReturnField> fields,
                   api::DocList& docListProto, std::pmr::memory_resource& memory,
                   DocBatchOptions options, GetScore&& getScore, DocBatchScratch& scratch) {
  auto& [columnFields, columnPresent, columnFate, rowCaps] = scratch;
  auto flags = options.flags;
  auto fanout = options.fanout;
  auto placement = options.placement;
  auto colCap = options.colCap;
  auto batchStart = options.start;
  auto* retained = options.retained;
  auto mappedMemory = [&]() -> RequestMemResource& {
    if (!retained) retained = arenaCreate<RequestMemResource>(response.arena, response.req.memoryTracker,
        "row-space retrieval", "returned fields", &memory, RequestMemResource::Lifetime::RESOURCE);
    return *retained;
  };
  auto& mr = memory;
  auto& req = response.req;
  int columnSize = (int)segDocs.size();
  bool returnScores = options.scores;
  constexpr bool nullableScores = std::is_same_v<std::invoke_result_t<GetScore&, int64_t>, std::optional<float>>;

  // indirect sort the documents so we can access them in order of both segment and docid
  std::vector<RowIndex> sortedIdx(segDocs.size());
  std::iota(sortedIdx.begin(), sortedIdx.end(), 0);
  std::ranges::sort(sortedIdx, [&segDocs](auto a, auto b) {
    return segDocs[a] < segDocs[b];
  });

  // calculate segment run lengths so they can be reused when retrieving each column.
  auto bySeg = sortedIdx
               | std::views::chunk_by([&segDocs](auto a, auto b) {
    return segDocs[a].segment() == segDocs[b].segment();
  })
               | std::views::transform([](const auto& run) { return (RowIndex)run.size(); });

  std::vector<std::span<RowIndex>> runs;
  RowIndex start = 0;
  for (RowIndex length : bySeg) {
    runs.push_back(std::span<RowIndex>(sortedIdx).subspan(start, length));
    start += length;
  }

  // Columns placeBatchColumns takes out of the response for the post-wait
  // scatter into docListProto.docs.  The loaders themselves are
  // placement-blind.
  SearchResponse::ColumnsType rowColumns;

  // Single-valued columns register here so the post-wait finish pass can
  // pick each column's exact missing_val and fill the missing slots.
  PendingCols pendingCols;

  // Stored-field retrieval is grouped by resource so that multiple stored
  // fields sharing one resource decompress each chunk only once. Cached runs
  // borrow the request list through the final resolve, including repair runs.
  struct StoredGroup {
    IndexReader* reader;
    std::span<const segdoc> docs;
    IndexReader::FieldSegments infos;
    std::vector<StoredReq> reqs;
  };
  boost::unordered_flat_map<std::pair<IndexReader*, std::string_view>, StoredGroup> storedByResource;
  // Groups served from their columns instead, and the rows of the group
  // being re-read from the chunk after the column loads (see below).
  std::vector<StoredGroup*> columnGroups;
  struct HiddenInputs {
    google::protobuf::Arena arena;
    ArenaResource upstream;
    RequestMemResource memory;

    explicit HiddenInputs(RequestMemTracker& tracker)
        : upstream(&arena),
          memory(tracker, "hidden stored fields", "decorator inputs", &upstream,
                 RequestMemResource::Lifetime::RESOURCE) {}
  };
  std::optional<HiddenInputs> hiddenInputs;
  std::vector<StoredDecoration> storedDecorations;
  std::vector<RowIndex> fittedIdx;
  std::vector<std::span<RowIndex>> fittedRuns;
  std::optional<RetrievalBatch> batch;
  RetrievalBatch* retrieval = reader.hasCachedBaseImages() ? &batch.emplace(req) : nullptr;
  FieldLoaders loaders;
  auto* pendingLoaders = fanout.policy ? &loaders : nullptr;
  // The batch's scores, filled for the first extra column with batch values.
  // Loaders capture a span over it, so it must outlive loadScope.
  std::vector<float> batchScores;

  std::optional<RequestMemResource> rowMemory;
  std::map<const AncestorRows*, std::pmr::vector<segdoc>> ancestorDocs;
  auto mappedDocs = [&](const AncestorRows& mapping) -> std::span<const segdoc> {
    auto found = ancestorDocs.find(&mapping);
    if (found == ancestorDocs.end()) {
      if (!rowMemory) rowMemory.emplace(req.memoryTracker, "ancestor returned rows", "returned fields");
      auto& docs = ancestorDocs.try_emplace(&mapping, &*rowMemory).first->second;
      docs.resize(segDocs.size());
      for (auto run : runs) mapping.map(segDocs, run, docs);
      return docs;
    }
    return found->second;
  };

  // Destroy the scope before loader captures. Its own cancellation domain
  // keeps request/sibling cancellation from leaving batch columns unfilled.
  std::optional<FanoutScope> loadScope;
  FanoutScope* tg = nullptr;
  if (fanout.policy) tg = &loadScope.emplace(fanout.arena, *fanout.policy, true);

  // Response column i comes from columnFields[i]: fields add the first
  // columns, _score_ the last.
  assert(docListProto.columns.empty());
  columnFields.clear();
  columnPresent.clear();
  for (const ReturnField& rf : fields) {
    auto& sourceReader = rf.rows ? rf.rows->reader : reader;
    auto sourceDocs = rf.rows ? mappedDocs(*rf.rows) : segDocs;
    size_t columnsBefore = docListProto.columns.size();
    size_t pendingBefore = pendingCols.size();
    auto outputColumn = [&]() -> luxir::api::Column& {
      return build::columnSlot(docListProto.columns, colCap, rf.outputKey, mr);
    };
    auto registerColumn = [&] {
      if (docListProto.columns.size() > columnsBefore) {
        // A field registers at most one PendingCol, for its own column.
        columnFields.push_back(&rf);
        columnPresent.push_back(pendingCols.size() > pendingBefore ? pendingCols.back().present.data() : nullptr);
      }
    };

    switch (rf.kind) {
      case ReturnField::Kind::DECORATOR: {
        auto& scopedMemory = mappedMemory();
        auto& column = outputColumn().kind.template emplace<api::ColVal>();
        auto* values = build::allocArray(column.v, columnSize, scopedMemory);
        auto out = std::span<api::Val>(values, columnSize);
        const auto& plan = *rf.source.decorator;
        if (plan.inputs.empty()) {
          addFieldLoader(pendingLoaders, runs, [&decorator = *plan.decorator, segDocs, out, &scopedMemory](auto rows) {
            decorator.decorate(segDocs, rows, [](size_t, uint32_t) { return std::span<const std::string_view>(); },
                               out, scopedMemory);
          });
        } else if (columnSize != 0) {
          storedDecorations.push_back({plan, out, {}});
        }
        registerColumn();
        continue;
      }
      case ReturnField::Kind::SCORE:
        returnScores = true;
        continue;
      case ReturnField::Kind::VERSION:
        loadVersionRuns(req, sourceReader, sourceDocs, runs, outputColumn(), pendingLoaders, pendingCols, mr);
        registerColumn();
        continue;
      case ReturnField::Kind::SOURCE:
        loadSource(req, sourceReader, sourceDocs, runs, outputColumn(), pendingLoaders, pendingCols, mr);
        registerColumn();
        continue;
      case ReturnField::Kind::EXTRA: {
        auto& scopedMemory = mappedMemory();
        auto& column = outputColumn().kind.template emplace<luxir::api::ColVal>();
        luxir::api::Val* values = build::allocArray(column.v, columnSize, scopedMemory);
        if (rf.source.extra->batchValue) {
          if (batchScores.empty()) {
            batchScores.resize((size_t)columnSize);
            for (int i = 0; i < columnSize; i++) {
              if constexpr (nullableScores) batchScores[(size_t)i] = getScore(batchStart + i).value_or(0.0f);
              else batchScores[(size_t)i] = getScore(batchStart + i);
            }
          }
          auto fn = rf.source.extra->batchValue;
          std::span<const float> scores(batchScores);
          auto out = std::span<api::Val>(values, (size_t)columnSize);
          if constexpr (nullableScores) {
            if (rf.source.extra->requiresMatch) {
              addFieldLoader(pendingLoaders, runs, [fn, segDocs, scores, out, batchStart, &getScore,
                  &scopedMemory, &response](std::span<RowIndex> rows) {
                std::vector<RowIndex> matched;
                for (auto row : rows) if (getScore(batchStart + row)) matched.push_back(row);
                if (!matched.empty()) fn(response, segDocs, matched, scores, out, scopedMemory);
              });
              registerColumn();
              continue;
            }
          }
          addFieldLoader(pendingLoaders, runs, [fn, segDocs, scores, out, &scopedMemory, &response](std::span<RowIndex> rows) {
            fn(response, segDocs, rows, scores, out, scopedMemory);
          });
        } else {
          for (int i = 0; i < columnSize; i++) rf.source.extra->value(batchStart + i, values[i], scopedMemory);
        }
        registerColumn();
        continue;
      }
      case ReturnField::Kind::MAPPED: {
        auto& scopedMemory = mappedMemory();
        auto& column = outputColumn().kind.template emplace<api::ColVal>();
        build::allocArray(column.v, columnSize, scopedMemory);
        addFieldLoader(pendingLoaders, runs, [&response, &rf, segDocs, &docListProto, flags, &scopedMemory](auto rows) {
          loadMappedFields(response, rf, segDocs, rows, docListProto, flags, scopedMemory);
        });
        registerColumn();
        continue;
      }
      case ReturnField::Kind::PHYSICAL:
        break;
    }
    std::string_view field = rf.physicalName;
    FieldType& fieldType = *rf.fieldType;

    // Group stored fields by resource. The group can use columns only
    // when every column preserves the source value; otherwise decompress
    // each chunk once for all outputs.
    auto recordStoredReq = [&] {
      auto& fieldCol = outputColumn();
      auto& group = storedByResource[{&sourceReader, fieldType.storedResource_}];
      group.reader = &sourceReader;
      group.docs = sourceDocs;
      group.infos = rf.storedInfos;
      StoredTarget target;
      target.present = allocStringColumn(fieldCol, columnSize, fieldType.multiValued(),
                                         target.starget, target.mtarget, pendingCols, mr);
      group.reqs.push_back({field, &fieldType, rf.infos, target, mr});
    };

    switch (FieldType::storage(fieldType.type())) {
      case FieldType::Storage::INT64: {
        if (fieldType.type() == FieldType::FLOAT) {
          loadNumCol<ColEmit<float>>(req, sourceReader, rf.infos, fieldType, sourceDocs, runs, outputColumn(), pendingLoaders, pendingCols, mr, retrieval);
        } else if (fieldType.type() == FieldType::DOUBLE) {
          loadNumCol<ColEmit<double>>(req, sourceReader, rf.infos, fieldType, sourceDocs, runs, outputColumn(), pendingLoaders, pendingCols, mr, retrieval);
        } else if (fieldType.type() == FieldType::INTERVAL) {
          loadRangeVals(req, sourceReader, rf.infos, (RangeFieldType&)fieldType, flags, sourceDocs, runs,
                        outputColumn(), pendingLoaders, mr, retrieval);
        } else if (fieldType.type() == FieldType::GEO_POINT) {
          loadGeoCol(req, sourceReader, rf.infos, fieldType, sourceDocs, runs, outputColumn(), pendingLoaders, mr,
                     retrieval);
        } else {
          withNatureOutput<int64_t>(fieldType.valueNature(), flags, mr, [field] { return field; }, [&](auto output) {
            using Emit = ColEmit<decltype(output(int64_t{}))>;
            if constexpr (std::is_same_v<decltype(output), NativeValueOutput>) {
              loadNumCol<Emit>(req, sourceReader, rf.infos, fieldType, sourceDocs, runs, outputColumn(),
                               pendingLoaders, pendingCols, mr, retrieval);
            } else {
              loadNumCol<Emit>(req, sourceReader, rf.infos, fieldType, sourceDocs, runs, outputColumn(),
                               pendingLoaders, pendingCols, mr, retrieval, output);
            }
          });
        }
        break;
      }
      case FieldType::Storage::TERMS: {
        if (fieldType.isStored()) {
          recordStoredReq();
        } else if (fieldType.hasColumn() && columnSize != 0) {
          loadStrCol(req, sourceReader, rf.infos, fieldType, sourceDocs, runs, outputColumn(), pendingLoaders, pendingCols, mr, flags, retrieval);
        } else if (!fieldType.hasColumn() && !fieldType.indexed() && fieldType.type() != FieldType::ID &&
                   sourceReader.path().empty() && columnSize != 0) {
          StoredTarget target;
          target.present = allocStringColumn(outputColumn(), columnSize, fieldType.multiValued(), target.starget,
                                             target.mtarget, pendingCols, mr);
          loadSourceOnlyValues(sourceReader, {field, &fieldType, rf.infos, target, mr}, sourceDocs, runs, pendingLoaders);
        }
        break;
      }
      case FieldType::Storage::TEXT: {
        if (fieldType.isStored()) {
          recordStoredReq();
        }
        break;
      }
      case FieldType::Storage::VECTOR: {
        if (columnSize != 0) {
          loadVectorCol(req, sourceReader, rf.infos, fieldType, sourceDocs, runs, outputColumn(), pendingLoaders, mr);
        }
        break;
      }
      default:
        break;
    }
    registerColumn();
  }

  // Returned targets already exist, regardless of selector order. Hidden
  // targets have no response column and disappear with this batch.
  for (auto& decoration : storedDecorations) {
    auto& inputs = decoration.inputs;
    inputs.reserve(decoration.plan.inputs.size());
    for (const auto& input : decoration.plan.inputs) {
      auto [entry, added] = storedByResource.try_emplace(std::pair{&reader, input.resource});
      auto& group = entry->second;
      if (added) {
        group.reader = &reader;
        group.docs = segDocs;
        group.infos = input.storedInfos;
      }
      auto found = std::ranges::find(group.reqs, input.name, &StoredReq::fieldName);
      if (found != group.reqs.end()) {
        inputs.push_back(found->target);
        continue;
      }
      if (!hiddenInputs) hiddenInputs.emplace(req.memoryTracker);
      auto& hiddenMemory = hiddenInputs->memory;
      StoredTarget target;
      if (input.type->multiValued()) {
        std::span<const api::ArrStr> slots;
        target.mtarget = {build::allocArray(slots, columnSize, hiddenMemory), (size_t)columnSize};
      } else {
        std::span<const uint8_t> presence;
        target.present = build::allocArray(presence, columnSize, hiddenMemory);
        std::span<const std::string_view> slots;
        target.starget = {build::allocArray(slots, columnSize, hiddenMemory), (size_t)columnSize};
      }
      group.reqs.push_back({input.name, input.type, input.infos, target, hiddenMemory});
      inputs.push_back(target);
    }
  }

  std::vector<const StoredGroup*> groupsWithSource;
  auto sourceBackedRun = [](const StoredGroup& group, std::span<RowIndex> rows) {
    auto segment = group.docs[rows.front()].segment();
    auto* info = group.infos.at(segment);
    return info && info->stored() && info->stored()->sourceBacked ? info : nullptr;
  };
  for (auto& [resourceName, group] : storedByResource) {
    auto& reqs = group.reqs;
    auto& sourceReader = *group.reader;
    auto sourceDocs = group.docs;
    // A single-valued STRING or ID column holds the source value except
    // where a normalizer rewrote it (every row) or the term was fitted to
    // the term space (rows recognizable by length, re-read from the chunk
    // after the loads). Multi-valued columns can differ from stored source,
    // and TEXT has no column, so such members send the group to the chunk.
    bool useColumns = std::ranges::all_of(reqs, [](const StoredReq& r) {
      if (r.fieldType->multiValued() || !r.fieldType->hasColumn()) return false;
      switch (r.fieldType->type()) {
        case FieldType::ID: return true;
        case FieldType::STRING: return !static_cast<StrFieldType*>(r.fieldType)->normalizer;
        default: return false;
      }
    });
    // A fitted column slot must never look like a physical stored copy to
    // source projection. Keep both passes on the stored-resource path here.
    if (sourceReader.hasSources() && std::ranges::any_of(runs, [&](auto rows) { return sourceBackedRun(group, rows); })) {
      useColumns = false;
      groupsWithSource.push_back(&group);
    }
    if (useColumns) {
      for (const auto& r : reqs) {
        loadStrColWithTargets(req, sourceReader, r.infos, *r.fieldType, r.target.starget, r.target.mtarget,
                              r.target.present, sourceDocs, runs, pendingLoaders, r.memory, flags, retrieval);
      }
      columnGroups.push_back(&group);
    } else {
      loadStoredFields(req, sourceReader, group.infos, reqs,
                       sourceDocs, runs, pendingLoaders, flags, retrieval);
    }
  }

  bool scoreRows = returnScores && placement == luxir::api::DocFormat::ROWS;
  if (returnScores && !scoreRows) {
    auto& scoresProto = build::columnSlot(docListProto.columns, colCap, "_score_", mr);
    auto& floatColProto = scoresProto.kind.template emplace<luxir::api::ColFloat>();
    float* scores = build::allocArray(floatColProto.v, columnSize, mr);
    std::vector<uint8_t> present((size_t)columnSize, 1);
    for (int i = 0; i < columnSize; i++) {
      if constexpr (nullableScores) {
        auto score = getScore(batchStart + i);
        present[(size_t)i] = score.has_value();
        scores[i] = score.value_or(0.0f);
      } else scores[i] = getScore(batchStart + i);
    }
    floatColProto.missing_val = pickMissingVal<ColEmit<float>>({scores, (size_t)columnSize}, present);
    if constexpr (nullableScores) {
      for (int i = 0; i < columnSize; i++) if (!present[(size_t)i]) scores[i] = floatColProto.missing_val;
    }
  }

  auto loadAndJoin = [&](SegmentRuns work, const char* signal) {
    try {
      loadFields(tg, loaders, work);
      if (tg) {
        Signal::emit(signal, &req, tg);
        tg->join();
      }
    } catch (const RequestInterrupted& stop) {
      req.control.taskFailed(stop);
      throw;
    } catch (...) {
      req.control.taskFailed(std::current_exception());
      throw;
    }
  };
  loadAndJoin(runs, "emitDocsColumnsWait");

  if (retrieval) retrieval->resolve();

  // Project values left out of the stored chunks only after both direct and
  // cached readers have filled the slots for physical copies.
  for (const auto* group : groupsWithSource) {
    std::vector<SourceBackedRun> backed;
    std::vector<SourceRows> sources(runs.size());
    for (auto rows : runs) {
      auto* info = sourceBackedRun(*group, rows);
      if (!info) continue;
      auto& segment = group->reader->segments()[group->docs[rows.front()].segment()];
      auto* source = segment.source();
      if (!source) continue;
      const auto& metadata = *segment.postingsReader().openStoredMetadata(*info);
      SourceBackedRun run{{}, group->docs};
      for (const auto& r : group->reqs) {
        int32_t fid = metadata.fieldId(r.fieldName);
        if (fid >= 0 && metadata.sourceBacked((size_t)fid)) run.reqs.push_back(&r);
      }
      if (run.reqs.empty()) continue;
      sources[backed.size()].source = source;
      sources[backed.size()].rows = rows;
      backed.push_back(std::move(run));
    }
    auto used = std::span(sources).first(backed.size());
    prefetchSourceRuns(used, [&](SourceRows& run, size_t start, size_t count) {
      backed[(size_t)(&run - sources.data())].window(run, start, count);
    });
    for (size_t i = 0; i < backed.size(); i++) {
      loadSourceBackedValues(backed[i], sources[i]);
      sources[i].cursor.reset();
    }
  }

  // A column value of PackedTerm::MIN_FITTED_LEN bytes or more may be a
  // term fitted to the term space rather than the source (or a genuine
  // value of that length); re-read those rows from the stored chunk.  The
  // subset keeps sortedIdx's segment order, so loadStoredFields serves it
  // as a small batch with its own segment runs.
  bool repaired = false;
  for (auto* group : columnGroups) {
    auto& reqs = group->reqs;
    auto& sourceReader = *group->reader;
    auto sourceDocs = group->docs;
    loaders.clear();
    fittedIdx.clear();
    fittedRuns.clear();
    for (RowIndex idx : sortedIdx) {
      bool fitted = std::ranges::any_of(reqs, [idx](const StoredReq& r) {
        return r.target.present[idx] && PackedTerm::mayBeFitted(r.target.starget[idx]);
      });
      if (fitted) fittedIdx.push_back(idx);
    }
    start = 0;
    while (start < fittedIdx.size()) {
      RowIndex end = start + 1;
      while (end < fittedIdx.size()
             && segDocs[fittedIdx[end]].segment() == segDocs[fittedIdx[start]].segment()) end++;
      fittedRuns.push_back(std::span<RowIndex>(fittedIdx).subspan(start, end - start));
      start = end;
    }
    if (fittedIdx.empty()) continue;
    repaired = true;
    loadStoredFields(req, sourceReader, group->infos, reqs, sourceDocs, fittedRuns, pendingLoaders, flags, retrieval);
    loadAndJoin(fittedRuns, "emitDocsStoredWait");
  }
  if (retrieval && repaired) retrieval->resolve();

  // All slots are loaded; pick each single-valued column's exact
  // missing_val and fill its missing slots.  (ROWS mode relies on the
  // exact sentinels for its presence checks.)
  batch.reset();
  if (!storedDecorations.empty()) decorateStored(req, fanout, segDocs, runs, storedDecorations, mappedMemory());
  finishPendingCols(pendingCols);
  finishFlattenedColumns(columnFields, columnPresent, docListProto.columns, mr);
  placeBatchColumns(placement, columnFields, columnPresent, docListProto.columns, rowColumns,
                    (size_t)columnSize, scoreRows, columnFate, rowCaps, mr);

  // Write row scores directly so genuine zeroes retain their values.
  if (!rowCaps.empty() && columnSize > 0) {
    auto* rows = scatterColumnsToRows(rowColumns, docListProto, (size_t)columnSize, rowCaps, mr);
    if (scoreRows) {
      for (int i = 0; i < columnSize; i++) {
        if constexpr (nullableScores) {
          if (auto score = getScore(batchStart + i)) {
            build::mapSlot<luxir::api::Val>(rows[i].fields, rowCaps[i], "_score_", mr)->kind = *score;
          }
        } else {
          build::mapSlot<luxir::api::Val>(rows[i].fields, rowCaps[i], "_score_", mr)->kind = getScore(batchStart + i);
        }
      }
    }
  }

}

// Streams a final ranked list of (segdoc, score) pairs back to the client as
// one or more SearchResponses.  Both TopDocsReq and FusionOp use this (via
// emitDocsResponse below) after their own ranking is complete.  The caller's
// `getDocList(response)` callback returns the DocList in `response` (a
// SearchResponse*) to populate.
//
// `getDoc(i)` and `getScore(i)` are invoked lazily, only for indices in the
// current batch - no upfront materialization of a parallel array, so callers
// can wire them directly to whatever layout they have (collector ScoreDoc /
// SortDoc spans, RRF result vectors, etc.).  `getScore` is only called when
// `getScores` is true.
//
// Emission is resumable: each non-final batch goes out via req.reply(), and a
// PAUSE status (connection over its buffer high-water mark) parks the emitter
// until the transport drains it (SearchRequest::resumeWhenDrained).  The
// emitter can therefore outlive the request body: it is allocated in the request
// arena, and everything its callbacks reference is pinned by req.rootCalc
// (calculator tree: collector output, getTarget chain) or owned by the
// callbacks themselves.  That pin covers STREAM emitters only; a
// FINAL_RESPONSE emitter (a facet bucket child) runs to completion inside
// produce() and its callbacks are never used again, so its calculator may be
// destroyed with the bucket.  The final batch is assembled into req.lastResponse
// but NOT sent here - the completion protocol on SearchRequest (streamEnded /
// bodyDone) decides who sends it.  All but the final response have more=true.
using DocBatchMetadata = std::function<void(luxir::api::DocList&, int64_t, int64_t,
                                           std::pmr::memory_resource&)>;

class DocEmitter {
public:
  virtual void produce() = 0;
  virtual ~DocEmitter() = default;
};

template <typename GetDocList, typename GetDoc, typename GetScore>
class DocEmitterImpl final : public DocEmitter {
public:
  SearchRequest& req;
  IndexReader& reader;
  uint64_t flags;
  GetDocList getDocList;
  GetDoc getDoc;
  GetScore getScore;
  int64_t numCollected;
  int64_t totalHits;
  DocBatchMetadata metadata;
  std::span<ReturnField> fields;  // resolved selectors
  int32_t maxBatchSize;
  int64_t offset;
  bool emitCount;
  bool foundGte;
  bool foundEstimated;
  bool getScores;
  // Resolved DocFormat: ROWS, COLUMNS or ADAPTIVE.  Every field loads as a
  // column; placeBatchColumns settles each batch's placement.  The synthetic
  // _score_ is written per row under ROWS and is a column otherwise.
  luxir::api::DocFormat placement;
  // Snapshot configuration, since the stack fan-out scope ends before resume.
  DocLoadFanout fanout;
  size_t colCap;  // response columns map capacity (fields + _score_)
  int64_t batchStart;  // absolute rank cursor, clamped to numCollected
  bool fieldMetadataResolved = false;
  DocBatchScratch scratch;

  DocEmitterImpl(SearchRequest& req, IndexReader& reader, uint64_t flags, GetDocList getDocList, GetDoc getDoc,
                 GetScore getScore, int64_t numCollected, int64_t totalHits,
                 std::span<ReturnField> fields, int32_t maxBatchSize,
                 int64_t offset, bool emitCount, bool foundGte, bool foundEstimated,
                 bool getScores, luxir::api::DocFormat placement, FanoutScope* fanout, size_t colCap,
                 DocBatchMetadata metadata)
      : req(req), reader(reader), flags(flags), getDocList(std::move(getDocList)), getDoc(std::move(getDoc)),
        getScore(std::move(getScore)), numCollected(numCollected), totalHits(totalHits),
        metadata(std::move(metadata)), fields(fields), maxBatchSize(maxBatchSize), offset(offset), emitCount(emitCount),
        foundGte(foundGte), foundEstimated(foundEstimated), getScores(getScores),
        placement(placement),
        fanout(fanout), colCap(colCap),
        batchStart(std::min(offset, numCollected)) {}

  void produce() override;

private:
  // A non-final response leaves a batch to produce after reply().
  SearchResponse* produceBatch();
};

template <typename GetDocList, typename GetDoc, typename GetScore>
void DocEmitterImpl<GetDocList, GetDoc, GetScore>::produce() {
  // Exceptions must not escape: a resumed emitter runs detached on a task-arena
  // thread with no catch frame, and even on the synchronous first call an
  // escaping exception would leave the stream registered and the final
  // response unsendable.  Record the error on the final response instead
  // (as the request body does) and end the stream normally.
  try {
    while (auto* response = produceBatch()) {
      auto status = req.reply(*response);
      if (status == SearchRequest::ReplyStatus::PAUSE) {
        streamPauseCount++;
        req.resumeWhenDrained([this] { produce(); });
        return;  // An inline resume may have ended the stream and deleted the request.
      }
      if (status == SearchRequest::ReplyStatus::CANCEL) {
        throw RequestInterrupted(RequestControl::StopReason::EXTERNAL_STOP);
      }
    }
  } catch (const RequestInterrupted& stop) {
    req.control.taskFailed(stop);
    req.setFailure(ErrorKind::INTERNAL);
  } catch (const std::exception& caught) {
    auto error = std::current_exception();
    req.control.taskFailed(error);
    req.setFailure(ErrorKind::INTERNAL, error, &caught);
  } catch (...) {
    auto error = std::current_exception();
    req.control.taskFailed(error);
    req.setFailure(ErrorKind::INTERNAL, error);
  }
  req.streamEnded();  // The final reply may delete the request.
}

template <typename GetDocList, typename GetDoc, typename GetScore>
SearchResponse* DocEmitterImpl<GetDocList, GetDoc, GetScore>::produceBatch() {
  ReadFrameBinding binding({&req.readScope, &req.control});
  req.control.check();
  // An empty page still produces exactly one final DocList.
  // A request that already failed (a sibling op threw while this stream
  // was paused) emits nothing more; the error goes out in the final response.
  {
    std::lock_guard<std::mutex> lock(req.mutex);
    if (req.lastResponse->proto.error.has_value()) return nullptr;
  }
  int64_t batchEnd = batchStart + std::min<int64_t>(maxBatchSize, numCollected - batchStart);
  int64_t batchSizeLocal = batchEnd - batchStart;

  bool lastResponse = batchEnd >= numCollected;
  auto& response = lastResponse ? *req.lastResponse : *SearchResponse::create(req, lastResponse);
  // A non-final batch has its own arena, released by reply()'s cleanup.  Until
  // reply() takes over, this guard owns it so a throwing field lookup/loader
  // (caught in produce()) does not leak the arena.
  struct BatchArenaGuard {
    google::protobuf::Arena* arena = nullptr;
    ~BatchArenaGuard() { if (arena) releaseArena(arena); }
  } batchArenaGuard;
  if (!lastResponse) batchArenaGuard.arena = &response.arena;
  auto& docListProto = getDocList(&response);
  auto& mr = response.mr;  // arena backing this response's column data
  // Absolute rank of this batch's first row. An empty page (offset past the
  // collected list) echoes the requested offset instead.
  docListProto.offset = std::max(offset, batchStart);
  if (!lastResponse) {
    docListProto.more = true;
    response.proto.more = true;  // also set at the response level for easier client handling.
  }

  if (emitCount) {
    docListProto.found = totalHits;
    docListProto.found_gte = foundGte;
    docListProto.found_estimated = foundEstimated;
  }

  // Materialize just this batch's docs from getDoc.  Field loaders need a
  // contiguous span; the per-batch alloc is what the original code did too.
  std::vector<segdoc> batchSegDocs;
  batchSegDocs.reserve(batchSizeLocal);
  for (int64_t i = batchStart; i < batchEnd; i++) {
    batchSegDocs.push_back(getDoc(i));
  }
  std::span<const segdoc> segDocs(batchSegDocs);
  int columnSize = (int)segDocs.size();
  docListProto.row_count = columnSize;
  if (columnSize > 0 && !fieldMetadataResolved) {
    resolveReturnFieldMetadata(reader, fields);
    fieldMetadataResolved = true;
  }
  if (metadata) metadata(docListProto, batchStart, batchEnd, mr);

  // Without a row there is nothing that a field could add to. Columns are there even then.
  if (columnSize > 0 || placement != luxir::api::DocFormat::ROWS) {
    loadDocuments(response, reader, segDocs, fields, docListProto, mr,
                  {flags, fanout, placement, colCap, batchStart, getScores}, getScore, scratch);
  }

  req.control.check();
  batchStart = batchEnd;
  if (lastResponse) return nullptr;
  batchArenaGuard.arena = nullptr;  // reply() owns the arena release from here.
  return &response;
}

// Resolve the request's returned-field selectors.  An empty list projects the
// default set: every logical root in the reader's retrievable catalog, "id"
// first, the rest in name order.  A selector containing '*' is a pattern: it
// expands in place to the catalog names it matches (name order).  A pattern
// containing "__" expands over derived representations (variants with a
// column, by physical name); any other pattern expands over logical roots.
// So patterns never surface vectors, geo, or engine '_' names, "__self" (a
// selector alias, not a representation), or variants unless asked for, and a
// pattern matching nothing contributes nothing, never an error.  Explicit
// names may name anything, including _version_ and vectors; an unknown name
// throws here, before any batch is assembled.  Explicit wins on collision: a
// name also given explicitly anywhere in the list is skipped by every
// pattern, a name matched by several patterns is kept once, at its first
// match, and a repeated explicit name collapses to its first occurrence (a
// repeat would re-emplace the same output Column and orphan the earlier
// stored-field target).  Entries from patterns or an empty list are marked
// discovered. Extra columns are always returned; explicit selectors naming one
// select the extra even if a physical field has the same name. Discovered fields
// must not collide with extras, and synthetic output names are reserved.
// The plan is allocated from the protobuf request arena: emission
// starts on task-group threads and concurrent ops must not race (protobuf
// Arena allocation is thread-safe; the request MemPool is not).  The names
// are reader-catalog or request-proto views; generated read names are copied
// into the request arena. The reader and schema are pinned for the request.
inline void appendReturnFields(SearchRequest& req, IndexReader& reader,
                               std::span<const std::string_view> fields,
                               std::vector<ReturnField>& picked,
                               std::span<const ExtraColumn> extraColumns = {}, bool discover = true,
                               std::span<const HitDecoratorPlan> decorators = {}) {
  boost::unordered_flat_set<std::string_view, PackedTermHash, PackedTermEqual> extraNames;
  auto addExtraName = [&](std::string_view name) {
    if (!extraNames.insert(name).second) {
      // A plugin's columns collide: a server-side bug, not the client's.
      throw ApiError(ErrorKind::INTERNAL, "internal",
                     "Duplicate extra column '" + std::string(name) + "'; extra column names must be unique");
    }
  };
  for (const auto& extra : extraColumns) addExtraName(extra.name);
  for (const auto& decorator : decorators) {
    auto name = decorator.decorator->columnName();
    if (matchKeyNamed(name) || name == "_pinned_")
      throw RequestError("Decorator column '" + std::string(name) + "' conflicts with a reserved output name");
    addExtraName(name);
  }
  // The emitter synthesizes scores; retrieval also exposes virtual versions.
  for (std::string_view reserved : {"_score_", "_version_", "_source_", "_source"}) {
    if (extraNames.contains(reserved)) {
      throw RequestError("Extra column '" + std::string(reserved)
                         + "' conflicts with a reserved output name; choose a different extra column name");
    }
  }
  auto isPattern = [](std::string_view f) { return f.find('*') != std::string_view::npos; };
  ArenaResource mr(&req.arena);
  FieldResolver resolver(*req.schema, req.resolvedFields, reader.path(), &reader);
  auto relative = [&](std::string_view name) {
    return reader.path().empty() ? name : name.substr(reader.path().size() + 1);
  };
  auto pushDiscovered = [&](const IndexReader::RetrievableField& field) {
    if (dynamic_cast<ValueEndsFieldType*>(field.type)) reader.field(field.name);
    auto output = relative(field.name);
    if (extraNames.contains(output)) {
      throw RequestError("Extra column '" + std::string(field.name)
                         + "' conflicts with a returned field; use an explicit field list to omit the physical field"
                           " or select the extra by name");
    }
    picked.push_back({output, field.name, field.type, ReturnField::Kind::PHYSICAL, true});
  };
  auto pushMapped = [&](std::string_view f) {
    if (!appendMappedSelector(req, reader, f, picked, discover)) return false;
    for (const auto& field : picked) {
      if (extraNames.contains(field.outputKey)) {
        throw RequestError("Extra column '" + std::string(field.outputKey) + "' conflicts with a returned field");
      }
    }
    return true;
  };
  auto pushExplicit = [&](std::string_view f) {
    if (extraNames.contains(f)) return;  // extras are appended after the physical fields
    for (auto& rf : picked) {
      if (rf.outputKey == f) {
        if (rf.kind == ReturnField::Kind::MAPPED) {
          rf.discovered = false;
          pushMapped(f);
        }
        return;  // explicit lists are small; linear scan
      }
    }
    if (f == "_score_") {
      picked.push_back({f, {}, nullptr, ReturnField::Kind::SCORE, false});
      return;
    }
    // The emitter returns _sort_ as an extra column (sortValuesColumn); a
    // resolution without one, such as a parse-time check, skips it.
    if (f == "_sort_" || f == "_pinned_") return;
    // The match keys as well (MatchKeys), where a list has them.
    if (matchKeyNamed(f)) {
      if (discover) throw RequestError("Field '" + std::string(f) + "' is not available here. Use it in the sort or fields of a list.");
      return;
    }
    if (Postings::isSourceField(f)) {
      if (std::ranges::any_of(picked, [](const ReturnField& field) { return field.kind == ReturnField::Kind::SOURCE; })) return;
      // Segments written while the store was on keep serving it after it is turned off.
      bool stored = req.schema->source.enabled || reader.hasSources();
      if (!stored) {
        throw RequestError("_source_ is not stored: declare the _source_ stored resource in the collection's schema",
                           "invalid_field");
      }
      picked.push_back({f, {}, nullptr, ReturnField::Kind::SOURCE, false});
      return;
    }
    if (f.starts_with('/') || f.starts_with("..")) { pushMapped(f); return; }
    try {
      auto source = resolver.resolve(f, OpClass::RETRIEVE);
      if (source.fieldType->type() == FieldType::NESTED
          || (source.path != resolver.path() && source.physicalName != "_version_")) {
        pushMapped(f);
        return;
      }
      auto type = source.fieldType->type();
      // A plugin-typed field returns what its type projects from its outputs.
      if (type == FieldType::NONE && source.owner && source.owner->plugin && source.role == FieldRole::PRIMARY
          && !source.owner->plugin->builtinPrimary) {
        const auto& plugin = *source.owner->plugin;
        if (!plugin.registered || plugin.registered->type->projects.empty()) {
          throw RequestError("Field '" + std::string(f) + "' has no retrievable value" +
                             (plugin.registered ? "; retrieve one of its outputs, <field>__<label>"
                                                : "; its field type is unavailable: " + plugin.unavailable),
                             "invalid_field");
        }
        auto* column = luxir::arenaCreate<ExtraColumn>(req.arena, pluginProjectionColumn(f, source, reader));
        ReturnField rf{f, {}, nullptr, ReturnField::Kind::EXTRA, false};
        rf.source.extra = column;
        picked.push_back(rf);
        return;
      }
      if ((type == FieldType::TEXT || type == FieldType::SPARSE_VECTOR)
          && !source.fieldType->isStored()) {
        auto* primary = source.owner ? source.owner->primary.get() : source.fieldType;
        std::string message = "Field '" + std::string(f) + "' has no retrievable value";
        bool storedSource = primary->isStored() && (primary->type() == FieldType::TEXT ||
            primary->type() == FieldType::STRING || primary->type() == FieldType::ID);
        if (storedSource || primary->hasColumn()) {
          message += "; retrieve logical root '" + source.logicalName + "' instead";
        } else if (primary->type() == FieldType::TEXT) {
          message += "; logical root '" + source.logicalName + "' must enable stored for source text";
        }
        throw RequestError(message, "invalid_field");
      }
      auto kind = source.physicalName == "_version_" ? ReturnField::Kind::VERSION : ReturnField::Kind::PHYSICAL;
      picked.push_back({f, build::arenaStr(mr, source.physicalName), source.fieldType, kind, false});
    } catch (const RequestError&) {
      // A real leaf error is reported in its destination view, just as when
      // the same selector is made directly in that view.
      auto dot = f.find('.');
      if (dot != std::string_view::npos) {
        auto first = f.substr(0, dot);
        auto qualified = reader.path().empty() ? std::string(first) : Schema::qualify(reader.path(), first);
        if (req.schema->isNestedPath(qualified) && pushMapped(f)) return;
      }
      throw;
    }
  };
  if (fields.empty() && discover) {
    auto catalog = reader.retrievableFields();
    picked.reserve(catalog.size());
    for (const auto& field : catalog) {
      if (!field.derived) pushDiscovered(field);
    }
    auto idIt = std::ranges::find(picked, std::string_view("id"), &ReturnField::outputKey);
    if (idIt != picked.end()) std::rotate(picked.begin(), idIt, idIt + 1);
  } else if (std::ranges::none_of(fields, isPattern)) {
    picked.reserve(fields.size());
    for (std::string_view f : fields) pushExplicit(f);
  } else {
    boost::unordered_flat_set<std::string_view, PackedTermHash, PackedTermEqual> taken;
    for (std::string_view f : fields) {
      if (!isPattern(f)) taken.insert(f);
    }
    for (std::string_view f : fields) {
      if (!isPattern(f)) {
        pushExplicit(f);
        continue;
      }
      if (f.starts_with('/') || f.starts_with("..")) { pushMapped(f); continue; }
      auto dot = f.find('.');
      if (dot != std::string_view::npos) {
        auto first = f.substr(0, dot);
        auto qualified = reader.path().empty() ? std::string(first) : Schema::qualify(reader.path(), first);
        if (req.schema->isNestedPath(qualified)) { pushMapped(f); continue; }
      }
      resolver.requireLocalPattern(f);
      if (!discover && !f.contains("__")) continue;
      forEachFieldPattern(reader.retrievableFields(), f, [&](const auto& field) { return relative(field.name); },
          [](const auto& field) { return field.derived; }, [&](const auto& field) {
            if (discover) {
              if (taken.insert(relative(field.name)).second) pushDiscovered(field);
            } else if (dynamic_cast<ValueEndsFieldType*>(field.type)) {
              reader.field(field.name);
            }
          });
    }
  }
  if (!extraColumns.empty()) {
    // A paused emitter can outlive the caller's frame, so callbacks live in
    // the request arena. Copy them only after the whole projection is valid.
    auto* extras = luxir::arenaCreate<std::vector<ExtraColumn>>(
        req.arena, extraColumns.begin(), extraColumns.end());
    for (const auto& extra : *extras) {
      ReturnField rf{extra.name, {}, nullptr, ReturnField::Kind::EXTRA, false};
      rf.source.extra = &extra;
      picked.push_back(rf);
    }
  }
  for (const auto& decorator : decorators) {
    ReturnField rf{decorator.decorator->columnName(), {}, nullptr, ReturnField::Kind::DECORATOR, false};
    rf.source.decorator = &decorator;
    picked.push_back(rf);
  }
}

inline std::span<ReturnField> resolveReturnFields(SearchRequest& req, IndexReader& reader,
                                                std::span<const std::string_view> fields,
                                                std::span<const ExtraColumn> extraColumns = {}, bool discover = true,
                                                std::span<const HitDecoratorPlan> decorators = {}) {
  std::vector<ReturnField> picked;
  appendReturnFields(req, reader, fields, picked, extraColumns, discover, decorators);
  if (picked.empty()) return {};
  auto* out = (ReturnField*)req.arena.AllocateAligned(sizeof(ReturnField) * picked.size(),
                                                      alignof(ReturnField));
  std::uninitialized_copy(picked.begin(), picked.end(), out);
  return {out, picked.size()};
}

// Entry point shared by TopDocsReq and FusionOp: creates a request-arena-owned
// emitter and produces batches until done or paused.  See DocEmitter above for
// the resumable-emission contract. Decorator plans must live for the entire request.
template <typename GetDocList, typename GetDoc, typename GetScore>
void emitDocsResponse(SearchRequest& req, IndexReader& reader, uint64_t flags,
                      GetDocList&& getDocList,
                      int64_t numCollected,
                      GetDoc&& getDoc,
                      GetScore&& getScore,
                      int64_t totalHits,
                      std::span<const std::string_view> fields,
                      int32_t batchSize,
                      int64_t offset,
                      bool emitCount,
                      bool getScores,
                      luxir::api::DocFormat docFormat,
                      DocEmission emission,
                      DocBatchMetadata metadata = {},
                      bool foundGte = false,
                      bool foundEstimated = false,
                      std::span<const ExtraColumn> extraColumns = {},
                      std::span<const HitDecoratorPlan> decorators = {},
                      const SortPlan* sort = nullptr)
{
  int32_t maxBatchSize = batchSize;
  if (emission == DocEmission::FINAL_RESPONSE) {
    int64_t numEmitted = numCollected - std::min(offset, numCollected);
    if (numEmitted > std::numeric_limits<int32_t>::max()) {
      throw std::length_error("too many documents for one response batch");
    }
    maxBatchSize = (int32_t)std::max<int64_t>(numEmitted, 1);
  } else if (maxBatchSize <= 0) {
    maxBatchSize = 100;  // what should the default be?
  } else if (maxBatchSize > 256) {
    maxBatchSize = 256;
  }

  // Resolve selectors: empty projects the default set, '*' entries expand
  // against the reader's catalog (see resolveReturnFields).  Every field
  // loads as a column and placeBatchColumns settles each batch: ROWS puts
  // every field in docs, COLUMNS leaves out all-missing discovered columns,
  // ADAPTIVE picks per field by encoded size.  _score_ (asked for by
  // get_scores) is a column except under ROWS. _sort_, when named, holds the
  // values under `sort` (the score for a list ranked by score).
  std::vector<ExtraColumn> extrasWithSort;
  if (sortValuesRequested(fields)) {
    extrasWithSort.assign(extraColumns.begin(), extraColumns.end());
    extrasWithSort.push_back(sortValuesColumn(sort, reader, flags));
    extraColumns = extrasWithSort;
  }
  auto rfields = resolveReturnFields(req, reader, fields, extraColumns, numCollected > offset, decorators);

  // DEFAULT resolves to the transport's preference (HTTP -> ROWS, gRPC ->
  // COLUMNS); an out-of-range wire value falls back to the default too.
  luxir::api::DocFormat placement = docFormat;
  if (placement != luxir::api::DocFormat::ROWS && placement != luxir::api::DocFormat::COLUMNS
      && placement != luxir::api::DocFormat::ADAPTIVE) {
    placement = req.docFormatDefault == luxir::api::DocFormat::ROWS
        ? luxir::api::DocFormat::ROWS : luxir::api::DocFormat::COLUMNS;
  }

  // Response columns map capacity (columnSlot allocates the whole backing
  // array on first insertion, so the cap is paid per batch): every field
  // plus the synthetic _score_.
  size_t colCap = 1;
  for (const auto& rf : rfields) {
    if (rf.kind != ReturnField::Kind::SCORE) colCap++;
  }

  using Impl = DocEmitterImpl<std::decay_t<GetDocList>, std::decay_t<GetDoc>,
                              std::decay_t<GetScore>>;
  auto* emitter = luxir::arenaCreate<Impl>(req.arena, req, reader, flags,
      std::forward<GetDocList>(getDocList), std::forward<GetDoc>(getDoc),
      std::forward<GetScore>(getScore), numCollected, totalHits, rfields,
      maxBatchSize, offset, emitCount, foundGte, foundEstimated, getScores, placement,
      req.tg, colCap, std::move(metadata));
  req.streamStarted();
  emitter->produce();
}

} // namespace luxir
