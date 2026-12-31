// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <latch>
#include <map>
#include <ranges>
#include <string>
#include <thread>
#include <tuple>
#include "LuxirTest.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/NormsWriter.h"
#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/query/Query.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/util/Overloaded.h"

namespace luxir::test {

inline void writeUnversionedRuns(PostingsWriter& writer) {
  PostingsWriter::VersionRunsWriter versions(writer);
  if (writer.getMaxDoc(SpaceOrdinal::ROOT) > 0) versions.add(0, 0);
  versions.finish();
}


inline PostingsWriter::IndexFieldInfo& addTextField(PostingsWriter& writer, std::string_view name) {
  auto& field = writer.addField(SpaceOrdinal::ROOT, name);
  field.header.type = FieldType::TEXT;
  field.header.flags = FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::OMIT_NORMS;
  return field;
}

template <class Docs>
void writeFieldPresence(PostingsWriter& writer, PostingsWriter::IndexFieldInfo& field, const Docs& docs) {
  field.setPresence(PresenceWriter::write(writer.pool, writer, field.space, (int32_t)docs.size(),
      [&](auto&& accept) { for (int32_t doc : docs) accept(doc); }));
}

inline void writeFieldPresence(PostingsWriter& writer, PostingsWriter::IndexFieldInfo& field,
                               std::initializer_list<int32_t> docs) {
  writeFieldPresence(writer, field, std::span(docs.begin(), docs.size()));
}


// Low-level postings fixtures can supply the same norm bytes to the
// impact writer and the field record. An empty span uses constant zero norms.
template <class Docs>
void writeTextFieldPresence(PostingsWriter& writer, PostingsWriter::IndexFieldInfo& field,
                            const Docs& docs, std::span<const uint8_t> flatNorms = {}) {
  if (!FieldType::hasNorms(field.header.type, field.header.flags)) {
    writeFieldPresence(writer, field, docs);
    return;
  }
  Stream values;
  DocStream rows(writer.pool);
  for (int32_t doc : docs) {
    rows.addDoc(writer.pool, doc);
    values.writeByte(writer.pool, flatNorms.empty() ? 0 : flatNorms[(size_t)doc]);
  }
  auto prepared = NormsWriter::prepare(writer.pool, writer, field.space, values, rows, (int32_t)docs.size());
  field.setPresence(prepared.presence);
  if (auto part = NormsWriter::writeValues(writer.pool, writer, prepared, rows)) field.setNorms(*part);
}

template <class... Values>
class SearchOverridesGuard {
  std::tuple<Values*...> targets;
  std::tuple<Values...> saved;

  template <size_t... Index>
  void restore(std::index_sequence<Index...>) {
    ((*std::get<Index>(targets) = std::get<Index>(saved)), ...);
  }

public:
  explicit SearchOverridesGuard(Values&... values)
      : targets(&values...), saved(values...) {}
  SearchOverridesGuard(const SearchOverridesGuard&) = delete;
  SearchOverridesGuard& operator=(const SearchOverridesGuard&) = delete;
  ~SearchOverridesGuard() {
    restore(std::index_sequence_for<Values...>{});
  }
};

template <class... Values>
SearchOverridesGuard(Values&...) -> SearchOverridesGuard<Values...>;

// Opens the IVF build policy for tiny test corpora (training floor
// minTraining, no scan-cost threshold). Restores on destruction.
class IvfTestGuard {
  SearchOverridesGuard<int64_t, int64_t, int64_t> saved{
    VectorIndexBuilder::ivfPqMinTrainingVectors, VectorIndexBuilder::ivfRaBitQMinTrainingVectors,
    VectorIndexBuilder::ivfBuildThresholdScanCost};

public:
  explicit IvfTestGuard(int64_t minTraining = 2) {
    VectorIndexBuilder::ivfPqMinTrainingVectors = minTraining;
    VectorIndexBuilder::ivfRaBitQMinTrainingVectors = minTraining;
    VectorIndexBuilder::ivfBuildThresholdScanCost = 0;
  }
};

inline Query::ScorerPlan* resolveScorerPlanForTests(
    MemPool& pool, Query::ScorerSupplier& supplier, int64_t candidates,
    Query::ExecutionUse horizon = Query::ExecutionUse::PULL) {
  Query::Demand demand = Query::Demand::fromLeadCost(candidates, horizon);
  return supplier.resolve(pool, supplier.makePlanContext(demand));
}

inline Query::Scorer* buildScorerForTests(
    MemPool& pool, Query::ScorerSupplier& supplier, int64_t candidates,
    Query::ExecutionUse horizon = Query::ExecutionUse::PULL) {
  return resolveScorerPlanForTests(
      pool, supplier, candidates, horizon)->build(pool);
}

inline int64_t countForTests(Query::Weight* weight, IndexReader::Segment& segment) {
  auto guard = MemPool::threadLocalPoolGuard();
  return QueryPrep::supplierCount(weight->scorerSupplier(guard.pool(), segment)).value_or(-1);
}

inline void publishWholeMembershipForTests(IndexReader& reader, Query& query) {
  auto* cache = reader.filterCache();
  ASSERT_NE(nullptr, cache);
  MemPool pool;
  for (uint32_t sighting = 0; sighting < cache->configuration().admissionThreshold; sighting++) {
    Query::Context context(pool, reader, {}, nullptr,
        FilterKeyContext{.schemaGen = reader.schema()->gen_, .timeZone = {}});
    auto* use = context.getFilterUse(query, FilterCache::AdmissionLane::WHOLE);
    ASSERT_NE(nullptr, use);
    if (!use->wasAdmitted()) continue;
    auto* weight = query.createWeight(context, 0);
    for (auto& segment : reader.segments()) {
      if (use->look((size_t)segment.ord)) continue;
      auto probe = use->probe((size_t)segment.ord,
          FilterCache::Work::nanoseconds(1'000'000'000).forWholeQuery());
      ASSERT_EQ(FilterCache::Probe::Kind::BUILD, probe.kind());
      auto started = std::chrono::steady_clock::now();
      auto raw = QueryPrep::materializeRawFilter(*weight, nullptr, segment);
      use->publishRaw((size_t)segment.ord, probe, std::move(raw),
          QueryPrep::elapsedBuildNanos(started));
    }
    return;
  }
}

inline QueryPrep::WholeMembershipResult resolveWholeMembershipForTests(
    const QueryPrep::WholeMembershipPlan& plan, IndexReader& reader,
    IndexReader::Segment& segment, DocSet* domain,
    Query::Weight::PreparedWeight* prepared = nullptr,
    int32_t localDensityInverse = 0, int32_t localMaxCandidatesPerMatch = 8) {
  auto guard = MemPool::threadLocalPoolGuard();
  return plan.resolve(reader, segment, domain, prepared, [&](Query::Weight& resolver) {
    return resolver.scorerSupplier(guard.pool(), segment);
  }, localDensityInverse, localMaxCandidatesPerMatch);
}

inline std::span<const uint8_t> singlePhaseScorersForTests(
    MemPool& pool, size_t count) {
  auto protocols = pool.make_span<uint8_t>(count);
  std::fill(protocols.begin(), protocols.end(), 0);
  return protocols;
}

// Idea: think of making a reference-version (i.e. std::string_view, std::span) of this class for use in main code.

using FieldVal = std::variant<bool, int64_t, float, double, std::string,
                              std::vector<bool>, std::vector<int64_t>, std::vector<float>, std::vector<double>, std::vector<std::string>,
                              std::vector<std::vector<float>>,  // multi-valued vectors (one float-array per slot)
                              std::vector<std::vector<double>>  // multi-valued geo points (one [lon, lat] per point)
>;

struct NameVal {
  std::string name;
  FieldVal val;
};

using Doc = std::vector<NameVal>;

// Linear lookup for a field by name. Returns nullptr if not present.
// Docs are tiny (a handful of fields), so a scan beats hashing.
inline const FieldVal* find(const Doc& doc, std::string_view name) {
  for (const auto& nv : doc) {
    if (nv.name == name) return &nv.val;
  }
  return nullptr;
}

template <typename... Args>
constexpr auto arr(Args&&... args) {
  return std::to_array({std::forward<Args>(args)...});
}

// Make an array of int64_t from a list of any integral values.
// This can be necessary since there are no integer literals in C++ that are guaranteed to be int64_t.
template <typename... Args>
constexpr auto arr_i(Args... args) -> std::array<int64_t, sizeof...(Args)> {
  return { { static_cast<int64_t>(args)... } };
}

template<typename... Args>
auto vec(Args&&... args) {
  return std::vector{std::forward<Args>(args)...};
}

// Make a vec_i (vector of int64_t) from a list of any integral values.
// This can be necessary since there are no integer literals in C++ that are guaranteed to be int64_t.
template<typename... Args>
auto vec_i(Args&&... args) {
  return std::vector<int64_t>{static_cast<int64_t>(args)...};
}

// make a vector of string (as opposed to string_view or const char*)
template<typename... Args>
auto vecs(Args&&... args) {
  return std::vector<std::string>{std::forward<Args>(args)...};
}

// make a vector of string_view (as opposed to string or const char*)
template<typename... Args>
auto vecsv(Args&&... args) {
    return std::vector<std::string_view>{std::forward<Args>(args)...};
}

inline void appendFlat(Doc&) {}

template<typename N, typename V, typename... Rest>
void appendFlat(Doc& doc, N&& name, V&& val, Rest&&... rest) {
  doc.push_back(NameVal{std::forward<N>(name), std::forward<V>(val)});
  appendFlat(doc, std::forward<Rest>(rest)...);
}

// allow construction of a Doc with just alternating names and values. Example:
// auto doc1 = flatdoc("name1", 1, "name2", 2.0, "name3", "hi");
template<typename... Args>
Doc flatdoc(Args&&... args) {
  static_assert(sizeof...(Args) > 0 && sizeof...(Args) % 2 == 0, "flatdoc takes name, value pairs");
  Doc doc;
  doc.reserve(sizeof...(Args) / 2);
  appendFlat(doc, std::forward<Args>(args)...);
  return doc;
}


using luxir::overloaded;  // the shared std::visit visitor (luxir/util/Overloaded.h)

// Utility function to compare Doc objects for testing
inline bool docEquals(const Doc& doc1, const Doc& doc2) {
  if (doc1.size() != doc2.size()) {
    return false;
  }

  // Fast path assuming the docs have the same order of fields.
  // If they do, we can compare them directly without creating maps.
  // If they don't then create maps for comparison to avoid O(n^2) complexity.
  size_t i = 0;
  for (; i < doc1.size(); ++i) {
    if (doc1[i].name != doc2[i].name) {
      break;
    }
    if (doc1[i].val != doc2[i].val) {
      return false; // values don't match.
    }
  }
  if (i == doc1.size()) {
    return true; // All fields matched in order
  }
  
  // Create a map for easier comparison (field name -> value)
  boost::unordered_flat_map<std::string_view, const FieldVal*> map1, map2;
  for (auto& nv : doc1) {
    map1[nv.name] = &nv.val;
  }

  // iterate over the second doc, looking up in the first map
  for (const auto& [name,val] : doc2) {
    auto it = map1.find(name);
    if (it == map1.end()) {
      return false;
    }
    if (*(it->second) != val) {
      return false;
    }
  }
  return true;
}

// Function to find a Doc in a vector that matches the given doc
inline bool containsDoc(const std::vector<Doc>& docs, const Doc& target) {
  for (const auto& doc : docs) {
    if (docEquals(doc, target)) {
      return true;
    }
  }
  return false;
}

// Function to print a Doc for debugging
inline std::string docToString(const Doc& doc) {
  std::string result = "{";
  bool first = true;
  for (const auto& nv : doc) {
    if (!first) result += ", ";
    first = false;
    
    result += nv.name + ": ";
    std::visit(overloaded{
      [&](bool v) { result += (v ? "true" : "false"); },
      [&](int64_t v) { result += std::to_string(v); },
      [&](float v) { result += std::to_string(v); },
      [&](double v) { result += std::to_string(v); },
      [&](const std::string& v) { result += "\"" + v + "\""; },
      [&](const std::vector<bool>& v) { 
        result += "[";
        for (size_t i = 0; i < v.size(); ++i) {
          if (i > 0) result += ",";
          result += (v[i] ? "true" : "false");
        }
        result += "]";
      },
      [&](const std::vector<int64_t>& v) { 
        result += "[";
        for (size_t i = 0; i < v.size(); ++i) {
          if (i > 0) result += ",";
          result += std::to_string(v[i]);
        }
        result += "]";
      },
      [&](const std::vector<float>& v) { 
        result += "[";
        for (size_t i = 0; i < v.size(); ++i) {
          if (i > 0) result += ",";
          result += std::to_string(v[i]);
        }
        result += "]";
      },
      [&](const std::vector<double>& v) { 
        result += "[";
        for (size_t i = 0; i < v.size(); ++i) {
          if (i > 0) result += ",";
          result += std::to_string(v[i]);
        }
        result += "]";
      },
      [&](const std::vector<std::string>& v) {
        result += "[";
        for (size_t i = 0; i < v.size(); ++i) {
          if (i > 0) result += ",";
          result += "\"" + v[i] + "\"";
        }
        result += "]";
      },
      [&]<class T>(const std::vector<std::vector<T>>& v) {
        result += "[";
        for (size_t i = 0; i < v.size(); ++i) {
          if (i > 0) result += ",";
          result += "[";
          for (size_t j = 0; j < v[i].size(); ++j) {
            if (j > 0) result += ",";
            result += std::to_string(v[i][j]);
          }
          result += "]";
        }
        result += "]";
      }
    }, nv.val);
  }
  result += "}";
  return result;
}

// Print a list of Docs (one per line) for debugging / assertion messages.
inline std::string docsToString(const std::vector<Doc>& docs) {
  std::string result;
  for (const auto& d : docs) {
    result += "  " + docToString(d) + "\n";
  }
  return result;
}

// Polls until `done` holds, for what comes about behind a reply. A missed event fails the test
// instead of hanging it.
template <class Done>
bool eventually(Done done) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!done()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// Waits for a latch, for a test that then reads what was written before the
// latch fell. A bare wait() that ends while it still spins takes the count from
// a load inside libstdc++, where the thread sanitizer misses it; try_wait()
// loads it here.
inline void waitForLatch(std::latch& latch) {
  latch.wait();
  ASSERT_TRUE(latch.try_wait());
}

} // luxir::test

// Expect that `docs` contains a doc matching `doc`; on failure prints the expected doc and
// the full actual doc list via docToString().
#define EXPECT_CONTAINS_DOC(docs, doc)                                                      \
  EXPECT_TRUE(::luxir::test::containsDoc((docs), (doc)))                                    \
      << "expected doc: " << ::luxir::test::docToString(doc) << "\nactual docs:\n"          \
      << ::luxir::test::docsToString(docs)
