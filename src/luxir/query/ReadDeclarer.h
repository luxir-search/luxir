// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/query/QueryPruning.h"

#include <array>
#include <bit>
#include <iosfwd>
#include <list>
#include <map>
#include <memory_resource>
#include <set>
#include <tuple>

namespace luxir {

// Record wanted products in the pinned view's term cache without resolving
// them. Norms and positions are wanted if the index can supply them.
struct ReadConsumer {
  const Query& query;
  Query::PlanningContext& planning;
  QueryPruning::Membership& membership;
  const ReadConsumer* parent; // Same planning space only.
  SegmentUse use;
  bool scored = false;
  std::pmr::vector<StreamUse> products;

  ReadConsumer(const Query& query, Query::PlanningContext& planning, QueryPruning::Membership& membership,
               const ReadConsumer* parent, std::pmr::memory_resource* memory)
      : query(query), planning(planning), membership(membership), parent(parent),
        use{&membership.mask, parent ? &parent->use : nullptr}, products(memory) {}
};

using ReadConsumers = std::pmr::list<ReadConsumer>;

class ReadDeclarer {
public:
  struct ProjectedScan {
    CachedFieldInfo* field;
    DictionaryScan scan;
  };

private:
  bool complete = true;
  ReadConsumers consumers;
  std::pmr::vector<ProjectedScan> scans;
  bool guardProducts;
  bool trackEdges;

protected:
  struct ConsumerScope {
    const Query::PlanningContext* planning = nullptr;
    QueryPruning::Membership* membership = nullptr;
    ReadConsumer* occurrence = nullptr;
  } consumerScope;
  std::vector<Query::ReadEdge> declarationPath;
  virtual void record(Query::PlanningContext&, std::string_view,
                      std::optional<std::string_view>, uint8_t, SegmentSet, TermInterval = {}, const AutomatonQuery* = nullptr);
  virtual bool suppresses(const Query&) const { return false; }

public:
  explicit ReadDeclarer(std::pmr::memory_resource* memory = nullptr, bool trackEdges = false)
      : consumers(memory ? memory : std::pmr::get_default_resource()), scans(consumers.get_allocator().resource()),
        guardProducts(memory != nullptr), trackEdges(trackEdges) {}
  virtual ~ReadDeclarer() = default;
  const ReadConsumers& guardedReads() const noexcept { return consumers; }
  std::span<const ProjectedScan> dictionaryScans() const noexcept { return scans; }
  bool tracksOccurrences() const noexcept { return trackEdges; }

  virtual void root(const Query& query, Query::PlanningContext& planning,
            int32_t flags, float multiplier = 1.0f);
  void independentRoot(const Query& query, Query::PlanningContext& planning, int32_t flags, Query::ReadEdge edge = {});
  void child(const Query& query, Query::PlanningContext& planning,
             int32_t flags, float multiplier = 1.0f, Query::ReadEdge edge = {});
  void independentChild(const Query& query, Query::PlanningContext& planning, int32_t flags, Query::ReadEdge edge = {});
  void conditionalChild(const Query& query, Query::PlanningContext& planning, int32_t flags,
                        float multiplier, Query::ReadEdge edge);
  void term(Query::PlanningContext& planning, std::string_view field,
            std::string_view term, uint8_t products);
  void positional(Query::PlanningContext& planning, std::string_view field, std::span<const std::string_view> words,
                  std::span<const int32_t> positions, uint8_t products, uint8_t pairProducts);
  // Field parts may be wanted in only some segments: `within` narrows the root's.
  void field(Query::PlanningContext& planning, std::string_view field,
             uint8_t products = 0, SegmentSet within = {});
  void dictionary(Query::PlanningContext& planning, std::string_view field, TermInterval interval,
                  bool readerWide = false, const AutomatonQuery* automaton = nullptr);
  void wantedDictionary(Query::PlanningContext& planning, std::string_view field, TermInterval interval,
                        const AutomatonQuery* automaton);
  virtual void undeclared(const Query&) { complete = false; }
  // The query reads only if the rest of the request leaves its answer open.
  void onDemand(const Query&) { complete = false; }
  // The op has no projection for any of its weights.
  virtual void undeclaredOwner() { complete = false; }
  bool fullyDeclared() const noexcept { return complete; }
  bool hasCatalogRestriction(const Query::PlanningContext& planning) const noexcept {
    return consumerScope.planning == &planning && consumerScope.membership
        && consumerScope.membership->mask.catalogRestricted();
  }
};

// Test bookkeeping is separate from the view's union of wanted products.
// Each mode retains only the lookups declared by that root.
class ReadVerification final : public ReadDeclarer {
  friend struct VerifiedRead;
  struct Declaration;
  // A root's identity includes the planning view, flags, and multiplier bits.
  using RootMode = std::tuple<const Query::PlanningContext*, const Query*, int32_t, uint32_t>;
  // Independent roots also belong to the declaration that led to their edge.
  using RootKey = std::tuple<RootMode, uint64_t, std::vector<Query::ReadEdge>, const Declaration*>;

public:
  struct Lookup {
    const Query::PlanningContext* planning;
    std::string_view field;
    std::optional<std::string_view> term;
    auto operator<=>(const Lookup&) const = default;
  };
  struct Demand : ReadDemand {
    bool lookedUp = false;
    VerifiedRead binding;
    std::vector<DictionaryScan> scans;

    // For fixtures with independently known product needs, not the lookup oracle.
    int unusedProducts(uint8_t needed) const { return std::popcount((unsigned)(products & ~needed)); }
  };
  using Demands = std::map<Lookup, Demand>;

  struct Counts {
    uint64_t rootsChecked = 0;
    uint64_t rootsExempt = 0;
    uint64_t lookupsChecked = 0;
    uint64_t lookupsExempt = 0;
    uint64_t unusedTerms = 0;
  };

private:
  static constexpr size_t kindCount = (size_t)QueryKind::TEST + 1;
  // Each serial weight-building step owns its active test scope.
  static thread_local ReadVerification* current;
  // Negative tests omit a single kind without changing its exemption status.
  static thread_local std::optional<QueryKind> suppressed;
  static thread_local std::optional<size_t> suppressedIndex;
  ReadVerification* previous;
  // Per-mode lookups, separate from the shared cache's resident union.
  struct Declaration {
    struct Occurrence {
      ConsumerScope scope;
      Demands demands = {};
    };
    Demands summary;
    std::map<std::vector<Query::ReadEdge>, Occurrence> occurrences;
  };
  std::map<RootKey, Declaration> declarations;
  std::set<std::string, std::less<>> pairKeys;
  uint64_t activeOwner = 0;
  uint64_t nextOwner = 0;
  // The root mode currently being projected, if any.
  Declaration* recording = nullptr;
  // The root mode tested by the current weight build, if any.
  Declaration* reading = nullptr;
  std::vector<Query::ReadEdge> readingPath;
  // The first unsupported ancestor of the current weight call.
  std::optional<QueryKind> exempt;
  // The innermost query making the current lookup.
  QueryKind building = QueryKind::TEST;
  std::array<Counts, kindCount> counts = {};
  // The current op explicitly left its weights opaque.
  bool opaqueOwner = false;
  uint64_t opaqueOwnerCount = 0;
  // Lookups outside a weight root, such as decorator inspection.
  uint64_t lookupsUnscoped = 0;
  // Focused fixtures can keep their counts out of the suite-wide report.
  bool aggregate;
  bool widenPositions = false;
  bool suppressPairs = false;
  uint64_t failures = 0;

  static RootMode mode(const Query& query, const Query::PlanningContext& planning,
                     int32_t flags, float multiplier) {
    return {&planning, &query, flags, std::bit_cast<uint32_t>(multiplier)};
  }
  [[noreturn]] void fail(std::string message);
  void record(Query::PlanningContext&, std::string_view,
              std::optional<std::string_view>, uint8_t, SegmentSet, TermInterval, const AutomatonQuery*) override;
  bool suppresses(const Query& query) const override;
  void undeclared(const Query& query) override;

public:
  explicit ReadVerification(bool aggregate = true);
  ~ReadVerification() override;
  ReadVerification(const ReadVerification&) = delete;

  static ReadVerification* active() noexcept {
#ifndef NDEBUG
    if (Query::verifyReadDeclarationsForTests) return current;
#endif
    return nullptr;
  }
  static void suppressForTests(std::optional<QueryKind> kind, std::optional<size_t> index = {}) {
    suppressed = kind;
    suppressedIndex = index;
  }
  static bool report(std::ostream& out);
  void widenFirstOptionalPositionsForTests() noexcept { widenPositions = true; }
  void suppressPairsForTests() noexcept { suppressPairs = true; }

  void root(const Query& query, Query::PlanningContext& planning,
            int32_t flags, float multiplier = 1.0f) override;
  void undeclaredOwner() override {
    ReadDeclarer::undeclaredOwner();
    opaqueOwnerCount += !opaqueOwner;
    opaqueOwner = true;
  }
  const Demands& demands(const Query& query, const Query::PlanningContext& planning,
                         int32_t flags, float multiplier = 1.0f) const;
  const Counts& countsFor(QueryKind kind) const { return counts[(size_t)kind]; }

  class OwnerScope {
    ReadVerification& verification;
    uint64_t previousOwner;
    bool previousOpaque;
    Declaration* previousRecording;
    Declaration* previousReading;
    std::vector<Query::ReadEdge> previousDeclarationPath;
    std::vector<Query::ReadEdge> previousReadingPath;
  public:
    explicit OwnerScope(ReadVerification& verification)
        : verification(verification),
          previousOwner(std::exchange(verification.activeOwner, ++verification.nextOwner)),
          previousOpaque(std::exchange(verification.opaqueOwner, false)),
          previousRecording(std::exchange(verification.recording, nullptr)),
          previousReading(std::exchange(verification.reading, nullptr)),
          previousDeclarationPath(std::exchange(verification.declarationPath, {})),
          previousReadingPath(std::exchange(verification.readingPath, {})) {}
    ~OwnerScope() {
      verification.activeOwner = previousOwner;
      verification.opaqueOwner = previousOpaque;
      verification.recording = previousRecording;
      verification.reading = previousReading;
      verification.declarationPath = std::move(previousDeclarationPath);
      verification.readingPath = std::move(previousReadingPath);
    }
  };

  // Independent roots exchange verification state, including inside another root.
  class RootScope {
    ReadVerification* verification;
    Declaration* previousReading = nullptr;
    std::optional<QueryKind> previousExempt;
    std::vector<Query::ReadEdge> previousPath;
  public:
    RootScope(const Query& query, const Query::PlanningContext& planning,
              int32_t flags, float multiplier, bool empty);
    ~RootScope();
  };

  class EdgeScope {
    ReadVerification* verification;
  public:
    explicit EdgeScope(Query::ReadEdge edge) : verification(active()) {
      if (verification) verification->readingPath.push_back(edge);
    }
    ~EdgeScope() {
      if (verification) verification->readingPath.pop_back();
    }
  };

  class RewriteScope {
    ReadVerification* verification;
    std::optional<QueryKind> previous;

  public:
    explicit RewriteScope(QueryKind owner) : verification(active()) {
      if (verification) previous = std::exchange(verification->exempt, verification->exempt.value_or(owner));
    }
    ~RewriteScope() {
      if (verification) verification->exempt = previous;
    }
  };

  Query::Weight* buildChild(Query& query, Query::Context& context, int32_t flags, float multiplier);
  void declareGeneratedChild(const Query& query, Query::PlanningContext& planning, int32_t flags,
                             float multiplier, Query::ReadEdge edge);
  const VerifiedRead* check(const Query::PlanningContext& planning, std::string_view field,
                            std::optional<std::string_view> term, uint8_t products, SegmentSet segments,
                            TermInterval interval = {}, const AutomatonQuery* automaton = nullptr);
};

} // namespace luxir
