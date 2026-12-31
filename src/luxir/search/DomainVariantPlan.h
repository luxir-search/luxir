// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "luxir/query/QueryPrep.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/RequestMemTracker.h"

namespace luxir {

// Parse-time sibling-domain identity plus the per-segment production race.
// Variant 0 is implicit: inherited M with every parent filter and no local
// filters. Stored variants extend that identity with a frame, routed parent
// filter subset, and ordered local-filter source list.
class DomainVariantPlan {
public:
  static constexpr size_t MAX_NON_DEFAULT_VARIANTS = 64;

  enum class Frame : uint8_t {
    INHERIT,
    RESET,
  };

  struct QuerySpec {
    Query* query;
    std::optional<FilterKey> key;
  };

private:
  // On 3M docs in one segment, separate membership sped up common terms and
  // unions, while sparse conjunctions took up to 23% longer. Split at an
  // estimated match density of 1/512, including for count-only lists.
  static constexpr int32_t kSharedMatchMaterializationDensityInverse = 512;

  struct QuerySource {
    Query* query;
    std::optional<FilterKey> key;
    Query::Weight* weight = nullptr;
    FilterCache::Use* use = nullptr;
  };

  struct InheritBase {
    std::vector<uint64_t> included;
  };

  struct Variant {
    Frame frame = Frame::INHERIT;
    std::vector<uint64_t> included;
    size_t inheritBase = 0;
    size_t resetSource = std::numeric_limits<size_t>::max();
    bool bucketParentFilters = false;
    std::vector<size_t> extraSources;
  };

  struct ChildRoute {
    std::string_view key;
    uint8_t variant = 0;
  };

  size_t filterCount = 0;
  size_t domainOverrideCount = 0;
  std::vector<InheritBase> inheritBases;
  std::vector<Variant> variants;
  std::vector<ChildRoute> childRoutes;
  std::vector<QuerySource> querySources;
  std::vector<size_t> bucketResetFilters;

  static bool bitIncluded(
      std::span<const uint64_t> words, size_t filter) {
    return (words[filter >> 6] & (1ULL << (filter & 63))) != 0;
  }

  bool baseIncludes(size_t baseVariant, size_t filter) const {
    assert(baseVariant <= inheritBases.size());
    assert(filter < filterCount);
    if (baseVariant == 0) return true;
    return bitIncluded(inheritBases[baseVariant - 1].included, filter);
  }

  size_t internSource(const QuerySpec& spec) {
    auto found = std::find_if(
        querySources.begin(), querySources.end(),
        [&](const QuerySource& source) {
          // An uncacheable source has only query-object identity.
          return spec.key ? source.key == spec.key
                          : !source.key && source.query == spec.query;
        });
    if (found != querySources.end()) {
      return (size_t) (found - querySources.begin());
    }
    querySources.push_back({spec.query, spec.key});
    return querySources.size() - 1;
  }

  size_t internInheritBase(const std::vector<uint64_t>& included) {
    bool all = true;
    for (size_t filter = 0; filter < filterCount; filter++) {
      if (!bitIncluded(included, filter)) {
        all = false;
        break;
      }
    }
    if (all) return 0;
    auto found = std::find_if(
        inheritBases.begin(), inheritBases.end(),
        [&](const InheritBase& base) {
          return base.included == included;
        });
    if (found != inheritBases.end()) {
      return (size_t) (found - inheritBases.begin()) + 1;
    }
    inheritBases.push_back({included});
    return inheritBases.size();
  }

  static int64_t saturatedAdd(int64_t left, int64_t right) {
    if (right > std::numeric_limits<int64_t>::max() - left) {
      return std::numeric_limits<int64_t>::max();
    }
    return left + right;
  }

  static size_t saturatedMultiply(size_t left, size_t right) {
    if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
      return std::numeric_limits<size_t>::max();
    }
    return left * right;
  }

  static DomainHandle freeze(DomainHandle domain) {
    if (domain.get() != nullptr) unused(domain.get()->card());
    return domain;
  }

  template <bool Tracked = false>
  DomainHandle composeBase(
      size_t baseVariant, DomainHandle identity,
      std::span<const DomainHandle> filters, RequestMemTracker* tracker = nullptr) const {
    assert(filters.size() == filterCount);
    std::vector<DomainHandle> parts;
    parts.reserve(filterCount + 1);
    parts.push_back(std::move(identity));
    for (size_t i = 0; i < filterCount; i++) {
      if (baseIncludes(baseVariant, i)) parts.push_back(filters[i]);
    }
    if constexpr (Tracked) return composeTracked(std::move(parts), *tracker);
    else return compose(std::move(parts));
  }

public:
  enum class Offer : uint8_t {
    IDENTITY,
    SHARED_M,
    INDEPENDENT,
  };

  static inline std::optional<Offer> forcedOfferForTests;
  static inline bool disableSharedMatchMaterializationForTests = false;

  struct CostedOffer {
    Offer offer = Offer::IDENTITY;
    int64_t cpuCost = 0;
    size_t peakBytes = 0;
    bool materializeSharedMatches = false;
  };

  struct Selection {
    std::array<CostedOffer, 3> offers;
    size_t count = 0;
  };

  class Reservation {
    static constexpr std::string_view BREAKER = "domain variants";

    RequestMemTracker* tracker;
    std::string detail;
    size_t charged = 0;

  public:
    Reservation(
        RequestMemTracker& tracker, size_t bytes, std::string detail)
      : tracker(&tracker), detail(std::move(detail)) {
      tracker.charge(bytes, BREAKER, this->detail);
      charged = bytes;
    }

    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;

    ~Reservation() {
      tracker->release(charged);
    }

    void grow(size_t bytes) {
      tracker->charge(bytes, BREAKER, detail);
      charged += bytes;
    }

    bool tryGrow(size_t bytes) {
      if (!tracker->tryCharge(bytes)) return false;
      charged += bytes;
      return true;
    }
  };

  DomainVariantPlan() = default;

  void begin(size_t count) {
    assert(variants.empty());
    assert(childRoutes.empty());
    assert(querySources.empty());
    filterCount = count;
  }

  bool addChild(
      std::string_view key, std::function_ref<bool(size_t)> excluded,
      const QuerySpec* resetQuery = nullptr,
      bool applyParentFilters = false,
      std::span<const QuerySpec> extraFilters = std::span<const QuerySpec>());

  void addBucketResetFilters(std::span<const QuerySpec> filters) {
    for (const auto& filter : filters) bucketResetFilters.push_back(internSource(filter));
  }

  void declareReads(ReadDeclarer& reads, Query::PlanningContext& planning, int32_t requestFlags) const;
  void buildWeights(
      Query::Context& context, Query::PlanningContext& planning,
      int32_t requestFlags);

  bool empty() const { return variants.empty(); }
  size_t nonDefaultVariantCount() const { return variants.size(); }
  size_t variantCount() const { return empty() ? 1 : variants.size() + 1; }
  size_t inheritBaseCount() const { return inheritBases.size() + 1; }
  size_t sourceCount() const { return querySources.size(); }

  void releaseSegmentState(IndexReader::Segment& segment) const noexcept {
    for (const auto& source : querySources) {
      if (source.weight) source.weight->releaseSegmentState(segment);
    }
  }

  bool hasReleasableSegmentState() const noexcept {
    return std::ranges::any_of(querySources, [](const auto& source) {
      return source.weight && source.weight->hasReleasableSegmentState();
    });
  }

  Query::Weight* sourceWeight(size_t source) const {
    assert(source < querySources.size());
    return querySources[source].weight;
  }

  FilterCache::Use* sourceUse(size_t source) const {
    assert(source < querySources.size());
    return querySources[source].use;
  }

  bool sourcesNeedPrepare() const {
    return std::ranges::any_of(querySources, [](const QuerySource& source) {
      assert(source.weight != nullptr);
      return source.weight->needsPrepare();
    });
  }

  bool sourceIsExtra(size_t source) const {
    assert(source < querySources.size());
    if (std::ranges::find(bucketResetFilters, source) != bucketResetFilters.end()) return true;
    return std::ranges::any_of(variants, [&](const Variant& variant) {
      return std::ranges::find(variant.extraSources, source)
          != variant.extraSources.end();
    });
  }

  bool hasConsumingExtras(size_t variant) const {
    return std::ranges::any_of(extraSources(variant), [&](size_t source) {
      return sourceWeight(source)->consumesDomain();
    });
  }

  bool hasConsumingInheritExtras() const {
    for (size_t variant = 1; variant < variantCount(); variant++) {
      if (frame(variant) == Frame::INHERIT && hasConsumingExtras(variant)) return true;
    }
    return false;
  }

  bool sourceIsResetExtra(size_t source) const {
    assert(source < querySources.size());
    return std::ranges::any_of(variants, [&](const Variant& variant) {
      return variant.frame == Frame::RESET
          && std::ranges::find(variant.extraSources, source)
              != variant.extraSources.end();
    });
  }

  bool needsInheritProduction() const {
    return std::ranges::any_of(variants, [](const Variant& variant) {
      return variant.frame == Frame::INHERIT;
    });
  }

  bool hasResetVariants() const {
    return std::ranges::any_of(variants, [](const Variant& variant) {
      return variant.frame == Frame::RESET;
    });
  }

  bool needsResetParentFilters() const {
    for (const auto& variant : variants) {
      if (variant.frame != Frame::RESET) continue;
      for (size_t filter = 0; filter < filterCount; filter++) {
        if (bitIncluded(variant.included, filter)) return true;
      }
    }
    return false;
  }

  Frame frame(size_t variant) const {
    assert(variant < variantCount());
    return variant == 0 ? Frame::INHERIT : variants[variant - 1].frame;
  }

  size_t inheritBase(size_t variant) const {
    assert(frame(variant) == Frame::INHERIT);
    return variant == 0 ? 0 : variants[variant - 1].inheritBase;
  }

  size_t representativeInheritVariant(size_t inheritBase) const {
    assert(inheritBase < inheritBaseCount());
    if (inheritBase == 0) return 0;
    for (size_t variant = 1; variant < variantCount(); variant++) {
      if (frame(variant) == Frame::INHERIT
          && this->inheritBase(variant) == inheritBase) {
        return variant;
      }
    }
    std::unreachable();
  }

  size_t resetSource(size_t variant) const {
    assert(variant > 0 && frame(variant) == Frame::RESET);
    return variants[variant - 1].resetSource;
  }

  std::span<const size_t> extraSources(size_t variant) const {
    assert(variant < variantCount());
    if (variant == 0) return {};
    return variants[variant - 1].extraSources;
  }

  bool includesFilter(size_t variant, size_t filter) const {
    assert(variant < variantCount());
    assert(filter < filterCount);
    if (variant == 0) return true;
    return bitIncluded(variants[variant - 1].included, filter);
  }

  size_t estimatedSetBytes(int32_t maxDoc) const {
    size_t bitset = sizeof(RAMBitDocSet)
        + FixedBitSet::sizeInWords(maxDoc) * sizeof(uint64_t);
    size_t array = sizeof(ArrDocSet)
        + (size_t) DocSetBuilder::arrayLimitFor(maxDoc) * sizeof(int32_t);
    return std::max(bitset, array);
  }

  std::shared_ptr<Reservation> reserveProduction(
      RequestMemTracker& tracker, int32_t maxDoc,
      std::string detail) const {
    // Three full-set scratch allowances cover ARRAY growth and promotion
    // transients. Produced outputs are reserved by the selected offer and
    // owned query/filter artifacts grow the charge at materialization time.
    size_t bytes = saturatedMultiply(
        3 + domainOverrideCount, estimatedSetBytes(maxDoc));
    return std::make_shared<Reservation>(
        tracker, bytes, std::move(detail));
  }

  std::shared_ptr<Reservation> reserveVariantPreparation(
      RequestMemTracker& tracker, int32_t maxDoc,
      std::string detail) const {
    // One full-set allowance represents the prepared artifact and one covers
    // materialization scratch. The retained M_v grows this reservation by its
    // actual representation bytes after materialization.
    size_t bytes = saturatedMultiply(2, estimatedSetBytes(maxDoc));
    return std::make_shared<Reservation>(
        tracker, bytes, std::move(detail));
  }

  size_t variantForChild(std::string_view key) const {
    if (empty()) return 0;
    auto found = std::find_if(
        childRoutes.begin(), childRoutes.end(), [&](const ChildRoute& route) {
          return route.key == key;
        });
    return found == childRoutes.end() ? 0 : found->variant;
  }

  // The stage-3 race is deliberately over inherited-M bases only. Local G
  // filters compose after the selected base is produced, while reset variants
  // are independent executions and never create a raw-M requirement.
  Selection selectOffer(
      int64_t rawQueryCost, int32_t maxDoc, DomainHandle base,
      std::span<const DomainHandle> filters, bool implicitMatches,
      bool reusableRawArtifact, bool exactDomainsServeParent,
      std::optional<double> estimatedMatches = std::nullopt) const {
    assert(needsInheritProduction());
    assert(filters.size() == filterCount);
    int64_t rawCost = std::max<int64_t>(0, rawQueryCost);
    int64_t independentMembershipCost = 0;
    int64_t defaultRankingCost = rawCost;
    for (size_t variant = 0; variant < inheritBaseCount(); variant++) {
      int64_t eligibility = base.get() == nullptr
          ? (int64_t) maxDoc : (int64_t) base.get()->card();
      for (size_t filter = 0; filter < filterCount; filter++) {
        if (baseIncludes(variant, filter)
            && filters[filter].get() != nullptr) {
          eligibility = std::min<int64_t>(
              eligibility, filters[filter].get()->card());
        }
      }
      int64_t variantCost = std::min(rawCost, eligibility);
      independentMembershipCost = saturatedAdd(
          independentMembershipCost, variantCost);
      if (variant == 0) defaultRankingCost = variantCost;
    }
    size_t setBytes = estimatedSetBytes(maxDoc);
    size_t produced = inheritBaseCount();
    int64_t rankingCost = exactDomainsServeParent ? 0 : defaultRankingCost;
    Selection selection;
    if (implicitMatches) {
      selection.offers[selection.count++] = {
          Offer::IDENTITY, rankingCost,
          saturatedMultiply(produced + 1, setBytes)};
    }
    bool hasRawMatches = reusableRawArtifact || implicitMatches;
    bool materializeSharedMatches = !hasRawMatches && !disableSharedMatchMaterializationForTests
        && estimatedMatches && *estimatedMatches * kSharedMatchMaterializationDensityInverse >= maxDoc;
    int64_t sharedCost = hasRawMatches ? rankingCost
        : materializeSharedMatches ? saturatedAdd(rawCost, rankingCost) : rawCost;
    selection.offers[selection.count++] = {
        Offer::SHARED_M, sharedCost,
        saturatedMultiply(
            produced + 1
                + (size_t) (!reusableRawArtifact
                            || base.get() != nullptr),
            setBytes), materializeSharedMatches};
    selection.offers[selection.count++] = {
        Offer::INDEPENDENT, saturatedAdd(independentMembershipCost, rankingCost),
        saturatedMultiply(produced + 2, setBytes)};
    auto less = [](const CostedOffer& left, const CostedOffer& right) {
      if (left.cpuCost != right.cpuCost) return left.cpuCost < right.cpuCost;
      if (left.peakBytes != right.peakBytes) return left.peakBytes < right.peakBytes;
      return (uint8_t)left.offer < (uint8_t)right.offer;
    };
    // There are at most three offers. A bounded insertion sort also avoids
    // GCC's array-bounds false positives in std::sort's introsort machinery.
    for (size_t i = 1; i < selection.offers.size(); i++) {
      if (i >= selection.count) break;
      auto offer = selection.offers[i];
      size_t j = i;
      while (j != 0 && less(offer, selection.offers[j - 1])) {
        selection.offers[j] = selection.offers[j - 1];
        j--;
      }
      selection.offers[j] = offer;
    }
    if (forcedOfferForTests.has_value()) {
      auto forced = std::find_if(
          selection.offers.begin(),
          selection.offers.begin() + (std::ptrdiff_t) selection.count,
          [&](const CostedOffer& offer) {
            return offer.offer == *forcedOfferForTests;
          });
      if (forced == selection.offers.begin()
              + (std::ptrdiff_t) selection.count) {
        throw std::logic_error("forced domain variant offer is unavailable");
      }
      std::iter_swap(selection.offers.begin(), forced);
    }
    return selection;
  }

  template <bool Tracked = false>
  DomainHandle constrainRaw(
      DomainHandle rawMatches, DomainHandle base, RequestMemTracker* tracker = nullptr) const {
    rawMatches.assertSameScope(base);
    if (rawMatches.get() == nullptr) return freeze(std::move(base));
    if (base.get() == nullptr) return freeze(std::move(rawMatches));
    std::array<DocSet*, 2> parts{rawMatches.get(), base.get()};
    auto result = freeze(DomainHandle(DocSet::intersect(parts)).scopedLike(base));
    if constexpr (Tracked) return account(std::move(result), *tracker, "constrained bucket matches");
    else return result;
  }

  template <bool Tracked = false>
  std::vector<DomainHandle> produceSharedBases(
      DomainHandle rawMatches,
      std::span<const DomainHandle> filters, RequestMemTracker* tracker = nullptr) const {
    assert(needsInheritProduction());
    std::vector<DomainHandle> output(inheritBaseCount());
    for (size_t variant = 0; variant < output.size(); variant++) {
      output[variant] = composeBase<Tracked>(variant, rawMatches, filters, tracker);
      assert(output[variant].isDeliverable());
    }
    return output;
  }

  template <bool Tracked = false, typename Producer>
  std::vector<DomainHandle> produceIndependentBases(
      DomainHandle base,
      std::span<const DomainHandle> filters, Producer&& producer,
      RequestMemTracker* tracker = nullptr) const {
    assert(needsInheritProduction());
    std::vector<DomainHandle> output(inheritBaseCount());
    for (size_t variant = 0; variant < output.size(); variant++) {
      DomainHandle eligibility = composeBase<Tracked>(variant, base, filters, tracker);
      output[variant] = freeze(producer(eligibility.get()).scopedLike(eligibility));
      output[variant] = canonicalLiveDomain(std::move(output[variant]));
      if constexpr (Tracked) if (output[variant].ownsStorage()) {
        output[variant] = account(std::move(output[variant]), *tracker, "independent bucket matches");
      }
      assert(output[variant].isDeliverable());
    }
    return output;
  }

  template <bool Tracked = false>
  DomainHandle defaultDomain(
      DomainHandle base, std::span<const DomainHandle> filters, RequestMemTracker* tracker = nullptr) const {
    return composeBase<Tracked>(0, std::move(base), filters, tracker);
  }

  static DomainHandle compose(std::vector<DomainHandle> parts) {
    return canonicalLiveDomain(freeze(DomainHandle::intersect(parts)));
  }

  // Exact content equality for whole-reader preparation dedupe. Pointer
  // identity is the common cheap case. Null is the all-docs identity, so a
  // materialized full set compares equal to it as well.
  static bool sameEffectiveDomain(
      DocSet* left, DocSet* right, int32_t maxDoc) {
    if (left == right) return true;
    auto allDocs = [&](DocSet* set) {
      if (set == nullptr) return true;
      if (set->card() != maxDoc) return false;
      if (set->type == DocSet::ARRAY) {
        auto docs = ((ArrDocSet*) set)->docs();
        return docs.empty()
            ? maxDoc == 0
            : docs.front() == 0 && docs.back() == maxDoc - 1;
      }
      const auto& bits = ((BitDocSet*) set)->bits();
      if (bits.size() != maxDoc) return false;
      size_t words = FixedBitSet::sizeInWords(maxDoc);
      for (size_t i = 0; i < words; i++) {
        uint64_t expected = ~0ULL;
        if (i + 1 == words && (maxDoc & 63) != 0) {
          expected = (1ULL << (maxDoc & 63)) - 1ULL;
        }
        if (bits.words[i] != expected) return false;
      }
      return true;
    };
    if (left == nullptr || right == nullptr) {
      return allDocs(left) && allDocs(right);
    }
    if (left->card() != right->card()) return false;
    if (left->type == DocSet::ARRAY && right->type == DocSet::ARRAY) {
      return std::ranges::equal(
          ((ArrDocSet*) left)->docs(), ((ArrDocSet*) right)->docs());
    }
    if (left->type == DocSet::BITSET && right->type == DocSet::BITSET) {
      const auto& leftBits = ((BitDocSet*) left)->bits();
      const auto& rightBits = ((BitDocSet*) right)->bits();
      if (leftBits.size() != rightBits.size()) return false;
      size_t fullWords = (size_t) leftBits.size() >> 6;
      if (fullWords != 0 && std::memcmp(
          leftBits.words, rightBits.words,
          fullWords * sizeof(uint64_t)) != 0) {
        return false;
      }
      int32_t tailBits = leftBits.size() & 63;
      if (tailBits == 0) return true;
      uint64_t mask = (1ULL << tailBits) - 1ULL;
      return (leftBits.words[fullWords] & mask)
          == (rightBits.words[fullWords] & mask);
    }
    auto* array = left->type == DocSet::ARRAY
        ? (ArrDocSet*) left : (ArrDocSet*) right;
    auto* bitset = left->type == DocSet::BITSET
        ? (BitDocSet*) left : (BitDocSet*) right;
    for (int32_t doc : array->docs()) {
      if (!bitset->bits().get(doc)) return false;
    }
    return true;
  }

  static bool sameWholeReaderEffectiveDomain(
      const std::vector<std::vector<DomainHandle>>& domains,
      size_t left, size_t right, std::span<IndexReader::Segment> segments) {
    assert(domains.size() == segments.size());
    for (size_t segnum = 0; segnum < segments.size(); segnum++) {
      domains[segnum][left].assertScope(segments[segnum]);
      domains[segnum][right].assertScope(segments[segnum]);
      if (!sameEffectiveDomain(
              domains[segnum][left].get(), domains[segnum][right].get(),
              segments[segnum].maxDoc())) {
        return false;
      }
    }
    return true;
  }

  // Semantic predicate capability and execution preparation are distinct:
  // unknown/selection queries and prepared sources take the complete-input route.
  bool segmentLocal(bool selectionInPath = false) const;

  // Light domain ownership charge: no stored label/string and no mutable
  // scratch reservation. Ordinary group domains use this before allocation.
  struct DomainCharge {
    RequestMemTracker& tracker;
    size_t bytes;
    DomainCharge(RequestMemTracker& tracker, size_t bytes, std::string_view detail,
                 std::string_view breaker = "domain variants")
        : tracker(tracker), bytes(bytes) {
      tracker.charge(bytes, breaker, detail);
    }
    ~DomainCharge() { tracker.release(bytes); }
  };

  static DomainHandle account(DomainHandle domain, RequestMemTracker& tracker,
                              std::string_view detail);

  static DomainHandle composeTracked(std::vector<DomainHandle> parts, RequestMemTracker& tracker);

  // A view of one segment. Rentals and membership live on the request's Use.
  struct SegmentSources {
    IndexReader& reader;
    Query::PlanningContext& planning;
    IndexReader::Segment& segment;
    RequestMemTracker& tracker;

    DomainHandle resolve(Query::Weight& weight, FilterCache::Use* use, DomainHandle base,
                         const QueryPrep::PreparedSource* prepared = nullptr) const;
    int64_t count(Query::Weight& weight, FilterCache::Use* use, const DomainHandle& base,
                  const QueryPrep::PreparedSource* prepared = nullptr) const;

  private:
    DocSet* membership(Query::Weight& weight, FilterCache::Use* use,
                       const QueryPrep::PreparedSource* prepared) const;
  };

  FilterCache::Use* segmentSourceUse(size_t source) const {
    return querySources[source].query->recoverableAsPredicate() ? sourceUse(source) : nullptr;
  }

  template <typename Resolve, typename Compose>
  std::vector<DomainHandle> composeVariants(DomainHandle inherited, DomainHandle resetBase,
      Resolve&& resolve, Compose&& composeResult,
      std::span<const DomainHandle> prepared = {}, std::span<const uint8_t> ready = {},
      std::span<const DomainHandle> variantBases = {}, std::optional<Frame> onlyFrame = {}) const {
    std::vector<DomainHandle> output(variantCount());
    output[0] = inherited;
    for (size_t variant = 1; variant < output.size(); variant++) {
      if (onlyFrame && frame(variant) != *onlyFrame) continue;
      if (!ready.empty() && ready[variant]) { output[variant] = prepared[variant]; continue; }
      auto kind = frame(variant);
      DomainHandle base = variantBases.empty()
          ? (kind == Frame::RESET ? resetBase : inherited) : variantBases[variant];
      std::vector<DomainHandle> parts{base};
      bool firstSource = true;
      auto add = [&](size_t source) {
        if (sourceWeight(source)->matchesAllDocs()) return;
        auto value = resolve(source, base, kind);
        // Each resolved source is already restricted to its base. Null is
        // unrestricted, so it may never replace a non-null structural base.
        assert(value.isDeliverable());
        assert(!base.get() || value.get());
        // RESET starts from the effective source, as at the request root;
        // re-inserting live docs would repeat a full AND. INHERIT keeps its
        // established composition and reservation policy.
        if (firstSource && kind == Frame::RESET) parts.clear();
        firstSource = false;
        parts.push_back(std::move(value));
      };
      if (kind == Frame::RESET) add(resetSource(variant));
      if (variants[variant - 1].bucketParentFilters) {
        for (size_t source : bucketResetFilters) add(source);
      }
      for (size_t source : extraSources(variant)) add(source);
      output[variant] = composeResult(std::move(parts));
    }
    return output;
  }

  template <typename Resolve>
  std::vector<DomainHandle> produceSegment(DomainHandle inherited, DomainHandle resetBase,
      Resolve&& resolve, RequestMemTracker& tracker,
      std::span<const DomainHandle> prepared = {}, std::span<const uint8_t> ready = {},
      std::span<const DomainHandle> variantBases = {}, std::optional<Frame> onlyFrame = {}) const {
    return composeVariants(std::move(inherited), std::move(resetBase), std::forward<Resolve>(resolve),
        [&](auto parts) { return composeTracked(std::move(parts), tracker); },
        prepared, ready, variantBases, onlyFrame);
  }

  std::vector<DomainHandle> produceSegment(const SegmentSources& sources,
      DomainHandle inherited, DomainHandle resetBase,
      std::span<const DomainHandle> variantBases = {}, std::optional<Frame> onlyFrame = {}) const;

  struct PreparedResetVariants {
    std::vector<std::vector<DomainHandle>> domains;
    std::vector<uint8_t> ready;
  };

  static std::shared_ptr<Reservation> reservePreparedWindow(
      RequestMemTracker& tracker, const Query::Weight::PreparedWeight& window);

  std::vector<QueryPrep::PreparedSource> preparePredicates(Query::Weight::PrepareContext& live) const;

  // All groups belong to one execution of this plan in one reader view.
  // Keep the bases pinned for exact comparison and own the materialized sets.
  class ScopedSources {
  public:
    using Reserve = std::function_ref<std::shared_ptr<Reservation>(const IndexReader::Segment&)>;

  private:
    struct Group {
      size_t source;
      std::vector<DomainHandle> base;
      std::vector<DomainHandle> matches;
    };
    const DomainVariantPlan& plan;
    IndexReader& reader;
    FanoutScope* fanout;
    ExecutionWarnings* warnings;
    RequestMemTracker& tracker;
    Reserve reserve;
    bool structural;
    std::vector<Group> groups;

    std::vector<std::shared_ptr<Reservation>> reserveSegments() const;
    std::vector<DomainHandle> materialize(Query::SegmentSource& source, std::span<const DomainHandle> base,
                                         std::span<const std::shared_ptr<Reservation>> reservations) const;

  public:
    ScopedSources(const DomainVariantPlan& plan, IndexReader& reader, FanoutScope* fanout,
                  ExecutionWarnings* warnings, RequestMemTracker& tracker, Reserve reserve, bool structural)
        : plan(plan), reader(reader), fanout(fanout), warnings(warnings), tracker(tracker),
          reserve(reserve), structural(structural) {}

    using Predicate = std::function_ref<DomainHandle(size_t, size_t, const DomainHandle&)>;
    // The group's match storage remains valid for the lifetime of this object.
    std::span<const DomainHandle> resolve(size_t source, std::span<const DomainHandle> base);
    std::vector<DomainHandle> filter(std::span<const size_t> sources, std::span<const DomainHandle> base,
                                     Predicate predicate);
    std::vector<DomainHandle> materialize(Query::SegmentSource& source, std::span<const DomainHandle> base) const;
  };

  using Finish = std::function<std::vector<DomainHandle>(std::vector<DomainHandle>)>;

  PreparedResetVariants prepareResetVariants(
      const std::vector<QueryPrep::PreparedSource>& preparedSources,
      const std::vector<std::vector<DomainHandle>>& eligibility,
      ScopedSources& scoped, const Finish& finish = {}) const;

  std::vector<std::vector<DomainHandle>> produceBucketDomains(
      IndexReader& reader, Query::PlanningContext& planning,
      std::span<const DomainHandle> inherited, std::span<const DomainHandle> resetBase,
      FanoutScope* fanout, ExecutionWarnings* warnings, RequestMemTracker& tracker,
      const Finish& finish = {}) const;


  void retainReservation(
      std::vector<DomainHandle>& domains,
      const std::shared_ptr<Reservation>& reservation) const {
    for (auto& domain : domains) {
      domain = std::move(domain).retainedWith(reservation);
    }
  }
};

} // namespace luxir
