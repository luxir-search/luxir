// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <vector>

#include "luxir/reader/DocsEnum.h"
#include "luxir/search/Similarity.h"
#include "luxir/util/MemPool.h"

namespace luxir {

// Per-doc-block score upper bounds for one term's postings, built from the
// impact data stored in the docs-stream block headers.  Scorers consult it to
// skip doc blocks that cannot beat the collector's min-competitive score.
//
// Production build is term-frontier first: construction scores only the
// dictionary's whole-term frontier for the global max. Group headers are read
// directly from the fixed-width table on first touch.
// A group's 32 per-block frontiers are
// BM25-scored only the first time a query resolves a block inside it.
// Never walk the whole postings up front - a "the"-sized term has ~35K block
// headers and queries touch a handful. The forced eager path is kept as the
// test oracle and for fields without dictionary term frontiers.
//
// The simScorer defines what "score" means. A term scorer passes its similarity
// scorer. Exact phrases also use scored impacts because exact phrase frequency
// is bounded by every slot's term frequency. Sloppy phrases instead consume
// the raw tf/norm range metadata and score one combined envelope; their phrase
// frequency can exceed an individual term frequency.
class ImpactsIndex {
public:
  struct CompetitiveTarget {
    int32_t doc;
    int32_t lastDoc;
    float impact;
    // Landing group, for monotone callers to feed back as the next call's
    // fromGroup hint (numGroups() on the terminal results).
    int32_t group;
  };

  struct RawRange {
    int32_t maxTf = 0;
    int32_t minNorm = std::numeric_limits<int32_t>::max();
  };

private:
  struct Chunk {
    int32_t blockCount = 0;
    int32_t* lastDocs = nullptr;
    float* impacts = nullptr;
    float* suffixWithin = nullptr;  // max of impacts[i..] within the chunk
    int32_t* maxTfs = nullptr;
    int32_t* minNorms = nullptr;
  };

  struct GroupLocation {
    int32_t group = -1;
    int32_t afterDoc = DocsEnumMeta::END;  // Exclusive lower endpoint of the containing interval.
    int32_t lastDoc = -1;
  };

  MemPool* pool = nullptr;
  const DocsEnumMeta* docsEnum = nullptr;
  const Similarity::TermScorer* simScorer = nullptr;
  float boost = 1.0f;
  bool tfOne = false;
  bool useFrontierBound = true;
  bool lazyGroupHeaders = false;
  uint8_t minMatchNorm = 0;
  float globalMax = 0.0f;

  int32_t count = 0;       // total blocks
  int32_t groupCount = 0;
  mutable int32_t unscoredGroups = 0;
  mutable int32_t headerlessLastDoc = -1;
  float* groupUpper = nullptr;       // Frontier bound per group, negative until scored.
  mutable float* groupSuffixUpper = nullptr; // max of groupUpper[g..], once all are known
  int32_t* groupMaxTfs = nullptr;
  int32_t* groupMinNorms = nullptr;
  mutable Chunk** chunks = nullptr;  // lazily parsed per group
  mutable GroupLocation lastSearch;  // Cached containing interval for repeated probes in one group.

  static constexpr int32_t GROUP = DocsEnumMeta::L1_PERIOD;

  int32_t blockCountForGroup(int32_t g) const {
    return std::min(GROUP, count - g * GROUP);
  }

  float scoreImpact(int32_t tf, int32_t norm) const {
    return simScorer->score(tf, norm, boost);
  }

  float scoreFrontier(const DocsEnumMeta::GroupImpactBounds& header) const {
    int32_t norm = std::max(header.spanMinNorm, (int32_t)minMatchNorm);
    if (tfOne) return scoreImpact(1, norm);
    if (useFrontierBound && !header.frontierNorms.empty()) {
      if (norm > header.spanMinNorm) {
        std::array<uint8_t, 256> clamped;
        auto out = std::ranges::transform(header.frontierNorms, clamped.begin(),
                                         [&](uint8_t code) { return std::max(code, minMatchNorm); }).out;
        return simScorer->scoreFrontier(std::span(clamped.begin(), out), header.frontierTfBytes,
                                        header.frontierTfWidth, boost);
      }
      return simScorer->scoreFrontier(header.frontierNorms, header.frontierTfBytes,
                                      header.frontierTfWidth, boost);
    }
    return scoreImpact(header.spanMaxTf, norm);
  }

  void scoreGroup(int32_t g) const {
    auto bounds = docsEnum->groupImpactBounds(g);
    float upper = scoreFrontier(bounds);
    if (lazyGroupHeaders) upper = std::min(upper, globalMax);
    groupUpper[g] = upper;
    groupMaxTfs[g] = bounds.spanMaxTf;
    groupMinNorms[g] = bounds.spanMinNorm;
    unscoredGroups--;
  }

  void ensureGroupHeader(int32_t g) const {
    if (!lazyGroupHeaders || groupUpper[g] >= 0.0f) return;
    skipCount(SkipStats::impactGroupHeaderParses);
    scoreGroup(g);
  }

  [[gnu::noinline]] void buildGroupSuffix() const {
    assert(unscoredGroups == 0);
    groupSuffixUpper = pool->make_arr<float>((size_t) groupCount);
    float running = 0.0f;
    for (int32_t g = groupCount - 1; g >= 0; g--) {
      running = std::max(running, groupUpper[g]);
      groupSuffixUpper[g] = running;
    }
  }

  float groupSuffixBound(int32_t group) const {
    if (groupSuffixUpper) return groupSuffixUpper[group];
    if (group == groupCount - 1) {
      ensureGroupHeader(group);
      return groupUpper[group];
    }
    if (unscoredGroups != 0) return globalMax;
    buildGroupSuffix();
    return groupSuffixUpper[group];
  }

  float maxParsedGroupUpper(int32_t from, int32_t to) const {
    float bound = 0.0f;
    for (int32_t g = from; g <= to; g++) {
      ensureGroupHeader(g);
      bound = std::max(bound, groupUpper[g]);
      if (bound == globalMax) break;
    }
    return bound;
  }

  template<bool ONCE, bool CLAMP = false>
  void readGroup(int32_t g, Chunk& chunk) const {
    DocsEnumMeta::GroupBlockImpactScratch scratch;
    docsEnum->visitGroupBlockImpacts(
        g, scratch,
        [&](int32_t block, int32_t lastDoc, int32_t maxTf, int32_t minNorm,
            std::span<const int32_t> tfs, std::span<const int32_t> norms,
            bool frontierSpilled) {
          assert(block >= 0 && block < chunk.blockCount);
          chunk.lastDocs[block] = lastDoc;
          chunk.maxTfs[block] = maxTf;
          chunk.minNorms[block] = minNorm;
          auto clamp = [&](int32_t norm) { return CLAMP ? std::max(norm, (int32_t)minMatchNorm) : norm; };
          if constexpr (ONCE) {
            chunk.impacts[block] = scoreImpact(1, clamp(minNorm));
          } else if (useFrontierBound && !frontierSpilled && !tfs.empty()) {
            float maxImpact = 0.0f;
            for (size_t j = 0; j < tfs.size(); j++) {
              maxImpact = std::max(maxImpact, scoreImpact(tfs[j], clamp(norms[j])));
            }
            chunk.impacts[block] = maxImpact;
          } else {
            chunk.impacts[block] = scoreImpact(maxTf, clamp(minNorm));
          }
        });
  }

  const Chunk& ensureGroup(int32_t g) const {
    assert(g >= 0 && g < groupCount);
    if (chunks[g] != nullptr) {
      return *chunks[g];
    }
    ensureGroupHeader(g);
    skipCount(SkipStats::impactL0GroupParses);
    auto* chunk = pool->make<Chunk>();
    chunk->blockCount = blockCountForGroup(g);
    chunk->lastDocs = pool->make_arr<int32_t>((size_t) chunk->blockCount);
    chunk->impacts = pool->make_arr<float>((size_t) chunk->blockCount);
    chunk->suffixWithin = pool->make_arr<float>((size_t) chunk->blockCount);
    chunk->maxTfs = pool->make_arr<int32_t>((size_t) chunk->blockCount);
    chunk->minNorms = pool->make_arr<int32_t>((size_t) chunk->blockCount);

    if (minMatchNorm != 0) {
      if (tfOne) readGroup<true, true>(g, *chunk);
      else readGroup<false, true>(g, *chunk);
    } else if (tfOne) readGroup<true>(g, *chunk);
    else readGroup<false>(g, *chunk);
    float running = 0.0f;
    for (int32_t i = chunk->blockCount - 1; i >= 0; i--) {
      running = std::max(running, chunk->impacts[i]);
      chunk->suffixWithin[i] = running;
    }
    chunks[g] = chunk;
    return *chunk;
  }

public:
  static inline bool forceEagerForTests = false;

  void build(MemPool& pool_, DocsEnumMeta& docsEnum_, const Similarity::TermScorer& simScorer_,
             float boost_, bool useFrontierBound_ = true, bool tfOne_ = false, uint8_t minMatchNorm_ = 0) {
    assert(!simScorer_.isFeature() || boost_ >= 0.0f);
    pool = &pool_;
    docsEnum = &docsEnum_;
    simScorer = &simScorer_;
    boost = boost_;
    tfOne = tfOne_;
    minMatchNorm = minMatchNorm_;
    useFrontierBound = useFrontierBound_;
    globalMax = 0.0f;
    count = docsEnum_.numImpactBlocks();
    groupCount = docsEnum_.numImpactGroups();
    lastSearch = {};
    headerlessLastDoc = -1;
    groupSuffixUpper = nullptr;
    unscoredGroups = groupCount;
    lazyGroupHeaders = useFrontierBound && docsEnum_.hasTermImpacts() && !forceEagerForTests;
    if (lazyGroupHeaders || (useFrontierBound && !docsEnum_.hasGroupTable())) {
      if (tfOne) {
        int32_t least = 256;
        docsEnum_.visitTermImpactFrontier([&](int32_t, int32_t norm) { least = std::min(least, norm); });
        if (least < 256) globalMax = scoreImpact(1, std::max(least, (int32_t)minMatchNorm));
      } else if (minMatchNorm) {
        docsEnum_.visitTermImpactFrontier([&](int32_t tf, int32_t norm) {
          globalMax = std::max(globalMax, scoreImpact(tf, std::max(norm, (int32_t)minMatchNorm)));
        });
      } else {
        docsEnum_.visitTermImpactFrontier([&](int32_t tf, int32_t norm) {
          globalMax = std::max(globalMax, scoreImpact(tf, norm));
        });
      }
    }
    if (groupCount == 0) return;

    groupUpper = pool->make_arr<float>((size_t) groupCount);
    groupMaxTfs = pool->make_arr<int32_t>((size_t) groupCount);
    groupMinNorms = pool->make_arr<int32_t>((size_t) groupCount);
    chunks = pool->make_arr<Chunk*>((size_t) groupCount);
    for (int32_t g = 0; g < groupCount; g++) {
      chunks[g] = nullptr;
      groupUpper[g] = -1.0f;
    }
    if (lazyGroupHeaders) return;

    for (int32_t g = 0; g < groupCount; g++) scoreGroup(g);
    if (useFrontierBound && !docsEnum_.hasGroupTable() && docsEnum_.hasTermImpacts()) {
      groupUpper[0] = globalMax; // The headerless group's frontier is the term frontier.
    }
    buildGroupSuffix();
    globalMax = groupSuffixUpper[0];
  }

  bool empty() const {
    return count == 0;
  }

  int32_t blockCount() const {
    return count;
  }

  int32_t numGroups() const {
    return groupCount;
  }

  float globalMaxImpact() const {
    return globalMax;
  }

  int32_t groupContainingFrom(int32_t fromGroup, int32_t target) const {
    if (groupCount == 0) {
      return 0;
    }
    if (target > lastSearch.afterDoc && target <= lastSearch.lastDoc) return lastSearch.group;
    if (!docsEnum->hasGroupTable()) return target <= groupLastDoc(0) ? 0 : 1;
    if (fromGroup < 0 || fromGroup > groupCount
        || (fromGroup > 0 && target <= docsEnum->groupLastDoc(fromGroup - 1))) {
      fromGroup = 0;
    }
    if (target > lastSearch.lastDoc) fromGroup = std::max(fromGroup, lastSearch.group + 1);
    int32_t group = docsEnum->groupContainingFrom(fromGroup, target);
    lastSearch = {group, group == 0 ? -1 : docsEnum->groupLastDoc(group - 1),
                  group == groupCount ? DocsEnumMeta::END : docsEnum->groupLastDoc(group)};
    return group;
  }

  int32_t groupLastDoc(int32_t group) const {
    assert(group >= 0 && group < groupCount);
    if (docsEnum->hasGroupTable()) return docsEnum->groupLastDoc(group);
    if (headerlessLastDoc < 0) headerlessLastDoc = docsEnum->groupLastDoc(0);
    return headerlessLastDoc;
  }

  bool groupParsed(int32_t group) const {
    assert(group >= 0 && group < groupCount);
    return chunks[group] != nullptr;
  }

  int32_t groupFirstBlock(int32_t group) const {
    assert(group >= 0 && group < groupCount);
    return group * GROUP;
  }

  int32_t groupLastBlock(int32_t group) const {
    assert(group >= 0 && group < groupCount);
    return group * GROUP + blockCountForGroup(group) - 1;
  }

  int32_t blockContainingInParsedGroup(int32_t group, int32_t target) const {
    assert(group >= 0 && group < groupCount);
    assert(chunks[group] != nullptr);
    const Chunk& chunk = *chunks[group];
    const int32_t* it = std::lower_bound(chunk.lastDocs, chunk.lastDocs + chunk.blockCount,
                                         target);
    return group * GROUP + (int32_t) (it - chunk.lastDocs);
  }

  int32_t parsedBlockLastDoc(int32_t block) const {
    assert(block >= 0 && block < count);
    int32_t group = block / GROUP;
    assert(chunks[group] != nullptr);
    return chunks[group]->lastDocs[block % GROUP];
  }

  float parsedBlockImpact(int32_t block) const {
    assert(block >= 0 && block < count);
    int32_t group = block / GROUP;
    assert(chunks[group] != nullptr);
    return chunks[group]->impacts[block % GROUP];
  }

  float maxGroupImpactFrom(int32_t group) const {
    assert(group >= 0 && group < groupCount);
    skipCount(SkipStats::impactGroupBoundCalls);
    skipCount(SkipStats::impactGroupBoundNoL0);
    return groupSuffixBound(group);
  }

  float maxGroupImpactInRange(int32_t fromGroup, int32_t toGroup) const {
    assert(fromGroup >= 0 && fromGroup <= toGroup && toGroup < groupCount);
    skipCount(SkipStats::impactGroupBoundCalls);
    skipCount(SkipStats::impactGroupBoundNoL0);
    if (toGroup == groupCount - 1 && unscoredGroups == 0) return groupSuffixBound(fromGroup);
    return maxParsedGroupUpper(fromGroup, toGroup);
  }

  int32_t lastDoc(int32_t block) const {
    assert(block >= 0 && block < count);
    const Chunk& chunk = ensureGroup(block / GROUP);
    return chunk.lastDocs[block % GROUP];
  }

  float impact(int32_t block) const {
    assert(block >= 0 && block < count);
    const Chunk& chunk = ensureGroup(block / GROUP);
    return chunk.impacts[block % GROUP];
  }

  float maxImpactFrom(int32_t block) const {
    assert(block >= 0 && block < count);
    int32_t g = block / GROUP;
    const Chunk& chunk = ensureGroup(g);
    float bound = chunk.suffixWithin[block % GROUP];
    if (g + 1 < groupCount) {
      bound = std::max(bound, groupSuffixBound(g + 1));
    }
    return bound;
  }

  // Max impact over blocks [fromBlock, toBlock], using parse-free group
  // bounds for fully covered middle groups (only the edge groups pay a parse).
  float maxImpactInRange(int32_t fromBlock, int32_t toBlock) const {
    assert(fromBlock >= 0 && fromBlock <= toBlock && toBlock < count);
    int32_t gFrom = fromBlock / GROUP;
    int32_t gTo = toBlock / GROUP;
    if (gFrom == gTo) {
      const Chunk& chunk = ensureGroup(gFrom);
      float bound = 0.0f;
      for (int32_t i = fromBlock % GROUP; i <= toBlock % GROUP; i++) {
        bound = std::max(bound, chunk.impacts[i]);
      }
      return bound;
    }
    const Chunk& head = ensureGroup(gFrom);
    float bound = head.suffixWithin[fromBlock % GROUP];
    if (gFrom + 1 < gTo) bound = std::max(bound, maxParsedGroupUpper(gFrom + 1, gTo - 1));
    const Chunk& tail = ensureGroup(gTo);
    for (int32_t i = 0; i <= toBlock % GROUP; i++) {
      bound = std::max(bound, tail.impacts[i]);
    }
    return bound;
  }

  // Raw score-independent envelope over blocks [fromBlock, toBlock]. Fully
  // covered middle groups use the L1 group frontier; edge groups use their
  // decoded L0 block corners. Sloppy phrases combine these once at the common
  // phrase scorer, avoiding unsafe sums of already-rounded float impacts.
  RawRange rawRangeInRange(int32_t fromBlock, int32_t toBlock) const {
    assert(fromBlock >= 0 && fromBlock <= toBlock && toBlock < count);
    int32_t gFrom = fromBlock / GROUP;
    int32_t gTo = toBlock / GROUP;
    ensureGroupHeader(gTo);
    RawRange range;
    auto addBlocks = [&](int32_t group, int32_t first, int32_t last) {
      const Chunk& chunk = ensureGroup(group);
      for (int32_t block = first; block <= last; block++) {
        int32_t i = block % GROUP;
        range.maxTf = std::max(range.maxTf, chunk.maxTfs[i]);
        range.minNorm = std::min(range.minNorm, chunk.minNorms[i]);
      }
    };
    if (gFrom == gTo) {
      addBlocks(gFrom, fromBlock, toBlock);
      return range;
    }
    addBlocks(gFrom, fromBlock, groupLastBlock(gFrom));
    for (int32_t g = gFrom + 1; g < gTo; g++) {
      ensureGroupHeader(g);
      range.maxTf = std::max(range.maxTf, groupMaxTfs[g]);
      range.minNorm = std::min(range.minNorm, groupMinNorms[g]);
    }
    addBlocks(gTo, groupFirstBlock(gTo), toBlock);
    return range;
  }

  // Max impact over blocks [fromBlock, toBlock] without materializing any
  // additional group. Parsed groups use their block impacts; unparsed groups
  // fall back to their group frontier bound.
  float maxImpactInRangeNoParse(int32_t fromBlock, int32_t toBlock) const {
    assert(fromBlock >= 0 && fromBlock <= toBlock && toBlock < count);
    int32_t gFrom = fromBlock / GROUP;
    int32_t gTo = toBlock / GROUP;
    float bound = 0.0f;
    bool usedGroupBound = false;
    for (int32_t g = gFrom; g <= gTo; g++) {
      int32_t first = std::max(fromBlock, groupFirstBlock(g));
      int32_t last = std::min(toBlock, groupLastBlock(g));
      if (chunks[g] == nullptr) {
        ensureGroupHeader(g);
        bound = std::max(bound, groupUpper[g]);
        usedGroupBound = true;
        continue;
      }
      const Chunk& chunk = *chunks[g];
      for (int32_t block = first; block <= last; block++) {
        bound = std::max(bound, chunk.impacts[block % GROUP]);
      }
    }
    if (usedGroupBound) {
      skipCount(SkipStats::impactGroupBoundCalls);
      skipCount(SkipStats::impactGroupBoundNoL0);
    }
    return bound;
  }

  // Tight block-granular bound over [fromBlock, toBlock]. This is the explicit
  // refinement path: every covering group may be parsed.
  float maxImpactInRangeParsed(int32_t fromBlock, int32_t toBlock) const {
    assert(fromBlock >= 0 && fromBlock <= toBlock && toBlock < count);
    int32_t gFrom = fromBlock / GROUP;
    int32_t gTo = toBlock / GROUP;
    ensureGroupHeader(gTo);
    float bound = 0.0f;
    for (int32_t g = gFrom; g <= gTo; g++) {
      const Chunk& chunk = ensureGroup(g);
      int32_t first = std::max(fromBlock, groupFirstBlock(g));
      int32_t last = std::min(toBlock, groupLastBlock(g));
      for (int32_t block = first; block <= last; block++) {
        bound = std::max(bound, chunk.impacts[block % GROUP]);
      }
    }
    return bound;
  }

  // First doc at or after `doc` that lies in a block whose bound reaches
  // minScore: hops non-competitive GROUPS on their frontier bounds without
  // parsing them, so a term-wide skip costs a group-table scan, not a
  // per-block walk (Lucene ImpactsDISI's getSkipUpTo shape).  Returns `doc`
  // itself when its own block competes (or lies past the impact data), and
  // DocsEnumMeta::END when nothing later can compete. lastDoc and impact certify
  // the competitive landing block; past the impact data they permanently
  // certify the remainder of the posting list. Monotone callers pass their
  // previous landing group as fromGroup to gallop instead of re-searching the
  // group table from the start.
  CompetitiveTarget firstCompetitiveTarget(int32_t doc, float minScore,
                                            int64_t& skippedBlocks,
                                            int32_t fromGroup = -1) const {
    if (globalMax < minScore) {
      skippedBlocks += count;
      return {DocsEnumMeta::END, DocsEnumMeta::END,
              std::numeric_limits<float>::infinity(), groupCount};
    }
    int32_t g = groupContainingFrom(fromGroup, doc);
    if (g >= groupCount) {
      return {doc, DocsEnumMeta::END, std::numeric_limits<float>::infinity(),
              groupCount};
    }
    for (;;) {
      ensureGroupHeader(g);
      if (groupUpper[g] >= minScore) {
        const Chunk& chunk = ensureGroup(g);
        const int32_t* bit =
            std::lower_bound(chunk.lastDocs, chunk.lastDocs + chunk.blockCount, doc);
        int32_t i = (int32_t) (bit - chunk.lastDocs);
        for (; i < chunk.blockCount; i++) {
          if (chunk.impacts[i] >= minScore) {
            int32_t blockStart = i == 0 ? (g == 0 ? 0 : groupLastDoc(g - 1) + 1)
                                        : chunk.lastDocs[i - 1] + 1;
            return {std::max(doc, blockStart), chunk.lastDocs[i],
                    chunk.impacts[i], g};
          }
          skippedBlocks++;
        }
      } else {
        skippedBlocks += blockCountForGroup(g);
      }
      if (g + 1 >= groupCount) {
        return {DocsEnumMeta::END, DocsEnumMeta::END,
                std::numeric_limits<float>::infinity(), groupCount};
      }
      doc = groupLastDoc(g) + 1;
      g++;
    }
  }

  // Index of the block containing target (the first block whose lastDoc >=
  // target); blockCount() when target is past the last block, or when the
  // index is empty.
  LUXIR_INLINE int32_t blockContaining(int32_t target) const {
    int32_t g = groupContainingFrom(-1, target);
    if (g >= groupCount) {
      return count;
    }
    const Chunk& chunk = ensureGroup(g);
    const int32_t* bit = std::lower_bound(chunk.lastDocs, chunk.lastDocs + chunk.blockCount, target);
    return g * GROUP + (int32_t) (bit - chunk.lastDocs);
  }

  // blockContaining with a resume hint for monotone callers (block-max hops,
  // window walks): gallop forward over the group table from `from`'s group.
  // A target behind the hinted block falls back to the full search.
  int32_t blockContainingFrom(int32_t from, int32_t target) const {
    if (from < 0 || from >= count) {
      return from >= count && from >= 0 ? count : blockContaining(target);
    }
    int32_t fromGroup = from / GROUP;
    int32_t hitGroup = groupContainingFrom(fromGroup, target);
    if (hitGroup >= groupCount) {
      return count;
    }
    const Chunk& chunk = ensureGroup(hitGroup);
    const int32_t* first = chunk.lastDocs;
    const int32_t* end = first + chunk.blockCount;
    int32_t blockInGroup = from % GROUP;
    const int32_t* bit = hitGroup == fromGroup && (blockInGroup == 0 || first[blockInGroup - 1] < target)
        ? screaming::gallopLowerBound(first + blockInGroup, end, target)
        : std::lower_bound(first, end, target);
    return hitGroup * GROUP + (int32_t) (bit - chunk.lastDocs);
  }
};

} // namespace luxir
