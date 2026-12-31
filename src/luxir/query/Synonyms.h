// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include "luxir/store/StorageMemory.h"

namespace luxir {

namespace api { struct SynonymEntry; }
enum class TermPolicy;

struct SynonymEntry {
  std::vector<std::string> from;
  std::vector<std::string> to = {};  // empty if those of `from` stand for each other
  double weight = 1.0;

  bool operator==(const SynonymEntry&) const = default;
};

struct SynonymMatch {
  int32_t group;
  int32_t first;
  int32_t end;  // exclusive place
  size_t entry;
  size_t side;  // source ordinal in the entry's from list
  size_t part = 0;

  auto operator<=>(const SynonymMatch&) const = default;
};

class SynonymSet {
  std::vector<SynonymEntry> entries;
  uint64_t hash;

public:
  struct Term {
    std::string form;
    int32_t position;
  };

  struct Analysis {
    uint64_t fingerprint;
    TermPolicy longTerms;
    bool text;
    uint64_t unversioned = 0;

    auto operator<=>(const Analysis&) const = default;
  };

  struct Word {
    std::string_view form;  // empty for a word that a source cannot use
    int32_t position;
    int32_t first;
    int32_t end;
    int32_t run;
  };

  // The trie for one analysis. Each terminal refers back to a side of the
  // original entry, so a list of equal sides is stored once.
  class Compiled {
    friend class SynonymSet;

    struct ArcView {
      size_t from;
      int32_t gap;
      std::string_view form;

      bool operator==(const ArcView&) const = default;
    };
    struct Arc {
      size_t from;
      int32_t gap;
      std::string form;

      operator ArcView() const { return {from, gap, form}; }
    };
    struct ArcHash {
      using is_transparent = void;
      size_t operator()(ArcView arc) const;
    };
    struct ArcEqual {
      using is_transparent = void;
      bool operator()(ArcView a, ArcView b) const { return a == b; }
    };
    struct Side {
      size_t entry;
      size_t side;
    };

    boost::unordered_flat_map<Arc, size_t, ArcHash, ArcEqual> arcs;
    std::vector<std::vector<Side>> terminals{1};

    size_t estimatedBytes() const;

  public:
    // Words in place order, from the original reading of one group.
    void match(int32_t group, std::span<const Word> words, std::vector<SynonymMatch>& out, size_t part) const;
  };

  using Read = std::function_ref<std::vector<Term>(std::string_view)>;

private:
  mutable std::mutex mutex;
  mutable std::map<Analysis, Compiled> sources;
  mutable std::map<std::pair<Analysis, std::string_view>, std::vector<Term>> targets;
  mutable size_t bytes = 0;
  mutable StorageCharge charge;

  Compiled compile(Read readSource) const;

public:
  explicit SynonymSet(std::vector<SynonymEntry> entries, size_t firstEntry = 0);
  std::span<const SynonymEntry> getEntries() const { return entries; }
  uint64_t identity() const { return hash; }
  bool sameEntries(const SynonymSet& other) const { return hash == other.hash && entries == other.entries; }
  void account(const std::shared_ptr<StorageMemory>& memory) const;

  // Cached values are immutable and retained with this set. Readers need not
  // keep the cache lock while using a returned value.
  const Compiled& source(Analysis analysis, Read readSource) const;
  // The side belongs to an entry in this set.
  std::span<const Term> target(Analysis analysis, const std::string& side, Read readTarget) const;

  static SynonymEntry readEntry(const api::SynonymEntry& entry, size_t ordinal);
};

class Synonyms {
public:
  struct Part {
    std::shared_ptr<const SynonymSet> set;
    std::string_view name = {};
    size_t firstEntry = 0;  // inline part's first index in the request array
  };

private:
  std::vector<Part> parts;
  uint64_t hash = 0;

public:
  using Word = SynonymSet::Word;
  using Term = SynonymSet::Term;

  explicit Synonyms(std::vector<SynonymEntry> entries);
  explicit Synonyms(std::vector<Part> parts);
  std::span<const Part> getParts() const { return parts; }
  uint64_t identity() const { return hash; }

  void match(SynonymSet::Analysis analysis, SynonymSet::Read readSource, int32_t group,
             std::span<const Word> words, std::vector<SynonymMatch>& out) const;
};

} // namespace luxir
