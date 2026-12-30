// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

namespace luxir {

struct SynonymEntry {
  std::vector<std::string> from;
  std::vector<std::string> to = {};  // empty if those of `from` stand for each other
  double weight = 1.0;
};

struct SynonymMatch {
  int32_t group;
  int32_t first;
  int32_t end;  // exclusive place
  size_t entry;
  size_t side;  // source ordinal in the entry's from list

  auto operator<=>(const SynonymMatch&) const = default;
};

class Synonyms {
  std::vector<SynonymEntry> entries;
  uint64_t hash;

public:
  struct Term {
    std::string form;
    int32_t position;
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
    friend class Synonyms;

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

  public:
    // Words in place order, from the original reading of one group.
    void match(int32_t group, std::span<const Word> words, std::vector<SynonymMatch>& out) const;
  };

  explicit Synonyms(std::vector<SynonymEntry> entries);
  std::span<const SynonymEntry> getEntries() const { return entries; }
  uint64_t identity() const { return hash; }

  // The reader returns an empty sequence for a side without a usable reading.
  Compiled compile(std::function_ref<std::vector<Term>(std::string_view)> readSource) const;
};

} // namespace luxir
