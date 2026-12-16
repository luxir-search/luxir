// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <span>
#include <vector>

#include "TermsEnum.h"

namespace luxir {

// Detached navigation for docs-only membership. All ranges are term-relative.
class DocsGroupEntries {
public:
  struct Range {
    uint64_t offset;
    uint64_t length;
  };

  class Group {
    friend class DocsGroupEntries;
    enum class Layout : uint8_t { BLOCKS, TAIL, PULSE };

    Range range;
    int32_t firstPossible;
    int32_t lastPossible;
    int32_t count;
    Layout layout;
    bool freqs;

    Group(Range range, int32_t first, int32_t last, int32_t count, Layout layout, bool freqs)
        : range(range), firstPossible(first), lastPossible(last), count(count), layout(layout), freqs(freqs) {}

  public:
    Range bodyRange() const noexcept { return range; }
    int32_t docCount() const noexcept { return count; }

    // Writes unique matches for sorted targets into a separate output span of at
    // least min(docCount(), targets.size()) elements. Discard output on failure.
    size_t visit(ReadView body, std::span<const int32_t> targets, std::span<int32_t> matches) const;
  };

  struct Landing {
    Group group;
    std::span<const int32_t> targets; // Borrows the caller's target list.
  };

private:
  std::vector<char> rows; // Validated fixed rows, with no reference to the source view.
  uint64_t bodyEnd;
  int32_t df;
  int32_t maxDoc;
  int32_t pulsedDoc;
  uint8_t width;
  bool freqs;

  const char* row(int32_t group) const { return rows.data() + (size_t) group * width; }
  int32_t lastDoc(int32_t group) const;
  Group group(int32_t ordinal, int32_t groups) const;

public:
  // A missing range means a headerless tail or a pulse. Supply empty rows for either.
  static std::optional<Range> entryRange(const TermsEnum::PostingsFacts& facts, int32_t maxDoc);
  DocsGroupEntries(const TermsEnum::PostingsFacts& facts, int32_t maxDoc, ReadView entries);

  // Start from zero for a new sorted stream. from is the current group ordinal.
  // Advances targets past the returned landing or empties them when none remain.
  std::optional<Landing> next(std::span<const int32_t>& targets, int32_t& from) const;
};

} // namespace luxir
