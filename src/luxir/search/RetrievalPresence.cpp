// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalOrdinalArrays.h"
#include "RetrievalFrontier.h"

#include "Collector.h"
#include "SearchRequest.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/util/Signal.h"

namespace luxir {

bool RetrievalBatch::cachedSparseNumericPoints(PostingsReader& reader, const DecodedFieldRecord& field) {
  const auto* number = field.numberColumn();
  auto bitmap = field.docsBitmap();
  return FieldType::isNumericColumn(field.type) && !(field.flags & FieldType::MULTI_VALUED) &&
      number && bitmap && field.docsWithField == field.numValues && field.numValues < reader.maxDoc() &&
      !field.endValueRanks() && (reader.core().isCached(bitmap) || reader.core().isCached(number->index()));
}

struct RetrievalBatch::SparsePresence {
  using Range = BitmapLocator::Range;
  using Bucket = BitmapLocator::Bucket;
  using Group = BitmapLocator::Group;

  struct Input {
    RetrievalBatch& batch;
    const PresenceInput& run;
    ReadPart part; // Original typed bitmap extent, used for all subranges.
    BitmapLocator locator;
    BitmapLocator::RankOrder order;
    uint32_t visited = 0; // Membership probes and emitted destinations.

    Input(RetrievalBatch& batch, const PresenceInput& run, ReadPart part)
        : batch(batch), run(run), part(part),
          locator(part.whole().extent().length(), run.reader.maxDoc(), run.field.docsWithField,
                  segmentReadContext(run.reader.core(), run.field, run.field.docsBitmap().location.filenum())) {
      if (!run.field.endValueRanks() && run.field.docsWithField != run.field.numValues) {
        segmentReadContext(run.reader.core(), run.field, run.field.docsBitmap().location.filenum())
            .invalid("invalid sparse bitmap dimensions");
      }
      if (!run.ranks.empty()) {
        const auto& last = run.ranks.back();
        order.doc = (uint32_t)run.docs[last.row].docId();
        order.rank = last.index;
      }
    }

    ReadRange range(Range range) const { return part.subrange(range.offset, range.bytes); }
    uint32_t doc(size_t i) const { return (uint32_t)run.docs[run.rows[i]].docId(); }
    void poll() { if (!(++visited & 127)) batch.checkCancelled(); }
    auto docs() { return [this](size_t i) { poll(); return doc(i); }; }
    auto emit() {
      return [this](size_t i, uint32_t rank) {
        poll();
        auto& ranks = run.ranks;
        // Size the first allocation from density, only once a row is present.
        if (ranks.empty()) {
          auto expected = (uint64_t)run.rows.size() * run.field.docsWithField / run.reader.maxDoc();
          if (expected > 1) ranks.reserve(expected);
        }
        ranks.push_back({run.rows[i], rank});
      };
    }

    void whole(ReadView view) {
      locator.visitBuckets(locator.tail().in(view), run.rows.size(), docs(), [&](Bucket bucket, size_t from, size_t to) {
        locator.visitContainer(bucket, bucket.extent.in(view), from, to, order, docs(), emit());
      });
    }

    size_t resident(bool wholeBitmap, auto&& tailRead, auto&& scratchRead) {
      auto tail = locator.tail();
      if (wholeBitmap) {
        auto view = scratchRead(Range{0, part.whole().extent().length()});
        if (!view) return 0;
        whole(*view);
        return run.rows.size();
      }
      auto directory = tailRead(tail);
      if (!directory) return 0;
      size_t pending = run.rows.size();
      locator.visitBuckets(*directory, run.rows.size(), docs(), [&](Bucket bucket, size_t first, size_t end) {
        if (pending != run.rows.size()) return;
        if (bucket.sparse()) {
          auto ids = scratchRead(bucket.ids());
          if (!ids) {
            pending = first;
            return;
          }
          locator.visitIds(bucket, *ids, first, end, order, docs(), emit());
        } else {
          auto container = scratchRead(bucket.extent);
          if (!container) {
            pending = first;
            return;
          }
          locator.visitContainer(bucket, *container, first, end, order, docs(), emit());
        }
      });
      return pending;
    }
  };

  struct BucketWork {
    Input* input;
    Bucket bucket;
    size_t first, end; // Positions in this run's sorted row permutation.
  };

  struct Tail {
    Input* input;
    bool whole; // One-chunk bitmap shortcut.
  };

  struct Piece {
    Input* input;
    Range range;
    size_t source = 0; // Index of the coalesced range assigned during planning.
  };

  struct Source {
    Input* input;
    Range range;
    std::optional<Frontier::Probe> read;
  };

  struct ContainerRead {
    const BucketWork* work;
    ReadView resident; // Successful optional whole-container probe.
    std::optional<Group> group; // Absent for a whole container or sparse IDs.
    size_t first, end;
    size_t piece; // First piece, followed by the words for a dense rank group.
  };

  RetrievalBatch& batch;
  bool limited;
  bool reuseHeld = false; // Reuse inherited coverage for the DIRECT array membership stage.
  std::pmr::vector<BucketWork> buckets; // Copied descriptors, with no views to the directory.

  explicit SparsePresence(RetrievalBatch& batch)
      : batch(batch), limited(batch.req.hasReadPinLimit()), buckets(&batch.scratch) {}

  // A refused piece is retried only after its round has released all coverage.
  void copy(Input& input, Range range, std::span<char> output, std::exception_ptr refusal = {}) {
    batch.checkCancelled();
    if (!refusal) {
      Frontier reads(batch.req.readScope, batch.scratch);
      auto slot = reads.require(input.range(range));
      refusal = batch.settle(reads, nullptr, true);
      if (!refusal) {
        auto view = reads.view(slot);
        auto typed = input.range(range);
        Signal::emit("retrievalNumericView", &batch.req, &typed);
        std::ranges::copy(view, output.begin());
        return;
      }
    }
    if (range.bytes <= 1) std::rethrow_exception(refusal);
    auto mid = range.bytes / 2;
    copy(input, {range.offset, mid}, output.first(mid));
    copy(input, {range.offset + mid, range.bytes - mid}, output.subspan(mid));
  }

  void directory(Input& input, ReadView view) {
    input.locator.visitBuckets(view, input.run.rows.size(), input.docs(), [&](Bucket bucket, size_t from, size_t to) {
      buckets.push_back({&input, bucket, from, to});
    });
  }

  std::exception_ptr readTails(std::span<const Tail> tails, ReadScope& scope) {
    batch.checkCancelled();
    Frontier reads(scope, batch.scratch);
    ReadScopeAccess pins(scope);
    std::pmr::vector<Frontier::Probe> views(&batch.scratch);
    auto range = [](const Tail& tail) {
      return tail.whole ? tail.input->part.whole() : tail.input->range(tail.input->locator.tail());
    };
    for (const auto& tail : tails) {
      auto part = range(tail);
      if (reuseHeld && limited) views.emplace_back(pins.tryHeld(part), reads, part);
      else views.emplace_back(pins, reads, part, !limited);
    }
    if (auto refusal = batch.settle(reads, nullptr, limited)) return refusal;
    for (size_t i = 0; i < tails.size(); ++i) {
      auto typed = range(tails[i]);
      Signal::emit("retrievalNumericView", &batch.req, &typed);
      auto view = views[i].view(reads);
      if (tails[i].whole) tails[i].input->whole(view);
      else directory(*tails[i].input, view);
    }
    return {};
  }

  void tails(std::span<const Tail> work, ReadScope& scope) {
    if (auto refusal = readTails(work, scope)) {
      if (work.size() > 1) {
        auto mid = work.size() / 2;
        tails(work.first(mid), scope);
        tails(work.subspan(mid), scope);
      } else {
        auto& input = *work.front().input;
        if (work.front().whole) {
          const Tail narrow{&input, false};
          tails(std::span(&narrow, 1), scope);
        } else {
          auto range = input.locator.tail();
          std::pmr::vector<char> bytes((size_t)range.bytes, &batch.scratch);
          copy(input, range, bytes, refusal);
          directory(input, bytes);
        }
      }
    }
  }

  // Coalesce only overlapping or adjacent declared bytes of the same bitmap.
  // Decode in bucket and doc order even when the requests were reordered by offset.
  std::pmr::vector<Source> coalesce(std::span<Piece> pieces) {
    std::pmr::vector<Piece*> ordered(&batch.scratch);
    ordered.reserve(pieces.size());
    for (auto& piece : pieces) ordered.push_back(&piece);
    std::ranges::sort(ordered, {}, [](const Piece* p) { return std::pair((uintptr_t)p->input, p->range.offset); });
    std::pmr::vector<Source> sources(&batch.scratch);
    for (auto* piece : ordered) {
      auto range = piece->range;
      if (!sources.empty() && sources.back().input == piece->input &&
          range.offset <= sources.back().range.offset + sources.back().range.bytes) {
        auto& merged = sources.back().range;
        merged.bytes = std::max(merged.bytes, range.offset + range.bytes - merged.offset);
      } else {
        sources.push_back({piece->input, range, {}});
      }
      piece->source = sources.size() - 1;
    }
    return sources;
  }

  std::exception_ptr readContainers(std::span<const BucketWork> work, ReadScope& scope) {
    batch.checkCancelled();
    Frontier reads(scope, batch.scratch);
    ReadScopeAccess pins(scope);
    std::pmr::vector<Piece> pieces(&batch.scratch);
    std::pmr::vector<ContainerRead> decode(&batch.scratch);
    for (const auto& item : work) {
      auto& input = *item.input;
      if (item.bucket.sparse()) {
        decode.push_back({&item, {}, {}, item.first, item.end, pieces.size()});
        pieces.push_back({&input, item.bucket.ids()});
        continue;
      }
      // Finite requests use unadopted rounds and start with the narrow plan.
      if (!limited) {
        auto range = input.range(item.bucket.extent);
        if (auto resident = pins.tryPin(range)) {
          Signal::emit("retrievalNumericView", &batch.req, &range);
          decode.push_back({&item, *resident, {}, item.first, item.end, 0});
          continue;
        }
      }
      input.locator.visitGroups(item.bucket, item.first, item.end, input.docs(),
          [&](Group group, size_t first, size_t end) {
        decode.push_back({&item, {}, group, first, end, pieces.size()});
        pieces.push_back({&input, group.checkpoint});
        pieces.push_back({&input, group.words});
      });
    }
    auto sources = coalesce(pieces);
    for (auto& source : sources) {
      auto part = source.input->range(source.range);
      if (reuseHeld && limited) source.read.emplace(pins.tryHeld(part), reads, part);
      else source.read.emplace(pins, reads, part, !limited);
    }
    if (auto refusal = batch.settle(reads, nullptr, limited)) return refusal;
    for (const auto& source : sources) {
      auto range = source.input->range(source.range);
      Signal::emit("retrievalNumericView", &batch.req, &range);
    }
    auto view = [&](size_t i) {
      const auto& piece = pieces[i];
      const auto& source = sources[piece.source];
      return source.read->view(reads).subspan(piece.range.offset - source.range.offset, piece.range.bytes);
    };
    for (const auto& item : decode) {
      auto& input = *item.work->input;
      const auto& bucket = item.work->bucket;
      if (!item.resident.empty()) {
        input.locator.visitContainer(bucket, item.resident, item.first, item.end, input.order, input.docs(), input.emit());
      } else if (item.group) {
        input.locator.visitDense(bucket, *item.group, view(item.piece), view(item.piece + 1),
                                 item.first, item.end, input.order, input.docs(), input.emit());
      } else {
        input.locator.visitIds(bucket, view(item.piece), item.first, item.end, input.order, input.docs(), input.emit());
      }
    }
    return {};
  }

  void containers(std::span<const BucketWork> work, ReadScope& scope) {
    if (work.empty() || !readContainers(work, scope)) return;
    if (work.size() > 1) {
      auto mid = work.size() / 2;
      containers(work.first(mid), scope);
      containers(work.subspan(mid), scope);
      return;
    }
    const auto& item = work.front();
    auto& input = *item.input;
    if (item.bucket.sparse()) {
      auto range = item.bucket.ids();
      std::pmr::vector<char> bytes((size_t)range.bytes, &batch.scratch);
      copy(input, range, bytes);
      input.locator.visitIds(item.bucket, bytes, item.first, item.end, input.order, input.docs(), input.emit());
    } else {
      input.locator.visitGroups(item.bucket, item.first, item.end, input.docs(), [&](Group group, size_t from, size_t to) {
        std::array<char, sizeof(uint16_t)> checkpoint;
        std::array<char, (1 << screaming::BitSet::RANK_INDEX_SHIFT) * sizeof(uint64_t)> words;
        auto used = std::span(words).first(group.words.bytes);
        copy(input, group.checkpoint, checkpoint);
        copy(input, group.words, used);
        input.locator.visitDense(item.bucket, group, checkpoint, used, from, to, input.order, input.docs(), input.emit());
      });
    }
  }

  template<class Item, class Range, class Visit>
  void boundedStage(std::span<const Item> items, Range range, Visit visit) {
    while (!items.empty()) {
      ArrayReadBudget budget(batch.scratch);
      size_t count = 0;
      while (count < items.size() && budget.take(range(items[count]), count == 0)) {
        if (!(++count & 127)) batch.checkCancelled();
      }
      auto scope = batch.req.makeReadScope();
      visit(items.first(count), limited ? batch.req.readScope : scope);
      items = items.subspan(count);
    }
  }

  void run(std::span<const Tail> work, bool bounded) {
    if (bounded) {
      reuseHeld = true;
      boundedStage(work, [](const Tail& tail) {
        return tail.whole ? tail.input->part.whole() : tail.input->range(tail.input->locator.tail());
      }, [&](auto group, auto& scope) { tails(group, scope); });
      batch.checkCancelled();
      boundedStage(std::span<const BucketWork>(buckets), [](const BucketWork& item) {
        return item.input->range(item.bucket.sparse() ? item.bucket.ids() : item.bucket.extent);
      }, [&](auto group, auto& scope) { containers(group, scope); });
      batch.checkCancelled();
      return;
    }
    {
      auto scope = batch.req.makeReadScope();
      tails(work, limited ? batch.req.readScope : scope);
    }
    batch.checkCancelled();
    {
      auto scope = batch.req.makeReadScope();
      containers(buckets, limited ? batch.req.readScope : scope);
    }
    batch.checkCancelled();
  }
};

bool RetrievalBatch::readSparsePresenceWhole(ReadScopeAccess& pins, ReadPart part, const PresenceInput& input) {
  auto range = part.whole();
  auto view = pins.tryPin(range);
  if (!view) return false;
  Signal::emit("retrievalNumericView", &req, &range);
  SparsePresence::Input(*this, input, part).whole(*view);
  return true;
}

size_t RetrievalBatch::readSparsePresenceLocal(ReadPart part, ReadScopeAccess::ItemRead& item,
                                                const PresenceInput& input) {
  SparsePresence::Input presence(*this, input, part);
  ReadScopeAccess pins(req.readScope);
  ReadScopeAccess::ScopedPin directory, container;
  auto probe = [&]<bool Directory>(ReadScopeAccess::ScopedPin& pin, BitmapLocator::Range range) -> std::optional<ReadView> {
    auto* bytes = item.tryBindScoped<Directory>(pins, pin, part, range.offset, range.bytes);
    if (!bytes) return {};
    if (Signal::observed()) {
      auto typed = presence.range(range);
      Signal::emit("retrievalNumericView", &req, &typed);
    }
    return ReadView(bytes, range.bytes);
  };
  return presence.resident(ReadScopeAccess::fitsOneChunk(part.whole()),
      [&](auto range) { return probe.template operator()<true>(directory, range); },
      [&](auto range) {
        container.reset();
        return probe.template operator()<false>(container, range);
      });
}

RetrievalBatch::OrdinalPresence RetrievalBatch::ordinalPresence(PostingsReader& reader,
    const DecodedFieldRecord& field, std::span<const uint32_t> rows, std::span<const segdoc> docs) {
  OrdinalPresence presence{RankedRows(&scratch), 0};
  if (!req.hasReadPinLimit()) {
    ReadScopeAccess pins(req.readScope);
    auto part = reader.core().part(field.docsBitmap(), PartKind::DOCS_BITMAP);
    ReadScopeAccess::ItemRead item;
    if (!part.directlyMapped()) item.open(pins, part.whole().file());
    presence.consumed = readSparsePresenceLocal(part, item, {reader, field, rows, docs, presence.ranked});
  }
  checkCancelled();
  return presence;
}

void RetrievalBatch::resolveSparsePresence(std::span<const PresenceInput> runs, bool bounded) {
  std::pmr::vector<SparsePresence::Input> inputs(&scratch);
  std::pmr::vector<SparsePresence::Tail> tails(&scratch);
  inputs.reserve(runs.size());
  tails.reserve(runs.size());
  for (const auto& run : runs) {
    auto part = run.reader.core().part(run.field.docsBitmap(), PartKind::DOCS_BITMAP);
    auto& input = inputs.emplace_back(*this, run, part);
    tails.push_back({&input, ReadScopeAccess::fitsOneChunk(part.whole())});
  }
  SparsePresence(*this).run(tails, bounded);
}

} // namespace luxir
