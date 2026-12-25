// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalFrontier.h"

#include "Collector.h"
#include "SearchRequest.h"
#include "luxir/codec/NumColumnPoints.h"
#include "luxir/util/Signal.h"
#include "luxir/util/screaming.h"

namespace luxir {

struct RetrievalBatch::NumericRun {
  PostingsReader& reader;
  const DecodedFieldRecord& field;
  std::span<const uint32_t> rows; // Sorted by doc ID with indexes into the output.
  std::span<const segdoc> docs;
  NumericOutput output;

  ReadPart descriptorPart() const {
    auto index = field.numberColumn()->index();
    auto bytes = NumColumnFormat::descriptorBytes(field.numValues);
    if (bytes > index.bytes || index.location.offset() % alignof(NumBlockInfo)) {
      segmentReadContext(reader.core(), field, index.location.filenum()).invalid("invalid numeric descriptor table");
    }
    return reader.core().part(index.subSlice(0, bytes), PartKind::COLUMN_INDEX);
  }

  ReadRange descriptorRange() const { return descriptorPart().whole(); }

  std::span<const NumBlockInfo> descriptors(ReadView view) const {
    auto index = field.numberColumn()->index();
    auto bytes = NumColumnFormat::descriptorBytes(field.numValues);
    if (view.size() != bytes || (uintptr_t)view.data() % alignof(NumBlockInfo)) {
      segmentReadContext(reader.core(), field, index.location.filenum()).invalid("invalid numeric descriptor view");
    }
    return {(const NumBlockInfo*)view.data(), (size_t)(bytes / sizeof(NumBlockInfo))};
  }

  size_t size() const { return rows.size(); }
  uint32_t row(size_t i) const { return rows[i]; }
  uint32_t rank(size_t i) const { return (uint32_t)docs[rows[i]].docId(); }
  decltype(auto) withInput(auto&& use) const { return use(*this); }

  void copyWindow(this const auto& run, const NumericPointBlock& block, const LinearPack::Window& window,
                  size_t first, size_t end, ReadView bytes, auto&& write) {
    run.withInput([&](const auto& input) {
      block.decode(bytes, window, [&](auto decode) {
        uint32_t lastRank = UINT32_MAX;
        int64_t value = 0;
        for (size_t i = first; i < end; ++i) {
          uint32_t rank = input.rank(i) % NumColumnFormat::BLOCK_SIZE;
          if (rank != lastRank) {
            value = decode(rank);
            lastRank = rank;
          }
          write(input.row(i), value);
        }
      });
    });
  }

  template<class Run>
  struct Values {
    const Run& run;
    NumericPointBlock block;
    LinearPack::Window window;
    size_t first, end; // Positions in the sorted row permutation.
    ReadRange range;

    std::optional<std::array<Values, 2>> split() const {
      return run.withInput([&](const auto& input) -> std::optional<std::array<Values, 2>> {
        auto rank = [&](int64_t at) { return input.rank((size_t)at); };
        auto middle = input.rank(first + (end - first) / 2);
        auto boundary = (size_t)screaming::gallopLowerBound((int64_t)first, (int64_t)end,
            middle == input.rank(first) ? middle + 1 : middle, rank);
        if (boundary == end) return {};

        auto subwindow = [&](size_t from, size_t to) {
          constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;
          auto part = ReadPart(range.file(), range.extent().offset(), range.extent().length(), range.kind());
          auto sub = block.window(input.rank(from) % blockSize, input.rank(to - 1) % blockSize + 1);
          return Values{run, block, sub, from, to, part.subrange(sub.offset - window.offset, sub.bytes)};
        };
        auto halves = std::array{subwindow(first, boundary), subwindow(boundary, end)};
        // A half that keeps this window's bytes would be refused as it was.
        for (const auto& half : halves) {
          if (!block.narrows(half.window, window)) return {};
        }
        return halves;
      });
    }

    void copy(ReadView bytes, auto&& write) const {
      run.copyWindow(block, window, first, end, bytes, write);
    }
  };

  void visitBlocks(ReadView view, const auto& input, auto&& visit) const {
    auto table = descriptors(view);
    auto slice = field.numberColumn()->blocks();
    auto context = segmentReadContext(reader.core(), field, slice.location.filenum());
    constexpr uint32_t blockSize = NumColumnFormat::BLOCK_SIZE;
    for (size_t first = 0; first < input.size();) {
      uint32_t start = input.rank(first);
      uint32_t block = start / blockSize;
      if (block >= table.size() || start >= (uint64_t)field.numValues) context.invalid("numeric rank outside column");
      uint32_t base = block * blockSize;
      uint32_t count = (uint32_t)std::min<int64_t>(blockSize, field.numValues - base);
      size_t end = (size_t)screaming::gallopLowerBound((int64_t)first + 1, (int64_t)input.size(), base + blockSize,
          [&](int64_t i) { return input.rank((size_t)i); });
      if (input.rank(end - 1) >= base + count) context.invalid("numeric rank outside block");
      NumericPointBlock locator(table[block], count, slice.bytes, context);
      if (!visit(first, end, base, locator)) return;
      first = end;
    }
  }

  template<bool WithRange = true>
  size_t walk(this const auto& run, ReadView view, auto&& visit) {
    using Run = std::remove_cvref_t<decltype(run)>;
    return run.withInput([&](const auto& input) {
      auto part = run.reader.core().part(run.field.numberColumn()->blocks(), PartKind::COLUMN);
      size_t unfilled = input.size();
      run.visitBlocks(view, input, [&](size_t first, size_t end, uint32_t base, const NumericPointBlock& locator) {
        for (size_t at = first; at < end;) {
          uint32_t from = input.rank(at) - base;
          uint32_t to = from + 1;
          size_t next = at + 1;
          for (; next < end; ++next) {
            uint32_t target = input.rank(next) - base;
            if (!locator.touches(to, target)) break;
            to = target + 1;
          }
          auto window = locator.window(from, to);
          auto accepted = [&] {
            if constexpr (WithRange) {
              auto range = part.subrange(locator.payloadOffset() + window.offset, window.bytes);
              return visit(Values<Run>{run, locator, window, at, next, range}, part);
            } else {
              return visit(locator, window, at, next, part);
            }
          }();
          if (!accepted) {
            unfilled = at;
            return false;
          }
          at = next;
        }
        return true;
      });
      return unfilled;
    });
  }
  size_t readLocal(this const auto& run, RetrievalBatch& batch, const void* writer,
                   NumericWriter write, auto&& openItem);

};

struct RetrievalBatch::NumericState {
  struct RankedInput {
    std::span<const RankedRow> rows;
    size_t size() const { return rows.size(); }
    uint32_t row(size_t i) const { return rows[i].row; }
    uint32_t rank(size_t i) const { return rows[i].index; }
  };

  struct RankedRun : NumericRun {
    std::span<const RankedRow> ranked;

    decltype(auto) withInput(auto&& use) const { return use(RankedInput{ranked}); }
  };

  struct Run : NumericRun {
    RankedRows ranked; // Copied presence ranks, empty for dense or unresolved sparse input.

    decltype(auto) withInput(auto&& use) const {
      if (ranked.empty()) return NumericRun::withInput(use);
      return use(RankedInput{ranked});
    }
  };

  std::pmr::vector<Run> runs;
  std::pmr::vector<ArrayNumericInput> arrays;
  explicit NumericState(std::pmr::memory_resource* memory) : runs(memory), arrays(memory) {}
};

void RetrievalBatch::DeleteNumeric::operator()(NumericState* state) const noexcept { delete state; }

bool RetrievalBatch::cachedNumericPoints(PostingsReader& reader, const DecodedFieldRecord& field) {
  const auto* number = field.numberColumn();
  return FieldType::isInt64Column(field.type) && !(field.flags & FieldType::MULTI_VALUED) &&
      number && field.docsWithField == field.numValues && field.numValues == reader.maxDoc() &&
      !field.docsBitmap() && !field.endValueRanks() && reader.core().isCached(number->index());
}

size_t RetrievalBatch::NumericRun::readLocal(this const auto& run, RetrievalBatch& batch,
                                              const void* writer, NumericWriter write, auto&& openItem) {
  using Run = std::remove_cvref_t<decltype(run)>;
  batch.checkCancelled();
  auto tablePart = run.descriptorPart();
  auto table = tablePart.whole();
  auto walk = [&](ReadView descriptors, auto&& bind) {
    Signal::emit("retrievalNumericView", &batch.req, &table);
    auto consume = [&](const NumericPointBlock& block, const LinearPack::Window& window,
                       size_t first, size_t end, const ReadPart& part, auto&& readRange) {
      batch.checkCancelled();
      ReadView values;
      auto start = block.payloadOffset() + window.offset;
      if (window.bytes) {
        auto* data = bind(part, start, window.bytes, readRange);
        if (!data) return false;
        values = ReadView(data, window.bytes);
        if (Signal::observed()) {
          auto range = readRange(start, window.bytes);
          Signal::emit("retrievalNumericView", &batch.req, &range);
        }
      }
      if constexpr (!std::is_same_v<Run, NumericRun>) batch.checkCancelled();
      run.copyWindow(block, window, first, end, values,
                     [&](uint32_t row, int64_t value) { write(writer, row, value); });
      return true;
    };
    if constexpr (std::is_same_v<Run, NumericRun>) {
      return run.walk(descriptors, [&](const Values<Run>& item, const ReadPart& part) {
        return consume(item.block, item.window, item.first, item.end, part,
                       [&](uint64_t, uint64_t) { return item.range; });
      });
    } else {
      return run.template walk<false>(descriptors, [&](const NumericPointBlock& block, const LinearPack::Window& window,
                                                       size_t first, size_t end, const ReadPart& part) {
        return consume(block, window, first, end, part,
                       [&](uint64_t start, uint64_t bytes) { return part.subrange(start, bytes); });
      });
    }
  };
  auto withOrdinaryTable = [&](auto&& bind) -> size_t {
    auto scope = batch.req.makeReadScope();
    ReadScopeAccess pins(scope);
    auto view = pins.tryPin(table);
    if (!view) return 0;
    return walk(*view, [&](const ReadPart& part, uint64_t start, uint64_t bytes, auto&& readRange) {
      return bind(pins, part, start, bytes, readRange);
    });
  };

  ReadScopeAccess pins(batch.req.readScope);
  decltype(auto) itemRead = openItem(pins, table.file());
  if (!itemRead) {
    return withOrdinaryTable([](ReadScopeAccess& ordinary, const ReadPart&, uint64_t start, uint64_t bytes, auto&& readRange) {
      auto view = ordinary.tryPin(readRange(start, bytes));
      return view ? view->data() : nullptr;
    });
  }

  auto bindValue = [&](const ReadPart& part, uint64_t start, uint64_t bytes, auto&&) {
    return itemRead.tryBindScratch(part, start, bytes);
  };
  if (!ReadScopeAccess::ItemRead::fitsSlot(table)) {
    return withOrdinaryTable([&](ReadScopeAccess&, const ReadPart& part, uint64_t start, uint64_t bytes, auto&& readRange) {
      return bindValue(part, start, bytes, readRange);
    });
  }
  auto bytes = table.extent().length();
  auto* data = itemRead.tryBindCurrent(tablePart, 0, bytes);
  return data ? walk(ReadView(data, bytes), bindValue) : 0;
}

size_t RetrievalBatch::readNumericLocal(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, const void* writer, NumericWriter write) {
  NumericRun run{reader, field, rows, docs, {}};
  return run.readLocal(*this, writer, write, [](ReadScopeAccess& pins, InputFile& file) {
    return ReadScopeAccess::ItemRead(pins, file, 2);
  });
}

size_t RetrievalBatch::readSparseNumeric(const PresenceInput& input,
                                          const void* writer, NumericWriter write) try {
  checkCancelled();
  if (req.hasReadPinLimit() || input.rows.empty()) return 0;
  ReadScopeAccess pins(req.readScope);
  auto& core = input.reader.core();
  auto bitmap = core.part(input.field.docsBitmap(), PartKind::DOCS_BITMAP);
  auto& bitmapFile = bitmap.whole().file();
  std::optional<ReadScopeAccess::ItemRead> item;
  size_t pending = input.rows.size();
  bool directBitmap = bitmap.directlyMapped();
  bool headroomBitmap = !directBitmap && pins.owner(bitmapFile).headroom();
  if (directBitmap || headroomBitmap) {
    if (!readSparsePresenceWhole(pins, bitmap, input)) return 0;
  } else {
    item.emplace(pins, bitmapFile, 2);
    pending = readSparsePresenceLocal(bitmap, *item, input);
  }
  checkCancelled();
  if (pending < input.rows.size() || input.ranks.empty()) return pending;

  const auto& number = *input.field.numberColumn();
  auto index = core.part(number.index(), PartKind::COLUMN_INDEX);
  auto indexRange = index.whole();
  if (&indexRange.file() != &bitmapFile) item.reset();
  else if (item) item->reset();
  if (!index.directlyMapped() && !pins.owner(indexRange.file()).headroom()) {
    if (headroomBitmap) return pending;
    NumericState::RankedRun run{{input.reader, input.field, input.rows, input.docs, {}}, input.ranks};
    auto unfilled = run.readLocal(*this, writer, write, [&](ReadScopeAccess&, InputFile& file) -> ReadScopeAccess::ItemRead& {
      if (!item) item.emplace(pins, file, 2);
      return *item;
    });
    checkCancelled();
    input.ranks.erase(input.ranks.begin(), input.ranks.begin() + unfilled);
    return pending;
  }

  auto probe = [&](const ReadRange& range) {
    auto view = pins.tryPin(range);
    if (view && Signal::observed()) {
      auto typed = range;
      Signal::emit("retrievalNumericView", &req, &typed);
    }
    return view;
  };
  auto values = probe(core.part(number.blocks(), PartKind::COLUMN).whole());
  if (!values) return pending;
  auto directory = probe(indexRange);
  if (!directory) return pending;

  NumericRun run{input.reader, input.field, input.rows, input.docs, {}};
  auto table = run.descriptorRange();
  auto ranks = NumericState::RankedInput{input.ranks};
  run.visitBlocks(directory->first(table.extent().length()), ranks, [](auto...) { return true; });
  NumColumn column(values->data(), directory->data(), input.field.numValues);
  NumColumn::Bulk bulk(column);
  checkCancelled();
  for (auto [row, rank] : input.ranks) write(writer, row, bulk.valueAt(rank));
  input.ranks.clear();
  return pending;
} catch (...) { rethrowStorageReadError(); }

RetrievalBatch::NumericSource RetrievalBatch::numericSource(PostingsReader& reader,
    const DecodedFieldRecord& field, std::span<const uint32_t> rows, std::span<const segdoc> docs) try {
  checkCancelled();
  if (req.hasReadPinLimit()) return {};
  auto& core = reader.core();
  const auto& number = *field.numberColumn();
  auto index = core.part(number.index(), PartKind::COLUMN_INDEX).whole();
  auto& owner = ReadScopeAccess::owner(req.readScope, index.file());
  if (!owner.headroom()) return {.whole = {}, .local = true};
  auto tryPart = [&](ReadRange range) {
    auto extent = range.extent();
    if (!extent.length()) return std::optional(ReadView());
    ReadScopeAccess::check(range.file(), extent, range.kind());
    auto view = ReadScopeAccess::tryChecked(owner, range.file(), extent, range.kind());
    if (view) Signal::emit("retrievalNumericView", &req, &range);
    return view;
  };
  auto values = tryPart(core.part(number.blocks(), PartKind::COLUMN).whole());
  if (!values) return {};
  auto directory = tryPart(index);
  if (!directory) return {};
  NumericRun run{reader, field, rows, docs, {}};
  auto table = run.descriptorRange();
  run.visitBlocks(directory->first(table.extent().length()), run,
                  [](auto...) { return true; });
  return {.whole = std::array{*values, *directory}};
} catch (...) { rethrowStorageReadError(); }

void RetrievalBatch::enqueueNumeric(PostingsReader& reader, const DecodedFieldRecord& field,
                                  std::span<const uint32_t> rows, std::span<const segdoc> docs,
                                  NumericOutput output, RankedRows&& ranked) {
  if (rows.empty() && ranked.empty()) return;
  std::lock_guard lock(mutex);
  if (!numeric) numeric.reset(new NumericState(&scratch));
  numeric->runs.push_back({{reader, field, rows, docs, std::move(output)}, std::move(ranked)});
}

void RetrievalBatch::enqueueArrayNumeric(ArrayNumericInput&& input) {
  std::lock_guard lock(mutex);
  if (!numeric) numeric.reset(new NumericState(&scratch));
  numeric->arrays.push_back(std::move(input));
}

void RetrievalBatch::resolveNumeric() {
  auto state = std::move(numeric);
  bool limited = req.hasReadPinLimit();
  auto scatter = [](const NumericOutput& output, uint32_t row, int64_t value) {
    output.write(output.state.get(), row, value);
  };
  using Run = NumericState::Run;
  using Values = NumericRun::Values<Run>;

  auto resolve = [&](std::span<const Run> group, ReadScope& scope) -> std::exception_ptr {
    checkCancelled();
    ReadScopeAccess pins(scope);
    Frontier descriptors(scope, scratch);
    std::pmr::vector<Frontier::Probe> inputs(&scratch);
    inputs.reserve(group.size());
    for (const auto& run : group) inputs.emplace_back(pins, descriptors, run.descriptorRange(), !limited);
    if (auto refusal = settle(descriptors, nullptr, limited)) return refusal;

    std::pmr::vector<Values> windows(&scratch);
    for (size_t i = 0; i < group.size(); ++i) {
      auto range = group[i].descriptorRange();
      Signal::emit("retrievalNumericView", &req, &range);
      group[i].walk(inputs[i].view(descriptors), [&](auto window, const ReadPart&) {
        windows.push_back(window);
        return true;
      });
    }

    auto readValues = [&](std::span<const Values> batch, auto&& write) -> std::exception_ptr {
      checkCancelled();
      Frontier values(scope, scratch);
      std::pmr::vector<Frontier::Probe> reads(&scratch);
      for (const auto& item : batch) {
        if (item.range.extent().length()) reads.emplace_back(pins, values, item.range, !limited);
      }
      if (auto refusal = settle(values, nullptr, limited)) return refusal;

      size_t read = 0;
      for (const auto& item : batch) {
        ReadView view;
        if (item.range.extent().length()) {
          auto range = item.range;
          Signal::emit("retrievalNumericView", &req, &range);
          view = reads[read++].view(values);
        }
        item.copy(view, [&](uint32_t row, int64_t value) { write(item.run.output, row, value); });
      }
      return {};
    };

    auto refusal = readValues(windows, scatter);
    if (!refusal) return {};

    struct Decoded {
      const NumericOutput* output; // Owned by the run until scatter.
      uint32_t row;
      int64_t value;
    };
    std::pmr::vector<Decoded> decoded(&scratch);
    auto stage = [&](const NumericOutput& output, uint32_t row, int64_t value) {
      decoded.push_back({&output, row, value});
    };
    // A smaller value batch can succeed before a later scalar proves the
    // descriptor group too large. Stage those values until the group succeeds.
    auto retryValues = [&](this auto&& retry, std::span<const Values> batch,
                           std::exception_ptr error = {}) -> std::exception_ptr {
      checkCancelled();
      if (!error) error = readValues(batch, stage);
      if (!error) return {};
      if (batch.size() > 1) {
        auto middle = batch.size() / 2;
        if (auto left = retry(batch.first(middle))) return left;
        return retry(batch.subspan(middle));
      }
      auto split = batch.front().split();
      if (!split) return error;
      auto halves = std::span(*split);
      if (auto left = retry(halves.first(1))) return left;
      return retry(halves.last(1));
    };

    if (auto error = retryValues(windows, refusal)) return error;
    for (const auto& item : decoded) scatter(*item.output, item.row, item.value);
    return {};
  };

  auto runs = std::span(state->runs);
  std::pmr::vector<Run> selected(&scratch);
  auto needsPresence = [](const Run& run) { return run.field.docsBitmap() && !run.rows.empty(); };
  auto& arrays = state->arrays;
  if (!arrays.empty() || std::ranges::any_of(runs, needsPresence)) {
    std::pmr::vector<PresenceInput> inputs(&scratch);
    inputs.reserve(runs.size() + arrays.size());
    for (auto& run : arrays) {
      if (run.field.docsBitmap() && !run.rows.empty()) inputs.push_back({run.reader, run.field, run.rows, run.docs, run.ranked});
    }
    for (auto& run : runs) {
      if (needsPresence(run)) inputs.push_back({run.reader, run.field, run.rows, run.docs, run.ranked});
    }
    resolveSparsePresence(inputs);
    selected.reserve(runs.size());
    for (auto& run : runs) {
      if (!run.field.docsBitmap() || !run.ranked.empty()) selected.push_back(std::move(run));
    }
    runs = selected;
  }
  resolveArrayNumeric(arrays);
  if (runs.empty()) return;
  if (!limited) {
    auto scope = req.makeReadScope();
    resolve(runs, scope);
    return;
  }
  auto resolveRuns = [&](this auto&& retry, std::span<const Run> group) -> void {
    auto refusal = resolve(group, req.readScope);
    if (!refusal) return;
    checkCancelled();
    if (group.size() == 1) std::rethrow_exception(refusal);
    auto middle = group.size() / 2;
    retry(group.first(middle));
    retry(group.subspan(middle));
  };
  resolveRuns(runs);
}

} // namespace luxir
