// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "CommonGramsMerge.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/cache/CacheOptions.h"
#include "luxir/util/Metrics.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/log.h"

#include <deque>
#include <format>

namespace luxir {

namespace {

class RepairCursor {
  DocsPosEnum docs;
  PosEnum positions;
  const screaming::FixedBitSet* marks;
  CommonGramLiveRows live;
  int32_t maxDoc;
  int32_t remaining = 0;
  int32_t pos = 0;
  uint32_t steps = 0;

public:
  RepairCursor(const TermsEnum::PostingsState& state, const screaming::FixedBitSet* marks,
               CommonGramLiveRows live, int32_t maxDoc)
      : docs(state), positions(docs), marks(marks), live(live), maxDoc(maxDoc) {}

  bool nextDoc() {
    int32_t doc = docs.docId();
    while (doc < maxDoc) {
      if (!(steps++ & 1023)) checkCommonGramCancellation();
      if (marks) {
        auto target = marks->nextSetBit(doc + 1, maxDoc);
        if (target == PostingsReader::END) return false;
        doc = docs.advance(target);
        if (doc >= maxDoc) return false;
        if (!marks->get(doc)) continue;
      } else {
        doc = docs.nextDoc();
        if (doc >= maxDoc) return false;
      }
      if (!live.contains(doc)) continue;
      remaining = docs.termFreq();
      positions.startPositions<checkCommonGramCancellation>();
      return true;
    }
    return false;
  }

  bool nextPosition() {
    if (!remaining) return false;
    --remaining;
    pos = positions.nextPosition();
    return true;
  }

  int32_t doc() { return docs.docId(); }
  int32_t position() const { return pos; }
};

IndexRamBudget::Guard requireRepairRam(IndexRamBudget& budget, __uint128_t bytes, const char* reason) {
  if (bytes <= INT64_MAX) {
    if (auto lease = budget.tryAcquireGuard((int64_t)bytes)) return std::move(*lease);
  }
  throw ResourceExhaustedError(reason);
}

void bindDocs(SegmentCore& core, TermsEnum::PostingsFacts& term) {
  term.bindDocs(term.docs.bytes ? core.slice(term.docs, PartKind::DOCS) : ReadView());
}

} // namespace

MergeGramCandidates::MergeGramCandidates(IndexRamBudget& budget, int32_t divisor,
                                         int64_t minimumTtf, size_t sources)
    : memory(budget.tryAcquireGuard(0)), candidates(&memory), coverage(&memory), current(&memory),
      bufferedDivisor(commonGramBufferedDivisor(divisor)), minimumTtf(std::max((int64_t)1, minimumTtf)) {
  try {
    current.resize(sources);
  } catch (const ResourceExhaustedError&) {
    refused = true;
  }
}

void MergeGramCandidates::add(PackedTerm term, int64_t frequency, int64_t total) {
  if (refused || !field_parts::CommonGrams::eligible((std::string_view)term)) return;
  auto reset = scope_guard([&] { std::ranges::fill(current, GramSourceTerm{}); });
  if (frequency < minimumTtf || (__uint128_t)frequency * (uint64_t)bufferedDivisor < (uint64_t)total) return;
  try {
    candidates.push_back({std::pmr::string(std::string_view(term), &memory), frequency});
    coverage.insert(coverage.end(), current.begin(), current.end());
  } catch (const ResourceExhaustedError&) {
    refused = true;
    std::pmr::vector<Candidate>(&memory).swap(candidates);
    std::pmr::vector<GramSourceTerm>(&memory).swap(coverage);
  }
}

MergeGramSelection::MergeGramSelection(std::span<const MergeGramCandidates* const> candidates, int64_t total,
                                       int32_t divisor)
    : minTtf(candidates.front()->cutoff(total)) {
  auto initial = (int64_t)minTtf;
  auto required = commonGramCutoff(total, divisor, 1);
  for (auto* range : candidates) range->select(initial, [&](MergeGramWord word) {
    if ((uint64_t)word.frequency < minTtf) return;
    if (word.frequency < required && std::ranges::any_of(word.coverage, &GramSourceTerm::missing))
      giveUp(word.frequency);
    else words.push_back(word);
  });
  prune();
}

bool commonGramPairCovered(PackedTerm term, const std::unordered_set<std::string_view>& members) {
  std::string_view key(term);
  size_t split = key.find(' ');
  if (split == key.npos || !field_parts::CommonGrams::eligible(key.substr(0, split))
      || !field_parts::CommonGrams::eligible(key.substr(split + 1)))
    throw SegmentCorruptError("invalid common gram key");
  return members.contains(key.substr(0, split)) && members.contains(key.substr(split + 1));
}

CommonGramRepair::~CommonGramRepair() {
  core.reset();
  directory.reset();
  if (!path.empty()) {
    std::error_code error;
    std::filesystem::remove_all(path, error);
    if (error) LOG_WARN("Could not remove common gram repair directory {} (error {})", path.string(), error.value());
  }
}

std::unique_ptr<CommonGramRepair> CommonGramRepair::build(IndexRamBudget& budget, Directory& output,
    PostingsReader& input, const DecodedFieldRecord& parent, CommonGramLiveRows live,
    std::span<const std::string_view> words, std::span<const GramSourceTerm> coverage,
    const std::function<bool(int64_t)>& admitPins) {
  checkCommonGramCancellation();
  int32_t maxDoc = input.maxDoc();
  size_t missing = std::ranges::count_if(coverage, &GramSourceTerm::missing);
  bool allMissing = missing == words.size();
  bool disk = !output.privateTemps.empty();
  size_t markBytes = allMissing ? 0 : screaming::FixedBitSet::sizeInWords(maxDoc) * sizeof(uint64_t);
  auto fixed = CommonGramsBuilder::fixedWorkspace() + markBytes
      + words.size() * (CommonGramsBuilder::wordWorkspace<RepairCursor>() + sizeof(TermsEnum::PostingsFacts) + 64);
  int64_t admissionBytes = (int64_t)fixed;
  Signal::emit("commonGramRepairBudget", &output, &admissionBytes);
  auto workspace = requireRepairRam(budget, admissionBytes, "indexing RAM budget for common gram repair");
  auto result = std::make_unique<CommonGramRepair>();
  CommonGramMemory variable(budget.tryAcquireGuard(0));
  std::unique_ptr<CommonGramsBuilder> builder;
  size_t longest = 0;
  {
    std::vector<TermsEnum::PostingsFacts> facts;
    facts.reserve(words.size());
    uint64_t missingTtf = 0, coveredTtf = 0;
    auto& core = input.core();
    {
      auto memory = MemPool::threadLocalPoolGuard();
      OperationReadScope dictionaries;
      ReadFrameBinding binding(ReadFrame::independent(&dictionaries.scope));
      TermsEnum terms(memory.pool(), input, parent, TermsEnum::Exact{});
      TermsEnum::OrdinalCursor block;
      for (size_t i = 0; i < words.size(); ++i) {
        checkCommonGramCancellation();
        terms.seekOrd(coverage[i].ordinal(), block);
        assert(std::string_view(terms.term()) == words[i]);
        auto& fact = facts.emplace_back();
        terms.postingsFacts(fact);
        fact.state.termImpactFrontier = {};  // Borrows the dictionary block.
        auto tf = (uint64_t)fact.state.totalTermFreq;
        if (coverage[i].missing()) missingTtf += tf;
        else coveredTtf += tf;
        longest = std::max(longest, words[i].size());
      }
    }
    {
      ReadScopeAccess::PinAdmission pins(INT64_MAX, &variable);
      __uint128_t opaque = 0;
      for (const auto& fact : facts) {
        fact.postingsParts(true, true, [&](field_parts::Slice part, PartKind kind) {
          if (!core.isCached(part)) return;
          auto range = core.part(part, kind).whole();
          if (!ReadScopeAccess::protectedRange(range)) {
            // An opaque cache exposes no chunk geometry to union.
            opaque += part.bytes + (128 << 10);
          } else if (!pins.add(range)) {
            throw ResourceExhaustedError("cache pin budget for common gram repair", COMMON_GRAM_CACHE_PIN_LIMIT);
          }
        });
      }
      __uint128_t pinned = INT64_MAX - pins.remainingBytes() + opaque;
      if (pinned > INT64_MAX || !admitPins((int64_t)pinned))
        throw ResourceExhaustedError("cache pin budget for common gram repair", COMMON_GRAM_CACHE_PIN_LIMIT);
    }

    auto events = (__uint128_t)missingTtf * words.size() + (__uint128_t)coveredTtf * missing;
    auto maxPairs = (uint64_t)std::min<__uint128_t>(events, UINT64_MAX);
    auto runBytes = disk ? CommonGramsBuilder::runWorkspace(maxPairs) : 0;
    if (disk) {
      // Price the fixed-width runs from the selected terms before marking or
      // advancing any posting. The actual run count is bounded by the plan.
      while (!workspace.tryResize(admissionBytes + (int64_t)runBytes)) {
        if (runBytes <= CommonGramsBuilder::MIN_RUN_BYTES)
          throw ResourceExhaustedError("indexing RAM budget for common gram repair runs");
        runBytes = std::max(CommonGramsBuilder::MIN_RUN_BYTES, runBytes / 2);
      }
    }
    if (disk) {
      auto path = output.privateTemps / ("common-grams-" + newUuid());
      if (!std::filesystem::create_directory(path)) throw FileIOException("common gram repair directory already exists");
      result->path = std::move(path);
      result->directory = std::make_unique<FSDirectory>(result->path, result->path,
          std::make_shared<FSDirectory::ParentSync>(), result->path, nullptr, ReadIdentity{}, true);
    } else {
      result->directory = std::make_unique<RAMDir>();
    }

    std::optional<screaming::RAMFixedBitSet> marks;
    if (!allMissing) {
      marks.emplace(maxDoc);
      auto bits = std::span(marks->words, screaming::FixedBitSet::sizeInWords(maxDoc));
      for (size_t i = 0; i < facts.size(); ++i) {
        if (!coverage[i].missing()) continue;
        auto term = facts[i];
        OperationReadScope marking;
        withReadScope(&marking.scope, [&] {
          bindDocs(core, term);
          DocsOnlyEnum(term.state).intoBitSet(bits, 0, maxDoc);
        });
        checkCommonGramCancellation();
      }
    }

    builder = std::make_unique<CommonGramsBuilder>(words, result->directory->privateTemps, runBytes, maxPairs, variable);
    OperationReadScope streams;
    ReadFrameBinding binding(ReadFrame::independent(&streams.scope));
    std::deque<RepairCursor> cursors;
    for (auto& term : facts) {
      checkCommonGramCancellation();
      bindDocs(core, term);
      if (term.positions.bytes)
        term.bindPositions(core.slice(term.positions, PartKind::POSITIONS));
      cursors.emplace_back(term.state, marks ? &*marks : nullptr, live, maxDoc);
    }
    if (allMissing) builder->collect<checkCommonGramCancellation>(cursors, variable);
    else builder->collect<checkCommonGramCancellation>(cursors, variable, [&](uint32_t left, uint32_t right) {
      return coverage[left].missing() || coverage[right].missing();
    });
  }

  if (builder->empty()) return {};
  checkCommonGramCancellation();
  uint64_t events = builder->occurrenceCount();
  uint64_t terms = std::min(events, (uint64_t)missing * (2 * words.size() - missing));
  if (!Postings::fitsTermBlocks(0, Postings::termBlockCount(terms))) terms = builder->countPairs();
  // RAM publication copies the encoded files. Charge both copies and buffer
  // growth, along with the dictionary, posting and catalog encoder workspace.
  auto encoder = (uint64_t)commonGramOutputWorkspace(terms, 1 + 2 * longest, maxDoc, disk);
  __uint128_t copies = disk ? 0 : 4 * ((__uint128_t)events * 64 + (__uint128_t)terms * (2 * longest + 128));
  result->retained = requireRepairRam(budget, encoder + copies + (1 << 20),
                                      "indexing RAM budget for temporary common gram postings");
  PostingsWriter writer(*result->directory, 1, 1, maxDoc);
  constexpr int64_t STAGING = 256 << 10;
  int64_t staged = 0;
  writer.setOutputAccounting([&](int64_t delta, bool staging) {
    if (!staging) return true;  // The encoder allowance is already charged.
    if (delta > STAGING - staged) return false;
    staged += delta;
    return true;
  }, File::NORMAL_WRITE_BUFFER);
  auto& field = writer.addField(SpaceOrdinal::ROOT, std::string_view(parent.name));
  field.header.type = FieldType::TEXT;
  field.header.flags = FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::OMIT_NORMS;
  field.setPostings(builder->writeTerms(writer, field));
  // The scratch field is addressed by local row ID. Placement and live rows
  // belong to the original input, and scratch norms are never used.
  field.setPresence({maxDoc, {}});
  builder.reset();
  VersionRunBuilder versions;
  versions.add(0, 1);
  writer.writeVersionRuns(versions);
  if (!writer.finish()) throw FileIOException("could not finish temporary common gram segment");
  assert(staged == 0);
  checkCommonGramCancellation();
  result->core = SegmentCore::create(*result->directory, 1, 1, false, false);
  result->record = result->reader().decodeField(0);
  int64_t storage = disk ? 0 : (int64_t)static_cast<RAMDir&>(*result->directory).storageBytes();
  auto retained = storage + (int64_t)result->record->allocatedBytes() + (64 << 10);
  if (!result->retained.tryResize(retained))
    throw ResourceExhaustedError("indexing RAM budget for retained common gram postings");
  return result;
}

std::unique_ptr<CommonGramRepair> repairCommonGrams(IndexRamBudget& budget, PostingsWriter& writer,
    const IndexFieldInfo& output, PostingsReader& input, const DecodedFieldRecord& parent, CommonGramLiveRows live,
    size_t source, int32_t segmentOrd, bool deriveAll, MergeGramSelection& selection,
    const std::function<bool(int64_t)>& admitPins) {
  auto missing = [&](const MergeGramWord& word) {
    auto state = word.coverage[source];
    return state.present() && (deriveAll || !state.covered());
  };
  if (std::ranges::none_of(selection.words, missing)) return {};

  std::vector<std::string_view> words;
  std::vector<GramSourceTerm> coverage;
  for (const auto& word : selection.words) {
    auto term = word.coverage[source];
    if (!term.present()) continue;
    words.push_back(word.word);
    coverage.emplace_back(term.ordinal(), !deriveAll && term.covered());
  }
  auto giveUpWords = [&](MetricCounter cause, std::string_view reason) {
    for (const auto& word : selection.words)
      if (missing(word)) selection.giveUp(word.frequency);
    selection.prune();
    if (selection.words.empty() && selection.minTtf <= INT64_MAX) {
      omitCommonGrams(writer, output, cause, std::format("repair of input {}: {}", segmentOrd, reason));
    } else {
      LOG_WARN("Segment {} field '{}': dropping words missing from input {}: {}", writer.getSegId(),
               std::string_view(output.header.name), segmentOrd, reason);
    }
  };
  try {
    return CommonGramRepair::build(budget, writer.getDirectory(), input, parent, live, words, coverage, admitPins);
  } catch (const ResourceExhaustedError& error) {
    giveUpWords(commonGramOmissionCause(error), error.what());
  } catch (const cache::CacheFullError& error) {
    giveUpWords(MetricCounter::COMMON_GRAMS_CACHE_PINS, error.what());
  } catch (const std::exception& error) {
    if (!isFileSpaceError(std::current_exception())) throw;
    giveUpWords(MetricCounter::COMMON_GRAMS_SCRATCH_SPACE, error.what());
  }
  return {};
}

} // namespace luxir
