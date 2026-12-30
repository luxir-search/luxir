// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/LongValuePattern.h"

#include <array>
#include <optional>

#include "luxir/index/handler/StringValue.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/SourceVerifiedQuery.h"
#include "luxir/query/VerifiedScorer.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/util/proto.h"

namespace luxir {

namespace {

const DecodedFieldRecord* storedRecord(const LongValuePattern& values, IndexReader::Segment& segment) {
  if (values.resource.empty()) return nullptr;
  auto& reader = segment.postingsReader();
  const auto* resource = reader.fieldInfo(values.resource);
  if (!resource || !resource->stored()
      || reader.openStoredMetadata(*resource)->fieldId(values.storedField) < 0) {
    return nullptr;
  }
  return resource;
}

bool canRead(const LongValuePattern& values, IndexReader::Segment& segment) {
  return values.resource.empty() ? segment.source() != nullptr : storedRecord(values, segment) != nullptr;
}

// The part of the field's terms one Part of a verified pattern takes. A term
// shorter than any fitted one is its whole value; a longer one decides only
// where the bytes of the value it keeps do.
class LongValueTermsEnum final : public ScanTermsEnum {
  automaton::ByteDfaView dfa;
  std::string_view prefix;
  TermPolicy policy;
  bool candidates;

protected:
  bool seekStart() override { return te.seekCeil(prefix); }

  Status accept() override {
    std::string_view term = termView();
    if (!term.starts_with(prefix)) return Status::END;
    if (!PackedTerm::mayBeFitted(term)) {
      return !candidates && dfa.matches(term) ? Status::ACCEPT : Status::REJECT;
    }
    // A hashed term ends in its digits; a shorter value of that length would
    // only be judged on less of itself.
    if (policy == TermPolicy::HASH128) term.remove_suffix(PackedTerm::HASH128_CHARS);
    auto state = dfa.start();
    for (unsigned char byte : term) {
      state = dfa.step(state, byte);
      if (state == automaton::ByteDfaView::DEAD) return Status::REJECT;
    }
    return dfa.acceptsAll(state) != candidates ? Status::ACCEPT : Status::REJECT;
  }

public:
  LongValueTermsEnum(TermsEnum& te, automaton::ByteDfaView dfa, std::string_view prefix,
                     TermPolicy policy, bool candidates)
    : ScanTermsEnum(te), dfa(dfa), prefix(prefix), policy(policy), candidates(candidates) {}
};

// Matches the pattern against a doc's stored values, normalized as indexed.
class LongValueVerifier final : public StoredVerifier {
  std::optional<StoredFieldsReader> stored;
  const LongValuePattern& pattern;
  automaton::ByteDfaView dfa;
  int32_t fid = -1;
  handler::StringValue<false> prepare;
  struct SourceValues {
    SourceReader& reader;
    SourceReader::Cursor cursor;
    SourceReader::Fields fields;

    explicit SourceValues(SourceReader& reader) : reader(reader) {}
  };
  std::optional<SourceValues> source;

public:
  LongValueVerifier(const LongValuePattern& pattern, automaton::ByteDfaView dfa,
                    IndexReader::Segment& segment, const DecodedFieldRecord* resource)
    : pattern(pattern), dfa(dfa), prepare(*pattern.type) {
    bool fromSource = resource == nullptr;
    if (!fromSource) {
      stored.emplace(segment.postingsReader(), *resource, StoredFieldsReader::Access::STREAM_CHUNKS);
      fid = stored->fieldId(pattern.storedField);
      fromSource = stored->sourceBacked(fid);
    }
    if (fromSource && segment.source()) source.emplace(*segment.source());
  }

  bool matches(int32_t doc) override {
    bool found = false;
    bool read = false;
    auto test = [&](std::span<const std::string_view> values) {
      read = true;
      for (auto value : values) {
        found = found || dfa.matches(prepare.prepare(value, pattern.storedField));
      }
    };
    try {
      if (stored) stored->readFieldById(doc, fid, test);
      if (!read && source) {
        source::Record record;
        auto status = source->reader.fetch(doc, source->cursor, record);
        if (status == SourceReader::Status::UNREADABLE) {
          throw std::runtime_error(std::format("field {} of doc {} may live in unreadable source {}",
                                              pattern.storedField, doc, source->reader.name()));
        }
        if (status == SourceReader::Status::OK && source->fields.parse(record)) {
          source->fields.values(pattern.storedField, test);
        }
      }
    } catch (const DocumentError&) {
      // A value the field rejects was not indexed, so it cannot match.
      return false;
    }
    // A source that was filtered or remapped does not have the value: such a
    // doc is judged as it is without any, by the kept bytes.
    return read ? found : pattern.fittedPrefix.has_value();
  }
};

} // namespace

bool LongValuePattern::verifies(IndexReader::Segment& segment, const DecodedFieldRecord& field) const {
  return (field.segFlags & FieldSegmentFlags::MAY_HAVE_FITTED) && canRead(*this, segment);
}

bool LongValuePattern::cannotVerify(IndexReader::Segment& segment, const DecodedFieldRecord& field) const {
  return (field.segFlags & FieldSegmentFlags::MAY_HAVE_FITTED) && !canRead(*this, segment);
}

FilteredTermsEnum* AutomatonQuery::createSegmentEnum(MemPool& pool, TermsEnum& te,
    IndexReader::Segment& segment, const DecodedFieldRecord& fieldInfo) {
  if (part != Part::WHOLE) {
    if (longValues->verifies(segment, fieldInfo)) {
      return pool.make<LongValueTermsEnum>(te, dfa, longValues->keptPrefix, longValues->type->longTerms,
                                           part == Part::CANDIDATES);
    }
    // Elsewhere the decided part answers alone, from the terms.
    if (part == Part::CANDIDATES) return pool.make<EmptyTermsEnum>(te);
    if (longValues->fittedPrefix) return pool.make<PrefixTermsEnum>(te, *longValues->fittedPrefix);
  }
  return createFilteredEnum(pool, te);
}

Query* AutomatonQuery::rewriteLongValues(Context& context) {
  auto part = [&](Part which) {
    auto* query = luxir::arenaCreate<AutomatonQuery>(context.arena(), *this);
    query->part = which;
    return query;
  };
  auto* verified = luxir::arenaCreate<SourceVerifiedQuery>(context.arena(), part(Part::CANDIDATES),
                                                           *longValues, dfa);
  auto should = context.pool.make_span<Query*>(2);
  should[0] = part(Part::DECIDED);
  should[1] = verified;
  auto* either = luxir::arenaCreate<BooleanQuery>(context.arena(), std::span<Query*>{}, should,
                                                  std::span<Query*>{}, std::span<Query*>{});
  // A doc of a multi-valued field can match both ways and still scores once.
  auto* constant = luxir::arenaCreate<ConstantScoreQuery>(context.arena(), either,
                                                          Query::ScoreProfile::automatic(1.0f));
  constant->markPlannerGenerated();
  return constant;
}

Query::ScorerSupplier* SourceVerifiedQuery::Weight::scorerSupplierImpl(
    MemPool& targetPool, IndexReader::Segment& segment, Query::SupplierExecutionMode executionMode) {
  auto* child = candidates->scorerSupplier(targetPool, segment, executionMode);
  if (!child) return nullptr;
  // Where the values cannot be read the candidates are empty.
  if (!canRead(query.values, segment)) return nullptr;
  const auto* resource = storedRecord(query.values, segment);
  auto create = [this, &segment, resource] {
    return luxir::arenaCreate<LongValueVerifier>(arena, query.values, query.dfa, segment, resource);
  };
  return targetPool.make<VerifiedSupplier<decltype(create)>>(child, create);
}

} // namespace luxir
