// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include "luxir/util/ApiError.h"

#include "luxir/analysis/PositionCheckpoints.h"
#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/index/CommonGramsBuilder.h"
#include "luxir/index/DocStream.h"
#include "luxir/index/Inverter.h"
#include "luxir/index/NormsWriter.h"
#include "luxir/index/handler/NumberColumnFlush.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/search/Similarity.h"


using namespace luxir;
namespace luxir::handler {

struct NoTextValueEndStreams {
  explicit NoTextValueEndStreams(MemPool&) {}
};

// Indexes a text field. TermPostings is DocFreqPosStream when the field
// records positions and DocFreqPositionStream otherwise, so positionless fields never
// buffer positions.
template <class TermPostings, bool RecordEnds = false>
class FullTextHandlerT : public Inverter::IndexHandler {
  friend Inverter;

  TermValHash<TermPostings> termsHash; // the set of terms contained in this field
  std::unique_ptr<TokenChain> tokenChain;
  Stream normBytes;
  DocStream docs;
  int32_t docsWithField = 0;
  // Position checkpoints of the current document, when the field's value is
  // stored (see PositionCheckpoints.h).
  int32_t checkpointDoc = -1;
  CheckpointRecorder checkpoints;
  std::string checkpointBytes;
  std::string checkpointName;
  bool hasNorms;
  [[no_unique_address]] std::conditional_t<RecordEnds, NumberColumnRows, NoTextValueEndStreams> valueEnds;
public:
  FullTextHandlerT(Inverter& inverter, const std::string_view& fieldName, const std::shared_ptr<FieldType>& fieldType, SpaceOrdinal space)
    : IndexHandler(PackedTerm(inverter.pool, fieldName), fieldType, space),
      termsHash(inverter.pool, 4),
      docs(inverter.pool),
      hasNorms(fieldType->hasNorms()),
      valueEnds(inverter.pool) {

    // Future optimization: cache the analyzer for the type if it isn't field-specific
    // This can help with memory consumption when the same analyzer can be used for many fields.

    // downcast to TextFieldType to get the analyzer. Use of dynamic_cast is OK this is only done once per field.
    auto textFieldType = dynamic_cast<TextFieldType*>(fieldType.get());
    tokenChain = textFieldType->createAnalyzer(fieldName);
  }

  ~FullTextHandlerT() override = default;

  void recordCheckpoints() override {
    if (std::is_same_v<TermPostings, DocFreqPosStream> && tokenChain->tokenLocal &&
        static_cast<const TextFieldType&>(*fieldType).offsets)
      checkpointName = PositionCheckpoints::storedName(std::string_view(fieldName));
  }

  void storeCheckpoints(Inverter& inverter, StoredFieldsWriter& writer) override {
    if (checkpointDoc == inverter.getDoc()) writer.addValue(checkpointDoc, checkpointName, checkpointBytes);
  }

  void index(Inverter& inverter, const IndexVal& val) override {
    // expected kinds first, coercions last
    if (auto s = std::get_if<std::string_view>(&val.kind)) {
      indexValues(inverter, std::span<const std::string_view>(s, 1));
      return;
    }
    if (auto b = std::get_if<::hpp_proto::bytes_view>(&val.kind)) {
      std::string_view sv((const char*)b->data(), b->size());
      indexValues(inverter, std::span<const std::string_view>(&sv, 1));
      return;
    }
    if (auto a = std::get_if<luxir::api::ArrStr>(&val.kind)) {
      indexValues(inverter, std::span<const std::string_view>(a->v.data(), a->v.size()));
      return;
    }
    if (coerce::isNull(val)) return;
    if (coerce::isArray(val)) {
      // mixed / numeric arrays: coerce every element up front (buf is
      // per-element transient, so materialize) and index as multi-valued text
      char buf[coerce::TEXT_BUF_SIZE];
      std::vector<std::string> storage;
      coerce::forEachElement(val, [&](const IndexVal& elem) {
        storage.emplace_back(fieldType->coerceTerm(elem, std::string_view(fieldName), buf));
      });
      std::vector<std::string_view> views(storage.begin(), storage.end());
      indexValues(inverter, std::span<const std::string_view>(views.data(), views.size()));
      return;
    }
    // numeric scalars analyze their canonical rendering ({"n_w": 42} indexes "42")
    char buf[coerce::TEXT_BUF_SIZE];
    std::string_view sv = fieldType->coerceTerm(val, std::string_view(fieldName), buf);
    indexValues(inverter, std::span<const std::string_view>(&sv, 1));
  }

  void index(Inverter& inverter, std::string_view val) override {
    indexValues(inverter, std::span<const std::string_view>(&val, 1));
  }

  void index(Inverter& inverter, std::span<const std::string_view> vals) override {
    indexValues(inverter, vals);
  }

  // Analyze one doc's values for this field: positions continue across values
  // (with POSITION_INCREMENT_GAP between them) and ONE norm entry records the
  // total token count.  Multiple values used to silently index an empty
  // string (the values were only visible via the stored-fields copy, never
  // searchable).
  void indexValues(Inverter& inverter, std::span<const std::string_view> vals) {
    if (vals.size() > 1 && !fieldType->multiValued()) {
      throw DocumentError(fmt::format("Field '{}' is single-valued but received multiple values",
                                           std::string_view(fieldName)));
    }
    checkpointDoc = -1;
    if (vals.empty()) return;

    if constexpr (RecordEnds) {
      if (vals.size() > 1) {
        indexMultiValueRow(inverter, vals);
        return;
      }
      int64_t end;
      indexRow(inverter, vals, &end);
    } else {
      indexRow(inverter, vals, nullptr);
    }
  }

private:
  void indexMultiValueRow(Inverter& inverter, std::span<const std::string_view> vals) LUXIR_NOINLINE {
    boost::container::small_vector<int64_t, 10> ends;
    ends.resize(vals.size(), boost::container::default_init);
    int64_t bytes = ends.capacity() > ends.internal_capacity() ? (int64_t)ends.capacity() * sizeof(int64_t) : 0;
    inverter.addExtraRam(bytes);
    auto refund = scope_guard([&] { inverter.addExtraRam(-bytes); });
    indexRow(inverter, vals, ends.data());
  }

  void indexRow(Inverter& inverter, std::span<const std::string_view> vals, int64_t* ends) {
    int docid = inverter.getDoc();
    int numTokens = 0;
    int64_t* nextEnd = ends;
    TextTokenWalk walk(!checkpointName.empty() && checkpoints.start(vals) ? &checkpoints : nullptr);
    try {
      for (std::string_view value : vals) {
        auto span = walk.value<RecordEnds>(*tokenChain, value, fieldType->longTerms, std::string_view(fieldName),
                   [&](std::string_view term, int32_t pos) {
          ++numTokens;
          auto [entry, inserted] = termsHash.try_emplace(term, termsHash.getMemPool(), docid, pos);
          if (!inserted) entry->val().addDoc(termsHash.getMemPool(), docid, pos);
        });
        if constexpr (RecordEnds) *nextEnd++ = span.end;
      }
      if (walk.recordedCheckpoints()) {
        checkpoints.encode(checkpointBytes);
        checkpointDoc = docid;
      }
    } catch (const FileIOException&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (...) {
      // Document recovery leaves partial postings on a deleted row. Keep the
      // presence, norm and column intervals consistent even for plugin errors.
      if constexpr (RecordEnds) {
        if (nextEnd == ends) *nextEnd++ = 0;
      }
      if constexpr (RecordEnds) finishValues(inverter, numTokens, std::span<const int64_t>(ends, nextEnd));
      else finishValues(inverter, numTokens);
      throw;
    }
    if constexpr (RecordEnds) finishValues(inverter, numTokens, std::span<const int64_t>(ends, nextEnd));
    else finishValues(inverter, numTokens);
  }

public:
  // Pre-analyzed tokens (a plugin field type's output): one value, at the
  // positions given, which the caller keeps non-decreasing.
  void indexTokens(Inverter& inverter, std::span<const std::string_view> terms,
                   std::span<const int32_t> positions) override {
    if constexpr (RecordEnds) throw std::logic_error("value ends require ordinary text analysis");
    assert(terms.size() == positions.size());
    if (terms.empty()) return;
    int docid = inverter.getDoc();
    int numTokens = 0;
    PackedTerm::TermBuffer scratch;
    for (size_t i = 0; i < terms.size(); i++) {
      auto term = PackedTerm::fitTerm(fieldType->longTerms, terms[i], scratch);
      if (!term) {
        finishValues(inverter, numTokens);
        throw DocumentError(fmt::format("Field '{}': token is {} bytes; maximum is {}",
                                        std::string_view(fieldName), terms[i].size(), PackedTerm::MAX_LEN));
      }
      ++numTokens;
      auto [entry, inserted] = termsHash.try_emplace(*term, termsHash.getMemPool(), docid, positions[i]);
      if (!inserted) entry->val().addDoc(termsHash.getMemPool(), docid, positions[i]);
    }
    finishValues(inverter, numTokens);
  }

private:
  void finishValues(Inverter& inverter, int numTokens, std::span<const int64_t> ends = {}) {
    if constexpr (RecordEnds) {
      try {
        valueEnds.append(inverter.pool, ends, fieldType->multiValued());
        finishTextRow(inverter, numTokens);
      } catch (...) {
        // The append can now only fail inside the engine, possibly after
        // changing a stream. Recovery must discard this inverter.
        inverter.fail(std::current_exception());
        throw;
      }
    } else {
      finishTextRow(inverter, numTokens);
    }
  }

  void finishTextRow(Inverter& inverter, int numTokens) {
    // We record the doc even if all tokens were removed somehow, because we still want
    // to record that there was a doc for this field.  Fields without norms keep only that.
    // Store the SmallFloat-encoded norm byte, not the raw token count: the scorers index
    // invNorm[(uint8_t)encodedNorm], so the column must already hold the encoded byte
    // (identity for lengths 0..40, quantized above). Storing raw numTokens silently
    // mis-scores docs over 40 tokens and wraps mod 256 above 255.
    if (hasNorms) {
      normBytes.writeByte(inverter.pool, SmallFloat::intToByte4(numTokens));
    }
    docs.addDoc(inverter.pool, inverter.getDoc());
    docsWithField++;

    // termsHash values (posting streams) live in inverter.pool; only its heap table
    // is outside-pool. Account the table growth (usually a no-op: it rehashes rarely).
    accountExtraRam(inverter, termsHash.memSize() + checkpointBytes.capacity()
                    + checkpoints.ramBytes());
  }

public:
  void flush(Inverter& inverter) override {
    flushPositions(inverter);
  }

  void flushPositions(Inverter& inverter) {
    auto sz = termsHash.size();
    if (docsWithField == 0) return;

    // Sorting terms per field could run in parallel across fields.
    auto terms = sortForFlush(inverter, termsHash);

    PostingsWriter::IndexFieldInfo& fieldInfo = inverter.getPostingsWriter().addField(space, fieldName);
    fieldInfo.header.type = fieldType->type();
    fieldInfo.header.flags = fieldType->segmentFlags();
    fieldInfo.header.typeParameters = fieldType->segmentTypeParameters();
    fieldInfo.header.analysisFingerprint = static_cast<const TextFieldType&>(*fieldType).analysisFingerprint();

    auto preparedNorms = NormsWriter::prepare(inverter.pool, inverter.getPostingsWriter(),
                                              space, normBytes, docs,
                                              docsWithField, hasNorms);
    auto writeWords = [&](auto candidates) {
      // Either reduce the resource for these, or share across different fields (in the same thread)
      TextWriter textWriter(inverter.getPostingsWriter());
      textWriter.startField(space, fieldInfo);
      if constexpr (RecordEnds) textWriter.collectFrequentTerms(docsWithField);
      textWriter.setNorms(preparedNorms.textView());
      for (size_t tnum = 0; tnum < sz; tnum++) {
        auto term = terms[tnum];
        textWriter.startTerm(term);
        // push all the docs / positions for this term
        term.val().pushDocs(inverter.pool, textWriter);
        if constexpr (std::is_same_v<decltype(candidates), CommonGramCandidates*>) {
          auto [frequency, total] = textWriter.endTerm<true>(term);
          if (frequency) candidates->add((uint32_t)tnum, (std::string_view)term, frequency, total);
        } else {
          textWriter.endTerm(term);
        }
      }
      fieldInfo.setPostings(textWriter.endField());
    };
    [&] {
      if constexpr (std::is_same_v<TermPostings, DocFreqPosStream>) {
        if (auto divisor = static_cast<const TextFieldType&>(*fieldType).commonGrams) {
          CommonGramCandidates candidates(inverter, divisor);
          writeWords(&candidates);
          fieldInfo.setPresence(preparedNorms.presence);
          flushCommonGrams(inverter, fieldInfo, preparedNorms.textView(), std::span(terms, sz), candidates);
          return;
        }
      }
      writeWords(nullptr);
    }();
    termsHash.free();  // free up memory early.

    if constexpr (RecordEnds) {
      bool ranked = valueEnds.needsRanks(docsWithField, fieldInfo.header.type);
      auto column = writeNumberColumn(inverter, valueEnds.values, fieldInfo, valueEnds.numValues, ranked);
      auto ranks = ranked ? writeEndValueRanks(inverter, valueEnds.lengths, docsWithField) : field_parts::Slice{};
      fieldInfo.setValueEnds(column, preparedNorms.presence, ranks);
    } else {
      fieldInfo.setPresence(preparedNorms.presence);
    }
    if (auto norms = NormsWriter::writeValues(inverter.pool, inverter.getPostingsWriter(),
                                              preparedNorms, docs)) {
      fieldInfo.setNorms(*norms);
    }
  }

};

using FullTextHandler = FullTextHandlerT<DocFreqPosStream>;
using MarkedTextHandler = FullTextHandlerT<DocFreqPosStream, true>;
using PositionlessTextHandler = FullTextHandlerT<DocFreqPositionStream>;

}
