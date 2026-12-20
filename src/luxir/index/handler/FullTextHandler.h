// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include "luxir/util/ApiError.h"

#include "luxir/analysis/PositionCheckpoints.h"
#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/index/DocStream.h"
#include "luxir/index/Inverter.h"
#include "luxir/index/NormsWriter.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/search/Similarity.h"


using namespace luxir;
namespace luxir::handler {

// Indexes a text field. TermPostings is DocFreqPosStream when the field
// records positions and DocFreqPositionStream otherwise, so positionless fields never
// buffer positions.
template <class TermPostings>
class FullTextHandlerT : public Inverter::IndexHandler {
  friend Inverter;

  TermValHash<TermPostings> termsHash; // the set of terms contained in this field
  std::unique_ptr<TokenChain> tokenChain;
  Stream normBytes;
  DocStream docs;
  int32_t docsWithField = 0;
  // Position checkpoints of the current document, when the field's value is
  // stored (see PositionCheckpoints.h).
  bool recordingCheckpoints = false;
  int32_t checkpointDoc = -1;
  std::vector<PositionCheckpoint> checkpoints;
  std::string checkpointBytes;
  std::string checkpointName;
  bool hasNorms;
public:
  FullTextHandlerT(Inverter& inverter, const std::string_view& fieldName, const std::shared_ptr<FieldType>& fieldType, SpaceOrdinal space)
    : IndexHandler(PackedTerm(inverter.pool, fieldName), fieldType, space),
      termsHash(inverter.pool, 4),
      docs(inverter.pool),
      hasNorms(fieldType->hasNorms()) {

    // Future optimization: cache the analyzer for the type if it isn't field-specific
    // This can help with memory consumption when the same analyzer can be used for many fields.

    // downcast to TextFieldType to get the analyzer. Use of dynamic_cast is OK this is only done once per field.
    auto textFieldType = dynamic_cast<TextFieldType*>(fieldType.get());
    tokenChain = textFieldType->createAnalyzer(fieldName);
  }

  ~FullTextHandlerT() override = default;

  static constexpr int POSITION_INCREMENT_GAP = TextFieldType::POSITION_INCREMENT_GAP;

  void recordCheckpoints() override {
    recordingCheckpoints = true;
    checkpointName = PositionCheckpoints::storedName(std::string_view(fieldName));
  }

  void storeCheckpoints(Inverter& inverter, StoredFieldsWriter& writer) override {
    if (checkpointDoc != inverter.getDoc() || checkpoints.empty()) return;
    PositionCheckpoints::encode(checkpoints, checkpointBytes);
    writer.addValue(checkpointDoc, checkpointName, checkpointBytes);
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
    if (vals.empty()) return;

    int docid = inverter.getDoc();
    int numTokens = 0;
    if (recordingCheckpoints) {
      checkpoints.clear();
      checkpointDoc = docid;
    }
    TextTokenWalk walk(recordingCheckpoints ? &checkpoints : nullptr);
    try {
      for (std::string_view value : vals) {
        walk.value(*tokenChain, value, fieldType->longTerms, std::string_view(fieldName),
                   [&](std::string_view term, int32_t pos) {
          ++numTokens;
          auto [entry, inserted] = termsHash.try_emplace(term, termsHash.getMemPool(), docid, pos);
          if (!inserted) entry->val().addDoc(termsHash.getMemPool(), docid, pos);
        });
      }
    } catch (const DocumentError&) {
      // Rollback deletes the doc and leaves earlier postings to be flushed.
      finishValues(inverter, numTokens);
      throw;
    }

    finishValues(inverter, numTokens);
  }

  // Pre-analyzed tokens (a plugin field type's output): one value, at the
  // positions given, which the caller keeps non-decreasing.
  void indexTokens(Inverter& inverter, std::span<const std::string_view> terms,
                   std::span<const int32_t> positions) override {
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
  void finishValues(Inverter& inverter, int numTokens) {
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
                    + checkpoints.capacity() * sizeof(PositionCheckpoint));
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

    auto preparedNorms = NormsWriter::prepare(inverter.pool, inverter.getPostingsWriter(),
                                              space, normBytes, docs,
                                              docsWithField, hasNorms);
    {
      // Either reduce the resource for these, or share across different fields (in the same thread)
      TextWriter textWriter(inverter.getPostingsWriter());
      textWriter.startField(space, fieldInfo);
      textWriter.setNorms(preparedNorms.textView());
      for (size_t tnum = 0; tnum < sz; tnum++) {
        auto term = terms[tnum];
        textWriter.startTerm(term);
        // push all the docs / positions for this term
        term.val().pushDocs(inverter.pool, textWriter);
        textWriter.endTerm(term);
      }
      fieldInfo.setPostings(textWriter.endField());
    }
    termsHash.free();  // free up memory early.

    fieldInfo.setPresence(preparedNorms.presence);
    if (auto norms = NormsWriter::writeValues(inverter.pool, inverter.getPostingsWriter(),
                                              preparedNorms, docs)) {
      fieldInfo.setNorms(*norms);
    }
  }

};

using FullTextHandler = FullTextHandlerT<DocFreqPosStream>;
using PositionlessTextHandler = FullTextHandlerT<DocFreqPositionStream>;

}
