// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/index/DocStream.h"
#include "luxir/index/Inverter.h"
#include "luxir/schema/SparseDimensions.h"
#include "luxir/util/Binary16.h"

namespace luxir::handler {

class SparseVectorHandler final : public Inverter::IndexHandler {
  TermValHash<DocFreqStream> termsHash;
  DocStream docs;
  int32_t docsWithField = 0;

  uint16_t encode(const api::Val& value) const {
    const auto& kind = value.kind;
    double weight;
    if (auto* i = std::get_if<int64_t>(&kind)) weight = (double)*i;
    else if (auto* f = std::get_if<float>(&kind)) weight = *f;
    else if (auto* d = std::get_if<double>(&kind)) weight = *d;
    else unsupportedValue("sparse vector weight (expected number)");
    sparse::checkWeight<DocumentError>(weight, std::string_view(fieldName));
    if (weight > MAX_BINARY16) {
      throw DocumentError(fmt::format("Field '{}': sparse vector weight {} exceeds the maximum {}",
                                      std::string_view(fieldName), weight, MAX_BINARY16));
    }
    return weight == 0 ? 0 : encodePositiveBinary16(weight);
  }

  void append(Inverter& inverter, std::string_view term, uint16_t code) {
    if (code == 0) return;
    auto& pool = termsHash.getMemPool();
    int32_t doc = inverter.getDoc();
    auto [entry, inserted] = termsHash.try_emplace(term, pool, doc, code);
    if (inserted) return;
    if (entry->val().getLastDoc() == doc) {
      throw DocumentError(fmt::format("Field '{}': duplicate sparse vector dimension", std::string_view(fieldName)));
    }
    entry->val().addDoc(pool, doc, code);
  }

  void indexMap(Inverter& inverter, const api::Map& map) {
    for (const auto& [key, value] : map.fields) {
      append(inverter, sparse::checkTerm<DocumentError>(key, std::string_view(fieldName)), encode(*value));
    }
  }

  void indexArrays(Inverter& inverter, const api::Val& indices, const api::Val& values) {
    if (!std::holds_alternative<api::ArrInt>(indices.kind)
        && !std::holds_alternative<api::ArrVal>(indices.kind)) {
      unsupportedValue("sparse vector indices (expected integer array)");
    }
    if (std::holds_alternative<api::ArrStr>(values.kind) || std::holds_alternative<api::ArrBin>(values.kind)
        || !coerce::isArray(values)) {
      unsupportedValue("sparse vector values (expected number array)");
    }
    std::vector<uint32_t> ids;
    coerce::forEachElement(indices, [&](const api::Val& value) {
      auto* id = std::get_if<int64_t>(&value.kind);
      if (!id) unsupportedValue("sparse vector indices (expected integers)");
      if (*id < 0 || *id > (int64_t)UINT32_MAX) {
        throw DocumentError(fmt::format("Field '{}': sparse vector index {} outside [0, {}]",
                                        std::string_view(fieldName), *id, UINT32_MAX));
      }
      ids.push_back((uint32_t)*id);
    });

    size_t count = 0;
    char buf[coerce::TEXT_BUF_SIZE];
    coerce::forEachElement(values, [&](const api::Val& value) {
      if (count < ids.size()) append(inverter, sparse::term(ids[count], buf), encode(value));
      ++count;
    });
    if (count != ids.size()) {
      throw DocumentError(fmt::format("Field '{}': sparse vector indices and values must have equal length",
                                      std::string_view(fieldName)));
    }
  }

public:
  SparseVectorHandler(Inverter& inverter, std::string_view fieldName,
                      const std::shared_ptr<FieldType>& fieldType, SpaceOrdinal space)
    : IndexHandler(PackedTerm(inverter.pool, fieldName), fieldType, space),
      termsHash(inverter.pool, 4), docs(inverter.pool) {}

  void index(Inverter& inverter, const IndexVal& val) override {
    if (val.isNull()) return;
    auto* map = std::get_if<api::Map>(&val.kind);
    if (!map) unsupportedValue("sparse vector (expected object)");
    if (docs.getLastDoc() == inverter.getDoc()) unsupportedValue("multiple sparse vectors");

    // Record the document first. If a dimension is rejected, rollback deletes
    // the document and leaves its earlier postings to be flushed.
    docs.addDoc(inverter.pool, inverter.getDoc());
    ++docsWithField;
    auto account = scope_guard([&] { accountExtraRam(inverter, termsHash.memSize()); });

    // A scalar weight named indices or values is an ordinary map entry.
    auto* ids = map->fields.find("indices");
    auto* weights = map->fields.find("values");
    if ((ids && coerce::isArray(**ids)) || (weights && coerce::isArray(**weights))) {
      if (!ids || !weights || map->fields.size() != 2) {
        unsupportedValue("sparse vector arrays (expected indices and values)");
      }
      indexArrays(inverter, **ids, **weights);
    } else {
      indexMap(inverter, *map);
    }
  }

  void flush(Inverter& inverter) override {
    if (docsWithField == 0) return;
    auto& writer = inverter.getPostingsWriter();
    auto& field = writer.addField(space, fieldName);
    field.header.type = fieldType->type();
    field.header.flags = fieldType->segmentFlags();
    if (termsHash.size() != 0) {
      auto terms = sortForFlush(inverter, termsHash);
      TextWriter postings(writer);
      postings.startField(space, field);
      for (size_t i = 0; i < termsHash.size(); ++i) {
        auto term = terms[i];
        postings.startTerm(term);
        term.val().pushDocs(inverter.pool, postings);
        postings.endTerm(term);
      }
      field.setPostings(postings.endField());
    }
    field.setPresence(PresenceWriter::write(inverter.pool, writer, space, docsWithField,
        [&](auto&& accept) { docs.forEachDoc(inverter.pool, accept); }));
    termsHash.free();
  }
};

} // namespace luxir::handler
