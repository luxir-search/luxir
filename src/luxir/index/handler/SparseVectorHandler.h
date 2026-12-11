// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

#include "luxir/index/DocStream.h"
#include "luxir/index/Inverter.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/Float16.h"

namespace luxir::handler {

static constexpr char SPARSE_NS_INT = '\x00';
static constexpr char SPARSE_NS_STR = '\x01';

LUXIR_UNALIGNED_START
class SparseDocWeightStream {
  Stream docs;
  int lastDoc;
  int docFreq;
  int lastDocDelta;
  uint16_t lastWeight;

public:
  explicit SparseDocWeightStream(int docid, uint16_t weight)
    : lastDoc(docid), docFreq(1), lastDocDelta(docid), lastWeight(weight) {}

  SparseDocWeightStream(const SparseDocWeightStream&) = delete;
  SparseDocWeightStream(SparseDocWeightStream&&) = delete;

  int32_t getLastDoc() const { return lastDoc; }

  void addDoc(MemPool& pool, int docid, uint16_t weight) {
    int delta = docid - lastDoc;
    assert(delta > 0);
    docs.writeVInt(pool, lastDocDelta);
    docs.writeVInt(pool, lastWeight);
    lastDocDelta = delta;
    lastDoc = docid;
    lastWeight = weight;
    ++docFreq;
  }

  template <class Sink>
  void pushDocs(MemPool& pool, Sink& sink) {
    StreamReader dstream(docs, pool);
    int docid = 0;
    [[maybe_unused]] int handled = 0;
    bool readLast = false;
    do {
      int delta;
      uint16_t w;
      if (!dstream.eof()) {
        delta = dstream.readVint();
        w = (uint16_t)dstream.readVint();
      } else {
        delta = lastDocDelta;
        w = lastWeight;
        readLast = true;
      }
      docid += delta;
      handled++;
      sink.addDoc(docid, (int32_t)w);
    } while (!readLast);
    assert(handled == docFreq);
  }
} LUXIR_UNALIGNED_END;


class SparseVectorHandler final : public Inverter::IndexHandler {
  friend Inverter;

  TermValHash<SparseDocWeightStream> termsHash;
  std::vector<int32_t> docs;

public:
  SparseVectorHandler(Inverter& inverter, std::string_view fieldName,
                      const std::shared_ptr<FieldType>& fieldType, SpaceOrdinal space)
    : IndexHandler(PackedTerm(inverter.pool, fieldName), fieldType, space),
      termsHash(inverter.pool, 4) {}

  ~SparseVectorHandler() override = default;

  void index(Inverter& inverter, const IndexVal& val) override {
    auto* map = std::get_if<luxir::api::Map>(&val.kind);
    if (map) {
      indexMap(inverter, *map);
      return;
    }
    if (std::holds_alternative<std::monostate>(val.kind) ||
        std::holds_alternative<google::protobuf::NullValue>(val.kind)) {
      return;
    }
    unsupportedValue("input (expected map)");
  }

private:
  void indexTerm(Inverter& inverter, std::string_view term, uint16_t f16) {
    PackedTerm::TermBuffer scratch;
    auto fitted = PackedTerm::fitTerm(fieldType->longTerms, term, scratch);
    if (!fitted) {
      throw DocumentError(fmt::format("Field '{}': sparse vector term is {} bytes; maximum is {}",
                                      std::string_view(fieldName), term.size(), PackedTerm::MAX_LEN));
    }
    int docid = inverter.getDoc();
    if (docs.empty() || docs.back() != docid) docs.push_back(docid);
    auto [entry, inserted] = termsHash.try_emplace(*fitted, docid, f16);
    if (!inserted) {
      if (entry->val().getLastDoc() == docid) {
        throw DocumentError(fmt::format("Field '{}': duplicate term in sparse vector",
                                        std::string_view(fieldName)));
      }
      entry->val().addDoc(termsHash.getMemPool(), docid, f16);
    }
    accountExtraRam(inverter, termsHash.memSize() + docs.capacity() * sizeof(int32_t));
  }

  static uint16_t validateAndEncodeDouble(double w, std::string_view fieldName) {
    if (!(w > 0.0) || !std::isfinite(w)) {
      throw DocumentError(fmt::format(
          "Field '{}': sparse vector weight must be finite and > 0, got {}",
          fieldName, w));
    }
    float f = (float)w;
    if (f == 0.0f) f = std::numeric_limits<float>::denorm_min();
    if (!std::isfinite(f)) f = 65504.0f;
    return encodeF16(f);
  }

  static bool isParallelArrayFormat(const luxir::api::Map& map) {
    if (map.fields.size() != 2) return false;
    bool hasIndicesArr = false;
    bool hasValuesArr = false;
    for (auto& [key, valRef] : map.fields) {
      const auto& v = *valRef;
      if (key == "indices") {
        hasIndicesArr = std::holds_alternative<luxir::api::ArrInt>(v.kind);
      } else if (key == "values") {
        hasValuesArr = std::holds_alternative<luxir::api::ArrFloat>(v.kind)
                    || std::holds_alternative<luxir::api::ArrDouble>(v.kind)
                    || std::holds_alternative<luxir::api::ArrInt>(v.kind);
      }
    }
    return hasIndicesArr && hasValuesArr;
  }

  void indexMap(Inverter& inverter, const luxir::api::Map& map) {
    if (isParallelArrayFormat(map)) {
      indexParallelArrays(inverter, map);
    } else {
      indexStringMap(inverter, map);
    }
  }

  void indexStringMap(Inverter& inverter, const luxir::api::Map& map) {
    for (auto& [key, valRef] : map.fields) {
      if (key.empty()) {
        throw DocumentError(fmt::format("Field '{}': empty term in sparse vector",
                                        std::string_view(fieldName)));
      }
      double w;
      const auto& v = *valRef;
      if (auto* d = std::get_if<double>(&v.kind)) {
        w = *d;
      } else if (auto* f = std::get_if<float>(&v.kind)) {
        w = (double)*f;
      } else if (auto* i = std::get_if<int64_t>(&v.kind)) {
        w = (double)*i;
      } else {
        throw DocumentError(fmt::format(
            "Field '{}': sparse vector weight for term '{}' must be a number",
            std::string_view(fieldName), key));
      }
      if (w == 0.0) continue;
      uint16_t f16 = validateAndEncodeDouble(w, std::string_view(fieldName));
      char nsBuf[1 + key.size()];
      nsBuf[0] = SPARSE_NS_STR;
      std::memcpy(nsBuf + 1, key.data(), key.size());
      indexTerm(inverter, std::string_view(nsBuf, 1 + key.size()), f16);
    }
  }

  void indexParallelArrays(Inverter& inverter, const luxir::api::Map& map) {
    const luxir::api::Val* indicesVal = nullptr;
    const luxir::api::Val* valuesVal = nullptr;
    for (auto& [key, valRef] : map.fields) {
      if (key == "indices") indicesVal = &*valRef;
      else if (key == "values") valuesVal = &*valRef;
    }

    std::span<const int64_t> indicesI64;
    if (auto* arr = std::get_if<luxir::api::ArrInt>(&indicesVal->kind)) {
      indicesI64 = arr->v;
    }

    size_t valCount = 0;
    bool valIsFloat = false;
    bool valIsDouble = false;
    std::span<const float> valuesFloat;
    std::span<const double> valuesDouble;
    std::span<const int64_t> valuesInt;
    if (auto* arr = std::get_if<luxir::api::ArrFloat>(&valuesVal->kind)) {
      valuesFloat = arr->v;
      valCount = arr->v.size();
      valIsFloat = true;
    } else if (auto* arr = std::get_if<luxir::api::ArrDouble>(&valuesVal->kind)) {
      valuesDouble = arr->v;
      valCount = arr->v.size();
      valIsDouble = true;
    } else if (auto* arr = std::get_if<luxir::api::ArrInt>(&valuesVal->kind)) {
      valuesInt = arr->v;
      valCount = arr->v.size();
    }

    if (indicesI64.size() != valCount) {
      throw DocumentError(fmt::format(
          "Field '{}': 'indices' and 'values' must have the same length ({} vs {})",
          std::string_view(fieldName), indicesI64.size(), valCount));
    }

    char termBuf[5];
    termBuf[0] = SPARSE_NS_INT;
    for (size_t i = 0; i < indicesI64.size(); i++) {
      int64_t idx = indicesI64[i];
      if (idx < 0 || idx > (int64_t)INT32_MAX) {
        throw DocumentError(fmt::format(
            "Field '{}': sparse vector index {} out of range [0, {}]",
            std::string_view(fieldName), idx, INT32_MAX));
      }
      double w;
      if (valIsFloat) w = (double)valuesFloat[i];
      else if (valIsDouble) w = valuesDouble[i];
      else w = (double)valuesInt[i];
      if (w == 0.0) continue;
      uint16_t f16 = validateAndEncodeDouble(w, std::string_view(fieldName));
      uint32_t idx32 = (uint32_t)idx;
      termBuf[1] = (char)(idx32 >> 24);
      termBuf[2] = (char)(idx32 >> 16);
      termBuf[3] = (char)(idx32 >> 8);
      termBuf[4] = (char)(idx32);
      indexTerm(inverter, std::string_view(termBuf, 5), f16);
    }
  }

public:
  void flush(Inverter& inverter) override {
    auto sz = termsHash.size();
    if (sz == 0) return;

    auto terms = sortForFlush(inverter, termsHash);

    PostingsWriter::IndexFieldInfo& fieldInfo = inverter.getPostingsWriter().addField(space, fieldName);
    fieldInfo.header.type = fieldType->type();
    fieldInfo.header.flags = fieldType->segmentFlags();
    fieldInfo.header.typeParameters = fieldType->segmentTypeParameters();

    TextWriter textWriter(inverter.getPostingsWriter());
    textWriter.startField(space, fieldInfo);
    for (size_t tnum = 0; tnum < sz; tnum++) {
      auto term = terms[tnum];
      textWriter.startTerm(term);
      term.val().pushDocs(inverter.pool, textWriter);
      textWriter.endTerm(term);
    }
    fieldInfo.setPostings(textWriter.endField());
    fieldInfo.setPresence(PresenceWriter::write(inverter.pool, inverter.getPostingsWriter(), space, (int32_t)docs.size(),
        [&](auto&& accept) { for (int32_t doc : docs) accept(doc); }));
    termsHash.free();
  }
};

} // namespace luxir::handler
