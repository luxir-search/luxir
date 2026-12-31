// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/OperationReadScope.h"
#include <gtest/gtest.h>

#include <faiss/Index.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/MetricType.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "luxir/api/build.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/api/padded_input.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/reader/AuxReader.h"
#include "luxir/reader/OverlayKinds.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/TestOverlayAuxReader.h"
#include "luxir/reader/VectorAuxReader.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/IndexReader.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/FileIOException.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/StrictStorage.h"
#include "test/ReferenceStorage.h"
#include "test/ReferenceCacheCore.h"
#include "luxir/store/ReadScopeBinding.h"
#include "test/SchemaBuilder.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

class IndexReaderAuxTest : public LuxirTest {
public:
  IndexReaderAuxTest() { TestOverlayAuxReader::enabledForTests = true; }

protected:
  void SetUp() override {
    auto col = luxirNode->getCollection("main");
    col->setSchema(Schema::createDefaultSchema());
  }

  // Install a schema where _v has metric=L2 so the suffix-rule fields
  // (e.g. "embedding_v") become eligible for FAISS aux indexing.
  static void enableL2OnVecSuffix(Collection& col,
                                  std::optional<api::VectorAnnDef> ann = std::nullopt,
                                  int32_t dims = 0) {
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = luxir::api::FieldDef_::FieldClass::VECTOR;
    f.column = true;
    f.metric = luxir::api::VectorMetric::L2;
    f.ann = ann;
    if (dims > 0) f.dims = dims;
    b.set(col);
  }

  static void enableCosineOnVecSuffix(Collection& col, bool normalizeOnWrite,
                                      std::optional<api::VectorAnnDef> ann = std::nullopt,
                                      int32_t dims = 0) {
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = luxir::api::FieldDef_::FieldClass::VECTOR;
    f.column = true;
    f.metric = luxir::api::VectorMetric::COSINE;
    f.normalize_on_write = normalizeOnWrite;
    f.ann = ann;
    if (dims > 0) f.dims = dims;
    b.set(col);
  }
};

namespace {

std::vector<const luxir::api::AuxIndexInfo*> vectorOverlays(const luxir::api::IndexInfo& info) {
  std::vector<const luxir::api::AuxIndexInfo*> out;
  for (const auto& seg : info.segments) {
    for (const auto& overlay : seg.overlays) {
      if (overlay.kind == VectorIndexBuilder::KIND) out.push_back(&overlay);
    }
  }
  return out;
}

// Registry split: per-segment overlays are looked up via Segment::getAuxReader,
// never via the index-level registry.  Returns the first segment's reader
// holding the named overlay (nullptr if none).
std::shared_ptr<AuxReader> firstSegmentAux(IndexReader& reader, std::string_view name) {
  for (auto& seg : reader.segments()) {
    if (auto aux = seg.getAuxReader(name)) return aux;
  }
  return nullptr;
}

const luxir::api::AuxIndexInfo& onlyVectorOverlay(const luxir::api::IndexInfo& info) {
  auto overlays = vectorOverlays(info);
  EXPECT_EQ(overlays.size(), 1u);
  return *overlays[0];
}

} // namespace

// Minimal happy path: build an aux index, open an IndexReader, and verify the
// AuxReader is present, dispatched to VectorAuxReader, and the FAISS index
// round-trips through deserialize_index correctly.
TEST_F(IndexReaderAuxTest, opensVectorAuxAfterBuild) {
  IvfTestGuard guard;
  CollectionHelper h("main");
  enableL2OnVecSuffix(h.collection(), pqAnn(2, 1, 1), 4);

  std::vector<std::vector<float>> vecs;
  vecs.reserve(80);
  for (int i = 0; i < 80; i++) {
    vecs.push_back({(float)i, 1.0f, 0.0f, 0.0f});
  }
  for (size_t i = 0; i < vecs.size(); i++) {
    h.index(flatdoc("id", "doc" + std::to_string(i), "embedding_v", vecs[i]));
  }
  h.commit({"*"});

  auto& dir = h.getIndexWriter()->dir;
  auto reader = std::make_shared<IndexReader>(dir);

  // Registry split guard: segment overlays are NOT in the index-level
  // registry (their names repeat per segment); index-level lookup says null.
  EXPECT_EQ(reader->auxReaders().size(), 0u);
  EXPECT_EQ(reader->getAuxReader("vec.embedding_v"), nullptr);
  auto aux = firstSegmentAux(*reader, "vec.embedding_v");
  ASSERT_NE(aux, nullptr);
  EXPECT_EQ(aux->getKind(), VectorAuxReader::KIND);

  auto* vaux = dynamic_cast<VectorAuxReader*>(aux.get());
  ASSERT_NE(vaux, nullptr);
  EXPECT_EQ(vaux->getField(), "embedding_v");
  EXPECT_EQ(vaux->getDims(), 4);
  EXPECT_EQ(vaux->getMetric(), (int32_t)luxir::api::VectorMetric::L2);

  auto* idx = vaux->getFaissIndex();
  ASSERT_NE(idx, nullptr);
  EXPECT_EQ(idx->d, 4);
  EXPECT_EQ(idx->ntotal, (faiss::idx_t)vecs.size());
  EXPECT_EQ(idx->metric_type, faiss::METRIC_L2);
}

// A cached overlay pins nothing while it lives: its load reads the FAISS
// header, the list sizes and the footer in one round and releases them, and
// FAISS's own list reads copy what they pin. After its bytes are evicted it
// reads them again and answers as before.
TEST_F(IndexReaderAuxTest, cachedOverlayPinsNothingAfterLoadOrSearch) {
  IvfTestGuard guard;
  for (const auto& ann : {pqAnn(2, 1, 1), rabitqAnn(2), rabitqAnn(2, 4)}) {
    CollectionHelper h("main");
    h.clear();
    enableL2OnVecSuffix(h.collection(), ann, 4);
    for (int i = 0; i < 80; ++i) {
      h.index(flatdoc("id", std::to_string(i), "embedding_v",
          std::vector<float>{(float)(i % 10), (float)(i / 10), 1, 0.5f}));
    }
    h.commit({"*"});
    auto& dir = h.getIndexWriter()->dir;
    auto durable = readDurableIndexInfo(dir);
    auto info = onlyVectorOverlay(durable.info);
    auto bytes = dir.readAll(info.files[0].name);
    ASSERT_TRUE(bytes);
    RAMDir copy;
    auto write = [&] {
      auto file = copy.createFile("overlay");
      OutputStream out(file.get());
      out.write(bytes->data(), bytes->size());
      out.close();
      copy.finishFile(*file);
    };
    write();
    ReferenceStorage storage;
    auto file = storage.open(copy.openSource("overlay"));
    std::weak_ptr<InputFile> original = file;
    std::shared_ptr<VectorAuxReader> aux;
    std::array<float, 4> query{}, distances{};
    std::array<faiss::idx_t, 4> labels{};
    std::vector<uint8_t> codes;
    std::vector<float> amplitudes;
    auto listAmplitudes = [&](size_t list) {
      return aux->getLists().withList(list, [](const OverlayInvertedLists::List& l) {
        return std::vector<float>(l.amplitudes, l.amplitudes + l.count);
      });
    };
    auto expectNothingPinned = [&] {
      for (const auto& chunk : referenceResidentChunks(storage.engine())) EXPECT_EQ(0u, chunk.pins);
    };
    {
      ResourceReadScope request(ReadRole::REQUEST);
      ReadFrameBinding binding(ReadFrame::independent(&request.scope));
      aux = VectorAuxReader::open(std::move(file), info);
      EXPECT_TRUE(referenceResidentChunks(storage.engine()).empty());  // the open reads nothing
      auto* index = dynamic_cast<faiss::IndexIVF*>(aux->getFaissIndex());
      ASSERT_TRUE(index);
      EXPECT_FALSE(index->own_invlists);
      expectNothingPinned();
      const auto& lists = aux->getLists();
      for (size_t i = 0; i < lists.nlist; ++i) {
        faiss::InvertedLists::ScopedCodes listCodes(&lists, i);
        codes.insert(codes.end(), listCodes.get(), listCodes.get() + lists.list_size(i) * lists.code_size);
        if (aux->isRaBitQ()) {
          auto values = listAmplitudes(i);
          EXPECT_EQ(values.size(), lists.list_size(i));
          amplitudes.insert(amplitudes.end(), values.begin(), values.end());
        }
      }
      index->search(1, query.data(), labels.size(), distances.data(), labels.data());
    }
    ASSERT_FALSE(original.expired());
    expectNothingPinned();
    ASSERT_TRUE(copy.deleteFile("overlay"));
    write();
    auto replacement = VectorAuxReader::open(storage.open(copy.openSource("overlay")), info);
    EXPECT_NE(aux->getFaissIndex(), replacement->getFaissIndex());
    replacement.reset();
    discardReferenceUnpinned(storage.engine());
    EXPECT_TRUE(referenceResidentChunks(storage.engine()).empty());
    {
      ResourceReadScope request(ReadRole::REQUEST);
      ReadFrameBinding binding(ReadFrame::independent(&request.scope));
      const auto& lists = aux->getLists();
      size_t codeOffset = 0, amplitudeOffset = 0;
      for (size_t i = 0; i < lists.nlist; ++i) {
        auto length = lists.list_size(i) * lists.code_size;
        faiss::InvertedLists::ScopedCodes listCodes(&lists, i);
        EXPECT_EQ(0, std::memcmp(codes.data() + codeOffset, listCodes.get(), length));
        codeOffset += length;
        if (aux->isRaBitQ()) {
          for (float value : listAmplitudes(i)) EXPECT_EQ(amplitudes[amplitudeOffset++], value);
        }
      }
      std::array<float, 4> repeatedDistances{};
      std::array<faiss::idx_t, 4> repeatedLabels{};
      aux->getFaissIndex()->search(1, query.data(), repeatedLabels.size(), repeatedDistances.data(), repeatedLabels.data());
      EXPECT_EQ(labels, repeatedLabels);
      EXPECT_EQ(distances, repeatedDistances);
    }
    expectNothingPinned();
    aux.reset();
    EXPECT_TRUE(original.expired());
  }
}

// A list's amplitudes are validated on its first use, not at open: a corrupt
// amplitude fails every use of its list, and the other lists still read.
// Opened for a segment, it is that segment's corruption.
TEST_F(IndexReaderAuxTest, invalidAmplitudesFailOnFirstListUse) {
  IvfTestGuard guard;
  for (int bits : {1, 4}) {
    CollectionHelper h("main");
    h.clear();
    enableL2OnVecSuffix(h.collection(), rabitqAnn(2, bits), 4);
    for (int i = 0; i < 32; i++) {
      h.index(flatdoc("id", std::to_string(i), "embedding_v",
          std::vector<float>{(float)i, 1, 2, 3}));
    }
    h.commit({"*"});
    auto& dir = h.getIndexWriter()->dir;
    auto durable = readDurableIndexInfo(dir);
    auto info = onlyVectorOverlay(durable.info);
    auto payload = dir.readAll(info.files[0].name, {.expectSynced = true}).value();
    auto footer = VectorAuxListsFooter::fromFileTail(payload.data(), payload.size(), info.name);
    EXPECT_EQ(footer.amplitudeCount, 1);
    EXPECT_THROW(VectorAuxListsFooter::fromFileTail(payload.data(), payload.size() - 4, info.name),
                 std::runtime_error);
    // The first non-empty list's first amplitude.
    const int64_t* sizes = (const int64_t*)(payload.data() + footer.sizesOffset());
    size_t corrupt = 0;
    uint64_t offset = footer.listsOffset();
    while (sizes[corrupt] == 0) offset = footer.listEnd(offset, (uint64_t)sizes[corrupt++]);
    offset += footer.amplitudesOffsetIn((uint64_t)sizes[corrupt]);
    auto copied = info.files[0];
    copied.name = "invalid-amplitude";
    info.files = std::span(&copied, 1);
    auto use = [](const VectorAuxReader& aux, size_t list) {
      aux.getLists().withList(list, [&](const OverlayInvertedLists::List& l) { aux.amplitudes(list, l); });
    };
    for (float bad : {-1.0f, INFINITY, NAN}) {
      std::memcpy(payload.data() + offset, &bad, sizeof(bad));
      auto out = dir.createFile("invalid-amplitude");
      OutputStream os;
      os.setFile(&*out);
      os.write(payload.data(), payload.size());
      os.close();
      dir.finishFile(*out);
      std::string synced[] = {"invalid-amplitude"};
      dir.sync(synced);
      auto aux = VectorAuxReader::open(dir, info, false);
      ASSERT_NE(aux->getFaissIndex(), nullptr);
      for (int attempt = 0; attempt < 2; attempt++) EXPECT_THROW(use(*aux, corrupt), std::runtime_error);
      for (size_t list = 0; list < (size_t)footer.nlist; list++) {
        if (list != corrupt) { EXPECT_NO_THROW(use(*aux, list)); }
      }
      auto owned = VectorAuxReader::open(dir.openFile("invalid-amplitude"), info, "s1");
      EXPECT_THROW(use(*owned, corrupt), SegmentCorruptError);
      dir.deleteFile("invalid-amplitude");
    }
  }
}

TEST_F(IndexReaderAuxTest, vectorHeaderMustMatchCopiedMetadata) {
  IvfTestGuard guard;
  for (const auto& ann : {pqAnn(2, 1, 1), rabitqAnn(2), rabitqAnn(2, 4)}) {
    CollectionHelper h("main");
    h.clear();
    enableL2OnVecSuffix(h.collection(), ann, 4);
    for (int i = 0; i < 80; i++) {
      h.index(flatdoc("id", std::to_string(i), "embedding_v",
          std::vector<float>{(float)(i % 10), (float)(i / 10), 1, 0.5f}));
    }
    h.commit({"*"});
    auto& dir = h.getIndexWriter()->dir;
    auto durable = readDurableIndexInfo(dir);
    const auto& original = onlyVectorOverlay(durable.info);
    auto meta = VectorAuxMeta::fromBytes(std::string_view(
        (const char*)original.opaque_meta.data(), original.opaque_meta.size()), original.name);
    for (bool bits : {false, true}) {
      if (bits && ann.codec == api::VectorAnnDef::Codec::PQ) continue;
      auto changed = meta;
      if (bits) changed.rabitqBits++;
      else changed.nlist++;
      std::string bytes = changed.toBytes();
      auto copied = original;
      copied.opaque_meta = std::as_bytes(std::span(bytes.data(), bytes.size()));
      auto aux = VectorAuxReader::open(dir, copied, false);
      // callOnce retries must leave the partially loaded index safe.
      for (int attempt = 0; attempt < 2; attempt++) {
        try {
          aux->getFaissIndex();
          FAIL() << "Accepted mismatched metadata";
        } catch (const std::runtime_error& e) {
          std::string message = e.what();
          EXPECT_NE(message.find(original.name), std::string::npos);
          if (bits) {
            EXPECT_NE(message.find("RaBitQ bits mismatch"), std::string::npos);
            EXPECT_NE(message.find("index has " + std::to_string(meta.rabitqBits)), std::string::npos);
            EXPECT_NE(message.find("opaque_meta says " + std::to_string(changed.rabitqBits)), std::string::npos);
          } else {
            // The footer records nlist too, and is checked first.
            EXPECT_NE(message.find("does not match its metadata"), std::string::npos);
            EXPECT_NE(message.find("nlist=" + std::to_string(changed.nlist) + ")"), std::string::npos);
          }
        }
      }
      // Opened for a segment, a header found invalid at first search is that segment's corruption.
      auto owned = VectorAuxReader::open(dir.openFile(copied.files[0].name, {.expectSynced = true}), copied, "s1");
      EXPECT_THROW(owned->getFaissIndex(), SegmentCorruptError);
    }
    if (ann.codec == api::VectorAnnDef::Codec::RABITQ) {
      auto changed = meta;
      changed.rotationKind = 99;
      std::string bytes = changed.toBytes();
      auto copied = original;
      copied.opaque_meta = std::as_bytes(std::span(bytes.data(), bytes.size()));
      auto aux = VectorAuxReader::open(dir, copied, false);
      EXPECT_THROW(aux->getFaissIndex(), std::runtime_error);
    }
    // The metadata places the open's reads; a header length that disagrees
    // with the footer fails the load.
    {
      auto changed = meta;
      changed.faissHeaderBytes += 8;
      std::string bytes = changed.toBytes();
      auto copied = original;
      copied.opaque_meta = std::as_bytes(std::span(bytes.data(), bytes.size()));
      EXPECT_THROW(VectorAuxReader::open(dir, copied, false)->getFaissIndex(), std::runtime_error);
      auto owned = VectorAuxReader::open(dir.openFile(copied.files[0].name, {.expectSynced = true}), copied, "s1");
      EXPECT_THROW(owned->getFaissIndex(), SegmentCorruptError);
    }
    auto healthy = VectorAuxReader::open(dir, original, false);
    EXPECT_NE(healthy->getFaissIndex(), nullptr);
    auto payload = dir.readAll(original.files[0].name, {.expectSynced = true}).value();
    auto footer = VectorAuxListsFooter::fromFileTail(payload.data(), payload.size(), original.name);
    EXPECT_EQ(footer.faissHeaderBytes, meta.faissHeaderBytes);
    EXPECT_EQ(footer.blockBytes > 0, meta.listLayout == VectorAuxMeta::LIST_ROWS_AND_BLOCKS);
    EXPECT_EQ(meta.listLayout == VectorAuxMeta::LIST_ROWS_AND_BLOCKS, meta.engine == VectorAuxMeta::ENGINE_IVFRABITQ && meta.rabitqBits == 1
              && RaBitQScorer::blockKernel(4));
    for (int corrupt = 0; corrupt < 5; corrupt++) {
      auto bad = footer;
      if (corrupt == 0) bad.version--;
      if (corrupt == 1) bad.amplitudeCount = 3;
      if (corrupt == 2) bad.ntotal = INT64_MAX;
      if (corrupt == 3) bad.codeSize = INT64_MAX;
      if (corrupt == 4) bad.blockBytes = INT64_MAX;
      auto damaged = payload;
      std::memcpy(damaged.data() + damaged.size() - sizeof(bad), &bad, sizeof(bad));
      EXPECT_THROW(VectorAuxListsFooter::fromFileTail(damaged.data(), damaged.size(), original.name), std::runtime_error);
    }
  }
}

// An overlay of another layout version, whether its metadata or its footer
// says so, fails the same way: a runtime_error outside a segment, and the
// segment's SegmentCorruptError within one, so the first use of a REQUIRED
// overlay fails its queries either way.
TEST_F(IndexReaderAuxTest, vectorLayoutVersionMismatchFailsAlike) {
  IvfTestGuard guard;
  CollectionHelper h("main");
  enableL2OnVecSuffix(h.collection(), rabitqAnn(2), 4);
  for (int i = 0; i < 40; i++) {
    h.index(flatdoc("id", std::to_string(i), "embedding_v", std::vector<float>{(float)i, 1, 2, 3}));
  }
  h.commit({"*"});
  auto& dir = h.getIndexWriter()->dir;
  auto durable = readDurableIndexInfo(dir);
  const auto& original = onlyVectorOverlay(durable.info);
  auto meta = VectorAuxMeta::fromBytes(std::string_view(
      (const char*)original.opaque_meta.data(), original.opaque_meta.size()), original.name);
  auto firstUse = [&](const api::AuxIndexInfo& info, std::string_view segment) {
    auto file = dir.openFile(info.files[0].name, {.expectSynced = true});
    VectorAuxReader::open(std::move(file), info, segment)->getFaissIndex();
  };
  // The metadata's version.
  auto oldMeta = meta;
  oldMeta.version--;
  std::string bytes = oldMeta.toBytes();
  auto metaCopy = original;
  metaCopy.opaque_meta = std::as_bytes(std::span(bytes.data(), bytes.size()));
  EXPECT_THROW(firstUse(metaCopy, {}), std::runtime_error);
  EXPECT_THROW(firstUse(metaCopy, "s1"), SegmentCorruptError);
  // The footer's version.
  auto payload = dir.readAll(original.files[0].name, {.expectSynced = true}).value();
  auto footer = VectorAuxListsFooter::fromFileTail(payload.data(), payload.size(), original.name);
  footer.version--;
  std::memcpy(payload.data() + payload.size() - sizeof(footer), &footer, sizeof(footer));
  auto out = dir.createFile("old-footer");
  OutputStream os;
  os.setFile(&*out);
  os.write(payload.data(), payload.size());
  os.close();
  dir.finishFile(*out);
  std::string synced[] = {"old-footer"};
  dir.sync(synced);
  auto renamed = original.files[0];
  renamed.name = "old-footer";
  auto footerCopy = original;
  footerCopy.files = std::span(&renamed, 1);
  EXPECT_THROW(firstUse(footerCopy, {}), std::runtime_error);
  EXPECT_THROW(firstUse(footerCopy, "s1"), SegmentCorruptError);
  EXPECT_NO_THROW(firstUse(original, "s1"));
}

// mmap residency: only the IVF header (coarse quantizer + PQ codebooks) is
// deserialized into RAM; the list payloads are served zero-copy from the aux
// file's memory view through OverlayInvertedLists.  Guards against silently
// falling back to a RAM-resident ArrayInvertedLists, and verifies the list
// payloads written in Luxir's own layout round-trip (every segment-local
// valueRank appears exactly once across the lists).
TEST_F(IndexReaderAuxTest, ivfListsAreServedFromFileView) {
  IvfTestGuard guard;
  CollectionHelper h("main");
  enableL2OnVecSuffix(h.collection(), pqAnn(2, 1, 1), 4);

  constexpr int N = 81;  // odd, so the uint32 id section is padded before the codes
  for (int i = 0; i < N; i++) {
    h.index(flatdoc("id", "doc" + std::to_string(i), "embedding_v",
                    std::vector<float>{(float)(i % 10), (float)(i / 10), 1.0f, 0.5f}));
  }
  h.commit({"*"});

  auto reader = std::make_shared<IndexReader>(h.getIndexWriter()->dir);
  auto aux = firstSegmentAux(*reader, "vec.embedding_v");
  ASSERT_NE(aux, nullptr);
  auto* vaux = dynamic_cast<VectorAuxReader*>(aux.get());
  ASSERT_NE(vaux, nullptr);

  auto* ivf = dynamic_cast<faiss::IndexIVF*>(vaux->getFaissIndex());
  ASSERT_NE(ivf, nullptr);
  auto* lists = dynamic_cast<OverlayInvertedLists*>(ivf->invlists);
  ASSERT_NE(lists, nullptr);  // ArrayInvertedLists here = deserialized copy
  EXPECT_EQ((int64_t)lists->compute_ntotal(), (int64_t)N);

  std::vector<int> seen(N, 0);
  for (size_t l = 0; l < lists->nlist; l++) {
    auto ids = lists->withList(l, [](const OverlayInvertedLists::List& list) {
      return std::vector<uint32_t>(list.ids, list.ids + list.count);
    });
    faiss::InvertedLists::ScopedIds wide(lists, l);
    for (size_t j = 0; j < ids.size(); j++) {
      ASSERT_LT(ids[j], (uint32_t)N);
      EXPECT_EQ(wide[j], (faiss::idx_t)ids[j]);
      EXPECT_EQ(lists->get_single_id(l, j), (faiss::idx_t)ids[j]);
      seen[ids[j]]++;
    }
  }
  for (int i = 0; i < N; i++) {
    EXPECT_EQ(seen[i], 1) << "valueRank " << i;
  }

  // Each list is contiguous: an odd count of four-byte ids leaves 4 pad bytes
  // before its 8-aligned codes, and its one-byte codes are padded to 8 before
  // the next list, so the lists end exactly at the footer.
  auto& dir = h.getIndexWriter()->dir;
  auto durable = readDurableIndexInfo(dir);
  const auto& info = onlyVectorOverlay(durable.info);
  auto file = dir.openFile(info.files[0].name, {.expectSynced = true});
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*file, 0, file->size(), PartKind::CONTROL).whole());
  auto footer = VectorAuxListsFooter::fromFileTail(hold.data(), hold.size(), info.name);
  EXPECT_EQ(footer.ntotal, N);
  EXPECT_EQ(footer.codeSize, 1);
  EXPECT_EQ(footer.codesOffsetIn(81), 81 * sizeof(uint32_t) + 4);
  EXPECT_EQ(footer.listEnd(8, 81), 8 + 81 * sizeof(uint32_t) + 4 + 88);
  const int64_t* sizes = (const int64_t*)(hold.data() + footer.sizesOffset());
  uint64_t end = footer.listsOffset();
  for (int64_t l = 0; l < footer.nlist; l++) end = footer.listEnd(end, (uint64_t)sizes[l]);
  EXPECT_EQ(end, hold.size() - sizeof(VectorAuxListsFooter));
}

// Pins the per-index RAM contract the memory story relies on: faiss::read_index
// RECOMPUTES the IVFPQ precomputed distance table at open for METRIC_L2 +
// by_residual (nlist * M * 256 floats - the largest resident piece for L2
// fields), and allocates NOTHING for inner-product metrics.  Cosine maps to
// METRIC_INNER_PRODUCT over unit vectors, so cosine fields must stay
// table-free.  If a FAISS upgrade changes either side, this fails and the
// residency accounting (and docs) need a fresh look.
TEST_F(IndexReaderAuxTest, cosineSkipsL2PrecomputedTable) {
  IvfTestGuard guard;

  // Keeps the reader + aux alive alongside the borrowed index pointer (the
  // VectorAuxReader owns the faiss::Index and the mmap lists behind it).
  struct OpenedIvfPq {
    std::shared_ptr<IndexReader> reader;
    std::shared_ptr<AuxReader> aux;
    faiss::IndexIVFPQ* ivfpq = nullptr;
  };
  auto openIvfPq = [](CollectionHelper& h) {
    OpenedIvfPq out;
    out.reader = std::make_shared<IndexReader>(h.getIndexWriter()->dir);
    out.aux = firstSegmentAux(*out.reader, "vec.embedding_v");
    EXPECT_NE(out.aux, nullptr);
    auto* vaux = dynamic_cast<VectorAuxReader*>(out.aux.get());
    EXPECT_NE(vaux, nullptr);
    if (vaux != nullptr) {
      out.ivfpq = dynamic_cast<faiss::IndexIVFPQ*>(vaux->getFaissIndex());
    }
    return out;
  };
  auto indexDocs = [](CollectionHelper& h) {
    for (int i = 0; i < 80; i++) {
      h.index(flatdoc("id", "doc" + std::to_string(i), "embedding_v",
                      std::vector<float>{(float)(i % 10), (float)(i / 10), 1.0f, 0.5f}));
    }
    h.commit({"*"});
  };

  {
    CollectionHelper h("main");
    enableCosineOnVecSuffix(h.collection(), true, pqAnn(2, 1, 1), 4);
    indexDocs(h);
    auto opened = openIvfPq(h);
    ASSERT_NE(opened.ivfpq, nullptr);
    EXPECT_EQ(opened.ivfpq->metric_type, faiss::METRIC_INNER_PRODUCT);
    EXPECT_EQ(opened.ivfpq->precomputed_table.size(), 0u);
  }
  {
    CollectionHelper h("main");
    h.clear();
    enableL2OnVecSuffix(h.collection(), pqAnn(2, 1, 1), 4);
    indexDocs(h);
    auto opened = openIvfPq(h);
    ASSERT_NE(opened.ivfpq, nullptr);
    EXPECT_EQ(opened.ivfpq->metric_type, faiss::METRIC_L2);
    EXPECT_GT(opened.ivfpq->precomputed_table.size(), 0u);
  }
  for (int lists : {40, 41}) {
    CollectionHelper h("main");
    h.clear();
    enableL2OnVecSuffix(h.collection(), pqAnn(lists, 4, 1), 4);
    indexDocs(h);
    auto opened = openIvfPq(h);
    ASSERT_NE(opened.ivfpq, nullptr);
    EXPECT_EQ(opened.ivfpq->use_precomputed_table, lists == 40 ? 1 : -1);
    EXPECT_EQ(opened.ivfpq->precomputed_table.size(), lists == 40 ? 320u : 0u);
  }
}

// No aux entries -> reader has no aux readers (default schema, no metric).
TEST_F(IndexReaderAuxTest, noAuxEntriesIsEmpty) {
  CollectionHelper h("main");

  h.index(flatdoc("id", std::string("a"), "embedding_v", std::vector<float>{1, 2, 3}),
          UpdateMessage::COMMIT);

  auto reader = std::make_shared<IndexReader>(h.getIndexWriter()->dir);
  EXPECT_EQ(reader->auxReaders().size(), 0u);
  EXPECT_EQ(reader->getAuxReader("vec.embedding_v"), nullptr);
}

// Verifies that an IndexReader opened after a tiny commit still sees the
// carried overlay for the surviving segment.
TEST_F(IndexReaderAuxTest, opensCleanlyAfterTinyCommitCarryForward) {
  IvfTestGuard guard;
  CollectionHelper h("main");
  enableL2OnVecSuffix(h.collection(), pqAnn(2, 0, 1));

  // First commit + build.
  for (int i = 0; i < 80; i++) {
    h.index(flatdoc("id", "doc" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 1.0f, 0.0f}));
  }
  h.commit({"*"});

  auto& dir = h.getIndexWriter()->dir;

  // Sanity: aux file is referenced and present after the first commit.
  {
    auto reader = std::make_shared<IndexReader>(dir);
    ASSERT_NE(firstSegmentAux(*reader, "vec.embedding_v"), nullptr);
  }

  // Simulate the race: the IndexInfo we're about to parse references file F1,
  // but a concurrent commit's cleanup has already deleted F1.  We approximate
  // this by physically deleting the aux file *and* publishing a newer commit
  // (which the retry will land on).  The retry loop should not crash and
  // should successfully resolve to the new commit's aux readers.
  std::string oldFile;
  {
    auto reader1 = std::make_shared<IndexReader>(dir);
    auto aux = firstSegmentAux(*reader1, "vec.embedding_v");
    ASSERT_NE(aux, nullptr);
    // Find the file referenced by this aux entry via the on-disk IndexInfo.
    auto loaded = readDurableIndexInfo(dir);
    const auto& auxInfo = onlyVectorOverlay(loaded.info);
    ASSERT_EQ(auxInfo.files.size(), 1u);
    oldFile = std::string(auxInfo.files[0].name);
  }

  // Publish a tiny below-threshold segment.  It should not build a new ANN
  // overlay and should not disturb the old segment's overlay.
  h.index(flatdoc("id", std::string("b"), "embedding_v", std::vector<float>{0, 1, 0}));
  h.commit({"*"});

  EXPECT_NE(dir.openFile(oldFile), nullptr) << "carried aux file should survive";

  auto reader2 = std::make_shared<IndexReader>(dir);
  EXPECT_EQ(reader2->auxReaders().size(), 0u);  // index-level registry stays empty
  auto aux2 = firstSegmentAux(*reader2, "vec.embedding_v");
  ASSERT_NE(aux2, nullptr);
  auto* vaux2 = dynamic_cast<VectorAuxReader*>(aux2.get());
  ASSERT_NE(vaux2, nullptr);
  EXPECT_EQ(vaux2->getFaissIndex()->ntotal, 80);
}

// Real retry-trigger: physically delete the aux file referenced by the
// current IndexInfo *without* publishing a new commit.  IndexReader's first
// attempt sees the file missing (with missingFileOK=true), retries, re-parses
// the same IndexInfo (commitTime didn't advance), flips missingFileOK=false,
// and the second attempt throws filesystem_error.  This exercises the retry
// loop's escalation path end-to-end.
//
// Truly *successful* retries (where a concurrent commit republishes during
// the retry window) need a Directory wrapper that can simulate the race -
// not in scope for this test.
TEST_F(IndexReaderAuxTest, retryEscalatesWhenAuxFilePersistentlyMissing) {
  IvfTestGuard guard;
  CollectionHelper h("main");
  enableL2OnVecSuffix(h.collection(), pqAnn(2, 1, 1), 4);

  for (int i = 0; i < 80; i++) {
    h.index(flatdoc("id", "doc" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 1.0f, 0.0f}));
  }
  h.commit({"*"});

  auto& dir = h.getIndexWriter()->dir;

  // Find the aux file referenced by the current IndexInfo and delete it.
  std::string auxFile;
  {
    auto loaded = readDurableIndexInfo(dir);
    const auto& auxInfo = onlyVectorOverlay(loaded.info);
    ASSERT_EQ(auxInfo.files.size(), 1u);
    auxFile = std::string(auxInfo.files[0].name);
  }
  ASSERT_TRUE(dir.deleteFile(auxFile));

  // IndexReader open should retry once (missing file -> re-parse), then on
  // the second attempt see the same commit time and escalate to throw.
  EXPECT_THROW(
    { auto r = std::make_shared<IndexReader>(dir); },
    std::filesystem::filesystem_error);

  // Clean up the deliberately-corrupted directory state. The shared "main"
  // collection persists across tests/benchmarks, so leaving the IndexInfo
  // referencing a deleted aux file would break any later code that opens
  // an IndexReader on this collection.
}

// Carry-forward reuse: when the new commit's segment overlay has the same
// name + gen as the previous reader's, IndexReader reuses the previous
// AuxReader instance instead of re-deserializing.  We verify by pointer identity.
TEST_F(IndexReaderAuxTest, reusesAuxReaderOnCarryForward) {
  IvfTestGuard guard;
  CollectionHelper h("main");
  enableL2OnVecSuffix(h.collection(), pqAnn(2, 1, 1), 4);

  // Build aux index.
  for (int i = 0; i < 80; i++) {
    h.index(flatdoc("id", "doc" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 1.0f, 0.0f, 0.0f}));
  }
  h.commit({"*"});

  auto& dir = h.getIndexWriter()->dir;
  auto reader1 = std::make_shared<IndexReader>(dir);
  auto firstManifest = readDurableIndexInfo(dir);
  auto aux1 = firstSegmentAux(*reader1, "vec.embedding_v");
  ASSERT_NE(aux1, nullptr);

  // Delete-only commit: the segment survives, so its overlay is carried by
  // segment liveness with identical name/gen.
  std::vector<std::string> ids{"doc0"};
  h.deleteByIds(ids, UpdateMessage::COMMIT);

  auto reader2 = std::make_shared<IndexReader>(dir, reader1.get());
  auto aux2 = firstSegmentAux(*reader2, "vec.embedding_v");
  ASSERT_NE(aux2, nullptr);

  auto carriedManifest = readDurableIndexInfo(dir);
  EXPECT_EQ(firstManifest->segments[0].overlays[0].commit_time,
            carriedManifest->segments[0].overlays[0].commit_time);
  auto writerReader = h.getIndexWriter()->snapshots.readers.getReader();
  h.commit();
  auto unchanged = h.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_EQ(writerReader->segments().data(), unchanged->segments().data());

  // Same shared_ptr target - reused, not re-deserialized.
  EXPECT_EQ(aux1.get(), aux2.get())
    << "aux reader should be reused across reopens when the entry is carried forward";
}

// Adding an above-threshold segment builds a second overlay.  The surviving
// segment's reader is reused; the new segment gets a fresh reader.
TEST_F(IndexReaderAuxTest, newSegmentGetsFreshAuxReader) {
  IvfTestGuard guard;
  CollectionHelper h("main");
  enableL2OnVecSuffix(h.collection(), pqAnn(2, 1, 1), 4);

  for (int i = 0; i < 80; i++) {
    h.index(flatdoc("id", "a" + std::to_string(i),
                    "embedding_v", std::vector<float>{(float)i, 0.0f, 1.0f, 0.0f}));
  }
  h.commit({"*"});

  auto& dir = h.getIndexWriter()->dir;
  auto reader1 = std::make_shared<IndexReader>(dir);
  ASSERT_EQ(reader1->segments().size(), 1u);
  auto aux1 = reader1->segments()[0].getAuxReader("vec.embedding_v");
  ASSERT_NE(aux1, nullptr);

  // Add another above-threshold segment and build only its missing overlay.
  for (int i = 0; i < 80; i++) {
    h.index(flatdoc("id", "b" + std::to_string(i),
                    "embedding_v", std::vector<float>{0.0f, (float)i, 1.0f, 0.0f}));
  }
  h.commit({"*"});

  auto reader2 = std::make_shared<IndexReader>(dir, reader1.get());
  ASSERT_EQ(reader2->segments().size(), 2u);
  auto aux2a = reader2->segments()[0].getAuxReader("vec.embedding_v");
  auto aux2b = reader2->segments()[1].getAuxReader("vec.embedding_v");
  ASSERT_NE(aux2a, nullptr);
  ASSERT_NE(aux2b, nullptr);
  EXPECT_EQ(aux1.get(), aux2a.get());
  EXPECT_NE(aux1.get(), aux2b.get());
  auto* vaux2 = dynamic_cast<VectorAuxReader*>(aux2b.get());
  ASSERT_NE(vaux2, nullptr);
  EXPECT_EQ(vaux2->getFaissIndex()->ntotal, 80);
}

TEST_F(IndexReaderAuxTest, schemaOnlyReaderSharesPhysicalState) {
  CollectionHelper h;
  auto writer = h.getIndexWriter();
  ASSERT_TRUE(h.indexAll(std::array{
      flatdoc("id", "a", "name_s", "alpha"), flatdoc("id", "b", "name_s", "beta")}).success);
  h.commit({std::string(TestOverlayAuxReader::NAME)});
  ASSERT_TRUE(h.index(flatdoc("id", "c", "name_s", "gamma")).success);
  h.commit({std::string(TestOverlayAuxReader::NAME)});
  ASSERT_TRUE(h.deleteById("a", UpdateMessage::COMMIT).success);
  expectValidInventory(writer->dir, *readDurableIndexInfo(writer->dir));
  auto before = writer->snapshots.readers.getReader();
  ASSERT_EQ(2u, before->segments().size());
  ASSERT_NE(nullptr, before->segments()[0].liveDocs());
  auto cache = writer->snapshots.readers.filterCache;
  auto publications = cache->readerPublicationsForTest();

  SchemaBuilder b;
  b.field("added").type = api::FieldDef::FieldClass::STRING;
  auto schema = b.set(h.collection());
  auto after = writer->snapshots.readers.getReader(UINT64_MAX);
  EXPECT_NE(before, after);
  EXPECT_EQ(schema, after->schema());
  EXPECT_LT(before->commitTime(), after->commitTime());
  EXPECT_LT(before->commitId(), after->commitId());
  EXPECT_EQ(before->coreGen(), after->coreGen());
  EXPECT_EQ(before->maxDoc(), after->maxDoc());
  EXPECT_EQ(before->liveDocs(), after->liveDocs());
  EXPECT_EQ(before->segments().data(), after->segments().data());
  EXPECT_EQ(before->auxReaders().data(), after->auxReaders().data());
  for (size_t i = 0; i < before->segments().size(); i++) {
    auto& old = before->segments()[i];
    auto& next = after->segments()[i];
    EXPECT_EQ(&old.postingsReader(), &next.postingsReader());
    EXPECT_EQ(old.liveDocs(), next.liveDocs());
    ASSERT_FALSE(old.overlays().empty());
    EXPECT_EQ(old.overlays().data(), next.overlays().data());
  }
  // Populate lazily through the replacement, then observe the same objects
  // through the old reader. This checks sharing of the caches themselves.
  auto catalog = after->projectableFields();
  EXPECT_EQ(catalog.data(), before->projectableFields().data());
  auto ordMap = after->getOrdMap("name_s");
  ASSERT_NE(nullptr, ordMap);
  EXPECT_EQ(ordMap, before->getOrdMap("name_s"));
  EXPECT_EQ(publications, cache->readerPublicationsForTest());
  EXPECT_EQ(after, writer->snapshots.readers.getReader());
  std::weak_ptr<IndexReader> retired = before;
  before.reset();
  EXPECT_TRUE(retired.expired());  // the replacement must not retain a chain
}

TEST_F(IndexReaderAuxTest, testOverlayConcurrentOpenHammer) {
  CollectionHelper h("main");
  auto iw = h.getIndexWriter();
  iw->setMergeFactor(100);

  for (int seg = 0; seg < 2; seg++) {
    h.index(flatdoc("id", "seed" + std::to_string(seg)));
    h.commit({std::string(TestOverlayAuxReader::NAME)});
  }

  auto& dir = iw->dir;
  auto oldReader = std::make_shared<IndexReader>(dir);
  ASSERT_GT(oldReader->segments().size(), 0u);
  for (const auto& seg : oldReader->segments()) {
    auto aux = seg.getAuxReader(TestOverlayAuxReader::NAME);
    ASSERT_NE(aux, nullptr);
    auto* testAux = dynamic_cast<TestOverlayAuxReader*>(aux.get());
    ASSERT_NE(testAux, nullptr);
    EXPECT_GT(testAux->size(), 0u);
  }

  iw->setMergeFactor(2);

  std::atomic_bool stop{false};
  std::atomic_int failures{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; t++) {
    readers.emplace_back([&]() {
      while (!stop.load()) {
        try {
          auto reader = std::make_shared<IndexReader>(dir);
          for (const auto& seg : reader->segments()) {
            auto aux = seg.getAuxReader(TestOverlayAuxReader::NAME);
            if (!aux) continue;
            auto* testAux = dynamic_cast<TestOverlayAuxReader*>(aux.get());
            if (testAux == nullptr || testAux->size() == 0) {
              failures.fetch_add(1);
            }
          }
        } catch (const std::exception&) {
          failures.fetch_add(1);
        }
      }
    });
  }

  for (int i = 0; i < 20; i++) {
    h.index(flatdoc("id", "doc" + std::to_string(i)));
    h.commit({std::string(TestOverlayAuxReader::NAME)});
    if (i % 4 == 3) {
      iw->mergeSegments();
      h.commit({std::string(TestOverlayAuxReader::NAME)});
    }
  }

  stop.store(true);
  for (auto& thread : readers) thread.join();
  EXPECT_EQ(failures.load(), 0);

  for (const auto& seg : oldReader->segments()) {
    auto aux = seg.getAuxReader(TestOverlayAuxReader::NAME);
    ASSERT_NE(aux, nullptr);
    auto* testAux = dynamic_cast<TestOverlayAuxReader*>(aux.get());
    ASSERT_NE(testAux, nullptr);
    EXPECT_GT(testAux->size(), 0u);
  }
}

// Unknown aux kinds in IndexInfo are ignored, not treated as missing files.
// We construct an IndexInfo with an extra unknown aux entry by hand-writing
// a modified manifest on top of an existing index.
TEST_F(IndexReaderAuxTest, unknownAuxKindIsSkipped) {
  CollectionHelper h("main");

  h.index(flatdoc("id", std::string("a")), UpdateMessage::COMMIT);

  auto& dir = h.getIndexWriter()->dir;

  // Read existing IndexInfo, append an unknown aux entry, write it back.  The concrete
  // IndexInfo is non-owning (aux_indexes / files are spans), so grow the arrays into the
  // loaded arena instead of emplace_back, then re-encode while the loaded view is alive.
  auto loaded = readDurableIndexInfo(dir);
  auto oldAux = loaded.info.aux_indexes;
  luxir::api::AuxIndexInfo* aux =
      luxir::api::build::allocArray(loaded.info.aux_indexes, oldAux.size() + 1, *loaded.arena);
  for (size_t i = 0; i < oldAux.size(); i++) aux[i] = oldAux[i];
  auto& extra = aux[oldAux.size()];
  extra.kind = "future_kind_abc";
  extra.name = "future.foo";
  extra.gen = 1;
  luxir::api::build::allocArray(extra.files, 1, *loaded.arena)[0] =
      {"nonexistent_file_should_not_be_opened", 0, 0};

  {
    std::vector<std::byte> serialized;
    ASSERT_TRUE(luxir::api::encode(loaded.info, serialized));
    dir.publishFile(Manifest::name(loaded->index_gen, loaded->writer_epoch),
                    Manifest::withFooter(serialized), Directory::PublishMode::REPLACE);
  }

  // Open should succeed: the unknown entry is skipped silently.
  auto reader = std::make_shared<IndexReader>(dir);
  ASSERT_EQ(reader->auxReaders().size(), 0u);
  EXPECT_EQ(reader->getAuxReader("future.foo"), nullptr);
}

// The kind table alone decides which kinds readers open, and under which policy.
TEST_F(IndexReaderAuxTest, overlayKindTableDrivesLookups) {
  std::map<std::string_view, OverlayPolicy> expected = {
    {VectorAuxReader::KIND, OverlayPolicy::REQUIRED},
    {TestOverlayAuxReader::KIND, OverlayPolicy::REQUIRED},
    {TestOverlayAuxReader::ADVISORY_KIND, OverlayPolicy::ADVISORY},
  };
  ASSERT_EQ(expected.size(), builtinOverlayKinds().size());
  for (const auto& row : builtinOverlayKinds()) {
    ASSERT_TRUE(expected.contains(row.kind)) << row.kind;
    EXPECT_EQ(expected[row.kind], row.policy) << row.kind;
    EXPECT_EQ(&row, findOverlayKind(row.kind));
    EXPECT_TRUE(SegmentOverlay::knownKind(row.kind));
  }
  EXPECT_EQ(nullptr, findOverlayKind("future_kind_abc"));
  EXPECT_FALSE(SegmentOverlay::knownKind("future_kind_abc"));
  EXPECT_FALSE(SegmentOverlay::knownKind(""));
}

TEST_F(IndexReaderAuxTest, inventoryReopensWithOverlaysAndDeletes) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto writer = helper.getIndexWriter();
  ASSERT_TRUE(helper.indexAll(std::array{flatdoc("id", "a"), flatdoc("id", "b")}).success);
  helper.commit({std::string(TestOverlayAuxReader::NAME)});
  ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  auto before = readDurableIndexInfo(writer->dir);
  ASSERT_FALSE(before->segments[0].overlays.empty());
  ASSERT_GT(before->segments[0].live_gen, 0u);
  expectValidInventory(writer->dir, *before);
  writer->close();
  CommitSnapshotRegistry reopenedSnapshots(writer->dir);
  IndexWriter reopened(reopenedSnapshots);
  reopened.commit();
  auto after = readDurableIndexInfo(writer->dir);
  expectValidInventory(writer->dir, *after);
  EXPECT_EQ(fileInventory(*before), fileInventory(*after));
}

namespace {

void commitWithTestOverlay(CollectionHelper& h, std::string_view name = TestOverlayAuxReader::NAME) {
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  h.commit({std::string(name)});
}

// Copies the collection's files, with the first byte of the test overlay's file changed.
void copyWithInvalidOverlay(Directory& dir, RAMDir& copy) {
  auto durable = readDurableIndexInfo(dir);
  std::string overlay(durable.info.segments.front().overlays.front().files.front().name);
  std::vector<Directory::FileInfo> files;
  dir.listFiles(files);
  for (const auto& descriptor : files) {
    auto bytes = dir.readAll(descriptor.name).value();
    if (descriptor.name == overlay) bytes[0] ^= 1;
    auto file = copy.createFile(descriptor.name);
    OutputStream out(file.get());
    out.write(bytes.data(), bytes.size());
    out.close();
    copy.finishFile(*file);
  }
}

}  // namespace

// The snapshot opens the overlay's file; its reader opens on first use, and a
// reopen shares the overlay as it is, opened or not.
TEST_F(IndexReaderAuxTest, overlayOpensOnFirstUse) {
  CollectionHelper h("main");
  commitWithTestOverlay(h);
  auto reader = std::make_shared<IndexReader>(h.getIndexWriter()->dir);
  const auto& segment = reader->segments()[0];
  ASSERT_EQ(1u, segment.overlays().size());
  const auto& overlay = segment.overlays()[0];
  EXPECT_EQ(TestOverlayAuxReader::NAME, overlay->name());
  EXPECT_FALSE(overlay->isOpen());
  auto aux = segment.getAuxReader(TestOverlayAuxReader::NAME);
  ASSERT_NE(nullptr, dynamic_cast<TestOverlayAuxReader*>(aux.get()));
  EXPECT_TRUE(overlay->isOpen());
  EXPECT_EQ(aux, segment.getAuxReader(TestOverlayAuxReader::NAME));
  IndexReader reopened(h.getIndexWriter()->dir, reader.get());
  EXPECT_EQ(overlay, reopened.segments()[0].overlays()[0]);
}

// An advisory overlay whose bytes are invalid reads as absent, and stays so.
TEST_F(IndexReaderAuxTest, advisoryOverlayWithInvalidBytesReadsAsAbsent) {
  CollectionHelper h("main");
  commitWithTestOverlay(h, TestOverlayAuxReader::ADVISORY_NAME);
  RAMDir copy;
  copyWithInvalidOverlay(h.getIndexWriter()->dir, copy);
  IndexReader reader(copy);
  const auto& segment = reader.segments()[0];
  ASSERT_EQ(1u, segment.overlays().size());
  EXPECT_EQ(OverlayPolicy::ADVISORY, segment.overlays()[0]->openPolicy());
  EXPECT_FALSE(segment.overlays()[0]->isUnusable());
  for (int use = 0; use < 2; ++use) {
    EXPECT_EQ(nullptr, segment.getAuxReader(TestOverlayAuxReader::ADVISORY_NAME));
    EXPECT_TRUE(segment.overlays()[0]->isUnusable());
  }
}

// A required overlay whose bytes are invalid fails its uses as corruption.
TEST_F(IndexReaderAuxTest, requiredOverlayWithInvalidBytesIsCorruption) {
  CollectionHelper h("main");
  commitWithTestOverlay(h);
  RAMDir copy;
  copyWithInvalidOverlay(h.getIndexWriter()->dir, copy);
  IndexReader reader(copy);
  const auto& segment = reader.segments()[0];
  EXPECT_EQ(OverlayPolicy::REQUIRED, segment.overlays()[0]->openPolicy());
  for (int use = 0; use < 2; ++use) {
    EXPECT_THROW(segment.getAuxReader(TestOverlayAuxReader::NAME), SegmentCorruptError);
  }
  EXPECT_FALSE(segment.overlays()[0]->isUnusable());
}

// A failed read fails the use under either policy, and the next use retries.
TEST_F(IndexReaderAuxTest, overlayReadFailureIsRetried) {
  CollectionHelper h("main");
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  h.commit({std::string(TestOverlayAuxReader::NAME), std::string(TestOverlayAuxReader::ADVISORY_NAME)});
  auto writer = h.getIndexWriter();
  for (auto name : {TestOverlayAuxReader::NAME, TestOverlayAuxReader::ADVISORY_NAME}) {
    auto counters = std::make_shared<StrictStorageCounters>();
    StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counters);
    auto reader = std::make_shared<IndexReader>(dir);
    const auto& segment = reader->segments()[0];
    auto overlay = std::ranges::find_if(segment.overlays(), [&](const auto& o) { return o->name() == name; });
    ASSERT_NE(segment.overlays().end(), overlay);
    counters->failNextRounds(1);
    EXPECT_THROW(segment.getAuxReader(name), FileIOException);
    EXPECT_FALSE((*overlay)->isOpen());
    EXPECT_NE(nullptr, dynamic_cast<TestOverlayAuxReader*>(segment.getAuxReader(name).get()));
  }
}

// A segment overlay of a kind no row names is left out of the snapshot.
TEST_F(IndexReaderAuxTest, unknownSegmentOverlayKindIsSkipped) {
  CollectionHelper h("main");
  commitWithTestOverlay(h);
  auto& dir = h.getIndexWriter()->dir;
  auto loaded = readDurableIndexInfo(dir);
  auto oldSegments = loaded.info.segments;
  auto* segments = luxir::api::build::allocArray(loaded.info.segments, oldSegments.size(), *loaded.arena);
  for (size_t i = 0; i < oldSegments.size(); i++) segments[i] = oldSegments[i];
  auto oldOverlays = segments[0].overlays;
  ASSERT_EQ(1u, oldOverlays.size());
  auto* overlays = luxir::api::build::allocArray(segments[0].overlays, 1, *loaded.arena);
  overlays[0] = oldOverlays[0];
  overlays[0].kind = "future_kind_abc";
  {
    std::vector<std::byte> serialized;
    ASSERT_TRUE(luxir::api::encode(loaded.info, serialized));
    dir.publishFile(Manifest::name(loaded->index_gen, loaded->writer_epoch),
                    Manifest::withFooter(serialized), Directory::PublishMode::REPLACE);
  }
  IndexReader reader(dir);
  EXPECT_TRUE(reader.segments()[0].overlays().empty());
  EXPECT_EQ(nullptr, reader.segments()[0].getAuxReader(TestOverlayAuxReader::NAME));
}
