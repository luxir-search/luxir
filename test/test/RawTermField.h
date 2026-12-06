// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <set>
#include "luxir/index/CommitSnapshot.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/store/Manifest.h"
#include "luxir/reader/SegmentCore.h"
#include "StorageTestUtils.h"
#include "TestUtils.h"

namespace luxir::test {

struct RawDocSpec {
  int32_t docid;
  int32_t tf;
};

struct RawTermSpec {
  std::string name;
  std::vector<RawDocSpec> docs;
};

inline PostingsWriter::IndexFieldInfo& writeRawTermField(PostingsWriter& postingsWriter, MemPool& pool, std::string_view field,
                              FieldType::flag_type flags, const std::vector<RawTermSpec>& terms,
                              int32_t blockTerms = Postings::TERMS_BLOCK_SIZE) {
  TextWriter writer(postingsWriter);
  auto& finfo = postingsWriter.addField(SpaceOrdinal::ROOT, field);
  finfo.header.type = FieldType::TEXT;
  finfo.header.flags = flags;
  writer.startField(finfo.space, finfo);

  std::set<int32_t> docs;
  int32_t written = 0;
  for (const RawTermSpec& term : terms) {
    TermRef termRef(pool, term.name.data(), (uint32_t) term.name.size());
    writer.startTerm(termRef);
    for (const RawDocSpec& doc : term.docs) {
      docs.insert(doc.docid);
      if (FieldType::hasPositions(flags)) {
        writer.startDoc(doc.docid);
        for (int32_t i = 0; i < doc.tf; i++) {
          writer.addPositionDelta(i == 0 ? 1 : 2);
        }
        writer.endDoc(doc.docid);
      } else {
        writer.addDoc(doc.docid, doc.tf);
      }
    }
    writer.endTerm(termRef);
    if (++written % blockTerms == 0) writer.flushTerms(false);
  }
  finfo.setPostings(writer.endField());
  luxir::test::writeFieldPresence(postingsWriter, finfo, docs);
  return finfo;
}

inline void buildRawField(RAMDir& dir, MemPool& pool, FieldType::flag_type flags,
                   const std::vector<RawTermSpec>& terms,
                   std::unique_ptr<SegmentCore>& reader, int32_t blockTerms = Postings::TERMS_BLOCK_SIZE) {
  PostingsWriter postingsWriter(dir, 0, 1, 1000000);
  auto& field = writeRawTermField(postingsWriter, pool, "f", flags, terms, blockTerms);
  if (field.header.docsWithField > 0 && FieldType::hasNorms(field.header.type, flags)) {
    // The raw impact writer uses constant zero norms when no values are supplied.
    auto out = postingsWriter.getOutputStream();
    std::vector<char> zeros((size_t)field.header.docsWithField);
    out->write(zeros.data(), zeros.size());
    auto values = postingsWriter.finishStream(std::move(out));
    field.setNorms({values.location, field.header.parts.has(FieldPart::DOCS)
        ? field_parts::NormsMode::SPARSE : field_parts::NormsMode::FLAT});
  }
  luxir::test::writeUnversionedRuns(postingsWriter);
  postingsWriter.finish();

  reader = std::make_unique<SegmentCore>(dir, 0, 1);
}

inline CommitSnapshot rawTermSnapshot(std::span<SegmentCore* const> cores) {
  auto schema = Schema::createDefaultSchema();
  std::vector<api::SegmentInfo> segments;
  std::vector<std::vector<std::string>> names(cores.size());
  std::vector<std::vector<api::FileDescriptor>> files(cores.size());
  for (size_t i = 0; i < cores.size(); ++i) {
    auto& core = *cores[i];
    core.forEachBaseFile([&](uint32_t number, uint64_t) {
      names[i].push_back(Postings::getIndexFileName(core.segmentName(), number));
    });
    core.forEachBaseFile([&, j = 0u](uint32_t, uint64_t bytes) mutable {
      files[i].push_back({names[i][j++], bytes, 0});
    });
    auto range = core.catalogRange();
    auto catalog = core.slice({seg_location(0, range.offset), range.length}, PartKind::CATALOG);
    range.xxh3 = XXH3_64bits(catalog.data(), catalog.size());
    api::SegmentInfo segment;
    segment.seg_id = core.id();
    segment.creator_epoch = core.epoch();
    segment.max_doc = segment.live_docs = core.rootReader().maxDoc();
    segment.schema = schema->binding.wire();
    segment.catalog = catalogRangeToManifest(range);
    segment.files = files[i];
    segments.push_back(segment);
  }
  api::IndexInfo info;
  info.version = IndexFormat::VERSION;
  info.incarnation = "00000000001";
  info.schema = schema->binding.wire();
  info.schema_file.name = "raw-test-schema";
  info.segments = segments;
  auto bytes = std::make_shared<std::vector<std::byte>>();
  if (!api::encode(info, *bytes)) throw std::logic_error("cannot encode raw test snapshot");
  CommitSnapshot snapshot = {};
  snapshot.bytes = std::move(bytes);
  snapshot.schema = std::move(schema);
  return snapshot;
}

inline CommitSnapshot rawTermSnapshot(SegmentCore& core) {
  auto* ptr = &core;
  return rawTermSnapshot(std::span(&ptr, 1));
}

} // namespace luxir::test
