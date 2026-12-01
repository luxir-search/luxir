// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <set>
#include "luxir/index/PostingsWriter.h"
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

inline void buildRawField(RAMDir& dir, MemPool& pool, FieldType::flag_type flags,
                   const std::vector<RawTermSpec>& terms,
                   std::unique_ptr<SegmentCore>& reader, int32_t blockTerms = Postings::TERMS_BLOCK_SIZE) {
  PostingsWriter postingsWriter(dir, 0, 1, 1000000);
  {
    TextWriter writer(postingsWriter);
    auto& finfo = postingsWriter.addField(SpaceOrdinal::ROOT, "f");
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
  }
  luxir::test::writeUnversionedRuns(postingsWriter);
  postingsWriter.finish();

  reader = std::make_unique<SegmentCore>(dir, 0, 1);
}

} // namespace luxir::test
