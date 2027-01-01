// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <charconv>
#include <climits>
#include <cstdint>
#include <string>
#include <string_view>
#include <array>
#include "luxir/store/IndexFormat.h"

namespace luxir {


// Some postings info that the postings reader and writer need to share.
class Postings {
public:
  static constexpr int32_t TERMS_BLOCK_SIZE = 32;
  static constexpr uint32_t MAX_TERM_BLOCK_BYTES = 64 * 1024;
  static constexpr uint32_t TERM_GUIDE_SPAN_BYTES = 65520;
  static constexpr unsigned TERM_TRIE_PAD = sizeof(uint64_t);  // After the last trie node.
  static constexpr uint64_t termBlockCount(uint64_t terms) noexcept {
    return terms / TERMS_BLOCK_SIZE + (terms % TERMS_BLOCK_SIZE != 0);
  }
  // Trie child entries store a block ordinal in three bytes.
  static constexpr uint32_t TERM_BLOCK_ORD_BYTES = 3;
  static constexpr uint32_t MAX_TERM_BLOCKS = (1u << (TERM_BLOCK_ORD_BYTES * CHAR_BIT)) - 1;
  static constexpr char TERM_BLOCK_LIMIT_ERROR[] = "term blocks exceed trie limit";

  static constexpr bool fitsTermBlocks(uint64_t current, uint64_t added) noexcept {
    return current <= MAX_TERM_BLOCKS && added <= MAX_TERM_BLOCKS - current;
  }

  static constexpr uint32_t PRIMARY_FILE = 0;
  static constexpr int32_t POSITIONS_BLOCK_SIZE = 128;
  static constexpr int32_t DOCS_BLOCK_SIZE =  128;

  // First byte of every full doc-block body selects the doc-id encoding
  // (PostingsWriter::flushDocs writes it; DocsEnum dispatches on it):
  //   positive: PFor-delta blob (the docs codec's own framing follows)
  //   zero:     all DOCS_BLOCK_SIZE docs are consecutive after the cross-block
  //             base; the body is empty
  //   negative: -numWords 64-bit little-endian bitset words spanning
  //             [docBase, lastDoc], bit index = doc - docBase, where docBase
  //             is the cross-block base + 1 (or the zero base itself for the
  //             term's first block, since docid 0 is legal)
  // Partial tail blocks (StreamVByte) carry no token. The bitset form caps at
  // 63 words (the writer only picks it when it beats packed deltas, which are
  // at most 32 bits/doc = 64 words).
  static constexpr int8_t DOC_BLOCK_PACKED = 1;
  static constexpr int8_t DOC_BLOCK_CONTIGUOUS = 0;

  // Pulsing: a term with a single doc lives entirely in the term dictionary
  // (PostingsWriter::endTerm, TermsEnum::postingsState) and writes nothing to
  // the docs stream, whatever its tf: the tf is the term's ttf, which the
  // dictionary stores anyway.  Its position is inlined too when it has only
  // one; otherwise its positions stay in the positions stream, which has no
  // per-term headers to save.
  static bool pulses(int64_t docFreq) {
    return docFreq == 1;
  }

  // Term block header code for the pulsed-term mask
  // (PostingsWriter::flushTerms): only an explicit mask spends 4 bytes.
  static constexpr uint8_t PULSED_MASK_NONE = 0;
  static constexpr uint8_t PULSED_MASK_ALL = 1;
  static constexpr uint8_t PULSED_MASK_EXPLICIT = 2;

  // Filename related utilities.  We try to keep filenames short for many reasons, including
  // being able to fit in short-string optimization.

  static constexpr std::string_view PREFIX_FNAME = "s";         // prefix for all data files
  static constexpr std::string_view LUXIR_HEADER = IndexFormat::HEADER;  // every data file starts with this header

  // Reserved field name under which the default stored-fields resource is
  // registered in a segment's field table.  Named column families live
  // in this namespace too (e.g. "_stored_paragraphs_").
  static constexpr std::string_view STORED_DEFAULT_RESOURCE = "_stored_";

  // Reserved stored-resource name of the document source store, which keeps
  // each document as submitted in files of its own (the separated layout).
  // No field may name it; it is never registered in a segment.
  static constexpr std::string_view SOURCE_RESOURCE = "_source_";
  static constexpr bool isSourceField(std::string_view name) {
    return name == SOURCE_RESOURCE || name == "_source";
  }


  // Create a sortable string from a number.  It's currently
  // a base36 representation prefixed with the number of digits-1 to make it sort correctly.
  // Example: getSortableString(0)->"00", getSortableString(10)->"0a", getSortableString(36)->"110"
  static std::string getSortableString(uint64_t val) {
    std::array<char, 14> arr; // Need 13 digits (log(2**64)/log(36)==12.3) plus one for the length prefix.
    auto start = arr.begin() + 1;  // leave room to write the prefix
    auto[end, ec] = std::to_chars(start, arr.end(), val, 36);
    uint8_t extraDigits = end - start - 1;
    arr[0] = extraDigits <= 9 ? ('0' + extraDigits) : ('a' + (extraDigits - 10));  // base36 prefix
    return std::string(arr.begin(), end);
  }

  // Parse a sortable string back to a number. Inverse of getSortableString.
  // Returns 0 on failure.
  static uint64_t parseSortableString(std::string_view s) {
    if (s.size() < 2) return 0;
    s.remove_prefix(1);  // skip the length-prefix char
    uint64_t val = 0;
    std::from_chars(s.data(), s.data() + s.size(), val, 36);
    return val;
  }

  static std::string epochString(uint64_t epoch) {
    std::array<char, 13> text = {};
    auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), epoch, 36);
    return std::string(text.data(), end);
  }

  static uint64_t parseEpoch(std::string_view text) {
    uint64_t value = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 36);
    return error == std::errc() && end == text.data() + text.size() && epochString(value) == text ? value : 0;
  }

  static std::string segmentKey(uint64_t segId, uint64_t epoch) {
    return getSortableString(segId) + "." + epochString(epoch);
  }

  static std::string getIndexFileNamePrefix(uint64_t segId, uint64_t epoch) {
    return std::string(PREFIX_FNAME) + segmentKey(segId, epoch) + '_';
  }

  static std::string getIndexFileName(const std::string_view gen, const std::string_view suffix) {
    return std::string(PREFIX_FNAME).append(gen).append(suffix);
  }

  /// Filename for the segment given the segment gen/number and the file number.
  /// Example: the 3rd file in the 4th segment produced in epoch 2 would be "s04.2_03"
  static std::string getIndexFileName(const std::string_view gen, uint32_t filenum) {
    std::string s = std::string(PREFIX_FNAME).append(gen);
    s += '_';
    s.append(getSortableString(filenum));
    return s;
  }

  /// Case-safe rendering of a name for filenames: the name verbatim, then
  /// '-'-separated positions of its uppercase letters ("FooBar" ->
  /// "FooBar-0-3").  Names that differ only by case get different position
  /// lists, so their filenames stay distinct even on a case-insensitive
  /// filesystem, while all-lowercase names render unchanged.  '-' is not an
  /// id character, so a suffixed name can never collide with a plain one.
  static std::string caseSafeName(std::string_view name) {
    std::string s(name);
    for (size_t i = 0; i < name.size(); i++) {
      if (name[i] >= 'A' && name[i] <= 'Z') {
        s += '-';
        s.append(std::to_string(i));
      }
    }
    return s;
  }

  /// Filename for a segment-local overlay file (see SegmentInfo.overlays).
  /// Format: "s<segId>.<creatorEpoch>__<caseSafeName>_<gen>.<writerEpoch>_<fnum>" - the segment prefix
  /// groups a segment's overlays with its data files and liveDocs in ls, and
  /// lets the existing dead-segment deletePrefix sweep reclaim them
  /// automatically.  <name> conventionally contains a dot ("vec.title_v"), so
  /// it cannot collide with the liveDocs "__L" marker.  Parsing, if ever
  /// needed, is END-anchored (the last two underscore-separated fields are
  /// gen and fnum) because names contain underscores.  Filenames are opaque
  /// to the file layer; the IndexInfo manifest binds file <-> entry.  gen is
  /// an overlay-defined generation.  Vector overlays use a per-(segment,
  /// field) rebuild ordinal, so rebuilds write a new file while old readers
  /// still hold the previous file.
  static std::string getSegmentOverlayFileName(uint64_t segId, std::string_view name,
                                               uint64_t gen, uint32_t fnum, uint64_t creatorEpoch, uint64_t writerEpoch) {
    std::string s(PREFIX_FNAME);
    s.append(segmentKey(segId, creatorEpoch));
    s += "__";
    s.append(caseSafeName(name));
    s += '_';
    s.append(getSortableString(gen));
    s += '.';
    s.append(epochString(writerEpoch));
    s += '_';
    s.append(getSortableString(fnum));
    return s;
  }

  /// A _source file: "v<seq>.<writerEpoch>".  Sequence numbers come from
  /// IndexInfo.next_source_seq; the epoch keeps a name fresh even when a writer
  /// reuses a sequence number that was never committed.  The name carries no
  /// segment: a merged segment references the source files of its inputs.
  static std::string getSourceFileName(uint64_t seq, uint64_t writerEpoch) {
    return "v" + getSortableString(seq) + "." + epochString(writerEpoch);
  }

  /// The source map of a segment, which lists the source files holding its
  /// documents: "s<seg>.<creatorEpoch>__S<gen>", with segKey from segmentKey().
  static std::string getSourceMapFileName(const std::string_view segKey, uint64_t sourceGen) {
    std::string s = std::string(PREFIX_FNAME).append(segKey);
    s += "__S";
    s.append(getSortableString(sourceGen));
    return s;
  }

  /// A file that contains deletes for the segment.  deleteGen==0 implies no deletes.
  static std::string getLiveDocsFileName(const std::string_view gen, uint64_t liveGen, uint64_t writerEpoch) {
    std::string s = std::string(PREFIX_FNAME).append(gen);
    // double underscore to avoid name conflicts with other seg files.
    // Capital L instead of lowercase l because fonts suck.
    s += "__L";
    s.append(getSortableString(liveGen));
    s += '.';
    s.append(epochString(writerEpoch));
    return s;
  }
};

}
