// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "StoredWords.h"

#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/schema/GeneratedFieldName.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/Similarity.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "luxir/util/ApiError.h"

namespace luxir {

StoredWords::StoredWords(IndexReader::Segment& segment, const DecodedFieldRecord& field, const TextFieldType& type,
                         std::string_view source, const DecodedFieldRecord& resource, int32_t fid, std::pmr::memory_resource* memory)
    : type(type), source(source), fid(fid),
      reader(segment.postingsReader(), resource, StoredFieldsReader::Access::STREAM_CHUNKS, memory),
      meanWords((double)field.indexedTotals().sumTotalTermFreq / std::max(1, field.docsWithField)),
      chunkTarget(resource.stored()->chunkTarget), chain(type.analyzer_->createChain()), bytes(memory), words(memory) {
  if (field.norms()) norms.emplace(segment.postingsReader(), field);
}

std::unique_ptr<StoredWords> StoredWords::open(const IndexReader& reader, IndexReader::Segment& segment,
                                               const DecodedFieldRecord& field, std::pmr::memory_resource* memory) {
  const auto& schema = *reader.schema();
  auto name = std::string_view(field.name);
  const auto* type = schema.getFieldTypePtr(name);
  if (!type || type->type() != FieldType::TEXT || type->isPluginOutput()) return nullptr;
  auto source = name.substr(0, labelSplit(name));
  const auto* kept = schema.getFieldTypePtr(source);
  if (!kept || !kept->hasStoredPhraseSource() || flattenedType(kept) || kept->isPluginOutput()) return nullptr;
  const auto& text = static_cast<const TextFieldType&>(*type);
  if (!text.matchesAnalysisFingerprint(field.analysisFingerprint())) {
    skipCount(SkipStats::proximityAnalysisMismatch);
    return nullptr;
  }

  auto& postings = segment.postingsReader();
  const auto* resource = postings.fieldInfo(kept->storedResource_);
  if (!resource || !resource->stored() || postings.core().isCached(resource->stored()->chunks())) return nullptr;
  const auto* metadata = postings.openStoredMetadata(*resource);
  int32_t fid = metadata->fieldId(source);
  if (fid < 0 || metadata->sourceBacked((size_t)fid)) return nullptr;
  return std::make_unique<StoredWords>(segment, field, text,
                                       std::string_view(metadata->fieldNames()[(size_t)fid]), *resource, fid, memory);
}

double StoredWords::cost(int32_t doc) const {
  constexpr double READ = 5, CHUNK_BYTE = 0.0025, WORD = 0.75;
  // Without its length, a document is taken to be long if it does not fit in a usual chunk.
  constexpr double WORD_BYTES = 8;
  const auto chunk = (double)reader.chunkBytes(doc);
  double count = norms ? (double)SmallFloat::decodeLengthByte(length(doc))
                       : std::max(meanWords, (chunk - chunkTarget) / WORD_BYTES);
  return READ + CHUNK_BYTE * chunk + WORD * count;
}

std::span<const std::string_view> StoredWords::read(int32_t doc) {
  bytes.clear();
  words.clear();
  bool failed = false;
  int32_t tokens = 0, last = -1;
  size_t alike = 0;  // where the words at the last position start
  auto isThere = [&](std::string_view word) {
    auto end = bytes.size();
    for (auto i = words.size(); i > alike; --i) {
      end -= words[i - 1].size();
      if (std::string_view(bytes).substr(end, words[i - 1].size()) == word) return true;
    }
    return false;
  };
  reader.readFieldById(doc, fid, [&](std::span<const std::string_view> values) {
    TextTokenWalk walk;
    try {
      for (auto value : values) {
        if (failed) return;
        walk.value(*chain, value, type.longTerms, source, [&](std::string_view word, int32_t position) {
          if ((tokens++ & 255) == 0) pollReadRequest();
          if (std::exchange(last, position) != position) alike = words.size();
          else if (isThere(word)) return;  // The postings have it once.
          bytes.append(word);
          words.push_back(word);  // its length, until the bytes stay where they are
        });
      }
    } catch (const RequestInterrupted&) {
      throw;
    } catch (const ResourceExhaustedError&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception&) {
      failed = true;  // thrown by an analyzer that would not have indexed this
    }
  });
  if (failed || (norms && SmallFloat::intToByte4(tokens) != length(doc))) return {};
  const char* at = bytes.data();
  for (auto& word : words) {
    word = {at, word.size()};
    at += word.size();
  }
  return words;
}

} // namespace luxir
