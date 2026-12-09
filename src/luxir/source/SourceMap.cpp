// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SourceMap.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include <xxhash.h>

#include "luxir/reader/Postings.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/OutputStream.h"

namespace luxir {

namespace {

// Format 3: header, u64 format, then LEB128 varints:
//   n_files | n_runs | per file: name_len, name bytes, docs, bytes
//   | per run: gap from the previous run's end, count, file,
//     zigzag(ordinal - the end of the previous run of the same file)
//   | n_versions | per version: doc gap (doc - previous doc - 1, the first
//     against -1), zigzag(version - previous version, the first against 0)
//   | u64 xxh3 of everything before it.
// A patched document usually becomes a run of its own and a version entry,
// so the deltas keep each to a few bytes, and a map rewritten per commit
// stays a fraction of its records.
constexpr uint64_t kMapFormat = 3;

template <class T>
T load(const char* p) {
  T v;
  memcpy(&v, p, sizeof(T));
  return v;
}

void putVarint(std::string& out, uint64_t v) {
  while (v >= 0x80) {
    out.push_back((char)(v | 0x80));
    v >>= 7;
  }
  out.push_back((char)v);
}

// False if truncated or longer than 10 bytes.
bool getVarint(const char*& p, const char* end, uint64_t& out) {
  out = 0;
  for (int shift = 0; shift < 70; shift += 7) {
    if (p == end) return false;
    uint8_t byte = (uint8_t)*p++;
    out |= (uint64_t)(byte & 0x7f) << shift;
    if (!(byte & 0x80)) return true;
  }
  return false;
}

uint64_t zigzag(int64_t v) { return ((uint64_t)v << 1) ^ (uint64_t)(v >> 63); }
int64_t unzigzag(uint64_t v) { return (int64_t)((v >> 1) ^ (0 - (v & 1))); }

}  // namespace

uint32_t SourceMap::fileIndex(const SourceFileRef& ref) {
  auto it = std::ranges::find(files, ref.name, &SourceFileRef::name);
  if (it != files.end()) return (uint32_t)(it - files.begin());
  files.push_back(ref);
  return (uint32_t)files.size() - 1;
}

void SourceMap::addRun(int32_t docStart, int32_t count, uint32_t file, uint32_t ordinal) {
  if (count <= 0) return;
  if (!runs.empty()) {
    auto& last = runs.back();
    if (last.file == file && last.docStart + last.count == docStart && last.ordinal + (uint32_t)last.count == ordinal) {
      last.count += count;
      return;
    }
  }
  runs.push_back({docStart, count, file, ordinal});
}

bool SourceMap::locate(int32_t doc, uint32_t& file, uint32_t& ordinal) const {
  size_t hint = runs.size();
  return locate(doc, hint, file, ordinal);
}

bool SourceMap::locate(int32_t doc, size_t& hint, uint32_t& file, uint32_t& ordinal) const {
  auto found = [&](size_t i) {
    const auto& run = runs[i];
    if (doc < run.docStart || doc - run.docStart >= run.count) return false;
    hint = i;
    file = run.file;
    ordinal = run.ordinal + (uint32_t)(doc - run.docStart);
    return true;
  };
  for (size_t i = hint; i < hint + 2 && i < runs.size(); i++) {
    if (found(i)) return true;
  }
  auto it = std::ranges::upper_bound(runs, doc, {}, &SourceRun::docStart);
  if (it == runs.begin()) return false;
  return found((size_t)(it - runs.begin()) - 1);
}

void SourceMap::replace(int32_t doc, uint32_t file, uint32_t ordinal, uint64_t version) {
  SourceReplacement one{doc, file, ordinal, version};
  replace(std::span<const SourceReplacement>(&one, 1));
}

void SourceMap::replace(std::span<const SourceReplacement> sorted) {
  if (sorted.empty()) return;
  std::vector<SourceRun> out;
  out.reserve(runs.size() + 2 * sorted.size());
  auto add = [&](int32_t docStart, int32_t count, uint32_t file, uint32_t ordinal) {
    if (count <= 0) return;
    if (!out.empty()) {
      auto& last = out.back();
      if (last.file == file && last.docStart + last.count == docStart && last.ordinal + (uint32_t)last.count == ordinal) {
        last.count += count;
        return;
      }
    }
    out.push_back({docStart, count, file, ordinal});
  };
  size_t r = 0;
  for (const auto& run : runs) {
    int32_t at = run.docStart, end = run.docStart + run.count;
    for (; r < sorted.size() && sorted[r].doc < end; r++) {
      const auto& next = sorted[r];
      if (next.doc >= at) add(at, next.doc - at, run.file, run.ordinal + (uint32_t)(at - run.docStart));
      add(next.doc, 1, next.file, next.ordinal);
      at = std::max(at, next.doc + 1);
    }
    add(at, end - at, run.file, run.ordinal + (uint32_t)(at - run.docStart));
  }
  // Docs no run covers (in a gap, or past the last run) land in order too.
  for (; r < sorted.size(); r++) add(sorted[r].doc, 1, sorted[r].file, sorted[r].ordinal);
  runs = std::move(out);

  std::vector<std::pair<int32_t, uint64_t>> merged;
  merged.reserve(versions.size() + sorted.size());
  size_t v = 0;
  for (const auto& next : sorted) {
    for (; v < versions.size() && versions[v].first < next.doc; v++) merged.push_back(versions[v]);
    bool had = v < versions.size() && versions[v].first == next.doc;
    if (next.version == 0) {
      if (had) merged.push_back(versions[v]);
    } else {
      merged.emplace_back(next.doc, next.version);
    }
    if (had) v++;
  }
  merged.insert(merged.end(), versions.begin() + (ptrdiff_t)v, versions.end());
  versions = std::move(merged);
}

void SourceMap::dropUnreferencedFiles() {
  std::vector<uint32_t> renumbered(files.size(), UINT32_MAX);
  for (const auto& run : runs) renumbered[run.file] = 0;
  std::vector<SourceFileRef> kept;
  for (size_t i = 0; i < files.size(); i++) {
    if (renumbered[i] == UINT32_MAX) continue;
    renumbered[i] = (uint32_t)kept.size();
    kept.push_back(std::move(files[i]));
  }
  for (auto& run : runs) run.file = renumbered[run.file];
  files = std::move(kept);
}

uint64_t SourceMap::version(int32_t doc) const {
  auto at = std::ranges::lower_bound(versions, doc, {}, &std::pair<int32_t, uint64_t>::first);
  return at != versions.end() && at->first == doc ? at->second : 0;
}

void SourceMap::normalize() {
  std::ranges::sort(runs, {}, &SourceRun::docStart);
  std::vector<SourceRun> joined;
  joined.reserve(runs.size());
  for (const auto& run : runs) {
    if (!joined.empty()) {
      auto& last = joined.back();
      if (last.file == run.file && last.docStart + last.count == run.docStart &&
          last.ordinal + (uint32_t)last.count == run.ordinal) {
        last.count += run.count;
        continue;
      }
    }
    joined.push_back(run);
  }
  runs = std::move(joined);
}

int64_t SourceMap::coveredDocs() const {
  int64_t total = 0;
  for (const auto& run : runs) total += run.count;
  return total;
}

void SourceMap::write(Directory& dir, const std::string& name, std::vector<std::string>* names,
                      std::vector<FileDescriptor>* descriptors) const {
  // Varint upper bounds, so the image never grows past what was charged.
  size_t bytes = 64 + 20 * runs.size() + 15 * versions.size();
  for (const auto& f : files) bytes += 25 + f.name.size();
  std::string out;
  out.reserve(bytes);
  out.append(Postings::LUXIR_HEADER);
  auto put = [&](auto v) { out.append((const char*)&v, sizeof(v)); };
  put(kMapFormat);
  putVarint(out, files.size());
  putVarint(out, runs.size());
  for (const auto& f : files) {
    putVarint(out, f.name.size());
    out.append(f.name);
    putVarint(out, f.docs);
    putVarint(out, f.bytes);
  }
  std::vector<uint32_t> fileEnds(files.size(), 0);
  int64_t previousEnd = 0;
  for (const auto& run : runs) {
    putVarint(out, (uint64_t)(run.docStart - previousEnd));
    putVarint(out, (uint64_t)run.count);
    putVarint(out, run.file);
    putVarint(out, zigzag((int64_t)run.ordinal - fileEnds[run.file]));
    fileEnds[run.file] = run.ordinal + (uint32_t)run.count;
    previousEnd = (int64_t)run.docStart + run.count;
  }
  putVarint(out, versions.size());
  int64_t previousDoc = -1;
  uint64_t previousVersion = 0;
  for (const auto& [doc, version] : versions) {
    putVarint(out, (uint64_t)(doc - previousDoc - 1));
    putVarint(out, zigzag((int64_t)(version - previousVersion)));
    previousDoc = doc;
    previousVersion = version;
  }
  put((uint64_t)XXH3_64bits(out.data(), out.size()));

  Directory::FileCreateOptions options;
  options.expectedSize = out.size();
  auto file = dir.createFile(name, options);
  if (!file) throw std::runtime_error("cannot create source map " + name);
  OutputStream stream(file.get());
  stream.write(out.data(), out.size());
  stream.close();
  dir.finishFile(*file);
  if (names) names->push_back(name);
  if (descriptors) descriptors->push_back(file->descriptor());
}

SourceMap SourceMap::read(Directory& dir, const std::string& name, int32_t maxDoc) {
  auto file = dir.openFile(name);
  if (!file) throw std::runtime_error("source map " + name + ": missing");
  return read(*file, name, maxDoc);
}

SourceMap SourceMap::read(InputFile& file, const std::string& name, int32_t maxDoc,
                          std::function_ref<void(size_t)> charge) {
  auto bad = [&](const char* why) { return std::runtime_error("source map " + name + ": " + why); };
  OperationReadScope reads;
  auto view = reads.scope.pin(ReadPart::wholeFile(file, PartKind::CONTROL).whole());
  std::string_view data(view.data(), view.size());
  constexpr size_t fixed = 8 + 8;
  if (data.size() < fixed + 8 || data.substr(0, 8) != Postings::LUXIR_HEADER) throw bad("not a source map");
  if (load<uint64_t>(data.data() + data.size() - 8) != XXH3_64bits(data.data(), data.size() - 8)) {
    throw bad("checksum mismatch");
  }
  if (load<uint64_t>(data.data() + 8) != kMapFormat) throw bad("unsupported format");
  const char* p = data.data() + fixed;
  const char* end = data.data() + data.size() - 8;
  auto next = [&](uint64_t limit, const char* what) {
    uint64_t v;
    if (!getVarint(p, end, v)) throw bad("truncated");
    if (v > limit) throw bad(what);
    return v;
  };
  // Every entry takes at least one byte per varint, which bounds the counts
  // before anything is allocated for them.
  uint64_t nFiles = next((uint64_t)(end - p) / 3, "file table size mismatch");
  uint64_t nRuns = next((uint64_t)(end - p) / 4, "run table size mismatch");
  SourceMap map;
  // Names are charged as they are read: their lengths are varints in line.
  charge(nFiles * (sizeof(SourceFileRef) + sizeof(uint32_t) + 1) + nRuns * sizeof(SourceRun));
  map.files.reserve(nFiles);
  for (uint64_t i = 0; i < nFiles; i++) {
    // The varint is consumed before the length is checked against what is left.
    uint64_t len = next(UINT64_MAX, "truncated");
    if (len > (uint64_t)(end - p)) throw bad("truncated");
    charge(len);
    std::string fileName(p, len);
    p += len;
    uint32_t docs = (uint32_t)next(UINT32_MAX, "inconsistent file");
    uint64_t bytes = next(UINT64_MAX, "inconsistent file");
    map.files.push_back({std::move(fileName), docs, bytes});
  }
  map.runs.reserve(nRuns);
  std::vector<uint32_t> fileEnds(nFiles, 0);
  int64_t previousEnd = 0;
  for (uint64_t i = 0; i < nRuns; i++) {
    int64_t docStart = previousEnd + (int64_t)next((uint64_t)maxDoc, "inconsistent run");
    int64_t count = (int64_t)next((uint64_t)maxDoc, "inconsistent run");
    uint64_t file = next(nFiles ? nFiles - 1 : 0, "inconsistent run");
    if (file >= nFiles) throw bad("inconsistent run");
    int64_t ordinal = (int64_t)fileEnds[file] + unzigzag(next(UINT64_MAX, "inconsistent run"));
    // A run must also stay inside its file's records (64-bit, so the sum cannot wrap).
    if (count <= 0 || ordinal < 0 || ordinal > UINT32_MAX || docStart + count > maxDoc ||
        (uint64_t)ordinal + (uint64_t)count > map.files[file].docs) {
      throw bad("inconsistent run");
    }
    map.runs.push_back({(int32_t)docStart, (int32_t)count, (uint32_t)file, (uint32_t)ordinal});
    fileEnds[file] = (uint32_t)(ordinal + count);
    previousEnd = docStart + count;
  }
  uint64_t nVersions = next((uint64_t)(end - p) / 2, "version table size mismatch");
  charge(nVersions * sizeof(map.versions[0]));
  map.versions.reserve(nVersions);
  int64_t previousDoc = -1;
  uint64_t previousVersion = 0;
  for (uint64_t i = 0; i < nVersions; i++) {
    int64_t doc = previousDoc + 1 + (int64_t)next((uint64_t)maxDoc, "inconsistent version");
    if (doc >= maxDoc) throw bad("inconsistent version");
    uint64_t version = previousVersion + (uint64_t)unzigzag(next(UINT64_MAX, "inconsistent version"));
    map.versions.emplace_back((int32_t)doc, version);
    previousDoc = doc;
    previousVersion = version;
  }
  if (p != end) throw bad("trailing bytes");
  return map;
}

}  // namespace luxir
