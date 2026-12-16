// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "Directory.h"
#include "OperationReadScope.h"
#include "luxir/util/Uuid.h"

namespace luxir {
namespace {
class RAMChecksumReader final : public ChecksumReader {
  std::shared_ptr<InputFile> file;
  std::shared_ptr<ReadSource> heldSource;
public:
  RAMChecksumReader(std::shared_ptr<InputFile> file, std::shared_ptr<ReadSource> source)
      : file(std::move(file)), heldSource(std::move(source)) {}
  uint64_t size() const override { return file->size(); }
  std::shared_ptr<InputFile> map() override { return file; }
  std::shared_ptr<ReadSource> source() override { return heldSource; }
  FileCheck checksum(const std::function<void(size_t)>& progress) override {
    OperationReadScope reads;
    auto data = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
    XXH3_state_t state;
    XXH3_64bits_reset(&state);
    constexpr size_t chunk = 1 << 20;
    for (size_t offset = 0; offset < data.size(); offset += chunk) {
      size_t length = std::min(chunk, data.size() - offset);
      XXH3_64bits_update(&state, data.data() + offset, length);
      if (progress) progress(length);
    }
    return {(uint64_t)data.size(), XXH3_64bits_digest(&state)};
  }
};
} // namespace

std::optional<std::chrono::milliseconds> Directory::publicationRetryDelay(int rounds) const noexcept {
  if (rounds < 1) return std::chrono::milliseconds::zero();
  return {};
}

std::optional<std::string> Directory::readAll(std::string_view name, OpenOptions options) {
  auto file = openFile(name, options);
  if (!file) return {};
  std::string bytes(file->size(), '\0');
  auto part = ReadPart::wholeFile(*file, PartKind::CONTROL);
  for (size_t offset = 0; offset < bytes.size();) {
    OperationReadScope reads;
    auto view = reads.scope.pin(part.subrange(offset, std::min((size_t)kCopyChunk, bytes.size() - offset)));
    std::memcpy(bytes.data() + offset, view.data(), view.size());
    offset += view.size();
  }
  return bytes;
}

std::optional<std::string> Directory::readControl(std::string_view name) {
  if (!(capabilities() & WHOLE_GET)) return readAll(name);
  auto publication = readPublished(name);
  if (!publication) return {};
  return std::move(publication->bytes);
}

RAMDir::RAMDir(std::shared_ptr<StorageMemory> memory, ReadIdentity identity)
    : memory(std::move(memory)), identity(std::move(identity)) {
  if (this->identity.backend.empty()) this->identity = {"ram", newUuid(), "", ""};
  if (!this->identity.version.empty()) throw std::invalid_argument("RAM directory identity contains a file version");
}

std::shared_ptr<ReadSource> RAMDir::openSource(std::string_view name, OpenOptions options) {
  std::lock_guard lock(mutex);
  auto it = files.find(name);
  if (it == files.end()) return {};
  if (options.size && options.size != it->second.file->size()) {
    throw FileIOException("Source size differs from expected size: " + std::string(name));
  }
  auto version = identity;
  version.version = std::to_string(it->second.version);
  return it->second.file->source(std::move(version));
}

void Directory::deletePrefix(const std::string_view prefix) {
  std::vector<FileInfo> files;
  listFiles(files);
  for (const auto &file : files) {
    if (file.name.starts_with(prefix)) {
      deleteFile(file.name);
    }
  }
}

uint64_t Directory::totalBytes() {
  std::vector<FileInfo> files;
  listFiles(files);
  uint64_t total = 0;
  for (const auto &file : files) {
    total += file.size;
  }
  return total;
}

void Directory::copyFile(Directory& source, std::string_view name) {
  auto input = source.openFile(name, {.expectSynced = true});
  if (!input) throw std::runtime_error("copy source missing: " + std::string(name));
  uint64_t size = input->size();
  auto file = createFile(name, {.expectedSize = size});
  if (!file) throw FileIOException("copy target not created: " + std::string(name));
  OutputStream out(file.get());
  auto part = ReadPart::wholeFile(*input, PartKind::CONTROL);
  for (uint64_t offset = 0; offset < size;) {
    OperationReadScope reads;
    auto view = reads.scope.pin(part.subrange(offset, std::min(kCopyChunk, size - offset)));
    out.write(view.data(), view.size());
    offset += view.size();
  }
  out.close();
  finishFile(*file);
}

std::vector<FileDescriptor> Directory::reuseFiles(Directory& source, std::span<const FileDescriptor> available,
                                        std::span<const FileDescriptor> wanted) {
  std::map<std::string_view, const FileDescriptor*> byName;
  for (const auto& file : available) byName.emplace(file.name, &file);
  std::vector<FileDescriptor> reused;
  for (const auto& file : wanted) {
    auto it = byName.find(file.name);
    if (it == byName.end() || *it->second != file) continue;
    // An existing (even unreadable) candidate must be verified by its caller.
    bool present = true;
    try { present = openFile(file.name) != nullptr; } catch (const std::exception&) {}
    if (present) continue;
    if (capabilities() & HARD_LINK) linkFile(source, file.name);
    else copyFile(source, file.name);
    reused.push_back(file);
  }
  return reused;
}

std::optional<FileCheck> Directory::checksum(std::string_view name, const std::function<void(size_t)>& progress,
                                    bool direct) {
  auto reader = openChecksum(name, direct);
  if (!reader) return std::nullopt;
  return reader->checksum(progress);
}

void RAMDir::listFiles(std::vector<FileInfo>& target) {
  std::lock_guard<std::mutex> lock(mutex);
  target.reserve(target.size() + files.size());
  for (const auto&[name, ifile] : files) {
    target.push_back({name, (uint64_t)ifile.file->size()});
  }
}

std::shared_ptr<InputFile> RAMDir::openFile(std::string_view name, OpenOptions options) {
  unused(options);
  std::lock_guard<std::mutex> lock(mutex);

  auto find = files.find(name);
  if (find != files.end()) {
    // redefine DEBUG to TRACE level which shouldn't currently be logged!
    // #define INDEX_DEBUG LOG_TRACE
    DIR_DEBUG("DIR openFile: found file {} size={}", name, find->second.file->size());
    return find->second.file;
  } else {
    DIR_DEBUG("DIR openFile: file {} not found", name);
    return {};
  }
}

std::shared_ptr<ChecksumReader> RAMDir::openChecksum(std::string_view name, bool direct) {
  unused(direct);
  std::lock_guard lock(mutex);
  auto it = files.find(name);
  if (it == files.end()) return {};
  auto version = identity;
  version.version = std::to_string(it->second.version);
  return std::make_shared<RAMChecksumReader>(it->second.file, it->second.file->source(std::move(version)));
}

bool RAMDir::deleteFile(const std::string_view name) {
  std::lock_guard<std::mutex> lock(mutex);

  bool success = files.erase(name);
  DIR_DEBUG("DIR deleteFile {} success={}", name, success);
  return success;
}

void RAMDir::deletePrefix(const std::string_view prefix) {
  std::lock_guard<std::mutex> lock(mutex);

  // Would erase range be more efficient here?  The number of items
  // to be erased is relatively small (number of files in a segment)
  for (auto it = files.lower_bound(prefix); it != files.end(); ) {
    if (!it->first.starts_with(prefix)) {
      break;
    }
    it = files.erase(it);
  }
}

std::unique_ptr<File> RAMDir::createFile(const std::string_view name) {
  DIR_DEBUG("DIR about to createFile {}", name);
  return std::make_unique<OutputFileType>(name, memory);
}

std::unique_ptr<File> RAMDir::createFile(std::string_view name, FileCreateOptions options) {
  if (options.expectedSize) {
    if (*options.expectedSize > SIZE_MAX) throw FileIOException("RAM file is too large");
    return std::make_unique<SizedRAMFile>(name, (size_t)*options.expectedSize, memory);
  }
  return createFile(name);
}

void RAMDir::finishFile(File &file) {
  DIR_DEBUG("DIR about to finishFile {} size={}", file.name(), file.size());

  std::shared_ptr<RAMInputFile> inputFile;
  if (auto sized = dynamic_cast<SizedRAMFile*>(&file)) {
    inputFile = sized->finish();
  } else {
    auto& ramFile = dynamic_cast<OutputFileType&>(file);
    auto sz = ramFile.size();
    StorageCharge charge(memory, sz);
    auto singleBuffer = RAMInputFile::allocate(sz);
    ramFile.copyTo(singleBuffer.get());
    inputFile = std::make_shared<RAMInputFile>(std::move(singleBuffer), sz, std::move(charge));
  }

  {
    std::lock_guard<std::mutex> lock(mutex);

    if (!files.emplace(file.name(), Entry{std::move(inputFile), ++nextVersion}).second) {
      throw FileIOException("File already exists: " + std::string(file.name()));
    }
    materialized.store(true, std::memory_order_release);
  }
}

std::optional<Directory::PublicationVersion> RAMDir::publishFile(std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) {
  Entry entry{};
  std::string key;
  PublicationVersion published;
  std::unique_lock lock(mutex, std::defer_lock);
  try {
    if (condition.mode == PublishMode::CREATE_ONLY) {
      std::lock_guard guard(mutex);
      if (files.contains(name)) return {};
    }
    StorageCharge charge(memory, bytes.size());
    auto buffer = RAMInputFile::allocate(bytes.size());
    if (!bytes.empty()) std::memcpy(buffer.get(), bytes.data(), bytes.size());
    entry.file = std::make_shared<RAMInputFile>(std::move(buffer), bytes.size(), std::move(charge));
    Signal::emit("publishWritten", this, &name);
    Signal::emit("publishSynced", this, &name);
    lock.lock();
    auto current = files.find(name);
    if (condition.mode == PublishMode::CREATE_ONLY && current != files.end()) return {};
    if (condition.version && (current == files.end() || std::to_string(current->second.version) != *condition.version)) return {};
    entry.version = ++nextVersion;
    key = name;
    published = std::to_string(entry.version);
  } catch (...) {
    throw PublicationNotApplied(currentExceptionInfo(ErrorKind::INTERNAL));
  }
  files[std::move(key)] = std::move(entry);
  materialized.store(true, std::memory_order_release);
  return published;
}

std::optional<Directory::Publication> RAMDir::readPublished(std::string_view name) {
  std::lock_guard lock(mutex);
  auto it = files.find(name);
  if (it == files.end()) return {};
  auto& file = it->second.file;
  OperationReadScope reads;
  auto view = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
  return Publication{std::string(view.begin(), view.end()), std::to_string(it->second.version)};
}

void RAMDir::deleteDurably(std::span<const std::string> names) {
  std::lock_guard lock(mutex);
  for (const auto& name : names) files.erase(name);
}

void RAMDir::linkFile(Directory& source, std::string_view name) {
  auto* ram = dynamic_cast<RAMDir*>(&source.underlying());
  if (!ram) throw std::runtime_error("RAM link source is incompatible");
  InputReferenceType input;
  {
    std::lock_guard lock(ram->mutex);
    auto it = ram->files.find(name);
    if (it == ram->files.end()) throw std::runtime_error("RAM link source missing");
    input = it->second.file;
  }
  std::lock_guard lock(mutex);
  files[std::string(name)] = {std::move(input), ++nextVersion};
  materialized.store(true, std::memory_order_release);
}

void RAMDir::clear() {
  DIR_DEBUG("DIR about to clear all files");
  std::lock_guard<std::mutex> lock(mutex);
  files.clear();
}

void RAMDir::operator=(RAMDir&& other) {
  std::lock_guard<std::mutex> lock(mutex);
  files = std::move(other.files);
  identity = std::move(other.identity);
  materialized.store(other.exists(), std::memory_order_release);
}

} // namespace luxir
