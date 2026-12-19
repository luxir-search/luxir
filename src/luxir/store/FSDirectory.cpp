// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "FSDirectory.h"
#include "OperationReadScope.h"
#include "PreadReadSource.h"

namespace luxir {

namespace {
int openPrivateTemp(const std::filesystem::path& directory, std::filesystem::path& path) {
  std::filesystem::create_directories(directory);
  auto temp = directory / newUuid();
  int fd = ::open(temp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
  if (fd < 0) {
    int error = errno;
    throw FileSystemIOError("Cannot create publication temp: " + temp.string() + ": " + strerror(error), error);
  }
  path = std::move(temp);
  return fd;
}
}

void FSFile::openFd() {
  if (fd >= 0) return;
  fd = openPrivateTemp(tempDirectory, tempPath);
  std::string_view name = name_;
  Signal::emit("fsFileOpened", this, &name, &fd);
}

FSFile::~FSFile() {
  closeFd();
  if (!tempPath.empty()) ::unlink(tempPath.c_str());
}

FSDirectory::FSDirectory(const std::filesystem::path& path, std::filesystem::path root,
                     std::shared_ptr<ParentSync> parents,
                     std::filesystem::path publishTemps, std::shared_ptr<FSReadContext> reads, ReadIdentity identity,
                     bool checkWriteback)
    : Directory(publishTemps.empty() ? std::filesystem::absolute(root.empty() ? path : root).lexically_normal() / "node/tmp"
                                     : std::move(publishTemps)),
      basePath_(std::filesystem::absolute(path).lexically_normal()),
      durabilityRoot(root.empty() ? basePath_ : std::filesystem::absolute(root).lexically_normal()),
      parents(std::move(parents)),
      reads(reads ? std::move(reads) : std::make_shared<FSReadContext>()), identity(std::move(identity)),
      checkWriteback(checkWriteback) {
  if (root.empty()) while (!std::filesystem::is_directory(durabilityRoot)) durabilityRoot = durabilityRoot.parent_path();
  if (this->identity.backend.empty()) {
    this->identity = {"fs", std::filesystem::weakly_canonical(basePath_).string(), "", ""};
  }
  if (!this->identity.version.empty()) throw std::invalid_argument("FS directory identity contains a file version");
}

void FSDirectory::finishFile(File& file) {
  auto& fsFile = dynamic_cast<FSFile&>(file);
  fsFile.openFd(); // An empty file may not have flushed.
  if (checkWriteback) {
    if (::fsync(fsFile.fd) < 0) {
      int error = errno;
      throw FileSystemIOError("File writeback failed: " + fsFile.path.string() + ": " + strerror(error), error);
    }
    if (::close(std::exchange(fsFile.fd, -1)) < 0) {
      int error = errno;
      throw FileSystemIOError("File close failed: " + fsFile.path.string() + ": " + strerror(error), error);
    }
  }
  if (::link(fsFile.tempPath.c_str(), fsFile.path.c_str()) < 0) {
    int error = errno;
    auto detail = "File install failed: " + fsFile.path.string() + ": " + strerror(error);
    if (checkWriteback) throw FileSystemIOError(detail, error);
    throw FileIOException(detail);
  }
  if (::unlink(fsFile.tempPath.c_str()) < 0) {
    int error = errno;
    auto detail = "Cannot remove file temp: " + fsFile.tempPath.string() + ": " + strerror(error);
    if (checkWriteback) throw FileSystemIOError(detail, error);
    throw FileIOException(detail);
  }
  fsFile.tempPath.clear();
  fsFile.closeFd();
}

[[noreturn]] void FSChecksumReader::fail(const std::filesystem::path& path, const char* operation, int error) {
  auto message = "FSChecksumReader: " + std::string(operation) + " failed for " + path.string() + ": " + strerror(error);
  if (error == EIO) throw FileEIOError(message);
  throw FileIOException(message);
}

std::shared_ptr<FSChecksumReader> FSChecksumReader::open(const std::filesystem::path& path, bool direct,
    ReadIdentity identity, std::shared_ptr<FSReadContext> reads) {
  std::shared_ptr<FSReadHandle> file;
  try { file = FSReadHandle::open(path, std::move(identity), direct); }
  catch (const std::system_error& error) { fail(path, "open", error.code().value()); }
  if (!file) return {};
  return std::make_shared<FSChecksumReader>(path, std::move(file), std::move(reads));
}

FSChecksumReader::FSChecksumReader(std::filesystem::path path, std::shared_ptr<FSReadHandle> file,
    std::shared_ptr<FSReadContext> reads)
    : path(std::move(path)), file(std::move(file)), reads(std::move(reads)) {}
uint64_t FSChecksumReader::size() const { return file->size(); }
std::shared_ptr<InputFile> FSChecksumReader::map() { return MMapInputFile::map(file->descriptor(), path); }
bool FSChecksumReader::isDirect() const { return file->isDirect(); }
std::shared_ptr<ReadSource> FSChecksumReader::source() {
  return std::make_shared<PreadReadSource>(file, reads->pool());
}

std::shared_ptr<ReadSource> FSDirectory::openSource(std::string_view name, OpenOptions options) {
  auto file = FSReadHandle::open(filePath(name), identity);
  if (!file) return {};
  if (options.size && options.size != file->size()) {
    throw FileIOException("Source size differs from expected size: " + std::string(name));
  }
  return std::make_shared<PreadReadSource>(std::move(file), reads->pool());
}

FileCheck FSChecksumReader::checksum(const std::function<void(size_t)>& progress) {
  void* raw = nullptr;
  if (posix_memalign(&raw, kAlignment, kChunk) != 0) throw std::bad_alloc();
  std::unique_ptr<void, decltype(&std::free)> buffer(raw, &std::free);
  auto* data = (char*)raw;
  XXH3_state_t state;
  XXH3_64bits_reset(&state);
  uint64_t total = 0;
  // Reads past the recorded size too: a file that grew hashes to a mismatch
  // instead of silently verifying its first bytes.
  for (;;) {
    auto n = ::pread(file->descriptor(), data, kChunk, (off_t)total);
    if (n < 0) {
      int error = errno;
      if (error == EINTR) continue;
      if (file->isDirect() && (error == EINVAL || error == EOPNOTSUPP)) {
        try { file->useBuffered(); }
        catch (const std::system_error& failure) { fail(path, "fcntl", failure.code().value()); }
        continue;
      }
      fail(path, "read", error);
    }
    if (n == 0) break;
    XXH3_64bits_update(&state, data, (size_t)n);
    total += (uint64_t)n;
    if (progress) progress((size_t)n);
  }
  return {total, XXH3_64bits_digest(&state)};
}

std::shared_ptr<InputFile> FSDirectory::openFile(std::string_view name, OpenOptions options) {
  unused(options);
  auto path = filePath(name);
  // Only absence is a null result; an unreadable file is an error, never
  // evidence that the file does not exist.
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (errno == ENOENT) return {};
    throw FileIOException("FSDirectory::openFile: open failed for " + path.string() + ": " + strerror(errno));
  }

  auto close = scope_guard([&] { ::close(fd); });
  return MMapInputFile::map(fd, path);
}

std::shared_ptr<ChecksumReader> FSDirectory::openChecksum(std::string_view name, bool direct) {
  return FSChecksumReader::open(filePath(name), direct, identity, reads);
}

std::optional<Directory::Publication> FSDirectory::readPublished(std::string_view name) {
  auto path = filePath(name);
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) return {};
    throw FileIOException("Publication open failed: " + path.string() + ": " + strerror(errno));
  }
  auto close = scope_guard([&] { ::close(fd); });
  auto file = MMapInputFile::map(fd, path);
  OperationReadScope reads;
  auto view = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
  return Publication{std::string(view.begin(), view.end()), versionOf(fd, std::as_bytes(view))};
}

std::optional<Directory::PublicationVersion> FSDirectory::publishFile(std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) {
  auto target = filePath(name);
  enum class Stage { PREPARING, INSTALLING, SYNCING };
  auto stage = Stage::PREPARING;
  try {
    std::filesystem::create_directories(basePath_);
    std::filesystem::path temp;
    int fd = openPrivateTemp(privateTemps, temp);
    auto cleanup = scope_guard([&] { ::close(fd); ::unlink(temp.c_str()); });
    // The open hook exposes the fd for real I/O failure injection in tests.
    Signal::emit("publishOpened", this, &name, &fd);
    size_t written = 0;
    while (written < bytes.size()) {
      auto count = ::write(fd, bytes.data() + written,
          std::min(bytes.size() - written, (size_t)std::numeric_limits<ssize_t>::max()));
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) throw FileIOException("Publication write failed: " + temp.string() + ": " + (count ? strerror(errno) : "zero write"));
      written += (size_t)count;
    }
    Signal::emit("publishWritten", this, &name);
    if (::fsync(fd) < 0) throw FileIOException("Publication fsync failed: " + temp.string() + ": " + strerror(errno));
    std::string syncedName(name);
    Signal::emit("fsSynced", &basePath_, &syncedName);
    Signal::emit("publishSynced", this, &name);
    auto version = versionOf(fd, bytes);
    {
      std::lock_guard local(parents->publication);
      int directoryFd = lockDirectory();
      if (directoryFd < 0) {
        if (condition.version) return {};
        throw FileIOException("Publication directory was removed: " + basePath_.string());
      }
      auto unlock = scope_guard([&] { ::close(directoryFd); });
      if (condition.version) {
        auto current = readPublished(name);
        if (!current || current->version != *condition.version) return {};
        Signal::emit("publishMatched", this, &name);
      }
      stage = Stage::INSTALLING;
      if (condition.mode == PublishMode::CREATE_ONLY) {
        if (::link(temp.c_str(), target.c_str()) < 0) {
          if (errno == EEXIST) return {};
          throw FileIOException("Publication link failed: " + target.string() + ": " + strerror(errno));
        }
      } else if (::rename(temp.c_str(), target.c_str()) < 0) {
        throw FileIOException("Publication rename failed: " + target.string() + ": " + strerror(errno));
      }
    }
    if (condition.mode == PublishMode::CREATE_ONLY) {
      if (::unlink(temp.c_str()) < 0) throw FileIOException("Publication temp removal failed: " + temp.string() + ": " + strerror(errno));
    }
    stage = Stage::SYNCING;
    syncDirectory();
    return version;
  } catch (...) {
    if (stage == Stage::PREPARING) throw PublicationNotApplied(rawExceptionInfo(ErrorKind::INTERNAL));
    if (stage == Stage::SYNCING) throw PublicationNotDurable(rawExceptionInfo(ErrorKind::INTERNAL));
    throw;
  }
}

Directory::PublicationVersion FSDirectory::versionOf(int fd, std::span<const std::byte> bytes) {
  struct stat info;
  if (::fstat(fd, &info) < 0) throw FileIOException("Publication fstat failed: " + std::string(strerror(errno)));
#if defined(__APPLE__)
  auto modified = info.st_mtimespec;
#else
  auto modified = info.st_mtim;
#endif
  // Reused metadata must also match the content hash. Identical CAS bytes
  // are the same logical state: the engine includes its revision and op.
  return std::format("{}:{}:{}:{}:{}:{:016x}", info.st_dev, info.st_ino,
      modified.tv_sec, modified.tv_nsec, info.st_size, XXH3_64bits(bytes.data(), bytes.size()));
}

int FSDirectory::lockDirectory() const {
  auto path = basePath_ / kPublicationLock;
  int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (fd < 0) {
    if (errno == ENOENT) return -1;
    throw FileIOException("Cannot open publication lock: " + path.string() + ": " + strerror(errno));
  }
  while (::flock(fd, LOCK_EX) < 0) {
    if (errno != EINTR) {
      auto message = "Cannot lock publication directory: " + path.string() + ": " + strerror(errno);
      ::close(fd);
      throw FileIOException(message);
    }
  }
  return fd;
}

} // namespace luxir
