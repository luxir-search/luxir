// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stop_token>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>
#include <string_view>
#include <gtl/btree.hpp>
#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>
#include "luxir/util/ApiError.h"
#include "luxir/util/log.h"
#include "luxir/util/Signal.h"
#include "OutputStream.h"
#include "ReadSource.h"

// redefine DEBUG to TRACE level which shouldn't currently be logged!
#define DIR_DEBUG LOG_TRACE
// #define DIR_DEBUG LOG_DEBUG

namespace luxir {

/// Thrown when a mutation is attempted against storage opened read-only.
/// Read-only is a node-wide mode (--read-only), but it is enforced here so
/// that no path - present or future - can put bytes in a data directory this
/// process does not hold the write lock on.
class ReadOnlyError : public ApiError {
public:
  explicit ReadOnlyError(const std::string& message)
    : ApiError(ErrorKind::FAILED_PRECONDITION, "read_only", message) {}
};

// Size and xxh3 of a file's bytes, as a manifest FileDescriptor records them.
struct FileCheck {
  uint64_t size = 0;
  uint64_t xxh3 = 0;
  bool matches(const FileDescriptor& expected) const { return size == expected.size && xxh3 == expected.xxh3; }
};

struct CopyStats {
  uint64_t ranges = 0;
  uint64_t readBytes = 0; // Successful completions, including reads discarded during drain.
  uint64_t files = 0, mismatches = 0;
};

// One file open for a sequential checksum pass; see Directory::openChecksum.
class ChecksumReader {
public:
  virtual ~ChecksumReader() = default;
  virtual uint64_t size() const = 0;
  // Maps this held file, without reopening its name. The InputFile outlives
  // this handle; callers verify before mapping potentially corrupt bytes.
  virtual std::shared_ptr<InputFile> map() = 0;
  // Hands off the same opened file and its captured immutable identity.
  virtual std::shared_ptr<ReadSource> source() = 0;
  virtual FileCheck checksum(const std::function<void(size_t)>& progress = {}) = 0;
};

// How Directory::openFile/openSource opens a file. Namespace scope, not nested, so a
// default argument can value-initialize it inside Directory.
struct OpenOptions {
  // The caller asserts that this file should have been fsynced (e.g. it was
  // referenced from a committed index). CheckedDirectory uses this to detect
  // missing fsyncs.
  bool expectSynced = false;
  // A caller bound to a verified manifest accepts remote absence at first read.
  bool allowDeferredMissing = false;
  // The manifest's recorded size. Zero means unknown unless deferred absence is allowed.
  uint64_t size = 0;
};

// Implementations of Directory are thread safe.
class Directory {
public:
  enum class PublishMode { CREATE_ONLY, REPLACE };
  // Backend-defined value, compared only for equality.
  using PublicationVersion = std::string;
  struct PublishCondition {
    PublishMode mode;
    std::optional<PublicationVersion> version;
    PublishCondition(PublishMode mode) : mode(mode) {}
    static PublishCondition match(PublicationVersion version) {
      PublishCondition result(PublishMode::REPLACE);
      result.version = std::move(version);
      return result;
    }
  };
  struct Publication {
    std::string bytes;
    PublicationVersion version;
  };

  struct FileCreateOptions {
    std::optional<uint64_t> expectedSize = {};
    bool mergeOutput = false;
  };

  struct FileInfo {
    std::string name;
    uint64_t size = 0;
  };

  // What a backend can do beyond the bare interface. Callers that can fall back
  // (reuseFiles) check a flag instead of assuming the strongest behavior.
  using Capabilities = uint32_t;
  static constexpr Capabilities HARD_LINK = 1u << 0;       // linkFile shares bytes instead of copying
  static constexpr Capabilities ATOMIC_RENAME = 1u << 1;   // backing store supports atomic name replacement
  static constexpr Capabilities DURABLE_SYNC = 1u << 2;    // sync() makes the files crash-safe (fsync)
  static constexpr Capabilities MEMORY_MAPPED = 1u << 3;   // openFile returns stable mapped bytes
  static constexpr Capabilities REMOTE = 1u << 4;          // bytes may be fetched over a network
  static constexpr Capabilities CACHED = 1u << 5;          // openFile returns images requiring scoped pins
  static constexpr Capabilities WHOLE_GET = 1u << 6;       // readPublished is a bounded whole-object get
  static constexpr Capabilities STREAMING_OUTPUT = 1u << 7; // Output files retain upload tails.
  enum class ManifestRecovery { LIST, TIP_ONLY };
  virtual ManifestRecovery manifestRecovery() const { return ManifestRecovery::LIST; }

  // Unknown backends claim nothing, which selects the conservative fallbacks.
  virtual Capabilities capabilities() const { return 0; }
  // Bytes new files may still take on the local disk this directory writes to;
  // nullopt when it writes to none or cannot tell.
  virtual std::optional<uint64_t> availableBytes() const { return {}; }
  // Soft per-merge limit on physical output files, including the primary.
  virtual uint64_t preferredMergeOutputFiles() const { return UINT64_MAX; }
  // A positive upload age enables the writer's claim watch and idle flush deadline.
  virtual std::chrono::milliseconds uploadMaxAge() const { return {}; }
  // Register a signal-only callback for failed uploads or a stopped claim. Clearing it waits out the callback.
  virtual void watchUploadFailures(std::function<void()>) {}

  // The factory's node-private temporary root. RAM and read-only views have none.
  const std::filesystem::path privateTemps;
  explicit Directory(std::filesystem::path temps = {}) : privateTemps(std::move(temps)) {}

  // Appends; the appended range is sorted by name.  Sizes are a best-effort
  // snapshot and entries vanishing mid-scan are skipped, never thrown.
  virtual void listFiles(std::vector<FileInfo> &target) = 0;
  // listFiles for the names that start with namePrefix. A remote directory
  // asks its store for only those: a full listing there takes a request per
  // thousand files.
  virtual void listPrefix(std::string_view namePrefix, std::vector<FileInfo>& target);

  // Open a file for reading; null for absence unless allowDeferredMissing is set. After
  // an open with a nonzero options.size, InputFile::size() makes no request:
  // a backend answers it from that size or from a cached listing. A backend
  // that trusts the given size leaves a mismatch to surface at read time.
  // Wrappers forward the options.
  // Holds the opened version after the name changes or is unlinked. Remote
  // storage can expire nonresident bytes after retention; a handle is no lease.
  virtual std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) = 0;
  // Positional source of the held immutable version, with the same absence contract.
  // A nonzero options.size must agree with the opened source's size.
  // A later read may expire on remote storage even while the handle remains open.
  virtual std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) = 0;
  // Copies through this view's openFile path; absence differs from an empty file.
  std::optional<std::string> readAll(std::string_view name, OpenOptions options = {});

  // Reads layout or snapshot metadata through the publication path on whole-get stores.
  std::optional<std::string> readControl(std::string_view name);

  // The caller asserts that `files` were fsynced: a root about to be published
  // references them (Manifest::commit). CheckedDirectory verifies it.
  virtual void expectSynced(std::span<const FileDescriptor> files) { unused(files); }

  virtual std::unique_ptr<File> createFile(const std::string_view name) = 0;

  // Backends that support delayed materialization may honor these options.
  // Other backends retain their normal behavior through this default.
  virtual std::unique_ptr<File> createFile(
      const std::string_view name, FileCreateOptions options) {
    unused(options);
    return createFile(name);
  }

  // Removes a name. Returns false if the backend reports it was already absent.
  // A backend whose deletion acknowledges both outcomes can always return true.
  virtual bool deleteFile(const std::string_view name) = 0;
  // The snapshot registry has released an immutable file. An owner can cancel queued work when fenced.
  virtual void retireFile(std::string_view name, std::stop_token) { deleteFile(name); }
  // An unused name may have been installed. Listing recovery requires durable disposal.
  virtual void abandonFile(const std::string& name) { deleteDurably(std::span(&name, 1)); }
  virtual void abandonPrefix(std::string_view prefix) { deletePrefix(prefix); }

  // Removes the named files durably. Missing names are allowed.
  virtual void deleteDurably(std::span<const std::string> names) = 0;

  virtual void deletePrefix(const std::string_view prefix);

  // Make the file readable to others through the Directory.  Putting this on the Directory class
  // gives more flexibility in implementation without having every File have to point back to it's
  // owning Directory.
  // Installs a complete immutable file; an existing name is an error.
  virtual void finishFile(File &file) = 0;
  // Cancel outstanding file writes when a writer fails.
  virtual void stopWrites() noexcept {}

  // Installs bytes atomically and durably, returning the installed version.
  // A content-based validator may repeat for identical bytes.
  // An empty result means the condition failed and nothing changed.
  // PublicationNotApplied certifies that this call installed nothing and no
  // request from it can install later. PublicationNotDurable reports a failed
  // durability barrier after possible installation. Read-back can establish
  // visibility, but the caller cannot infer durability from this call or from
  // visibility alone. For a valid request, other throws leave the outcome unknown.
  virtual std::optional<PublicationVersion> publishFile(
      std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) = 0;
  // Delay before another round of resolving an unknown outcome. rounds counts
  // extra rounds already made. nullopt ends recovery.
  virtual std::optional<std::chrono::milliseconds> publicationRetryDelay(int rounds) const noexcept;
  // Bytes and version from one observation. Only absence returns nullopt.
  virtual std::optional<Publication> readPublished(std::string_view name) = 0;

  // Makes the named files' bytes AND directory entries durable. RAM is volatile.
  virtual void sync(std::span<const std::string> names) = 0;

  // remove all files from the directory
  virtual void clear() = 0;

  // Sum of file sizes from a single listFiles snapshot.
  uint64_t totalBytes();

  virtual Directory& underlying() { return *this; }
  // Install an immutable file without copying its bytes (same storage backend).
  virtual void linkFile(Directory& source, std::string_view name) = 0;

  // Bytes a copy holds of its source at once.
  static constexpr uint64_t kCopyChunk = 4ULL << 20;

  // Installs a copy of `source`'s file `name` under the same name. The fallback
  // for backends that cannot link; the caller syncs it like any created file.
  // Holds at most one kCopyChunk range of the source at a time.
  void copyFile(Directory& source, std::string_view name);

  // Price of a bounded copy from this source, or zero if no plan fits.
  static uint64_t copyGrant(const ReadSource& src, uint64_t available);
  // The caller holds the source bound to expected.name, reserves the grant,
  // and owns the fresh destination name. Verify the stream before installation.
  FileCheck copyFile(std::shared_ptr<ReadSource> src, const FileDescriptor& expected,
                     std::string_view destName, ReadContextPtr context,
                     uint64_t grantBytes, CopyStats& stats);

  // Only descriptors from a published snapshot authorize reuse; filenames alone
  // are not identities across collection incarnations. A hard link cannot
  // change bytes, so this compares descriptors only: whether the source bytes
  // still match them is the at-rest question verify-on-open and the scrub ask.
  std::vector<FileDescriptor> reuseFiles(Directory& source, std::span<const FileDescriptor> available,
                                        std::span<const FileDescriptor> wanted);

  // A file opened for one sequential checksum, apart from the mmap read path:
  // no page faults on the request threads' address space, no SIGBUS on a bad
  // sector, and the handle keeps the bytes readable after the name is
  // unlinked. Null when the file does not exist. With `direct` an FS backend
  // reads the media rather than the page cache where the filesystem allows.
  virtual std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) = 0;

  // Size and xxh3 of the file's bytes, or nullopt when it does not exist.
  // `progress` runs after each chunk with its byte count; it may sleep to pace
  // the read or throw to abandon it.
  std::optional<FileCheck> checksum(std::string_view name, const std::function<void(size_t)>& progress = {},
                                    bool direct = false);
  virtual ~Directory() = default;
};


class RAMDir : public Directory {
public:
  using OutputFileType = RAMFile;
  using InputFileType = RAMInputFile;
  using InputReferenceType = std::shared_ptr<InputFileType>;

private:
  std::shared_ptr<StorageMemory> memory;
  ReadIdentity identity;  // Backend and opaque view namespace, independent of file names.
  struct Entry {
    InputReferenceType file;
    uint64_t version;
  };
  gtl::btree_map<std::string, Entry> files;
  inline static std::atomic<uint64_t> nextVersion{0};
  std::atomic<bool> materialized{false};
  std::mutex mutex;

public:
  explicit RAMDir(std::shared_ptr<StorageMemory> memory = std::make_shared<StorageMemory>(), ReadIdentity identity = {});

  // linkFile shares the immutable buffer; publication replaces names under the lock.
  Capabilities capabilities() const override { return HARD_LINK | ATOMIC_RENAME | MEMORY_MAPPED; }
  uint64_t storageBytes() const { return memory->bytes(); }
  bool exists() const { return materialized.load(std::memory_order_acquire); }

  // Only used by tests to clear (e.g. dir = RAMDir())
  void operator=(RAMDir&& other);

  void listFiles(std::vector<FileInfo>& target) override;

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override;

  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override;

  bool deleteFile(const std::string_view name) override;

  void deletePrefix(const std::string_view prefix) override;

  std::unique_ptr<File> createFile(const std::string_view name) override;

  std::unique_ptr<File> createFile(std::string_view name, FileCreateOptions options) override;

  void finishFile(File &file) override;

  std::optional<PublicationVersion> publishFile(std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) override;

  std::optional<Publication> readPublished(std::string_view name) override;

  void sync(std::span<const std::string> names) override { unused(names); }

  void deleteDurably(std::span<const std::string> names) override;

  void linkFile(Directory& source, std::string_view name) override;

  void clear() override;

};


} // end namespace
