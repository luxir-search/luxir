// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ObjectDirectory.h"
#include "ObjectReadSource.h"
#include "ObjectFile.h"
#include "ObjectRetirement.h"
#include "ObjectUpload.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/Manifest.h"
#include "luxir/util/Uuid.h"
#include <thread>

namespace luxir {
namespace {

template<class Visit>
void listPages(ObjectStore& store, std::string_view prefix, std::stop_token stop, Visit visit) {
  std::optional<std::string> token;
  do {
    auto page = store.list(prefix, '/', token, stop);
    if (page.next && page.next == token) {
      throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object listing did not advance");
    }
    visit(page);
    token = std::move(page.next);
  } while (token);
}

} // namespace

ObjectDirectory::ObjectDirectory(std::shared_ptr<ObjectStore> store, std::string prefix, ReadIdentity identity,
                                 uint64_t maxWholeBytes, ObjectAccess access, std::stop_token stop,
                                 std::shared_ptr<ObjectRetirement> retirement, std::shared_ptr<StorageMemory> memory,
                                 std::filesystem::path temps)
    : Directory(std::move(temps)), store(std::move(store)), prefix(std::move(prefix)), identity(std::move(identity)),
      maxWholeBytes(maxWholeBytes), access(access), retirement(std::move(retirement)), memory(std::move(memory)), stop(stop) {
  if (access != ObjectAccess::READ_ONLY && !this->store->supportsWrites()) reject();
  if (access == ObjectAccess::WRITE && this->retirement) fileWrites.emplace();
}

std::string ObjectDirectory::key(std::string_view name) const {
  if (name.empty() || name == "." || name == ".." || name.find('/') != std::string_view::npos ||
      name.find_first_of("\\\0", 0, 2) != std::string_view::npos) {
    throw std::invalid_argument("invalid object file name");
  }
  return prefix + std::string(name);
}

void ObjectDirectory::listFiles(std::vector<FileInfo>& target) {
  auto first = target.size();
  listPages(*store, prefix, stop, [&](const ObjectStore::Page& page) {
    for (const auto& entry : page.objects) {
      if (entry.key != prefix) target.push_back({entry.key.substr(prefix.size()), entry.size});
    }
  });
  std::ranges::sort(std::span(target).subspan(first), {}, &FileInfo::name);
}

std::shared_ptr<InputFile> ObjectDirectory::openFile(std::string_view, OpenOptions) {
  throw std::logic_error("object file opens require the cache storage layer");
}

std::shared_ptr<ReadSource> ObjectDirectory::openSource(std::string_view name, OpenOptions options) {
  auto id = identity;
  id.incarnation = key(name);
  auto lease = retirement ? retirement->hold(id.incarnation) : nullptr;
  if (retirement && !lease) {
    if (options.allowDeferredMissing) throw ReadExpiredError(id, ENOENT);
    return {};
  }
  uint64_t size = options.size;
  if (!options.allowDeferredMissing) {
    auto found = store->probe(id.incarnation, stop);
    if (!found) return {};
    if (options.size && options.size != found->size) {
      throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object size differs from expected size: " + id.incarnation);
    }
    size = found->size;
    id.version = std::move(found->version);
  }
  return std::make_shared<ObjectReadSource>(store, std::move(id), size, std::move(lease));
}

std::optional<Directory::Publication> ObjectDirectory::readPublished(std::string_view name) {
  auto object = store->getWhole(key(name), maxWholeBytes, stop);
  if (!object) return {};
  return Publication{std::move(object->bytes), std::move(object->version)};
}

std::optional<Directory::PublicationVersion> ObjectDirectory::publishFile(
    std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) {
  if (access == ObjectAccess::READ_ONLY) reject();
  if (bytes.size() > maxWholeBytes) throw std::invalid_argument("control file exceeds whole-object limit");
  auto object = key(name);
  using Outcome = ObjectStore::Outcome;
  bool replace = condition.mode == PublishMode::REPLACE && !condition.version;
  for (int round = 0;; ++round) {
    ObjectStore::Mutation result;
    try {
      auto version = replace ? store->probe(object, stop) : std::optional<ObjectStore::Probe>();
      auto match = ObjectStore::Condition::createOnly();
      if (version) match = ObjectStore::Condition::match(version->version);
      else if (condition.mode == PublishMode::REPLACE && condition.version) {
        match = ObjectStore::Condition::match(*condition.version);
      }
      match.admission = ObjectStore::Condition::CONTROL;
      result = store->put(object, bytes, match, stop);
    } catch (...) {
      throw PublicationNotApplied(rawExceptionInfo(ErrorKind::INTERNAL));
    }
    if (result.outcome == Outcome::APPLIED && !result.version.empty()) return std::move(result.version);
    if (result.outcome != Outcome::REFUSED) {
      throw PublicationOutcomeUnknown("object publication outcome unknown: " + object + result.diagnostic());
    }
    if (!replace) return {};
    auto delay = publicationRetryDelay(round);
    if (!delay) {
      throw PublicationNotApplied({ErrorKind::INTERNAL, "publication_conflict", "object publication conflict: " + object});
    }
    if (delay->count()) std::this_thread::sleep_for(*delay);
  }
}

void ObjectDirectory::sync(std::span<const std::string>) {
  if (access == ObjectAccess::READ_ONLY) reject();
  // A successful conditional response already acknowledges durable publication.
}

std::shared_ptr<ChecksumReader> ObjectDirectory::openChecksum(std::string_view, bool) {
  throw ReadOnlyError("checksum verification is unavailable on object storage");
}

void ObjectDirectory::requireWriter() const {
  if (!fileWrites) throw ReadOnlyError("object directory does not allow index writes");
}

std::unique_ptr<File> ObjectDirectory::createFile(std::string_view name) { return createFile(name, {}); }

std::unique_ptr<File> ObjectDirectory::createFile(std::string_view name, FileCreateOptions options) {
  requireWriter();
  if (options.expectedSize.value_or(0) > ObjectFile::maxBytes) {
    throw FileIOException("object output exceeds the 8 MiB limit: " + std::string(name));
  }
  return std::make_unique<ObjectFile>(name, *this, memory);
}

void ObjectDirectory::finishFile(File& file) {
  requireWriter();
  auto* output = dynamic_cast<ObjectFile*>(&file);
  if (!output || &output->directory != this || !output->sealed || output->installed) {
    throw FileIOException("object output must be closed and finished once by its directory");
  }
  auto object = key(file.name());
  auto bytes = std::as_bytes(std::span(output->buffer.get(), output->written));
  auto writeStop = fileWrites->get_token();
  auto result = store->put(object, bytes, ObjectStore::Condition::createOnly(), writeStop);
  using Outcome = ObjectStore::Outcome;
  if (result.outcome == Outcome::REFUSED) throw FileIOException("object file already exists: " + object);
  if (result.outcome != Outcome::APPLIED) {
    std::optional<ObjectStore::Whole> observed;
    try { observed = store->getWhole(object, ObjectFile::maxBytes, writeStop); }
    catch (...) {
      throw PublicationOutcomeUnknown("object file publication outcome unknown: " + object + result.diagnostic());
    }
    if (!observed) throw PublicationOutcomeUnknown("object file publication outcome unknown: " + object + result.diagnostic());
    if (observed->bytes.size() != bytes.size() ||
        (bytes.size() && memcmp(observed->bytes.data(), bytes.data(), bytes.size()))) {
      throw FileIOException("object file has different bytes: " + object);
    }
  }
  output->installed = true;
  output->buffer.reset();
  output->charge = StorageCharge();
}

bool ObjectDirectory::deleteFile(std::string_view name) {
  requireWriter();
  store->remove(key(name), stop);
  return true;
}

void ObjectDirectory::retireFile(std::string_view name, std::stop_token owner) {
  requireWriter();
  retirement->retire(key(name), owner);
}

void ObjectDirectory::deleteDurably(std::span<const std::string> names) {
  requireWriter();
  for (const auto& name : names) store->remove(key(name), stop);
}

void ObjectDirectory::deletePrefix(std::string_view namePrefix) {
  requireWriter();
  std::vector<FileInfo> files;
  listFiles(files);
  for (const auto& file : files) if (file.name.starts_with(namePrefix)) store->remove(key(file.name), stop);
}

void ObjectDirectory::reject() { throw ReadOnlyError("object store is read-only"); }

ObjectDirFactory::ObjectDirFactory(std::shared_ptr<ObjectStore> store, std::string backend, std::string nameSpace,
                                   std::string prefix, uint64_t maxWholeBytes, ObjectAccess access, std::stop_token stop,
                                   std::filesystem::path privateRoot)
    : store(std::move(store)), prefix(std::move(prefix)), identity{std::move(backend), std::move(nameSpace), "", ""},
      maxWholeBytes(maxWholeBytes), access(access), stop(stop) {
  if (!this->store || identity.backend.empty() || identity.nameSpace.empty() || !maxWholeBytes) {
    throw std::invalid_argument("object storage requires a transport, identity and positive whole-get limit");
  }
  if (writesIndex()) {
    auto checked = std::string_view(this->prefix);
    if (checked.ends_with('/')) checked.remove_suffix(1);
    checkedPath(StorageRoot::AUTHORITATIVE, checked);
  }
  if (!this->prefix.empty() && !this->prefix.ends_with('/')) this->prefix += '/';
  if (writesIndex()) {
    if (privateRoot.empty()) throw std::invalid_argument("direct object writer requires a local scratch path");
    privateStore = std::make_unique<FSDirFactory>(std::move(privateRoot));
    temps = privateStore->directory(StorageRoot::NODE_PRIVATE, "")->privateTemps;
    retirement = std::make_shared<ObjectRetirement>(this->store);
  }
}

std::string ObjectDirFactory::directoryPrefix(StorageRoot root, std::string_view path) const {
  auto relative = checkedPath(root, path);
  return relative.empty() ? prefix : prefix + relative + '/';
}

std::string ObjectDirFactory::objectKey(std::string_view path, std::string_view name) const {
  return ObjectDirectory(store, directoryPrefix(StorageRoot::AUTHORITATIVE, path), identity, maxWholeBytes, access, stop).key(name);
}

std::shared_ptr<Directory> ObjectDirFactory::directory(StorageRoot root, std::string_view path, ViewOptions options) {
  if (root == StorageRoot::NODE_PRIVATE) {
    if (privateStore) return privateStore->directory(root, path);
    throw ReadOnlyError("object storage has no node-private directory");
  }
  return std::make_shared<ObjectDirectory>(store, directoryPrefix(root, path), identity, maxWholeBytes, access, stop,
                                           retirement, std::move(options.account), temps);
}

void ObjectDirFactory::reservePrefix(std::string_view owner) {
  auto root = directory(StorageRoot::AUTHORITATIVE, "");
  auto observed = root->readPublished(writerReservation);
  if (!observed) {
    auto page = store->list(prefix, '/', {}, stop);
    if (!page.next && page.objects.empty() && page.prefixes.empty()) {
      try {
        if (root->publishFile(writerReservation, std::as_bytes(std::span(owner)), Directory::PublishMode::CREATE_ONLY)) return;
      } catch (const PublicationOutcomeUnknown&) {
        observed = root->readPublished(writerReservation);
        if (!observed) throw;
      }
    }
    if (!observed) observed = root->readPublished(writerReservation);
  }
  if (!observed || observed->bytes != owner) throw ObjectReservationConflict("bucket prefix has a different reservation or is occupied");
}

uint64_t ObjectDirFactory::droppedRetirementHints() const {
  return retirement ? retirement->droppedHints() : 0;
}

void ObjectDirFactory::proveWriterConditions() {
  proveObjectConditions(*store, prefix + ".luxir-direct-probe-" + newUuid(), stop);
}

bool ObjectDirFactory::removeTree(StorageRoot root, std::string_view path) {
  if (root == StorageRoot::NODE_PRIVATE && privateStore) return privateStore->removeTree(root, path);
  if (!writesIndex()) throw ReadOnlyError("object store is read-only");
  if (path.empty()) throw std::invalid_argument("cannot remove a storage root");
  auto tree = directoryPrefix(root, path);
  // Catalog retirement has removed STATE. Keep the lease fence across retries.
  if (!retirement->beginTreeRemoval(tree)) return false;
  try {
    auto dir = directory(root, path);
    std::vector<Directory::FileInfo> files;
    dir->listFiles(files);
    for (const auto& file : files) if (Manifest::indexFile(file.name)) store->remove(tree + file.name, stop);
  } catch (const std::exception& e) {
    LOG_WARN("Object tree retirement for '{}': {}", tree, e.what());
    return false;
  }
  retirement->endTreeRemoval(tree);
  return true;
}

std::vector<DirectoryFactory::Child> ObjectDirFactory::children(StorageRoot root, std::string_view path) {
  if (root == StorageRoot::NODE_PRIVATE) return privateStore ? privateStore->children(root, path) : std::vector<Child>();
  auto dir = directoryPrefix(root, path);
  std::vector<Child> result;
  listPages(*store, dir, stop, [&](const ObjectStore::Page& page) {
    for (const auto& entry : page.objects) {
      auto name = entry.key.substr(dir.size());
      if (!name.empty() && (!path.empty() || name != "node")) result.push_back({std::move(name), false});
    }
    for (const auto& child : page.prefixes) {
      auto name = child.substr(dir.size(), child.size() - dir.size() - 1);
      if (!path.empty() || name != "node") result.push_back({std::move(name), true});
    }
  });
  std::ranges::sort(result, {}, &Child::name);
  return result;
}

} // namespace luxir
