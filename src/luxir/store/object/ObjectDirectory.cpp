// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ObjectDirectory.h"
#include "ObjectReadSource.h"
#include "luxir/store/FileIOException.h"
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
                                 uint64_t maxWholeBytes, ObjectAccess access, std::stop_token stop)
    : store(std::move(store)), prefix(std::move(prefix)), identity(std::move(identity)), maxWholeBytes(maxWholeBytes),
      access(access), stop(stop) {
  if (access == ObjectAccess::PUBLISH && !this->store->supportsWrites()) reject();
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
  return std::make_shared<ObjectReadSource>(store, std::move(id), size);
}

std::optional<Directory::Publication> ObjectDirectory::readPublished(std::string_view name) {
  auto object = store->getWhole(key(name), maxWholeBytes, stop);
  if (!object) return {};
  return Publication{std::move(object->bytes), std::move(object->version)};
}

std::optional<Directory::PublicationVersion> ObjectDirectory::publishFile(
    std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) {
  if (access != ObjectAccess::PUBLISH) reject();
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
      throw PublicationNotApplied(currentExceptionInfo(ErrorKind::INTERNAL));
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
  if (access != ObjectAccess::PUBLISH) reject();
  // A successful conditional response already acknowledges durable publication.
}

std::shared_ptr<ChecksumReader> ObjectDirectory::openChecksum(std::string_view, bool) {
  throw ReadOnlyError("checksum verification is unavailable on object storage");
}

void ObjectDirectory::reject() { throw ReadOnlyError("object store is read-only"); }

ObjectDirFactory::ObjectDirFactory(std::shared_ptr<ObjectStore> store, std::string backend, std::string nameSpace,
                                   std::string prefix, uint64_t maxWholeBytes, ObjectAccess access, std::stop_token stop)
    : store(std::move(store)), prefix(std::move(prefix)), identity{std::move(backend), std::move(nameSpace), "", ""},
      maxWholeBytes(maxWholeBytes), access(access), stop(stop) {
  if (!this->store || identity.backend.empty() || identity.nameSpace.empty() || !maxWholeBytes) {
    throw std::invalid_argument("object storage requires a transport, identity and positive whole-get limit");
  }
  if (!this->prefix.empty() && !this->prefix.ends_with('/')) this->prefix += '/';
}

std::string ObjectDirFactory::directoryPrefix(StorageRoot root, std::string_view path) const {
  auto relative = checkedPath(root, path);
  return relative.empty() ? prefix : prefix + relative + '/';
}

std::string ObjectDirFactory::objectKey(std::string_view path, std::string_view name) const {
  return ObjectDirectory(store, directoryPrefix(StorageRoot::AUTHORITATIVE, path), identity, maxWholeBytes, access, stop).key(name);
}

std::shared_ptr<Directory> ObjectDirFactory::directory(StorageRoot root, std::string_view path, ViewOptions) {
  if (root == StorageRoot::NODE_PRIVATE) throw ReadOnlyError("object storage has no node-private directory");
  return std::make_shared<ObjectDirectory>(store, directoryPrefix(root, path), identity, maxWholeBytes, access, stop);
}

std::vector<DirectoryFactory::Child> ObjectDirFactory::children(StorageRoot root, std::string_view path) {
  if (root == StorageRoot::NODE_PRIVATE) return {};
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
