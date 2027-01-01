// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <bit>
#include <optional>
#include "luxir/store/StorageRegistry.h"

#include <stdexcept>

#include "luxir/api/build.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/store/object/S3ObjectStore.h"

namespace luxir {

namespace {

void checkName(std::string_view kind, std::string_view name) {
  if (name.empty()) throw std::invalid_argument("storage " + std::string(kind) + " name must not be empty");
  for (char c : name) {
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
      throw std::invalid_argument("invalid storage " + std::string(kind) + " name '" + std::string(name) +
                                  "'; use [a-z0-9_]+");
    }
  }
}

template <class Map>
void add(Map& map, bool frozen, std::string_view kind, std::string name, typename Map::mapped_type maker) {
  if (frozen) throw std::logic_error("storage registry is frozen; register during startup");
  checkName(kind, name);
  if (!maker) throw std::invalid_argument("null storage " + std::string(kind) + " maker '" + name + "'");
  if (map.contains(name)) throw std::invalid_argument("duplicate storage " + std::string(kind) + " '" + name + "'");
  map.emplace(std::move(name), std::move(maker));
}

template <class Map>
std::vector<std::string> names(const Map& map) {
  std::vector<std::string> result;
  for (const auto& entry : map) result.push_back(entry.first);
  return result;
}

std::string joined(const std::vector<std::string>& list) {
  std::string out;
  for (const auto& name : list) {
    if (!out.empty()) out += ", ";
    out += name;
  }
  return out;
}

}  // namespace

StorageOptions::StorageOptions(const ComponentOptions& settings) {
  for (const auto& [component, options] : settings) {
    auto& map = components[component];
    for (const auto& [key, text] : options) {
      auto* val = api::build::mapSlot(map.fields, options.size(), api::build::arenaStr(arena, key), arena);
      bool parsed = api::read_json(*val, text, arena);
      if (!parsed || !(std::holds_alternative<int64_t>(val->kind) || std::holds_alternative<double>(val->kind) ||
                       std::holds_alternative<bool>(val->kind) || std::holds_alternative<std::string_view>(val->kind))) {
        val->kind = api::build::arenaStr(arena, text);
      }
    }
  }
}

ParamReader StorageOptions::reader(std::string_view component, std::string owner) const {
  auto it = components.find(component);
  return ParamReader(std::move(owner), it == components.end() ? ParamReader::Entries{} : it->second.fields);
}

void StorageRegistry::addBackend(std::string name, BackendMaker maker) {
  add(backends, isFrozen, "backend", std::move(name), std::move(maker));
}

void StorageRegistry::addLayer(std::string name, LayerMaker maker) {
  add(layers, isFrozen, "layer", std::move(name), std::move(maker));
}

std::vector<std::string> StorageRegistry::backendNames() const { return names(backends); }
std::vector<std::string> StorageRegistry::layerNames() const { return names(layers); }

std::unique_ptr<DirectoryFactory> StorageRegistry::makeBackend(std::string_view name, const StorageContext& ctx) const {
  auto it = backends.find(name);
  if (it == backends.end()) {
    throw std::invalid_argument("unknown storage backend '" + std::string(name) +
                                "'; valid backends: " + joined(backendNames()));
  }
  return it->second(ctx);
}

std::unique_ptr<DirectoryFactory> StorageRegistry::makeLayer(std::string_view name, std::unique_ptr<DirectoryFactory> inner,
                                                             const StorageContext& ctx) const {
  auto it = layers.find(name);
  if (it == layers.end()) {
    std::string valid = joined(layerNames());
    throw std::invalid_argument("unknown storage layer '" + std::string(name) +
                                "'; valid layers: " + (valid.empty() ? "none registered" : valid));
  }
  return it->second(std::move(inner), ctx);
}

S3Options readS3Options(const ParamReader& params) {
  S3Options options;
  options.endpoint = params.getString("endpoint");
  options.region = params.getString("region", options.region);
  options.bucket = params.getString("bucket");
  options.pathStyle = params.getBool("path-style", options.pathStyle);
  options.caFile = params.getString("ca-file");
  auto credentials = params.getString("credentials", "env");
  if (credentials == "container") options.credentials = S3CredentialSource::CONTAINER;
  else if (credentials == "imds") options.credentials = S3CredentialSource::IMDS;
  else if (credentials == "web-identity") options.credentials = S3CredentialSource::WEB_IDENTITY;
  else if (credentials != "env") params.fail("credentials", "must be env, container, imds or web-identity");
  // A complete key is PREFIX/t/TENANT/i/INCARNATION/FILE. A tenant name takes up to 255 bytes and an incarnation
  // id 11, and 255 more are kept for the file name. A longer file name is refused when its request is made.
  constexpr size_t maxPrefixBytes = s3MaxKeyBytes - (1 + 2 + 255 + 3 + 11 + 1 + 255);
  auto prefix = params.getString("prefix");
  if (prefix.size() - prefix.ends_with('/') > maxPrefixBytes) {
    params.fail("prefix", "must be at most " + std::to_string(maxPrefixBytes) + " bytes: S3 limits a complete key to " +
                              std::to_string(s3MaxKeyBytes) + " UTF-8 bytes");
  }
  auto positive = [&](std::string_view key, int64_t fallback) {
    auto value = params.getInt(key, fallback);
    if (value <= 0 || value > INT32_MAX) params.fail(key, "must be a positive 32-bit integer");
    return value;
  };
  options.activeTransfers = (uint32_t)positive("active-transfers", options.activeTransfers);
  options.uploadTransfers = (uint32_t)positive("upload-transfers", options.uploadTransfers);
  options.uploadTimeout = std::chrono::milliseconds(positive("upload-timeout-ms", options.uploadTimeout.count()));
  options.maxAttempts = (uint32_t)positive("max-attempts", options.maxAttempts);
  options.timeout = std::chrono::milliseconds(positive("timeout-ms", options.timeout.count()));
  options.stallTimeout = std::chrono::seconds(positive("stall-timeout-s", options.stallTimeout.count()));
  options.connectTimeout = std::chrono::milliseconds(positive("connect-timeout-ms", options.connectTimeout.count()));
  validateS3Options(options);
  return options;
}

void registerBuiltinStorage(StorageRegistry& registry) {
  registry.addLayer("cache", [](std::unique_ptr<DirectoryFactory> inner, const StorageContext& ctx) {
    auto bytes = ctx.params.getBytes("bytes", 0);
    auto pins = ctx.params.getBytes("request-pin-bytes", 0);
    if (!bytes) ctx.params.fail("bytes", "must be positive (required when the cache layer is enabled)");
    CacheSourceTuning tuning;
    tuning.maxReadBytes = ctx.params.getBytes("max-read-bytes", tuning.maxReadBytes);
    if (!tuning.maxReadBytes || tuning.maxReadBytes > (1ULL << 30)) ctx.params.fail("max-read-bytes", "must be between 1 and 1GiB");
    tuning.mergeAmplification = ctx.params.getDouble("merge-amplification", tuning.mergeAmplification);
    if (!(tuning.mergeAmplification >= 1.0 && tuning.mergeAmplification <= 64.0)) {
      ctx.params.fail("merge-amplification", "must be between 1 and 64");
    }
    tuning.mergeGapBytes = ctx.params.getBytes("merge-gap-bytes", 0);
    if (tuning.mergeGapBytes > (1ULL << 30)) ctx.params.fail("merge-gap-bytes", "must be at most 1GiB");
    int64_t threads = ctx.params.getInt("io-threads", tuning.ioThreads);
    if (threads < 1 || threads > 1024) ctx.params.fail("io-threads", "must be between 1 and 1024");
    tuning.ioThreads = (uint32_t)threads;
    // The upper bound: kNN list rounds count their budget in 64KiB chunks.
    auto chunk = ctx.params.getBytes("chunk-bytes", 64 << 10);
    if (!std::has_single_bit(chunk) || chunk < 4096 || chunk > (64 << 10)) {
      ctx.params.fail("chunk-bytes", "must be a power of two from 4KiB to 64KiB");
    }
    std::optional<uint64_t> overflow;
    if (ctx.params.has("overflow-bytes")) overflow = ctx.params.getBytes("overflow-bytes", 0);
    // Above the floor that refuses documents: a search must not bring the disk down to that.
    constexpr uint64_t margin = 512ULL << 20;
    uint64_t freeDisk = ((uint64_t)std::max<int64_t>(0, ctx.config.index.min_free_disk_mb) << 20) + margin;
    return std::make_unique<CacheDirFactory>(std::move(inner), bytes, pins,
        ctx.params.getBool("headroom", true), ctx.params.getBytes("headroom-reserve-bytes", 0), tuning, chunk,
        overflow, freeDisk);
  });
  registry.addBackend("ram", [](const StorageContext& ctx) -> std::unique_ptr<DirectoryFactory> {
    if (ctx.config.read_only) {
      throw std::runtime_error("--read-only requires a persistent --store.backend such as fs; there is no "
                               "existing data to serve with backend=" + ctx.config.store.backend);
    }
    uint64_t limitMb = ctx.config.store.ram_limit_mb;
    if (limitMb > UINT64_MAX / (1024 * 1024)) throw std::invalid_argument("store.ram_limit_mb is too large");
    return std::make_unique<RAMDirFactory>(limitMb * 1024 * 1024, ctx.reclaim);
  });
  registry.addBackend("fs", [](const StorageContext& ctx) -> std::unique_ptr<DirectoryFactory> {
    return std::make_unique<FSDirFactory>(ctx.config.store.data_dir, ctx.config.read_only);
  });
  registry.addBackend("s3", [](const StorageContext& ctx) {
    auto options = readS3Options(ctx.params);
    bool write = ctx.params.getBool("write", false);
    if (write && (ctx.config.read_only || !ctx.config.replication.source.empty() || ctx.config.bucket_sync.enabled())) {
      throw std::invalid_argument("direct object writing cannot be combined with read-only, following, or bucket sync");
    }
    if (write && (ctx.config.node.id.empty() || ctx.config.node.random)) {
      throw std::invalid_argument("direct object writing requires a stable node.id");
    }
    auto store = std::make_shared<S3ObjectStore>(std::move(options));
    auto prefix = std::string(ctx.params.getString("prefix"));
    if (!write) return std::make_unique<ObjectDirFactory>(store, "s3", store->nameSpace(), std::move(prefix));
    auto age = ctx.params.getInt("upload-max-age-ms", defaultObjectUploadMaxAge.count());
    if (age <= 0 || age > INT32_MAX) ctx.params.fail("upload-max-age-ms", "must be a positive 32-bit integer");
    return std::make_unique<ObjectDirFactory>(store, "s3", store->nameSpace(), std::move(prefix),
        ObjectDirFactory::defaultMaxWholeBytes, ObjectAccess::WRITE, std::stop_token(), ctx.config.store.data_dir,
        ctx.params.getBytes("merge-tail-bytes", defaultObjectMergeTailBytes), std::chrono::milliseconds(age),
        ctx.params.getBytes("merge-stage-bytes", 0));
  });
  registry.addBackend("shared_fs", [](const StorageContext& ctx) -> std::unique_ptr<DirectoryFactory> {
    if (!ctx.config.replication.source.empty()) throw std::invalid_argument("shared_fs cannot run as a follower");
    return std::make_unique<FSDirFactory>(ctx.config.store.data_dir, ctx.config.read_only,
                                        FSDirFactory::Mode::SHARED, ctx.config.node.id);
  });
}

StorageRegistry& StorageRegistry::global() {
  static StorageRegistry instance = [] {
    StorageRegistry registry;
    registerBuiltinStorage(registry);
    return registry;
  }();
  return instance;
}

}  // namespace luxir
