// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/index/MergePolicyRegistry.h"

#include <algorithm>
#include <stdexcept>

#include "luxir/api/padded_input.h"
#include "luxir/index/LogMergePolicy.h"

namespace luxir {

MergePolicySpec::MergePolicySpec(const api::MergePolicyDef& source) {
  std::vector<std::byte> bytes;
  if (!api::encode(source, bytes)) throw std::runtime_error("Failed to serialize MergePolicyDef");
  if (!api::decode(def, api::copyToPaddedInput(bytes, arena), arena)) {
    throw std::runtime_error("Failed to parse MergePolicyDef");
  }
}

void MergePolicyRegistry::add(std::string name, Maker maker) {
  if (isFrozen) throw std::logic_error("merge policy registry is frozen; register during startup");
  if (name.empty()) throw std::invalid_argument("merge policy name must not be empty");
  for (char c : name) {
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
      throw std::invalid_argument("invalid merge policy name '" + name + "'; use [a-z0-9_]+");
    }
  }
  if (!maker) throw std::invalid_argument("null merge policy maker '" + name + "'");
  if (makers.contains(name)) throw std::invalid_argument("duplicate merge policy '" + name + "'");
  makers.emplace(std::move(name), std::move(maker));
}

std::vector<std::string> MergePolicyRegistry::names() const {
  std::vector<std::string> result;
  for (const auto& entry : makers) result.push_back(entry.first);
  return result;
}

std::unique_ptr<MergePolicy> MergePolicyRegistry::make(std::string_view name, const ParamReader::Entries& params,
                                                       int32_t nodeMergeFactor, const MergeLimits& limits) const {
  if (name.empty()) name = DEFAULT_POLICY;
  auto it = makers.find(name);
  if (it == makers.end()) {
    std::string valid;
    for (const auto& entry : makers) valid += (valid.empty() ? "" : ", ") + entry.first;
    throw std::invalid_argument("unknown merge policy '" + std::string(name) + "'; valid policies: " + valid);
  }
  ParamReader reader("merge_policy '" + it->first + "'", params);
  auto policy = it->second(MergePolicyContext{reader, nodeMergeFactor, limits});
  reader.rejectUnknown();
  if (!policy) throw std::logic_error("merge policy maker '" + it->first + "' returned null");
  return policy;
}

std::unique_ptr<MergePolicy> MergePolicyRegistry::make(const MergePolicySpec* spec, int32_t nodeMergeFactor,
                                                       const MergeLimits& limits) const {
  if (!spec) return make(DEFAULT_POLICY, {}, nodeMergeFactor, limits);
  return make(spec->def.name, spec->def.params, nodeMergeFactor, limits);
}

MergeLimits resolveMergeLimits(const api::MergePolicyDef* def, bool remote, bool vectors,
                               const MergeLimitDefaults& defaults) {
  MergeLimits limits;
  limits.maxMergedSegmentBytes = defaults.maxBytes;
  limits.maxMergedSegmentDocs = defaults.maxDocs;
  if (remote) {
    limits.maxMergedSegmentBytes = defaults.remoteMaxBytes;
    limits.maxMergedSegmentDocs = defaults.remoteMaxDocs;
  } else if (vectors) {
    limits.maxMergedSegmentBytes = defaults.vectorMaxBytes;
    limits.maxMergedSegmentDocs = defaults.vectorMaxDocs;
  }
  if (def) {
    if (def->max_merged_segment_bytes) limits.maxMergedSegmentBytes = *def->max_merged_segment_bytes;
    if (def->max_merged_segment_docs) limits.maxMergedSegmentDocs = (int64_t)*def->max_merged_segment_docs;
    if (def->deletes_pct_allowed) limits.deletesPctAllowed = (int32_t)*def->deletes_pct_allowed;
    if (def->idle_merge_after_ms) {
      limits.idleMergeAfterMs = (int64_t)std::min<uint64_t>(*def->idle_merge_after_ms, MergeLimits::MAX_IDLE_MERGE_AFTER_MS);
    }
  }
  return limits;
}

void validateMergeLimits(const api::MergePolicyDef& def) {
  if (def.max_merged_segment_docs && *def.max_merged_segment_docs > (uint64_t)INT32_MAX) {
    throw std::invalid_argument("max_merged_segment_docs must be at most 2147483647 (0 = unlimited)");
  }
  if (def.deletes_pct_allowed && (*def.deletes_pct_allowed < 1 || *def.deletes_pct_allowed > 100)) {
    throw std::invalid_argument("deletes_pct_allowed must be from 1 to 100 (100 never rewrites for deletes)");
  }
  if (def.idle_merge_after_ms && *def.idle_merge_after_ms > (uint64_t)MergeLimits::MAX_IDLE_MERGE_AFTER_MS) {
    throw std::invalid_argument("idle_merge_after_ms must be at most 2592000000 (30 days; 0 = never)");
  }
}

void MergePolicyRegistry::validate(std::string_view name, const ParamReader::Entries& params) const {
  make(name, params, LogMergePolicy::DEFAULT_MERGE_FACTOR);
}

void registerBuiltinMergePolicies(MergePolicyRegistry& registry) {
  registry.add(std::string(LogMergePolicy::NAME), [](const MergePolicyContext& ctx) {
    int64_t factor = ctx.params.getInt("merge_factor", ctx.nodeMergeFactor);
    if (factor < 2 || factor > INT32_MAX) ctx.params.fail("merge_factor", "must be an integer from 2 to 2147483647");
    return std::make_unique<LogMergePolicy>((int32_t)factor, ctx.limits);
  });
}

MergePolicyRegistry& MergePolicyRegistry::global() {
  static MergePolicyRegistry instance = [] {
    MergePolicyRegistry registry;
    registerBuiltinMergePolicies(registry);
    return registry;
  }();
  return instance;
}

}  // namespace luxir
