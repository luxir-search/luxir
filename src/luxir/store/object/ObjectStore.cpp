// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ObjectStore.h"
#include "ObjectUpload.h"

namespace luxir {
ObjectStore::ObjectStore() = default;
ObjectStore::~ObjectStore() = default;

UploadWorkers& ObjectStore::uploadWorkers() {
  std::lock_guard lock(uploadMutex);
  if (!uploads) uploads = std::make_unique<UploadWorkers>(*this);
  return *uploads;
}

const UploadWorkers* ObjectStore::uploadWorkersIfStarted() {
  std::lock_guard lock(uploadMutex);
  return uploads.get();
}

std::string ObjectStore::Failure::describe() const {
  std::string text;
  switch (kind) {
  case ObjectStoreError::Kind::MISSING: text = "missing"; break;
  case ObjectStoreError::Kind::VERSION_CHANGED: text = "condition refused"; break;
  case ObjectStoreError::Kind::RETRY_EXHAUSTED: text = "retryable failure"; break;
  case ObjectStoreError::Kind::CONFIGURATION: text = "configuration failure"; break;
  case ObjectStoreError::Kind::DAMAGED: text = "invalid response"; break;
  case ObjectStoreError::Kind::CANCELLED: text = "cancelled"; break;
  }
  if (status) text += " HTTP " + std::to_string(status);
  if (!code.empty()) text += " " + code;
  return text + ids;
}

std::string ObjectStore::Mutation::diagnostic() const {
  std::string text;
  if (firstAmbiguous) text += " (first: " + firstAmbiguous->describe() + ')';
  if (lastFailure) text += " (last: " + lastFailure->describe() + ')';
  return text;
}

} // namespace luxir
