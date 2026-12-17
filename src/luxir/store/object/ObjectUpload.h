// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"

namespace luxir {

// Uploads an immutable source under a fresh key, or verifies the bytes already there.
// Cancellation drains outstanding source reads and aborts a known upload session.
void uploadObject(ObjectStore& store, std::string_view key, ReadSource& source, std::stop_token stop = {});

} // namespace luxir
