// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"

namespace luxir::test {

// Explicit owner for a test or benchmark that calls readers without SearchEngine.
class TestReadScope {
  OperationReadScope reads;
  ReadFrameBinding binding;
public:
  TestReadScope() : binding({&reads.scope, nullptr}) {}
};

} // namespace luxir::test
