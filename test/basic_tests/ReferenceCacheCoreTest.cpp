// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CacheCoreConformance.h"
#include "test/ReferenceCacheCore.h"

namespace luxir::test {

INSTANTIATE_TEST_SUITE_P(Reference, CacheCoreConformance,
    ::testing::Values(CacheCoreFactory{"Reference", makeReferenceCacheCore, false}),
    [](const ::testing::TestParamInfo<CacheCoreFactory>& info) { return info.param.name; });

} // namespace luxir::test
