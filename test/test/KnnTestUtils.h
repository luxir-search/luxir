// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "luxir/query/KnnQuery.h"
#include "TestUtils.h"

namespace luxir::test {
// Routing is independent of the tiny-corpus IVF build policy.
class ForceIvfGuard {
  SearchOverridesGuard<KnnQuery::Routing, KnnQuery::Completion, double> saved{
      KnnQuery::tuning.routing, KnnQuery::tuning.completion, KnnQuery::tuning.segmentMinListScale};
public:
  ForceIvfGuard() {
    KnnQuery::tuning.routing = KnnQuery::Routing::FORCE_IVF;
    KnnQuery::tuning.completion = KnnQuery::Completion::OFF; // Mechanics/calibration must stay on IVF.
    KnnQuery::tuning.segmentMinListScale = 0; // Tiny corpora: only the shared budget allocates.
  }
};

// Tiny test corpora sit below the small-field exact routing and the
// small-segment list minimum; this turns both off so AUTO routing and the
// shared budget are what a test sees.
class SmallIvfQueryGuard {
  SearchOverridesGuard<double, int64_t> saved{KnnQuery::tuning.segmentMinListScale, KnnQuery::tuning.exactBelowVectors};
public:
  SmallIvfQueryGuard() {
    KnnQuery::tuning.segmentMinListScale = 0;
    KnnQuery::tuning.exactBelowVectors = 0;
  }
};
}
