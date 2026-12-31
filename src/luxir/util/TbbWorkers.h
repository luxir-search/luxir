// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <new>

#include <oneapi/tbb/global_control.h>

namespace luxir {

// Waits for the TBB workers to exit when it goes out of scope. Without it they
// are still running when the process exits, and whatever they free at thread
// exit (libgomp's per-thread settings) shows up as a leak. Only for main(),
// declared before every LuxirNode and arena: it ends the calling thread's use of
// TBB, so destroying it inside an arena aborts later, when that arena is left.
class TbbWorkerJoin {
  oneapi::tbb::task_scheduler_handle handle{oneapi::tbb::attach{}};
public:
  TbbWorkerJoin() = default;
  TbbWorkerJoin(const TbbWorkerJoin&) = delete;
  TbbWorkerJoin& operator=(const TbbWorkerJoin&) = delete;
  ~TbbWorkerJoin() { oneapi::tbb::finalize(handle, std::nothrow); }
};

}  // namespace luxir
