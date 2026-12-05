// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef __linux__
#include <cstdint>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace luxir::test {
// Count only the measured worker, excluding setup and the reclaimer.
class PerfCounts {
  int cycles;
  int instructions;

  static int open(uint64_t event, int group) {
    perf_event_attr attr{};
    attr.size = sizeof(attr);
    attr.type = PERF_TYPE_HARDWARE;
    attr.config = event;
    attr.disabled = group < 0;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    return (int)syscall(SYS_perf_event_open, &attr, 0, -1, group, 0);
  }
public:
  struct Sample {
    uint64_t nr = 0;
    uint64_t enabled = 0;
    uint64_t running = 0;
    uint64_t cycles = 0;
    uint64_t instructions = 0;

    double scale() const { return (double)enabled / (double)running; }
  };

  PerfCounts() : cycles(open(PERF_COUNT_HW_CPU_CYCLES, -1)),
      instructions(cycles < 0 ? -1 : open(PERF_COUNT_HW_INSTRUCTIONS, cycles)) {}
  ~PerfCounts() {
    if (instructions >= 0) close(instructions);
    if (cycles >= 0) close(cycles);
  }
  bool start() const { return instructions >= 0 && ioctl(cycles, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) == 0; }
  Sample stop() const {
    Sample result;
    if (ioctl(cycles, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) == 0 &&
        read(cycles, &result, sizeof(result)) == (ssize_t)sizeof(result) && result.nr == 2) return result;
    return {};
  }
};

} // namespace luxir::test
#endif
