// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir_main.h"
#include "luxir/util/ErrorLog.h"
#include "luxir/util/TbbWorkers.h"

int main(int argc, char** argv) {
  luxir::TbbWorkerJoin tbbWorkers;  // here, since tests call luxir_main in-process
  try { return luxir_main(argc, argv, luxir::addConfiguredPlugins); }
  catch (...) {
    luxir::logCurrentException({"process", {}, {}, {}});
    return 1;
  }
}
