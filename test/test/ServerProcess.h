// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Runs the real `luxir` binary built next to luxir_test, for behavior that is
// process-wide (signals, listeners) and cannot be driven in-process.

#include <climits>
#include <csignal>
#include <filesystem>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <poll.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <gtest/gtest.h>

extern char** environ;

namespace luxir::test {

inline std::filesystem::path executablePath() {
#if defined(__APPLE__)
  char path[PATH_MAX];
  uint32_t size = sizeof(path);
  if (_NSGetExecutablePath(path, &size) != 0) return {};
  return std::filesystem::canonical(path);
#else
  return std::filesystem::read_symlink("/proc/self/exe");
#endif
}

inline std::filesystem::path luxirBinary() { return executablePath().parent_path() / "luxir"; }

// One spawned server with its combined stdout/stderr.  The destructor kills a
// server still running, so a failed assertion does not leak it.
class ServerProcess {
  pid_t pid_ = -1;
  int out = -1;

  int reap() {
    close(out);
    int status = 0;
    waitpid(pid_, &status, 0);
    pid_ = -1;
    return status;
  }

public:
  std::string output;

  explicit ServerProcess(const std::vector<std::string>& options) {
    int fds[2];
    EXPECT_EQ(0, pipe(fds));
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    std::vector<std::string> args{luxirBinary().string()};
    args.insert(args.end(), options.begin(), options.end());
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    EXPECT_EQ(0, posix_spawn(&pid_, argv[0], &actions, nullptr, argv.data(), environ));
    posix_spawn_file_actions_destroy(&actions);
    close(fds[1]);
    out = fds[0];
  }

  ServerProcess(const ServerProcess&) = delete;
  ServerProcess& operator=(const ServerProcess&) = delete;

  ~ServerProcess() {
    if (pid_ > 0) stop(SIGKILL);
  }

  pid_t pid() const { return pid_; }

  // Reads output until `text` appears or the stream ends / times out.
  bool readUntil(const std::string& text, int timeoutMs = 30000) {
    char buf[4096];
    while (output.find(text) == std::string::npos) {
      pollfd p{out, POLLIN, 0};
      if (poll(&p, 1, timeoutMs) <= 0) return false;
      ssize_t n = read(out, buf, sizeof(buf));
      if (n <= 0) return false;
      output.append(buf, (size_t)n);
    }
    return true;
  }

  // Signals a running server and returns its wait status.
  int stop(int signal = SIGTERM) {
    kill(pid_, signal);
    readUntil("\x04");  // drain output to EOF
    return reap();
  }

  // Waits for a server that exits on its own (a startup failure).
  int wait() {
    readUntil("\x04");
    return reap();
  }
};

} // namespace luxir::test
