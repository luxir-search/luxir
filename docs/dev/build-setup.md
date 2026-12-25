# Build Setup

Detailed build and environment notes for a source checkout.

The instructions below describe the native GCC/vcpkg environment used by the
`gcc-*` presets, with one vcpkg checkout at `/opt/vcpkg`. Its dependencies and
compiler are built for the native host. The
[development container](container-build.md) provides an alternative with the
compiler and normal/ASan dependencies included. Both workflows use the vcpkg
revision recorded as `builtin-baseline` in [deps/vcpkg.json](../../deps/vcpkg.json),
the same manifest, and the same overlay ports. Native dependencies are installed
in `/opt/vcpkg/installed-native` and `/opt/vcpkg/installed-native-asan`.

The native workflow runs on Linux x86-64 and ARM64 hosts and on Apple silicon.
For a Linux ARM64 executable built on an x86-64 host,
use the [ARM64 cross-build workflow](arm64-build.md).

## Development Requirements

- C++26-capable GCC and matching libstdc++; the currently verified environment
  uses a GCC 16 development snapshot
- CMake 3.25+ (the preset file uses schema version 6) and Ninja
- vcpkg (toolchain files expected at `/opt/vcpkg/`)
- Host tools: pkg-config, Python 3, curl, zip, unzip, and tar
- Dependencies: Protobuf, gRPC, Intel TBB, Boost, xxHash, spdlog, CLI11,
  LZ4, Zstandard, FAISS, glaze, GTL, jemalloc, GoogleTest, and Google
  Benchmark. The compiler supplies OpenMP; FastPFOR is fetched and uni-algo is
  vendored

The build targets the host CPU (`-march=native`, or the host's `-mcpu` on Apple
silicon); a release binary is intended for the machine class on which its
dependencies and Luxir itself were built.
TBB and its internal tbbmalloc allocator are static vcpkg libraries. Static
jemalloc replaces malloc/free and operator new/delete process-wide in every
build by default unless sanitizer flags are present (`LUXIR_JEMALLOC` then
defaults to `OFF`); explicitly enabling both is an error. The startup banner
reports the allocator version and effective configuration. The jemalloc overlay
embeds allocator defaults; see [dependency settings](../../deps/README.txt).
For Valgrind, configure a build with `-DLUXIR_JEMALLOC=OFF` or run with
`--soname-synonyms=somalloc=NONE`. OpenBLAS supplies C LAPACK (Accelerate does
on macOS), so neither a Fortran compiler nor a Fortran runtime is required. Native builds retain shared
GCC runtimes; the container's static runtime setting is a separate packaging
choice.

## Prepare a checkout

Initialize the code-generation submodule first:

```bash
git submodule update --init
```

Install or clone vcpkg at `/opt/vcpkg` and bootstrap it. The absolute path is
part of the current GCC presets:

```bash
sudo git clone https://github.com/microsoft/vcpkg.git /opt/vcpkg
sudo chown -R "$(id -un):$(id -gn)" /opt/vcpkg
luxir_vcpkg_revision=$(python3 -c 'import json; print(json.load(open("deps/vcpkg.json"))["builtin-baseline"])')
git -C /opt/vcpkg checkout --detach "$luxir_vcpkg_revision"
/opt/vcpkg/bootstrap-vcpkg.sh -disableMetrics
```

Install the host tools (in addition to GCC/G++, CMake, and Ninja):

```bash
sudo apt install pkg-config python3 curl zip unzip tar
```

On macOS, install the Command Line Tools (`xcode-select --install`), then the
compiler and build tools from Homebrew; [macOS](#macos-apple-silicon) lists the
differences from Linux:

```bash
brew install gcc cmake ninja pkg-config ccache
```

Build both native dependency variants:

```bash
./deps/make_deps.sh
```

The script fetches pinned FastPFOR sources, checks the vcpkg revision, and installs
the manifest sequentially with `x64-linux-luxir-native` and
`x64-linux-luxir-native-asan` (`arm64-linux-luxir-native*` on ARM64 Linux).
Dependency build jobs default to what the cores
and memory allow (`tools/build-jobs`); `VCPKG_MAX_CONCURRENCY` overrides
that. Both variants include
Debug and Release libraries. ASan uses unsanitized host tools from the
Release-only `x64-linux-luxir-native-host` triplet, avoiding duplicated normal
Debug libraries in the ASan install. Normal native builds reuse their target
triplet for host tools.

The script fingerprints the selected GCC compilers' effective native CPU options
for vcpkg's binary cache, so a package built on one CPU is not reused on another
with different native settings. Use this script when updating dependencies;
direct native-triplet installs require that fingerprint. `CC` and `CXX` default
to `gcc-16` and `g++-16`; the native presets pin those same compiler names.
If overriding them, select the same compilers when configuring Luxir.
Existing build directories need a fresh configure (`cmake --preset <name> --fresh`)
because CMake cannot switch compilers in an existing cache. Reapply local CMake
options when refreshing.

After changing the manifest or overlays, rerun the script. To update vcpkg itself,
change the manifest baseline, check out that revision in `/opt/vcpkg`, bootstrap
again, then rerun the script. No changes to upstream ports or triplets are needed.

### macOS (Apple silicon)

The same presets and setup script work with Homebrew GCC. On macOS:

- Dependencies use the `arm64-osx-luxir-m1*` triplets: a fixed `apple-m1`
  and macOS 15 baseline instead of the host CPU, so one install serves local
  builds and binaries for other Macs. Later Apple cores add only BF16 and int8
  matrix-multiply instructions, and no dependency header tests for them, so
  Luxir built for a newer chip sees the same inline dependency code. No CPU
  fingerprint is needed.
- `LUXIR_CPU_TARGET=native` resolves to the host chip (`apple-m5` and so on,
  from `sysctl`), since GCC's `-mcpu=native` reports every Apple core as
  `apple-m1`. Configure with `-DLUXIR_CPU_TARGET=apple-m1` for a binary that
  runs on any Apple silicon Mac.
- jemalloc is not yet supported; `LUXIR_JEMALLOC` defaults to `OFF`.
- ASan works, but leave `detect_leaks` off. GCC has no working LeakSanitizer
  there, and its exit-time check can deadlock a process that still has
  threads, such as the `luxir` server ServerShutdownTest spawns.
- FAISS uses Apple's Accelerate for BLAS and LAPACK instead of OpenBLAS. Its
  matrix unit runs SGEMM at about 15 times the rate of single-threaded
  OpenBLAS on an M5. Accelerate runs its own threads; `VECLIB_MAXIMUM_THREADS`
  caps them.
- FAISS is built without its Metal GPU backend, which needs Xcode's `metal`
  compiler.

For a distributable binary, use `macos-release`. It inherits `base-native`
and `base-release`, fixes the CPU at apple-m1, links GCC runtimes statically,
and uses `/opt/vcpkg/installed-native-release`. Prepare that install with
`LUXIR_DEPS_VARIANTS=native-release deps/make_deps.sh`; it builds only Release,
without ASan. `gcc-release` remains the host-CPU developer build with shared
runtimes. Both Luxir and the dependency triplets read the deployment target
from `deps/triplets/common/macos-version.cmake` before compiler detection.

Publish binaries on macOS 15. A local developer build on a newer system still
works, but its Homebrew static runtime objects can require that newer system,
regardless of the deployment target requested from the linker.

When migrating an existing build from the old classic-mode dependencies, reset
the CMake caches so cached package paths cannot retain system TBB or the old
Fortran LAPACK provider:

```bash
cmake --fresh --preset gcc-debug
cmake --fresh --preset gcc-release
cmake --fresh --preset gcc-debug-asan
```

Reapply local CMake options such as `-DLUXIR_LOCAL_TARGETS=ON` when refreshing.
The new installs do not modify `/opt/vcpkg/installed` or `/opt/vcpkg_asan`.
Those legacy installations can be removed after migrating their consumers.
See [deps/README.txt](../../deps/README.txt) for the dependency configuration.
The exact host compiler build and system packages are not pinned by this workflow.

### Deferring the Release-only host migration

Changing the scripts and presets does not rebuild or remove installed packages.
Existing native build trees can keep using their current dependencies. If the
ASan install still contains host tools under `x64-linux-luxir-native`, use this
temporary override when configuring before the next dependency setup run:

```bash
cmake --preset gcc-debug-asan -DVCPKG_HOST_TRIPLET=x64-linux-luxir-native
```

Use the same override for `gcc-release-asan` if needed. Normal native presets
need no override. When ready to migrate:

```bash
./deps/make_deps.sh
cmake --fresh --preset gcc-debug-asan
```

The setup run replaces the ASan install's old host packages with Release-only
host packages and can rebuild affected dependencies. Refresh any other native
ASan build trees too, reapplying local CMake options. This clears cached paths
to the old host tools. The disk-space saving occurs during this migration.

The project uses CMake (Ninja generator) with vcpkg. ccache, a fast linker
(mold 2.31.0 or newer, else lld or gold), and a precompiled header are used
when available. Each preset builds
into `build/<preset-name>/`, with binaries in `build/<preset-name>/bin/`.

The presets are GCC-only. Clang presets existed but were never usable: FAISS and
OpenMP are only set up in the GCC vcpkg roots, so configuring one failed at
`find_package(OpenMP)`. Building for Clang means preparing a Clang vcpkg root
with those dependencies first, then adding the preset back.

## Parallelism and shared caches

A plain `cmake --build` uses one compile job per physical core by default.
At configure time, `tools/build-jobs --limits` reports the CPU and memory
limits visible to the build, including cgroup limits. The Ninja compile pool
limits the job count. Use `-DLUXIR_COMPILE_JOBS=N` to override that count.

`tools/build-slot` also checks that the running compilers and the next source
fit in memory. It estimates the peak in MiB from the source and compiler
flags, leaving the larger of 1.5 GiB or 1/16 of RAM for other work. The
estimates are based on GCC 16 measurements. Actual usage can vary with the
compiler and source changes. A compile larger than the budget runs alone.

Each compiler holds one file lock recording its reservation until it exits.
The lock directory defaults to `~/.cache/luxir/build-slots`. Worktrees and
the development container use the same directory, so the launcher accounts
for running compilers across builds. Set `-DLUXIR_BUILD_SLOT_DIR=` to use
private locks in this build tree. This keeps memory accounting within the
build. Run `tools/test-build-slot` to exercise admission and crash recovery.

Shared state lives outside the checkout, so a new worktree reuses it:

- Native vcpkg dependencies are installed once under `/opt/vcpkg`, with
  vcpkg's default binary cache and downloads. vcpkg serializes installs that
  share its root. The install directories follow the manifest of the most recent
  `deps/make_deps.sh` run, so a branch that changes dependencies affects every
  native worktree once it is installed.
- ccache uses its normal cache directory. Objects are shared between worktrees
  at different paths because `LUXIR_CCACHE_RELATIVE_PATHS` is on by default
  (every checkout involved, including the main one, needs it). It sets
  `CCACHE_BASEDIR` to the checkout and maps the checkout to `.` in debug
  information, with two costs: compiler diagnostics and `__FILE__` name sources
  relative to the build directory (`../../src/...`), and debuggers resolve
  sources from the checkout root, so start GDB there or add it with
  `directory`. Configure with `-DLUXIR_CCACHE_RELATIVE_PATHS=OFF` for absolute
  paths in a checkout that never shares. Size the cache for several builds,
  e.g. `ccache -M 40G`: a cache that is too small evicts objects before
  another worktree can reuse them.
- `LUXIR_CACHE_DIR` (default `~/.cache/luxir`, or `$XDG_CACHE_HOME/luxir`) holds
  the build slots, the [ARM64](arm64-build.md) toolchain, vcpkg checkout,
  downloads, and binary packages, and the development container's ccache.
  Setup steps that write shared state take a lock, and vcpkg's binary cache
  is keyed by package ABI, so concurrent builds and different branches do not
  corrupt it.

Build directories and per-build installs (such as `build/arm64-deps`) stay in
each worktree. With `LUXIR_CCACHE_RELATIVE_PATHS` on they must physically be
there: ccache rewrites paths relative to the real working directory, so a build
directory outside the worktree (through `-B` or a `build/` symlink) puts the
worktree's name in every hashed path and never hits another worktree's objects.
Configure warns about such a build directory. A worktree reached through a
symlink shares normally.

`tools/worktree add NAME [START]` creates a worktree under
`LUXIR_WORKTREE_ROOT` (default `<main checkout>-wt`) with the submodule and
FastPFOR fetched. It checks out branch NAME, creating it from START (default:
the main checkout's HEAD) if it does not exist. `tools/worktree remove NAME`
deletes a worktree with its builds and keeps its branch. Without `-f` it
refuses when that would lose uncommitted changes or commits on no branch, tag,
or remote, including a submodule's. `tools/worktree list` shows each worktree
with its build size. Build directories take 10 to 20 GB per worktree, so on a
machine whose source disk is short of space, point `LUXIR_WORKTREE_ROOT` at a
larger one. Avoid `/tmp` and `/var/tmp`, where systemd-tmpfiles can delete
files left untouched for days.

## Fresh checkout / after `rm -rf build/`

Generated API and descriptor headers only exist after a build, and IDE code
insight parses sources that include them. On a fresh checkout or after deleting
`build/`, configure and build once before treating missing generated headers as
an IDE problem. Each preset needs its own initial generation. The repo-root
`.clangd` makes clangd ignore the GCC precompiled header; the GCC/Ninja build
still uses the PCH normally.

Delete any non-preset CLion "Debug" profile -- it has no vcpkg toolchain and will fail.

## Build and test

When working with the native toolchain, use the non-ASan debug build for iteration:

```bash
cmake --preset gcc-debug
cmake --build --preset gcc-debug
ctest --test-dir build/gcc-debug -j 8 --output-on-failure
```

Build the optimized server with:

```bash
cmake --preset gcc-release
cmake --build --preset gcc-release
./build/gcc-release/bin/luxir
```

In every preset, luxir_test and the generated proto code get line tables
(`-g1`) rather than full debug info, which keeps test objects and the
luxir_test link small. To inspect a test's local variables in a debugger,
configure with `-DLUXIR_FULL_TEST_DEBUG_INFO=ON`.

To build and run only the tests relevant to the current change while
iterating, use `tools/affected-tests --run` (see its header for how it picks
tests). Run the whole suite with CTest before committing. CTest runs the main
suite in 8 parts, which `-j 8` runs at once, then the tests that compare
timings on their own. It runs each isolated test executable once. Run the
binary directly when you need a particular GoogleTest filter or Luxir test
option, or to rerun a failed test by itself: some are sensitive to the load.

Before committing memory-sensitive work, run the ASan build:

The ASan presets use the instrumented dependencies in
`/opt/vcpkg/installed-native-asan`, built by the same setup script.
`gcc-debug-asan` compiles Luxir with `-g1`: backtraces keep functions, inlined
frames, and line numbers, but a debugger cannot show local variables. To
inspect locals under ASan, configure with
`-DCMAKE_CXX_FLAGS_DEBUG="-g -Og -ftrivial-auto-var-init=pattern"`.

```bash
cmake --preset gcc-debug-asan
cmake --build --preset gcc-debug-asan
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build/gcc-debug-asan -j 8 --output-on-failure
```

On macOS, run the tests without `ASAN_OPTIONS` (see
[macOS](#macos-apple-silicon)).

UndefinedBehaviorSanitizer has its own preset over the normal dependencies (it
does not replace the allocator, so jemalloc stays). Any finding aborts the run
with a report: signed overflow, out-of-bounds array indexing, bad shifts,
invalid enum or bool values, float-to-integer overflow, and unreachable code.
Some checks are left out:

- `null`, `nonnull-attribute` and `returns-nonnull-attribute`: under GCC they
  turn off null-pointer-check folding, which breaks compile-time checks that
  compare function addresses with `nullptr`. A null dereference still crashes,
  and ASan reports it.
- `vptr`: oneTBB's flow graph, which runs every update, frees a task by
  downcasting it after its destructor ran, and GCC cannot suppress a report
  from inlined third-party code.
- `alignment`: the term hash packs values unaligned in its memory pool to save
  space, and segment decoding reads words at arbitrary offsets. Code that
  reads unaligned data should use `loadUnaligned` and `storeUnaligned`
  (`util/luxir_util.h`).

UBSan also weakens GCC's value-range analysis, so the presets turn off
`-Wformat-truncation`, which then reports false positives. They link the
release builds of the dependencies: the debug oneTBB library is built with
`TBB_USE_ASSERT`, which changes inline header code, and UBSan's out-of-line
copies of that code would otherwise mix the two.

```bash
cmake --preset gcc-debug-ubsan
cmake --build --preset gcc-debug-ubsan
UBSAN_OPTIONS=print_stacktrace=1 ctest --test-dir build/gcc-debug-ubsan --output-on-failure
```

`gcc-debug-asan-ubsan` combines both over the ASan dependencies. Every
sanitizer run also replays the fuzz corpora (`FuzzCorpusTest`); see
[Fuzzing](fuzzing.md).

`fips_mode_test` checks FIPS mode against the staged OpenSSL FIPS provider
(`build/<preset>/lib/ossl-modules/fips.so`, built by the
`openssl-fips-provider` port). It is a separate binary because FIPS mode
cannot be turned off in a process:

```bash
./build/gcc-debug/bin/fips_mode_test --gtest_brief=1
```

The binaries for every preset are under `build/<preset>/bin/`.

### Object store tests on WSL2

In mirrored networking mode, WSL2 can leave Linux with only 4096 outgoing
ports, where the usual range has 28232. `sysctl net.ipv4.ip_local_port_range`
shows yours. A closed connection holds its port for a minute, so object store
tests that run in parallel against one local server (`tools/s3-test-server`)
can use up all of them. Tests then fail with "Could not connect to server" or
"Server returned nothing", although the server is fine.

Let Linux reuse a port after about a second:

```bash
echo 'net.ipv4.tcp_tw_reuse = 1' | sudo tee /etc/sysctl.d/90-tw-reuse.conf
sudo sysctl -p /etc/sysctl.d/90-tw-reuse.conf
```

With systemd enabled in WSL2, the setting survives a restart. Do not widen the
port range instead: in mirrored mode, Linux shares its ports with Windows.

## Cache tests and benchmarks

The normal Linux build includes `cache_core_test`. It skips on systems with
pages other than 4 KiB. The test and `cache_core_bench` link the same cache
objects as `luxir_lib`. The standalone CMake build needs a C++26 compiler,
GoogleTest and Threads. Point `CMAKE_PREFIX_PATH` at the installed GoogleTest
prefix, such as the vcpkg triplet directory.

```bash
CXX=g++-16 cmake -S test/cache -B build/cache-debug -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_PREFIX_PATH="$GTEST_PREFIX"
cmake --build build/cache-debug
ctest --test-dir build/cache-debug --output-on-failure
```

For ThreadSanitizer, configure a fresh build directory with
`-DCMAKE_BUILD_TYPE=RelWithDebInfo` and
`-DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer"`.

The Linux x86 benchmark builds on request. Run the measurement driver from
the directory containing the data file, or set `DATA`. Set `BIN` to use an
executable from another build directory.

```bash
CXX=g++-16 cmake -S test/cache -B build/cache-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$GTEST_PREFIX" \
  -DCMAKE_CXX_FLAGS=-march=native
cmake --build build/cache-release --target cache_core_bench
test/cache/standalone/bench.sh gate
```

## Embedded build information

The binary embeds the CMake project version, full Git HEAD commit hash, and CPU
target. `luxir --version`, the startup banner, `GET /`, `_stats`, and the
`luxir_build_info` metric expose the same values. Incremental builds track Git
HEAD and its ref, including linked worktrees, packed refs, and reftable, so
committing or switching branches refreshes the embedded hash. Uncommitted edits
are not represented by the hash.

For a source archive without `.git`, pass `-DLUXIR_SOURCE_COMMIT=<full-hash>` when
configuring. Without it, or when Git cannot read the checkout's repository, CMake
warns and the binary reports `unknown`; release packaging rejects such a binary.
This override is cached; leave it empty for automatic Git detection in a checkout.

Run `tools/test-build-info` to check metadata refresh behavior with real Git
repositories and a small CMake/Ninja build, without building the engine. It uses
CMake's default C++ compiler; set `CXX` to choose another.

## Measure on your workload

There are no published performance numbers yet. Hardware, corpus, query mix,
vector model, and requested exactness all change the result, so evaluate the
release build on representative inputs.

The built-in benchmark mode creates production-scale corpora and can take
substantial setup time and memory:

```bash
ulimit -v 32000000
./build/gcc-release/bin/luxir_test --bench --benchmark_filter='-BM_Vector'
```

The negative filter excludes the slow vector families. For a quick path/code
coverage pass over the small unit-test corpus, use:

```bash
./build/gcc-release/bin/luxir_test --gtest_filter='Benchmarks.all'
```

Debug builds, including ASan, leave the benchmarks out of `luxir_test` to keep
the edit-build-test loop short. Configure with `-DLUXIR_TEST_BENCHMARKS=ON` to
include them.

Test runs default to `--effort=1`. Scalable fuzz loops and benchmark unit
corpora can derive linear work with `LuxirTest::scaleTestWork()` or scale each
side of a multidimensional space with `LuxirTest::scaleTestDimension()`. Raise
the budget for a broader pass, for example:

```bash
./build/gcc-debug-asan/bin/luxir_test --effort=4
```

Effort 4 aims for roughly four times the total scalable work, including when
multiple loop bounds must each grow by a root of the effort. Explicit
`--bench` mode continues to use the production benchmark parameters.

Treat those as harnesses, not published comparative results.

## Time-zone database at runtime

IANA time zones are read at runtime from the system zoneinfo database
(`$TZDIR`, else `/usr/share/zoneinfo`): zone and link names and the version
come from its `tzdata.zi`, and the rules from the compiled TZif files that the
C library also uses. Without it, the service degrades to UTC and fixed-offset
zones only. The loaded version is logged at startup. Requests produce identical
civil-time boundaries on machines with identical zoneinfo trees, whatever the
compiler or C++ runtime.

See [Operating Luxir](../guide/operations.md) for persistence, ports, security,
and resource controls after the binary is built.
