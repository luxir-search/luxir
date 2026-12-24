# Container development build

The development image uses Ubuntu 22.04 (glibc 2.35), GCC 16.2, CMake 4.4.3,
Ninja, ccache, and one pinned vcpkg checkout. It contains normal and
AddressSanitizer dependencies, each with Debug and Release libraries.
Linux x86-64 and native Linux ARM64 are supported. GitHub builds them on
`ubuntu-24.04` and `ubuntu-24.04-arm`, respectively.

The two installs live at `/opt/vcpkg/installed` and `/opt/vcpkg/installed-asan`
in the same checkout. They share source pins and the build's binary cache.
Separate install directories prevent vcpkg's manifest reconciliation from
removing one variant's packages while installing the other.

Editors supporting the Dev Container specification can also open the checkout
using `.devcontainer/devcontainer.json`. Select `container-debug` as the editor's
CMake preset and build once to generate the API headers used by code insight.
Inside the dev container, run CMake and test binaries directly; the
`tools/dev-container` wrapper is for commands launched from the host.

## Build the image

Install Docker with BuildKit and confirm that `docker info` works in your current
login. If you just joined the `docker` group, start a new login session to activate
that membership. When the checkout's dependency recipe has a published image,
`tools/dev-container` pulls it on first use and no image build is needed (see
[Registry images](#registry-images)). Otherwise run from a source checkout:

```bash
git submodule update --init
./deps/fetch_sources.sh
./tools/dev-container build-image
```

The first image build compiles dependencies and takes considerably longer than
an ordinary Luxir build. BuildKit caches downloads, packages, and image layers.
It defaults to 12 dependency build jobs; reduce that on a smaller machine:

```bash
./tools/dev-container build-image --build-arg BUILD_JOBS=2
```

The image build checks C++26, exceptions, chrono timezone data, static OpenMP,
and a symbolized deliberate ASan error on Ubuntu 22.04. It also checks all ten
LAPACK entry points referenced by FAISS, including numerical reconstruction.

Compiler and CMake archives are verified against recorded checksums, and the
Ubuntu base is pinned by image digest. On x86-64 the compiler is a prebuilt Compiler
Explorer archive; ARM64 builds the GCC 16.2.0 release source with a recorded
SHA-512 checksum in its own stage. CMake uses a checksum-verified native archive. Ubuntu packages receive current security updates when that
apt layer is rebuilt; the Dockerfile is not a bit-for-bit reproducibility claim.
The vcpkg source pin is `builtin-baseline` in [the manifest](../../deps/vcpkg.json).
Rebuild the dependency image when adopting the S3 client so both architectures
get the manifest's OpenSSL libcurl build. The base includes TLS trust roots.
The FAISS and OpenBLAS overlays retain the upstream port structure; OpenBLAS also
keeps its upstream patches.
The jemalloc overlay uses the release tarball, embeds allocator defaults, and
enables profiling and debug checks; see [dependency settings](../../deps/README.txt).
The copied port files use [vcpkg's MIT license](../../deps/ports/LICENSE.vcpkg).

## Build and test Luxir

```bash
./tools/dev-container cmake --preset container-debug
./tools/dev-container cmake --build --preset container-debug
./tools/dev-container ctest --test-dir build/container-debug -j 8 --output-on-failure

./tools/dev-container cmake --preset container-release
./tools/dev-container cmake --build --preset container-release
./tools/dev-container ctest --test-dir build/container-release -j 8 --output-on-failure

./tools/dev-container cmake --preset container-asan
./tools/dev-container cmake --build --preset container-asan
./tools/dev-container env ASAN_OPTIONS=detect_leaks=1:allow_addr2line=1 ctest --test-dir build/container-asan -j 8 --output-on-failure

./tools/dev-container cmake --preset container-ubsan
./tools/dev-container cmake --build --preset container-ubsan
./tools/dev-container env UBSAN_OPTIONS=print_stacktrace=1 ctest --test-dir build/container-ubsan --output-on-failure
```

The compile pool defaults to one job per physical core, subject to the
container CPU limit. The compiler launcher accounts for memory separately
and shares reservations with host builds. See
[Parallelism and shared caches](build-setup.md#parallelism-and-shared-caches).
`-DLUXIR_COMPILE_JOBS=N` overrides the job count while preserving the memory
budget.

CMake downloads checksum-verified book and Unicode fixtures into each build's
`test/data/` directory, so they survive between container commands. If a download
is unavailable, configure reports it and the affected tests/benchmarks skip.
The image also includes the word list used by the dictionary benchmarks.

With no arguments, `tools/dev-container` opens a shell. It mounts the checkout
at `/workspace/luxir` (and, for a linked worktree, its repository's Git
directory at the same absolute path), runs as your UID/GID, and puts its home under
`build/container-cache/`. It also mounts the shared Luxir cache
(`LUXIR_CACHE_DIR`, default `~/.cache/luxir`) at `/luxir-cache`, which holds
the container's ccache (shared by all worktrees) and the build slots.
Native build directories and presets remain usable.
The wrapper grants `SYS_PTRACE` for debugging within the container. It honors
Docker's `DOCKER_CONTEXT`, `CONTAINER_ENGINE` (default `docker`), and
`LUXIR_DEV_IMAGE`. Without `LUXIR_DEV_IMAGE`, the image is the one for this
checkout's dependency recipe (see [Registry images](#registry-images));
`tools/dev-container image` prints its name.
With a remote Docker context, the checkout, its Git directory, and the shared
cache must exist at the same absolute paths on the daemon host so the bind
mounts resolve.

## CPU targets and runtime libraries

The image exports `LUXIR_CONTAINER_TRIPLET`, `LUXIR_CONTAINER_ASAN_TRIPLET`,
and `LUXIR_CONTAINER_CPU`. The same `container-debug`, `container-release`,
and `container-asan` presets read them: x86 uses `x64-linux-luxir-v2` and
`x86-64-v2`; ARM64 uses `arm64-linux-luxir-v8` and `armv8-a`. Both use generic
tuning and provide Debug and Release dependencies. The ASan triplets append
`-asan`. The native ARM container path is separate from the
[cross build](arm64-build.md).

On x86, change only the engine target for a separate experiment:

```bash
./tools/dev-container cmake --preset container-release -B build/container-v3 -DLUXIR_CPU_TARGET=x86-64-v3
./tools/dev-container cmake --build build/container-v3
```

Dependencies stay at the image baseline. FAISS and OpenBLAS contain runtime-selected kernels.
The x86-64 OpenBLAS kernels are Nehalem, Sandy Bridge, Haswell, Zen, and the
AVX-512 cores; kernels for CPUs older than x86-64-v2 are left out, and the
Bulldozer family runs the Sandy Bridge kernels.
The OpenBLAS overlay includes C LAPACK with 32-bit LAPACK integers and keeps
BLAS single-threaded, with locking for concurrent callers. Its ASan build
excludes AVX-512 OpenBLAS kernels because GCC cannot instrument their inline
assembly; FAISS retains its own AVX-512 kernels.

Product libraries and GCC runtimes are static; glibc and libm remain dynamic.
Static TBB retains tbbmalloc for TBB's own allocation. Static jemalloc serves
application malloc/free and operator new/delete in debug and release builds.
The jemalloc overlay embeds allocator defaults; the startup banner reports its
version and effective configuration. Sanitizer flags default
`LUXIR_JEMALLOC` to `OFF`; the ASan install omits jemalloc and ASan supplies its
own allocator. No system TBB or Fortran runtime is needed by the resulting
Luxir executable.

Debug and ASan builds contain debug information and frame pointers, including
dependency debug information. Release retains full Luxir debug information so
packaging can later split symbols from the exact optimized executable; its
dependency libraries use vcpkg's normal Release symbol settings.
ASan Release dependency libraries use `-g1` for stack traces and line numbers;
ASan Debug libraries retain full variable information; Luxir itself builds
with `-g1` under `container-asan`. Dependency source trees
are omitted from the image; retrieve the matching sources when
stepping into them in GDB.

`container-release-v3` and `container-release-v4` select the other optimized
CPU tiers on x86 only. See [Building a release](releases.md) for packaging, symbols, and
CPU compatibility validation.

## Share an already-built environment

Others can use the same image without compiling the dependencies:

```bash
docker save "$(./tools/dev-container image)" | gzip > luxir-dev.tar.gz
# On another machine:
gunzip -c luxir-dev.tar.gz | docker load
```

They still initialize the source checkout and run the same wrapper commands.

### Registry images

The Dependency image workflow publishes the full `dev` target as
`ghcr.io/<repository-owner>/luxir-dev:<key>-<arch>`, where the key is
`python3 tools/benchmarks/deps-key.py .` for the checkout. `tools/dev-container`
uses that name by default and pulls the image when it is missing, so a checkout
whose dependency recipe changed gets the matching image rather than a stale one.
`tools/dev-container build-image` builds and tags the same name locally, for a
recipe with no published image. Set `LUXIR_DEV_REGISTRY` (default
`ghcr.io/luxir-search/luxir-dev`) to use a fork's images, or `LUXIR_DEV_IMAGE`
to a pinned registry digest to use one image regardless of the recipe.
The key covers all seven Dockerfile stages and their copied inputs, including
ASan dependencies; only the `BUILD_JOBS` default is normalized. The workflow
skips existing tags independently for `amd64` and `arm64`. Each architecture
publishes `<key>-<arch>-toolchain`, then `<key>-<arch>-normal`, then the final
image with the ASan dependencies, each in its own job built on the stage before
it, so GCC is compiled once and no job exceeds the hosted time limit. A failure
on one architecture does not block the other from publishing. No registry publication is part of the local build.

When updating dependencies, change the manifest baseline, review the overlay
ports against that checkout, and rebuild/test the image. Native builds share
these ports and the manifest, using native CPU triplets and separate install
directories. `deps/make_deps.sh` builds those native variants on the host; the
Dockerfile builds the portable variants for this image.

The nightly also has a native macOS Apple silicon leg; it does not use this
container. See [releases](releases.md#macos-nightly) for its dependency artifact,
macOS 15 baseline and asset validation.
