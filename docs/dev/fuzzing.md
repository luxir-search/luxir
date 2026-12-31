# Fuzzing

Fuzz targets feed arbitrary bytes to the code that parses untrusted input and
must never crash, hang, leak, or hit undefined behavior on it. A target rejects
bad input by throwing; that is not a finding.

## Targets

Each target lives in `fuzz/targets/` and registers itself with
`LUXIR_FUZZ_TARGET(name)`:

| Target | Input | Code under test |
|---|---|---|
| `simple_query` | what is typed into a `simple_query` or an `instant_query` | reading it, building its query, and the search over a few documents |
| `expr` | an expr query string | `parseExpr` |
| `regex` | first byte: case-insensitive flag; rest: pattern | `automaton::compileRegex` |
| `date` | a date, date-math, or numeric date string | `parseDateRange`, `parseDateToEpochMillis` |
| `json_search_request` | a JSON search request body | `parseQueryRequest` |
| `ndjson` | an NDJSON update stream, fed in uneven pieces | `NdjsonFramer` |
| `commit_snapshot` | commit snapshot bytes, as a replication source sends them | `CommitSnapshot::fromBytes` |
| `segment_directory` | a segment file | `SegmentCatalog::readDirectory` |

`fuzz/corpus/<target>/` holds each target's seeds. Every target needs a
corpus directory and every corpus directory needs a target.

## Corpus replay in every build

`luxir_test` links the targets and `FuzzCorpusTest` runs every corpus file
through its target. It runs in every preset, so the sanitizer builds
(`gcc-debug-asan`, `gcc-debug-ubsan`, `gcc-debug-asan-ubsan`, and the nightly
`container-asan` and `container-ubsan`) check the whole corpus without a
fuzzing engine.

```bash
./build/gcc-debug-ubsan/bin/luxir_test --gtest_filter='FuzzCorpusTest.*' --gtest_brief=1
```

## libFuzzer

libFuzzer needs clang. The `clang-fuzz` preset builds `bin/fuzz_<target>` with
libFuzzer, ASan and UBSan, against dependencies that clang built with ASan:

```bash
sudo apt-get install clang-18 libclang-rt-18-dev
LUXIR_DEPS_VARIANTS=clang-asan ./deps/make_deps.sh
cmake --preset clang-fuzz
cmake --build --preset clang-fuzz
mkdir -p /tmp/fuzz-expr
./build/clang-fuzz/bin/fuzz_expr /tmp/fuzz-expr fuzz/corpus/expr -max_total_time=600
```

This build does not work yet. clang-18 cannot compile C++26 against GCC 16's
libstdc++ (`<optional>` needs `reference_constructs_from_temporary_v`), and no
clang through 22 provides the `std::float16_t` that `util/Binary16.h` and
`codec/VectorCodec.h` use. Until the tree builds with a clang, the corpus
replay above is the only fuzz coverage.

The first directory collects new inputs; later ones are read-only seeds. A
crash writes `crash-<sha1>` to the working directory. Reproduce it by passing
the file alone, and once it is fixed, add a minimized copy
(`-minimize_crash=1 -runs=10000`) to `fuzz/corpus/<target>/` so the replay
keeps checking it.

## Nightly

The `fuzz` job of the `Nightly binaries` workflow runs `tools/nightly-fuzz`.
It is off unless the repository variable `NIGHTLY_FUZZ` is `true`: turn it on
once the `clang-fuzz` preset builds (see above). The script checks that first,
so it fails within minutes instead of after the dependency build.
It builds clang-18 and the clang-asan dependencies into a local image on top
of the amd64 dependency image, builds every `fuzz_<target>` with the
`clang-fuzz` preset, and runs each target for `FUZZ_SECONDS` (600), one per
CPU. Each target starts from `fuzz/corpus/<target>/` plus the previous night's
corpus, and its corpus is minimized (`-merge=1`) before upload, so coverage
carries over from night to night. Two artifacts result:

- `fuzz-corpus`: the minimized corpus per target (30 days), the next night's seeds.
- `fuzz-results`: `crashes/<target>/` (crash, leak, timeout and oom inputs),
  the fuzzer, image, configure and build logs, and the `fuzz.md` summary that
  also goes to the job summary (14 days).

Any finding fails the job. Publishing the nightly binaries does not wait for
it. To reproduce a finding, download `fuzz-results` and pass the input alone
to the target, as above. The same script runs locally on x86-64 Linux with
Docker and `LUXIR_DEV_IMAGE` set to the amd64 dependency image:

```bash
tools/nightly-fuzz 60
```

## Adding a target

1. Add a `LUXIR_FUZZ_TARGET(name)` function to a file in `fuzz/targets/`.
   Keep it deterministic and quick (well under a millisecond on small input)
   and give it fixed options: a target explores input, not configuration.
2. Add `fuzz/corpus/name/` with a few valid and a few malformed inputs.
3. Run `FuzzCorpusTest` and, with clang, the new `fuzz_name` for a few minutes.
