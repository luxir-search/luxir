# Read path gates

What a change to the read path (sources, the range cache, read scopes, staged
binding) is held to before it lands. This page holds the gates of the ranged
reads plan (luxir #374); the plan itself and its status stay in that issue.

Three workloads set the priorities:

- **W1**: the index fits in RAM. The cache is in headroom mode and should cost
  about what mmap costs.
- **W2**: a one-off query on a massive index over shared storage. Dependent
  round trips and bytes dominate.
- **W3**: the working set is larger than the cache. The cache is in recording
  mode, and a bounded cache has to suffice.

## Gates

In priority order:

1. **Local RAM and mmap do not regress**: within 2 percent on time against
   the parent commit, on the query and retrieval cells and on any cell that
   covers the changed path. A direct image should test one bit and run the
   code it ran before.
2. **W1: a warm cache in headroom stays close to mmap.** On each W1 cell
   (`BM_ExactRequest/*`, `BM_ExactWeight/*`), cached time is within 5
   percent of mmap or within +250 ns of it, whichever is larger. Both modes
   run from the same binary and are measured paired (see below). A fully
   resident run should use the bulk reader the direct path uses.

   Known failures, until term binds are batched per block:
   `BM_ExactRequest/phrase`, `BM_ExactWeight/phrase_pruned` and
   `BM_ExactWeight/combined_score`. Their gap is term binding
   (`TermReadResolver::bindTerm`), not the request floor. On these cells a
   change must not widen the gap: their cached time stays within gate 1's 2
   percent of the parent.
3. **Recording**: the request runs under a cache the whole-part read cannot
   be admitted to, respects `cache.request-pin-bytes` when set (tested with
   `LUXIR_BENCH_TWO_CHUNK_PINS=1`, a limit of two 64 KiB chunks: each
   request completes inside the limit or fails with the limit's error), and
   leaves no charge behind at the end of the batch. Cost against the
   whole-part reader is reported, not a hard gate; the aim is under 2x on a
   bare field load and within about 5 percent on a mixed page.
4. **Cold**: dependent waits counted on a counting source over 1, 2 and 10
   segments do not grow with segments, fields or terms; a warm repeat makes
   no source read. Report source calls and bytes as well as waits, with and
   without per-read latency, because fewer bytes can be the slower plan.
5. **Same answers and same failures**: results equal the direct reader's for
   every shape (dense, sparse, empty run, duplicates, values crossing a block
   and a chunk). A bounded read validates what it uses on every request, so
   corrupt descriptors, offsets and counts are rejected before anything is
   published; a cancelled request publishes nothing partial.
6. **Threads**: anything that touches shared cache state is measured at 1, 8
   and 32 workers, and under the W3 pressure cells below. Contention has cost
   11 to 13 percent at 32 workers where one worker looked fine.
7. The full suite in debug and release, and under ASan before main.

### W3: pressure cells

The cells are `Tuning/BM_StoredPressure/*` and `Tuning/BM_DictionaryPressure/*`
with `LUXIR_BENCH_READ=cache-ram LUXIR_BENCH_HEADROOM=0`, at 1, 8 and 32
workers and each offered rate. They need an explicit `--benchmark_filter` and
at least two CPUs (one runs the reclaimer). A change passes when:

- every cell has no `wrong_results`, `request_errors`,
  `item_checkout_declines` or `reclaimer_errors`, and `loading_bytes_after`
  is 0;
- `item_loan_peak` is at most (workers + 1) x `item_checkouts_per_request`.
  The peak counts from index open, so this applies to runs without a pin
  limit; under the two-chunk limit the cells check out no items per request;
- with `LUXIR_BENCH_TWO_CHUNK_PINS=1`, every failure is a pin limit error
  (`request_errors` equals `request_pin_errors`) and
  `request_pin_peak_bytes` stays within `request_pin_limit_bytes`;
- against the parent commit, `item_checkouts_per_request` does not rise, and
  by the median of three interleaved runs per binary:
  - `requests_per_second` falls by at most 5 percent at 1 and 8 workers and
    by at most 10 percent at 32 workers;
  - `achieved_bytes_per_s` falls by at most 10 percent, except on the
    `two_fields_rotation` cells, where it is reported only;
  - `request_p99_ns` rises by at most 20 percent on the 8-worker
    `StoredPressure/scattered1` and `StoredPressure/two_fields` cells. On
    every other cell p99 is reported; a rise above 2x is a flag that gets
    three more interleaved runs per binary and fails if the median of six
    is still above 2x.

The thresholds sit above the noise of a parent-against-parent pass (table
below). Where the noise is larger than a useful threshold, the counter is
reported instead of gated.

### W2: cold cells

`BM_ColdRequest` and `BM_ColdKnn` run at `LUXIR_BENCH_DELAY_US=25000`, both
unlimited and at `LUXIR_BENCH_DELAY_MB_PER_S=100`, and report wall time
beside rounds (`source_waves`) and bytes. A change that trades rounds for
bytes must not be slower at 100 MB/s.

## How to measure

- Benchmarks choose the read path with
  `LUXIR_BENCH_READ=ram|mmap|cache-ram|cache-fs`; `LUXIR_BENCH_HEADROOM=0`
  forces recording. The cold cells take `LUXIR_BENCH_DELAY_US`,
  `LUXIR_BENCH_DELAY_MB_PER_S` and `LUXIR_BENCH_DELAY_CONCURRENCY` for a slow
  source.
- Use gcc-release builds of the parent and the candidate, copied aside, on a
  quiet machine (1-minute load average under 2 before each block). Run the
  benchmarks from a fixed index: `--store.backend fs --store.data-dir DIR`,
  with each binary's directory a copy of one build of it. Rebuilding the
  index per process moves instruction counts by 2 to 4 percent.
- **Paired runs (gates 1 and 2).** Two processes run at once, each pinned
  with `taskset` to its own physical core, and swap cores each round, for 12
  rounds. Each process runs `--benchmark_repetitions=5
  --benchmark_min_time=0.3s` and each cell takes the process's minimum. The
  cell's value is the median over rounds, and the paired difference is the
  median of the per-round differences. For gate 1 the pair is parent and
  candidate in one mode; for gate 2 it is mmap and `cache-fs` from one
  binary. A cell is flagged when both its median and its minimum move by
  more than the gate. Unpaired runs on a loaded machine moved 10 to 20
  percent and are not used.
- **Interleaved runs (W3).** The pressure cells use many cores, so they run
  one process at a time on a fixed core set, alternating parent and
  candidate (A B, B A, A B), three runs each.
- Instructions per request are the first diagnostic. `BM_FieldLoad` and
  `BM_NumericShapeLoad` report them; on a fixed index
  (`--benchmark_min_time=20000x`) two processes agree within 0.3 to 0.5
  percent. A timing flag near 2 percent with flat instructions gets an
  interleaved control before it is called placement.
- Stock cells: `BM_FieldLoad/`, `BM_IdPage/`, `BM_ScatteredIds`,
  `BM_StoredPage/`, `BM_OrdinalPoints/`, `BM_NumericShapeLoad/`,
  `BM_ExactRequest/`, `BM_ExactWeight/`, `BM_ColdRequest`.
  `BM_FieldLoad/none` loads the default field set, so it is the cell that
  sees every field type. If the stock cells do not reach the changed path,
  add one that honors all four read modes.
- For W2, `ObjectStoreCounts.FilesystemIndex` runs JSON requests against an
  index through a store with a fixed delay per request, and reports requests,
  bytes and round trips by part kind. Still missing: the same against a real
  bucket.

## Baseline (2026-12-21)

Measured on main at 9dac44a3a, gcc-release, on an i7-14700KF (8 P-cores, 12
E-cores) with the powersave governor. Each block started after the 1-minute
load average had stayed under 2 for five minutes.

### W1: mmap against a warm cache

Paired, one binary, P-cores 4 and 6, load 0.9 at the start and 2.5 at the end
(the two benchmark processes themselves account for about 2). The A/A columns
are the same binary in the same mode against itself (paired medians); they
are the noise floor for gates 1 and 2.

| cell | mmap ns | cached ns | paired ns | paired % | A/A mmap | A/A cached | gate 2 |
|---|---|---|---|---|---|---|---|
| `BM_ExactRequest/phrase` | 4147 | 4662 | +522 | +12.6 | -0.2% | -0.6% | known failure |
| `BM_ExactRequest/phrase_and_10` | 65088 | 66532 | +1515 | +2.3 | +0.2% | -0.1% | pass |
| `BM_ExactRequest/term` | 28589 | 28626 | +22 | +0.1 | -0.0% | +0.1% | pass |
| `BM_ExactRequest/term_id` | 29070 | 29297 | +182 | +0.6 | -0.1% | +0.1% | pass |
| `BM_ExactRequest/two_top_docs` | 31399 | 31950 | +499 | +1.6 | -0.0% | -0.1% | pass |
| `BM_ExactWeight/combined_filter` | 2531 | 2469 | -65 | -2.6 | +0.1% | -0.0% | pass |
| `BM_ExactWeight/combined_score` | 2746 | 3017 | +274 | +10.0 | -0.5% | -0.2% | known failure |
| `BM_ExactWeight/phrase_pruned` | 3093 | 3466 | +380 | +12.3 | -0.4% | -0.1% | known failure |
| `BM_ExactWeight/phrase_score` | 2339 | 2457 | +126 | +5.4 | -0.4% | -0.4% | pass |
| `BM_ExactWeight/term_filter` | 970 | 931 | -38 | -4.0 | -0.2% | +0.2% | pass |
| `BM_ExactWeight/term_pruned` | 2050 | 2264 | +214 | +10.4 | -0.6% | -0.0% | pass |
| `BM_ExactWeight/term_score` | 1110 | 1105 | -3 | -0.2 | +0.0% | +0.0% | pass |

The request floor itself is near zero: single-term cells without binding
work (`term_score`, `term_filter`, `combined_filter`) are at or below mmap.
In the A/A runs no cell's paired median moved more than 0.6 percent; on the
cells under 5 us none moved more than 28 ns, so the 250 ns allowance is well
above the noise.

### W3: parent against parent

Three interleaved runs per copy of one binary, cores 0-15 (the 16 P-core
threads, so 32 workers are oversubscribed), load 0.4 at the start and 21.6
at the end (the 32-worker cells themselves). No cell had a correctness
violation, and the loan peak bound held in every run. The two-chunk pin run
passed gate 3 in every cell: stored-page requests fail with the pin limit
error, and dictionary covers complete inside the limit.

Difference of the two medians of three, as a fraction of the first:

| counter | 1 and 8 workers, max | 32 workers, max | largest cell |
|---|---|---|---|
| `requests_per_second` | 3.6% | 7.2% | `StoredPressure/two_fields/32/2048` |
| `achieved_bytes_per_s` (without rotation) | 2.1% | 5.4% | `StoredPressure/two_fields/32/2048` |
| `achieved_bytes_per_s` (rotation cells) | 10.5% | 3.1% | `StoredPressure/two_fields_rotation/8/2048` |
| `request_p99_ns`, 8-worker stored cells | 6.9% | | `StoredPressure/two_fields/8/3072` |
| `request_p99_ns`, other cells | 81% | 80% | `DictionaryPressure/cover10/1/2048` |

The rotation cells reclaim 0.14 to 0.66 GB/s against 2 GiB/s offered, so
their achieved rate is not a pressure measure.
