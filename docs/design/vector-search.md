# Vector Search Internals

Design of the vector indexing and search path: how per-segment FAISS aux
indexes are recorded, built, and queried. The user-visible contract (query
knobs, scoring, recall) is in
[guide/vector-search.md](../guide/vector-search.md).

The stored vector column is the source of truth; ANN indexes are derived,
per-segment aux overlays behind an engine seam. Exact flat KNN, cosine
raw-column normalization, candidate rescoring, and creation of missing
overlays all read or regenerate from the column.

`truncate_dims` (Matryoshka prefix truncation) is applied before the column:
the index handler validates the input length (`dims`, or `truncate_dims` for
an already truncated vector), cuts the vector to its prefix, then runs cosine
normalization, and the query parser cuts the query vector the same way.
`VectorFieldType::storedDims()` is the stored dimension and `inputDims()` the
declared input one, so the column, overlays, exact scan and rescoring see
only the truncated vector and need no special casing; schema `ann` settings
such as `pq.m` are validated against `storedDims()`. Truncation requires
`dims`, since stored lengths can no longer tell models apart. Cosine
renormalizes the prefix, so truncating here or at the provider scores the
same. Hamming keeps the signs of the prefix and requires a multiple of eight
stored dimensions.

## Column Encoding

A vector field's column stores one fixed-size value per vector in the field's
`encoding`: `f32` (4 bytes per dimension), `f16` or `bf16` (2), `sq8`
(8 + dims bytes per vector), or `bit` (one bit per dimension). The encoding
is recorded on each segment's column descriptor in the field catalog (an f32
column records nothing) rather than read from the schema, so a schema change
never reinterprets an existing segment, and the column stays a plain
fixed-size binary column (`dims` is derived from the value size and the
encoding).

`bf16` keeps the high 16 bits of each float32, rounded to nearest even with
integer operations on the float bits, so the stored bytes do not depend on the
compiler or CPU. It keeps the float32 exponent, and accepted elements are at
most 2^40 in magnitude, so rounding never overflows and `bf16` needs no range
check. `f16` keeps three more bits of precision but rejects elements above
65504.

`sq8` follows the per-vector scaling of LVQ (Aguerrebere et al., "Similarity
search in the blink of an eye with compressed indices", VLDB 2023,
arXiv:2304.04759): each value is `offset, scale, codes[dims]` with
`x[i] ~= offset + scale * code[i]`, where offset is the vector's minimum and
scale is its range over 255. LVQ also centers the data on a dataset mean
before quantizing; Luxir does not, because any shared statistic would tie a
stored value to the segment it was written in. With purely per-vector
parameters:

- Each value is self-describing, so a merge copies values that are already in
  its output encoding verbatim.
- No per-segment or per-dimension statistics exist, so nothing has to be
  recomputed or reconciled when immutable segments merge, and a vector's
  bytes do not change when its neighbors are deleted.
- Quantization error is bounded by each vector's own range: half a step,
  `(max - min) / 510`, per element.

A merge writes the schema's current encoding, so a field converges to its
declared encoding as its segments merge; when the inputs cannot convert to it
(the `bit` boundary, below) or the schema no longer has a vector type under
the field's name, it keeps the first input's encoding. Inputs already in the
output encoding are byte copies. Every other input is decoded and re-encoded,
whether the inputs differ from each other or
all share an out-of-date encoding. Re-encoding to a narrower encoding is
lossy. `f16` clamps elements to its range and logs one warning per merged
field with the clamped-element count; `bf16` and `sq8` never clamp.
`VectorTranscoder` owns this policy: `SegmentMerger` asks it for the output
encoding and passes each value through it, as `VectorHandler` describes the
column to `StrColHandler` at flush. Only segments that merge are re-encoded;
a forced merge rewrites the segments it merges.

Each segment also records on the column descriptor whether its rows were unit
vectors when written: by a cosine field that normalizes on write or declares
`normalized: true`. Scoring and merges take that from the segment
(`VectorReader::writtenUnit`), never from the schema, which only says what new
segments get, so a `metric` or `normalize_on_write` change never reinterprets
the rows of existing segments.

Rounding changes a vector's length, so a vector written as a unit vector is
not always stored as one (`VectorReader::unitLength`). `f32` keeps the length
to float32 rounding, and so does `sq8`: the writer divides the row's offset and
scale by the norm of the vector its codes decode to, which keeps the codes and
the direction (`vcodec::encodeUnit`). `f16` and `bf16` have no scale to
correct. Treating their rows as unit length would cost recall, because the
length error is the same for every query, where the rest of the rounding error
mostly cancels for a near neighbor. Moving some elements to their
second-nearest value to reach length 1 fails on vectors with one dominant
element, as `text-embedding-ada-002` produces: the other elements are too small
to make up for its rounding error.

A merge keeps each vector's length. Rows written raw are not normalized when
the field has since started to normalize, because that would lose their length
for good, at a time the user does not choose, and a later change back to `ip`
or `l2` could not recover it. A row that was a unit vector when written is
normalized again when it is re-encoded. The output is recorded as unit vectors
only if every input was, so merging raw rows with unit rows gives a column
that cosine divides. That record is per column, so which segments merged first
can decide whether an `f16` or `bf16` row gets length 1 back when it is later
promoted to `f32`; the difference is within the encoding's rounding.

`bit` packs each dimension's sign (set when the element is > 0), dimension 0
in the high bit of the first byte, for binary embeddings and fingerprints.
`hamming` requires `bit`, which also supports `none` for storage only. The
stored dimension (`truncate_dims` when set) must be a multiple of eight,
checked by the schema or at ingest for inferred dims. Merges never convert
between bit and float encodings (`vcodec::convertible`).

`IndexWriter::updateSchema` scans published vector columns if a vector
definition is added, removed, or changes sides. It compares how the column's
name resolves in the two schemas and rejects a new mismatch with the stored
encoding. This includes removing a declaration that exposes an incompatible
template. An empty field can change encoding. Buffered writes pinned to an
earlier schema can still publish old-side segments.

Merge admission groups segments with compatible live layouts across fields.
Merges keep bit and float encodings separate, and keep different stored
dimensions separate within each encoding side. Background merges try starting
points in proposal order. A force merge fails before starting any merge when
live vectors for a field have conflicting stored dimensions within one side.
With both bit and float encodings present, force merge is best effort and can
leave more segments than requested. It takes the largest compatible group
selection finds, with ties favoring the current schema and then proposal order.
kNN fails if an eligible vector uses an encoding incompatible with the current
metric. Once the old documents are deleted, queries can score the new vectors
even before a merge.

Ingest validates the vector it will store. A cosine field that keeps raw
vectors (`normalize_on_write: false`) checks the norm of the encoded vector
after decoding, so a vector whose elements underflow in `f16` is skipped like
a zero vector instead of being stored without a direction.

Exact scoring means exact over the stored values. `VectorScorer` is the single
place a float query is scored against a stored row, used by the flat column
engine and the terminal candidate rescore. `f16` and `bf16` rows are scored in
place by FAISS's `ScalarQuantizer` distance computers (`QT_fp16` and
`QT_bf16` read the layouts written here and need no training). On CPUs with
AVX512_BF16 and AVX512_FP16 (Sapphire Rapids and later) FAISS would score
`bf16` in bf16 arithmetic, which rounds the query too and expands the squared
distance into terms that cancel for near neighbors, so the scorer asks for
FAISS's AVX-512 computers there (`VectorScorer::makeComputer`). Cosine takes
the dot from an inner-product computer and `|x|^2` from an L2 computer against
an all-zero query, a second pass over the row. `sq8` rows are scored in
registers (`query/Sq8Kernel.h`): each code is widened and decoded as
`offset + scale * code` with one FMA and fed straight into the squared
distance or dot product, and cosine over rows that are not unit length sums
`|x|^2` in the same pass. This scores the decoded vector rather than the codes
against per-vector offset and scale terms
(`scale * dot(q, codes) + offset * sum(q)`), which cancel catastrophically for
a query with a large dynamic range. GCC x86-64 builds include 8-lane and
16-lane kernels. Both require AVX2 and FMA, and the 16-lane kernel also
requires AVX-512F, AVX-512BW and AVX-512VL. Both score the remainder in one
masked vector step. The process selects the fastest supported kernel. With no
supported kernel, including on AArch64, scoring decodes the row into a
per-task buffer and calls the FAISS float32 kernels. Scores may round
differently across kernel levels. Within a process, the flat scan and rescore
score a row identically.

Cosine divides the dot by the stored vector's norm unless the segment's rows
are unit length (`f32` and `sq8` only), where the dot alone is the same
number. The overlay builder makes the same choice from the same record: it
normalizes the rows it feeds to FAISS exactly when the scorer divides, so an
overlay's bounds and the rescore always describe the same vectors.

`hamming` scores a `bit` row as `1 - popcount(q ^ x) / dims`. The scorer
packs the query once and selects an exact integer kernel for the CPU and row
size (`query/HammingKernel.h`). Short rows use 64-bit word popcount. GCC
x86-64 builds can select an AVX2 nibble shuffle table (Mula et al.) or
AVX-512 VPOPCNTDQ with masked tail loads at run time. AArch64 builds with
NEON can count bytes in 16-byte chunks. Commits and merges build no ANN
overlay for a `hamming` field (`VectorFieldType::annIndexable`). The column
is a thirty-second of `f32` and is always scanned exactly.

## Overlay Lifecycle

Vector aux indexes are recorded as segment overlays in the commit
manifest. Each segment's `SegmentInfo` can carry `AuxIndexInfo` entries
whose vector kind is `vector_faiss` and whose opaque metadata is
`VectorAuxMeta`.

A vector aux build is introduced during commit when `build_aux_indexes`
selects a vector field or `"*"`. Plain commits without vector selectors never
build vector overlays. After a segment has a vector overlay, that overlay
follows the segment by liveness: later commits carry it forward without
checking the shard core generation. Delete-only commits keep existing
overlays; deleted-document vectors remain in FAISS and are filtered at query
time.

Explicit vector selectors also activate those concrete overlay names in the
writer. That activation is process-local unless it produced a durable overlay
entry. A commit whose vector build fails deletes its staged files, attaches
nothing to its captured segments, and activates nothing itself. Attachment and
activation on success precede data sync and manifest publication; the failure
rule applies to the build. A selecting commit records its selectors when it
captures its segments (see [Merging](#merging)). Startup seeds active names
only from overlays already present in the commit manifest, so Luxir never
treats intent-only state as a boot-time "must build" queue.

Explicit commit-time vector builds stage overlay files and entries across the
whole selected commit. If any requested vector build fails, staged overlay
files are deleted and no partial vector overlay entries are retained for a
later plain commit to publish.

Rebuilding does not require document reindexing at the storage level, but the
current public API cannot remove an existing per-segment overlay. The writer
has an internal drop/rebuild seam; exposing a safe collection-level rebuild is
future work.

## Codecs

Every overlay is an IVF index: k-means centroids route a query to inverted
lists, and the lists hold one compact code per vector. The field's schema
`ann` settings pick the code (RaBitQ by default, or explicit PQ; see
[guide/vector-search.md](../guide/vector-search.md#index-settings)); the
builder reads them when it builds an overlay and records the codec and its
build parameters in the overlay's `VectorAuxMeta`, so the reader and query
path never consult the schema to interpret an overlay. A codec change applies
to overlays built afterwards. Segments with different codecs for one field are
supported, not merely tolerated: each segment engine is constructed from its
own overlay's metadata, both codecs share the IVF list machinery, and the
cross-segment list ranking compares centroid distances that are in the same
metric space for both (see rotation below). RaBitQ query quantization
(`query_bits`) is not an index property; it is read from the current schema at
search time.

**IVF+RaBitQ** (default, `ENGINE_IVFRABITQ`) uses FAISS `IndexIVFRaBitQ`.
RaBitQ (Gao and Long, SIGMOD 2024) stores, per vector, the sign bits of its
residual from the list centroid plus two float factors, and estimates
distances with probabilistic error bounds under its random-rotation model;
extended RaBitQ adds
magnitude bits per dimension. There is no codebook to train: building trains
only the IVF centroids, unlike PQ, which retrains per-subspace k-means
codebooks on every segment build and merge.

The error bound and unbiasedness assume the codes are taken in a randomly
rotated space. FAISS does not rotate internally: `RaBitQuantizer.h` states "It
is assumed that the Random Matrix Rotation is performed externally". Luxir
rotates with a seeded FHT-Kac transform (the rotator of the RaBitQ authors'
library) in `util/VectorRotation.h`, shared by the builder and the
reader/query code. It uses exactly d coordinates, with no padding. Four
rounds each apply random signs, then a normalized Walsh-Hadamard transform
on the largest power-of-two block fitting in d, alternating head and tail.
For non-power-of-two d, each round then pairs the first floor(d/2)
coordinates with the last floor(d/2) coordinates in orthogonal
sum/difference Kac steps. For odd d, the middle coordinate is covered by both
Hadamard blocks. Power-of-two d skips Kac.

The signs use SplitMix64 from the recorded seed, consuming each word low bit
first continuously across rounds; a set bit negates the coordinate. The
rotation kind fixes this algorithm and bit ordering. Every step is orthogonal,
so norms, inner products, cosine and centroid distances remain comparable
with unrotated PQ segments. Application costs O(d log d), with O(d) cached
signs, replacing the dense d x d matrix and its quadratic work. FAISS's
HadamardRotation pads to the next power of two, adding 33% code bytes at
768, 1536 and 3072 dimensions; avoiding that padding preserves code density.

Training samples and added vectors use the same transform. Headers are bare
`IndexIVFRaBitQ`; metadata stores rotation kind and seed, with no matrix.
Readers intern by (kind, dims, seed), and queries rotate once per distinct
transform. A fixed seed shares the transform across overlays of one dimension.
Confidence intervals remain empirical, rather than a deterministic guarantee.
On five 1M corpora (128 to 1536 dims, L2, IP and cosine) it matched the dense
rotation's recall and latency at 1 and 2 bits, within the run-to-run
variation of the k-means partition, and cut 1-bit build CPU by up to 23% (NQ
1536: vector build 12.0 to 8.2 s).

Each IVF engine slot binds an immutable prepared query: the canonical query
for PQ, or the cached rotated query for RaBitQ, plus the current schema's
query quantization bits. Coarse assignment and both document and group scans
use that same index-space query. Each scan call owns its selector and distance
computer, with query quantization taken from the prepared query, so filtering,
deeper rounds, and parallel list chunks share the same preparation policy
without sharing mutable distance-computer state. Document and group scans share one traversal
and result handler. PQ retains FAISS's optimized code kernel; RaBitQ evaluates
its 1-bit estimate and gates extra-bit work in Luxir. Exact column scans and
terminal rescoring retain the canonical query.

With a quantized query, `RaBitQScorer` computes the 1-bit estimate of every
RaBitQ code: the whole score of a 1-bit code, and the gate of an extended one.
An extended row starts with the same sign bits and factors as a 1-bit row, so
the scorer reads it in place at the row's stride. It owns its arithmetic: residuals are quantized by rounding half up and
clamping, and estimates agree with FAISS within query-quantization error;
last-bit float differences across builds and architectures are accepted.
Tests check exact quantized values, bit planes and integer counts against a
scalar reference, and factors and estimates against FAISS within a derived
one-step tolerance. The scorer removes per-list allocation and bit-at-a-time
packing, and the per-code virtual call. FAISS's computer remains for the full
score of an extended code that passes the gate, and for query bits 0. An
extended list builds it at its first gate survivor, so a list where every row
is rejected pays only the scorer's setup.

GCC x86-64 builds select a RaBitQ kernel once per process. The baseline uses
64-bit popcount words, and the AVX2 + POPCNT level uses 32-byte chunks and
word tails. The AVX-512 level uses AVX-512F, BW and VPOPCNTDQ for 64-byte
chunks with a masked final load, and AVX2 for min/max and part of its
reduction. AArch64 NEON builds use 16-byte chunks and word tails.
A scorer takes the widest level its CPU supports, except that codes of at most
128 dimensions use the popcount words, which beat one masked chunk there. Each
scorer packs its query planes for the chosen kernel and dispatches once per
block of rows.

1-bit overlays built where the block kernel runs (or with
`--indexing.rabitq-blocks=always`) also store their lists in 32-row blocks
(`VectorAuxMeta::LIST_ROWS_AND_BLOCKS`, `RaBitQBlockLayout`): per code byte,
32 bytes holding the two 4-dimension nibbles of every row, then the rows'
`or_minus_c`, `dp_multiplier` and a uint16 code popcount. With query bits 1-4
the scorer builds a 16-entry table of quantized-query subset sums per
4-dimension group for each list and scores a block with byte shuffles
(`pshufb`). The block kernel is compiled for AVX2 like the other vector levels,
and `RaBitQScorer::blockKernel`, which both the planner and the scan read,
selects it where AVX2 is the CPU's widest level. CPUs with the AVX-512 level
(where it has not been measured against the row kernel), older x86-64 CPUs and
AArch64 leave 1-bit lists on the row kernel; a scalar reference of the block
kernel serves tests. A table entry is at most 4 * 15, so
four add up in a byte before widening to 16-bit row sums. This is the row
kernel's integer dot, not FAISS FastScan's quantized tables, and the float
combine runs in the same order, so both kernels give bit-identical estimates.
The scorer's file is built with `-ffp-contract=off` and spells out its fused
operations, so neither kernel depends on the compiler's contraction choices.
In a standalone test the block kernel scored 2-4.7x faster than the row kernel
streaming codes from DRAM (128-1536 dimensions). The row codes stay beside the
blocks: query bits 5-8 and filtered blocks with fewer than
`RaBitQScorer::blockMinRows` selected rows use the row kernel, which reads only
the selected rows, and query bits 0 use FAISS's computer. The threshold is
where a whole block costs no more than its selected rows on the row kernel,
measured with `Tuning/BM_RaBitQBlockDensity` over codes far beyond the
last-level cache: 16 rows up to 192 dimensions, 12 up to 1024 and 10 above
(codes in cache cross over at about 8). A filtered list builds the block
kernel's tables, and the row kernel's bit planes, only when a selected row
first needs them, and the scan notes where each block's selected rows start
while it selects them, so finding dense blocks costs no pass over the rows;
without dense blocks a filtered list costs what it did on row lists.
Blocks add the sign bytes again (dims / 8 per vector) plus 10 bytes of factors
and popcount, about doubling the 1-bit list bytes. Dropping the row codes
would put every sparse block on the block kernel, which costs 2-3.7x a single
row from DRAM (4-7x in cache) at 128-1536 dimensions, and would leave query
bits 0 and 5-8 without a kernel, so both stay.

RaBitQ's estimated squared L2 distance can be negative. Since 1.15, FAISS
clamps its 1-bit L2 estimates at zero; the port patch
`deps/ports/faiss/rabitq-negative-l2.diff` removes that clamp so negative
estimates keep their order. Internal ordering
scores use `1 / (1 + d)` for `d >= 0` and `1 - d` for `d < 0`, preserving
ordering across segments and bounded cuts instead of tying negative estimates
at 1. The common bounded handler inverts this map outward when setting its
competitive distance threshold, admitting equal scores for identity ties.
These approximate scores may exceed the public L2 range
`[0, 1]`; terminal rescoring from column vectors restores exact scores before
the final cut, similarity filtering, and returning results. Exact column
witnesses bypass the bounded approximate heap, so an inflated estimate cannot
evict an exact candidate. Public L2 scoring remains `1 / (1 + squared_distance)`.

FAISS also ships `IndexIVFRaBitQFastScan`, which block-packs codes 32 vectors
at a time like the block layout above, but quantizes its lookup tables, so its
estimates differ from the row kernel's; Luxir's block kernel keeps exact tables
instead.

**IVF+PQ** (explicit, `ENGINE_IVFPQ`) uses FAISS `IndexIVFPQ` with `pq.m`
sub-quantizers of `pq.bits` bits each, unrotated. PQ's automatic `m` is the
largest divisor of dims under `max(32, dims / 8)` that leaves at least four
dimensions per sub-quantizer, for every metric. If none does, use the largest
divisor under the same cap. Explicit `m` is unchanged. Automatic `m` depends
only on stored dims, including inferred dims, so it is stable across merges
of the same dimension. It selects 48 / 96 / 120 / 192 / 384 at
384 / 768 / 960 / 1536 / 3072 dims.

The reader skips FAISS precomputation during deserialization. For L2 with
`by_residual`, it explicitly enables the `nlist * m * 2^bits`-float table
only when its bytes are at most `ntotal * dims * 4`, the raw vector bytes.
Otherwise it disables the table and FAISS computes tables per list. This
bypasses FAISS's global 2 GB cap. With default sqrt(N) lists and m near d/8,
the table is about 32/sqrt(N) of raw bytes; the bound primarily constrains
explicit large nlist. IP/cosine has no resident L2 table.
`IndexReaderAuxTest.cosineSkipsL2PrecomputedTable` pins both metric behavior
and the size boundary.

The basis is the Cohere-768 cosine [measurement below](#codec-measurements):
`m=96` improves recall over `m=32`, with code bytes and per-code scan work
growing linearly with `m` (32 -> 96 bytes at 8 bits). The leading k-means
work per training vector per iteration, and encode work per vector, remain
`256 * dims` at 8 bits: splitting the dimensions into more sub-quantizers
does not multiply that arithmetic. This does not establish unchanged
wall-clock build time; the build measurement below used `m=32`.

### Default codec

RaBitQ is the default, chosen on one-segment indexes at default probes plus
16 to 256 lists, single client: SIFT-128 L2, MIRACL-768 cosine, GIST-960 L2,
Cohere-1024 IP, NQ-1536 cosine, Jina v5-small MS MARCO embeddings truncated
to 256 / 384 / 512 / 1024 dims (cosine), all at 1M vectors, and OpenAI
text-embedding-3-large 3072 IP at 500k.

From 384 dims up, 1-bit RaBitQ ran at about 0.5-0.8x PQ latency at equal or
higher recall and built with equal or less CPU (0.39x at 3072 dims). Its
intervals size the candidate pool per query, while PQ's bounded count,
fitted on one 1024-d IP corpus, left recall behind elsewhere: at 256 lists
PQ reached .872 recall@10 on MIRACL (.975 with 1000 candidates), .710 on
GIST at m=32 (.954), .949 on Jina-384 and .960 on OpenAI-3072, against
.981-.997 for 1-bit RaBitQ. At 128 dims 1-bit RaBitQ took 1.16x / 1.30x PQ
latency at k=10 / k=100, and 2-bit 1.03x / 1.02x at 0.55x PQ's build CPU.

Automatic bits (`0`) resolve to 2 below 384 stored dims and 1 at or above.
On the same model truncated to 256 / 384 / 512 / 1024 dims, 2 bits cut k=100
latency by 23% / 13% / 9% / 1% (21% on SIFT-128) but k=10 latency only
below 384, while costing 1.5-1.8x the build CPU. 4 bits never beat 2.

GIST L2 with PQ m=32 topped out at .71 recall@10 at 256 of 1000 lists;
m=120, now the automatic choice, reaches .94-.98.

### Codec measurements

These measurements predate the dimensions-scaled default probe policy and
the dimensions-scaled automatic PQ `m` for IP/cosine.
Here, "default" means `sqrt(nlist)` lists at every dimensionality, without
the multiplier now applied above 128 dimensions. The default-recall and
latency numbers below describe that earlier policy.

`Tuning/BM_VectorAnnDataset` (test/bench/VectorKnnBM.cpp) indexes a real
corpus through the normal request path into 4 segments, builds every overlay
with the production policy, and measures recall@10 of 200 held-out queries
against the exact path plus serial single-query latency (gcc-release,
i7-14700KF, shared with other builds). Two corpora:

- 485,659 Cohere `multilingual-22-12` embeddings of Simple English Wikipedia
  (768 dims, cosine).
- SIFT1M (1,000,000 x 128, L2).

In this historical 768-dimension campaign, the tested 1-bit pools reached the
same recall as the higher-bit codecs: 1, 2,
and 4 bits all give 0.893 / 0.911 / 0.960 / 0.986 at nprobe default / 32 / 64
/ 128, at the tested rescore pools. PQ at its then-automatic `m=32` (32 code bytes) never
passed 0.88, even with 500 rescored candidates; PQ with `m=96` (96 bytes,
close to RaBitQ's 104) reached 0.886 / 0.902 / 0.950 / 0.970. The then-current bounded scans measured 1.2 ms for RaBitQ versus 0.66 ms for
PQ `m=96` at default nprobe. Those measurements predate shared floors,
interval selection and amplitude storage; they do not establish a universal
codec ranking or that 1-bit recall is generally list-limited. At 128 dims (SIFT) the
defaults are close in recall (0.953 vs 0.960 at the default nprobe; 0.989 vs
0.999 at nprobe 128, where 2-bit RaBitQ or 500 candidates reach 0.9985 and
0.9965) and PQ is again faster. Overlay builds, including training and
coarse assignment, took 10.2 s (RaBitQ, 140 B/vector) vs 16.7 s (PQ m=32,
55 B/vector) at 768 dims and 10.4 s vs 12.9 s at 128 dims. Bytes per vector
include the 8-byte id and per-overlay headers (centroids, and for RaBitQ the
stored d x d rotation), as the overlay was laid out at the time; the
[guide](../guide/vector-search.md#index-settings) gives the current per-vector
layout.

The Cohere-768 cosine comparison motivating PQ's automatic `m=96` is:

| PQ m | Code bytes/vector (8 bits) | Recall@10, earlier default probes | Serial latency, earlier default probes | Recall@10, nprobe 64 |
|---|---|---|---|---|
| 32 | 32 | 0.761 | 0.46 ms | 0.784 |
| 96 | 96 | 0.886 | 0.66 ms | 0.950 |

## Build Policy

Build policy is per segment and size based. An IVF overlay is attempted only
when the segment has enough vectors to satisfy the codec's training floor.
Segments below it stay on the flat-over-column path. This mixed composition is
normal: a query can use FAISS for large segments and exact column scan for
small segments.

The floors differ per codec. PQ must train 2^bits centroids per sub-quantizer,
and FAISS wants 39 points per centroid, so 8-bit PQ needs about 10k vectors.
RaBitQ trains only the IVF centroids, which 39 points each cover from about
1.5k vectors; its floor is 1024. There is no separate `N * dims` scan-cost
threshold.

An earlier RaBitQ floor of 8192 came from a standalone single-index
measurement: below about 8k vectors an exact scan beat an IVF+RaBitQ probe
plus rescore, because one probe pays the request's whole fixed IVF cost. Inside
a larger collection that cost is already paid, and a small exact segment
costs far more than its probe. A log-merge layout leaves up to nine segments
per level unmerged, so after loading a large index typically carries tens of
thousands of vectors in sub-8k segments. Scanned exactly they dominated kNN
CPU. Per query at default effort, before and after this floor
(`Tuning/BM_VectorKnnLayout`, one large segment plus log-merge tiers):
4.11 ms vs 0.45 ms on Cohere 768-d (100k vectors, nine 5k segments), 7.32 ms
vs 2.51 ms on GIST 960-d (1M, tiers of 49k, 4.7k and 443) and 0.98 ms vs
0.61 ms on SIFT 128-d (same shape), with recall@10 equal or higher
(0.957 vs 0.966, 0.965 vs 0.967, 0.969 vs 0.970). A merged index and
segments that already had overlays do the same work as before.

Two query-side rules keep small data at its previous recall. A field with
fewer than `Tuning::exactBelowVectors` (8192) live vectors is routed exactly
under AUTO routing, so a small collection keeps exact results. At default
effort, an IVF segment under `Tuning::segmentMinListMaxVectors` (8192)
vectors probes at least `segmentMinListScale * dimFactor * sqrt(nlist)` of its
best lists (scale 0.5), outside the shared scan budget. The shared fraction
is merge-stable in cost but not in recall: a small segment's few coarse lists
approximate the query's neighborhood worse than a large index's many lists,
so at the same fraction scanned it loses recall. Larger segments, and merged
indexes, keep the shared fraction unchanged.

The training set is a strided sample across the segment's vector values, not
a prefix sample. This avoids training only on the oldest values when data
inside a segment is time ordered. The builder decodes the column and
normalizes vectors for FAISS when the field uses cosine and its input is raw
(a raw column or a quantized column).

The sample holds `ivfTrainingPointsPerCentroid` (100) vectors per trained
centroid: the IVF lists for RaBitQ, and the larger of the lists and the 2^bits
codebook entries for PQ, whose codebooks train on the same rows. It is capped
by the segment and by `ivfTrainingSampleMaxBytes` (2.5 GiB); the codec's training
floor still wins over that ceiling. FAISS asks for at least 39 points per
centroid and subsamples above 256, so 100 sits between the two. A byte budget
that ignores nlist starves large segments: 64 MiB at 768 dims is 21,845
vectors, 10 per list at 5M vectors, which produces uneven lists and lower
recall at every probe count. K-means work is proportional to sample size times
nlist, so at `nlist = sqrt(N)` training stays linear in N. The default nlist
cap of 4096 bounds the sample at 409,600 vectors: 1.2 GiB at 768 dims and
2.4 GiB at 1536, so the ceiling does not bind either size. Each merge or commit
build holds one sample copy until training finishes, charged softly to the
index RAM budget without waiting for capacity. RaBitQ trains only the coarse
quantizer, avoiding FAISS's unused residual copy and assignment pass. PQ still
trains on at most 256 residuals per codebook entry; its residual and optional
subsample copies are also charged during training. A field with a large
explicit `nlist` or thousands of dimensions reaches the ceiling first and gets
fewer points per centroid. Larger samples cost build time: at 1M x 768 with an
explicit `nlist` of 4000, the 1-bit build went from 14.0 to 42.7 s.

Raw-cosine training samples are normalized in place in their owned buffer.
RaBitQ rotates the sample in place in row partitions; PQ needs no transform.
Each add scratch buffer is limited by `ivfAddChunkBytes` (16 MiB by default),
capped by available vectors with a minimum of one vector. Add uses up to two
buffers for raw cosine plus rotation. Untransformed PQ add passes f32 column
bytes directly to FAISS; f16, bf16 and sq8 columns decode one chunk at a time into
an owned buffer, normalized in place for cosine. The serialized header's `nprobe` is unused by Luxir:
searches supply explicit probe parameters or selected lists.

### Build parallelism

OpenBLAS is built serial (with locking for concurrent callers), and a build
gets its GEMM parallelism from TBB tasks in the indexing arena instead of a
BLAS thread pool. A threaded BLAS would reach the query path: every level-3
call holds a per-variant lock for its duration, so a query's rotation or
coarse search would queue behind a build's GEMMs, and on x86 OpenBLAS a
one-column SGEMM still asks for a thread team at 768 dims and up. Measured on
whole builds, partitioning across tasks was also faster than the thread pool
and used far less CPU.

The arena observer pins FAISS OpenMP to one thread on every arena entry,
including masters. All build and query parallelism comes from TBB tasks.
The build partitions these steps in the indexing arena, isolating the caller
so it cannot pick up an unrelated merge or flush while waiting:

- Coarse assignment during training. The IVF's actual quantizer is an
  `IndexFlat` subclass whose searches split rows, covering both k-means and
  residual-training assignment.
- Add work for every codec. Each row slice normalizes when needed, rotates
  for RaBitQ, coarse-assigns with the base `IndexFlat::search`, and calls
  `encode_vectors` with list numbers. One serial `add_sa_codes` per chunk
  preserves input order within each inverted list.
- RaBitQ training-sample rotation, in disjoint row slices in place.
- PQ codebook training, one task per sub-quantizer with its own sub-vector
  buffer, clustering instance and flat L2 index. This mirrors FAISS's default
  training path; residual precomputation follows after all tasks finish.

Row partitions have at least `ivfBuildMinRowsPerTask` rows (by default
`ceil(distance_compute_blas_threshold / dims)` to retain FAISS's BLAS path),
up to four tasks per compute slot. Add chunks hold the larger of 16 MiB of
input vectors and four times the arena compute width times that row floor,
capped by available vectors, so scratch capacity scales with core count.
The build subclasses serialize through FAISS's `dynamic_cast` dispatch as
plain `IndexFlat` and `IndexIVFPQ`; readers need no build-specific types.

## Overlay File Layout

The aux file holds a small FAISS header (index parameters, IVF centroids, and
the PQ codebooks), the list sizes (int64 per list), then the inverted lists in
Luxir's own layout, and a fixed footer. Each list is contiguous: its uint32
vector ids, its codes (8-aligned), and for RaBitQ its amplitudes (8-aligned),
padded to 8 bytes. A list's offset is the sum of the lengths of the lists
before it, so there is no offset table. The overlay metadata records the FAISS
header length, so the reader knows where the header, the sizes and the footer
are before reading anything.

The reader decodes only the header into memory (`faiss::read_index` copies it
onto the heap) and the list sizes; list scans read list bytes in place. On
mapped or RAM files the whole file is a view and scans read it directly, so
residency of the bulk index data is managed by the OS page cache, like the
vector column itself. On cached storage (files read by range) the reader pins
nothing for its life:

- Opening an overlay reads nothing. The first kNN query that plans IVF on a
  set of segments loads all of their unloaded overlays in one read round (each
  overlay's header and sizes, and its footer), decodes them, and releases the
  round. A failed load leaves the overlay unloaded and the next query retries.
- Each breadth round reads the lists it selected, across all segments, in one
  read round, with adjacent lists merged into one range. The pins belong to an
  operation scope that is released when the round's scan joins. A DEPTH round
  asks again; lists still in the cache cost no I/O.
- Under deletes the allocator prices a list by its live ids. The engine first
  projects the allocation with physical sizes standing in for live sizes it does
  not know yet. Physical sizes are never smaller, so the projection is a prefix
  of the real allocation. It reads the projected lists and the next head in one
  round, counts live ids, and repeats until it needs no unknown size, so the
  allocation, `nextFraction()` and the scan read nothing more. A projection
  pass after the first reads only the lists it grew by. Results match the
  mapped path exactly.
- `knn.list-round-bytes` (default 64 MiB, counted in 64 KiB cache chunks)
  caps what a round holds: larger rounds are split by scan unit into
  consecutive reads, each released before the next.
- FAISS's own list calls (tests, tools) copy a cached list through a blocking
  pin, freed by `release_codes`.

RaBitQ overlays also store upward-rounded float32 error amplitudes after each
list's codes: sigma1 for 1-bit, sigmaB for multi-bit (4 bytes/vector for every
width). The multi-bit gate reads sigma1 from the code's own f_error; the side
amplitude is read only after that gate. PQ has no amplitude section.
The builder computes these in the encoding row pipeline from the rotated
original, assigned centroid and actual code. SigmaB is the residual
reconstruction error norm divided by sqrt(max(1, D-1)), with a factor of two
for squared L2. Sigma1 is computed from the sign reconstruction error before
the fixed 1.9 confidence multiplier. These amplitudes support empirical
confidence intervals; they are not deterministic error bounds. The reader
validates a list's amplitudes (finite, non-negative) on the list's first scan,
which reads those bytes anyway, and marks the list in a per-overlay atomic
bitset; scans then load them sequentially, unchecked. A corrupt amplitude fails
only the queries whose scan reaches its list, as the segment's corruption.
Metadata and footer version 5 validate the component count; the list sizes
must sum to the vector count and the lists must end at the footer. A 1-bit
list also holds its rows in 32-row blocks after its amplitudes, from a 64-byte
aligned offset, so the block kernel reads them in the same range. A version
mismatch in either fails the first use of the overlay the same way (the
segment's corruption). Older formats do not load: the index format version is
bumped, so indexes must be rebuilt.

`VectorIndexBuilder::finishRaBitQCode` writes the sign-bit factors for every
code: `dp_multiplier = ||r||^2 * sqrt(D) / sum(|r_i|)` (zero when the sum is
zero), sigma1, and upward-rounded `f_error = sigma1 * 1.9` for multi-bit codes.
FAISS still writes the sign bits, `or_minus_c_l2sqr`, and extra-bit codes and
factors. This avoids FAISS's small-norm guards (still present in 1.16.0): below
a squared residual of `FLT_EPSILON`, its multiplier scores the residual as if it
had unit length, and below `sum(|r_i|) = 2 * FLT_EPSILON` its error factor
becomes zero. Such codes arise near centroids (duplicates, singleton lists,
normalized-centroid rounding) and throughout small-magnitude L2 data. A
false-high 1-bit interval can raise the witness floor and prune true neighbors
at any probe count.
The corrected factors preserve residual length and direction across scales,
but the intervals remain empirical: for IP, float cancellation in FAISS's
1-bit estimator leaves errors around 1e-7 even at zero amplitude, so they are
not arithmetic-exact. The extra-bit factors have no such defect; in multi-bit
search a bad 1-bit factor causes false gate rejections (a lost neighbor) or
wasted extra-bit work, not false witnesses.

Before taking apart a RaBitQ wrapper, the reader checks the header's bit
count against the overlay metadata. Both codecs also check the header's list
count against that metadata, in addition to checking the list footer against
the header. Mismatches reject the overlay with the conflicting values in the
diagnostic.

## Merging

Merges drop overlays for merged-away segments. The merged segment is treated
as a new segment and gets fresh overlays inside the merge-private phase for
active vector fields that pass the same thresholds. Whichever later commit
publishes the merged segment publishes its overlay entries atomically with the
segment. If a merge-time vector overlay build fails, Luxir deletes the staged
overlay files, publishes the merged segment without vector overlays, and
serves that field through the exact flat column fallback until a later
explicit build succeeds or the segment merges again.

A merge finishing during a selecting commit's build builds the selected
overlays on its private output without waiting. The `*` selector matches the
output's own eligible fields. At swap, the merge prepares again only for an
active name it has not attempted or an in-flight selector it has not matched.
Failed names are not retried by that merge.

Every vector overlay installed with a merge output makes its name active for
later merges. Thus a merge may retain a valid overlay even if the selecting
commit's build fails; that commit still attaches nothing and activates nothing
itself. This agrees with startup seeding from materialized manifest overlays.
A merge swapping before the commit captures its segments gets its overlay
from the commit.

Source segments that the commit captured still get overlays from it even when
a merge is replacing them, because that commit publishes them. Those builds are
discarded once the merged output publishes.

## Query Execution

`KnnQuery` creates one vector engine per segment. A segment uses its
`vec.<field>` FAISS overlay when the work model prefers IVF, or scans the
vector column exactly. Segments without an overlay, and nonempty columns with
an empty ANN index, use the exact engine. The engines search inside the
live per-segment domain passed to prepare.

At each boolean, filter and prohibited weights prepare independently on the
incoming domain. Required and optional weights prepare on its intersection
with every filter, minus every exclusion. When one of these weights consumes
the domain, the folded exclusions share the required domain supplier, so
each exclusion is materialized once. Segments materialize that domain
independently, so they fan out like the scan. The same domain rule applies to
operation filters, fusion sources and each view of a nested join.

| Boolean spelling | kNN domain |
| --- | --- |
| `required: [knn], filter: [range]` | Incoming domain intersected with the range before selection |
| `required: [knn, range]` | Incoming domain, with the range intersected after selection |

An exclusion in `prohibited`, or a negation in `filter`, restricts the domain
before selection. Inlining keeps a required negation grouped beside a required
or optional consumer, so it applies after selection. An ordinary required
negation triggers `knn_required_post_filter` when that sibling contains a
kNN along a positive path.

FAISS ids are segment-local vector value ranks, so the query path maps each
returned value rank back through that segment's vector
column metadata before liveDocs, filters, scoring, and multi-valued collapse.

IndexReader opens overlay files eagerly when it opens an index version, so
cleanup can unlink old files without breaking existing readers. The FAISS
header is decoded lazily on first kNN use, for all of the query's IVF segments
together, and then cached on the segment reader; list bytes are read per round
(see Overlay File Layout).

Routing uses column and overlay metadata before loading FAISS or rank-liveness
state. Filters covering every live row of a segment supply its canonical live
domain, so kNN uses unfiltered pricing and either no selector (without deletes)
or the rank-liveness bitmap (with deletes). Eligible document counts are exact. With deletes, an
unfiltered segment counts the intersection of live docs and docs with a value.
For a single-valued column this also counts live vectors. A segment of a field
declared multi in which no document holds several vectors is single-valued
here and below: value ranks equal doc ranks, so a dense one borrows the filter's
bitmap instead of folding it per query. For a multi-valued
column, planning uses the stored vector count as an upper bound on live
vectors. IVF slots use exact live-vector counts during execution.
Filtered multi-valued counts sum value ranges for array domains or when the
domain or its complement has at most 1024 docs. Larger bitset domains estimate
vectors from eligible docs and average multiplicity. AUTO folds these domains in
round one, obtaining the exact count before IVF sets selectivity and its
stopping target. Cheap counts and rank-bitmap folds use the same doc-to-rank
walk.

`KnnPlanner` prices predicted work with one calibrated unit-cost table. Exact
slots pay per scored dimension, per visited domain doc and per rank mapping.
IVF slots pay per examined entry. The RaBitQ distance-computer path also
prices selector branches using `p(1-p)` for selector pass rate `p`. This term
is zero on the branch-free `usesScorer` path (positive query bits, FAISS
fallback disabled).

For PQ, the same term is a legacy selectivity correction from the coupled
fit with `ENTRY_PQ`. The block scan selects without per-code branches.
Restoring only the correction on the far 10% filter brought exact completion
from five IVF rounds to four. Query time fell from 3766 to 3378 us without
deletes and from 4148 to 3582 us with 1% deletes. The independent 10%
filter stayed at about 252 us (`BM_VectorKnnFiltered`). Keep the two PQ
terms together until the block scan is refitted.

Scoring costs cover PQ
subcodes and RaBitQ one-bit and extra-bit scores, each RaBitQ score costing a
constant plus a term per dimension. Other costs cover list setup, coarse
centroid dimensions, slot-rounds, terminal reads and terminal dimensions.
RaBitQ re-quantizes the query residual for every list, so its list setup
scales with dimensions; the scorer and FAISS's computer have separate unit
costs for the 1-bit estimate and list setup, and an extended code's full score
has its own. The computer an extended list builds for its survivors is not
priced.
On block
lists, the block kernel is priced per row of each block it scores, selected or
not, plus a term per dimension; the expected split between blocks and the row
kernel follows from the eligible fraction, treated as an independent selection
per row (binomial over 32 rows against `blockMinRows`). These two units are
seeded from a standalone kernel measurement, not yet fitted. PQ list
setup is zero for inner product and cosine. Under L2 it scales with subquantizers while the segment keeps FAISS's
precomputed table; without it, FAISS computes a full distance table per list,
priced as `2^bits * dims` distance dimensions with an unfitted seed equal to
the exact-dimension cost. Interval terminal reads have a shared floor of
`min(k, examined interval vectors)`, with dimensions scaled by the
read-weighted average. Every query pays a request constant, and any query that
runs IVF pays a second one. Exact and terminal dimensions are weighted by the
segment column's encoding (`Costs::ENCODING_DIM_COST`, measured against f32),
with a higher weight for cosine on a non-f32 column whose rows are not unit
length, which also computes the stored norm.
Units are nanoseconds divided by the cost of one exact
dimension; counters expose the same units, and `KnnPlanner::Costs` records what
they were fitted on.

For a configuration of IVF slots, predicted coverage is the maximum of initial
coverage, bounded fill and the remaining document-unit obligation, capped at
one; explicit `nprobe` pins it to initial coverage. Each IVF slot's scan price
is `coverage * A + B` plus a piecewise selector correction for resolving or
folding the first round. Predicted rounds are one at initial coverage,
otherwise `1 + ceil(log2(coverage / initial_coverage))`. The bounded terminal
allowance is one shared pool capped by eligible vectors; interval terminal
reads are a dimension-dependent fraction of examined vectors, fitted for
independent filters and in-distribution queries (anti-correlated filters and
out-of-distribution queries read far more, and completion bounds that error).
That prior prices the initial routing; profiles report it as
`prior_terminal_reads`. After the scan the host reprices terminal reads from
the surviving records: a record counts if its upper bound reaches the k-th
best unit estimate less the mean interval half-width of the top k, the
stand-in for the exact floor the terminal pass will establish, and that count
is `predicted_terminal_reads`. Filter placement is assumed
independent of centroid order, and group diversity is not predicted from doc
counts. RaBitQ extra-bit survival is a fitted function of dimensions until a
segment has scanned; completion then uses the observed rate.

The planner compares all-IVF and all-exact with forward substitution sweeps
from three seeds: all-IVF, every bounded segment exact, and every interval
segment exact. The channel seeds handle the drop in bounded fill when the last
bounded slot leaves. Only strict drops in total cost are accepted and ties
retain IVF. Running sums, plus prefix sums over selector crossover fractions,
keep the search O(segments log segments). Pinned effort is optimized exactly
over the capped terminal terms. The adaptive search is a heuristic tested
against exhaustive search, not a global optimizer. `exact:true` overrides
routing. Exact slots contribute neither IVF fill nor its denominator.

Predicted cost is not a latency or recall guarantee: filter correlation, cold
pages and multiplicity skew are outside the model. `profile:true` reports
per-segment choices, eligibility, modeled costs, reasons and executed work.
`BM_VectorKnnFiltered` exposes AUTO, forced IVF and forced exact modes with the
raw counters used for calibration.

Filtered IVF round one chooses resolution or a rank-domain bitmap when
`predicted_checks * (resolve_cost - bitmap_cost)` exceeds the fold cost;
planning and execution share the rule. Dense single-valued bitset domains
already are rank bitmaps and are borrowed without allocation. Other folds map
doc IDs through forward column cursors: arrays walk members, bitsets the
smaller of members and nonmembers, and multi-valued docs contribute their full
vector ranges. Every deepen folds filtered domains, including interval-only
breadth widening, and clears pooled ranks, so later scans use one bitmap probe
without resolving IDs. Borrowed words are copied on the first pooled clear, and
owned bitmaps are charged to the request memory tracker. Both codecs dispatch
the selector kind once per scan and test bitmaps inline.
PQ compacts the passing codes of each 256-row block before FAISS scores them.
When at least 31/32 of a block passes, FAISS scores the whole block in place
and the result handler drops non-members marked with id -1. The measured
crossover near 96% passing suggests that copying a code costs about 4% of
scoring it. In-place scoring is 2-4% faster than compaction from 98% and
4-6% slower at 87.5-90% (`Tuning/BM_VectorKnnPqInPlace`, 500k x 128, 16- and 32-byte codes).
Against FAISS testing a selector per code, the filtered PQ scan takes about
28% less time at 10% selectivity (`BM_VectorKnnFiltered`, same corpus).

At each joined round boundary, the host previews the next allocation without
advancing its cursors. If a slot's cumulative IVF cost plus its next-round cost
exceeds its full-domain exact cost, the slot completes exactly. Interval slots
add the expected cost of their surviving records' terminal reads, scaled by
the next round's entries. When scanning has finished, the same check runs on
the terminal cost alone: a slot whose survivors would cost more to read than
an exact scan of it (about 27% of its vectors at 1024 dimensions) completes
instead. This is a cost rule, not a regret bound. Explicit probe pins disable completion, and idle
slots never trigger it. Completion removes the slot from allocation, keeps the
initial scan fraction, recomputes coverage and the examined and bounded targets
over the remaining IVF slots, and runs one exact top-k pass over
the slot's full domain without pooled exclusions. The slot's interval records
are dropped, since the exact pass supersedes them, and their lower-bound
witnesses stay valid. In document mode only the completed slot's
approximate candidates are retracted: nominees never evict across slots, so the
active pool continues and deepens only if it falls short. The remaining slots
may still owe another breadth round to reach the scan fraction. Group admission can
evict another slot's members, so in group mode the active bounded pool starts
a fresh epoch with covered lists rescanned and exclusions reopened. Profiles
add the completion round, reason and costs; work counters include the
abandoned IVF work and the exact pass.

Internally, an `ivf.nprobe` request becomes a scan fraction
`nprobe / sqrt(live_vector_count)` applied across the current per-segment
indexes; that is what makes the knob merge-stable. Engine-specific knobs are
grouped under a per-engine sub-message on the wire (`ivf` today) so a second
engine adds a sibling with its own units instead of overloading these; the
host-side knobs (`k`, `refine_candidates`, `exact`) stay at the top level.

For per-segment IVF, Luxir ranks all segments' IVF lists by query-to-centroid
distance, then probes the globally best lists until the requested scan
fraction is reached. List cost is based on that list's live vector count
divided by the live vector count of the IVF slots actually searched. Flat
slots and empty filtered segments do not consume that budget. This handles
uneven list sizes and avoids applying equal work to every segment. Each
segment's centroid distances are computed in full but ordered lazily: the
ranking is extended by partial selection only as far as the allocator's cursor
reaches, in the same total order (distance, then list id) a full FAISS
quantizer search produces. For an IVF segment with deletions
the live count is exact: it rides along with the segment's cached
rank-liveness bitmap, which is rebuilt per delete generation in time
proportional to the deleted docs (for a dense single-valued field the bitmap
simply borrows the liveDocs bits). Filtered flat-scanned segments with deletions use a
cheap upper bound for their live count instead. It contributes only to the
whole-index reference breadth and to the filter's selectivity; the IVF
allocation denominator uses exact live counts.

With default probes, the initial fraction expands by `s^(-1/4)`, where
`s` is the eligible share of the field's live vectors over all segments,
including segments without a match and exact slots. `N` below counts the same
vectors, so effort does not depend on where the eligible vectors are stored: a
filter whose matches fill a few segments scans the fraction it would scan after
a merge. For the same reason, matches held mostly by exact slots lower the
expansion of the IVF slots. Default effort
scans about `N^(-1/4)` of an index (`sqrt(N)` lists, `sqrt` of them probed), and
the same rule applied to the `sN` eligible vectors gives the exponent. On SIFT
1M and miracl 1M it keeps independent-filter recall at or above unfiltered
recall at default effort; `s^(-1/2)` bought recall above that at about twice
the latency for 10-30% filters. The fraction is floored by `min_scan_fraction` and capped
at one. Explicit `nprobe` receives no selectivity expansion. All allocated lists
are scanned before checking fill, even if exact slots already supply k units.
Bounded document fill is capped by eligible docs in bounded IVF slots; document
unit fill is capped by eligible docs across all slots. Default-probe queries also examine at least `P0 * eligibleVectors` selector-passing
codes on newly scanned lists, where `P0` is the initial fraction. Depth rescans
and exact slots do not contribute. This is the eligible yield expected from an
independent filter at `P0`; unfiltered scans already satisfy it through coverage.
It allows binomial sampling slack of `2 * sqrt(target)`, at most a quarter of the
target, so a filter independent of the lists does not pay an extra round for noise.
Exhaustion, a full candidate pool or explicit probe pins end widening even if
obligations remain unmet.

The host owns cumulative scan fractions and explicitly requests depth or breadth.
For each unmet count obligation, it projects `covered * need / have * 1.25`, or
`covered * 2` when yield is zero. The next target is the largest projection,
floored at the next globally ranked list's fraction and capped at one. The
allocator reports actual coverage, including whole-list overshoot. These remain
effort heuristics: bounded selection and empirical interval pruning can miss
neighbors even at full coverage.

Scan tasks return work totals, reduced at each round barrier into per-segment
query state: physical entries, selector passes (with new-list passes separate),
PQ scores, RaBitQ one-bit and extra-bit scores, list setups, depth revisits,
flat scores and domain visits. Terminal scoring adds its column reads after
each read-stage barrier. These count scoring work, not physical page IO;
allocator liveness probes are counted separately and priced as rank-bitmap
work, including the next-list lookahead under deletes.

Probed lists are always scanned in full. Entries within an IVF list are stored
in insertion order, not relevance order, so a partial list scan would drop
arbitrary candidates. `nprobe` selects lists; codec gates and terminal
selection determine the work performed on their values.

Candidate selection has independent bounded, interval and exact channels.
PQ defaults to `k + 24 + ceil(15 * k^0.8)`; explicit `refine_candidates`
selects the bounded policy for every approximate codec. Default RaBitQ uses
intervals for every bit width. Exact column slots supply distinct-unit top-k
results outside the approximate quota.

The bounded channel uses a shared R-th estimate floor. Its fresh DEPTH epochs
exclude banked ranks and reset that floor. Its document budget, multiplicity
inflation and group member caps apply only to bounded candidates. Interval
selection is complete after traversing the selected lists, independent of
retained count, and never requests DEPTH. BREADTH visits only newly allocated
lists and preserves interval witnesses and retained identities. A mixed query
must satisfy the bounded channel's own obligation; interval hits cannot fill
its quota. The result contract reports bounded completion separately from
remaining breadth. Insufficient distinct units can trigger more breadth:
bounded Groups continue BREADTH when the document pool is full but holds
fewer than k groups.

For RaBitQ, the query-owned collector tracks each unit's best lower endpoint
and the k-th highest of those endpoints. A unit is a (segment, document) pair
or a canonical CollapsePlan group key, including missing-key policy. A value
is retained only while its upper endpoint reaches both the global witness
floor and its own unit's lower endpoint. Multiple values of one unit can
remain competitive. PQ point estimates never witness the true k-th score.
Exact column scores may witness it. Document units use a flat hash map from
packed (segment, document) to reusable stable slots; only Groups copy and hash
canonical CollapsePlan keys. Map, slot and key storage are request-accounted.

One-bit uses its single estimate with `sigma1 * g_error * 1.9`. Multi-bit first
tests the optimistic 1-bit endpoint with gate epsilon 1.9, then constructs the
full-bit interval with `sigmaB * g_error * 1.9`. The gate uses the witness floor
for intervals and the R-th estimate floor for bounded collection. For L2 the
raw distance endpoints are mapped in reverse order through the score transform,
with outward rounding and upper scores clamped to 1. Scans reject in distance
space against a cached outward threshold, converting only when the floor
changes. Only admitted records pay for score mapping and outward endpoints. Both constants are empirical confidence choices,
validated on IP at 128 and 1024 dimensions; they are not containment guarantees.

Terminal scoring starts with the best estimated value per unit, choosing k
distinct units. All bounded candidates are mandatory in this stage too (bounded
Groups nominations expand to their whole document). Exact scores are reused.
Then `T = max(k-th exact seed score, pessimistic witness floor)` selects the
remaining interval values by `upper >= T`. A value whose upper score is below
its unit's best known exact score is also skipped. Both stages read in segment
and value-rank order, with disjoint column reads and a shared exact-score cache.
Final unit collapse and similarity filtering use exact scores, exact over the
stored values.
Before similarity filtering, a diagnostic reports an unsupported floor and
its distinct-unit shortfall when fewer than k exact units reach the final
witness floor; it changes no selection behavior and does not detect every
invalid interval. Under a similarity threshold only the witnesses whose lower
endpoint reaches it vouch for exact units, at or above the larger of the two.

A `similarity` threshold seeds interval retention. Its score-space floor is a
pseudo-witness: a value is retained, and later read, only while its upper
endpoint reaches the larger of the witness floor and the threshold, but the
threshold never fills one of the k unit slots. Upper endpoints are rounded
outward, so a dropped value could not have passed the final filter unless its
interval missed the exact score (the endpoints are confidence bounds, as for
the witness floor), and apart from the widening rule below results match the
unthresholded top k cut at the threshold. Witnessing is
unchanged (values below the threshold still raise unit lower endpoints and the
witness heap), so the unit count, the witness floor and the scan gate keep the
unthresholded schedule; the saving is in retained records and terminal reads,
whose prediction for completion pricing uses the same floor. One widening rule
changes: on interval-only queries, a round that examined eligible vectors and
retained none at or above the threshold (counting exact column hits that reach
it) satisfies the unit obligation, so an unreachable threshold ends after one
round instead of widening for k units the threshold would drop. This is an
effort heuristic: lists further out can still hold a value that reaches the
threshold, which the unthresholded schedule would have scanned. The underfill
warnings stay quiet once the threshold has dropped a value. The bounded cut
and exact column slots are not seeded: PQ and refined RaBitQ estimates are not
bounds, and exact hits are cheap to keep but feed the witness heap that drives
widening.

There is no interval retention cap. `RequestMemResource` charges records,
canonical unit keys, witness heaps, pending batches and terminal selection
storage to the request's existing opt-in byte ceiling. Exceeding it throws
`request_memory_exceeded`, including from scan tasks; cancellation and joining
precede destruction of shared state. Bounded candidate limits and explicit
probe pins remain separate policies.

## Parallel Execution

A single query's scan and rescore fan out like the other per-segment work.
The selected IVF lists are split into contiguous per-segment chunks sized by
their actual vector counts, and each chunk is a scan unit. A large
column-scanned segment splits into ranges of at least
`flatScanTaskGrainValues` vector values (and at least three ranges), so one
large merged segment no longer bounds an exact search to a single core. A
sequential scan splits on vector ranks: each range scans the documents whose
values start in it, so a multi-valued document is never split and its last run
may read past the range end. A walk of a filter's members splits on member
ordinals; each range of a walk reads a deferred column in windows or vector
by vector as the whole walk would, by the walk's size, not the range's. The
ranges of a segment select into one top `k` per segment, so the round holds
and passes on what a whole scan returns, not `k` hits per range. A
group-collapsed scan keeps the same one bounded top of groups per segment: a
group keeps its best hit, so it appears once per segment. A range
takes the segment's top and scans straight into it, so ranges that run one
after another (serially, or as the adaptive fan-out's caller runs them)
select exactly as one whole scan, with no top rebuilt per range and no second
fold; with a large `k` and many groups such rebuilds cost more than the
scan's whole bounded selection. A range that starts while another holds the
top scans into a top of its own, skipping hits below the floor the shared top
last had, and folds it in when it can take the top, or leaves it for the
holder to fold. The fold is independent of the order in which ranges finish.
The segment's lock only passes tops around: scans and folds run outside it,
and the last range to finish offers the final top to the interval collector,
as a whole scan offers its hits. Ranges are
cut by position, never by mode, and ties break on the total hit order, so
results match the whole scan. Owned (nested) families scan whole. The terminal
column rescore splits each segment's candidate bucket into pieces of about
`rescoreTaskGrainCandidates` candidates in rank order, so each piece's
read-ahead stays sequential; the cuts depend only on the bucket size, not on
the mode. Under `max_parallel: 0` (the default) both are exhaustive adaptive
fan-outs: the caller scans units until it has earned work credit, then
publishes shares sized by each unit's live vectors (scan) or candidates
(rescore) when idle cores permit. `max_parallel: -1` publishes every scan unit
and every rescore piece that reaches the grain (smaller buckets, including the
common small-`k` single-segment pool, fold inline on the calling thread). `1`
and `-2` run every unit serially.

All IVF chunks and segments share a bounded cut per fresh epoch and persistent
interval witness state for the query. Task-local handlers batch admissions and
canonical keys; group bounded handlers keep their local capped admission.
Serialized updates publish monotone scalar floors. PQ uses its optimized
kernel with floor refreshes between 256-code blocks. RaBitQ scores the 1-bit
estimates of a block (eight 32-row blocks on block lists) and then takes its
rows in order: a 1-bit row is admitted, an extended row is gated and, if it
passes, scored in full by FAISS's distance computer and admitted. Peak and terminal retained counts, seed and
remaining reads, gate rejections and extra-bit evaluations accompany the
selector-passing scan count in the benchmark stats seam.

Task boundaries do not depend on execution mode, and bounded cuts use a total
identity order. RaBitQ confidence pruning can nevertheless change work and rare
approximate misses with scheduling, since the floor seen during a scan depends
on which tasks have published results.

## What This Means for Users

- Bulk ANN index data is paged by the OS rather than loaded into process
  RAM, so indexes larger than RAM still work.
- Because the column is the source of truth, ANN indexes can be rebuilt or
  retuned per segment without reindexing any documents.
- Segments below the training threshold, and segments whose build failed,
  are searched exactly from the column. A failed build leaves no partial
  state.
- Exact results retain deterministic ordering across execution modes.
  Approximate confidence pruning can produce different candidates as task
  scheduling changes the shared floor.
