# Codebase Map

Class-by-class map of Luxir internals, oriented toward contributors and
coding agents. For the engine design overview and the reasoning behind it,
see [../design/architecture.md](../design/architecture.md). For exact file
locations, browse `src/luxir/<area>/`.

## Core Components

1. **Server Layer** (`src/luxir/server/`)
   - `GRPCServer`: Manages gRPC services and thread pool
   - `HttpServer`: JSON/HTTP API (Boost.Beast), including NDJSON streaming ingest
   - `ListenerRole`: which half of the API a listener serves (data, admin, or both);
     `luxir_main` starts a data and an admin listener per protocol
   - `Tls`: TLS contexts for the HTTP listeners and the replication client, and
     `HttpStream`, the plain-or-TLS stream a connection uses; the gRPC
     listeners build their credentials from the same `TlsConfig`; `util/Fips`
     loads the validated OpenSSL FIPS provider for `--fips` before anything uses OpenSSL
   - `LuxirNode`: Central coordinator wiring collections and services; owns the search
     arena (`getTaskArena`), the index arena (`getIndexArena`) and the control executor
   - `ControlExecutor`: Dedicated threads, outside the TBB worker pool, for administration,
     schema changes, collection lifecycle, replication transfer setup and expiry,
     and detailed stats
   - `Stats`: The one mapping from engine state (`IndexWriter`/`ReaderManager::stats`, RAM budgets,
     allocator, `util/Metrics.h` service counters, `SystemStats` procfs/cgroup readers) into
     `api::StatsResponse`; `Prometheus` renders that response as text for `/metrics` and `_stats?format=prometheus`
   - `Collections`: Owns the name -> collection map and every transition of it
     (startup discovery, creation, activation, rename, swap, removal), announced
     in order through `CollectionEvents`; a multi-name mapping is one event and
     atomic per-name lookup changes
   - `ReplicationFollower`: Discovery and transfer protocol, with work keyed by
     tenant/incarnation. Stages missing data, then applies each tenant mapping
     through `Collections` for ready bindings, leaving dependent names unavailable
     when their old data now belongs to another name
   - `util/InflightRegistry`: Fixed table of running requests (search, update, admin), claimed
     lock-free per request and readable from a signal handler; file-backed under `node/inflight`
     (MAP_SHARED) so the next start reports an unclean exit, with `CrashHandler` dumping it on a fatal signal
   - `Scrubber`: Paced background re-verification of published snapshot files; a mismatch
     fails the collection (`Collections::fail`) and a follower repairs it
   - `ReplicationSource`: Local discovery catalog, cursors, follower liveness and acknowledgments,
     fed by the ordered `CollectionEvents` interface.
   - `CommitWaits`: Node-local publication floors and replica barriers; owns deadlines,
     cancellation and captured follower expiry. Satisfied floors retain their exact collection.
   - `MemoryPressure`: Node-wide memory pressure monitor sampled on the `DeadlineScheduler`
     (unreclaimable cgroup usage, or process anonymous RSS); `SearchEngine::dispatch` and the
     transports' update admission read its state, and soft pressure lowers the `IndexRamBudget`
     cap to flush indexing. `NodeRequestMemory` (in `search/RequestMemTracker.h`) bounds every
     request tracker's charges together.
   - `ProtoUpdateMessage::Completion`: Owning local result plus copied replica-wait specification;
     transports release indexing bodies before waiting for visibility.
   - `DocRequests`: Get and delete by id for both transports: a get becomes a search
     (an `any_of` lookup on `id`), a delete an update with only `delete_ids`.
   - `UpdateAdmission`: Node-wide count and raw-byte limit on updates between transport
     admission and `done()`; the ticket rides on the `ProtoUpdateMessage`. Unary gRPC and
     buffered HTTP are refused past it, gRPC `UpdateStream` and NDJSON park a resume and stop
     reading. Admitted bytes are transient `IndexRamBudget` reservations.
   - `submitUpdate` / `UpdateSubmission` (`UpdateSubmission.h`): In-process updates (plugins,
     background jobs) through admission, resolution and the writer, completing exactly once;
     `submitUpdateMessage` is the resolve-and-submit step the transports share.

2. **Search Engine** (`src/luxir/search/`)
   - `ReaderManager`: Per-collection snapshot publication, reader refresh, and filter cache;
     searches do not require an `IndexWriter`. Schema-only snapshots share physical cores.
     Publishers `prepare()` the reader and `publish()` it before advertising the snapshot,
     so `getReader` normally returns from its lock-free path. `prepare()` takes no lock;
     `publish()` holds `indexReaderMutex` only for the swap. When that open was skipped
     (no search within `idleAfterUs`, a writer reopening an existing index) or failed,
     one search reopens, outside `indexReaderMutex` (which guards only publication and
     the `opening` flag) and under its own `OperationReadScope`; requests the old reader
     satisfies (freshness and schema) keep it, the rest wait (`READER_WAIT`) until the
     reopen or a `publish()` serves them, `close()`, or the request's deadline or
     cancellation. A failed reopen fails the waiters it leaves unserved with its
     error; the next search opens again. At the deadline, or cancelled, a waiter
     searches the published reader (a cancelled `READER_WAIT`), or fails
     `reader_opening` if none, if it predates a schema change, or on shared-store
     admission.
   - `ResolvedSchema.cpp`: Declared representations and segment-generation coverage
   - `IndexReader` is a view of one path in a snapshot, with a leaf per bundle;
     a reopen shares each unchanged `SegmentCore`, live docs and overlay with the
     previous snapshot, and the writer's open segments in both directions. Live docs
     (`SegmentLive`) decode and overlays (`SegmentOverlay`) open on first use
     - Per-space field name lists identify available columns and stored resources.
       Logical retrieval discovery is cached per reader and schema identity.
   - `SearchEngine`: Coordinates query parsing, execution, and result collection
     - Implements parallel segment searching using TBB
     - Runs a request in rounds: a list whose query has a further step
       (`ListStep`) and that has too few results runs again with it, once
       nothing of the request runs any more. `SearchRequest::partEnded` decides
       whether the request waits, goes on or ends
     - Each operation at the root of a request has an `OpRecord`: its share of
       the multi-term budget, its warnings and its profile. A list that runs
       again starts a new one, and `SearchRequest::Round` plans anew. What its
       steps hand on is in its `ListStep`, which has a record of its own
     - Ordinary preparation is shared with HTTP `?explain=resolved`;
       `?explain=request` only parses and serializes
   - `SearchScheduler`: Places searches by what others of their shape
     (`searchShape`) recently cost: cheap ones run at once, on the receiving
     thread or a light thread; the rest queue for a worker, collections in turn
   - `EmitDocs`: `ReturnField` separates the requested output key from the physical
     read source. Wildcard discovery returns logical primaries only.
   - `Highlighter`: built-in hit decorator for TopDocs and Fusion. Binds query
     units and available positional postings by physical TEXT representation.
     Uses checkpoints from the same stored batch to verify and place marks in
     selected byte windows, with whole analysis as the fallback. Both paths use
     `ListPhraseMatcher` for phrase witnesses.
   - `HighlightFragments`: selects position or byte windows, places Unicode-safe
     edges, and renders tagged strings or verbatim parts.

3. **Segment Reading** (`src/luxir/reader/`)
   - `SegmentCore` owns a segment bundle's open files and catalog scope, root
     VersionRuns and ownership shapes, shared across snapshots and with the writer.
     A manifest open reads headers and catalogs in one transient round. Version
     runs and shapes build on first use with their own persistent scopes; failed
     builds publish nothing. `slice()` returns direct views or pins typed parts
     in the bound request/operation scope. `adjacentSlices()` combines adjacent
     parts in one direct check or one round for cached misses. File 0's
     catalog indexes field records by row-space path (root is the empty path) and
     field name. Each space has a `PostingsReader` with its own row count and
     immutable, on-demand record cache. Records contain counts, bounds and data
     slices. Numeric leaf metadata and stored metadata are opened and cached
     separately. Codec cursors borrow the space reader and scoped byte views.
     Opens from a manifest check the catalog against the manifest's xxh3 first;
     invalid segment bytes throw `SegmentCorruptError`, an internal `ApiError`
   - `IdFilter`: the root id field's FILTER part, a membership filter over its
     dictionary terms that names its own kind (split-block Bloom or binary fuse) and
     parameters. `IdFilter::Options` picks what a writer builds (fuse16 by default; bloom 32
     above the fuse key cap).
     `SegmentCore::idFilter` reads it; the writer's delete application skips ids
     and segments it excludes. After core open it prefetches whole filters, then
     survivors' whole lookup parts.
   - `OwnershipShape` maps immediate parent rows to contiguous child ranges, with an
     optional child-to-parent mono column. Shape descriptors live in the bundle catalog;
     its first use reads metadata and endpoints without scanning child rows.
   - `PostingsReader` caches decoded field records. `FieldCursor` walks field ordinals
     in name order and lets merge decode temporary records without populating the cache.
   - `TermsEnum` enumerates or finds indexed terms for a field's record.
   - `SimilarPattern` is a word or a beginning of one, with how many edits (over code
     points) a term may be from it. `visitSimilar` (`SimilarRanges.h`) hands over one
     dictionary's matches as ordinal ranges with their distance, from its `TermHeads`
     table or, without one, by walking it with `FuzzySeekEnum`.
     `query/SimilarTerms.h` merges them over a reader's segments, and `Spellings`
     (`query/Spellings.h`) chooses with it the terms that may stand for typed words. `TypoQuery`
     (`query/TypoQuery.h`) finds and scores the documents that have them.
     `TextCeilingsKernel` tells it for 64 documents at a time which ones can still get into a
     list (`TextCeilingsKernelBody.inl`, included once per instruction set).
     Where some may lack a word (`ListStep::words`), `ListFront` (`search/ops/ListFront.h`)
     keeps them behind those that were in the list in its first step.
     `MatchCounts` (`query/MatchCounts.h`) tells for a document how many words are missing and
     how much was changed, and `MatchKeys` (`search/MatchKeys.h`) gives a list's `sort` and
     `fields` these numbers.
   - `TermHeads` is that table: how a dictionary's terms begin, as columns of bytes that
     `TermHeadsKernel` compares a vector register at a time (`TermHeadsKernelBody.inl` is
     the scan, included once per instruction set). Its builder takes the terms in order.
     The tables are only in memory. A collection's `TermHeadsFields` (`search/`) keeps them by
     field and segment, with how much each field was searched lately. A reader hands it to
     each request's `TermHeadsSearch`, as it does the filter cache. The node's `TermHeadsCache`
     builds the tables and bounds their memory.
   - `DocsEnum` returns the documents for a term found with the `TermsEnum`. Optionally returns term positions for each document.
   - `IntColReader` reads the doc-order numeric column. Numeric field classes
     store an order-preserving encoded int64. End-value ranks in the record
     describe the column layout. A singleton column can omit them even when
     the schema permits multiple values. Interval endpoints always carry ranks.
     Each 4096-value block of a field value column takes the smallest of
     its kinds (`NumBlockKind` in `codec/NumColumnFormat.h`, chosen by
     `codec/NumBlockPlanner.h`): FOR (min + gcd + endpoint
     linear fit, or raw), FOR_PATCHED (FOR with a few outliers patched),
     DICT (sorted
     per-block dictionary + codes), RUNS (`codec/BlockRuns.h` run layout +
     packed run values) and, for FLOAT/DOUBLE, ALP decimal
     scaling with patched exceptions. All decode to the same int64s;
     internal point-read columns (monotonic sidecars, OrdMap columns) stay
     FOR. Range queries compare FOR residuals, DICT codes and the ALP
     integers of blocks without exceptions against bounds mapped into the
     block's slot domain (`NumBlockInfo::slotComparable`), and settle RUNS
     blocks per run. `walkIntColZones` (`search/ops/DomainIter.h`)
     hands constant blocks and runs to its visitors whole
     (`valueRun`, or `zone(v, v)` then `run`) and DICT code counts to
     visitors with `valueCount`.
   - `PointsReader` reads the optional 1-D sorted-leaf points index of a
     `RANGE`-indexed numeric field (value-sorted leaves + fence directory;
     exact ordinal counts). A leaf is a 5-byte header (docBase, delta width;
     plus a u64 gcd when it exceeds 1), then docids, then FOR-packed deltas
     of `(value - leafMin) / gcd` (low/high streams past 32 bits); leaf
     count, docid codec and leafMin come from the directory. `BasicBKDReader<PointTraits>` shares 2-D tree
     traversal and leaf decoding: `BKDInt32Traits` serves geo coordinates
     (`BKDReader`), and `BKDInt64Traits` serves range endpoints. Traits own
     scalar types, format layouts, and coordinate codecs. The record
     exposes a nullable points descriptor.

4. **Query System** (`src/luxir/query/`)

   Query execution flows from a logical `Query` through a
   cross-segment `Weight`, then through a per-segment `ScorerSupplier` that
   resolves retained construction plans for the cursor, docs-only, bulk, or
   constant-count product the consumer will execute. The Overview in
   [`Query.h`](../../src/luxir/query/Query.h) is the authoritative hierarchy and
   planning-contract description.

   Each query defines `createWeight` (a `MultiTermQuery` subclass,
   `createFilteredEnum`) out of line. That virtual is the class's key
   function, so its vtable and the Weight and scorer code reached from it
   compile once rather than in every translation unit that constructs the
   query. `BooleanQuery` and `KnnQuery` define it in their own `.cpp`; the
   other queries share `QueryWeights.cpp` rather than each paying a
   translation unit's header parsing for a few lines of code. `BooleanQuery`'s
   Weight and scorers are in `BooleanWeight.h`, which only `BooleanQuery.cpp`
   and white-box tests include.

   - `ToParentQuery` reduces child matches onto owners through `RowRelation`.
     Ordinary children stream raw membership; domain-consuming children prepare
     against mapped live eligibility. `RowRelation::Mapping` carries an
     expand/project direction across operation domains. `OwnershipRelation` owns the shared per-leaf mappers and reducing
     scorer. Ownership-specific mapping stays outside
     generic weights and domain scope.
   - Child liveness is derived lazily from root deletes through ownership ranges;
     metadata-only count probes use conservative bounds until it is known.
   - Supports Term, Boolean, Phrase, and All queries
   - `CatalogSummaryView` reads core-owned field records through
     `IndexReader::FieldSegments::at`. Query rules in `CatalogPredicates.h`
     and the validated Boolean plan implement `Query::mayMatch`.
     `QueryPruning` memoizes raw membership by root and validation context.
     `Query::Context::createRootWeight` selects the empty weight or attaches
     an excluding mask to the real weight. `TopDocsReq::outputsEmpty` checks
     the list and its routed variants after preparation. Explain reports
     planned exclusions and the pruning profile records actual segment skips.
     See [storage design](../design/storage.md#query-time-pruning).
   - `PhraseQuery` slots may each hold a term set (MultiPhrase-style); such a
     phrase reads every slot through `UnionDocsPosEnum`/`UnionPosEnum`
     (`reader/UnionPosEnum.h`), heap merges of the terms' doc and position
     streams, so the exact and sloppy matchers run unchanged.
     `PhrasePrefixQuery` (match_phrase_prefix) expands its prefix at weight
     creation and rewrites to such a phrase
   - `NumericRangeQuery` executes through the points index when present
     (direct materialization or complement), else zone-map pruned or full
     column scans (single-valued counts come from block and leaf zones,
     decoding only crossing leaves). `BKDQueryWeight<QueryType, Relation>` serves geo box,
     distance, polygon, and range-field queries through the shared BKD reader.
     `GeoPointSource` and `RangePointSource`, selected by the query, own point
     cardinality, column decoding, reader traits, pricing, and skip counters.
     All share the `PointsMaterialize` scorer/bitset primitives and keep a
     sparse two-phase column verify for small lead costs.
     Range fields without points scan the column by leaf zone, skipping or
     accepting whole leaves.
   - `ProtobufQueryParser` lowers the wire tree (`luxir::api::Query`) via `QueryBuilder`
     (the single place query-time analysis is applied); `ParseContext` carries the
     request pool, schema, warnings sink, and shared nesting budget
   - `FieldResolver`: Parse-local handles cached by spelling and operation class,
     with one mutable analysis/normalization chain per field descriptor;
     lowering retains the resolved physical target
   - String parsers emit `api::Query` subtrees and lower through the same path:
     `parseSimpleQuery` (lenient search-box input that never fails to parse: `SimpleQueryInput` holds
     what was typed and where, `SimpleQueryLowering` makes the tree) and `ExprParser` (the strict
     `expr` query language; `Cursor` is its bounds-checked input, `ExprFunctions.h` the
     reflection-driven function-form registry)

5. **Indexing** (`src/luxir/index/`)
   - `IndexWriter`: Handles multi-threaded indexing with TBB flow graph pipeline.
     - Manages `Inverter` instances, flushing, merging, and commits.
     - Atomically pins schema at update admission; stale inverters flush at
       checkout or release, keeping one schema per segment
   - `IdGenerator`: Snowflake ids for `id_mode` GENERATE; the worker bits are the
     writer epoch (claimed in STATE on every open) and the clock floor is the
     commit's `id_clock_ms`, so no coordination service is involved.
     `ProtoUpdateMessage` applies the collection's `id_mode` per document.
     - A large update message is split into chunks indexed into separate
       inverters in parallel (`ProtoUpdateMessage::handle`); every copy of an
       id stays in one chunk so same-version overwrites resolve in memory
   - `CommitSnapshotRegistry`: Shard-owned current snapshot and commit-ID pins,
     lazy idle expiry, and retained-byte eviction. Publishes into its ReaderManager;
     accepts retirement from a writer or installer independently. Retirement preserves
     both snapshot pins and writer/merge ownership.
   - `Inverter`: Single-threaded document processing under one pinned schema.
     - `InputHandler`: One logical dispatcher per document key; stores source once
       when the primary enables it and sends the submitted value to every branch
     - `IndexHandler`: One physical representation, owned by `indexHandlers`;
       finish/flush visits each once in global physical-name order
   - `PostingsWriter`: used by an Inverter on flush to write a new segment.
   - `MergePolicy` (`MergePolicy.h`): decides which segments merge, from each live
     segment's counts, size, versions and a `MergeSegmentSummary` (catalog field headers).
     `LogMergePolicy` ("log") is the default; `MergePolicyRegistry` holds the
     named makers plugins extend, and the schema's `merge_policy` selects one per
     collection. Scheduling, admission and concurrency stay in `IndexWriter`.
     `MergeLimits` holds the collection's merged-segment byte and doc caps,
     `deletes_pct_allowed` and `idle_merge_after_ms`, resolved by
     `resolveMergeLimits` from the schema's `merge_policy` (defaults depend on
     remote storage and vector fields); the writer enforces the caps at
     admission, runs delete-reclaim merges, and asks `findIdleMerges` once a
     collection has gone quiet.
   - `SegmentOverlayRegistry`: plugin segment overlay kinds. The schema's
     `segment_overlays` selects them per collection; merges build them for their
     outputs, and each commit drops those whose definition hash is stale. Each
     kind is a row of the reader's overlay kind table (`OverlayKinds.h`).
   - `LiveDocsWriter`: one immutable file per delete generation (indexing errors,
     applied deletes, merge live docs diffs): a DENSE live bitmap, mapped in place
     by `LiveDocs::create`, or with few deletes a SPARSE list of deleted doc ids,
     which readers expand into a heap bitmap (`memory.live_docs_heap_bytes`).
   - `PointsWriter` builds 1-D sorted leaves. `BasicBKDWriter<PointTraits>`
     shares 2-D tree construction, docid codecs, and the bounded parallel leaf
     pipeline: `BKDInt32Traits` serves geo (`BKDWriter`), and `BKDInt64Traits`
     serves range endpoints. The int64 coordinate codec splits wide residuals
     into low/high FOR streams. `SegmentMerger` carries 1-D points forward by
     run-merging and rebuilds 2-D BKDs from the merged column. The current
     schema decides which index a merged numeric or geographic column gets;
     points or numeric postings that a source lacks come from its column.
   - `MergeOrder` proves disjoint extents, interleaves ordered key streams,
     and sorts inverted inputs in local runs. `rows()` replays physical
     source and local IDs in destination order. `mapLocal()` uses the
     source placement and initial live rank for postings and late deletes.
     `IndexWriter::flushedIndexSort` checks arrival order. Merges scan the
     finished columns before publishing the attained prefix; idle selection
     rewrites eligible singletons after ordinary merges have had their turn.

6. **Vector Search** (`src/luxir/index/`, `src/luxir/reader/`)
   - `VectorReader`: reads column-stored vectors in the segment's `VectorEncoding`
     (`codec/VectorCodec.h`: f32, f16, bf16, per-vector sq8, bit) for exact flat KNN
   - `VectorScorer` (`query/`): the one place a float query is scored against a stored row
     per encoding, shared by the flat column scan and candidate rescore. Uses FAISS
     scalar-quantizer computers for f16 and bf16, CPU-selected register kernels
     (`query/Sq8Kernel.h`) for sq8, with a decode-first fallback, and a Hamming
     kernel selected for the CPU and row size
   - `query/HammingKernel.h`: runtime dispatch for bit / hamming popcount
   - `VectorTranscoder`: a vector column's encoding in a merge (the schema's current one),
     re-encoding inputs in another; `SegmentMerger` passes each value through it
   - `VectorIndexBuilder` / `VectorAuxReader`: per-segment FAISS IVF (RaBitQ by default, or explicit PQ) aux overlays for ANN, built from the decoded column
   - `RaBitQScorer` (`query/`): scores blocks of one-bit IVF codes and packs query planes for its kernel level, selected at run time on GCC x86-64
   - `util/VectorRotation.h`: seeded orthogonal FHT-Kac transform shared by ANN builders, readers and queries; parameters define the rotation disk contract.
   - Reuses column storage for exact search, cosine raw-column normalization, and candidate rescoring
   - See [../guide/vector-search.md](../guide/vector-search.md) for the user contract (query knobs, scoring, recall) and [../design/vector-search.md](../design/vector-search.md) for the overlay/build/query internals

7. **Storage** (`src/luxir/store/`)
   - `Directory`: abstract storage interface. Implementations: `RAMDir` (in-memory, used by tests),
     `FSDirectory` (on-disk, mmap reads), `CheckedDirectory` (validation wrapper)
   - `InputFile`: direct RAM/mmap or cached file image. `ReadPart` names a typed
     extent; `ReadScope` retains coverage and `ReadRound` batches required and
     advisory reads across files. `ReadView` is a non-owning span. Backends expose
     positional `ReadSource` operations through `Directory::openSource`; opening
     images and sources accepts `OpenOptions` (`expectSynced` and a size hint).
   - `InputStream` / `OutputStream`: codec I/O primitives. The catalog and record
     codecs validate directory entries, field offsets and data slices within their input ranges
   - `IndexFormat`: the on-disk format version, recorded in each manifest and in every data
     file's header. Bump it when the change requires a different encoding or interpretation.
     `IndexFormatTest` also flags changed writer choices within a version. Manifests of another
     version fail to load with `IndexFormatError`
   - `FileVerifier`: size + xxh3 checks of files against manifest `FileDescriptor`s over
     `Directory::openChecksum` (pread, optional O_DIRECT; never mmap): verify-on-open, scrub
   - `CorruptionMarker`: `corrupted_<id>` files naming suspect index files, re-verified at open
   - `DirectoryFactory`: storage backends (`RAMDirFactory`, `FSDirFactory`) and wrappers
     (`CheckedDirFactory`, `ReadOnlyDirFactory`); opens path views under authoritative
     and node-private roots. `server/TenantCatalog` owns names, timestamp incarnation
     allocation, and reservation/activation/retirement through catalog CAS.
     RAM storage accounts are keyed by tenant/incarnation; names select accounts
   - `store/IncarnationState`: per-incarnation writer epochs and tip CAS. Catalog
     reservation creates STATE; deleting STATE fences prior writers. `Manifest`
     loads the STATE-selected candidate; filenames carry the creating writer
     epoch, including later live-doc and overlay generations
   - `StorageRegistry` (`StorageRegistry.h`): named backends and layers resolved by `Collections`
     from `store.backend` / `store.layers`, with scoped options validated through `ParamReader`;
     `DelegatingDirectory` / `DelegatingDirFactory` forward everything for plugin layers.
     CheckedDirectory and the read-only wrappers implement the bare interfaces; CheckedDirFactory
     delegates. `DirectoryFactory::find<T>()` reaches per-node storage state through the wrappers;
     `Directory::capabilities()` (`HARD_LINK`, `ATOMIC_RENAME`, `DURABLE_SYNC`, `MEMORY_MAPPED`,
     `REMOTE`) lets callers fall back (`reuseFiles` copies when links are unavailable)
   - Note: segment readers/writers live in `reader/` (`PostingsReader`) and `index/` (`PostingsWriter`), not in `store/`.
   - The optional `_source_` store (`docs/design/source-store.md`): `src/luxir/source/` holds the
     schema-free file format (`SourceFormat`), the per-segment map (`SourceMap`), the
     includes/excludes filter (`SourceFilter`) and the JSON byte helpers; `index/SourceWriter`
     writes a flush's file, `index/SourceMerge` is the merge layout over a relocation seam,
     `reader/SourceReader` fetches lazily, and `store/SourceFiles.h` names the files
     (`v<seq>.<epoch>`, `s<seg>.<epoch>__S<gen>`) that `SegInfo::sharedFiles` holds by reference.

8. **Schema** (`src/luxir/schema/`)
   - `LogicalField`: Primary, variants, and search/value bindings;
     `FieldType` describes one physical representation
   - `ResolvedFieldHandle`: Logical owner, role, descriptor, and owned logical/physical
     names; dynamic roots reference immutable template prototypes
   - `Schema`: Separate logical input, operation-based request, and physical lookup;
     authored source stays sparse, resolved HTTP view exposes effective settings
     and introduction/segment generations for conservative coverage
   - `api/settings_merge.cpp`: Member merge and JSON Pointer removal for named
     search settings. The schema stores encoded lists for request-local decoding.
   - `FieldSignature`: Effective properties for schema introduction history and
     the resolved view; immutable `SchemaInfo` files persist authored definitions
     and structured introduction versions
   - `SchemaBinding`: Tenant scope, shared name and major/minor/local/epoch version;
     manifests reference a schema file, segments record historical bindings
   - `SchemaCache`: Node-wide weak cache by location/version; snapshots and readers
     share parsed schemas and their tenant memory charge
   - `FieldTypeRegistry`: plugin field types (`FieldDef.plugin_type`). A type's
     outputs compile as variants of the field (`<field>__<label>`, flagged
     `PLUGIN_OUTPUT` with their access); `PluginSplitHandler` hands each value to
     the type and indexes the outputs; `PluginProjection.cpp` retrieves the field.
     `Schema::pluginIdentities` records the definitions a field's data was written
     with (see docs/dev/plugins.md#field-types)
   - Analysis (`src/luxir/analysis/`): `AnalysisRegistry` (name -> maker for tokenizers,
     token filters, char filters, plus named analyzers) is the only path from an authored
     `AnalyzerDef` to stages; its constructor seeds built-ins, plugins add
     more before the registry freezes. `Analyzer::compile` expands a named analyzer into
     its definition (the canonical JSON, and so segment metadata, never names the preset)
     and builds an immutable plan; `createChain` instantiates a per-thread `TokenChain`
     (char filters, tokenizer, token filters). All callers feed text through
     `TokenChain::setValue`, which runs the char filters; `sourceOffset` maps token offsets back.
     `PositionCheckpoints` / `FieldTokenStream`: packed position spans and grid anchors
     that `FullTextHandler` writes as `_checkpoints_<field>` for eligible stored text,
     a lookup of the byte range around a position, and a token stream over all
     values or one such range, with source offsets.

9. **Plugins** (`src/luxir/plugin/`, `cmake/LuxirPlugins.cmake`)
   - `Plugin` / `PluginRegistry` / `Registries`: compiled-in extensions registered once by
     `initPlugins()` at startup, then frozen. Plugins are CMake targets added with
     `luxir_add_plugin` and selected at build time via `LUXIR_PLUGIN_DIRS`.
   - Extension registries: `QueryRegistry` (`src/luxir/query/`, the `plugin` Query arm),
     `SearchOpRegistry` (`src/luxir/search/`, the `plugin` SearchOp arm) and
     `HttpRouteRegistry` (`src/luxir/server/`); `ParamReader` reads plugin arm params.
   - See [plugins.md](plugins.md).

## Data Organization

- **Collection**: Logical document group with schema; its storage is a sequence of
  incarnations (identities), one active in the tenant catalog
- **Shard**: Physical collection partition, consists of a single **Index**
- **Segment**: Immutable index unit
  - Flush records the pinned schema binding; merge records the oldest input
    version, preserving the no-backfill contract. Historical segment bindings
    do not require opening old schema definitions

## Request Flow

**Search**: gRPC/HTTP Request -> SearchEngine -> Query Parsing -> Weight Creation -> Per-Segment Plan Resolution and Execution -> Result Collection -> Response

**Indexing**: gRPC/HTTP Request -> UpdateAdmission -> IndexWriter -> Document Processing (Inverter) -> Segment Writing -> optional Commit

HTTP update bodies are not decoded on the connection's I/O shard thread. A
buffered JSON body is decoded in the index-arena task that submits it. An
NDJSON stream is only framed on the shard: records that may be control
records (`{}` or a first key shaped `"_name_"`) are decoded there, in stream
order, and document records stay where the body was read: `NdjsonFramer`
reads the body straight into chunks and returns views, and the batch
(`HttpStreamBatchState::records`) holds the chunks until it has decoded them. `StreamingUpdateMessage::handle` decodes
them on the update graph's process node, after `startUpdateNode` has fixed
the batch's update version, so batches of one connection decode in parallel.

## Key Design Patterns

- TBB flow graph for asynchronous indexing pipeline
- Custom memory pools (`MemPool`) for efficient single-threaded allocation that can be rolled back
- For multi-thread safe arena allocation with destructor support, use protobuf's Arena
- Parallel processing with work-stealing
- Streaming APIs for large result sets

## Proto Files

Protocol buffer definitions are in `protos/`:

- [luxir.proto](../../protos/luxir.proto): Public service definitions only
- [luxir_types.proto](../../protos/luxir_types.proto): Public request, response, and value definitions
- [luxir_index.proto](../../protos/luxir_index.proto): Internal on-disk commit manifest, excluded from gRPC reflection

The public and internal wire structs are handwritten in `src/luxir/api/`.
hpp-proto generates their binary and JSON metadata into the build directory.
