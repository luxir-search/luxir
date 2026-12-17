// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "VectorIndexBuilder.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "EMeans.h"
#include "MergeReservations.h"
#include "MergeCostModel.h"
#include "luxir/util/thread.h"

#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/MetricType.h>
#include <faiss/index_io.h>
#include <faiss/impl/io.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/utils/distances.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include <omp.h>

#include "luxir/util/Signal.h"
#include "luxir/reader/VectorAuxReader.h"
#include "luxir/reader/VectorReader.h"
#include "luxir/store/InputStream.h"
#include "luxir/store/OutputStream.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/log.h"

namespace luxir {

namespace {

constexpr int64_t MIN_TRAINING_POINTS_PER_CENTROID = 39;

float amplitudeUp(double value) {
  if (!std::isfinite(value) || value < 0 || value > std::numeric_limits<float>::max()) {
    throw std::runtime_error("VectorIndexBuilder: invalid RaBitQ amplitude");
  }
  float result = (float)value;
  return result < value ? std::nextafter(result, INFINITY) : result;
}

// RaBitQ's sign-code error scale before its confidence constant:
// ||r|| * tan(angle(r, sign code)) / sqrt(d - 1), doubled for L2. absSum is the
// L1 norm of r. FAISS's f_error is this times 1.9, but zero once absSum is below
// 2 * FLT_EPSILON, which is not negligible for small-magnitude data.
double signSigma1(double norm2, double absSum, int32_t dims, faiss::MetricType metric) {
  if (absSum <= 0) return 0;
  double tan2 = std::max(0.0, norm2 * dims / (absSum * absSum) - 1);
  return (metric == faiss::METRIC_L2 ? 2 : 1) * std::sqrt(norm2 * tan2 / std::max(1, dims - 1));
}

float multiBitAmplitude(const float* x, const float* centroid, const uint8_t* code,
                        int32_t dims, int32_t bits, faiss::MetricType metric) {
  using namespace faiss::rabitq_utils;
  int32_t extraBits = bits - 1;
  const uint8_t* extra = code + (dims + 7) / 8 + sizeof(SignBitFactorsWithError);
  ExtraBitsFactors full;
  std::memcpy(&full, extra + ((size_t)dims * extraBits + 7) / 8, sizeof(full));
  double scale = metric == faiss::METRIC_L2 ? -0.5 * full.f_rescale_ex : full.f_rescale_ex;
  double error2 = 0;
  for (int32_t i = 0; i < dims; i++) {
    unsigned magnitude = 0;
    for (int32_t b = 0; b < extraBits; b++) {
      size_t pos = (size_t)i * extraBits + b;
      magnitude |= ((extra[pos / 8] >> (pos % 8)) & 1) << b;
    }
    unsigned sign = (code[i / 8] >> (i % 8)) & 1;
    double quantized = magnitude + (sign << extraBits) - ((1 << extraBits) - 0.5);
    double error = scale * quantized - ((double)x[i] - centroid[i]);
    error2 += error * error;
  }
  return amplitudeUp((metric == faiss::METRIC_L2 ? 2 : 1)
                      * std::sqrt(error2 / std::max(1, dims - 1)));
}

// Adapter from faiss::IOWriter to luxir::OutputStream.
class FaissOutAdapter : public faiss::IOWriter {
public:
  OutputStream& out;
  explicit FaissOutAdapter(OutputStream& o) : out(o) {}
  size_t operator()(const void* ptr, size_t size, size_t nitems) override {
    out.write(ptr, size * nitems);
    return nitems;
  }
};

// Swaps an empty set of inverted lists into an IVF index for the duration of
// faiss::write_index, so the serialized blob carries only the index "header"
// (params + coarse quantizer + PQ codebooks); the list payloads are written
// separately in Luxir's own layout (VectorAuxListsFooter) and served
// zero-copy from the mmapped file by MmapInvertedLists at read time.  RAII:
// the real lists pointer is restored even if write_index throws (the index
// must never own the stack-resident empty lists).
struct EmptyInvlistsSwap {
  faiss::IndexIVF& ivf;
  faiss::InvertedLists* saved;
  faiss::ArrayInvertedLists empty;

  explicit EmptyInvlistsSwap(faiss::IndexIVF& ivf)
    : ivf(ivf), saved(ivf.invlists), empty(ivf.nlist, ivf.code_size) {
    ivf.invlists = &empty;
  }
  ~EmptyInvlistsSwap() { ivf.invlists = saved; }
};

faiss::MetricType toFaissMetric(VectorFieldType::Metric m) {
  switch (m) {
    case VectorFieldType::METRIC_L2: return faiss::METRIC_L2;
    case VectorFieldType::METRIC_IP: return faiss::METRIC_INNER_PRODUCT;
    // Cosine = IP on L2-normalized vectors.  buildField copies + normalizes
    // each segment's vectors before encoding.
    case VectorFieldType::METRIC_COSINE: return faiss::METRIC_INNER_PRODUCT;
    default:
      throw std::runtime_error("VectorIndexBuilder: unsupported metric");
  }
}

int32_t chooseIvfNList(int32_t configured, int64_t ntotal) {
  if (configured > 0) return (int32_t)std::min<int64_t>(configured, ntotal);
  return defaultIvfNList(ntotal);
}

int32_t choosePqM(int32_t configured, int32_t dims) {
  if (configured > 0) {
    // The schema validates authored settings; keep this check for
    // programmatically constructed field types too.
    if (dims % configured != 0) {
      throw std::runtime_error(fmt::format(
        "VectorIndexBuilder: IVF+PQ M={} does not divide dims={}", configured, dims));
    }
    return configured;
  }

  // One code byte per 8 dims above 256 dims, for every metric. L2's resident
  // precomputed table is bounded when the overlay is opened, not by capping m.
  int32_t cap = std::max(32, dims / 8);
  int32_t maxM = std::min(cap, dims);
  for (int32_t m = maxM; m >= 1; m--) {
    if (dims % m == 0 && dims / m >= 4) return m;
  }
  for (int32_t m = maxM; m >= 1; m--) {
    if (dims % m == 0) {
      if (m == 1) {
        LOG_WARN("VectorIndexBuilder: IVF+PQ dims={} has no divisor > 1; using M=1", dims);
      }
      return m;
    }
  }
  throw std::runtime_error("VectorIndexBuilder: vector dims must be positive");
}

bool shouldNormalizeForFaiss(const VectorFieldType& ft) {
  return ft.metric_ == VectorFieldType::METRIC_COSINE && !ft.normalized_ && !ft.normalizeOnWrite_;
}

// Whether the vectors a segment feeds to FAISS need L2 normalization: cosine
// over a raw column, or over a quantized column (a quantized unit vector is
// only approximately unit length).
bool normalizeSegmentForFaiss(const VectorFieldType& ft, VectorEncoding encoding) {
  return shouldNormalizeForFaiss(ft)
      || (ft.metric_ == VectorFieldType::METRIC_COSINE && encoding != VectorEncoding::F32);
}

// Minimum rows per build task: FAISS routes a batch to BLAS only from
// distance_compute_blas_threshold floats, so a smaller slice would run its
// scalar kernels instead of a GEMM.
int64_t buildMinRowsPerTask(int32_t dims) {
  if (VectorIndexBuilder::ivfBuildMinRowsPerTask > 0) return VectorIndexBuilder::ivfBuildMinRowsPerTask;
  return ((int64_t)faiss::distance_compute_blas_threshold + dims - 1) / std::max(1, dims);
}

// Runs fn(begin, end) over the rows [0, n) in TBB tasks of the current arena,
// each at least minRows rows, up to four per compute slot for balance; fewer
// than two tasks' worth of rows runs inline.  OpenBLAS is serial, so GEMM
// parallelism comes from these tasks. FAISS OpenMP is pinned to one thread
// by the arena observer. The caller is isolated: while it waits it must not
// pick up an unrelated merge or flush.
template <typename Fn>
void forRowPartitions(int64_t n, int64_t minRows, Fn fn) {
  auto* readScope = currentReadScope();
  int64_t width = computeWidth(oneapi::tbb::this_task_arena::max_concurrency());
  int64_t tasks = std::min(n / std::max<int64_t>(1, minRows), width * 4);
  if (tasks <= 1) {
    withReadScope(readScope, [&] { fn((int64_t)0, n); });
    return;
  }
  oneapi::tbb::this_task_arena::isolate([&] {
    oneapi::tbb::parallel_for((int64_t)0, tasks, [&, readScope](int64_t task) {
      ReadFrameBinding binding(ReadFrame::independent(readScope));
      int64_t begin = n * task / tasks;
      int64_t end = n * (task + 1) / tasks;
      fn(begin, end);
    });
  });
}

// Coarse quantizer whose batch searches split their rows across TBB tasks.
// Installed as the IVF's actual quantizer (not only its clustering_index) it
// covers k-means and residual-training assignment. FAISS serializes it by
// dynamic_cast to IndexFlat, so readers open a plain IndexFlat.
class PartitionedFlatQuantizer final : public faiss::IndexFlat {
  int64_t minRows;
public:
  PartitionedFlatQuantizer(int32_t dims, faiss::MetricType metric, int64_t minRows)
      : faiss::IndexFlat(dims, metric), minRows(minRows) {}

  void search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
              faiss::idx_t* labels, const faiss::SearchParameters* params = nullptr) const override {
    forRowPartitions(n, minRows, [&](int64_t begin, int64_t end) {
      faiss::IndexFlat::search(end - begin, x + begin * d, k,
                               distances + begin * k, labels + begin * k, params);
    });
  }
};

// Each sub-quantizer trains independently, exactly as ProductQuantizer's
// Train_default path. FAISS writes this subclass as a plain IndexIVFPQ.
class PartitionedIVFPQ final : public faiss::IndexIVFPQ {
public:
  using faiss::IndexIVFPQ::IndexIVFPQ;

  void train_encoder(faiss::idx_t n, const float* x, const faiss::idx_t*) override {
    assert(pq.train_type == faiss::ProductQuantizer::Train_default);
    assert(pq.assign_index == nullptr);
    assert(!do_polysemous_training && polysemous_training == nullptr);
    oneapi::tbb::this_task_arena::isolate([&] {
      oneapi::tbb::parallel_for((size_t)0, pq.M, [&](size_t m) {
        std::vector<float> slice((size_t)n * pq.dsub);
        for (faiss::idx_t j = 0; j < n; j++) {
          std::memcpy(slice.data() + j * pq.dsub, x + j * d + m * pq.dsub,
                      pq.dsub * sizeof(float));
        }
        faiss::Clustering clus((int)pq.dsub, (int)pq.ksub, pq.cp);
        if (pq.verbose) clus.verbose = true;
        faiss::IndexFlatL2 flat((int)pq.dsub);
        clus.train(n, slice.data(), flat);
        pq.set_params(clus.centroids.data(), m);
      });
    });
    if (by_residual) precompute_table();
  }
};

void appendTrainingVectors(std::vector<float>& sample, int64_t sampleCap,
                           int64_t& nextSampleOrd,
                           int64_t ntotal,
                           int64_t segmentGlobalStart,
                           PostingsReader& reader, const DecodedFieldRecord& field,
                           int32_t dims,
                           bool normalizeForFaiss) {
  ColumnRange values;
  values.bind(reader.core().part(field.bytesColumn()->values, PartKind::VECTORS));
  auto encoding = VectorReader::encodingOf(field);
  int stride = field.bytesStride();
  int64_t numVectors = field.numValues;
  int64_t segmentGlobalEnd = segmentGlobalStart + numVectors;
  while (nextSampleOrd < sampleCap) {
    int64_t targetGlobal = (nextSampleOrd * ntotal) / sampleCap;
    if (targetGlobal >= segmentGlobalEnd) break;
    if (targetGlobal >= segmentGlobalStart) {
      size_t old = sample.size();
      sample.resize(old + (size_t)dims);
      auto row = values.read((targetGlobal - segmentGlobalStart) * stride, stride);
      vcodec::decode(encoding, row.data(), dims, sample.data() + old);
      if (normalizeForFaiss) faiss::fvec_renorm_L2((size_t)dims, 1, sample.data() + old);
    }
    nextSampleOrd++;
  }
}

template <typename Fn>
bool forEachVectorSegment(std::span<const VectorIndexBuilder::SegInput> segments,
                          std::string_view fieldName,
                          int32_t& dims,
                          Fn fn) {
  for (const auto& seg : segments) {
    auto& pr = *seg.postingsReader;
    auto* info = pr.fieldInfo(fieldName);
    if (!info || !info->bytesColumn() || FieldType::storage(info->type) != FieldType::Storage::VECTOR) continue;

    int32_t segDims = VectorReader::dimensionsOf(*info, info->bytesStride());
    if (segDims <= 0) continue;
    if (dims == 0) {
      dims = segDims;
    } else if (dims != segDims) {
      throw std::runtime_error(fmt::format(
        "VectorIndexBuilder: dims mismatch in field {} (expected {}, segment s{} has {})",
        fieldName, dims, Postings::segmentKey(seg.segId, seg.creatorEpoch), segDims));
    }

    if (!fn(pr, *info)) return false;
  }
  return true;
}

} // namespace

bool VectorIndexBuilder::buildFaissAuxIndexes = true;
// PQ trains 2^bits centroids per sub-quantizer: FAISS wants 39 points per
// centroid, so 8-bit PQ needs ~10k vectors before its codebooks mean much.
int64_t VectorIndexBuilder::ivfPqMinTrainingVectors =
    MIN_TRAINING_POINTS_PER_CENTROID * 256;
// RaBitQ trains no codebook, only the IVF centroids (nlist = sqrt(N) by
// default, so 39 points per centroid holds from N ~ 1.5k).  Training is not
// what binds: below ~8k vectors the exact column scan measured faster than an
// IVF+RaBitQ probe plus rescore at 128 and 768 dims, and it is exact (see
// docs/design/vector-search.md).
int64_t VectorIndexBuilder::ivfRaBitQMinTrainingVectors = 8192;
int64_t VectorIndexBuilder::ivfBuildThresholdScanCost = 1'000'000;
std::atomic<int64_t> VectorIndexBuilder::ivfBuildCountForTests{0};
std::atomic<int64_t> VectorIndexBuilder::ivfMergeBuildCountForTests{0};
int64_t VectorIndexBuilder::ivfTrainingPointsPerCentroid = 100;
VectorIndexBuilder::Trainer VectorIndexBuilder::ivfTrainer = VectorIndexBuilder::Trainer::EMEANS;
double VectorIndexBuilder::ivfEMeansEpochs = 7;
int32_t VectorIndexBuilder::ivfTrainingIterations = 10;
int32_t VectorIndexBuilder::ivfTrainingSeed = 1234;
size_t VectorIndexBuilder::ivfTrainingSampleMaxBytes = (size_t)2560 * 1024 * 1024;
std::atomic<int64_t> VectorIndexBuilder::ivfLastTrainingVectorsForTests{0};
size_t VectorIndexBuilder::ivfAddChunkBytes = 16 * 1024 * 1024;
int64_t VectorIndexBuilder::ivfBuildMinRowsPerTask = 0;

std::unique_ptr<faiss::IndexFlat> VectorIndexBuilder::newCoarseQuantizer(
    int32_t dims, faiss::MetricType metric) {
  return std::make_unique<PartitionedFlatQuantizer>(dims, metric, buildMinRowsPerTask(dims));
}

float VectorIndexBuilder::finishRaBitQCode(const float* x, const float* centroid, uint8_t* code,
                                           int32_t dims, int32_t bits, faiss::MetricType metric) {
  using namespace faiss::rabitq_utils;
  // Keep the norm and L1 reductions in double: their ratio is near one for
  // nearly exact sign reconstructions, especially D=1.
  double norm2 = 0, absSum = 0;
  for (int32_t i = 0; i < dims; i++) {
    double r = (double)x[i] - centroid[i];
    norm2 += r * r;
    absSum += std::abs(r);
  }
  // Own the sign factors at every scale: FAISS's small-norm guards lose
  // residual length in dp_multiplier and can zero a nonzero error scale.
  uint8_t* factors = code + (dims + 7) / 8;
  float multiplier = absSum > 0 ? (float)(norm2 * std::sqrt((double)dims) / absSum) : 0;
  std::memcpy(factors + offsetof(SignBitFactors, dp_multiplier), &multiplier, sizeof(multiplier));
  double sigma1 = signSigma1(norm2, absSum, dims, metric);
  if (bits > 1) {
    float fError = amplitudeUp(sigma1 * 1.9);
    std::memcpy(factors + RABITQ_F_ERROR_OFFSET, &fError, sizeof(fError));
  }
  return bits == 1 ? amplitudeUp(sigma1) : multiBitAmplitude(x, centroid, code, dims, bits, metric);
}

bool VectorIndexBuilder::selectorMatches(const std::vector<std::string>& selectors,
                                         std::string_view name) {
  for (const auto& s : selectors) {
    if (s == "*") return true;
    if (s == name) return true;
  }
  return false;
}

std::vector<std::pair<std::string, const VectorFieldType*>>
VectorIndexBuilder::collectEligibleFields() {
  // Collect field names typed VECTOR from every segment.
  std::unordered_set<std::string> seen;
  for (auto& seg : segments_) {
    auto& reader = *seg.postingsReader;
    for (int32_t ordinal = 0; ordinal < reader.numFields(); ++ordinal) {
      auto header = reader.fieldHeader(ordinal);
      if (header.parts.has(FieldPart::COLUMN) && header.type == FieldType::VECTOR) {
        seen.emplace(std::string_view(header.name));
      }
    }
  }

  std::vector<std::pair<std::string, const VectorFieldType*>> out;
  out.reserve(seen.size());
  for (const auto& name : seen) {
    auto* ft = schema_.getFieldTypePtr(name);
    if (ft == nullptr || ft->type() != FieldType::VECTOR) continue;
    auto* vft = (const VectorFieldType*)ft;
    if (!vft->annIndexable()) continue;
    // Multi-valued vectors are indexed too: every value is added to FAISS, and the
    // query layer maps each FAISS id back to its owning doc via the valueRank->docId
    // column (StrColReader::ownerIndex).
    out.emplace_back(name, vft);
  }
  // Sort for stable AuxIndexInfo ordering across rebuilds (eases diffs/tests).
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  return out;
}

std::vector<AuxInfo>
VectorIndexBuilder::build(const std::vector<std::string>& selectors,
                          const boost::unordered_flat_set<std::string>& skipNames,
                          std::vector<std::string>& outFilesToSync,
                          BuildSite buildSite) {
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  std::vector<AuxInfo> result;
  if (selectors.empty()) return result;
  if (!buildFaissAuxIndexes) {
    LOG_TRACE("VectorIndexBuilder: vector aux build disabled; flat kNN uses column scan");
    return result;
  }

  auto eligible = collectEligibleFields();
  for (const auto& [fieldName, vft] : eligible) {
    std::string auxName(NAME_PREFIX);
    auxName.append(fieldName);
    if (!selectorMatches(selectors, auxName)) continue;
    if (skipNames.contains(auxName)) {
      // Caller has a still-valid carried entry; rebuild would be wasted work.
      LOG_TRACE("VectorIndexBuilder: {} already up-to-date; skipping rebuild", auxName);
      continue;
    }

    LOG_TRACE("VectorIndexBuilder: building {} (metric={}, dims_pinned={})",
             auxName, (int)vft->metric_, vft->storedDims());
    auto info = buildIvfField(fieldName, *vft, outFilesToSync, buildSite);
    if (info) {
      result.emplace_back(std::move(*info));
    }
  }
  return result;
}

std::vector<std::string>
VectorIndexBuilder::matchingOverlayNames(const std::vector<std::string>& selectors) {
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  std::vector<std::string> out;
  if (selectors.empty()) return out;

  auto eligible = collectEligibleFields();
  out.reserve(eligible.size());
  for (const auto& [fieldName, vft] : eligible) {
    unused(vft);
    std::string auxName(NAME_PREFIX);
    auxName.append(fieldName);
    if (selectorMatches(selectors, auxName)) {
      out.push_back(std::move(auxName));
    }
  }
  return out;
}

std::optional<AuxInfo>
VectorIndexBuilder::buildIvfField(std::string_view fieldName,
                                  const VectorFieldType& ft,
                                  std::vector<std::string>& outFilesToSync,
                                  BuildSite buildSite) {
  assert(omp_get_max_threads() == 1);
  // Test hook: a listener may throw (or block) to exercise vector
  // build-failure paths.  Args: the field name (std::string_view*) and the
  // build site, so a listener can target a specific field and/or site.
  Signal::emit("vectorBuildField", (void*)&fieldName, (void*)(intptr_t)buildSite);
  const VectorAnnConfig& ann = ft.ann();
  int32_t dims = ft.storedDims();
  faiss::MetricType metric = toFaissMetric(ft.metric_);
  bool rabitq = ann.codec == VectorAnnConfig::RABITQ;
  const char* codecName = rabitq ? "IVF+RaBitQ" : "IVF+PQ";
  int64_t ntotal = 0;

  forEachVectorSegment(segments_, fieldName, dims,
      [&](PostingsReader&, const DecodedFieldRecord& field) {
    ntotal += field.numValues;
    return true;
  });

  if (ntotal == 0) {
    LOG_INFO("VectorIndexBuilder: field {} has no vectors; skipping", fieldName);
    return std::nullopt;
  }
  // The overlay stores list ids (value ranks) as uint32.  Merge admission keeps
  // segments within MAX_SEGMENT_VECTORS, so this is a backstop.
  if (ntotal > MergeCostModel::MAX_SEGMENT_VECTORS) {
    throw std::runtime_error(fmt::format(
      "VectorIndexBuilder: field {} has {} vectors, more than MAX_SEGMENT_VECTORS ({})",
      fieldName, ntotal, MergeCostModel::MAX_SEGMENT_VECTORS));
  }

  int32_t nlist = chooseIvfNList(ann.nlist, ntotal);
  // Training floor.  RaBitQ trains only the IVF centroids; PQ also trains
  // 2^bits centroids per sub-quantizer, which sets its (higher) floor.
  int32_t pqM = 0;
  int32_t pqBits = 0;
  int64_t requiredTraining;
  if (rabitq) {
    requiredTraining = std::max<int64_t>(ivfRaBitQMinTrainingVectors, nlist);
  } else {
    pqBits = std::clamp(ann.pqBits, 1, 8);
    int64_t pqTrainingFloor = MIN_TRAINING_POINTS_PER_CENTROID * ((int64_t)1 << pqBits);
    requiredTraining = std::max<int64_t>(
        std::max<int64_t>(ivfPqMinTrainingVectors, nlist), pqTrainingFloor);
  }
  if (ntotal < requiredTraining) {
    LOG_TRACE("VectorIndexBuilder: field {} has {} vectors, below {} training floor {}; "
              "using flat-over-column fallback",
              fieldName, ntotal, codecName, requiredTraining);
    return std::nullopt;
  }
  int64_t scanCost = ntotal * (int64_t)dims;
  if (scanCost < ivfBuildThresholdScanCost) {
    LOG_TRACE("VectorIndexBuilder: field {} scan cost {} below IVF build threshold {}; "
              "using flat-over-column fallback",
              fieldName, scanCost, ivfBuildThresholdScanCost);
    return std::nullopt;
  }
  if (!rabitq) pqM = choosePqM(ann.pqM, dims);

  // Scale the sample with what it trains: the IVF lists and, for PQ, the
  // codebook entries of each sub-quantizer, which are trained on the same rows.
  size_t bytesPerVec = (size_t)dims * sizeof(float);
  int64_t centroids = std::max<int64_t>(nlist, rabitq ? 0 : (int64_t)1 << pqBits);
  int64_t byteCap = (int64_t)(ivfTrainingSampleMaxBytes / bytesPerVec);
  int64_t sampleCap = std::min<int64_t>(ntotal, std::max<int64_t>(requiredTraining,
      std::min<int64_t>(ivfTrainingPointsPerCentroid * centroids, byteCap)));
  // Builds add pressure but must never wait for RAM on a task worker.
  int64_t minRows = buildMinRowsPerTask(dims);
  int64_t width = computeWidth(oneapi::tbb::this_task_arena::max_concurrency());
  int64_t chunkRows = std::max((int64_t)(ivfAddChunkBytes / bytesPerVec), 4 * width * minRows);
  int32_t rabitqBits = ann.resolvedRabitqBits(dims);
  if (mergeRam) {
    int64_t stride = bytesPerVec;
    int64_t ksub = rabitq ? 0 : 1LL << pqBits;
    int64_t code = rabitq ? (int64_t)faiss::RaBitQuantizer{}.compute_code_size(dims, rabitqBits)
                          : ((int64_t)pqM * pqBits + 7) / 8;
    int64_t chunk = std::min(ntotal, chunkRows);
    int64_t pqRows = std::min(sampleCap, 256 * ksub);
    // The codebooks and list headers persist through serialization. A residual
    // PQ may also retain its full centroid-distance table.
    // Serialization temporarily substitutes an empty pair of list directories.
    int64_t resident = (nlist + ksub) * stride + (int64_t)nlist * 4 * sizeof(std::vector<uint8_t>);
    int64_t precomputed = (int64_t)nlist * pqM * ksub * sizeof(float);
    if (metric == faiss::METRIC_L2 && precomputed <= (int64_t)faiss::precomputed_table_max_bytes)
      resident += precomputed;
    // FAISS allocates the complete BLAS result tile per concurrent flat
    // search, even on a short last batch. Small scalar searches bypass it.
    auto tiles = [&](int64_t rows, int dim, int64_t tasks) -> int64_t {
      if (rows * dim < faiss::distance_compute_blas_threshold) return 0;
      return tasks * sizeof(float) * faiss::distance_compute_blas_query_bs * faiss::distance_compute_blas_database_bs;
    };
    int64_t coarseWorkers = std::clamp(sampleCap / minRows, (int64_t)1, width);
    int64_t coarse = 3LL * nlist * stride + 32 * sampleCap + tiles(sampleCap, dims, coarseWorkers);
    // Residuals, resampling and per-subquantizer training slices coexist.
    int64_t pq = 0;
    if (!rabitq) {
      auto jobs = std::min<int64_t>(width, pqM);
      pq = pqRows * stride * (sampleCap > pqRows ? 2 : 1)
         + jobs * (pqRows * (stride / pqM + 32) + 3 * ksub * stride / pqM)
         + tiles(pqRows, dims / pqM, jobs) + 16 * sampleCap;
    }
    auto train = sampleCap * stride + std::max(coarse, pq);
    // At most one growth allocation per list coexists with its old storage.
    // Charging three times the final list capacity covers geometric growth
    // for codes and idx_t labels, including a single fully skewed list.
    auto lists = 3 * ntotal * (code + (int64_t)sizeof(faiss::idx_t));
    int64_t add = lists + (rabitq ? ntotal * 4 : 0)
        + chunk * (4 * stride + code + 16) + tiles(chunk, dims, std::clamp(chunk / minRows, (int64_t)1, width));
    if (!rabitq && dims / pqM >= 16) add += chunk * pqM * ksub * sizeof(float);
    int64_t need = resident + std::max(train, add) + File::NORMAL_WRITE_BUFFER;
    auto minimum = mergeRam->minimum(mergeRam->workspace, need);
    Signal::emit("mergeOverlayMinimum", &mergeRam->budget, &minimum);
    mergeRam->require(mergeRam->workspace, need, "merge_vector_overlay_budget");
  }
  auto releaseOverlay = scope_guard([&] { if (mergeRam) mergeRam->resize(mergeRam->workspace, 0); });
  auto trainingRam = indexRamBudget && !mergeRam ? indexRamBudget->forceAcquire(sampleCap * (int64_t)bytesPerVec)
                                   : IndexRamBudget::Guard{};
  std::vector<float> training;
  training.reserve((size_t)sampleCap * (size_t)dims);

  int64_t globalStart = 0;
  int64_t nextSampleOrd = 0;
  forEachVectorSegment(segments_, fieldName, dims,
      [&](PostingsReader& reader, const DecodedFieldRecord& field) {
    appendTrainingVectors(training, sampleCap, nextSampleOrd, ntotal,
                          globalStart, reader, field, dims, normalizeSegmentForFaiss(ft, VectorReader::encodingOf(field)));
    globalStart += field.numValues;
    return nextSampleOrd < sampleCap;
  });
  int64_t ntrain = (int64_t)(training.size() / (size_t)dims);
  ivfLastTrainingVectorsForTests.store(ntrain, std::memory_order_relaxed);
  if (ntrain < requiredTraining) {
    LOG_TRACE("VectorIndexBuilder: field {} collected only {} training vectors; "
              "using flat-over-column fallback",
              fieldName, ntrain);
    return std::nullopt;
  }

  // RaBitQ's error bound assumes the codes are taken in a randomly rotated
  // space; FAISS leaves the rotation to the caller ("It is assumed that the
  // Random Matrix Rotation is performed externally", RaBitQuantizer.h).  The
  // rotation is orthonormal, so L2, inner product and cosine (unit vectors
  // stay unit) are preserved and centroid distances stay comparable across
  // segments of either codec.
  std::unique_ptr<VectorRotation> rotation;
  auto quantizer = newCoarseQuantizer(dims, metric);
  std::unique_ptr<faiss::IndexIVF> index;
  if (rabitq) {
    rotation = std::make_unique<VectorRotation>(VectorRotation::FHT_KAC, dims, RABITQ_ROTATION_SEED);
    auto rq = std::make_unique<faiss::IndexIVFRaBitQ>(
        quantizer.get(), (size_t)dims, (size_t)nlist, metric,
        /*own_invlists=*/true, (uint8_t)rabitqBits);
    rq->qb = (uint8_t)std::clamp(ann.rabitqQueryBits, 0, 8);
    index = std::move(rq);
  } else {
    auto pq = std::make_unique<PartitionedIVFPQ>(
        quantizer.get(), (size_t)dims, (size_t)nlist, (size_t)pqM,
        (size_t)pqBits, metric);
    // See min_points_per_centroid below.
    pq->pq.cp.min_points_per_centroid = 1;
    index = std::move(pq);
  }
  quantizer.release();
  index->own_fields = true;

  if (rotation != nullptr) {
    forRowPartitions(ntrain, minRows, [&](int64_t begin, int64_t end) {
      float* rows = training.data() + begin * dims;
      rotation->applyBatch(end - begin, rows, rows);
    });
  }

  LOG_TRACE("VectorIndexBuilder: training {} {} ntotal={} ntrain={} dims={} "
            "nlist={} M={} pqBits={} rabitqBits={}",
            codecName, fieldName, ntotal, ntrain, dims, nlist, pqM, pqBits,
            rabitq ? rabitqBits : 0);
  if (buildSite == BuildSite::MERGE) {
    ivfMergeBuildCountForTests.fetch_add(1, std::memory_order_relaxed);
  } else {
    ivfBuildCountForTests.fetch_add(1, std::memory_order_relaxed);
  }
  // Luxir gates IVF building on its own training-size policy (the
  // *MinTrainingVectors floors), so FAISS's separate under-training
  // heuristic is redundant.  It is the one message FAISS prints
  // unconditionally to stderr during train(); min_points_per_centroid only
  // controls that warning (not the clustering itself), so drop it to 1 on
  // the coarse quantizer (and the PQ, above) to keep that policy decision ours.
  index->cp.min_points_per_centroid = 1;
  index->cp.niter = ivfTrainingIterations;
  index->cp.seed = ivfTrainingSeed;
  if (rabitq) {
    // RaBitQuantizer::train is a no-op. IndexIVF::train would first assign
    // every sample row and allocate an equally large, unused residual copy.
    if (ivfTrainer != Trainer::LLOYD) {
      // e-means lists, spherical for inner product as IndexIVF's k-means is
      // (its constructor sets cp.spherical).  Its workspace is charged with
      // the sample.
      auto& lists = dynamic_cast<faiss::IndexFlat&>(*index->quantizer);
      EMeans::Params params{.epochs = ivfEMeansEpochs, .seed = (uint64_t)ivfTrainingSeed,
                            .spherical = metric == faiss::METRIC_INNER_PRODUCT,
                            .revival = ivfTrainer == Trainer::EMEANS_MASS ? EMeans::Revival::MASS
                                                                          : EMeans::Revival::REMOVAL_COST};
      if (trainingRam) {
        trainingRam.forceResize(trainingRam.size() + EMeans::workspaceBytes(ntrain, nlist, dims, params));
      }
      [[maybe_unused]] auto trained = EMeans::train(ntrain, training.data(), nlist, params, lists);
      lists.is_trained = true;
      LOG_TRACE("VectorIndexBuilder: e-means batch={} alpha0={} splits={} handed over={} reassigned={}",
                trained.recipe.batchSize, trained.recipe.alpha0, trained.splits,
                trained.handedOver, trained.reassigned);
    } else {
      index->train_q1(ntrain, training.data(), index->verbose, metric);
    }
    index->is_trained = true;
  } else {
    // PQ bounds residual training at 256 * ksub rows, but at high dimensions
    // its residual and optional subsample copies still merit a soft charge.
    int64_t pqRows = std::min(ntrain, (int64_t)index->train_encoder_num_vectors());
    int64_t copies = ntrain > pqRows ? 2 : 1;
    if (trainingRam) trainingRam.forceResize(trainingRam.size() + copies * pqRows * (int64_t)bytesPerVec);
    index->train(ntrain, training.data());
  }
  std::vector<float>().swap(training);
  trainingRam.release();

  // Each slice owns its entire row pipeline. Append serially to preserve
  // input order within each inverted list for every codec.
  size_t codeBytes = index->code_size + index->coarse_code_size();
  std::vector<uint8_t> codes;
  std::vector<float> scratch, rotated, decoded;
  int32_t amplitudeCount = rabitq ? 1 : 0;
  if ((uint64_t)ntotal > std::numeric_limits<size_t>::max() / sizeof(float)
                          / std::max(1, amplitudeCount)) {
    throw std::runtime_error("VectorIndexBuilder: amplitude array size overflow");
  }
  std::vector<float> amplitudes((size_t)ntotal * amplitudeCount);
  auto* flat = static_cast<faiss::IndexFlat*>(index->quantizer);
  forEachVectorSegment(segments_, fieldName, dims,
      [&](PostingsReader& reader, const DecodedFieldRecord& field) {
    auto encoding = VectorReader::encodingOf(field);
    bool normalize = normalizeSegmentForFaiss(ft, encoding);
    auto part = reader.core().part(field.bytesColumn()->values, PartKind::VECTORS);
    ColumnRange values;
    values.bind(part);
    auto stride = field.bytesStride();
    bool decode = encoding != VectorEncoding::F32 || !part.directlyMapped();
    int64_t capacity = std::min(chunkRows, field.numValues);
    if (decode) decoded.resize((size_t)capacity * dims);
    codes.resize((size_t)capacity * codeBytes);
    if (normalize) scratch.resize((size_t)capacity * dims);
    if (rotation) rotated.resize((size_t)capacity * dims);
    for (int64_t off = 0; off < field.numValues; off += chunkRows) {
      int64_t n = std::min(chunkRows, field.numValues - off);
      const float* base;
      if (decode) {
        // Keep the FAISS compute batch independent of managed-cache capacity.
        // Each storage window can be evicted before reading its successor.
        auto pageRows = std::max(1, (64 << 10) / stride);
        for (int64_t row = 0; row < n;) {
          int64_t count = std::min<int64_t>(n - row, pageRows);
          auto bytes = values.read((off + row) * stride, count * stride);
          auto* out = decoded.data() + row * dims;
          if (encoding == VectorEncoding::F32) std::memcpy(out, bytes.data(), bytes.size());
          else for (int64_t i = 0; i < count; ++i)
            vcodec::decode(encoding, bytes.data() + i * stride, dims, out + i * dims);
          row += count;
        }
        base = decoded.data();
      } else {
        base = (const float*)values.read(off * stride, n * stride).data();
      }
      forRowPartitions(n, minRows, [&](int64_t begin, int64_t end) {
        int64_t count = end - begin;
        const float* x = base + begin * dims;
        if (normalize) {
          float* dest = scratch.data() + begin * dims;
          std::memcpy(dest, x, (size_t)count * bytesPerVec);
          faiss::fvec_renorm_L2((size_t)dims, (size_t)count, dest);
          x = dest;
        }
        if (rotation) {
          float* dest = rotated.data() + begin * dims;
          rotation->applyBatch(count, x, dest);
          x = dest;
        }
        std::vector<faiss::idx_t> listNos((size_t)count);
        std::vector<float> distances((size_t)count);
        flat->faiss::IndexFlat::search(count, x, 1, distances.data(), listNos.data());
        // Bounded input elements keep every distance finite, so each row gets a list.
        assert(std::none_of(listNos.begin(), listNos.end(), [](faiss::idx_t l) { return l < 0; }));
        index->encode_vectors(count, x, listNos.data(),
                              codes.data() + (size_t)begin * codeBytes, /*include_listnos=*/true);
        if (rabitq) {
          for (int64_t row = 0; row < count; row++) {
            amplitudes[(size_t)(index->ntotal + begin + row)] = finishRaBitQCode(
                x + row * dims, flat->get_xb() + listNos[row] * dims,
                codes.data() + (size_t)(begin + row) * codeBytes + index->coarse_code_size(),
                dims, rabitqBits, metric);
          }
        }
      });
      index->add_sa_codes(n, codes.data(), nullptr);
    }
    return true;
  });

  if (index->ntotal != ntotal) {
    throw std::runtime_error(fmt::format(
      "VectorIndexBuilder: {} ntotal mismatch for field {} (expected {}, built {})",
      codecName, fieldName, ntotal, index->ntotal));
  }

  std::string auxName(NAME_PREFIX);
  auxName.append(fieldName);
  // Per-segment overlay naming: production builds always run with exactly one
  // segment (the milestone-1 minimum slice).  A future group-spanning index
  // (n:m segment:index) would use index-level aux naming instead.
  assert(segments_.size() == 1);
  std::string faissFile = Postings::getSegmentOverlayFileName(
      segments_.front().segId, auxName, overlayGen_, 0, segments_.front().creatorEpoch, writerEpoch_);
  outFilesToSync.push_back(faissFile);

  FileDescriptor descriptor;
  {
    auto file = dir_.createFile(faissFile);
    OutputStream os;
    os.setFile(&*file);
    FaissOutAdapter adapter(os);
    int64_t faissHeaderBytes;
    {
      EmptyInvlistsSwap swap(*index);
      faiss::write_index(index.get(), &adapter);
      faissHeaderBytes = (int64_t)os.size();
    }

    // List payloads in the layout VectorAuxListsFooter documents: sizes, ids,
    // codes, amplitudes, footer. Sections land 8-aligned in the file so the
    // reader's in-memory view can be indexed directly. Ids are value ranks
    // below ntotal (checked against MAX_SEGMENT_VECTORS above), narrowed to uint32.
    os.align(8);
    const faiss::InvertedLists& lists = *index->invlists;
    for (size_t i = 0; i < lists.nlist; i++) {
      os.writeLong((int64_t)lists.list_size(i));
    }
    {
      std::array<uint32_t, 4096> buffer;
      for (size_t i = 0; i < lists.nlist; i++) {
        size_t sz = lists.list_size(i);
        if (sz == 0) continue;
        faiss::InvertedLists::ScopedIds ids(&lists, i);
        for (size_t off = 0; off < sz; off += buffer.size()) {
          size_t count = std::min(buffer.size(), sz - off);
          for (size_t row = 0; row < count; row++) {
            assert(ids[off + row] >= 0 && ids[off + row] < ntotal);
            buffer[row] = (uint32_t)ids[off + row];
          }
          os.write(buffer.data(), count * sizeof(uint32_t));
        }
      }
    }
    os.align(8);
    for (size_t i = 0; i < lists.nlist; i++) {
      size_t sz = lists.list_size(i);
      if (sz == 0) continue;
      faiss::InvertedLists::ScopedCodes codes(&lists, i);
      os.write(codes.get(), sz * lists.code_size);
    }
    os.align(8);
    if (!amplitudes.empty()) {
      // Encode in value-rank order, serialize beside each code's list position.
      std::array<float, 4096> buffer;
      for (size_t i = 0; i < lists.nlist; i++) {
        faiss::InvertedLists::ScopedIds ids(&lists, i);
        for (size_t off = 0; off < lists.list_size(i); off += buffer.size()) {
          size_t count = std::min(buffer.size(), lists.list_size(i) - off);
          for (size_t row = 0; row < count; row++) buffer[row] = amplitudes[ids[off + row]];
          os.write(buffer.data(), count * sizeof(float));
        }
      }
    }
    os.align(8);
    VectorAuxListsFooter footer;
    footer.faissHeaderBytes = faissHeaderBytes;
    footer.nlist = (int64_t)lists.nlist;
    footer.codeSize = (int64_t)lists.code_size;
    footer.ntotal = ntotal;
    footer.amplitudeCount = amplitudeCount;
    footer.version = VectorAuxListsFooter::VERSION;
    footer.magic = VectorAuxListsFooter::MAGIC;
    os.write(&footer, sizeof(footer));
    os.close();
    dir_.finishFile(*file);
    descriptor = file->descriptor();
  }

  AuxInfo info;
  info.kind = std::string(KIND);
  info.field = std::string(fieldName);
  info.name = std::move(auxName);
  info.gen = overlayGen_;
  info.files.push_back(std::move(descriptor));
  {
    VectorAuxMeta meta;
    meta.dims = dims;
    meta.metric = (int32_t)ft.metric_;
    meta.cosineNormalizeColumnOnRescore = shouldNormalizeForFaiss(ft) ? 1 : 0;
    meta.engine = rabitq ? VectorAuxMeta::ENGINE_IVFRABITQ : VectorAuxMeta::ENGINE_IVFPQ;
    meta.nlist = nlist;
    meta.pqM = pqM;
    meta.pqBits = pqBits;
    meta.rabitqBits = rabitq ? rabitqBits : 0;
    meta.rotationKind = rabitq ? VectorRotation::FHT_KAC : 0;
    meta.rotationSeed = rabitq ? RABITQ_ROTATION_SEED : 0;
    std::string bytes = meta.toBytes();
    info.opaque_meta.assign((const std::byte*)bytes.data(),
                            (const std::byte*)bytes.data() + bytes.size());
  }

  LOG_TRACE("VectorIndexBuilder: built {} {} ntotal={} dims={} metric={} "
            "nlist={} codeSize={} file={}",
            codecName, info.name, index->ntotal, dims, (int)ft.metric_,
            nlist, index->code_size, faissFile);

  return info;
}

} // namespace luxir
