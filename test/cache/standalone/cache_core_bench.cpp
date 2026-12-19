// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Standalone measurement of the production cache core through the CacheCore seam: the hot and cold
// workload of the pin protocol harness (storage-iface-harness-2026-11-28.md), with the virtual calls,
// a pin account per request and an allocation account, against a plain mmap of the same file.
// Built by build.sh, on its own: it has its own main and is not part of the luxir test binary.
//
// The data file holds, in every 8-byte word, that word's own file offset, so every read is checked.
//   cache_core_bench key=value ...     (see Config below)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>
#include "TestSupport.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/cache/PinPath.h"
#include "luxir/store/cache/RangeCache.h"

using namespace luxir;
using namespace luxir::cache;
using luxir::cachetest::CapAllocation;

namespace {

[[noreturn]] void fail(const std::string& what) {
  std::fprintf(stderr, "cache_core_bench: %s\n", what.c_str());
  std::exit(2);
}

double nsPerTick = 1;
inline uint64_t ticks() { return __rdtsc(); }
inline uint64_t toNs(uint64_t t) { return (uint64_t)((double)t * nsPerTick); }
inline uint64_t nowNs() { return toNs(ticks()); }
void calibrate() {
  auto wall = std::chrono::steady_clock::now();
  uint64_t start = ticks();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  uint64_t end = ticks();
  double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wall).count();
  nsPerTick = ns / (double)(end - start);
}

struct Rng {
  uint64_t s;
  uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1DULL; }
  uint64_t below(uint64_t n) { return (uint64_t)(((unsigned __int128)next() * n) >> 64); }
};
inline uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }

// Log-linear histogram of nanoseconds: 16 sub-buckets per power of two.
struct Hist {
  static constexpr int N = 64 + 36 * 16;
  uint64_t b[N] = {};
  uint64_t n = 0, sum = 0, mx = 0;
  static int idx(uint64_t v) {
    if (v < 64) return (int)v;
    int e = 63 - __builtin_clzll(v);
    int i = 64 + (e - 6) * 16 + (int)((v >> (e - 4)) & 15);
    return i < N ? i : N - 1;
  }
  static uint64_t lower(int i) {
    if (i < 64) return (uint64_t)i;
    int e = (i - 64) / 16 + 6, sub = (i - 64) % 16;
    return (uint64_t)(16 + sub) << (e - 4);
  }
  void add(uint64_t ns) { b[idx(ns)]++; n++; sum += ns; if (ns > mx) mx = ns; }
  void merge(const Hist& o) { for (int i = 0; i < N; i++) b[i] += o.b[i]; n += o.n; sum += o.sum; mx = std::max(mx, o.mx); }
  uint64_t pct(double p) const {
    if (!n) return 0;
    uint64_t want = (uint64_t)(p * (double)n), seen = 0;
    for (int i = 0; i < N; i++) { seen += b[i]; if (seen > want) return lower(i); }
    return mx;
  }
  double mean() const { return n ? (double)sum / (double)n : 0; }
  uint64_t over(uint64_t ns) const { uint64_t c = 0; for (int i = idx(ns); i < N; i++) c += b[i]; return c; }
};

struct Config {
  // core: every ask through the virtual CacheCore seam.  inline: hits and pins of resident bytes through
  // the inline path a facade would use, the rest through the seam.  mmap: a shared mapping, no pins.
  std::string variant = "core";
  int account = 1;        // a pin account per request (0: null account, no entitlement accounting)
  int chunkKb = 64;
  double capMb = 2048;
  int hot = 16, cold = 12;
  int ring = 16;          // live ledgers per hot thread
  int parts = 8;          // whole parts per request
  int pieces = 56;        // pieces per request
  int dup = 25;           // percent of asks repeated within the request
  int big = 0;            // number of 1 GiB parts
  double scale = 1;
  int pieceMb = 128;
  double batchMb = 16;    // victims one reclaim pass retires
  double reserveMb = 64;  // headroom the background coordinator keeps
  int agePinned = 8;
  double coldMbps = 0;    // total cold fill rate limit, 0 = none
  int direct = 0;         // O_DIRECT source
  int io = 16;            // read pool threads
  int dropCache = 0;
  double warm0 = 2, warm1 = 2, secs = 10;
  int dataGb = 8;
  int pin = 1;            // pin threads to CPUs as the harness did
  int askTime = 1;        // time each ask (two rdtsc per ask); 0 times only the request's pin phase
  int evict = 1;
  int micro = 0;          // instead of the workload: one thread, per-operation costs with nothing in between
  int workMap = 0;        // a control: pin through the core, but do the work on a plain mmap of the file
  std::string file = "data.bin";
  std::string tag = "";
};

std::atomic<int> phase = 0;  // 0 hot warm-up, 1 cold starts, 2 measure, 3 stop

void pinCpus(int first, int count) {
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int i = 0; i < count; i++) CPU_SET(first + i, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// A request's pin entitlement, as the engine's adapter over its request memory tracker would count it.
struct RequestPins final : PinAccount {
  std::atomic<uint64_t> held = 0;  // Atomic, as the tracker is: a request's tasks may charge concurrently.
  void charge(uint64_t bytes) override { held.fetch_add(bytes, std::memory_order_relaxed); }
  void release(uint64_t bytes) noexcept override { held.fetch_sub(bytes, std::memory_order_relaxed); }
};

struct PartDef {
  uint64_t off, len;
};
struct Layout {
  std::vector<PartDef> parts;   // largest first
  std::vector<PartDef> pieces;  // hot pieces, none crossing a 64 KiB boundary (with slack)
  uint32_t must = 1;            // the first `must` parts are pinned by every request
  uint64_t hotBytes = 0, pieceStart = 0, coldStart = 0;
};

// Identical to the harness, so the two runs ask for the same bytes.
Layout buildLayout(const Config& cfg, uint64_t fsize) {
  Layout L;
  uint64_t off = 1 << 20;
  auto add = [&](uint64_t len, int count) {
    for (int i = 0; i < count; i++) {
      off = ((off + 15) & ~15ull) + 48;
      L.parts.push_back({off, len});
      off += len + 64;
      L.hotBytes += len;
    }
  };
  int n128 = (int)(2 * cfg.scale + 0.5), n16 = (int)(8 * cfg.scale + 0.5), n2 = (int)(32 * cfg.scale + 0.5),
      n256k = (int)(128 * cfg.scale + 0.5);
  add(1ull << 30, cfg.big);
  add(128ull << 20, n128);
  add(16ull << 20, n16);
  add(2ull << 20, n2);
  add(256ull << 10, n256k);
  L.must = (uint32_t)std::max(1, cfg.big + n128);
  L.pieceStart = (off + (1 << 20)) & ~((1ull << 20) - 1);
  uint64_t pieceBytes = (uint64_t)cfg.pieceMb << 20;
  Rng rng{0x1234567887654321ull};
  for (int i = 0; i < 8192; i++) {
    uint64_t block = L.pieceStart + (rng.below(pieceBytes >> 16) << 16);
    uint64_t len = 64 + rng.below(505) * 8;
    uint64_t in = rng.below((65536 - len - 16) / 8) * 8;
    L.pieces.push_back({block + in, len});
  }
  L.coldStart = (L.pieceStart + pieceBytes + (1 << 20)) & ~((1ull << 20) - 1);
  if (L.coldStart + (64ull << 20) > fsize) fail("hot set does not leave a cold region in the data file");
  return L;
}

inline uint64_t workPart(const char* p, uint64_t poff, uint64_t len, uint64_t seed, uint64_t& bad) {
  uint64_t nw = len / 8, idx = seed % nw, acc = 0;
  for (int k = 0; k < 32; k++) {  // dependent loads: the next address comes from the loaded value
    uint64_t v;
    memcpy(&v, p + idx * 8, 8);
    bad += v != poff + idx * 8;
    acc += v;
    idx = (uint64_t)(((unsigned __int128)mix(v + seed) * nw) >> 64);
  }
  uint64_t sw = std::min<uint64_t>(nw, 2048), start = mix(seed) % (nw - sw + 1), sum = 0;
  for (uint64_t k = 0; k < sw; k++) {  // sequential pass
    uint64_t v;
    memcpy(&v, p + (start + k) * 8, 8);
    sum += v;
  }
  bad += sum != sw * (poff + start * 8) + 8 * (sw * (sw - 1) / 2);
  return acc + sum;
}
inline uint64_t workPiece(const char* p, uint64_t poff, uint64_t len, uint64_t& bad) {
  uint64_t nw = len / 8, sum = 0;
  for (uint64_t k = 0; k < nw; k++) {
    uint64_t v;
    memcpy(&v, p + k * 8, 8);
    sum += v;
  }
  bad += sum != nw * poff + 8 * (nw * (nw - 1) / 2);
  return sum;
}

struct HotStats {
  Hist askHit, askRepeat, askBig, askMiss, pin, work, close;
  uint64_t requests = 0, asks = 0, misses = 0, refused = 0, bad = 0, sink = 0;
  int phaseSeen = 0;
};
struct ColdStats {
  Hist miss, hit;
  uint64_t ops = 0, misses = 0, hits = 0, refused = 0, backedOff = 0, fetchBytes = 0, bad = 0;
  int phaseSeen = 0;
};

// What a thread asks through: the production core, or nothing at all.
struct Target {
  CacheCore* core = nullptr;            // Calls go through the seam's virtual functions, as the engine's will.
  std::shared_ptr<FileState> file;
  PinFile* inlineFile = nullptr;        // The inline variant: what the facade would keep beside the file.
  const char* map = nullptr;            // The mmap variant.
  uint64_t fsize = 0;
};


// What ReadScope::tryPin does: the inline path when it has one, the seam otherwise or when that declines.
inline std::optional<ReadView> pinVia(Target& target, Ledger& ledger, PinLedger* fast, uint64_t off, uint64_t len) {
  ReadExtent extent(target.fsize, off, len);
  if (fast) {
    if (auto view = tryPinInline(*fast, *target.inlineFile, extent)) return view;
  }
  return target.core->tryPin(ledger, *target.file, extent, PartKind::DOCS);
}

// Under a full cap the core may refuse the bookkeeping of a new ledger or of a pin, as it may refuse a
// read: the caller backs off and asks again.
template <class Call> auto insist(uint64_t& refusals, Call&& call) {
  for (;;) {
    try {
      return call();
    } catch (const CacheFullError&) {
      refusals++;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
}

// One required ask, waited for: what ReadScope::pin does after a tryPin miss.
const char* demand(Target& target, Ledger& ledger, uint64_t off, uint64_t len, bool& refused) {
  CacheResult settled;
  CacheRead read = {target.file, ReadExtent(target.fsize, off, len), PartKind::DOCS};
  auto submitted = target.core->submit(ledger, std::span(&read, 1), {}, std::span(&settled, 1));
  if (submitted.error) settled.error = std::move(submitted.error);
  if (submitted.pending) submitted.pending->finish(0, settled);
  refused = false;
  if (!settled.error) return settled.view.data();
  try {
    std::rethrow_exception(settled.error);
  } catch (const CacheFullError&) {
    refused = true;
    return nullptr;
  } catch (const std::exception& e) {
    fail(std::string("required ask failed: ") + e.what());
  } catch (...) {
    fail("required ask failed");
  }
}

void hotThread(Target target, const Config& cfg, const Layout& L, int tid, HotStats* out) {
  if (cfg.pin) pinCpus(tid, 1);
  auto* hs = new HotStats;
  Rng rng{0x9E3779B97F4A7C15ULL * (uint64_t)(tid + 1)};
  int K = cfg.ring;
  std::vector<std::shared_ptr<Ledger>> ring((size_t)K);
  struct Want {
    uint64_t off, len;
    bool whole, repeat, big;
  };
  std::vector<Want> wants;
  std::vector<uint32_t> distinct;
  std::vector<const char*> ptrs;
  int slot = 0;
  for (;;) {
    int ph = phase.load(std::memory_order_relaxed);
    if (ph == 3) break;
    if (ph == 2 && hs->phaseSeen != 2) { delete hs; hs = new HotStats; hs->phaseSeen = 2; }
    uint64_t tc = ticks();
    if (ring[(size_t)slot]) {
      target.core->release(*ring[(size_t)slot]);
      ring[(size_t)slot].reset();
      hs->close.add(toNs(ticks() - tc));
    }
    wants.clear();
    distinct.clear();
    auto addWant = [&](uint64_t off, uint64_t len, bool whole, bool big) {
      distinct.push_back((uint32_t)wants.size());
      wants.push_back({off, len, whole, false, big});
      if ((int)rng.below(100) < cfg.dup) {  // re-ask something this request already asked for
        Want r = wants[distinct[(size_t)rng.below(distinct.size())]];
        r.repeat = true;
        wants.push_back(r);
      }
    };
    uint32_t np = (uint32_t)L.parts.size();
    for (int i = 0; i < cfg.parts; i++) {
      uint32_t pi = (uint32_t)i < L.must ? (uint32_t)i : L.must + (uint32_t)rng.below(np - L.must);
      if (np <= L.must) pi = (uint32_t)i % np;
      addWant(L.parts[pi].off, L.parts[pi].len, true, pi == 0);
    }
    for (int i = 0; i < cfg.pieces; i++) {
      double u = (double)(rng.next() >> 11) / 9007199254740992.0;
      const auto& pc = L.pieces[(size_t)(u * u * (double)L.pieces.size())];
      addWant(pc.off, pc.len, false, false);
    }
    ptrs.resize(wants.size());
    uint64_t t0 = ticks();
    std::shared_ptr<Ledger> ledger;
    PinLedger* fast = nullptr;
    if (target.core) {
      ledger = insist(hs->refused, [&] {
        std::shared_ptr<PinAccount> account;
        if (cfg.account) account = std::make_shared<RequestPins>();
        return target.core->createLedger(ReadRole::REQUEST, std::move(account));
      });
      if (target.inlineFile) fast = pinLedger(*ledger);  // Once per scope, as the facade would.
    }
    for (size_t i = 0; i < wants.size(); i++) {
      const Want& w = wants[i];
      uint64_t ta = cfg.askTime ? ticks() : 0;
      bool missed = false;
      if (!target.core) {
        ptrs[i] = target.map + w.off;
      } else {
        auto view = insist(hs->refused, [&] { return pinVia(target, *ledger, fast, w.off, w.len); });
        if (view) {
          ptrs[i] = target.map ? target.map + w.off : view->data();
        } else {
          missed = true;
          bool refused = true;
          while (refused) {
            ptrs[i] = demand(target, *ledger, w.off, w.len, refused);
            if (refused) {
              hs->refused++;
              std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
          }
          hs->misses++;
        }
      }
      hs->asks++;
      if (cfg.askTime) {
        uint64_t ns = toNs(ticks() - ta);
        if (missed) hs->askMiss.add(ns);
        else if (w.repeat) hs->askRepeat.add(ns);
        else {
          hs->askHit.add(ns);
          if (w.big) hs->askBig.add(ns);
        }
      }
    }
    uint64_t t1 = ticks();
    uint64_t sink = 0, bad = 0, seed = rng.next();
    for (size_t i = 0; i < wants.size(); i++) {
      if (wants[i].repeat) continue;
      if (wants[i].whole) sink += workPart(ptrs[i], wants[i].off, wants[i].len, seed + i, bad);
      else sink += workPiece(ptrs[i], wants[i].off, wants[i].len, bad);
    }
    uint64_t t2 = ticks();
    hs->pin.add(toNs(t1 - t0));
    hs->work.add(toNs(t2 - t1));
    hs->requests++;
    hs->bad += bad;
    hs->sink += sink;
    ring[(size_t)slot] = std::move(ledger);
    slot = slot + 1 == K ? 0 : slot + 1;
  }
  for (auto& ledger : ring) {
    if (ledger) target.core->release(*ledger);
  }
  *out = *hs;
  delete hs;
}

void coldThread(Target target, const Config& cfg, const Layout& L, int tid, ColdStats* out) {
  if (cfg.pin) pinCpus(16 + tid % 14, 1);
  auto* cs = new ColdStats;
  Rng rng{0xC0FFEE1234567ULL * (uint64_t)(tid + 1)};
  uint64_t chunk = (uint64_t)cfg.chunkKb << 10;
  uint64_t first = L.coldStart / chunk, count = (target.fsize - L.coldStart) / chunk - 1;
  double perThread = cfg.coldMbps > 0 ? cfg.coldMbps * 1048576.0 / cfg.cold : 0;
  uint64_t startNs = 0, fetched = 0;
  for (;;) {
    int ph = phase.load(std::memory_order_relaxed);
    if (ph == 3) break;
    if (ph == 0) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }
    if (ph == 2 && cs->phaseSeen != 2) { delete cs; cs = new ColdStats; cs->phaseSeen = 2; }
    if (perThread > 0) {
      if (!startNs) startNs = nowNs();
      if ((double)fetched > perThread * (double)(nowNs() - startNs) / 1e9) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        continue;
      }
    }
    uint64_t off = ((first + rng.below(count)) * chunk) + 64;
    uint64_t t0 = ticks();
    uint64_t backedOff = 0;
    std::shared_ptr<Ledger> ledger = insist(backedOff, [&] {
      std::shared_ptr<PinAccount> account;
      if (cfg.account) account = std::make_shared<RequestPins>();
      return target.core->createLedger(ReadRole::REQUEST, std::move(account));
    });
    bool missed = false, refused = false;
    const char* p;
    auto view = insist(backedOff, [&] {
      return pinVia(target, *ledger, target.inlineFile ? pinLedger(*ledger) : nullptr, off, 4096);
    });
    cs->backedOff += backedOff;
    if (view) {
      p = view->data();
    } else {
      missed = true;
      p = demand(target, *ledger, off, 4096, refused);
    }
    uint64_t bad = 0;
    if (!refused) {
      for (int k = 0; k < 16; k++) {
        uint64_t v;
        memcpy(&v, p + k * 256, 8);
        bad += v != off + (uint64_t)k * 256;
      }
    }
    target.core->release(*ledger);
    ledger.reset();
    uint64_t ns = toNs(ticks() - t0);
    cs->ops++;
    cs->bad += bad;
    if (refused) {
      cs->refused++;
      fetched += chunk;  // A refused ask still counts against the rate, so the thread does not spin on a full cache.
    } else if (missed) {
      cs->misses++;
      cs->miss.add(ns);
      cs->fetchBytes += chunk;
      fetched += chunk;
    } else {
      cs->hits++;
      cs->hit.add(ns);
    }
  }
  *out = *cs;
  delete cs;
}

uint64_t rssBytes() {
  FILE* f = fopen("/proc/self/statm", "r");
  if (!f) return 0;
  unsigned long size = 0, res = 0, shared = 0;
  if (fscanf(f, "%lu %lu %lu", &size, &res, &shared) != 3) res = shared = 0;
  fclose(f);
  return (uint64_t)(res - shared) * 4096;  // Anonymous memory: the cache's pages, not the mmap variant's file pages.
}

} // namespace

int main(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto eq = a.find('=');
    if (eq == std::string::npos) fail("arguments are key=value");
    std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    auto num = [&] { return atof(v.c_str()); };
    if (k == "variant") cfg.variant = v;
    else if (k == "account") cfg.account = (int)num();
    else if (k == "chunk") cfg.chunkKb = (int)num();
    else if (k == "cap") cfg.capMb = num();
    else if (k == "hot") cfg.hot = (int)num();
    else if (k == "cold") cfg.cold = (int)num();
    else if (k == "ring") cfg.ring = (int)num();
    else if (k == "parts") cfg.parts = (int)num();
    else if (k == "pieces") cfg.pieces = (int)num();
    else if (k == "dup") cfg.dup = (int)num();
    else if (k == "big") cfg.big = (int)num();
    else if (k == "scale") cfg.scale = num();
    else if (k == "piecemb") cfg.pieceMb = (int)num();
    else if (k == "batch") cfg.batchMb = num();
    else if (k == "reserve") cfg.reserveMb = num();
    else if (k == "agepinned") cfg.agePinned = (int)num();
    else if (k == "coldmbps") cfg.coldMbps = num();
    else if (k == "direct") cfg.direct = (int)num();
    else if (k == "io") cfg.io = (int)num();
    else if (k == "dropcache") cfg.dropCache = (int)num();
    else if (k == "warm0") cfg.warm0 = num();
    else if (k == "warm1") cfg.warm1 = num();
    else if (k == "secs") cfg.secs = num();
    else if (k == "data") cfg.dataGb = (int)num();
    else if (k == "pin") cfg.pin = (int)num();
    else if (k == "asktime") cfg.askTime = (int)num();
    else if (k == "evict") cfg.evict = (int)num();
    else if (k == "micro") cfg.micro = (int)num();
    else if (k == "workmap") cfg.workMap = (int)num();
    else if (k == "file") cfg.file = v;
    else if (k == "tag") cfg.tag = v;
    else fail("unknown key " + k);
  }
  calibrate();
  uint64_t fsize = (uint64_t)cfg.dataGb << 30;
  struct stat sb;
  if (stat(cfg.file.c_str(), &sb) != 0 || (uint64_t)sb.st_size < fsize) fail("data file missing or short (the harness creates it)");
  if (cfg.dropCache) {
    int f = open(cfg.file.c_str(), O_RDONLY);
    if (f >= 0) { posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED); close(f); }
  }
  Layout L = buildLayout(cfg, fsize);
  bool useCore = cfg.variant == "core" || cfg.variant == "inline";
  if (!useCore && cfg.variant != "mmap" && cfg.variant != "anon") fail("variant is core, inline, mmap or anon");
  if (!useCore && cfg.cold) fail("the mmap and anon variants have no cold threads");

  Target target;
  target.fsize = fsize;
  std::shared_ptr<ReadIOPool> pool;
  std::shared_ptr<CapAllocation> allocation = std::make_shared<CapAllocation>();
  std::shared_ptr<CapAllocation> engineAllocation = std::make_shared<CapAllocation>();  // The engine's bookkeeping.
  std::unique_ptr<RangeCache> cache;
  if (useCore) {
    // Threads inherit the creator's affinity: read workers share the cold CPUs, the coordinator gets its own.
    if (cfg.pin) pinCpus(16, 14);
    pool = std::make_shared<ReadIOPool>((uint32_t)cfg.io);
    PreadOptions pread;
    pread.direct = cfg.direct != 0;
    auto source = std::make_shared<PreadReadSource>(cfg.file, pool, ReadIdentity{"fs", "bench", "1", ""}, pread);
    if (source->size() != (uint64_t)sb.st_size) fail("source size");
    target.fsize = fsize = source->size();
    CacheOptions options;
    options.chunkBytes = (uint64_t)cfg.chunkKb << 10;
    options.capacityBytes = (uint64_t)(cfg.capMb * 1048576.0);
    options.evict = cfg.evict != 0;
    options.reclaimBatchBytes = (uint64_t)(cfg.batchMb * 1048576.0);
    options.reclaimReserveBytes = (uint64_t)(cfg.reserveMb * 1048576.0);
    options.restoredSkips = (uint32_t)cfg.agePinned;
    if (cfg.pin) pinCpus(30, 1);
    cache = std::make_unique<RangeCache>(options, engineAllocation);
    allocation->limit = options.capacityBytes * 2;  // The node limit: consulted on every reservation, never the binding one.
    target.core = cache.get();
    target.file = cache->open(source->identity(), fsize, source, allocation);
    if (cfg.variant == "inline") target.inlineFile = pinFile(*target.file);
    if (cfg.workMap) {
      int fd = open(cfg.file.c_str(), O_RDONLY);
      if (fd < 0) fail("open");
      void* map = mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
      if (map == MAP_FAILED) fail("mmap");
      madvise(map, fsize, MADV_NOHUGEPAGE);
      target.map = (const char*)map;
    }
  } else {
    int fd = open(cfg.file.c_str(), O_RDONLY);
    if (fd < 0) fail("open");
    void* map;
    if (cfg.variant == "anon") {
      // The control for the memory itself: plain pointers, as with mmap, into anonymous pages that
      // hold a copy of the hot region, filled a chunk at a time in no order, as a cache's memory is.
      // What a cache that owns its memory could reach with a pin path that cost nothing.
      map = mmap(nullptr, fsize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (map == MAP_FAILED) fail("mmap");
      madvise(map, fsize, MADV_NOHUGEPAGE);
      uint64_t chunk = (uint64_t)cfg.chunkKb << 10;
      std::vector<uint64_t> order;
      for (uint64_t at = 0; at < L.coldStart; at += chunk) order.push_back(at);
      Rng rng{0xA5A5A5A55A5A5A5Aull};
      for (size_t i = order.size(); i > 1; i--) std::swap(order[i - 1], order[(size_t)rng.below(i)]);
      for (uint64_t at : order) {
        if (pread(fd, (char*)map + at, chunk, (off_t)at) != (ssize_t)chunk) fail("pread");
      }
    } else {
      map = mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
      if (map == MAP_FAILED) fail("mmap");
      madvise(map, fsize, MADV_NOHUGEPAGE);
    }
    target.map = (const char*)map;
  }
  if (L.coldStart + (64ull << 20) > fsize) fail("no cold region");

  if (cfg.micro) {
    // Per-operation costs on one thread with nothing between the calls: the floor, not what a request sees.
    if (!useCore) fail("micro needs variant=core or variant=inline");
    if (cfg.pin) pinCpus(2, 1);
    CacheCore& core = *target.core;
    auto pins = [&] { return cfg.account ? std::shared_ptr<PinAccount>(std::make_shared<RequestPins>()) : nullptr; };
    std::vector<PartDef> asks(L.pieces.begin(), L.pieces.begin() + cfg.pieces);
    for (int i = 0; i < cfg.parts; i++) asks.push_back(L.parts[(size_t)i]);
    {
      auto warm = core.createLedger(ReadRole::REQUEST, nullptr);
      bool refused = false;
      for (const PartDef& a : asks) demand(target, *warm, a.off, a.len, refused);
      core.release(*warm);
    }
    auto ledger = core.createLedger(ReadRole::REQUEST, pins());
    uint64_t sink = 0;
    PinLedger* fast = target.inlineFile ? pinLedger(*ledger) : nullptr;
    for (const PartDef& a : asks) sink += (uintptr_t)pinVia(target, *ledger, fast, a.off, a.len)->data();
    const int rounds = 200000;
    uint64_t t0 = ticks();
    for (int r = 0; r < rounds; r++) {
      for (const PartDef& a : asks) sink += (uintptr_t)pinVia(target, *ledger, fast, a.off, a.len)->data();
    }
    uint64_t t1 = ticks();
    // The same asks submitted through the seam while the ledger holds them: a submit with nothing to load.
    for (int r = 0; r < rounds; r++) {
      bool refused = false;
      for (const PartDef& a : asks) sink += (uintptr_t)demand(target, *ledger, a.off, a.len, refused);
    }
    uint64_t tc = ticks();
    core.release(*ledger);
    for (int r = 0; r < rounds; r++) {
      auto fresh = core.createLedger(ReadRole::REQUEST, pins());
      PinLedger* quick = target.inlineFile ? pinLedger(*fresh) : nullptr;
      for (const PartDef& a : asks) sink += (uintptr_t)pinVia(target, *fresh, quick, a.off, a.len)->data();
      core.release(*fresh);
    }
    uint64_t t2 = ticks();
    for (int r = 0; r < rounds; r++) {
      auto fresh = core.createLedger(ReadRole::REQUEST, pins());
      PinLedger* quick = target.inlineFile ? pinLedger(*fresh) : nullptr;
      sink += (uintptr_t)pinVia(target, *fresh, quick, asks[0].off, asks[0].len)->data();
      core.release(*fresh);
    }
    uint64_t t3 = ticks();
    double n = (double)asks.size();
    double repeat = (double)toNs(t1 - t0) / rounds / n;
    double covered = (double)toNs(tc - t1) / rounds / n;
    double oneLedger = (double)toNs(t3 - t2) / rounds;
    double fresh = ((double)toNs(t2 - tc) / rounds - oneLedger) / (n - 1);
    printf("MICRO tag=%s variant=%s account=%d asks=%zu (pieces=%d parts=%d): repeat ask %.1f ns, covered submit %.1f ns, "
           "new pin %.1f ns, ledger create + one pin + release %.0f ns (sink %" PRIu64 ")\n",
           cfg.tag.c_str(), cfg.variant.c_str(), cfg.account, asks.size(), cfg.pieces, cfg.parts, repeat, covered, fresh,
           oneLedger,
           sink & 1);
    target.file.reset();
    cache.reset();
    return 0;
  }

  std::vector<HotStats> hs((size_t)cfg.hot);
  std::vector<ColdStats> cs((size_t)cfg.cold);
  std::vector<std::thread> threads;
  uint64_t rss0 = rssBytes();
  for (int t = 0; t < cfg.hot; t++) threads.emplace_back([&, t] { hotThread(target, cfg, L, t, &hs[(size_t)t]); });
  for (int t = 0; t < cfg.cold; t++) threads.emplace_back([&, t] { coldThread(target, cfg, L, t, &cs[(size_t)t]); });
  if (cfg.pin) pinCpus(31, 1);
  std::this_thread::sleep_for(std::chrono::duration<double>(cfg.warm0));
  phase.store(1);
  std::this_thread::sleep_for(std::chrono::duration<double>(cfg.warm1));
  rusage r0{}, r1{};
  CacheStats s0 = cache ? cache->stats() : CacheStats{};
  getrusage(RUSAGE_SELF, &r0);
  uint64_t t0 = nowNs();
  phase.store(2);
  uint64_t rssMax = 0, rssAtMax = 0, chargedAtMax = 0, chargedMax = 0;
  int64_t overMax = INT64_MIN;
  int samples = std::max(1, (int)(cfg.secs / 0.25));
  for (int i = 0; i < samples; i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    uint64_t rss = rssBytes();
    uint64_t charged = cache ? cache->stats().chargedBytes : 0;
    rssMax = std::max(rssMax, rss);
    chargedMax = std::max(chargedMax, charged);
    if ((int64_t)rss - (int64_t)charged > overMax) { overMax = (int64_t)rss - (int64_t)charged; rssAtMax = rss; chargedAtMax = charged; }
  }
  getrusage(RUSAGE_SELF, &r1);
  double secs = (double)(nowNs() - t0) / 1e9;
  CacheStats s1 = cache ? cache->stats() : CacheStats{};
  phase.store(3);
  for (auto& t : threads) t.join();

  HotStats H;
  for (auto& h : hs) {
    H.askHit.merge(h.askHit); H.askRepeat.merge(h.askRepeat); H.askBig.merge(h.askBig); H.askMiss.merge(h.askMiss);
    H.pin.merge(h.pin); H.work.merge(h.work); H.close.merge(h.close);
    H.requests += h.requests; H.asks += h.asks; H.misses += h.misses; H.refused += h.refused; H.bad += h.bad;
  }
  ColdStats Cs;
  for (auto& c : cs) {
    Cs.miss.merge(c.miss); Cs.hit.merge(c.hit);
    Cs.ops += c.ops; Cs.misses += c.misses; Cs.hits += c.hits; Cs.refused += c.refused; Cs.backedOff += c.backedOff; Cs.fetchBytes += c.fetchBytes; Cs.bad += c.bad;
  }
  auto tv = [](const timeval& a, const timeval& b) { return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_usec - a.tv_usec) / 1e6; };
  double user = tv(r0.ru_utime, r1.ru_utime), sys = tv(r0.ru_stime, r1.ru_stime);
  auto us = [](uint64_t ns) { return (double)ns / 1000.0; };
  auto h3 = [&](const char* name, const Hist& h) {
    printf("  %-12s n=%-10" PRIu64 " mean=%.3fus p50=%.3fus p99=%.3fus p999=%.3fus max=%.1fus\n", name, h.n, h.mean() / 1000.0,
           us(h.pct(0.5)), us(h.pct(0.99)), us(h.pct(0.999)), us(h.mx));
  };
  uint64_t chunk = (uint64_t)cfg.chunkKb << 10;
  printf("RUN tag=%s variant=%s account=%d chunk=%dK cap=%.0fM hot=%d cold=%d ring=%d live=%d parts=%d pieces=%d dup=%d big=%d "
         "batch=%.0fM reserve=%.0fM agePinned=%d coldMbps=%.0f direct=%d io=%d asktime=%d evict=%d secs=%.2f\n",
         cfg.tag.c_str(), cfg.variant.c_str(), cfg.account, cfg.chunkKb, cfg.capMb, cfg.hot, cfg.cold, cfg.ring, cfg.hot * cfg.ring,
         cfg.parts, cfg.pieces, cfg.dup, cfg.big, cfg.batchMb, cfg.reserveMb, cfg.agePinned, cfg.coldMbps, cfg.direct, cfg.io,
         cfg.askTime, cfg.evict, secs);
  printf("  layout: parts=%zu hotPartBytes=%.0fM largest=%.0fM must=%u pieceRegion=%dM coldRegion=%.0fM\n", L.parts.size(),
         (double)L.hotBytes / 1048576.0, (double)L.parts[0].len / 1048576.0, L.must, cfg.pieceMb, (double)(fsize - L.coldStart) / 1048576.0);
  printf("  hot: requests/s=%.0f asks/s=%.0f mismatches=%" PRIu64 " misses=%" PRIu64 " refused=%" PRIu64 "\n", (double)H.requests / secs,
         (double)H.asks / secs, H.bad, H.misses, H.refused);
  h3("ask.hit", H.askHit);
  h3("ask.big", H.askBig);
  h3("ask.repeat", H.askRepeat);
  h3("ask.miss", H.askMiss);
  h3("req.pin", H.pin);
  h3("req.work", H.work);
  h3("req.close", H.close);
  printf("  tails: work>1ms=%" PRIu64 " work>4ms=%" PRIu64 " work>32ms=%" PRIu64 " pin>1ms=%" PRIu64 " pin>4ms=%" PRIu64 " (of %" PRIu64 " requests)\n",
         H.work.over(1000000), H.work.over(4000000), H.work.over(32000000), H.pin.over(1000000), H.pin.over(4000000), H.requests);
  printf("  cold: ops/s=%.0f misses/s=%.0f hits/s=%.0f refused=%" PRIu64 " fillMB/s=%.1f mismatches=%" PRIu64
         " bookkeepingRefusals=%" PRIu64 "\n",
         (double)Cs.ops / secs, (double)Cs.misses / secs, (double)Cs.hits / secs, Cs.refused,
         (double)Cs.fetchBytes / 1048576.0 / secs, Cs.bad, Cs.backedOff);
  h3("cold.miss", Cs.miss);
  printf("  cpu: user=%.2fs sys=%.2fs (%.2f + %.2f cores) minflt=%ld majflt=%ld\n", user, sys, user / secs, sys / secs,
         r1.ru_minflt - r0.ru_minflt, r1.ru_majflt - r0.ru_majflt);
  if (cache) {
    uint64_t passes = s1.passes - s0.passes;
    double np = passes ? (double)passes : 1.0;
    uint64_t discarded = s1.discardedChunks - s0.discardedChunks;
    printf("  reclaim: passes=%" PRIu64 " passMeanUs=%.1f scanUs=%.1f discardUs=%.1f retired=%" PRIu64 " restored=%" PRIu64 " rescued=%" PRIu64
           " discarded=%" PRIu64 " (%.1f MB/s) nodes/pass=%.0f records/pass=%.0f attempts=%" PRIu64 " admissionFailures=%" PRIu64 "\n",
           passes, (double)(s1.passNs - s0.passNs) / 1000.0 / np, (double)(s1.scanNs - s0.scanNs) / 1000.0 / np,
           (double)(s1.discardNs - s0.discardNs) / 1000.0 / np, s1.retiredChunks - s0.retiredChunks, s1.restoredChunks - s0.restoredChunks,
           s1.rescues - s0.rescues, discarded, (double)discarded * (double)chunk / 1048576.0 / secs,
           (double)(s1.scannedNodes - s0.scannedNodes) / np, (double)(s1.scannedRecords - s0.scannedRecords) / np,
           s1.admissionAttempts - s0.admissionAttempts, s1.admissionFailures - s0.admissionFailures);
    printf("  load: fetches=%" PRIu64 " (%.1f MB/s) joins=%" PRIu64 " retries=%" PRIu64 " failures=%" PRIu64 " ledgerNodes=%" PRIu64 "\n",
           s1.fetches - s0.fetches, (double)(s1.fetchBytes - s0.fetchBytes) / 1048576.0 / secs, s1.joins - s0.joins,
           s1.fetchRetries - s0.fetchRetries, s1.fetchFailures - s0.fetchFailures, s1.ledgerNodes);
    printf("  memory: cap=%.0fM chargedPeak=%.1fM chargedMaxSampled=%.1fM accountPeak=%.1fM anonRssMax=%.1fM anonRssBase=%.1fM "
           "worst(rss-charged)=%.1fM at rss=%.1fM charged=%.1fM\n",
           cfg.capMb, (double)s1.peakChargedBytes / 1048576.0, (double)chargedMax / 1048576.0, (double)allocation->peak.load() / 1048576.0,
           (double)rssMax / 1048576.0, (double)rss0 / 1048576.0, (double)overMax / 1048576.0, (double)rssAtMax / 1048576.0,
           (double)chargedAtMax / 1048576.0);
  }
  // One line for tables: tag variant account big coldMbps req/s pin(p50 p99 p999) close(p50) work(p50 p99 p999) big(p50 p99)
  // user sys fillMB/s discardMB/s refused(hot cold) work>1ms mismatches
  printf("TSV\t%s\t%s\t%d\t%d\t%.0f\t%.0f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.2f\t%.2f\t%.1f\t%.1f\t%" PRIu64 "\t%" PRIu64
         "\t%" PRIu64 "\t%" PRIu64 "\n",
         cfg.tag.c_str(), cfg.variant.c_str(), cfg.account, cfg.big, cfg.coldMbps, (double)H.requests / secs, us(H.pin.pct(0.5)),
         us(H.pin.pct(0.99)), us(H.pin.pct(0.999)), us(H.close.pct(0.5)), us(H.work.pct(0.5)), us(H.work.pct(0.99)), us(H.work.pct(0.999)),
         us(H.askBig.pct(0.5)), us(H.askBig.pct(0.99)), user / secs, sys / secs, (double)Cs.fetchBytes / 1048576.0 / secs,
         cache ? (double)(s1.discardedChunks - s0.discardedChunks) * (double)chunk / 1048576.0 / secs : 0.0, H.refused, Cs.refused,
         H.work.over(1000000), H.bad + Cs.bad);
  fflush(stdout);
  int rc = H.bad + Cs.bad ? 3 : 0;
  if (cache) {
    target.file.reset();
    cache.reset();
  }
  return rc;
}

