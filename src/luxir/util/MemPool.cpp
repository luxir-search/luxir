// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <limits>
#include <stdexcept>

#include "MemPool.h"
#include "Signal.h"

namespace luxir {

thread_local std::unique_ptr<MemPool> MemPool::pool;

MemPool::~MemPool() {
  while (owned) destroyOwned();
  for (auto i = 1u; i<buffers.size(); i++) {
    char* buf = buffers[i];
#ifndef NDEBUG
    if (i <= (size_t)bufferIdx) {
      allocSize -= bufferSize(buf);
    }
#endif
    auto size = bufferSize(buf);
    assert(scribble(buf, size));
    upstream->deallocate(buf, size);
  }
  assert(allocSize == STATIC_BUFFER_SIZE);
}

void MemPool::destroyOwnedFrom(const save_point& savePoint) noexcept {
#ifdef MEMPOOL_MALLOC
  while (owned && owned->end.first > savePoint.first) destroyOwned();
#else
  auto index = bufferIdx;
  while (index > 0) {
    auto* block = buffers[(size_t)index];
    if (savePoint >= block + HEADER_SIZE && savePoint <= block + bufferSize(block)) break;
    --index;
  }
  while (owned && (owned->block > index || (owned->block == index && owned->end > savePoint))) {
    destroyOwned();
  }
#endif
}

// Gives the current block a next one that has room for the allocation.
void MemPool::addBuffer(size_t sz) {
  // Positions in a block are ints, and its size with the header is a uint32_t.
  if (sz > (size_t)std::numeric_limits<int>::max() - HEADER_SIZE) {
    throw std::length_error("MemPool allocation does not fit in a block");
  }
  size_t next = (size_t)bufferIdx + 1;
  auto size = std::min(bufferSize(buffer) * 2, BYTE_BLOCK_SIZE);  // double the size of the next buffer
  if (sz + HEADER_SIZE > size) {
    size = std::bit_ceil(sz + HEADER_SIZE);  // round up to the next block size
  }
  // A reserved block that is too small gives way to a larger one, except to one
  // that a rewind would not keep in its place.
  bool replaces = next < buffers.size() && size <= MAX_RESERVED_SIZE;
  if (!replaces) {
    if (buffers.size() >= MAX_BUFFERS) {
      // Indexing paths surface this as a failed update; the config clamp on
      // indexing.max-inverter-ram-mb keeps inverters from ever getting here.
      throw std::length_error("MemPool exceeded its 4GiB addressability limit");
    }
    if (buffers.size() == buffers.capacity()) buffers.reserve(2 * buffers.size());  // Nothing throws after the block is there.
  }
  auto block = (char*)upstream->allocate(size);  // not 0 initialized.
  storeUnaligned<uint32_t>(block, size);
  if (replaces) {
    upstream->deallocate(buffers[next], bufferSize(buffers[next]));
    buffers[next] = block;
  } else {
    buffers.insert(buffers.begin() + next, block);
  }
}

void MemPool::nextBuffer(size_t sz) {
  Signal::emit("memPoolNextBuffer", this);
  size_t next = (size_t)bufferIdx + 1;
  if (next == buffers.size() || sz + HEADER_SIZE > bufferSize(buffers[next])) addBuffer(sz);
  bufferIdx++;
  buffer = buffers[next];
  pos = HEADER_SIZE;
  allocSize += bufferSize(buffer);
  // for new allocations, we want to let memory checkers find reads from uninitialized memory
  // assert(scribble(buffer,BYTE_BLOCK_SIZE));
  // TODO: use asan poisoning!
}

char* MemPool::backupAlloc(size_t sz) {
  nextBuffer(sz);
  char* p = buffer + pos;
  pos += sz;
  return p;
}

char* MemPool::backupAlloc(size_t sz, size_t alignment) {
  nextBuffer(sz + alignment - 1);  // reserve enough space for the alignment
  align(alignment);
  char* p = buffer + pos;
  pos += sz;
  return p;
}

#ifdef MEMPOOL_MALLOC
void MemPool::_rewind(const MemPool::save_point& savePoint, uint32_t buffersToSave) {
  luxir::unused(buffersToSave);

  if (pointers.size() < savePoint.first) {
    // exceptions?
    std::cerr << "Error rewinding pool to allocation #" << savePoint.first << ", pool only has " << pointers.size() << std::endl;
  }
  while (pointers.size() > savePoint.first) {
    // if we knew the sizes, we could scribble on the memory too... but hopefully address sanitizer and valgrind
    // can detect what we need in separate allocations.
    pointers.pop_back();
  }
  allocated = savePoint.second;
}
#else
void MemPool::_rewind(const MemPool::save_point& savePoint, uint32_t buffersToSave) {
  // this is only called if the save point wasn't in the current buffer.
  int i = bufferIdx - 1;

  // find index of matching buffer
  while (i>=0) {
    char* buf = buffers[i];
    // Same bound as rewind(): the end of an exactly full buffer must not match the start of
    // an adjacent later buffer.
    if (savePoint >= buf + HEADER_SIZE && savePoint <= buf + bufferSize(buf)) {
      break;
    }
    i--;
  }

  // We didn't find the buffer... something is corrupted!
  if (i < 0) {
    // TODO
    std::cout << "CORRUPTION!" << std::endl;
  }

  // Blocks double, so the last ones hold the most: the same work again fits
  // into them instead of growing through all the smaller ones.
  for (size_t j = buffers.size(); j-- > (size_t)i + 1;) {
    char* buf = buffers[j];
    auto size = bufferSize(buf);
    if (j <= (size_t)bufferIdx) allocSize -= size;
    if (size <= MAX_RESERVED_SIZE && buffersToSave > 0) {
      buffersToSave--;
      // Only up to the current position on the current block, to save time.
      assert(j > (size_t)bufferIdx || scribble(buf + HEADER_SIZE, (j == (size_t)bufferIdx ? pos : size) - HEADER_SIZE));
    } else {
      assert(scribble(buf, size));
      upstream->deallocate(buf, size);
      buffers.erase(buffers.begin() + j);
    }
  }
  assert(scribble(savePoint, buffers[i] + bufferSize(buffers[i]) - savePoint));

  bufferIdx = i;
  buffer = buffers[bufferIdx];
  pos = savePoint - buffer;
}
#endif

} // end namespace luxir
