// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>

#include "ReadScopeAccess.h"

namespace luxir {

// One file and one extent on one worker. The request scope must outlive this owner.
// Consume the bytes synchronously and reset before any wait, spill or pause.
template<bool Hooks>
class BasicResidentRead {
  InputFile& file;
  std::shared_ptr<cache::FileState> retained; // Owns the handle through the last count release.
  cache::PinFile* image = nullptr;
  uint64_t* heldWord = nullptr; // First word and decrement, reused on release.
  uint64_t decrement = 0;
  uint32_t last = 0; // Inclusive last chunk for a multiword binding, or zero.
  uint32_t maxChunks = 0; // Full chunks that fit the physical limit.
  bool headroom = false;
  cache::ReaderDecline decline = cache::ReaderDecline::NONE;
#ifndef NDEBUG
  std::shared_ptr<uint64_t> lifetime = std::make_shared<uint64_t>(0);
#endif

  const std::function<void(cache::HookPoint)>* hook() const noexcept {
    if constexpr (Hooks) return image->readHook;
    return nullptr;
  }

  // The first word is already held. Visit each remaining word once, rolling back
  // exactly the words acquired if any CAS declines.
  [[gnu::noinline]] bool acquireRest(uint32_t first, uint32_t limit) noexcept {
    uint32_t next = (first >> 3) + 1;
    uint32_t at = next;
    for (; at <= (limit >> 3); ++at) {
      uint64_t units = cache::readerUnits(at << 3, std::min(limit, (at << 3) + 7));
      decline = cache::acquireReaders<false, Hooks>(image->states[at], units, hook());
      if (decline != cache::ReaderDecline::NONE) {
        for (uint32_t c = next; c < at; ++c) {
          cache::releaseReaders<Hooks>(image->states[c], cache::kEveryLaneReader, hook());
        }
        cache::releaseReaders<Hooks>(*heldWord, decrement, hook());
        heldWord = nullptr;
        return false;
      }
    }
    last = limit;
    return true;
  }

  [[gnu::noinline]] void releaseRest() noexcept {
    uint64_t* end = image->states + (last >> 3);
    for (uint64_t* word = heldWord + 1; word < end; ++word) {
      cache::releaseReaders<Hooks>(*word, cache::kEveryLaneReader, hook());
    }
    cache::releaseReaders<Hooks>(*end, cache::readerUnits(0, last), hook());
    last = 0;
  }

public:
#ifndef NDEBUG
  class View {
    ReadView bytes;
    std::weak_ptr<uint64_t> lifetime;
    uint64_t generation;

    friend class BasicResidentRead;
    View(ReadView bytes, const std::shared_ptr<uint64_t>& lifetime)
        : bytes(bytes), lifetime(lifetime), generation(*lifetime) {}
    void check() const {
      auto token = lifetime.lock();
      assert(token && *token == generation && "stale ResidentRead view");
    }
  public:
    const char* data() const { check(); return bytes.data(); }
    size_t size() const { check(); return bytes.size(); }
    bool empty() const { return size() == 0; }
    char operator[](size_t i) const { check(); return bytes[i]; }
    View subspan(size_t offset, size_t count = std::dynamic_extent) const {
      check();
      auto sub = *this;
      sub.bytes = bytes.subspan(offset, count);
      return sub;
    }
  };
#else
  using View = ReadView;
#endif

private:
  View checkedView(ReadView bytes) const {
#ifndef NDEBUG
    return View(bytes, lifetime);
#else
    return bytes;
#endif
  }

public:
  BasicResidentRead(ReadScopeAccess& pins, InputFile& file) try : file(file) {
    if (!pins.allowsResidentRead() || !file.pinImage) return;
    auto& owner = pins.owner(file);
    auto* nodes = owner.pinNodes();
    if (!nodes) return;
    if (nodes != file.pinImage->nodes) {
      throw std::invalid_argument("cache: file belongs to another cache");
    }
    if (file.imageBytes != file.pinImage->size) throw std::invalid_argument("cache: the extent names another file size");
    image = file.pinImage;
    if constexpr (Hooks) assert(image->readHook);
    headroom = owner.headroom();
    maxChunks = (uint32_t)(cache::kResidentReadBytes >> image->shift);
    if (!headroom) retained = file.imageState;
  } catch (...) { rethrowStorageReadError(); }

  ~BasicResidentRead() { reset(); }
  BasicResidentRead(const BasicResidentRead&) = delete;
  BasicResidentRead& operator=(const BasicResidentRead&) = delete;

  [[gnu::always_inline]] void reset() noexcept {
#ifndef NDEBUG
    ++*lifetime;
#endif
    if (!heldWord) return;
    if (last) [[unlikely]] releaseRest();
    cache::releaseReaders<Hooks>(*heldWord, decrement, hook());
    heldWord = nullptr;
  }

  cache::ReaderDecline lastDecline() const noexcept { return decline; }

  [[gnu::always_inline]] std::optional<View> tryBind(const ReadRange& range) try {
    reset();
    if (&range.file() != &file) [[unlikely]] throw std::invalid_argument("resident read: range belongs to another file");
    if (!image) return std::nullopt;
    const auto& extent = range.extent();
    if (extent.length()) {
      ReadScopeAccess::check(file, extent, range.kind());
      if (!acquire(extent.offset(), extent)) return std::nullopt;
    }
    return partView(extent);
  } catch (...) { rethrowStorageReadError(); }

  static bool fitsAdjacent(const ReadRange& first, const ReadRange& second, uint32_t chunkLimit) noexcept {
    auto* image = first.file().pinImage;
    const auto& a = first.extent();
    const auto& b = second.extent();
    if (!image || &first.file() != &second.file() || a.end() != b.offset()) return false;
    const auto& tail = b.length() ? b : a;
    if (!tail.length()) return true;
    auto [begin, last] = image->protectedChunks(a.offset(), tail.end());
    return last - begin < chunkLimit && image->chargeFor(begin, last + 1) <= cache::kResidentReadBytes;
  }

  // Like tryBind, this replaces the old binding. Only the physical acquisition is combined.
  [[gnu::always_inline]] std::optional<std::array<View, 2>> tryBindAdjacent(
      const ReadRange& first, const ReadRange& second) try {
    reset();
    if (!image || &first.file() != &file || &second.file() != &file) return std::nullopt;
    const auto& a = first.extent();
    const auto& b = second.extent();
    if (a.end() != b.offset()) return std::nullopt;
    ReadScopeAccess::checkPart(file, a, first.kind());
    ReadScopeAccess::checkPart(file, b, second.kind());
    if (b.length()) {
      if (!acquire(a.offset(), b)) return std::nullopt;
    } else if (a.length() && !acquire(a.offset(), a)) {
      return std::nullopt;
    }
    return std::array{partView(a), partView(b)};
  } catch (...) { rethrowStorageReadError(); }

private:
  View partView(const ReadExtent& extent) const {
    return checkedView({image->base + extent.offset(), (size_t)extent.length()});
  }

  [[gnu::always_inline]] bool acquire(uint64_t offset, const ReadExtent& tail) noexcept {
    auto [first, limit] = image->protectedChunks(offset, tail.end());
    if (limit - first >= maxChunks &&
        image->chargeFor(first, limit + 1) > cache::kResidentReadBytes) [[unlikely]] {
      decline = cache::ReaderDecline::NONE;
      return false;
    }
    if (headroom) {
      if (!image->rangeResident(first, limit)) {
        decline = cache::ReaderDecline::NONRESIDENT;
        return false;
      }
    } else if (!acquireReaders(first, limit)) {
      return false;
    }
    return true;
  }

  [[gnu::always_inline]] bool acquireReaders(uint32_t first, uint32_t limit) noexcept {
    uint64_t* word = image->states + (first >> 3);
    if (first == limit) [[likely]] {
      uint32_t lane = first & 7;
      auto result = cache::acquireReaders<true, Hooks>(*word, lane, hook());
      if (result != cache::ReaderDecline::NONE) [[unlikely]] {
        decline = result;
        return false;
      }
      heldWord = word;
      decrement = (uint64_t)cache::kReaderUnit << (lane * 8);
      image->touchOne(first);
    } else {
      uint32_t wordEnd = first | 7;
      uint64_t units = cache::readerUnits(first, std::min(limit, wordEnd));
      auto result = cache::acquireReaders<false, Hooks>(*word, units, hook());
      if (result != cache::ReaderDecline::NONE) {
        decline = result;
        return false;
      }
      heldWord = word;
      decrement = units;
      if (limit > wordEnd && !acquireRest(first, limit)) return false;
      image->touch(first, limit);
    }
    return true;
  }
};

using ResidentRead = BasicResidentRead<false>;
using HookedResidentRead = BasicResidentRead<true>;

} // namespace luxir
