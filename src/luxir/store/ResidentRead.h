// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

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
    assert(!file.directImage);
    if (!file.pinImage || !pins.allowsResidentRead()) return;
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
      uint32_t first = (uint32_t)(extent.offset() >> image->shift);
      uint32_t limit = (uint32_t)((extent.offset() + extent.protectedLength() - 1) >> image->shift);
      if (headroom) {
        if (!image->rangeResident(first, limit)) {
          decline = cache::ReaderDecline::NONRESIDENT;
          return std::nullopt;
        }
      } else {
        if (limit - first >= maxChunks &&
            image->chargeFor(first, limit + 1) > cache::kResidentReadBytes) [[unlikely]] {
          decline = cache::ReaderDecline::NONE;
          return std::nullopt;
        }
        uint64_t* word = image->states + (first >> 3);
        if (first == limit) [[likely]] {
          uint64_t units = (uint64_t)cache::kReaderUnit << ((first & 7) * 8);
          auto result = cache::acquireReaders<true, Hooks>(*word, units, hook());
          if (result != cache::ReaderDecline::NONE) [[unlikely]] {
            decline = result;
            return std::nullopt;
          }
          heldWord = word;
          decrement = units;
          image->touchOne(first);
        } else {
          uint64_t units = cache::readerUnits(first, std::min(limit, first | 7));
          auto result = cache::acquireReaders<false, Hooks>(*word, units, hook());
          if (result != cache::ReaderDecline::NONE) {
            decline = result;
            return std::nullopt;
          }
          heldWord = word;
          decrement = units;
          if ((first >> 3) != (limit >> 3) && !acquireRest(first, limit)) return std::nullopt;
          image->touch(first, limit);
        }
      }
    }
    return checkedView({image->base + extent.offset(), (size_t)extent.length()});
  } catch (...) { rethrowStorageReadError(); }
};

using ResidentRead = BasicResidentRead<false>;
using HookedResidentRead = BasicResidentRead<true>;

} // namespace luxir
