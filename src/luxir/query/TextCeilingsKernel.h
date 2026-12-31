// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "Query.h"
#include "TypoQuery.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/util/ByteBlock.h"

// The inner work of TextCeilings (TypoCeilings.inc): which documents of a window can reach a
// floor by what its tables have for them, 64 at a time.
namespace luxir::ceilings {

struct alignas(64) Bytes : std::array<uint8_t, 64> {};

// Readings of words, from the strictest one on. All words of a document count with the factor of
// the same one.
inline constexpr size_t READINGS = 3;
using ByReading = std::array<ByteTable, READINGS>;

// Terms of a field that the same readings allow, by what they need.
struct Class {
  int32_t place;
  int32_t places;
  int32_t field;
  bool literal = false;                 // all of its documents have the word as typed
  bool wholeLiteral = false;            // those with the whole word do
  bool everyday = false;                // all of the terms are everyday words
  const uint64_t* bits = nullptr;       // of the window
  const uint64_t* wholeBits = nullptr;  // those with the whole word among completions, if it matters
  uint8_t reading = 0;  // the strictest one that allows it
  // By the strictest reading that the document can have, from that one on.
  ByReading text;
  ByReading wholeText;
  ByReading unit;
};

struct Field {
  const uint8_t* flat = nullptr;
  const NormsReader* packed = nullptr;
  int64_t round = 0;  // the last one that asked for its lengths
  // Closeness by the sum of what one occurrence gives at each place.
  ByteTable start;
  ByteTable whole;
  // Closeness needs a run, and here all places are in the same one.
  bool together = false;
  bool single = false;  // a run of one slot can earn start or whole
  uint64_t telling = 0;  // of the word: who has a term that is no everyday word
  bool used = false;
};

// What is known of 64 documents, whichever they are.
struct Word {
  uint64_t docs;                     // that are asked for
  Bytes factor;                      // codes of `needs`, if there are factors
  std::span<Bytes> lengths;          // by field, if it has one of the classes
  std::span<uint64_t> here, whole;   // by class of the window: who has it, and who has the word whole
  std::array<uint64_t, TypoQuery::MAX_OMISSIONS> lacking;  // so many places
};

struct State {
  int32_t maxDoc;
  size_t places;
  std::span<Field> fields;
  // Of the fields of a place the best one counts, and the others by the tie.
  float tie;
  ByteTable best;
  ByteTable others;
  bool close;  // whether closeness can give something
  size_t positionalOmissions = 0;
  bool shortLast = false;

  // Of the parent's factors, if any. Several are added up by their deficits, to one code.
  std::span<const ScoreFloorProvider::Coded> coded;
  std::span<ByteTable> deficits;
  std::span<ByteTable> needs;  // by the places that are lacked, and there by the code
  std::span<ByteTable> hopeless;  // the same: 1 where even the most that such a document can have is too little

  bool byReading = false;      // whether their factors differ

  // Of the window.
  std::span<const Class*> found;  // by place, and there by field
  size_t count = 0;               // of them
  std::array<const uint64_t*, TypoQuery::MAX_OMISSIONS> lacking;  // the documents that lack so many places
  size_t omitted = 0;                                             // of them

  int64_t round = 0;  // documents are asked for in rounds of up to 64
  Word word;
  Word side;                    // of those from several words, side by side
  std::span<uint64_t> present;  // by place and field, of the word
  std::span<uint64_t> literal;
  std::span<const size_t> optional;  // the ones of literal where closeness does not need the word
  std::span<Bytes> units;       // by field
};

// Drops the documents of a window that cannot reach the floor. Returns how many the factors
// alone drop.
using KeepFn = uint64_t (*)(State& state, std::span<uint64_t> bits, int32_t start);

struct Kernel {
  const char* name;
  KeepFn keep;
};

// Kernels that this CPU can run, from the portable one to the fastest. They all keep the same
// documents.
std::span<const Kernel> supported();

} // namespace luxir::ceilings
