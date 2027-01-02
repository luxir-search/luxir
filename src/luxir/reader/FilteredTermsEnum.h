// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

#include "ScanAllowance.h"
#include "TermsEnum.h"
#include "luxir/util/screaming.h"

namespace luxir {

// Forward-only filter over a TermsEnum. Accepted positions keep the underlying
// cursor exposed so callers can build DocsEnum from the current term.
class FilteredTermsEnum {
public:
  // Terms are sorted, so the scan can stop the moment a term proves no later
  // term can be accepted (END), rather than rejecting to the end of the field.
  enum class Status { ACCEPT, REJECT, END };

protected:
  TermsEnum& te;
  bool started = false;
  bool exhausted = false;
  // Set when the scan exhausted its allowance instead of at the end of its
  // candidates, so the accepted terms so far are not the whole set.
  bool stoppedAtLimit = false;
  // Dictionary terms classified so far, accepted or not.
  int64_t visitedTerms = 0;
  int64_t reported = 0;
  int64_t sliceEnd = std::numeric_limits<int64_t>::max();
  ScanAllowance* allowance = nullptr;

  bool extendSlice() {
    int64_t next = allowance->charge(visitedTerms - reported);
    reported = visitedTerms;
    sliceEnd = visitedTerms + next;
    if (next == 0) allowance = nullptr;
    return next != 0;
  }

  bool finish() {
    if (allowance != nullptr) {
      auto* source = allowance;
      allowance = nullptr;
      if (source->charge(visitedTerms - reported) == 0) stoppedAtLimit = true;
      reported = visitedTerms;
    }
    exhausted = true;
    return false;
  }

  bool finishAtLimit() {
    stoppedAtLimit = true;
    return finish();
  }

public:
  explicit FilteredTermsEnum(TermsEnum& te) : te(te) {}

  // Install before the first next(); a null source leaves the scan unlimited.
  void setAllowance(ScanAllowance* source) {
    allowance = source;
    sliceEnd = source ? 0 : std::numeric_limits<int64_t>::max();
  }
  bool stoppedAtVisitLimit() const { return stoppedAtLimit; }
  int64_t termsVisited() const { return visitedTerms; }

  // Underlying enum at the current accepted term.
  TermsEnum& terms() { return te; }

  PackedTerm term() const { return te.term(); }
  std::string_view termView() const { return (std::string_view) te.term(); }

  // Per-term score of the currently accepted term.
  virtual float currentScore() const { return 1.0f; }

  // Advance to the next accepted term, returning false when the scan is
  // exhausted.  After a true return, term()/terms()/currentScore() are valid.
  // A false return is final: subclasses track state about the term they last
  // classified, and the underlying enum may have moved past it by the time the
  // scan gave up, so advancing again would reason from a term that is no longer
  // there.
  virtual bool next() = 0;

  using DocsBounds = std::optional<std::pair<TermsEnum::DocsPoint, TermsEnum::DocsPoint>>;
  // An interval can describe its accepted lists without a walk.
  virtual bool docsBounds(DocsBounds&) { return false; }

  // What all accepted terms begin with, as far as it is known.
  virtual std::string_view fixedBeginning() const { return {}; }

  // After next(): how many terms, the current one first, are known to be
  // accepted without looking at them. More than one means all that are left in
  // the term block; the caller handles them through the ord-indexed accessors
  // of terms() and leaves it on the last of them.
  virtual int32_t acceptedRun() { return 1; }

  // After next(): whether about `terms` more are all that can be accepted.
  // False when that is not known without scanning.
  virtual bool endsWithin(int32_t) const { return false; }
};

// Drives a scan that classifies every term the dictionary hands it, one
// virtual call per term.  Enums that can prove whole runs of terms unacceptable
// implement next() directly instead, so that they can skip and can fuse the
// per-term work into one loop; they are not ScanTermsEnum and so cannot silently
// inherit an accept() that nothing calls.
class ScanTermsEnum : public FilteredTermsEnum {
protected:
  // Position `te` on the first candidate term.
  virtual bool seekStart() { return te.nextTerm(); }

  // Classify the term `te` is currently positioned on.
  virtual Status accept() = 0;

public:
  using FilteredTermsEnum::FilteredTermsEnum;

  bool next() final {
    if (exhausted) return false;
    if (!started) {
      started = true;
      if (!seekStart()) return finish();
    } else {
      if (!te.nextTermInScan()) return finish();
    }
    for (;;) {
      if (visitedTerms >= sliceEnd) [[unlikely]] {
        if (!extendSlice()) return finishAtLimit();
      }
      visitedTerms++;
      switch (accept()) {
        case Status::ACCEPT: return true;
        case Status::END:    return finish();
        case Status::REJECT: break;
      }
      if (!te.nextTermInScan()) return finish();
    }
  }
};

// A scan of one interval: from its first term on, every term is accepted up to
// the first one past its end.
class IntervalTermsEnum : public ScanTermsEnum {
protected:
  // Whether this term, not before the current one, is still in the interval.
  virtual bool acceptsUpTo(std::string_view later) const = 0;
  virtual TermsEnum::DocsPoint docsEnd() = 0;

  TermsEnum::DocsPoint docsEnd(std::optional<std::string_view> upper, bool inclusive) {
    if (upper && te.seekCeil(*upper)) return te.docsPoint(inclusive && termView() == *upper);
    const auto& last = te.dictionaryRuns().back();
    return {&last, last.docs.bytes};
  }

public:
  using ScanTermsEnum::ScanTermsEnum;

  // The first term's start and the last term's end, possibly in different runs.
  bool docsBounds(DocsBounds& bounds) final {
    if (seekStart() && acceptsUpTo(termView())) {
      auto first = te.docsPoint(false);
      bounds.emplace(first, docsEnd());
    }
    return true;
  }

  int32_t acceptedRun() final {
    int32_t left = te.termsLeftInBlock();
    if (left == 1 || visitedTerms + left - 1 > sliceEnd
        || !te.laterIntervalBlockStarts(1, [&](std::string_view term) { return acceptsUpTo(term); })) return 1;
    visitedTerms += left - 1;
    return left;
  }

  bool endsWithin(int32_t terms) const final {
    return !te.laterIntervalBlockStarts(terms / Postings::TERMS_BLOCK_SIZE + 1,
                                        [&](std::string_view term) { return acceptsUpTo(term); });
  }
};

// Accepts every term that begins with `prefix`.
class PrefixTermsEnum final : public IntervalTermsEnum {
  std::string_view prefix;

protected:
  bool seekStart() override { return te.seekCeil(prefix); }

  Status accept() override {
    return termView().starts_with(prefix) ? Status::ACCEPT : Status::END;
  }

  bool acceptsUpTo(std::string_view later) const override { return later.starts_with(prefix); }
  TermsEnum::DocsPoint docsEnd() override {
    std::string successor;
    return IntervalTermsEnum::docsEnd(TermInterval::prefix(prefix, successor).upper, false);
  }

public:
  PrefixTermsEnum(TermsEnum& te, std::string_view prefix)
    : IntervalTermsEnum(te), prefix(prefix) {}
};

// Accepts terms in [lower, upper] under byte order; either end may be open
// (nullopt) or exclusive.  Terms are sorted, so the scan seeks to the lower
// endpoint and stops at the first term past the upper one.
class RangeTermsEnum final : public IntervalTermsEnum {
  std::optional<std::string_view> lower;
  std::optional<std::string_view> upper;
  bool includeLower;
  bool includeUpper;

protected:
  bool seekStart() override {
    if (!lower.has_value()) return te.nextTerm();
    if (!te.seekCeil(*lower)) return false;
    if (!includeLower && termView() == *lower) return te.nextTerm();
    return true;
  }

  bool acceptsUpTo(std::string_view later) const override {
    if (!upper.has_value()) return true;
    int cmp = later.compare(*upper);
    return cmp < 0 || (cmp == 0 && includeUpper);
  }

  Status accept() override { return acceptsUpTo(termView()) ? Status::ACCEPT : Status::END; }
  TermsEnum::DocsPoint docsEnd() override { return IntervalTermsEnum::docsEnd(upper, includeUpper); }

public:
  RangeTermsEnum(TermsEnum& te, std::optional<std::string_view> lower, bool includeLower,
                 std::optional<std::string_view> upper, bool includeUpper)
    : IntervalTermsEnum(te), lower(lower), upper(upper),
      includeLower(includeLower), includeUpper(includeUpper) {}
};

// Accepts an explicit sorted unique term set. Dictionary seeks and candidate
// advancement both move forward; when the dictionary lands past a requested
// term, galloping skips the corresponding run in the provided set.
class ExplicitTermsEnum final : public FilteredTermsEnum {
  const std::string_view* candidate;
  const std::string_view* end;

public:
  ExplicitTermsEnum(TermsEnum& te, std::span<const std::string_view> terms)
    : FilteredTermsEnum(te), candidate(terms.data()),
      end(terms.data() + terms.size()) {}

  bool next() override {
    if (exhausted) return false;
    if (started) {
      candidate++;
      if (candidate == end || !te.nextTerm()) return finish();
    } else {
      started = true;
      if (candidate == end || !te.seekCeilForward(*candidate)) return finish();
    }

    while (candidate != end) {
      if (visitedTerms >= sliceEnd) [[unlikely]] {
        if (!extendSlice()) return finishAtLimit();
      }
      visitedTerms++;
      std::string_view indexed = termView();
      if (indexed == *candidate) return true;
      if (*candidate < indexed) {
        candidate = screaming::gallopLowerBound(candidate + 1, end, indexed);
        if (candidate != end && *candidate == indexed) return true;
      }
      if (candidate != end && !te.seekCeilForward(*candidate)) return finish();
    }
    return finish();
  }

  bool endsWithin(int32_t terms) const override { return end - candidate <= terms; }
};

} // namespace luxir
