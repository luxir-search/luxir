// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/NumericPrefix.h"
#include "luxir/query/QueryBuilder.h"

#include <array>

#include <glaze/util/fast_float.hpp>

namespace luxir {
namespace {

using Intervals = NumericPrefix::Intervals;

constexpr auto POW10 = [] {
  std::array<uint64_t, 19> powers{};
  powers[0] = 1;
  for (size_t i = 1; i < powers.size(); i++) powers[i] = powers[i - 1] * 10;
  return powers;
}();

[[noreturn]] void invalidNumericPrefix(const FieldType& type, std::string_view field, std::string_view text) {
  if (type.type() == FieldType::DECIMAL) coerce::throwCoerce(field, coerce::scalarVal(text), "a decimal literal");
  coerce::throwParseNumber(field, text, type.type() == FieldType::INT ? "an integer" : "a number");
}

void fixedPrefix(Intervals& out, std::string_view text, int scale, size_t fractional,
                 bool dotted, bool negative) {
  coerce::DecimalError error;
  auto value = coerce::parseScaledDecimal(text, scale, coerce::DecimalRounding::EXACT, error);
  if (!value) return;

  uint64_t lo = negative ? 0 - (uint64_t)*value : (uint64_t)*value;
  uint64_t limit = (uint64_t)INT64_MAX + negative;
  uint64_t width = POW10[(size_t)scale - std::min((size_t)scale, fractional)];
  for (;;) {
    uint64_t hi = lo + std::min(width - 1, limit - lo);
    if (!negative) {
      out.push_back({(int64_t)lo, (int64_t)hi});
    } else if (hi > 0) {
      // A scaled integer has no negative zero.
      out.push_back({(int64_t)(0 - hi), (int64_t)(0 - std::max(lo, uint64_t(1)))});
    }
    if (dotted || lo == 0 || lo > limit / 10) break;
    lo *= 10;
    width *= 10;
  }
  if (negative) std::ranges::reverse(out);
}

// The decimal fence is coefficient * 10^power. Only the power varies by decade.
struct Coefficient {
  uint64_t value;
  char text[20];
  size_t digits;
  uint64_t aligned;

  explicit Coefficient(uint64_t value) : value(value) {
    digits = (size_t)(std::to_chars(text, text + sizeof(text), value).ptr - text);
    aligned = value * POW10[18 - digits];
  }
};

template<typename T>
int64_t encode(T value) {
  if constexpr (std::is_same_v<T, float>) return floatToSortableInt32(value);
  else return doubleToSortableInt64(value);
}

// The encoded first value whose shortest decimal is at least the fence.
// Also report equality for a prefix longer than any shortest significand.
struct Fence {
  int64_t first;
  bool equal = false;
};

template<typename T>
Fence decimalCeil(const Coefficient& coefficient, int64_t power) {
  using Limits = std::numeric_limits<T>;
  if (coefficient.value == 0) return {0, true};
  int64_t order = power + (int64_t)coefficient.digits - 1;
  if (order > Limits::max_exponent10) return {encode(Limits::infinity())};
  if (order < Limits::min_exponent10 - Limits::max_digits10) return {1};
  if (power >= 0 && order < Limits::max_digits10) {
    // At this precision an integer is its own shortest decimal.
    uint64_t integer = coefficient.value * POW10[(size_t)power];
    if (integer <= (uint64_t(1) << Limits::digits)) return {encode((T)integer), true};
  }

  // Use the same decimal-to-binary conversion as parsing text in T, with the
  // digits already parsed. The digit view also supplies its exact fallback.
  glz::fast_float::parsed_number_string number;
  number.mantissa = coefficient.value;
  number.exponent = power;
  number.valid = true;
  number.integer = {coefficient.text, coefficient.digits};
  T rounded;
  glz::fast_float::from_chars_advanced(number, rounded);
  if (rounded == 0) return {1};
  int64_t encoded = encode(rounded);
  if (!std::isfinite(rounded)) return {encoded};

  char text[32];
  const char* end = std::to_chars(text, text + sizeof(text), rounded, std::chars_format::scientific).ptr;
  const char* e = std::find((const char*)text, end, 'e');
  int exponent = 0;
  std::from_chars(e + (e[1] == '+' ? 2 : 1), end, exponent);
  if (exponent != order) return {encoded + (exponent < order)};

  uint64_t printed = 0;
  size_t digits = 0;
  for (const char* p = text; p != e; p++) {
    if (*p == '.') continue;
    printed = printed * 10 + (*p - '0');
    digits++;
  }
  printed *= POW10[18 - digits];
  // Only r can be on the wrong side of the fence: shortest text round-trips,
  // and rounding is monotone. If its text is below the fence, skip r.
  return {encoded + (printed < coefficient.aligned), printed == coefficient.aligned};
}

template<typename T>
void floatingPrefix(Intervals& out, std::string_view whole, std::string_view fraction,
                    bool dotted, bool negative) {
  std::string digits(whole);
  digits.append(fraction);
  std::string_view significant(digits);
  significant.remove_prefix(std::min(significant.find_first_not_of('0'), significant.size()));
  size_t kept = std::min(significant.size(), (size_t)std::numeric_limits<T>::max_digits10);
  // At this precision the only possible shortest decimal in the interval
  // is the lower fence itself, with trailing zeroes supplied by padding.
  bool exact = significant.size() > kept;
  if (exact && significant.substr(kept).find_first_not_of('0') != std::string_view::npos) return;
  uint64_t value = 0;
  for (char digit : significant.substr(0, kept)) value = value * 10 + (digit - '0');

  Coefficient lower(value), upper(value + 1);
  int64_t power = (int64_t)(significant.size() - kept) - (int64_t)fraction.size();
  bool decades = !dotted && value != 0;
  int64_t infinity = encode(std::numeric_limits<T>::infinity());
  if (decades) {
    int64_t count = std::numeric_limits<T>::max_exponent10 - power - (int64_t)lower.digits + 2;
    if (count > 0) out.reserve((size_t)count);
  }
  do {
    Fence lo = decimalCeil<T>(lower, power);
    if (lo.first == infinity) break;
    int64_t hi = exact ? lo.first + lo.equal - 1 : decimalCeil<T>(upper, power).first - 1;
    if (lo.first <= hi) {
      if (!out.empty() && out.back().hi + 1 >= lo.first) out.back().hi = hi;
      else out.push_back({lo.first, hi});
    }
    power++;
  } while (decades);
  if (negative) {
    for (auto& [lo, hi] : out) {
      // Sortable encoding reflects +0 to -0 and preserves adjacency.
      auto first = -1 - hi;
      hi = -1 - lo;
      lo = first;
    }
    std::ranges::reverse(out);
  }
}

} // namespace

std::optional<NumericPrefix> NumericPrefix::parse(std::string_view text) {
  auto digits = text;
  bool negative = digits.starts_with('-');
  if (negative || digits.starts_with('+')) digits.remove_prefix(1);
  auto point = digits.find('.');
  bool dotted = point != std::string_view::npos;
  auto whole = digits.substr(0, point);
  auto fraction = dotted ? digits.substr(point + 1) : std::string_view();
  auto decimalDigits = [](std::string_view part) {
    return std::ranges::all_of(part, [](char c) { return c >= '0' && c <= '9'; });
  };
  if ((whole.empty() && fraction.empty()) || !decimalDigits(whole) || !decimalDigits(fraction)) return std::nullopt;
  return NumericPrefix(text, whole, fraction, dotted, negative);
}

NumericPrefix::Intervals NumericPrefix::intervals(const FieldType& type) const {
  assert(supports(type) && accepts(type));
  Intervals intervals;
  if (whole.size() > 1 && whole.front() == '0') return intervals;
  if (type.type() == FieldType::FLOAT) floatingPrefix<float>(intervals, whole, fraction, dotted, negative);
  else if (type.type() == FieldType::DOUBLE) floatingPrefix<double>(intervals, whole, fraction, dotted, negative);
  else {
    int scale = type.type() == FieldType::DECIMAL ? static_cast<const DecimalFieldType&>(type).scale : 0;
    fixedPrefix(intervals, text, scale, fraction.size(), dotted, negative);
  }
  return intervals;
}

Query* QueryBuilder::createPrefixQuery(const ResolvedFieldHandle& target, std::string_view prefix,
                                      int32_t maxExpansions, bool caseInsensitive) {
  FieldType& type = *target.fieldType;
  std::string_view field = target.physicalName;
  if (NumericPrefix::supports(type)) {
    if (!type.hasColumn()) {
      throw RequestError(std::format("Prefix query field '{}' is not column-stored", field));
    }
    if (prefix.empty()) return createExistsQuery(target);
    auto parsed = NumericPrefix::parse(prefix);
    if (!parsed || !parsed->accepts(type)) invalidNumericPrefix(type, field, prefix);
    auto intervals = parsed->intervals(type);
    if (intervals.empty()) return matchNoDocs();
    if (intervals.size() == 1) {
      return pool.make<NumericPredicateQuery>(poolCopy(field), intervals.front().lo, intervals.front().hi);
    }
    return pool.make<NumericPredicateQuery>(
        poolCopy(field), pool.copy_span(std::span(intervals.data(), intervals.size())), &pool);
  }

  if (maxExpansions < 0) {
    throw std::runtime_error(std::format(
        "Prefix query max_expansions must not be negative (got {})", maxExpansions));
  }
  type.requireCapability(FieldType::PREFIX | (caseInsensitive ? FieldType::PATTERN : 0u),
                         "Prefix query", field);
  if (!type.indexed()) {
    throw std::runtime_error(std::format("Prefix query requires an indexed field: {}", field));
  }
  field = poolCopy(field);
  prefix = normalizeLiteral(target, prefix, false);
  checkLiteralPrefix("Prefix", field, prefix, prefix.size() - target.flatPrefix.size());
  if (caseInsensitive) {
    return makeCaseInsensitiveTerm(AutomatonQuery::Kind::PREFIX, target, field, prefix, 1.0f, maxExpansions);
  }
  return pool.make<PrefixQuery>(field, PackedTerm::fitPrefix(type.longTerms, prefix), maxExpansions);
}

} // namespace luxir
