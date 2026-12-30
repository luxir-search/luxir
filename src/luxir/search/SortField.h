// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/query/MatchCounts.h"
#include "luxir/search/FieldComparator.h"
#include "luxir/search/IndexReader.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/log.h"
#include <atomic>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace luxir {

class ValueProgram;

enum class StringSortMode : uint8_t {
    DEFAULT,
    GLOBAL,
    SEGMENT
};

class SortField {
public:
    enum SortOrder {
        ASC,
        DESC
    };
    
private:
    std::string fieldName;
    SortOrder order;
    FieldComparator::MissingValue missingValue;
    const FieldType* fieldType;
    StringSortMode stringSortMode;
    // Missing literal (overrides missingValue's edge): the encoded column
    // value for numeric fields, the term for STRING/ID fields.
    std::optional<int64_t> missingNumber;
    std::optional<std::string> missingString;
    FieldComparator::MultiPick pick;
    inline static std::atomic<StringSortMode> stringSortModeOverride =
        StringSortMode::DEFAULT;
    
public:
    // Single constructor that always requires FieldType reference
    SortField(std::string_view field, const FieldType& fieldType, SortOrder order = DESC,
              FieldComparator::MissingValue missing = FieldComparator::MISSING_LAST,
              StringSortMode stringSortMode = configuredStringSortMode())
        : fieldName(std::string(field)),
          order(order),
          missingValue(missing),
          fieldType(&fieldType),
          stringSortMode(stringSortMode),
          pick(FieldComparator::defaultPick(order == DESC)) {
        assert(stringSortMode != StringSortMode::DEFAULT);
        auto& type = const_cast<FieldType&>(fieldType);
        type.requireCapability(FieldType::SORT, "sort", fieldName);
        if (!type.hasColumn()) {
            throw std::runtime_error("Sort field '" + fieldName + "' has no value column");
        }
    }
    
public:
    
    const std::string& getFieldName() const { return fieldName; }
    const FieldType& getFieldType() const { return *fieldType; }
    SortOrder getOrder() const { return order; }
    bool isReversed() const { 
        // For ascending order, we want smaller values first (not reversed)
        // For descending order, we want larger values first (reversed)
        return order == DESC; 
    }
    FieldComparator::MissingValue getMissingValue() const { return missingValue; }
    const std::optional<int64_t>& getMissingNumber() const { return missingNumber; }
    const std::optional<std::string>& getMissingString() const { return missingString; }
    FieldComparator::MultiPick getPick() const { return pick; }
    void setMissingNumber(int64_t encoded) { missingNumber = encoded; }
    void setMissingString(std::string_view term) { missingString = std::string(term); }
    void setPick(FieldComparator::MultiPick value) { pick = value; }

    // The transformed key (FieldComparator::KeyBatch space: smaller is
    // better) a doc without a value sorts as, for an int-column sort.
    int64_t missingKey() const {
        if (missingNumber.has_value()) {
            return isReversed() ? ~*missingNumber : *missingNumber;
        }
        return missingValue == FieldComparator::MISSING_FIRST
            ? std::numeric_limits<int64_t>::min()
            : std::numeric_limits<int64_t>::max();
    }
    StringSortMode getStringSortMode() const { return stringSortMode; }

    // This field under `mode`, keeping its missing placement and pick.
    SortField withStringSortMode(StringSortMode mode) const {
        assert(mode != StringSortMode::DEFAULT);
        SortField out = *this;
        out.stringSortMode = mode;
        return out;
    }

    static StringSortMode configuredStringSortMode() {
        StringSortMode override = stringSortModeOverride.load();
        if (override != StringSortMode::DEFAULT) return override;

        // Environment overrides are process settings. Resolve once instead
        // of scanning the environment for every sort specification.
        static const StringSortMode environmentMode = [] {
            const char* configured = std::getenv("LUXIR_STRING_SORT");
            if (configured == nullptr || *configured == '\0' ||
                std::string_view(configured) == "segment") {
                return StringSortMode::SEGMENT;
            }
            if (std::string_view(configured) == "global") {
                return StringSortMode::GLOBAL;
            }
            LOG_WARN("Ignoring invalid LUXIR_STRING_SORT='{}'; expected global or segment",
                     configured);
            return StringSortMode::SEGMENT;
        }();
        return environmentMode;
    }

    static StringSortMode setStringSortModeForTests(StringSortMode value) {
        return stringSortModeOverride.exchange(value);
    }
    
    std::unique_ptr<FieldComparator> createComparator(
        IndexReader& reader) const {
        auto fields = reader.field(fieldName);
        // Handle regular field types based on FieldType
        FieldType::Type type = const_cast<FieldType*>(fieldType)->type();
        if (FieldType::isNumericColumn(type)) {
            // INT, BOOLEAN and DATE sort on the raw column values.
            // FLOAT/DOUBLE columns store sortable bits whose int64 order
            // matches the floating point order, so the int comparator
            // works on the encoded values as-is.
            return std::make_unique<SimpleNumericFieldComparator>(
                isReversed(), missingValue, fields, missingNumber, pick
            );
        }
        switch (FieldType::storage(type)) {
            case FieldType::Storage::TERMS: {
                // Each segment holds a string field as terms with an ord
                // column or as a bytes column. An `index` change leaves both,
                // so the layouts come from the segments, not the schema. A
                // segment without the field fits either.
                bool terms = false;
                bool column = false;
                for (size_t i = 0; i < fields.size(); i++) {
                    const auto* info = fields.at(i);
                    if (info == nullptr) continue;
                    if (info->ordColumn() && info->terms()) terms = true;
                    else if (info->bytesColumn()) column = true;
                }
                if (terms && column) {
                    // Only the segment comparator reads both layouts; global
                    // ords cover term segments only.
                    return std::make_unique<SegmentOrdComparator>(
                        isReversed(), missingValue, fields, missingString, pick
                    );
                }
                if (column || (!terms && !const_cast<FieldType*>(fieldType)->isSet(FieldType::INDEX_DOCS))) {
                    return std::make_unique<StrColComparator>(
                        isReversed(), missingValue, fields, missingString, pick
                    );
                }
                // Global ords cannot place a literal that no segment
                // holds, so a missing literal always compares per segment.
                if (missingString.has_value() ||
                    (stringSortMode == StringSortMode::SEGMENT &&
                     reader.segments().size() > 1)) {
                    return std::make_unique<SegmentOrdComparator>(
                        isReversed(), missingValue, fields, missingString, pick
                    );
                }
                // Build OrdMap only if needed (multi-segment case)
                std::shared_ptr<OrdMap> ordMap;
                if (reader.segments().size() > 1) {
                    ordMap = reader.getOrdMap(fieldName);
                }
                return std::make_unique<GlobalOrdComparator>(
                    ordMap, isReversed(), missingValue, fields, pick
                );
            }

            default:
                throw std::logic_error("Unhandled sort storage");
        }
    }
};

// Where an EXPR sort clause's missing values sort: an edge, or a literal
// substituted for them (in the expression's int or double type).
struct SortExprMissing {
    FieldComparator::MissingValue edge = FieldComparator::MISSING_LAST;
    bool hasLiteral = false;
    int64_t intValue = 0;
    double doubleValue = 0.0;
};

class MatchKeys;

// Neighboring match keys that a list sorts by, all in the same direction.
struct MatchOrder {
    const MatchKeys* keys = nullptr;
    int64_t mask = 0;                    // their part of the counts (see MatchCost)
    MatchKey finest = MatchKey::MISSING; // the last of them
};

class SortClause {
public:
    enum Kind {
        COLUMN,
        SCORE,
        DOC,
        EXPR,
        MATCH
    };

private:
    Kind kind;
    SortField::SortOrder order;
    std::optional<SortField> sortField;
    const ValueProgram* valueProgram = nullptr;
    MatchOrder matchOrder;

    SortExprMissing exprMissing;

public:
    using ExprMissing = SortExprMissing;

    explicit SortClause(SortField field)
        : kind(COLUMN), order(field.getOrder()), sortField(std::move(field)) {}

    SortClause(Kind kind, SortField::SortOrder order)
        : kind(kind), order(order) {
        assert(kind == SCORE || kind == DOC);
    }

    SortClause(const ValueProgram& valueProgram, SortField::SortOrder order,
               SortExprMissing missing = {})
        : kind(EXPR), order(order), valueProgram(&valueProgram),
          exprMissing(missing) {}

    SortClause(const MatchOrder& matchOrder, SortField::SortOrder order)
        : kind(MATCH), order(order), matchOrder(matchOrder) {}

    const SortExprMissing& getExprMissing() const {
        assert(kind == EXPR);
        return exprMissing;
    }

    Kind getKind() const { return kind; }
    SortField::SortOrder getOrder() const { return order; }
    const SortField& getSortField() const {
        assert(kind == COLUMN);
        return *sortField;
    }
    const ValueProgram& getValueProgram() const {
        assert(kind == EXPR);
        return *valueProgram;
    }
    const MatchOrder& getMatchOrder() const {
        assert(kind == MATCH);
        return matchOrder;
    }
};

struct SortPlan {
    std::vector<SortClause> clauses;
    // The same as it was asked for, if the clauses leave out match keys that are equal for
    // all results, or have several in one.
    std::vector<SortClause> written;
    bool useFieldSort = false;
    bool rankNeedsScores = true;

    const std::vector<SortClause>& returned() const { return written.empty() ? clauses : written; }
};

} // namespace luxir
