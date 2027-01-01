# Dates and time zones

Luxir accepts ISO-8601 dates, numeric epoch values, and both Solr and
Elasticsearch/OpenSearch date-math syntax. Date fields support queries,
ranges, sorting, and facets. Use the built-in `_dt` template (`_dts` for
multiple dates), or define a date field explicitly. Partial dates match the
whole day or month they name. Set `time_zone` on a request for local date
queries and calendar buckets. Dates are stored as int64 counts since the Unix
epoch, in milliseconds by default. This page covers the
accepted forms, date math, and time zones; the
[query language](query-language.md#dates-in-expressions) has the grammar
corners and [faceting](faceting.md#date-histograms) has calendar buckets.

## Accepted date values

A date field's `unit` is `"ms"` (default) or `"ns"`, inherited from its parent
when omitted. Numeric ingest and query literals, including integer strings and
date-math anchors, use that unit by default. Numeric facet bounds, gaps, origins
and selected values also default to the field's unit; request flags can select
another input unit. ISO-8601 input converts to the
field's precision. For example:

```json
{"fields":{"event_time":{"type":"date","unit":"ns"}}}
```

Nanosecond ingest accepts values from `INT64_MIN+1` through `INT64_MAX-1`,
covering 1677-09-21 to 2262-04-11; the two extrema are reserved and rejected.
Numeric ms ingest rejects values outside years -32767 through 32767.

Query bounds outside the ns domain saturate to the reserved extrema, so an
upper bound above the domain includes everything and a lower bound above
it includes nothing. The extrema themselves are never stored values.

The unit is part of the field's signature. A schema update cannot change it
on an existing date definition, including an empty field or an inherited unit.

For default millisecond fields, date values and query examples use epoch
milliseconds (not a year) or ISO-8601 strings:

```
2024-06-25T10:30:00Z        a full instant, UTC
2024-06-25T10:30:00-05:00   a full instant with an offset
2024-06-25T10:30            no zone: UTC by default
2024-06-25                  a whole day
2024-06                     a whole month
1719311400000               epoch milliseconds
```

Match and range queries use a date's whole window at its literal precision.
Numeric literals name one field tick. `any_of` instead tests exact instants:
numbers are exact field ticks, ISO text uses its start rounded toward earlier
time, and members outside the field's stored domain are dropped.

A partial date names its whole window at its own granularity. Querying
`when_dt:2024-06` matches every instant in June; the range
`[2024-01 TO 2024-06]` covers January through June, endpoints included.

ISO fractions retain up to nine digits during parsing and date math; further
digits are truncated. Storage truncates to field precision, always toward
earlier time. For example, on a default millisecond field,
`1969-12-31T23:59:59.9999999999Z` stores as epoch millisecond `-1` and finds
that value when used as a query literal.

## Request flags and literal units

In `simple_query` and `instant_query`, a four-digit date value such as `2012`
means the whole calendar year, including when quoted. `released:2012-04` means
April and `released:>2012-04` starts in May. Other query forms read a bare
integer as epoch ticks in the field's unit or the request's literal unit.

The request and each operation wrapper accept a `flags` array with one date
mode. Subops inherit it unless they name a replacement:

| Name | Numeric date literal unit | Date output |
|---|---|---|
| `date_native` (default) | Each field's own unit. | Numeric, in each field's unit. |
| `date_iso` | Each field's own unit. | ISO-8601 strings in UTC. |
| `date_ms` | Milliseconds for every date field. | Numeric milliseconds. |
| `date_ns` | Nanoseconds for every date field. | Numeric nanoseconds. |

These units apply to that operation's query literals in every query dialect,
its domain queries/filters, and facet start/end/gap/origin/selected values.
For example, `date_ms` makes `stamp:2` mean epoch millisecond 2 on an ns field.
Match and range literals cover the input tick; `any_of` members still denote
one instant, floored to storage precision. ISO-8601 text is always accepted
and keeps its textual precision. Ingest is unaffected.

Numeric constants in value expressions and aggregate expressions always use
the date operand's native unit. The output mode applies to retrieved fields
in every document format, sort values, facet bucket IDs and bounds, group
keys and ranks, and DATE expression and aggregate results. Each operation
uses its own effective mode. Sorting, grouping and bucket identities always
use native values.

ISO output uses three fraction digits for ms fields, and the fewest of three,
six or nine digits that is exact for ns fields, including `.000` on a whole
second. Both JSON and gRPC receive string values. `date_ms` floors integer ns
values toward earlier time. `date_ns` rejects an ms date outside the ns range
with a request error naming its field. Integral date output can be sent back
as a numeric literal under the same mode.

Nanosecond timestamps commonly exceed JavaScript's safe integer range. Set
request-level `"flags": ["date_ns", "int64_str"]` (or use `date_native`) to
quote JSON int64/uint64 values outside +/- (2^53 - 1); smaller integers stay
numbers. Clients must accept either a number or a string for a 64-bit value.
This affects every integer in the search response, and leaves binary gRPC
values unchanged. See [request flags](http-api.md#packed-request-flags).

Date averages and percentiles remain doubles: numeric modes scale the double
without rounding, while ISO output floors to the source field's tick before
formatting. In numeric modes these are statistics, not instants, and are not
promised to be valid date literals. Non-finite or out-of-range DATE results
under `date_iso` are request errors. Lossy `date_ms` output can give sub-ms range buckets duplicate bounds;
those displayed IDs cannot identify a bucket for selection. See
[date histograms](faceting.md#date-histograms).

Naming `date_native` restores field-native literals and numeric output under
an overridden parent. `[]` inherits unchanged. Duplicate or conflicting names are errors.
See [JSON request flags](http-api.md#packed-request-flags) or
[protobuf flag words](grpc.md#packed-request-flags).

## Value expressions and aggregates

Date values retain their field unit through `def`, `min`, `max`, `avg`, and
`percentile`. Numeric offsets and `def` fallbacks use that unit; subtracting
two dates returns a numeric duration in their common unit. Combining ms and
ns dates converts the ms operand to ns, and any DATE result uses ns.
Conversion uses multiplication's existing overflow rules: per-document int64
overflow is an evaluation error, while aggregate expressions use wider intermediates.
`sum` rejects dates;
multiplication and division explicitly turn dates into numbers. Date averages
and percentiles keep their double numeric lane, including fractional ticks.

The calendar parts of a date (`year(d)`, `month(d)`, `day_of_week(d)`,
`hour(d, offset_minutes)`, and the others) are value-expression functions; see
[Value expressions](value-expressions.md#date-parts). They work in UTC or at a
fixed offset; use a date histogram for calendar buckets in a named zone.

## Date math

Anywhere a date is accepted in a query, date math is too. Both Solr and
Elasticsearch/OpenSearch syntaxes work without configuration. An expression
is an anchor (`NOW` / `now`, or any literal above) followed by add, subtract,
and round commands, evaluated left to right:

| Solr | Elasticsearch/OpenSearch | Meaning in Luxir |
|---|---|---|
| `NOW-30DAYS` | `now-30d` | Thirty days ago. |
| `NOW/DAY` | `now/d` | Today, as a whole-day window. |
| `NOW-1MONTH/MONTH` | `now-1M/M` | All of last month. |
| `2024-06-25T00:00:00Z+6MONTHS` | `2024-06-25T00:00:00Z\|\|+6M` | Six months after the given date. |

Solr syntax appends word units directly to the anchor (`DAYS`, `MONTHS`,
case-insensitive; `WEEKS` is a Luxir extension). Elasticsearch/OpenSearch
syntax uses one-letter units (`d`, `M`, case-sensitive: `M` is month, `m` is
minute), with `||` separating a literal date from its math. Math after `now`
needs no separator. `NOW` and `now` use one clock snapshot for the whole
request, so every clause in a request sees the same instant.

Rounding produces a window, and a range endpoint uses the appropriate edge
of it: `when_dt:>=NOW/DAY` means "from the start of today" and
`when_dt:<=NOW/DAY` means "through the end of today".

Round relative ranges that repeat, such as dashboard filters. `now-1h` moves
with every request millisecond, so a range with an unrounded `NOW` bound is
never cached: it is evaluated in full on every request. `now-1h/m` to `now/m`
is the same filter for a whole minute, so repeated requests reuse the cached
result. Pick the coarsest unit the use case tolerates; the rounded range can
include up to one unit more at each end than the unrounded one.

## Time zones

By default everything above is UTC. Set `time_zone` on a search request to
use another time zone for dates and date math:

```http
POST /collections/main/_search

{"time_zone": "America/Denver",
 "query": {"range": {"field": "when_dt", "gte": "NOW/DAY"}}}
```

(`time_zone` is a request-level setting: it sits beside the query, not inside
it, and applies to every date in the request.)

The zone can be an IANA name (case-sensitive) or a fixed offset such as
`+05:30`. It changes three things:

- Offset-less literals become local civil times: `2024-06-25` is the Denver
  day, not the UTC day.
- Rounding is local: `NOW/DAY` starts at Denver midnight.
- `DAY` and larger units add calendar time: across a daylight-saving change,
  `+1DAY` lands at the same local clock time even when that is 23 or 25
  physical hours away. Hours and smaller stay fixed physical durations.

`NOW`, numeric epoch values, and literals with `Z` or an explicit offset are
instants; the zone does not move them, only math applied to them.

Around a daylight-saving change, local times that do not exist are shifted
forward by the gap, and repeated local times take the earlier occurrence. In
the rare case where a zone change skips an entire calendar date, the request
still succeeds and returns a `date_granule_skipped` warning naming the date.

**Ingest is always UTC.** A document ingested with `"when_dt": "2024-06-25"`
is anchored at UTC midnight even if later queries use a zone. When the same
text must mean the same instant on both paths, write it with `Z` or an
explicit offset.

## Calendar dates (local_date)

A `date` is an instant, so a zone moves the day it falls on: a birthday
ingested as `1990-06-25` is UTC midnight, which is the evening of June 24 in
New York. For values that are calendar dates rather than instants (birthdays,
invoice and due dates), use the `local_date` type, or the `_ld` template
(`_lds` for multiple dates). It is stored exactly like `date` (epoch
milliseconds of UTC midnight, in the same column) and is returned the same
way; sorting, collapsing, and value expressions treat it as a date.

What differs is that the day never shifts:

- Ingest accepts only a whole day: `2024-06-25`, `2024-06` (its first day),
  epoch milliseconds that are a multiple of 86400000, or an instant that is
  exactly UTC midnight (`2024-06-25T00:00:00Z`). Any time of day is rejected
  rather than truncated, so a value such as `2024-06-25T23:30-05:00`, which
  is June 26 in UTC, fails the document instead of landing on a surprising
  day.
- Query literals and date math resolve in UTC, ignoring the request's
  `time_zone`: `birthday_ld:2024-06-25` is that date for every caller, and
  `NOW/DAY` is the current UTC date.
- Range facets bucket in the UTC calendar, ignoring both the request and
  the facet `time_zone`; `day` and `week` calendar gaps are fixed-width.

## Date histograms

Range facets bucket DATE fields with either a fixed gap in field units or a
calendar gap in the facet's zone. Set `"bounds": "data"` to derive the span
from matching values; each nested instance has its own extent. Explicit
`start` and `end` instead set a fixed span:

```http
POST /collections/main/_search

{
  "time_zone": "America/Denver",
  "query": {
    "range": {
      "field": "when_dt",
      "gte": "NOW/DAY-7DAYS"
    }
  },
  "ops": {
    "per_day": {
      "range_facet": {
        "field": "when_dt",
        "start": "NOW/DAY-7DAYS",
        "end": "NOW/DAY+1DAY",
        "calendar_gap": {
          "n": 1,
          "unit": "day"
        }
      }
    }
  }
}
```

Buckets are returned in order, zero counts included, with `[start, end)`
pairs in the field's unit as bucket ids. Nanosecond fields support one-ns
fixed gaps, including negative epoch values; DATA and EXPLICIT use the same
grid. An ns bucket's exclusive end may be `INT64_MAX`. Calendar buckets follow
the civil calendar: months vary in length, and a daylight-saving day is 23 or 25 hours
wide. Fixed gaps also step in local time when a zone is set: repeated lattice
times have both occurrences as fences, and skipped lattice times map to the
transition instant. With EXPLICIT bounds, the phase comes from the local time
of `start`. A facet may set its own `time_zone`; leaving it empty inherits the
request's. See [range facets](faceting.md#range-facets) for DATA widening,
`origin`, calendar alignment, DST behavior and limits.

## Range index for timestamps

A DATE field is always stored as a column. `index: "range"` also builds a
points index, a sorted (value, doc) copy of the same values. Without it,
ranges and counts use the column's per-block and per-leaf min/max zones:
blocks wholly inside or outside the range are counted or skipped from those
zones, and only the few values near each range bound are decoded. That works
when documents arrive in roughly time order, as event and log timestamps do,
because each block then spans a short slice of time.

Measured on 4M events over 30 days in one segment (gcc-release, median
per-segment latency; counts are hit totals, filters iterate every match):

| Arrival order | Column bytes/value | Points bytes/value | Count, column only | Count, with points | 1 h filter, column only | 1 h filter, with points | 7 d filter, column only | 7 d filter, with points |
|---|---|---|---|---|---|---|---|---|
| time-sorted | 1.98 | 2.48 | 6 us | 0.3 us | 61 us | 7 us | 2.4 ms | 2.2 ms |
| 1 h jitter | 3.03 | 4.23 | 29-40 us | 0.3 us | 112 us | 39 us | 2.5 ms | 2.7 ms |
| random | 4.07 | 5.23 | 4.4-4.9 ms | 0.3 us | 14 ms | 39 us | 20 ms | 3.3 ms |

Windows of a day or more filter at about the same speed either way on
time-ordered data, since collecting the matches dominates. Omit
`index: "range"` on a timestamp whose documents arrive in time order: the
points index more than doubles the field's storage to save a few
microseconds per segment on counts and tens of microseconds on narrow
filters. Keep it for dates that arrive in no particular order (birth dates,
due dates, backfilled data), where the zones prune nothing and every query
decodes the whole column.

## Time clustering

Range filters and histograms on a DATE field are cheapest when each segment's
values arrive roughly in time order, so that each 4096-value block of the
column covers a short time span and whole blocks can be skipped. Check this
per segment with `GET /collections/{collection}/_stats?columns=true`: a
`zone_overlap` near 1 means the blocks tile the segment's time range; one near
the block count means arrival order is effectively random, and such a field
is one that `index: "range"` (above) pays for. See
[operations.md](operations.md#column-zone-statistics).
