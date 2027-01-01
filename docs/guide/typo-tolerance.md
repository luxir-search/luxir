# Typo tolerance

People type `blade runer`, `wifi` for *Wi-Fi*, and `handmaids tale` without the
apostrophe. With typo tolerance those searches find what was meant, and
documents that have the words as typed usually still come first.

Two queries for a search box have it:

| Query | Typos |
|---|---|
| [`simple_query`](query-reference.md#simple-query) | off, `"typos": true` turns them on |
| [`instant_query`](query-reference.md#instant-query) | on, for [results that appear while someone types](instant-search.md) |

It is not only for plain lists of words. Both queries also correct words in groups,
alternatives and named fields. With the name `author` in
[`qualifiers`](query-reference.md#qualifiers), `author:(atwod | herbrt) -messiah` finds the
books of *Atwood* and *Herbert* without *Dune Messiah*. See
[Typo-tolerant instant search for power users](instant-search.md#typo-tolerant-instant-search-for-power-users).

There is nothing to prepare in the index: it works on the text fields that are
there already. This page shows what is found, which fields suit it, and what to
change if it finds too much or too little. The
[reference](query-reference.md#typos) has every setting.

## Try it

Index a few books. The `_name` template suits titles as well as names, for a
reason that comes [below](#choose-the-fields).

```http
POST /collections/library/_update

{
  "docs": [
    {"id":"1","title_name":"Blade Runner 2: The Edge of Human","author_name":"K. W. Jeter"},
    {"id":"2","title_name":"Dune","author_name":"Frank Herbert"},
    {"id":"3","title_name":"Dune Messiah","author_name":"Frank Herbert"},
    {"id":"4","title_name":"Children of Dune","author_name":"Frank Herbert"},
    {"id":"5","title_name":"Fahrenheit 451","author_name":"Ray Bradbury"},
    {"id":"6","title_name":"The Handmaid's Tale","author_name":"Margaret Atwood"},
    {"id":"7","title_name":"The Running Grave","author_name":"Robert Galbraith"},
    {"id":"8","title_name":"Wi-Fi Networks at Home","author_name":"Dana Whitlock","sku_s":"AB-1200"},
    {"id":"9","title_name":"WiFi Security","author_name":"Omar Reyes","sku_s":"AB-1210"}
  ],
  "commit": {}
}
```

Then search with three mistakes in three words:

```http
POST /collections/library/_search

{
  "query": {
    "simple_query": {
      "q": "handmaids tael atwod",
      "fields": ["title_name","author_name"],
      "operator": "and",
      "typos": true
    }
  },
  "fields": ["id"],
  "highlight": {"fields": ["title_name","author_name"]}
}
```

```json
{
  "docs": [
    {
      "id": "6",
      "_highlight_": {
        "author_name": [
          "Margaret <em>Atwood</em>"
        ],
        "title_name": [
          "The <em>Handmaid&#39;s</em> <em>Tale</em>"
        ]
      }
    }
  ]
}
```

Each word may match in any of the fields. [Highlighting](searching.md#highlighting-matches)
marks the words that were found, so users see why a result is there.

## What is found

- **Misspelled words:** a letter added, left out or changed, or two neighbors
  swapped, the first letter included. Words of 5 letters or more may have one such
  mistake, and from 9 letters on two.
- **Words nobody uses** get help earlier, from 4 and 7 letters on: `dnue` is in no
  document, so it finds *Dune*. The same goes for a word that is rare beside a
  similar one.
- **Split and joined words:** `bladerunner` finds *Blade Runner*, and `wifi`, `wi-fi` and
  `wi fi` find each other. A word in more than 1,000 documents that are also more than 1
  in 800 is not split. A word already in the index is not split in a field where both
  halves are very common (each in more than 1,000 documents and more than 1 in 20): `asan`
  does not find every text with "as an". Other fields still split it: `the oldman and the
  sea` finds *The Old Man and the Sea* by its title, even if many descriptions have "old"
  and "man". If both halves have only one or two letters, as in `isa`, one such field is
  enough, and no field splits the word. All fields split it, however common the halves, if
  one of them has the pair in at least 1,000 times as many documents as the word, as is
  likely for `tobe`. That applies once the word is finished: while it is typed, `thema`
  also finds *The Matrix*.
- **Numbers in text** are words like any others. `fahrenheit 452` does not find
  *Fahrenheit 451*, as three digits are too short, but `1948` finds a title with
  *1984* if no document has 1948. `"no_edits": "digits"` keeps every digit as it was
  typed. For years and sizes, a field of their own to
  [filter](query-reference.md#qualifiers) by is better still.

### What another spelling costs

What was typed counts most. If it is in the index, a document with another spelling
mostly gets a part of the score. If it is nowhere, the nearest spelling mostly counts
in full:

| Typed | The index has | Other spelling counts |
|---|---|---|
| `wifi` | *WiFi Security*, *Wi-Fi Networks* | *Wi-Fi* a half, for the changed spacing |
| `blade` | *Blade Runner*, *Blaze of Glory* | *Blaze* a fifth, for the changed letter |
| `blaed` | *Blade Runner* | *Blade* in full |
| `bladerunner` | *Blade Runner* | *Blade Runner* in full |

If several spellings are possible for a word that is nowhere, each mistake more than
the nearest one has leaves a quarter of the score. A forgotten space is the smallest
mistake of all if the two words are together in more documents than any word that is
one letter away: `startrek` finds *Star Trek* before *Starred*, which is two letters
away. The same holds while the second word is still being typed, as in `bladeru`. The
[reference](query-reference.md#typos) has the exact rules.

Initials are a matter of spacing too. `jrr tolkien` finds *J. R. R. Tolkien* and `h m s
pinafore` finds *HMS Pinafore*: such a word counts a half. The letters have to stand
directly beside the name, once that is typed. `ymca` finds *Y.M.C.A.*, in full if the
index has no *YMCA*.

A word for `&` is no mistake: `procter and gamble` finds *Procter & Gamble*. The
[reference](query-reference.md#optional-between-its-neighbors) says when, and how to list
other words than `and`.

Two words that exist can still be wrong together. If nothing matches `harry poter`,
although some document has the name *Poter*, then *Potter* counts in full: it follows
*Harry* far more often than *Poter* does. If a document has both words as typed, *Potter*
counts a fifth as usual. [Few results](query-reference.md#few-results) has the exact rule.

### What is never corrected

| Typed | Why |
|---|---|
| `"blade runer"` | Quotes ask for exactly these words. |
| `dune -mesiah` | An exclusion that guessed could hide good results. |
| `year:1965`, where `year` searches a number field | The value `1965` is exact. |
| `mess*`, `mesiah~` | The pattern says itself what may differ. |
| `AB-1201`, in a string filter without `typos` on the name | String filters leave typos alone by default. |

With `typos` on a string filter's name, `brand:nkie` can find `Nike`, and
`genre:scifi` can find `sci-fi`. If the exact value is absent, `brand:IBM`
can find `ibm` even when edits are disallowed for the word. The list reports
that as `other_case`. For a part number, set `"no_edits": ["digits"]` to keep
its digits.

## Choose the fields

**Text without stemming works best.** Corrections are looked up among the indexed
terms, and stemming shortens those: a `_t` field has *Running* as `run`, which is
three letters away from `runing`. In a `_name` field it is `running`, one letter
away.

| Field | `running` | `runing` |
|---|---|---|
| `title_t` | finds *The Running Grave* | finds nothing |
| `title_name` | finds it | finds it |

Titles, names, brands and categories belong in `_name` fields, or in `_un` fields
if accents should count. For long text, stemming is often worth more than
corrections. Then have both: a [variant](schema.md#field-variants) indexes the same
value a second time. That is not meant for a box that searches while people type, where
only [the title](instant-search.md#find-other-endings-of-a-word) should have such a
variant. For questions that are sent once they are complete, `simple_query` with
`"typos": true` on a field with stemming works well. For questions while people type, see
[Questions and whole sentences](instant-search.md#questions-and-whole-sentences).

**String and id fields match whole values.** List them beside the text
fields to let people paste a part number into the same box. With
`"fields": ["title_name","sku_s"]`, `AB-1210` finds the one book, and
`wify AB-1210` does too: only the word is corrected. While someone types, the
beginning of a value is enough for `instant_query`: `AB-12` finds both books that have
such a number.

A named string filter in `instant_query` tries the exact value, other letter
case, and, at the caret, a beginning in that order. A named ID filter uses
the typed case.

## When a word is not there at all

`dune messiah paperback` matches no book, however it is spelled. `instant_query`
then goes on with documents that lack one of the words, and after that two:

```http
POST /collections/library/_search

{
  "query": {
    "instant_query": {
      "q": "dune messiah paperback",
      "fields": ["title_name","author_name"]
    }
  },
  "fields": ["title_name"],
  "count_limit": -1
}
```

```json
{
  "found": 3,
  "found_complete": 0,
  "docs": [
    {
      "title_name": "Dune Messiah"
    },
    {
      "title_name": "Dune"
    },
    {
      "title_name": "Children of Dune"
    }
  ]
}
```

`found_complete` counts the results that have every word. Zero tells a page to say
"No results for all the words. Similar:" above the list.
It is left out if counting stopped early (`count_limit`) before it came to such a document.
For each result, `_missing_`, `_typos_` and `_spacing_` in `fields` tell
[how it has the text](searching.md#match-keys). A list by a field instead of the score
compares the first two before the field.

It also corrects in two rounds: first only words that no document has, and the
others only if the list stays short. So a good list is not diluted by guesses.
[Few results](query-reference.md#few-results) describes the order and its settings.
`simple_query` has no such rounds, and finds what its `operator` or `min_match` asks
for.

## Change what it does

| Wish | Setting |
|---|---|
| Correct longer words only | `"typos": [6,10]`: one mistake from 6 letters on, two from 10 |
| Never allow two mistakes | `"typos": [5]` |
| Correct short words too | `"typos": [4,8]` |
| Never change a digit: `rxt3080` finds `rtx3080`, `rtx3085` does not | `"typos": {"no_edits": "digits"}` |
| Leave product codes alone, letters too | `"typos": {"no_edits": "digit_words"}` |
| Keep the first letter and every digit | `"typos": {"no_edits": ["first_letter", "digits"]}` |
| Leave certain words alone, such as brands | `"typos": {"no_edit_words": ["nike"]}` |
| Leave letters as typed in one field | `{"field": "sku_name", "typos": false}` in `fields` |
| Keep splits and joins with letters as typed | `instant_query` with `"typos": false`, or `simple_query` with `"typos": false, "spacing": true` |
| Turn splits, joins and changes to marks off | `"spacing": false`, or in a field's entry |
| Need the `and` of `procter and gamble` | `"optional_between": []` |
| Let users ask for exact words | nothing to do: quotes |
| Every result must have all the words | `instant_query` with `"relax": {"max_missing": 0}` |
| Change what letter corrections cost | `instant_query` with [score factors](query-reference.md#score-factors) such as `"factors": {"typos": 0.3}` |
| Look for more only below 5 results | `"relax": {"typos_below": 5, "missing_below": 5}` |
| Popular documents first among similar ones | [`popularity`](query-reference.md#instant-query) of `instant_query` |
| Titles before other fields | weights such as `title_name^3`, or in `instant_query` their order |

With your own lengths, those are exact: words nobody uses get no earlier help.
[`?explain=resolved`](http-api.md#explain-modes) shows the fields and weights that a
request ends up with.

Use [named settings](searching.md#named-settings) to keep typo tuning with
the search box's fields and send only the text and choices with each search.

## Synonyms

Use synonyms in an `instant_query` when people search for the same thing by
different names. An equal list lets every side find every other side. Use an
object for one-way matching. The typed word can still match as written.
Both `from` and `to` accept a string or a list of strings. A side can be a
word or a phrase.

```http
POST /collections/furniture/_update

{
  "docs": [
    {"id":"1","title_t":"Leather couch"},
    {"id":"2","title_t":"Velvet sofa"},
    {"id":"3","title_t":"Ceiling light"}
  ],
  "commit": {}
}
```

```http
POST /collections/furniture/_search

{
  "query": {"instant_query": {
    "q": "couch",
    "fields": ["title_t"],
    "synonyms": [
      ["couch","sofa"],
      {"from":["ceiling lamp","overhead lamp"],"to":"ceiling light","weight":0.7}
    ]
  }},
  "fields": ["id"],
  "highlight": {"fields":["title_t"]}
}
```

This finds the couch and the sofa, and highlights the word each title has.
Change `q` to `ceiling lamp` to find the ceiling light. Fields read both sides
using their own analysis by default. If the query names an analyzer, it reads
the source and the field's analyzer reads the target. A phrase target needs a
field with positions. Its words match in order, including gaps left by stop
words. In each group of fields that reads the source
the same way, a longer source takes precedence over sources it contains.
Sources that overlap without containing each other can both apply.

The word at the caret can be a source as soon as it reads as the complete
source, so `couch` works before the user types a space. The beginning `cou`
still behaves as a prefix. Quotes, exclusions, and filters typed into the box
keep their usual meanings. A spelling correction or an automatic split does
not open a synonym entry. Entries do not chain. If `usa` finds `united states
of america`, that phrase cannot open another entry in the same search. Include
spellings such as `u.s.a.` as their own sides unless the field reads them alike.
A word that [`optional_between`](query-reference.md#optional-between-its-neighbors)
lets a document leave out needs its neighbors as typed or corrected. So `couch and
lamp` finds a sofa lamp only once the list relaxes.

A synonym counts as a match from the first round, with no typo, spacing, or
missing-word penalty. The target's rarity can contribute up to what the
source's words contribute together. Use an entry `weight` in `(0, 1]` to
lower the score from that entry. `factors.synonyms` applies another multiplier
to all synonym matches. Both default to `1`. A single-word synonym target
protects the typed word from free correction whenever it exists in a live
document. A phrase protects the word only if the index sample finds it.

Use `{"field":"title_t","synonyms":false}` to skip synonyms in a field.
Use `"synonyms":[]` to use none in this request. To reuse entries across
searches, [store a set in the schema](schema.md#synonym-sets) and include its
name in the array alongside any inline entries. Add `?explain=resolved` to a
search to see which entries apply and how each field reads the targets.

## Write the correction yourself

The [`fuzzy`](query-reference.md#fuzzy) query finds the terms near one word of one
field. Use it, or `mesiah~` in the [query language](query-language.md), when a
program builds the query and the word is known to be one term: for a lookup by
surname, or to list similar terms with a [rewrite](query-reference.md#fuzzy) of your
choice. It does not split or join words, does not look at several fields together,
and ranks by similarity alone. For anything a person typed, prefer the queries
above.

## Speed and memory

Similar terms are looked up in the term dictionary of each segment. Once a field is
searched this way often enough, the server builds small
[tables in memory](operations.md#tables-for-fuzzy-queries) that lead straight to
them. They are built in the background, bounded by one setting, and nothing has to
be turned on. The index does not grow.

Operators who limit the
[terms a request may examine](query-reference.md#expansion-limits) don't make such
searches fail: if a word would exceed the limit it is searched as typed, and
`simple_query` adds a warning.
