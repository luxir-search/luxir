# Typo-tolerant instant search

Luxir searches as you type, forgives typos, and reads a query language in the same box:
groups, alternatives, phrases, exclusions, ranges and named filters.

[`instant_query`](query-reference.md#instant-query) does this in one request per
key. It needs no index of its own: it searches the text fields that are there. This
page builds a film search with it, from the fields to the code in the browser. How
misspelled words are found has a page of its own, [Typo tolerance](typo-tolerance.md).

In `(blaed | fugitve) -genre:drama actor:"harrison fo`, both misspelled words are
corrected, dramas are left out, and the open quote is completed.
[Typo-tolerant instant search for power users](#typo-tolerant-instant-search-for-power-users)
has a list of what people can type.

## Try it

Index a few films:

```http
POST /collections/films/_update

{
  "docs": [
    {"id":"1","title_name":"Blade Runner","cast_names":["Harrison Ford","Rutger Hauer","Sean Young"],"genre_ss":["sci-fi","thriller"],"year_i":1982,"votes_i":850000},
    {"id":"2","title_name":"Blade Runner 2049","cast_names":["Ryan Gosling","Harrison Ford","Ana de Armas"],"genre_ss":["sci-fi","drama"],"year_i":2017,"votes_i":700000},
    {"id":"3","title_name":"Blade: Trinity","cast_names":["Wesley Snipes","Ryan Reynolds"],"genre_ss":["action","horror"],"year_i":2004,"votes_i":200000},
    {"id":"4","title_name":"The Runner","cast_names":["Nicolas Cage"],"genre_ss":["drama"],"year_i":2015,"votes_i":4000},
    {"id":"5","title_name":"Run Lola Run","cast_names":["Franka Potente"],"genre_ss":["thriller"],"year_i":1998,"votes_i":210000},
    {"id":"6","title_name":"The Fugitive","cast_names":["Harrison Ford","Tommy Lee Jones"],"genre_ss":["action","thriller"],"year_i":1993,"votes_i":330000},
    {"id":"7","title_name":"When Harry Met Sally","cast_names":["Billy Crystal","Meg Ryan"],"genre_ss":["comedy","romance"],"year_i":1989,"votes_i":250000},
    {"id":"8","title_name":"Harry Brown","cast_names":["Michael Caine"],"genre_ss":["drama","thriller"],"year_i":2009,"votes_i":100000},
    {"id":"9","title_name":"Up","cast_names":["Edward Asner"],"genre_ss":["animation"],"year_i":2009,"votes_i":1100000},
    {"id":"10","title_name":"Upgrade","cast_names":["Logan Marshall-Green"],"genre_ss":["sci-fi","action"],"year_i":2018,"votes_i":210000}
  ],
  "commit": {}
}
```

Then search for what somebody has typed so far, `blade r`:

```http
POST /collections/films/_search

{
  "query": {
    "instant_query": {
      "q": "blade r",
      "fields": ["title_name","cast_names"],
      "popularity": {"field": "votes_i","reference": 100000}
    }
  },
  "limit": 3,
  "fields": ["title_name","year_i"],
  "highlight": {"fields": ["title_name"],"max_fragments": 0}
}
```

```json
{
  "docs": [
    {
      "title_name": "Blade Runner",
      "year_i": 1982,
      "_highlight_": {
        "title_name": [
          "<em>Blade</em> <em>Runner</em>"
        ]
      }
    },
    {
      "title_name": "Blade Runner 2049",
      "year_i": 2017,
      "_highlight_": {
        "title_name": [
          "<em>Blade</em> <em>Runner</em> 2049"
        ]
      }
    },
    {
      "title_name": "Blade: Trinity",
      "year_i": 2004,
      "_highlight_": {
        "title_name": [
          "<em>Blade</em>: Trinity"
        ]
      }
    }
  ]
}
```

`blade` is a finished word and `r` the beginning of one, as nothing follows it. This
is how the list changes while someone types:

| Typed | First results |
|---|---|
| `u` | *Up*, *Upgrade* |
| `up` | *Up*, *Upgrade* |
| `blad` | *Blade Runner*, *Blade: Trinity*, *Blade Runner 2049* |
| `blaed run` | *Blade Runner*, *Blade Runner 2049*, *Blade: Trinity* |
| `bladeru` | *Blade Runner*, *Blade Runner 2049*, *Blade: Trinity* |
| `harrison f` | *The Fugitive*, *Blade Runner*, *Blade Runner 2049* |
| `ford blade` | *Blade Runner*, *Blade Runner 2049*, *Blade: Trinity* |

- The words can be in different fields: *Blade Runner* has `ford` in the cast and
  `blade` in the title.
- When few films have every word, others follow that lack one: *Blade: Trinity* has
  no `ford`.
- *Up* comes before *Upgrade* for `up`: a whole word counts more than a beginning.
- Words count more if they stand together as typed, begin the title, or are all of it.
- The unfinished word can match as a whole word or as a beginning. `dont` can
  find `Don't` and `bladeru` can find `Blade Runner`.

## Typo-tolerant instant search for power users

You no longer have to choose between an expressive query language and typo-tolerant
instant search. `instant_query` has both in one box. Alternatives, groups, phrases,
exclusions, ranges and named fields can all be combined, and **words in groups,
alternatives and named fields are still completed and corrected**. People who know exactly
what they want can say so, and don't have to spell it right:

```text
(blaed | fugitve) -genre:drama actor:"harrison fo
```

This asks for `blade` or `fugitive`, but no dramas, with an actor whose name goes on from
`harrison fo`. It has two typos, and a quote that is still open:

```http
POST /collections/films/_search

{
  "query": {
    "instant_query": {
      "q": "(blaed | fugitve) -genre:drama actor:\"harrison fo",
      "fields": ["title_name","cast_names"],
      "qualifiers": {
        "title": {"fields": ["title_name"]},
        "actor": {"fields": ["cast_names"]},
        "genre": {"fields": ["genre_ss"],"filter": true,"typos": true},
        "year": {"fields": ["year_i"],"filter": true}
      },
      "popularity": {"field": "votes_i","reference": 100000}
    }
  },
  "fields": ["title_name"]
}
```

```json
{
  "docs": [
    {
      "title_name": "The Fugitive"
    },
    {
      "title_name": "Blade Runner"
    }
  ]
}
```

The list keeps up while such a search is typed. It shows films after every key of this
one, and the same two are in front from the `f` of `fugitve` on.

This is what else people can type, with the same request.

**Words and phrases**

| To | Type | First results |
|---|---|---|
| Find either of two films | `blaed \| fugitve` | *The Fugitive*, *Blade Runner*, *Blade: Trinity* |
| Group words | `(blaed runer) \| (hary sally)` | *When Harry Met Sally*, *Blade Runner*, *Blade Runner 2049* |
| Leave something out | `blaed -trinity` | *Blade Runner*, *Blade Runner 2049* |
| See results before a quote is closed | `"harry met sa` | *When Harry Met Sally* |
| Put a phrase beside a misspelled word | `"blade runner" \| fugitve` | *Blade Runner*, *The Fugitive*, *Blade Runner 2049* |
| Let a phrase skip a word | `"harry sally"~1` | *When Harry Met Sally* |
| Type two words as one | `bladerunner \| fugitve` | *The Fugitive*, *Blade Runner*, *Blade Runner 2049* |

**Named fields**

| To | Type | First results |
|---|---|---|
| Search one field | `actor:harison` | *The Fugitive*, *Blade Runner*, *Blade Runner 2049* |
| Search each field for something else | `title:harry actor:cai` | *Harry Brown* |
| Give a field alternatives | `actor:(harison \| goslin) blade` | *Blade Runner 2049*, *Blade Runner*, *The Fugitive* |

**Filters and ranges**

| To | Type | First results |
|---|---|---|
| Misspell the value of a filter | `blaed genre:thriler` | *Blade Runner* |
| Filter by a range | `blaed year:1980..1989` | *Blade Runner* |
| Filter from a value on | `blaed year:>2010` | *Blade Runner 2049* |
| Choose several values | `year:(1982 \| 2017) blaed` | *Blade Runner*, *Blade Runner 2049* |
| Start a filter without emptying the list | `blade year:>` | *Blade Runner*, *Blade: Trinity*, *Blade Runner 2049* |
| Filter by the first digits of a number | `blaed year:19` | *Blade Runner* |
| Ask for a beginning with `*` | `year:1980..1989 genre:thr* blade` | *Blade Runner* |

**All together**

| To | Type | First results |
|---|---|---|
| Combine filters and exclusions | `genre:thriller actor:ford -blade` | *The Fugitive* |
| Mix filters as alternatives | `harry (genre:comedy \| year:>2000)` | *Harry Brown*, *When Harry Met Sally* |

By their usual names, this is search as you type with OR, NOT, grouping, phrase and
proximity search, fielded search, range filters, prefixes (`run*`) and fuzzy search
(`ryn~1`).

Facets, sorting, highlighting, popularity and recency work with these searches too. While
a quote is open, facets can also count documents that have its words but not the phrase,
unless the list has `"count_limit": -1`. The response tells the page [how each filter value was read](searching.md#match-keys),
and a [drop-down](#show-matching-values-in-a-drop-down) can offer the values that fit.

- **Nobody has to know any of this.** The signs mean something only where a word begins or
  ends, so `rock-n-roll` and `c++` are words, and no input is a syntax error.
- **Groups work before you close them.** `(blade | fug` looks for `blade` or a
  word that begins with `fug`. `-(blade | fug` excludes `blade` and the word
  `fug` as typed. A closing `)` finishes the last word when the caret follows it.
- **Only names need a setting.** `qualifiers` lists the names that people can type, and what
  each one searches. Without it, `actor:ford` is ordinary text, so no field is open to the
  box by accident. Everything else works in every `instant_query`.
- **A name can forgive or filter.** `actor` searches a text field, so `actor:har` completes and
  `actor:harison` is corrected. `genre` and `year` have `"filter": true`. With a string
  field, `genre:thr` finds thrillers if there is no exact `thr` in any letter case
  and the caret is in or directly after `thr`. Typing a space finishes the value.
  Use `genre:thr*` to ask for a beginning explicitly, or `year:1980..1989` for a range. Numbers and dates
  filter even if you leave out `"filter": true`. With years from 1982 to 2019,
  `year:19` finds the years in the 1900s. `year:1982` finds that exact year.
  `released:2012-04-1` finds dates from April 10 through 19.
  A greedy string filter takes the longest complete value it finds. `brand:calvin klein jeans`
  searches for Calvin Klein and the word `jeans`. Use quotes to set the boundary
  yourself, as in `brand:"amazon" fire tv`.
- **What is meant exactly stays exact.** Closed quotes, exclusions and patterns
  such as `run*` are [never corrected](typo-tolerance.md#what-is-never-corrected).
  In a text phrase with an open quote, the last word can complete. An open quote
  in a string filter holds one value. A closed string filter can still match
  in another letter case. A name with `"typos": true` can find the
  closest string values if the typed value, other letter cases and beginnings
  find nothing. A greedy filter corrects values of several words too:
  `brand:calven klein jeans` can find Calvin Klein and leave `jeans` as a
  search word.
- **`+` keeps a word.** A list with few results goes on with films that lack a word.
  `+harison blaed` allows that for `blaed` only.

[`simple_query`](query-reference.md#simple-query) reads the same syntax for a search that
is sent when it is complete, and corrects words too with `"typos": true`. Its reference
lists everything that can be typed, and [Qualifiers](query-reference.md#qualifiers) says
how names work in detail.

## Show matching values in a drop-down

One request can return the films and also suggest values for the filter that someone is
typing. At `blade genre:sc`, the menu offers `sci-fi` with the number of films.

Add a `typed_facet` to the list's `ops` when the user is typing a brand,
category, or another value held in one string field.

```json
{
  "ops": {
    "films": {
      "top_docs": {
        "query": {
          "instant_query": {
            "q": "blade genre:sc",
            "fields": ["title_name"],
            "qualifiers": {"genre": {"fields": ["genre_ss"], "filter": true}}
          }
        },
        "ops": {"genres": {"typed_facet": {"limit": 5}}}
      }
    }
  }
}
```

The menu matches the start of a value, ignoring letter case. At `genre:`
it can show any genre in the suggestion domain. At `genre:sc` it can show
`sci-fi`. A value in the menu comes with a count of the documents that
have it in that domain. In this example the domain comes from `blade` and
the list filters. The menu allows every correction of the other words, so
its count can exceed the list's `found` after you choose a value.
On a collapsed list, the hit count is in groups and the menu counts documents.

There is no menu for ranges or `*` values, or when the name searches several
fields, a field without a column, or a nested or flattened field.

Use the `typed.start` and `typed.end` code-point offsets to replace the value
with the bucket's `text`, including its quotes. The quoted value is exact.
When a greedy qualifier joins words, the menu matches from the start of the
value up to the caret and replaces the whole joined value.
If there is a `typed` span and no buckets, show an empty menu. If there is
no span, close the menu.

To offer genres across the collection, add this `domain` beside the op's
`typed_facet`:

```json
{"query": {"all": true}, "apply_parent_filters": true}
```

The `all` query replaces the search box's context. Keep
`apply_parent_filters` so the menu still uses list filters such as a tenant filter.

## Choose the fields

**Use `_name` fields** for titles, names and brands, or `_names` if a document has
several. They keep words as they are written, so every beginning of a word finds it.
A `_t` field shortens words to their stems, and *Raging* becomes `rage`. Then `ragi`
and `raging` find *Raging Bull*, but `ragin` in between loses it. Corrections suffer
too: `shiing` finds *The Shining* only in a `_name` field. These fields also record
where a value ends. With that, a title that is exactly what was typed can come before
longer ones.

**Keep the text stored**, as it is unless you set `"stored": false`. To see how close
the words stand to each other, a search reads the text of a few documents again.
Without it, everything that begins with the last letter has to be looked up in the
index, which takes longer in a large collection. The same is true after the analyzer
of a field has changed, until its documents are indexed again.

**Put the most important field first.** Without weights the fields count 1, 1/3, 1/5
and so on, in their order. A word counts in its best field only, so a film doesn't
rise because a name is in the title and in the cast. Give weights,
such as `["title_name^2","cast_names"]`, to decide yourself.

**Finish only where it makes sense.** In a field with part numbers, `100` should not
find `1000`. A field entry can say so, and can also turn off corrections:

```json
"fields": [
  "title_name",
  {"field": "sku_name", "prefix": false, "typos": false}
]
```

**Add popularity** if you have a number for it, such as sales, views or votes. Few
letters fit many documents, and among those people nearly always want a well-known
one. `reference` is a value that counts as popular. A document with that value gets
three times the score of one with none, and the effect grows slowly above it.
`strength` changes how much it matters.

A short title counts for more than a long one, also while its first word is still
being typed: `har` finds *Harvey* before *Harry Potter and the Philosopher's Stone*.
If you use `popularity` and would rather have well-known titles first there, write the
title in `fields` as

```json
{"field": "title_name", "prefix": {"length_weight": "adaptive"}}
```

The more rarely the typed letters are a word on their own, the less the title's length
then counts, and popularity decides more. Well-known titles come up after fewer letters,
less known short ones after more. A number instead of `"adaptive"` says how much the
length counts for a word that is still being typed in that field: `0` not at all, `1` as
for a finished word. The default is `0.5`. This is the length normalization of BM25:
the number is multiplied with its `b`.

If you give other fields about the same weight as the title, set `length_weight` there
too. Otherwise short values in those fields, such as names of authors, keep the
advantage that the titles have given up: `pri` then finds books by *Primo Levi* before
*Pride and Prejudice*.

**Add recency** if newer documents should come a little higher and you have a date,
such as a release date:

```json
"recency": {"field": "released_dt", "half_life": "365d"}
```

A document of today gets half as much score again, one from a year ago a quarter, and
one without a date nothing. The distance from now counts in both directions, so a film
that comes out next month is treated like one of last month. `strength` is the most
that it can add, `0.5` unless you set it.

New documents are seldom popular yet, and popularity counts more by default. Where new
ones should come before old favorites that match as well, as in news, make recency
stronger and popularity weaker. With `2` and `0.5`, a document of today that nobody has
seen comes before a popular one that is older than about one `half_life`.

Two entries can give a slight preference for newer films and a stronger one for
those just released:

```json
"recency": [
  {"field": "released_dt", "half_life": "5y", "strength": 0.2},
  {"field": "released_dt", "half_life": "30d", "strength": 0.5}
]
```

### Find other endings of a word

Somebody types `aa batteries`, and the title is *Rechargeable AA Battery*. Corrections
are of little help here. They are for words that are spelled wrong, so they stop once
there are enough results, and `batteries` is too many letters away from `battery`
anyway. What helps is a second index of the title with the stems of its words, as both
words have the stem `battery`.

It is worth having where people describe what they look for, as with products, help
pages and articles. Leave it out where they know the titles word for word, such as those
of books, films and songs. There it adds little, and it can do harm: `earing` has the
stem `ear`, so it counts as a word that is there, and *Silver Earring* comes behind
*Ear Plugs*.

The second index is a [variant](schema.md#field-variants) of the title:

```http
POST /collections/_create

{
  "name": "products",
  "schema": {
    "fields": {
      "title_name": {
        "parent": "_name",
        "variants": {
          "s": {"parent": "_s"},
          "stem": {"parent": "_t","endpos": true}
        }
      }
    }
  }
}
```

`s` is the variant that `_name` has anyway, for facets and sorting. It has to be named
again, as `variants` replaces those of the parent. Documents need no new field:

```http
POST /collections/products/_update

{
  "docs": [
    {"id":"1","title_name":"Rechargeable AA Battery","description_un":"Four cells for toys and remote controls"},
    {"id":"2","title_name":"Wall Charger","description_un":"Fills four AA batteries overnight"},
    {"id":"3","title_name":"LED Flashlight","description_un":"Runs a night on two AA batteries"}
  ],
  "commit": {}
}
```

The search asks the variant last, with a quarter of the title's weight:

```http
POST /collections/products/_search

{
  "query": {
    "instant_query": {
      "q": "aa batteries",
      "fields": [
        {"field": "title_name","weight": 1},
        {"field": "description_un","weight": 0.33},
        {"field": "title_name__stem","weight": 0.25,"prefix": false,"typos": false}
      ]
    }
  },
  "fields": ["title_name"],
  "highlight": {"fields": ["title_name"],"max_fragments": 0}
}
```

```json
{
  "docs": [
    {
      "title_name": "Rechargeable AA Battery",
      "_highlight_": {
        "title_name": [
          "Rechargeable <em>AA</em> <em>Battery</em>"
        ]
      }
    },
    {
      "title_name": "Wall Charger"
    },
    {
      "title_name": "LED Flashlight"
    }
  ]
}
```

**Write out all the weights.** As soon as one field has a weight, those without one count
`1`, and no longer 1/3 or 1/5. With a weight for the variant alone, the description would
count as much as the title, and the battery would come last here.

- **The low weight** keeps a title that has the word as typed before one that has another
  form of it.
- **`prefix` and `typos` are off** in the variant because the title itself completes and
  corrects words already. Stems are often shorter than what people type, so doing it
  there again would mostly take time.
- **The price** is an index that grows by a few percent, and somewhat more work for each
  search.

Do this for the title only. In a long text, the stem of a misspelled word is often
there by accident, and then the word is no longer corrected. `_t` has stems for English.
Documents that are in the collection before it has the variant need to be indexed again.

## Synonyms

Give `instant_query` a `synonyms` array to find another name for what the user
typed. For example, `"synonyms":[["usa","united states of america"]]` lets
each side find the other, even with the caret right after `usa`. Add a set name
to the array to use entries from the schema. See [Synonyms](typo-tolerance.md#synonyms)
for a runnable search, ranking and field settings.

## The box in the browser

Send one request per key. Waiting for a pause in the typing only makes the page feel
slower. Two details matter:

- **Answers can arrive in the wrong order.** Never let an older one replace a newer
  one.
- **People go back and correct a word in the middle.** Send the position of the caret,
  and that word is the unfinished one. Luxir counts it in Unicode code points,
  JavaScript in UTF-16 units.

```js
const input = document.querySelector("#search");
const list = document.querySelector("#results");
let sent = 0, shown = 0;

input.addEventListener("input", async () => {
  const number = ++sent;
  const caret = [...input.value.slice(0, input.selectionStart)].length;
  const response = await fetch("/api/films?" + new URLSearchParams({q: input.value, caret}));
  if (!response.ok || number < shown) return;
  const result = await response.json();
  if (number < shown) return;
  shown = number;
  list.replaceChildren(...result.docs.map(film => {
    const item = document.createElement("li");
    // Highlights are escaped, so the only tags in them are <em>.
    if (film._highlight_?.title_name) item.innerHTML = film._highlight_.title_name[0];
    else item.textContent = film.title_name;
    return item;
  }));
});
```

`/api/films` is a route of your own server. Luxir is meant to run behind your
application, like a database, and has no API keys for browsers. The route takes the text
and the caret and adds the rest, so nobody outside can change the fields, the filters or
the limit. Port 9400 also accepts writes. For a server that should only search, turn on a
[search-only listener](security.md#listeners) with `--server.search.http.port` and use
that port here:

```js
app.get("/api/films", async (req, res) => {
  const answer = await fetch("http://localhost:9400/collections/films/_search", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      query: {instant_query: {
        q: String(req.query.q ?? "").slice(0, 200),
        caret: Math.max(0, parseInt(req.query.caret) || 0),
        fields: ["title_name", "cast_names"],
        qualifiers: {
          title: {fields: ["title_name"]},
          actor: {fields: ["cast_names"]},
          genre: {fields: ["genre_ss"], filter: true, typos: true},
          year: {fields: ["year_i"], filter: true}
        },
        popularity: {field: "votes_i", reference: 100000}
      }},
      limit: 8,
      fields: ["id", "title_name", "year_i"],
      highlight: {fields: ["title_name"], max_fragments: 0}
    })
  });
  res.status(answer.status).json(await answer.json());
});
```

To change the fields, the ranking or the filters without a new release of your server, store
the list in the collection as [named settings](searching.md#named-settings), say
`films-box`. The route then sends `settings: "films-box"` and, in `instant_query`, only `q`
and `caret`.

What people type never makes a request fail for its syntax: an open quote, a lone
`-` or a stray `:` is read as well as it can be. **An empty box** finds every
document, the most popular first, so the same request fills the page before anybody
types.

Someone looking at a list that follows their typing has no use for facet counts or
statistics that they cannot see. Leave them out of these requests, and send them with
the one for the results page.

## Fewer words than typed

When few documents have every word, the list goes on with documents that lack
one, and then two. A plain word can be missing, including the unfinished one.
Each result still needs a scoring match. A required phrase or a group such as
`+(blade runner)` can supply it, so `"blade runner" paperback` can show films
with that phrase alone. `(blade runner) paperback` can give up words just like
`blade runner paperback`.

```http
POST /collections/films/_search

{
  "query": {
    "instant_query": {
      "q": "blade runner paperback edition",
      "fields": ["title_name","cast_names"]
    }
  },
  "limit": 3,
  "fields": ["title_name"],
  "count_limit": -1
}
```

```json
{
  "found": 2,
  "found_complete": 0,
  "docs": [
    {
      "title_name": "Blade Runner"
    },
    {
      "title_name": "Blade Runner 2049"
    }
  ]
}
```

`found_complete` counts the documents that have all the words. If it is `0`, a page
can say "No results for all the words. Similar:" above the list.
It is left out if counting stopped early (`count_limit`) before it came to such a document.
[Few results](query-reference.md#few-results) has the exact order and the settings.

## Questions and whole sentences

Documents with every typed word come first by default, which suits titles, names and
products. People ask an encyclopedia or a help page whole questions, and the best answer to
`what is a satellite` may not have the word "what". Two settings make the same box work for
questions. Index a few articles:

```http
POST /collections/articles/_update

{
  "docs": [
    {"id":"1","title_name":"Satellite","body_un":"A satellite is an object in orbit around a planet."},
    {"id":"2","title_name":"Moon landing","body_un":"What is remembered is a flag. The satellite photos came later."},
    {"id":"3","title_name":"Orbit","body_un":"Rockets reach it."}
  ],
  "commit": {}
}
```

```http
POST /collections/articles/_search

{
  "query": {
    "instant_query": {
      "q": "what is a satellite",
      "fields": ["title_name","body_un"],
      "operator": "or",
      "relax": {"typos_below": "always"}
    }
  },
  "fields": ["title_name"]
}
```

```json
{
  "docs": [
    {
      "title_name": "Satellite"
    },
    {
      "title_name": "Moon landing"
    }
  ]
}
```

*Satellite* comes first although it has no "what". Without the two settings, *Moon landing*
does, as the only article with every word. Typos and unfinished words are no problem here
either: `what is a satelite` and `what is a satel` give the same list.

- **`"operator": "or"`** makes any of the words enough. Articles with more of them, and with
  rarer ones, still score higher.
- **`"typos_below": "always"`** corrects a misspelled word even if some other article has it.
  Otherwise that stops at 20 results, and with `or` there are nearly always more.

Use this for articles, documentation and help pages where people type questions or
sentences. Stay with the defaults for titles, names, brands and products. Leave out
`popularity` or give it a smaller `strength`, as a popular article that lacks a word could
otherwise pass the right one. More articles match, so searches take longer, and counts and
facets are larger.

If questions are only sent once they are complete, use
[`simple_query`](query-reference.md#simple-query) with `"typos": true` on fields with word
stems, such as `_t`. Any of the words is enough there by default.

## Filters and facets

A click on a facet belongs into [`selected`](faceting.md#easy-multi-select-with-selected),
as on any page. People who prefer to type can use the
[names in `qualifiers`](#typo-tolerant-instant-search-for-power-users), and both work together:

```http
POST /collections/films/_search

{
  "query": {
    "instant_query": {
      "q": "blade year:2017",
      "fields": ["title_name","cast_names"],
      "qualifiers": {
        "year": {"fields": ["year_i"],"filter": true},
        "actor": {"fields": ["cast_names"]}
      }
    }
  },
  "fields": ["title_name"],
  "ops": {
    "genres": {"field_facet": {"field": "genre_ss","selected": ["sci-fi"]}}
  }
}
```

```json
{
  "docs": [
    {
      "title_name": "Blade Runner 2049"
    }
  ],
  "ops": {
    "genres": {
      "buckets": [
        {
          "val": "drama",
          "count": 1
        },
        {
          "val": "sci-fi",
          "count": 1
        }
      ]
    }
  }
}
```

While the caret is just after `blade year:` or `blade year:>`, the query leaves
the year out. On a numeric filter, `price:-` or `price:.` at the caret
also leaves the value out. At the caret, `price:19` matches 19 exactly within
the field's bounds. Outside the bounds it matches values that start with 19.
While a string value is being typed, the filter can take another word as part
of its beginning. It does so if the continuation is more common than the
shorter complete value in the index. A space after `brand:calvin` can keep
Calvin Klein visible. Set `"greedy": false` on the qualifier to keep each
unquoted value to one word.
Joined corrections use whole values. A shorter value that already matches
can be extended by a correction only if the corrected values start with it
and occur in more documents.
If the first reading of a bare number or string gives an empty list, the
list tries its beginning before relaxing words, even with `"relax": false`.
For example, `gaming laptop price:19` can find gaming laptops at 190 even
when an ordinary laptop costs 19. See [Filter values](query-reference.md#filter-values)
for the rules on range ends, quoted values and where the list can try again.
Type `price:19.5*` to ask for a prefix directly. The list's
[`typed_values`](searching.md#match-keys) tells the page when a value was
left out, read as a beginning, or found in another letter case. If a value
is `not_found` after a space, the page can offer `ni*` or show the value menu.
A name that is
not in `qualifiers` is a word like any
other: `terminator: dark fate` finds the film. Conditions that no user may remove,
such as a tenant or "in stock", belong into the
[`filter`](query-reference.md#filters-routing-and-domains) of the request, not into
the text.

## Suggest searches

The same query can suggest searches instead of documents. Collect what people have
searched for in a collection of its own, one document for each text, with a number for
how often it was searched and found something:

```json
{"id": "blade runner", "text_name": "blade runner", "count_i": 5210}
```

Then search `text_name` with `"popularity": {"field": "count_i","reference": 1000}`
and show the texts below the box. Add `"relax": false`, as a suggestion without one of
the typed words helps nobody. Leave out searches that only a few people have made: they
can contain names or other private things.

## Change what it does

| Wish | Setting |
|---|---|
| No completion, only finished words | `"prefix": false`, or in a field's entry |
| Correct the unfinished word only to a whole word | `"prefix": {"typos": "whole"}` |
| Leave letters as typed | `"typos": false` |
| Leave spacing as typed | `"spacing": false`, or in a field's entry |
| Need the `and` of `procter and gamble` | `"optional_between": []` |
| Digits have to be right: `rtx 3080` is not `rtx 3090` | `"typos": {"no_edits": ["digits"]}` |
| Every result has all the words | `"relax": {"max_missing": 0}` |
| Allow dropping only the last typed words | `"relax": {"drop": "last"}` |
| Never add more to a list with few results | `"relax": false` |
| Popularity matters less, or more | `"strength"` in `popularity`, default `2` |
| Popularity decides between results that are equally close to the text | a [`sort`](searching.md#sorting) by that field |
| Popularity decides alone | a sort by that field and then `_missing_` |
| Recent dates matter more, or for longer | `"strength"` or `"half_life"` in `recency` |
| `batteries` also finds titles with *Battery* | a [second index of the title](#find-other-endings-of-a-word) with word stems |
| Matches in several fields count together | `"tie": 0.3` |
| Give a whole word at the caret no extra credit | `"factors": {"whole_word": 1}` |
| Where the words stand does not matter | `"proximity": false` |
| Only hits that have every typed word earn proximity credit | `"proximity": {"missing": false}` |
| Last names count as much as first names | `"proximity": {"start": 0}` |
| Any one of the words is enough, as for [questions](#questions-and-whole-sentences) | `"operator": "or"` |

[`?explain=resolved`](http-api.md#explain-modes) shows the settings that a request
ends up with.

## Coming from Algolia, Typesense or Meilisearch

Most settings have a counterpart. In Luxir a request can carry all of these, so
trying another value needs no change to the index. The ones that work can be stored
under a name.

| Algolia | Typesense | Meilisearch | Luxir |
|---|---|---|---|
| `searchableAttributes`, in order | `query_by`, `query_by_weights` | `searchableAttributes`, `attributesToSearchOn` | `fields`: their order, or weights |
| `customRanking` | `sort_by` after `_text_match` | a rule such as `votes:desc` | `popularity`, `recency`, or [`rescore`](query-reference.md#rescore) for a formula |
| `typoTolerance` | `num_typos` | `typoTolerance.enabled` | `typos` |
| `minWordSizefor1Typo`, `minWordSizefor2Typos` | `min_len_1typo`, `min_len_2typo` | `minWordSizeForTypos` | `"typos": [4,8]` |
| `disableTypoToleranceOnAttributes` | `num_typos`, one for each field | `disableOnAttributes` | `"typos": false` in the field's entry |
| `disableTypoToleranceOnWords` | none | `disableOnWords` | `no_edit_words` in `typos` |
| `allowTyposOnNumericTokens` | `enable_typos_for_numerical_tokens`, `enable_typos_for_alpha_ numerical_tokens` | `disableOnNumbers` | `no_edits` in `typos` |
| `queryType` | `prefix` | `prefixSearch` | `prefix` |
| `advancedSyntax`: phrases and excluded words | phrases and excluded words, always on | phrases and excluded words, always on | always on, and also [alternatives, groups and named fields](#typo-tolerant-instant-search-for-power-users) |
| synonym records | `synonym_sets` | `synonyms` | [`synonyms`](typo-tolerance.md#synonyms) |
| `minProximity`, the `proximity` criterion | part of `_text_match`, `prioritize_token_position` | the `proximity` rule, `proximityPrecision` | [`proximity`](query-reference.md#words-close-together) |
| `removeWordsIfNoResults` | `drop_tokens_threshold` | `matchingStrategy` | `relax` |
| `promote` in a rule | `pinned_hits` | a rule that pins | [`pins`](searching.md#pinned-results) |
| `facets`, `facetFilters` | `facet_by`, `filter_by` | `facets`, `filter` | `field_facet` with `selected` |
| `attributesToHighlight` | `highlight_fields` | `attributesToHighlight` | `highlight` |
| settings of the index or of a replica | `preset` | settings of the index | [`settings`](searching.md#named-settings) |

The main difference is the ranking. Algolia and Meilisearch compare results by one
criterion after the other, such as the number of typos, and the next one only decides
between results that are equal so far. Typesense makes one number of the text
criteria and compares your own fields after it. Luxir has one score for everything:
correcting a word that exists lowers it to a fifth, and popularity multiplies it. Popularity
alone rarely makes up for a corrected letter: a value as high as `reference` makes the score
three times as high, and it would take five times. Together with a better match, such as a
rarer word or a shorter title, a famous film with a corrected letter can come before an unknown
one that has the word as typed. Such films are looked for only if fewer than 20 results have
[all words as typed](query-reference.md#few-results).

For a strict order like theirs, name the criteria in `sort`:

```json
"sort": ["_missing_", "_typos_", "votes_i desc"]
```

Results that lack no word come first, then those with fewer changed letters, and votes decide
between results that are equal in both. [Match keys](searching.md#match-keys) has all of them. A
`sort` by `votes_i` alone compares the same two first. Neither looks at which field has the words,
how rare they are or how close together. To have your own number decide only between results that
match about equally well in all of that, sort by a rounded score instead:

```json
"sort": [{"expr": "floor(log(score) * 4)", "dir": "desc"}, "votes_i desc"]
```
