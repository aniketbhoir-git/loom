# Write links from a source's metadata

A source's link profile says which of its items' metadata fields name other items,
people or entities, whether the URLs in their text are links, which references in their
text its extractors read, which of those links are strong, and which typed field values
(facets) each item carries, which machine blocks it reads and which template text it
strips. Each item's links and facets are derived from its stored
copy, so agents can follow an issue to the change that fixed it, or read an incident's
severity, without reading the text again. This guide edits a profile on the dashboard,
the server CLI and HTTP, previews each change before it is written and applies it.

A profile belongs to a source that the server syncs, or to one assigned to a worker
subject. A source worker's own registration takes none: its items are its worker's. An
assigned source's copies take its profile when they are next uploaded, with no backfill.
Their derive reads every rule but strip rules and extractors with a key output, which
only the server's own sync applies, so such a source's profile refuses both
(`worker_source_rule`) and the dashboard's editor lists no strip rules for it
([links and facets](document-worker-as-a-service.md#links-and-facets)).

## What a profile holds

| Key                    | Default | What it does                                                                     |
| ---------------------- | ------- | -------------------------------------------------------------------------------- |
| `link_edges`           | `true`  | Off: the profile writes no link of the source's items, from fields or text       |
| `person_edges`         | `false` | On: a field rule with `to: "person"` links an item to the people the field names |
| `links`                | `[]`    | Field rules: the metadata fields whose values are links                          |
| `trust`                | `[]`    | Trust entries: the origins whose links are strong                                |
| `extractors`           | `[]`    | Reference extractors: rules that find references in each item's title and body   |
| `container`            | `null`  | How an item's own container and number are read from its address                 |
| `facets`               | `[]`    | Facet rules: typed field values read of each item                                |
| `blocks`               | `[]`    | Block rules: the machine blocks, such as a bot's verdict, read of each item      |
| `boilerplate`          | `[]`    | Strip rules: template text removed from each item before it is stored            |
| `unresolvable_schemes` | `[]`    | Schemes whose link targets are never looked up: counted apart, not as unresolved |
| `backports`            | `[]`    | A `github` source's backport rules: links from a backport to its original        |

A change is a patch. Each key sent replaces that part of the stored profile, a key left
out keeps what is stored, and `[]` clears a list. So a change of one field rule sends
`links` alone, and the other keys stay as they are on every build.

## Field rules

A field rule turns each value of one metadata field into one link from the item:

```json
{
  "id": "parent",
  "field": "parent",
  "relation": "child_of",
  "to": "address",
  "template": "https://tracker.example.com/acme/{value}"
}
```

| Field         | What it holds                                                                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `id`          | The rule's name in the profile, unique in its list; `text` is reserved                                                         |
| `field`       | The metadata field, a dotted path for a nested one (`fields.parent`); a list's values each make a link, at most 100            |
| `relation`    | A relation the namespace's registry holds, or one of its inverse spellings (`child_of` is stored as `parent_of` the other way) |
| `to`          | `address` (an item), `entity` (an entity of `entity_kind`) or `person`                                                         |
| `template`    | The address a value names, with `{value}` once; a `person` rule takes none                                                     |
| `entity_kind` | With `to: "entity"`: the entity's kind, as the relation's ends allow                                                           |
| `reverse`     | `true`: the link goes from the value's address to the item                                                                     |
| `attributes`  | Attributes the relation defines, written on every link of the rule                                                             |

A value that is not text or an integer, names no valid address, or holds a contact such
as an email address, plain or percent-encoded, alone or once its template is filled in,
is counted under the item, never written, and so is each value of a field past its
first 100. A `to: "person"` rule is the one that names people, by the principal the
field holds: an entity rule of kind `person`, or an address rule whose template is a
person's address, is refused. While `person_edges` is off, a value whose address is a
person's is counted under the item and never written, whatever the rule's `to`.

## URL links

With `link_edges` on, each absolute `http` or `https` URL in an item's prose is a
`references` link from the item to that address: fenced code and the frontmatter are not
read, a closing punctuation or Markdown emphasis mark (`**`, `~~`) is not part of the
URL, and an item states at most 500, each address past them counted under the item. Each
address is linked once, whichever of its forms the text holds (a document's edit and
view links, with or without a closing `/`), and an item never links to itself. Two URLs
that differ in their query name two items. A URL that holds a contact, such as an email
address in its path or query, plain or percent-encoded (`%40`), is counted under the
item, never written. The contact rule is deliberately broad, so a path that pins a
version after an `@` (`/npm/pkg@1.2.3/`) reads as one and is dropped too.

## Reference extractors

An extractor reads each item's title and body for references, such as `closes #12` or a
ticket key, and links the item to each one it accepts. An entry is either a rule Loom
ships, named by its id, or a [reference rule](../architecture/links.md#reference-rules)
of your own:

```json
{
  "extractors": [
    { "default": "closing_references" },
    {
      "id": "ticket_refs",
      "pattern": "\\b(?P<project>[A-Z]{2,5})-(?P<number>[0-9]{1,6})\\b",
      "address": {
        "template": "https://tracker.example.com/{project}/{number}",
        "context": "none"
      },
      "output": [{ "type": "link", "relation": "references" }]
    }
  ]
}
```

A shipped rule runs at the version this server ships, so an upgrade that ships a new
version derives the items again with it; `knowledge.source.list` names the shipped
rules in `extractor_defaults`. An inline rule names its own `version`: raise it when
you change the rule, so its counts and its audit labels start again. An apply that stops
running an inline rule's version retires that version's audit samples and labels: they
no longer count, and an erasure of the namespace, or of the person who labelled them,
deletes them. A dry run or an apply that changes a rule and keeps its version is refused
(`extractor_version_reused`, 422), and so is an inline rule added at a version whose audit
samples are still stored, such as a shipped rule's. To put a shipped rule in place of an
inline rule of its id at the same version, apply the profile without the inline rule
first. Each id is used once in the list (`extractor_duplicate`) and by no field rule
(`rule_id_shared`), and a profile runs at most `knowledge_extractors_per_source_max`
extractors (64 by default).

The extractors run in the order listed and share each item's
`knowledge_extractor_matches_per_item_max` matches (500 by default), so an earlier
extractor's matches are kept first and the rest are counted `capped`. An extractor
matches a reference once over the item's title and body, so one named in both is one
link, strong when either field's is. Your own rules read at most 8,192 characters of
each item in all, its title and body once per rule and the text around each match
their exclusions read, in text order: a rule within every compile bound may read
slowly, and this bound keeps one item's scans to about a tenth of a second. So only
the first of your rules in the list read a longer item whole: at most two read an item
of 4,096 characters, and on one past 8,192 the first reads its start and the later ones
little or nothing. Put the rules that matter most first. A scan stops at the last
blank, line end or list separator before the bound, or at the bound itself in text with
none, and a match that runs into the stop is not read. A rule cut there reads nothing
more of the item, is counted `read_in_part` under its rule, in the list's counters and
the preview's totals, and the item keeps the links that rule holds, since the
references past the cut are unknown. Loom's shipped rules read each item whole. A
`link` output links the item to the match's address under its relation, and a
`mention` output links it to the entity its capture names (`mentions`, to
`entity:<kind>/<value>`). A match whose end holds a contact, such as an email address,
is counted `contact_dropped`, and one that names a person while `person_edges` is off
is counted `person_edges_off`; neither is written. A `key` output writes no link: it
keys the item's chunks (see [Key outputs](#key-outputs)).

A reference that names no container of its own, such as a bare `#12`, takes the item's
own: set `container` to the pattern that reads it from the item's address and the
prefix its fields fill.

```json
{
  "container": {
    "pattern": "^https://tracker\\.example\\.com/(?P<project>[A-Z]+)/(?P<number>[0-9]+)$",
    "prefix": "https://tracker.example.com/{project}/"
  }
}
```

The pattern names each container field as a group, and `number` for the item's own
number. A `range` validator then reads the highest number stored under the prefix, or
the item's own when it is larger, and drops a number past it plus the margin
(`out_of_range`). An item's own container and number are read from its address in
canonical form (scheme and host lower-cased, a web address's fragment dropped), and the
stored highest from each address as the source stored it: for a source whose stored
addresses differ from that form, write the pattern to match both and the prefix as
stored, or the stored numbers are not counted. `"container": null` removes the rule. A
bare reference takes the fields its rule's address needs from the container by name, so
one whose container rule has no group of that name is counted `unknown_container`.

### Shipped rules

Each shipped rule links to an address of the form `github://<owner>/<repo>/...`. A bare
form, one that names no repository, resolves only in the item's own container, so for
items stored under `github://<owner>/<repo>/issues/<number>` a profile that runs one
sets a container rule whose groups are `owner` and `repo`, the fields of the rules'
addresses:

```json
{
  "extractors": [{ "default": "closing_references" }, { "default": "commit_references" }],
  "container": {
    "pattern": "^github://(?P<owner>[^/]+)/(?P<repo>[^/]+)/issues/(?P<number>[0-9]+)$",
    "prefix": "github://{owner}/{repo}/issues/"
  }
}
```

- `closing_references` links an item to each issue it closes, under `fixes`: a line or
  list item that starts with `close`, `fix` or `resolve` in any form (`closes`, `fixed`,
  `resolved`), then `#12`, `owner/repo#12` or the issue's URL, so `does not close #12`
  inside a sentence links nothing. It skips code blocks and spans, HTML comments and
  quotes, and drops a number more than 500 past the highest known in the container
  (`out_of_range`). A bare `#12` needs the container rule above; without one it is
  counted `unknown_container`.
- `url_references` links an item to each issue URL in its text, under `references`. A
  URL names its repository, so the rule needs no container rule.
- `commit_references` links an item to each commit it names by its full 40-character
  hash, under `references`: bare, as `owner/repo@<hash>` or as the commit's URL. A bare
  hash needs the container rule above; a short hash matches nothing.

## Key outputs

A `key` output turns each accepted match into an exact lookup key, `<kind>:<value>`,
on the chunks of the item's body that hold the match: `kind` is the output's key kind
and `value` its capture, case-folded. One extractor can mention an entity and key the
same match:

```json
{
  "extractors": [
    {
      "id": "error_codes",
      "pattern": "\\berror (?P<code>[0-9]{1,5})\\b",
      "address": { "template": "error:{code}", "context": "none" },
      "output": [
        { "type": "mention", "entity_kind": "error_code", "capture": "code" },
        { "type": "key", "kind": "error_code", "capture": "code" }
      ]
    }
  ]
}
```

An item whose text says `failed with error 62` gets a `mentions` link to
`entity:error_code/62`, and the chunk that holds the match gets the key
`error_code:62`. A match that spans two chunks keys the chunk it starts in, and one in
the overlap of two chunks keys both. A value the text repeats is one match, so only the
chunk where it first appears outside a hidden passage gets its key. A search that sends
the key kind in `kinds` looks the query's terms up as its keys, so `search.query` for
`62` with `kinds: ["error_code"]` finds that item
([searching by key kind](../features/knowledge.md#searching-by-key-kind)).

- **Kinds.** A key kind is lowercase letters, digits and `_`, starting with a letter,
  as the profile's schema checks every kind, and at most 32 characters
  (`profile_key_kind`). It is not a kind a source carries, such as `recording`, or
  `mcp` for a worker's source (`profile_key_kind_reserved`).
- **Text.** Keys come from the body only, read without the passages the text hides,
  even one a person showed to agents, so no key holds hidden text or depends on it. A
  value longer than 128 characters gives no key. A `range` validator reads the highest
  number stored in the item's container, as it does for a link.
- **Limit.** The extractors with a key output share the item's match limit and scan
  budget among themselves, in profile order, apart from the link and mention outputs,
  and your own rules among them read at most 8,192 characters of each item, as they do
  for links. A match past the limit, or past the budget or the characters read, gives
  no key, and a match in a hidden passage takes none of the limit. An extractor whose
  outputs are all keys runs only in a write that keys the item's chunks (see **When**),
  never in the derive, so it takes none of the links' limit and `knowledge.source.list`
  counts no match of it.
- **When.** An item's chunks are keyed, with the profile stored at that moment, by
  every write that leaves the sync as the item's author: the sync's own write, and a
  write that sends a synced item's text again unchanged, such as `loom rechunk` or
  `knowledge.update_metadata` with `reindex=true`. A write that makes an agent, a
  person or an uploader the author, with new text or a new original, keys nothing.
  After an apply that changes a key output, the backfill writes again each stored item
  whose chunks do not hold the keys the profile gives
  ([apply, backfill and cancel](#apply-backfill-and-cancel)). Keys are not part of what
  is embedded, so a write that only changes keys reuses every stored vector.

## Facets

A facet rule reads one typed field of each item, such as a severity, a component, a
version or a time to resolve, and `knowledge.get` returns the item's values by field
(`facets`). A rule names its `id`, the `field` it sets, the value `type`, and where the
raw values are (`rule.kind`):

| Kind              | Reads                                                                                |
| ----------------- | ------------------------------------------------------------------------------------ |
| `field`           | the value at a dotted metadata path (`path`); a list gives one value a member        |
| `label_map`       | the labels of a metadata list (`path`, default `labels`) that an entry matches       |
| `path_map`        | file paths of a metadata field or a section's lines, by the longest matching prefix  |
| `template`        | the first line under a heading, for the first generation whose headings all appear   |
| `title_tag`       | bracketed tags in the title, such as `[P1]`, mapped by `entries` or kept as written  |
| `section`         | which listed headings appear (`take: heading`), or the lines under them (`lines`)    |
| `derived`         | other facets: `duration` from a start to an end datetime, or `first_of` the inputs   |
| `capture`         | an RE2 pattern's first match, or every match, in the title or the text, outside code |
| `block`           | one `key` of the item's counted machine block of a block rule (`block`)              |
| `stack_signature` | a fingerprint of the stack trace under a `heading` or in a `fence`                   |
| `dictionary`      | the names a dataset gives the codes of another facet field                           |

A map entry lists the texts it `match`es and the `value` they give. A `label_map` or
`title_tag` entry matches a text exactly, or as a prefix with `prefix: true`; a
`path_map` entry always matches as a prefix and takes no `prefix`. A `section` or
`capture` pattern takes the group named `value`, else the first group, else the whole
match. The value types are `keyword`, `enum` (with its `values`, matched without case),
`number`, `version`, `datetime`, `duration` (seconds, or ISO 8601 such as `P1DT2H`),
`boolean`, `person` (a person's entity address) and `address`. `multi: false` keeps the
first value and counts each other one it reads as `multi`.

- **Order.** The first rule that gives a field a value wins it, so a later rule of the
  same field is a fall-through. `derived` rules run after the others, and their inputs
  must be set by rules before them.
- **Drops.** A raw value that does not parse to its type is dropped and counted under
  its rule, never stored as text: `empty`, `too_long` (a keyword, person or address past
  256 characters), `enum_unknown`, `type_invalid`, `out_of_range` (a negative duration, a
  datetime outside 1900 to 2299), `contact_dropped` (a person or address that holds a
  contact, plain or percent-encoded), `multi`, and `cap`, a value past the item's
  `LOOM_KNOWLEDGE_FACETS_PER_ITEM_MAX` (64 by default), in profile order. A rule holds
  no more distinct values than that bound, and counts each further one as `cap` each
  time it reads it. A value is never read from a passage the text hides, except a
  machine block written as an HTML comment, which the text hides by its form, outside
  any passage hidden for another reason; a heading in a hidden passage opens no
  section. A `capture` match past the first 10,000 code marks of
  a text is dropped as `code_unknown`, since whether it lies in code is not known. A
  dictionary rule counts a code its dataset does not hold as `dictionary_unknown`, and
  every code as `dictionary_unavailable` while its dataset has no served snapshot.
- **Checks.** A profile holds at most 256 facet rules
  (`LOOM_KNOWLEDGE_FACET_RULES_PER_SOURCE_MAX`), counting any stored rule of a kind the
  server does not read, which a later version wrote and the server keeps. An apply or a
  dry run refuses a rule that takes the id of such a rule (`facet_id_unread`), an enum
  without values (`facet_enum_values`), a derived input no earlier rule sets
  (`facet_derived_input`), a pattern RE2 refuses (`facet_pattern`) and a field declared
  with two types (`facet_field_type`). It refuses a `block` rule whose block or key the
  profile does not declare (`block_unknown`) or whose type is not the key's
  (`block_facet_type`), and a `dictionary` rule whose input no other rule sets
  (`dictionary_input_unknown`), whose dataset has no served snapshot in the source's
  namespace (`dictionary_dataset_missing`), or whose key or value column is not a text
  or number column of it (`dictionary_column_unknown`).
- **Field class.** `field_class` (`contact`, `customer_id`, `security_posture` or a class
  `LOOM_FIELD_CLASSES_CUSTOM` defines) makes the field's values read as `masked`, in its
  cells and wherever the item's text spells them, to a reader of the namespace whose
  grant does not list the class; a namespace admin reads every class. The class applies
  to the field across every source of the namespace, which may give it one class
  (`field_class_conflict`), and an undefined class is refused (`field_class_undefined`).
  A removed source's rules keep their classes while its documents can stay; a source added
  again under its name replaces them with the first profile it applies.
  A change of class is served at once and derives no item again
  ([field classes](../architecture/sharing.md#field-classes)). A class the deployment
  stops defining keeps masking the rules that name it, and refuses only a rule that
  newly names it. Before a rollback to a build without classes, remove every rule's
  `field_class` ([upgrades](../operations/upgrades.md#field-classes)).
- **Kind defaults.** A `github` source's pull requests get the facets `github-state`,
  `github-merged_at`, `github-base_ref`, `github-head_ref` and `github-merge_commit`
  from their metadata without a profile, and a search filters and counts those fields as
  it does a profile's own. A rule of the source's own that takes one of those ids or
  fields replaces that default, and the profile the source shows holds its own rules
  alone ([a GitHub source](../architecture/document-sources.md#a-github-source)).
- **When.** Each item's facets are derived with its links: the sync writes them for the
  items it stores, and the backfill after an apply for the stored ones. An unchanged
  item's values are not written again. An item an agent or a person writes gets none,
  and a worker's copy gets its source's once one is applied, when it is next uploaded.

`knowledge.get` with `explain: "facets"` also answers `facet_explain`: for each value,
its rule, what it read (`metadata.<path>`, `title`, `text` or `derived`), and the map
entry, template generation or derived inputs that gave it. A value read from the
revision the answer serves also has its span in the title or the text the answer serves
and up to 160 characters of the text there. A block value also names its `block`
(`<id>@<version>`) and its `author`, and a dictionary value its `dataset`
(`<address>#<dataset id>`) and the `snapshot` it was named from. The dashboard shows an
item's facets beside its properties, with **Explain**.

### Stack signatures

A `stack_signature` rule reads the lines of one section, under a `heading` (matched
without case or spacing) or in the first fenced block whose info string is `fence`, and
hashes its first `frames` frames (default 5, at most 20) to 16 hex characters. Each
frame is read without its index (`#3`, `12.`, `[4]`), a leading `at`, template and call
arguments (`<...>`, `(...)`), addresses (`0x7f3a00ff` reads `0x_`), long hex words and
line numbers (`:123`, `line 12`). So two crashes that differ only in those share a
signature. `frame_pattern`, an RE2 pattern, keeps only the lines it matches; by default
every non-empty line is a frame. A line in a passage the text hides is no frame. A
passage a read leaves out is a cut: a line a cut falls inside is no frame, and a cut
between the first frame and the last gives no signature. A rule whose section is not
found is counted `unmatched`.

### Dictionaries

A `dictionary` rule names the codes another facet field holds: `input` is that field,
and `source_uri` and `dataset_id` name a dataset of a document stored in the source's
own namespace, read at the snapshot its live document serves. `dataset_id` is the id
`knowledge.dataset_get` answers for that document, `ds_` and 24 hex characters. Each
code is looked up in `key_column`, and the value in `value_column` of the first row
that holds it and a value there is parsed to the rule's type. The codes' own values are
kept. A derive reads the live version of each dataset's document once a wave, so the
items derived after a new version is served take its names. The dataset's snapshot at a
version and its names are cached for a minute: an approval that types the dataset again
names codes up to a minute later. A name is stored on the item that holds the code,
which every reader of the source reads, so a dataset whose document carries a
[removal entry](../architecture/labels.md) names no code (`dictionary_unavailable`), and
an apply refuses it as `dictionary_dataset_missing`, the refusal a dataset that does not
exist gets.

## Machine blocks

A block rule reads a machine block, such as the verdict a bot or a reviewer leaves in a
comment, from each item's text: a fenced block whose info string's first word is
`marker`, or an HTML comment whose first word is `marker` (any case). A fence of another
info string is code, and a marker inside it is no block.

| Field      | What it does                                                                           |
| ---------- | -------------------------------------------------------------------------------------- |
| `id`       | The rule's id: lowercase letters, digits, `_` and `-`, at most 58 characters           |
| `version`  | A number you raise when the block's meaning changes; it is part of the links' asserter |
| `marker`   | The first word of the fence info string or of the comment                              |
| `format`   | `kv` (`key: value` lines, `[a, b]` for a list), `yaml` or `json` (an object)           |
| `fields`   | The keys read, each with its facet `type`, `multi`, and an optional `link`             |
| `enums`    | The values a key allows                                                                |
| `required` | The keys a valid block holds                                                           |
| `authors`  | The emails, user ids or `name:` display names whose blocks set facets, without case    |

- **Valid.** A block whose body does not parse, is past 8 KiB, or repeats or nests the
  value of a declared key is `block_malformed`. One without a required key, or with
  only an empty value for it, is `block_missing_required`, and one with a value its
  `enums` does not allow is `block_invalid_enum`. Keys the rule does not declare are not
  read: a `kv` line of one never makes a block malformed, while a YAML or JSON body
  parses whole, so a repeated key anywhere in it does, as do a YAML anchor and YAML
  nested past three levels. A list value keeps every element for a `multi` field, else
  its first; a date reads as ISO 8601. Only the first 200 blocks of an item are read
  (`block_scan_capped`). A fenced block in a passage the text hides is not read; a block
  written as an HTML comment is, unless it lies in a passage hidden for another reason,
  such as invisible text. In an ingested file, whose paragraph that holds a comment is
  hidden whole, a comment block is read only when its paragraph is the comment alone.
- **Author.** In a thread or a meeting, a block's author is the person whose turn holds
  it, by name, email and user id; elsewhere, the item's author, by name. A thread or
  meeting stored without its map of turns has no block of a known author. An `authors`
  entry holding `@` matches only the author's email, `name:<display name>` only their
  name, and any other entry only their user id (`U012ABCDEF`, or `slack:U012ABCDEF`), so
  a display name never passes for an email or an id. A valid block by an author the rule
  does not list is counted `block_untrusted`. A trust entry's `author` matches a key an
  `authors` entry matched: the email, the user id, or the name without `name:`. List
  emails or user ids where the source has them: a display name matches anyone who shows
  it. The author `facet_explain` and the dry run show is the name or user id, never an
  email.
- **Which one counts.** The last valid block by a listed author sets the rule's facets
  (a facet rule of kind `block`). For links, that block counts, or else the last valid
  block by anyone.
- **Links.** A field's `link` names one of the profile's extractors and a relation. Each
  identifier the extractor accepts in the key's values is a `declared` link under that
  relation, asserted as `block:<source>/<id>@<version>`. It is strong only when the
  block's author is listed and a trust entry matches it (`rule` `block:<id>`, with the
  `field` and `author` it names); every other block link stays a lead, whatever the
  relation's authority class. When the block changes or goes, its links follow at the
  next derive.
- **Checks.** A profile holds at most 16 block rules (`block_rules_max`) of at most 32
  fields. An apply or a dry run refuses a marker another block rule takes, in any case
  (`block_marker_duplicate`), an `enums` or `required` key that is no field
  (`block_enum_key`, `block_required_key`), a link whose extractor the profile does not
  run (`block_extractor_unknown`), and a relation the registry does not hold or has
  retired.

The source's sync state lists the last 20 blocks its last pass ignored (`block_issues`),
each with the item's address, the block rule and the reason. The dashboard lists them
under the source's coverage.

## Boilerplate

A strip rule removes template text from each item before the sync stores it, so chunks,
search, fetch and its description never read it: `heading` removes a section with its
heading (matched without case or spacing) and the deeper sections under it, and
`pattern` removes each match of an RE2 pattern, at most 1,000 an item. A rule sends
exactly one of the two (`boilerplate_rule_shape`), a pattern RE2 refuses is
`boilerplate_pattern`, and a profile holds at most 32 strip rules
(`boilerplate_rules_max`). A cut that would join two lines keeps one line break, and
hidden passages and turns move with the text that is left.

Each stored item records which rules removed text from it (`stripped_by`). After the
strip rules change, the next derive strips each item the sync stored again from its
stored text and writes it, its stored vectors reused, when every rule that stripped it
still runs as it did; an item a person wrote at a synced address keeps its text. An item
whose stripped text a required regression suite holds keeps its stored text, and the
backfill counts it `checks_required`; one whose stripped text the write path refuses
keeps it too, counted under the refusal's reason. An item whose write fails because the
embedder or the store did not answer in time keeps its old text until a later sync turn
of its source strips it again, whatever the source's kind. An item a changed or removed
rule stripped lacks text the rules now keep, so the sync of any source kind fetches it
again the next time a listing names it. The dry run lists what the change would strip
from each sampled item, and counts the items that need that fetch (`refetch`).

## Trust

A link is strong when a trust entry matches its origin or, for a field rule's link, when
its relation's authority class in the registry is `strong`, and a lead otherwise: a link
worth following that no trusted origin or strong relation stated. An entry sets at least
one of:

| Field       | Matches                                                                                             |
| ----------- | --------------------------------------------------------------------------------------------------- |
| `rule`      | The field rule's or extractor's id, `text` for a URL link, or `block:<id>` for a block rule's links |
| `field`     | The metadata field                                                                                  |
| `container` | A prefix of the item's address, its scheme and host without case                                    |
| `author`    | The item's author as the source stored it, compared without case                                    |

An entry matches when every field it sets does, so `{"id": "own", "rule": "parent",
"container": "https://tracker.example.com/acme/"}` makes the `parent` links of the acme
project's items strong. A relation the registry marks as a lead stays a lead whatever
the entry says. The preview names what made each link strong: the first entry that
matched, or `relation:<name>`.

A page a source quotes after an item's text
([unfurling links](../features/knowledge.md#unfurling-links-to-allowlisted-hosts)) is not
the item's own text. The rules that read text read the item's text with the quoted pages
blanked, and read the pages apart; field and block rules never read them. A link found
only in a quoted page is a lead whatever the trust entries say, counted under the item as
`untrusted_links`, and a page names no alias for its item. The preview reads the pages as
the derive does.

## Unresolvable schemes

Loom checks whether the target of each link a source's items assert resolves to a stored
document or entity ([target checks](../architecture/links.md#target-checks)). A link to a
system Loom never stores, such as a retired tracker, would count as unresolved forever.
List its scheme in `unresolvable_schemes` and those links are stored `unresolvable`,
counted apart, and never looked up:

```json
{ "unresolvable_schemes": ["legacy", "https://intranet.example.com"] }
```

A value is a scheme as an address spells it (`legacy` for `legacy://app/42` and for
`legacy:42`) or a web site as `https://<host>`, which covers `http` and `https` links to
that host; a bare `http` or `https` is refused, so web links are declared one site at a
time. Values are stored lower-cased, without a trailing `:` or `://`, sorted and each
once, 64 at most. A value that is neither answers 422 `bad_scheme` naming its path
(`profile.unresolvable_schemes[<i>]`). While a replica runs a build that does not read
the key, an add that declares schemes, or an update that changes them to a non-empty
list, answers 503 `rollout_incomplete`; retry once the rollout ends. An update that
leaves the stored schemes as they are, or removes them, applies.

A change applies to the links already checked on the worker's next visit of the
namespace: their rows become `unresolvable`, or are looked up again when a scheme is
removed. It derives no item again.

## A GitHub source's links

A `github` source's issues and pull requests carry the facts GitHub states of them in
their metadata, and the kind's default rules turn those facts into links without a
profile, once every server of the deployment runs a version that derives them:

| Rule id             | Kind        | What it links                                                                       |
| ------------------- | ----------- | ----------------------------------------------------------------------------------- |
| `closes`            | field rule  | A pull request to each issue it closes (`source_closes`), under `fixes`             |
| `closed_by`         | field rule  | An issue to each pull request that closes it (`source_closed_by`), under `fixed_by` |
| `duplicate_of`      | field rule  | An issue closed as a duplicate to the item kept (`source_duplicate_of`)             |
| `commit_references` | extractor   | An item to each commit its title or body names by its full hash                     |
| `backports`         | trust entry | Makes a backport rule's link strong                                                 |

A pull request closes an issue while it is open or merged; one closed unmerged closes
nothing, on either side. The three field rules have trust entries of the same ids, so
their links are strong. A `closed_by` link is stored as the pull request's `fixes` link,
so a pull request and the issue it closes, both stored, state one link with two
asserters. A default container rule reads `owner` and `repo` of an issue's or a pull
request's address, so a bare hash resolves in the item's own repository. A field rule or
extractor of the source's own that takes one of those ids replaces the default field
rule or extractor of that id, so one id names one rule. A trust entry of its own
replaces the default trust entry of its id, and a container rule of its own replaces the
default one. The profile the source shows holds its own rules alone, and a dry run
previews with the defaults. A key output reads the source's own container rule alone, as
a write keys its chunks under the source's own rules. A field rule or extractor of the
source's own with one of those ids, `backports` included, also leaves out the default
trust entry of that id, so its links, and for `backports` the backport links, are leads
unless a trust entry of the source's own makes them strong. No shipped extractor takes
the id of a default field rule or trust entry, so a source that runs the shipped
`closing_references`, which reads an item's text, keeps the `closes` rule, which reads
the facts, and its strong link.

Each pull request's commits are aliases of it: its merge commit, its head commit, then
its other commits newest first, at most `LOOM_KNOWLEDGE_CHANGE_ALIAS_COMMITS_MAX` (50).
So a `commit_references` link from an issue to `github://acme/api/commit/<hash>` reaches
the pull request that holds that commit. A commit that several pull requests hold, as
when a branch is opened again as a new pull request, resolves to the one that aliased it
last; a derive that keeps an alias keeps the time it was first asserted. The commits
past that bound are counted `commits_omitted` on the pull request's derivation. A change
of the bound derives no stored pull request again: each takes it at its next write. A
commit the pull request is aliased by, such as its merge commit, gets no link from the
pull request's own text, which would point at the pull request itself: it is counted
`self_link`. A read of the pull request's own links takes at most 64 of the addresses it
is aliased by, its own among them, in key order. With the bound raised past 63, a link
from an issue that names one of its commits, the merge and head commits included, shows
on the issue but may not on the pull request.

### Backport rules

`backports` links a pull request that carries another to an older line to the original,
under `backport_of`:

```json
{
  "backports": [
    {
      "name": "release-backport",
      "head_branch": "backport/[^/]+/(?P<n>[0-9]+)",
      "labels": ["backport"],
      "reference": "head_branch"
    }
  ]
}
```

| Field         | What it does                                                                     |
| ------------- | -------------------------------------------------------------------------------- |
| `name`        | Unique in the list: a lower-case letter, then up to 47 of them, digits, `-`, `_` |
| `head_branch` | RE2, matched against the whole head branch name                                  |
| `title`       | RE2, searched in the title without its `#<n> ` prefix                            |
| `labels`      | Labels the pull request must carry, compared without case, at most 8             |
| `reference`   | `head_branch` or `title`: the pattern whose group `n` is the original's number   |

A rule sets `head_branch`, `title` or both, and matches when each pattern it sets does
and the pull request carries each label. The first rule that matches decides: with the
rule above, a pull request whose head branch is `backport/v2/12345` and that carries
`backport` links to `github://<owner>/<repo>/pull/12345` in its own repository. A
number that is the pull request's own is counted `backport_self`, and one that is no
earlier pull request's `backport_reference_invalid`; neither asserts a link. A rule
whose labels the pull request carries and whose pattern this server version cannot
compile, as when a later version stored it, is counted `backport_rule_unloadable`; no
later rule is tried, and the backport link the pull request holds stays as it is. A
profile holds at most 16 rules. An apply or a dry run refuses a repeated name, a rule with no
pattern, a `reference` that names a pattern the rule does not set, a pattern RE2
refuses and a `reference` pattern without a group `n`, each as `backport_rule_invalid`
with `field` naming the rule and its part (`profile.backports[2].title`), and backport
rules on a source of another kind (`backports_kind`). An apply that stores backport
rules waits until every server runs a version that derives them (503
`rollout_incomplete`, retried after 30 seconds).

## Preview, then apply

A dry run checks the change and previews it on a stable sample of up to 200 of the
source's stored items that you can read, with nothing written: the rule ids it adds,
removes and changes, the links each item would gain, keep with a new authority, trust
entry or attributes, and lose (up to 50 items and 20 links of each), and the counts of
what the registry refuses and what is dropped. With extractors, each item lists its
first 10 matches with their text, up to 60 characters either side and the end each
asserted or why it asserted none, and the totals add what the extractors matched and
dropped by reason (`match_out_of_range`, for example). With a key output, each item
lists the first 20 keys a write would give its chunks, one for each key output of a
match, with the characters each was matched at, and the totals count the key matches
that give a key, those that give none (`key_too_long`, `key_capped`), the candidates in
a hidden slide or sheet, which give none either (`key_hidden`, counted before the
exclusions, validators and repeats are checked) and the extractors whose scan stopped
short (`key_read_in_part`); an item with a key is listed even when its links do not
change. With a facet rule, each item lists its facet values under the change, added and
removed ones first, up to 50, and what each facet rule dropped by reason, and the totals
count `facets_added`, `facets_removed`, `facets_unchanged` and `facets_dropped`. With a
strip rule, each item lists up to 20 passages it would strip, each with its rule,
characters and first 80 characters, and whether only a fetch makes it whole (`refetch`);
the totals count `stripped` and `refetch`. With a block rule, each item lists up to 20
blocks it reads, each with its author, state and whether the rule lists the author, and
the totals count `block_untrusted`, `block_invalid` and `block_malformed`. The preview
reads each item as an agent reads it, which is how a write under the change derives its
links, keys and facet values: a [hidden passage](../features/knowledge.md#hidden-text)
no person showed to agents gives no match, link, key, facet value, strip, block or
count, and the characters a match, key or strip names count in that text. Applying the
change still strips text and reads blocks over the whole stored text, so the preview may
list fewer strips and blocks than a write under the change gives, such as a block
written as an HTML comment, with the links and facet values that block gives. A range
check in a preview reads the highest number among the sampled items you can read. Of a
mirrored source, the sample holds only the copies search and listing show you. A dry run
leaves a [read receipt](../architecture/read-receipts.md) of each item it lists, as a
read of the item would. Each listed item names its `source_class`, and over MCP what the
preview quotes of a copied item (its title, matches and the text around them, keys,
facet values, stripped passages and block authors) is fenced as the item's own text is
([provenance](../features/provenance.md#copied-text-reaching-a-model)). A writer of the
namespace may preview a change, and a namespace administrator applies it. A refused rule
names its place, such as `profile.links[1].relation`. A change that sends neither
`extractors` nor `container` does not check the stored extractors again, which passed
when they were stored: it is refused only for a field rule that takes an extractor's id,
or for turning `person_edges` off while an extractor names people.

The dry run also counts the stored items the apply's backfill would examine and names
the profile classes whose digests change (`backfill`). A preview that changes no link,
extractor, key output, facet, block or strip rule answers no items, and so does a
preview of a [mirrored](../features/knowledge.md#who-reads-a-sources-copies) source,
whose counts are not shown.

## Apply, backfill and cancel

Apply writes the profile and records the change in the audit log. A profile equal to the
stored one writes nothing. An apply that changes the profile starts a backfill: a
background pass walks the source's stored items in address order and derives again,
from the text a read serves of each and with no upstream fetch, each one derived under
the old profile. An item whose key outputs change is written again through the sync's
write path, with its stored vectors reused. The rewrite keeps the item's title and text,
so a fact that cites the item is not listed under the worklist's `evidence_changed`; a
definition taken from it is, as `source_changed`, since that rule lists a definition
whose document was written after it, as after any other write of the same text. The
answer names the backfill (`derivation`, state `backfill`, at the new profile version),
and the source's list entry shows its progress: how many items it examined of how many,
and the items it gave up on by reason (`unprocessed`, such as `too_large` for an item
that no longer fits after a rewrite, `refetch_pending` for one a changed strip rule left
lacking text, which only the sync's fetch restores, or `checks_required` for one whose
rewrite or stripped text a required check suite holds; once the backfill ends, the items
the hourly repair of failed derives gives up on are added). Items the sync writes
meanwhile take the new profile at once, and the sync turns of a Google Drive, Notion or
recording source that is not
[mirrored](../features/knowledge.md#who-reads-a-sources-copies) also derive the
unchanged copies they compare. A build that applies a new profile class, or a new
version of an extractor Loom ships, starts the same walk as a catch-up. So does the
first build whose derive reads the text a read serves, once every server runs it, to
derive again each item an earlier build derived with its hidden passages in; after a
rollback below that build, the source's hourly check starts one when it finds an item
the earlier build derived.

A namespace administrator cancels a running backfill and resumes a cancelled one. A
cancel stops the backfill walk where it is; items the sync reads again still re-derive.
Until a resume or a new apply, a cancel also holds the hourly repair of failed derives
and any catch-up a new build would start. A resume continues from the item the walk
stopped at and tries again the items the backfill gave up on, and an apply after a
cancel starts a new backfill. `--derivation resume` restarts a cancelled backfill,
while `--resume` resumes a paused source.

A profile is written once every replica runs the link writers. Before that, an apply,
and an add that stores a profile, are refused with `rollout_incomplete` (503,
retryable); a dry run of an update or an add, which writes nothing, still answers. A
server that cannot read a row of the stored profile, which a later release wrote,
refuses both a dry run and an apply with `profile_unreadable` (409, naming the `row`):
change the profile from a server of that release.

## Auditing extractors

An extractor's links are checked by people: a namespace administrator labels samples of
one extractor version's links correct or incorrect, and the labels decide whether the
version's links are read as strong or as leads.

| Extractor          | Its links are strong                     | Its links are leads                     |
| ------------------ | ---------------------------------------- | --------------------------------------- |
| A rule Loom ships  | until its labels show it below the floor | once its labels show it below the floor |
| A rule of your own | once its labels pass                     | until then, from its first version      |

A version passes once it has `knowledge_extractor_audit_min_labels` labels (50 by
default) and the lower bound of their 95% Wilson interval reaches
`knowledge_extractor_precision_floor` (0.95). It is below the floor once it has as many
labels and both that bound and its share of correct labels are under the floor. At the
defaults, 73 correct labels and none incorrect pass a version. A new version, which you
make by raising an inline rule's `version`, starts with no labels. Removing a source
retires its samples and labels, so a source added again under its name is audited from
the start.

Open Review queue → **Link audits**, pick the extractor and label each sample. A sample
shows the text that matched, with the item it was found in, the relation and both ends.
**Skip** leaves a sample for later. The header shows the counts, the interval and, while
the version's links are leads, how many more correct labels would make them strong. A
shipped rule below the floor needs only enough to lift its share of correct labels to
the floor, fewer than a pass needs. A sample whose item no longer holds the
match shows no text and offers only **Skip**, and no later draw shows it again; nor does
one whose item was deleted. The server refuses a label of a sample whose item changed
after the draw (409 `audit_sample_stale`): a card whose label is refused so, or whose
sample is gone, leaves without a skip, and a later draw cuts a changed one again from the
item's text when the match is still there. Only items you can read are sampled.

Fix an extractor below the floor by narrowing its pattern or adding a validator, check
the change with a dry run and apply it with a new `version`; a shipped rule is narrowed by
holding it inline, under its id, at a version above the shipped one. The admins' worklist
lists each version that serves leads (`loom worklist --kind extractor_audit_due`), and
`knowledge.source.list` shows each extractor's `serving`, `labels`, `lower_bound` and
`labels_to_promote` to an administrator. `sample` and `label` take a person's own
`loom login` session; an agent's or a service token gets 403 `person_only`. From a
terminal, read the counts, draw five samples, and label one by the `sample_id` the draw
answered:

```bash
loom call knowledge.links.audit --namespace eng source=tickets extractor=ticket_refs
loom call knowledge.links.audit --namespace eng source=tickets extractor=ticket_refs \
  action=sample count=5
loom call knowledge.links.audit --namespace eng source=tickets extractor=ticket_refs \
  action=label sample_id=0123456789abcdef label=correct
```

## On the dashboard

Library → **Sources** → a source's details → **Content** holds **Link profile** for a
namespace administrator: the two switches, the **Field rules**, **Trust**,
**Extractors**, **Container** and **Facets** lists, **Backport rules** for a GitHub
source, the **Unresolvable schemes** input (one a line), and **Dry run** and **Apply**.
**Add rule** opens the list's template as JSON, and a row's menu edits or removes the
rule; in **Extractors** it also offers each rule Loom ships that the profile does not
name, added by its id, and in **Facets** a template of each rule kind. **Container**
holds one rule, and removing it clears the key. **Content** also lists the extractors
the stored profile runs, with what each matched, linked and dropped since its version
first ran and the items its scan read in part, and for an administrator how its links
are read, its labels, its lower bound and the correct labels it still needs, with
**Audit links** on each one. **Dry run** sends only the keys you changed, and its
preview marks each match in its context with its outcome and lists each item's **Keys**,
with "+N more" past the 20 listed, and says how many items the apply would re-derive;
**Apply** is enabled once a dry run of exactly those changes succeeded, and any edit asks
for a new one.

While a backfill runs, the source's row in the list reads `Re-deriving 1,200 / 5,000`
when no sync progress is shown, and **Coverage** in its details shows the backfill's
state with the items it gave up on by reason. **Jobs**, for a namespace administrator,
has **Cancel** while a backfill runs and **Resume** once it is cancelled.

## With the server CLI

Read the stored profile, edit it, preview the change and apply it:

```bash
loom knowledge source inspect --namespace eng --name tickets --json | jq .profile > profile.json
# edit profile.json: keep the keys you change, or keep them all
loom knowledge source update --namespace eng --name tickets --profile-file profile.json
loom knowledge source update --namespace eng --name tickets --profile-file profile.json --apply
```

Without `--apply` the update is a dry run and prints the preview, with one
`key error_code:62 12-20` line for each key an item would get, one
`+ facet severity=SEV-2  (severity)` line for each facet value it gains (`-` for one it
loses), one `dropped severity: enum_unknown 1` line for each facet rule and reason that
dropped a value and, when the answer counts any, a `backfill: 5,000 items` line for the
stored items the apply would examine;
the apply prints `backfill: started for profile version 3` when it starts one. `--json`
prints the answer as JSON. The file is sent alone: an update that also changes items,
tags or another setting, or that gives `--dry-run`, `--apply` or `--json` without the
file, is refused before any call. `loom knowledge source add --profile-file` stores a
profile with a new source; a refused profile stores no source. When the source is stored
but its profile then fails to be (the rollout check reads closed again, the sources
lease is busy, or a write fails), the add answers the source without `profile`,
`degraded` names `profile_not_stored`, and the command exits 1 with the update that sets
it. `loom knowledge source list` notes one line per extractor a source runs:
`tickets: extractor default/closing_references@1: 40 matched, 38 linked, 2 dropped since
this version first ran`, with `, 3 items read in part` before `since` when its scan of
some items stopped short, and one line for a source whose backfill is under way or
cancelled: `tickets: derivation backfill v3, 1,200 / 5,000, unprocessed: too_large 2`.

Cancel a running backfill, and resume it later, as a namespace administrator:

```bash
loom knowledge source update --namespace eng --name tickets --derivation cancel
loom knowledge source update --namespace eng --name tickets --derivation resume
```

`--derivation` is given alone: with `--profile-file` or any other change it is refused
before any call. A server that does not know the field changes nothing, and the command
exits 1.

## Over HTTP

```bash
curl -fsS -X POST "$LOOM_BASE_URL/v1/knowledge.source.update" \
  -H "Authorization: Bearer $LOOM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"org": "acme", "namespace": "eng", "name": "tickets", "dry_run": true,
       "profile": {"links": [{"id": "fixed_by", "field": "fixed_by", "relation": "fixed_by"}]}}'
```

The answer holds `preview`. The same call without `dry_run` answers `profile` with the
stored version, its digest and whether it changed. A server that does not run profiles
yet writes nothing for either call: it refuses the dry run with 422 `UNKNOWN_ARGUMENT`,
naming `dry_run` and `profile` in `ignored_args`, and reads the apply as an update that
names no change, which it refuses (403 for a writer, 422 `BAD_CONFIG` for an
administrator). Such a server stores a source that `knowledge.source.add` registers
without its profile and names `profile` in `ignored_args`;
`loom knowledge source add --profile-file` then exits 1 with the command that sets the
profile after the upgrade.

## Recipes

Link issues to the changes that fixed them, and trust only the source's own field:

```json
{
  "links": [{ "id": "fixed_by", "field": "fixed_by", "relation": "fixed_by" }],
  "trust": [{ "id": "own_fields", "field": "fixed_by" }]
}
```

Link items to the people their `assignee` field names, as leads (`mentions` is a lead
relation):

```json
{
  "person_edges": true,
  "links": [{ "id": "assignee", "field": "assignee", "relation": "mentions", "to": "person" }]
}
```

Link tickets to the tickets their text names by key, strong when the source's own
rule found them:

```json
{
  "extractors": [
    {
      "id": "ticket_refs",
      "pattern": "\\b(?P<project>[A-Z]{2,5})-(?P<number>[0-9]{1,6})\\b",
      "address": {
        "template": "https://tracker.example.com/{project}/{number}",
        "context": "none"
      },
      "output": [{ "type": "link", "relation": "references" }]
    }
  ],
  "trust": [{ "id": "own_keys", "rule": "ticket_refs" }]
}
```

Stop writing links from a source, keeping its rules:

```json
{ "link_edges": false }
```

## Facet recipes

Read an item's component from its labels, and fall through to the paths of the files it
changed when no label names one:

```json
{
  "facets": [
    {
      "id": "component_label",
      "field": "component",
      "type": "keyword",
      "rule": {
        "kind": "label_map",
        "entries": [
          { "match": ["comp-billing", "billing"], "value": "billing" },
          { "match": ["comp-search"], "prefix": true, "value": "search" }
        ]
      }
    },
    {
      "id": "component_path",
      "field": "component",
      "type": "keyword",
      "rule": {
        "kind": "path_map",
        "input": { "source": "field", "path": "files" },
        "entries": [
          { "match": ["src/billing/"], "value": "billing" },
          { "match": ["src/search/", "src/search/index/"], "value": "search" }
        ]
      }
    }
  ]
}
```

Read a severity from two generations of an incident template, the newer one first:

```json
{
  "facets": [
    {
      "id": "severity",
      "field": "severity",
      "type": "enum",
      "values": ["SEV-1", "SEV-2", "SEV-3"],
      "rule": {
        "kind": "template",
        "generations": [
          { "id": "v2", "detect": ["Impact", "Severity"], "heading": "Severity" },
          { "id": "v1", "detect": ["Summary", "Priority"], "heading": "Priority" }
        ]
      }
    }
  ]
}
```

An item that matches neither generation is counted `template_unmatched` under the
rule, and gets no severity.

Compute the time to resolve from two metadata times, in seconds:

```json
{
  "facets": [
    {
      "id": "opened",
      "field": "opened_at",
      "type": "datetime",
      "rule": { "kind": "field", "path": "created" }
    },
    {
      "id": "closed",
      "field": "resolved_at",
      "type": "datetime",
      "rule": { "kind": "field", "path": "resolved" }
    },
    {
      "id": "resolve_time",
      "field": "time_to_resolve",
      "type": "duration",
      "rule": { "kind": "derived", "op": "duration", "inputs": ["opened_at", "resolved_at"] }
    }
  ]
}
```

Read the first version an item's text says it was fixed in:

```json
{
  "facets": [
    {
      "id": "fixed_in",
      "field": "fixed_in",
      "type": "version",
      "rule": { "kind": "capture", "pattern": "[Ff]ixed in (?P<value>v?[0-9]+(?:\\.[0-9]+)*)" }
    }
  ]
}
```

A version is stored as written (`v2.4.1`), and a text that is not one, such as `next`,
is dropped as `type_invalid`.

## Block and strip recipes

Read a review bot's verdict and the tickets it names, trusting only the bot:

```json
{
  "extractors": [
    {
      "id": "ticket_refs",
      "pattern": "\\b(?P<project>[A-Z]{2,5})-(?P<number>[0-9]{1,6})\\b",
      "address": {
        "template": "https://tracker.example.com/{project}/{number}",
        "context": "none"
      },
      "output": [{ "type": "link", "relation": "references" }]
    }
  ],
  "blocks": [
    {
      "id": "verdict",
      "version": 1,
      "marker": "verdict",
      "format": "kv",
      "fields": {
        "outcome": { "type": "enum" },
        "related": {
          "type": "keyword",
          "multi": true,
          "link": { "relation": "references", "extractor": "ticket_refs" }
        }
      },
      "enums": { "outcome": ["fixed", "wontfix", "duplicate"] },
      "required": ["outcome"],
      "authors": ["review-bot@example.com"]
    }
  ],
  "facets": [
    {
      "id": "outcome",
      "field": "outcome",
      "type": "enum",
      "values": ["fixed", "wontfix", "duplicate"],
      "rule": { "kind": "block", "block": "verdict", "key": "outcome" }
    }
  ],
  "trust": [{ "id": "bot_verdicts", "rule": "block:verdict", "author": "review-bot@example.com" }]
}
```

A comment that holds

````markdown
```verdict
outcome: fixed
related: [OPS-7, OPS-9]
```
````

or `<!-- verdict outcome: fixed -->` sets `outcome` when the bot wrote it; the fenced
block also links the item to `OPS-7` and `OPS-9`. The same block by anyone else sets no
facet and links as a lead.

Strip the footer a tracker appends to each notification, and its unsubscribe line:

```json
{
  "boilerplate": [
    { "id": "footer", "heading": "Sent from the tracker" },
    { "id": "unsubscribe", "pattern": "(?m)^To unsubscribe, .*$" }
  ]
}
```

Fingerprint the crash in each incident's stack trace section, reading only frame lines:

```json
{
  "facets": [
    {
      "id": "crash",
      "field": "crash_signature",
      "type": "keyword",
      "rule": {
        "kind": "stack_signature",
        "heading": "Stack trace",
        "frames": 5,
        "frame_pattern": "^\\s*(#[0-9]+|at )"
      }
    }
  ]
}
```

Name each error code an item states from an error-code table stored as a dataset in the
same namespace, its `dataset_id` as `knowledge.dataset_get` answers it:

```json
{
  "facets": [
    {
      "id": "error_code",
      "field": "error_code",
      "type": "keyword",
      "rule": { "kind": "capture", "pattern": "error (?P<value>E[0-9]{3,5})", "first": false }
    },
    {
      "id": "error_name",
      "field": "error_name",
      "type": "keyword",
      "rule": {
        "kind": "dictionary",
        "input": "error_code",
        "source_uri": "kb://acme/error-codes.csv",
        "dataset_id": "ds_...",
        "key_column": "code",
        "value_column": "name"
      }
    }
  ]
}
```

## Related

- [Links](../architecture/links.md#profiles-and-trust): how profiles are stored, derived
  and checked, and [facets](../architecture/links.md#facets).
- [Knowledge documents](../features/knowledge.md#link-profiles).
