# South Estonian WordNet

Scripts, tests, and a browser interface for the South Estonian WordNet pilot.

Run the pipeline tasks from the Makefile. The pipeline uses a local lewn.db and
the South Estonian dictionary database. Set SE_DB on the make command line to
point to the dictionary database. The local databases, embeddings, and generated
exports are separate from this source repository.

To run the browser interface, install dependencies with `npm ci --prefix web`,
generate its data with `make export-viz`, and start it with `make viz`.

## Dictionary-first mapping

- `make start-pipeline` processes a bounded batch of dictionary uses, reviews
  groups of supported unmatched senses, mints confirmed groups and runs the
  critic. Later batches can link to those South Estonian synsets. Dictionary
  entries attached to active legacy links are reserved for the legacy pass.
- `make bare-pass` reviews deferred single-word translations using same-variety
  corpus examples checked against the local database. If the project has an
  Ekilex API key, it caches Standard Estonian definitions as context. Unique
  exact matches are proposals by default. Set `APPLY_EXACT_UNIQUE=1` to apply
  them explicitly.
- Run `make review-legacy` after the ordinary dictionary and bare passes. It
  starts from dictionary entries attached to active `h1-legacy` links, checks
  the linked gloss for additional attested uses, and processes open sibling
  meanings with the same dictionary-first matcher. It can also use the corpus
  for bare translations. Reviews can confirm earlier links or add supported
  links. The CLI's `--review-mapped` option covers mapped entries from all versions.
- Set `LIMIT` and optionally `LANG_FILTER` when choosing a batch. The AGY CLI
  needs the `south_estonian` MCP server for corpus and expanded WordNet lookup.
