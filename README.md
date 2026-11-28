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
  critic. Later batches can link to those South Estonian synsets.
- `make bare-pass` reviews deferred single-word translations using same-variety
  corpus examples checked against the local database. If the project has an
  Ekilex API key, it caches Standard Estonian definitions as context. Unique
  exact matches are proposals by default. Set `APPLY_EXACT_UNIQUE=1` to apply
  them explicitly.
- `make review-legacy` revisits active `h1-legacy` mappings and their pending
  source uses. The CLI's `--review-mapped` option covers all mapped versions.
  Reviews can confirm links or add links supported by additional uses.
- Set `LIMIT` and optionally `LANG_FILTER` when choosing a batch. The AGY CLI
  needs the `south_estonian` MCP server for corpus and expanded WordNet lookup.
