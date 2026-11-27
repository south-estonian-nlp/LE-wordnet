# South Estonian WordNet

Scripts, tests, and a browser interface for the South Estonian WordNet pilot.

Run the pipeline tasks from the Makefile. The pipeline uses a local lewn.db and
the South Estonian dictionary database. Set SE_DB on the make command line to
point to the dictionary database. The local databases, embeddings, and generated
exports are separate from this source repository.

To run the browser interface, install dependencies with `npm ci --prefix web`,
generate its data with `make export-viz`, and start it with `make viz`.
