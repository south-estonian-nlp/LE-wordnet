PYTHON := python3
DB := lewn.db
SE_DB ?= ../voro-mcp-private/data/south_estonian.db

.DEFAULT_GOAL := help

.PHONY: help ledger mechanical-pass reverse-pass bare-pass review-legacy group-build group-confirm group-mint critic test start-pipeline fix-ili export embed export-viz viz viz-refresh fetch-wiki

help: ## Show available commands
	@printf 'Usage: make <target>\n\n'
	@awk 'BEGIN { FS = ":.*## " } /^[a-zA-Z0-9_-]+:.*## / { printf "  %-20s %s\n", $$1, $$2 }' $(firstword $(MAKEFILE_LIST))

start-pipeline: ledger ## Run dictionary-first matching, concept review and the critic
	$(PYTHON) scripts/reverse_search.py --db $(DB) --se-db $(SE_DB) --defer-bare --limit $(or $(LIMIT),100) $(if $(LANG_FILTER),--lang $(LANG_FILTER))
	$(MAKE) group-build
	$(MAKE) group-confirm
	$(MAKE) group-mint
	$(MAKE) critic

fetch-wiki: ## Fetch Võro Wikipedia sitelinks
	$(PYTHON) scripts/fetch_vrowiki.py --db $(DB) --out data/vrowiki_sitelinks.json

fix-ili: ## Repair interlingual index links
	$(PYTHON) scripts/fix_ili.py --db $(DB) --embed-dir embeddings --batch-size 20

export: ## Export the dictionary core as WN-LMF XML
	$(PYTHON) scripts/export_wnlmf.py --db $(DB) --layer dict_core --out output/lewn-dict-core.xml

embed: ## Generate Estonian WordNet embeddings
	$(PYTHON) scripts/embed_estwn.py --db $(DB) --env-file ../vro-corpora/.env --batch-size 128 --delay 0.5

export-viz: ## Export web UI data from the database
	$(PYTHON) scripts/export_viz.py --db $(DB) --out-dir web/public/data

viz: ## Start the web UI at http://127.0.0.1:5173
	npm --prefix web run dev -- --host 127.0.0.1 --port 5173

viz-refresh: export-viz viz ## Export fresh data and start the web UI

# h2 harness: dictionary-first coverage, grouping and critic (see scripts/harness.py)
ledger: ## Build the dictionary coverage ledger
	$(PYTHON) scripts/build_ledger.py --db $(DB) --se-db $(SE_DB)

mechanical-pass: ## Verify and apply exact-gloss links with Ekilex
	$(PYTHON) scripts/deterministic_links.py --db $(DB) --se-db $(SE_DB) --apply

reverse-pass: ## Search for candidates from South Estonian entries
	$(PYTHON) scripts/reverse_search.py --db $(DB) --se-db $(SE_DB) --limit $(or $(LIMIT),100) $(if $(LANG_FILTER),--lang $(LANG_FILTER))

bare-pass: ## Review deferred one-word translations with corpus and Ekilex context
	$(PYTHON) scripts/reverse_search.py --db $(DB) --se-db $(SE_DB) --review-bare $(if $(filter 1,$(APPLY_EXACT_UNIQUE)),--apply-exact-unique) --limit $(or $(LIMIT),100) $(if $(LANG_FILTER),--lang $(LANG_FILTER))

review-legacy: ledger ## Review dictionary entries attached to active h1-legacy links
	$(PYTHON) scripts/reverse_search.py --db $(DB) --se-db $(SE_DB) --review-legacy $(if $(filter 1,$(APPLY_EXACT_UNIQUE)),--apply-exact-unique) --limit $(or $(LIMIT),100) $(if $(LANG_FILTER),--lang $(LANG_FILTER))

group-build: ## Build candidate groups
	$(PYTHON) scripts/group_candidates.py build --db $(DB) --se-db $(SE_DB)

group-confirm: ## Confirm candidate groups
	$(PYTHON) scripts/group_candidates.py confirm --db $(DB) --limit $(or $(LIMIT),50)

group-mint: ## Mint synsets from confirmed groups
	$(PYTHON) scripts/group_candidates.py mint --db $(DB) --se-db $(SE_DB)

critic: ## Review mappings with the adversarial critic
	$(PYTHON) scripts/adversarial_critic.py --db $(DB) --embed-dir embeddings

test: ## Run the pipeline and harness unit tests
	$(PYTHON) -m unittest tests.test_pipeline tests.test_h2
