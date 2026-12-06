PYTHON := $(if $(wildcard ../voro-mcp-private/.venv/bin/python),../voro-mcp-private/.venv/bin/python,python3)
DB := lewn.db
SE_DB ?= ../voro-mcp-private/data/south_estonian.db
EMBED_DIR ?= embeddings
MODEL ?= gemini-4-neon-medium
CLAUDE_MODEL ?= claude-opus-5-5
CODEX_MODEL ?= gpt-6.2-sol
CRITIC_MODEL ?= gemini-4-neon-high

.DEFAULT_GOAL := help

.PHONY: help stats run-agy run-codex run-claude migrate ledger mechanical-pass wiki-pass dossier-pass mwe-pass review-legacy concepts-mint critic fix-ili export embed export-viz viz viz-refresh fetch-wiki test

help: ## Show available commands
	@printf 'Usage: make <target>\n\n'
	@awk 'BEGIN { FS = ":.*## " } /^[a-zA-Z0-9_-]+:.*## / { printf "  %-20s %s\n", $$1, $$2 }' $(firstword $(MAKEFILE_LIST))

stats: ## Print dictionary, variety, EstWN, and ILI coverage progress to terminal
	$(PYTHON) scripts/stats.py --db $(DB)

run-agy: ## Run continuously with agy (gemini-4-neon-medium) until Ctrl+C or quota stop
	$(PYTHON) scripts/run_continuous.py --db $(DB) --se-db $(SE_DB) --embed-dir $(EMBED_DIR) --backend agy --model $(MODEL) --phase $(or $(PHASE),all) --batch-size $(or $(BATCH_SIZE),15) $(if $(LANG_FILTER),--lang $(LANG_FILTER)) $(if $(SOURCE_FILTER),--source $(SOURCE_FILTER))

run-codex: ## Run continuously with Codex (gpt-6.2-sol) until Ctrl+C or quota stop
	$(PYTHON) scripts/run_continuous.py --db $(DB) --se-db $(SE_DB) --embed-dir $(EMBED_DIR) --backend codex --model $(CODEX_MODEL) --phase $(or $(PHASE),all) --batch-size $(or $(BATCH_SIZE),15) $(if $(LANG_FILTER),--lang $(LANG_FILTER)) $(if $(SOURCE_FILTER),--source $(SOURCE_FILTER))

run-claude: ## Run continuously with Claude Code (Opus 5.5, medium effort)
	$(PYTHON) scripts/run_continuous.py --db $(DB) --se-db $(SE_DB) --embed-dir $(EMBED_DIR) --backend claude --model $(CLAUDE_MODEL) --phase $(or $(PHASE),all) --batch-size $(or $(BATCH_SIZE),15) $(if $(LANG_FILTER),--lang $(LANG_FILTER)) $(if $(SOURCE_FILTER),--source $(SOURCE_FILTER))

migrate: ## Run v3 in-place schema migration and orthographic deduplication
	$(PYTHON) scripts/harness.py --db $(DB)

ledger: ## Build/refresh the v3 dictionary sense ledger (Pass 1 senses + Pass 2 MWEs)
	$(PYTHON) scripts/build_ledger.py --db $(DB) --se-db $(SE_DB)

mechanical-pass: ## Zero-token pass: Ekilex exact links + Wikidata Võro Wiki links
	$(PYTHON) scripts/deterministic_links.py --db $(DB) --se-db $(SE_DB) --apply
	$(PYTHON) scripts/wiki_links.py --db $(DB)

wiki-pass: ## Apply deterministic Wikidata P8814 Võro Wikipedia links
	$(PYTHON) scripts/wiki_links.py --db $(DB)

dossier-pass: ## Pass 1: batched Word-Dossier mapping (local hybrid retrieval + neon-medium)
	$(PYTHON) scripts/dossier_pass.py --db $(DB) --se-db $(SE_DB) --embed-dir $(EMBED_DIR) --kind sense --limit $(or $(LIMIT),100) --batch-size $(or $(BATCH_SIZE),15) --model $(MODEL) $(if $(LANG_FILTER),--lang $(LANG_FILTER)) $(if $(SOURCE_FILTER),--source $(SOURCE_FILTER))

mwe-pass: ## Pass 2: EMS/Mulgi phrasal verbs & synaq compound sub-entries
	$(PYTHON) scripts/dossier_pass.py --db $(DB) --se-db $(SE_DB) --embed-dir $(EMBED_DIR) --kind mwe --limit $(or $(LIMIT),100) --batch-size $(or $(BATCH_SIZE),15) --model $(MODEL) $(if $(LANG_FILTER),--lang $(LANG_FILTER))

review-legacy: ## Audit active h1-legacy links (confirm or lossless auto-supersede)
	$(PYTHON) scripts/dossier_pass.py --db $(DB) --se-db $(SE_DB) --embed-dir $(EMBED_DIR) --review-legacy --limit $(or $(LIMIT),100) --batch-size $(or $(BATCH_SIZE),15) --model $(MODEL) $(if $(LANG_FILTER),--lang $(LANG_FILTER))

concepts-mint: ## Deferred global clustering, batched confirmation, minting, and high-thinking critic
	$(PYTHON) scripts/group_candidates.py build --db $(DB) --se-db $(SE_DB)
	$(PYTHON) scripts/group_candidates.py confirm --db $(DB) --se-db $(SE_DB) --embed-dir $(EMBED_DIR) --limit $(or $(LIMIT),100) --model $(MODEL)
	$(PYTHON) scripts/group_candidates.py mint --db $(DB) --se-db $(SE_DB)
	$(PYTHON) scripts/adversarial_critic.py --db $(DB) --embed-dir $(EMBED_DIR) --model $(CRITIC_MODEL) --accept-hypernyms

critic: ## Run batched adversarial critic (neon-high) and accept verified hypernym proposals
	$(PYTHON) scripts/adversarial_critic.py --db $(DB) --embed-dir $(EMBED_DIR) --model $(CRITIC_MODEL) --accept-hypernyms

fetch-wiki: ## Fetch Võro Wikipedia sitelinks
	$(PYTHON) scripts/fetch_vrowiki.py --db $(DB) --out data/vrowiki_sitelinks.json

fix-ili: ## Repair interlingual index links
	$(PYTHON) scripts/fix_ili.py --db $(DB) --embed-dir $(EMBED_DIR) --batch-size 20

export: ## Export the dictionary core as WN-LMF XML
	$(PYTHON) scripts/export_wnlmf.py --db $(DB) --layer dict_core --out output/lewn-dict-core.xml

embed: ## Generate Estonian WordNet embeddings
	$(PYTHON) scripts/embed_estwn.py --db $(DB) --env-file ../vro-corpora/.env --batch-size 128 --delay 0.5

export-viz: ## Export web UI data from the database
	$(PYTHON) scripts/export_viz.py --db $(DB) --out-dir web/public/data

viz: ## Start the web UI at http://127.0.0.1:5173
	npm --prefix web run dev -- --host 127.0.0.1 --port 5173

viz-refresh: export-viz viz ## Export fresh data and start the web UI

test: ## Run unit tests
	$(PYTHON) -m unittest tests.test_pipeline tests.test_h2
