PYTHON := python3
DB := lewn.db
SE_DB := /Users/leokas/developer/voro-mcp-private/data/south_estonian.db
BATCH_SIZE := 16
MAX_BATCHES := 0

.PHONY: ledger reverse-pass group-build group-confirm group-mint critic test start-pipeline fix-ili export embed export-viz viz viz-refresh fetch-wiki unfilter-dicts backfill-new-dicts

start-pipeline:
	$(PYTHON) scripts/run_batches.py --db $(DB) --se-db $(SE_DB) --batch-size $(BATCH_SIZE) --max-batches $(MAX_BATCHES)

unfilter-dicts:
	$(PYTHON) scripts/prefilter_estwn.py --db $(DB) --se-db $(SE_DB) --unfilter-se-db

backfill-new-dicts:
	$(PYTHON) scripts/backfill_new_dicts.py --db $(DB) --se-db $(SE_DB) --promote-gaps --backfill-mapped --batch-size 20

fetch-wiki:
	$(PYTHON) scripts/fetch_vrowiki.py --db $(DB) --out data/vrowiki_sitelinks.json
	$(PYTHON) scripts/prefilter_estwn.py --db $(DB) --unfilter-wiki --include-gaps

fix-ili:
	$(PYTHON) scripts/fix_ili.py --db $(DB) --embed-dir embeddings --batch-size 20

export:
	$(PYTHON) scripts/export_wnlmf.py --db $(DB) --layer dict_core --out output/lewn-dict-core.xml

embed:
	$(PYTHON) scripts/embed_estwn.py --db $(DB) --env-file ../vro-corpora/.env --batch-size 128 --delay 0.5

export-viz:
	$(PYTHON) scripts/export_viz.py --db $(DB) --out-dir web/public/data

viz:
	npm --prefix web run dev -- --host 127.0.0.1 --port 5173

viz-refresh: export-viz viz

# h2 harness: dictionary-first coverage, grouping and critic (see scripts/harness.py)
ledger:
	$(PYTHON) scripts/build_ledger.py --db $(DB) --se-db $(SE_DB)

reverse-pass:
	$(PYTHON) scripts/reverse_search.py --db $(DB) --se-db $(SE_DB) --limit $(or $(LIMIT),100) $(if $(LANG_FILTER),--lang $(LANG_FILTER))

group-build:
	$(PYTHON) scripts/group_candidates.py build --db $(DB) --se-db $(SE_DB)

group-confirm:
	$(PYTHON) scripts/group_candidates.py confirm --db $(DB) --limit $(or $(LIMIT),50)

group-mint:
	$(PYTHON) scripts/group_candidates.py mint --db $(DB) --se-db $(SE_DB)

critic:
	$(PYTHON) scripts/adversarial_critic.py --db $(DB) --embed-dir embeddings

test:
	$(PYTHON) -m unittest tests.test_pipeline tests.test_h2
