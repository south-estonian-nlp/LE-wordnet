# South Estonian WordNet (LE-WordNet)

An open WN-LMF 1.0 WordNet for all seven South Estonian varieties (**Võro, Seto, Mulgi, Tartu, Leivu, Lutsi, and Kraasna**), linked to **Estonian Wordnet 2.7.0** and **Open English WordNet 2024** via the Collaborative Interlingual Index (CILI).

> **Early Preview (`v0.1.0`):** Coverage is actively expanding and still incomplete — especially for Seto, Tartu, Leivu, Lutsi, and Kraasna. Synset links and lemmas will continue to improve across `0.x` releases.

## Public Release (`v0.1.0`)

Download `lewn-public.xml` (or `lewn-v0.1.0.tar.xz`) from the [GitHub Releases](https://github.com/south-estonian-nlp/LE-wordnet/releases) page.

- **20,733 attested senses** across **9,363 unique synsets** (practical orthography only, EstWN 2.7 Estonian + OEWN 2024 English definitions, CILI `ili` links, and reciprocal semantic relations).
- **Per-variety coverage (`v0.1.0`):**
  - Võro (`vro`): 14,377 senses (10,315 unique lemmas)
  - Mulgi (`mulgi`): 3,324 senses (2,389 unique lemmas)
  - Seto (`seto`): 2,176 senses (1,396 unique lemmas)
  - Tartu (`tartu`): 621 senses (530 unique lemmas)
  - Lutsi (`lutsi`): 136 · Leivu (`leivu`): 90 · Kraasna (`kraasna`): 9
- **Attestation rule:** Public senses include only practical South Estonian orthography backed by cleared public dictionaries, multiple independent dictionary sources, or mechanistic attestation in real text corpora (including GiellaLT lemmatization).

### Use with `south-estonian-sdk`

```python
from south_estonian.corpus import WordNetReader

wn = WordNetReader("lewn-public.xml")
for syn in wn.synsets("kiil", lang="vro"):
    print(syn.id, syn.ili, syn.definition("et"), syn.definition("en"))
```

## Licensing & Credits

- **Code:** [MIT License](LICENSE)
- **Public WordNet dataset (`lewn-public.xml`):** **CC BY 4.0**
- Built with and linked to **Estonian Wordnet 2.7.0** (University of Tartu, Princeton WordNet License), **Open English WordNet 2024 / CILI** (CC BY 4.0), and **Princeton WordNet** (WordNet License). See [NOTICE.md](NOTICE.md) for full attribution.

---

## Maintainer Pipeline

Run tasks from the `Makefile`. The local pipeline uses `lewn.db` and `SE_DB`.

- `make stats` — Terminal dashboard showing per-dictionary mapping %, per-variety breakdown, EstWN & ILI/OEWN coverage %, and remaining queues.
- `python3 scripts/export_public_wnlmf.py --version 0.1.0` — Export the clean, CC BY 4.0 public WN-LMF XML (`output/lewn-public.xml`) with corpus + GiellaLT attestation filtering.
- `make export` / `make viz-refresh` — Export full working WN-LMF XML and refresh the interactive web visualizer (`http://127.0.0.1:5173`).
