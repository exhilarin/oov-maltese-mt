# Earlier work: Maltese → English medical MT (first P4 submission)

> This was our first Project 4 submission. Its target is English, which the final brief does not allow (two
> non-English endpoints). The current project is in the [README](../README.md); this file is kept because the data
> cleaning, negation tests and fine-tuning are still our own work.

**“Do Not Take”:** we translate Maltese medicine leaflets (European Medicines Agency) into English and check
whether the negation survives. Maltese marks negation around the verb (*m'għandek**x*** “you should not”); losing
those two pieces turns a warning into an instruction.

Group **Out of Vocabulary**: İlyas Güney, Eren Taşkın, Nuri Tayfun Akbeniz.

Docs: [research notes](research.md) · [results and error analysis](docs/results.md) · [contributions](../contributions/)

## Task

* **Direction:** Maltese (mt) → English (en), so every output can be read and checked by the team.
* **Reader:** a doctor, pharmacist or patient who reads English and receives a Maltese leaflet.
* **Main risk:** a fluent translation with the wrong polarity. We measure it directly with negation metrics and
  minimal pairs, next to BLEU, chrF++ and COMET.

## Data

**OPUS EMEA v3 en-mt** (EMA documents, sentence-aligned). Stats from `python src/prepare_data.py`
(full table: [`../results/data_stats.md`](../results/data_stats.md)):

* 989,913 aligned lines, only 324,788 distinct (67.2 % exact repeats), 612 medicine folders.
* OPUS tokenisation of Maltese undone (`l- kliewi` → `l-kliewi`, `ta ’` → `ta'`, `0. 674` → `0.674`).
* Seven filters, each counted: identical source/target 141,153 · fewer than 3 English words 124,136 · numbers differ
  58,713 · length ratio 45,493 · no Maltese evidence 27,274 · over 150 words 202 · Maltese letters in English 20.
  **Kept 592,922.**

| split | medicines | unique pairs | removed: near-copy of a train sentence | used |
|---|---|---|---|---|
| train | 522 | 173,960 | - | 48,000 seen in fine-tuning (3,000 steps × 16) |
| dev | 30 | 11,038 | 3,861 | 1,000 (300 for checkpoint choice) |
| test | 60 | 21,308 | 7,506 | 2,000 |

* **Split by medicine** (seed 42), using the OPUS document alignment: a drug's leaflet, summary and report are
  always in one split. Then exact dedup inside every split and removal of dev/test sentences whose letters-only,
  lowercase form also occurs in train (“Keep this medicine out of the sight and reach of children”).
* **NTREX-128** newstest2019 mlt→eng, 1,997 news sentences: a second test set that shows what medical
  fine-tuning costs on general text.
* **Negation minimal pairs** (`src/make_negation_suite.py`, `data/negation/pairs.tsv`): 300 test sentences from 53
  held-out medicines with exactly one negated verb, each with a rule-made positive twin
  (*Zometa **m'għandux** jintuża* → *Zometa **għandu** jintuża*). A pair passes if the English output for the negative
  sentence contains more negation cues than the output for the positive one.

## Systems

| system | params | note |
|---|---|---|
| Helsinki-NLP/opus-mt-mt-en | 73 M | bilingual Marian model, trained on OPUS |
| facebook/nllb-200-distilled-600M | 615 M | multilingual, 200 languages |
| facebook/nllb-200-distilled-1.3B | 1.37 B | multilingual, 200 languages |
| google/madlad400-3b-mt | 2.94 B | fp32; negation pairs only (the 2,000-sentence test ran out of T4 memory) |
| **ours: nllb-600m-emea** | 615 M | NLLB-600M fine-tuned on our EMEA train split |

**Fine-tuning** (`src/finetune_nllb.py`): 3,000 steps, batch 16, Adafactor, lr 1e-4 with 200 warm-up steps and
linear decay, fp16, seed 42. Checkpoints every 500 steps are scored on 300 dev sentences (greedy chrF++); the best
one is decoded once on test with beam 4. Dev chrF++ at steps 500 … 3000: 75.1 · 77.3 · 77.2 · **78.4** · 78.0 · 78.0
→ step 2000 is used ([`../results/finetune_log.json`](../results/finetune_log.json)).

All systems: beam 4, max 256 new tokens, the Hub revision (commit sha), speed and GPU are logged in
`../results/preds/*.json`.

## Results (Tesla T4)

**EMEA test, 60 held-out medicines, 2,000 sentences**

| system | params (M) | BLEU | chrF++ | COMET-22 | negation kept % | negation invented % | exact copy ≥15 words % |
|---|---|---|---|---|---|---|---|
| Helsinki-NLP/opus-mt-mt-en | 73 | 72.31 | 83.93 | 86.21 | 95.7 | 0.9 | 12.3 |
| facebook/nllb-200-distilled-600M | 615 | 53.64 | 72.41 | 81.54 | 92.6 | 1.9 | 1.5 |
| facebook/nllb-200-distilled-1.3B | 1371 | 58.73 | 75.52 | 82.87 | 93.4 | 2.6 | 4.0 |
| **ours: NLLB-600M fine-tuned on EMEA train** | 615 | 61.60 | 77.32 | 84.48 | 94.0 | 1.4 | 4.0 |

**NTREX-128 news, 1,997 sentences**

| system | params (M) | BLEU | chrF++ | COMET-22 | negation kept % | negation invented % | exact copy ≥15 words % |
|---|---|---|---|---|---|---|---|
| Helsinki-NLP/opus-mt-mt-en | 73 | 33.67 | 62.19 | 73.64 | 96.2 | 4.8 | 0.0 |
| facebook/nllb-200-distilled-600M | 615 | 47.89 | 68.83 | 79.67 | 92.1 | 3.2 | 0.6 |
| facebook/nllb-200-distilled-1.3B | 1371 | 52.83 | 71.91 | 81.65 | 94.6 | 2.7 | 1.3 |
| **ours: NLLB-600M fine-tuned on EMEA train** | 615 | 42.98 | 65.72 | 78.03 | 92.4 | 3.2 | 0.4 |

**Negation minimal pairs, 300 pairs from 53 held-out medicines**

| system | pair accuracy % | negative input → no negation % | positive input → negation % |
|---|---|---|---|
| madlad400-3b-mt | 85.7 | 2.0 | 12.7 |
| nllb-200-distilled-1.3B | 93.0 | 2.3 | 4.7 |
| nllb-200-distilled-600M | 96.0 | 2.3 | 2.0 |
| opus-mt-mt-en | 97.3 | 1.3 | 1.3 |
| nllb-600m-emea (ours) | 97.7 | 1.7 | 1.7 |

Paired bootstrap (1,000 resamples, chrF++): ours beats its starting model NLLB-600M in **100 %** of resamples on
EMEA and in **0 %** on news. Signatures and full tables: [`../results/scores.md`](../results/scores.md); examples:
[`../results/examples.md`](../results/examples.md).

**What the numbers say** (details in [docs/results.md](results.md)):

1. **Fine-tuning works on unseen medicines:** NLLB-600M 72.4 → 77.3 chrF++, 53.6 → 61.6 BLEU, 81.5 → 84.5
   COMET, above the twice-larger NLLB-1.3B (75.5 chrF++, 82.9 COMET).
2. **It costs general quality:** on news 68.8 → 65.7 chrF++ and 79.7 → 78.0 COMET.
3. **OPUS-MT is the best on medicine and the worst on news.** It copies 12.3 % of long EMEA references character
   for character and 0.0 % of long news references: OPUS-MT was trained on OPUS, which contains EMEA, so its EMEA
   score is not a clean test. Our split protects our model's test, not the baselines'. We therefore compare our model
   with its own starting point and use NTREX as the uncontaminated test.
4. **Negation:** our model passes the most minimal pairs (97.7 %). The largest model, MADLAD-400 3B, passes the
   fewest (85.7 %): in 12.7 % of positive sentences it adds a “not”. It writes the warning it expects in a leaflet
   (*Hemm antidotu speċifiku* “there **is** a specific antidote” → “There is **no** specific antidote”).

## Run

Everything runs on a free Colab T4: open `notebooks/run_all.ipynb` and run all cells (≈ 2.5 h with MADLAD).
Locally, step by step:

```
pip install -r requirements.txt
python src/prepare_data.py            # download OPUS EMEA + NTREX, clean, split -> data/, results/data_stats.md
python src/make_negation_suite.py     # -> data/negation/pairs.tsv
python src/translate.py Helsinki-NLP/opus-mt-mt-en --set emea     # also: --set ntrex, --set neg
python src/finetune_nllb.py --steps 3000 --out nllb-600m-emea
python src/translate.py nllb-600m-emea --set emea
pip install unbabel-comet && python src/comet_score.py            # COMET-22 last: it pins its own versions
python src/score.py && python src/error_analysis.py              # -> results/scores.md, results/examples.md
```

`data/emea/train.tsv` (174 k pairs) is not committed; `prepare_data.py` rebuilds it exactly (the Colab rerun gave
the same 592,922 rows).

## Limitations

* The baselines' EMEA scores are inflated by training-data overlap (OPUS-MT most of all); the news test is clean.
* One reference per sentence; BLEU and chrF++ punish valid paraphrases (*Draw as much air* vs *Withdraw the amount
  of air*). COMET reduces this but is itself a model.
* The negation check is lexical (English cue words). Positive twins are made by rule, so a few are unnatural, and
  sentences with a second negation (*Tużax … sakemm ma …* “do not use … unless”) can fail for every system.
* MADLAD was scored only on the minimal pairs; fp32 3B on a 16 GB T4 ran out of memory on the full tests.
* One fine-tuning run (seed 42); no hyper-parameter search.
