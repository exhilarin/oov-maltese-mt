# Out of Vocabulary · Maltese ↔ Turkish: direct vs English pivot (COE025 Project 4)

Group **Out of Vocabulary**: İlyas Güney, Eren Taşkın, Nuri Tayfun Akbeniz.

**Problem:** Turkish speakers living or working in Malta need Maltese news and notices in Turkish, and Maltese offices
need Turkish documents in Maltese. Almost no direct Maltese–Turkish parallel data exists, so systems either translate
directly or go through English. We compare both routes with one NLLB checkpoint.

* **Data:** NTREX-128 newstest2019 (English original, human Maltese and Turkish translations, same line = same
  sentence). 500 items frozen (seed 42) before any output: `pivot/data/FROZEN.txt` (SHA-256).
* **Model:** `facebook/nllb-200-distilled-600M` @ f8d333a, beam 4, seed 42, Tesla T4 (`pivot/translate_routes.py`).
  Direct `mlt_Latn → tur_Latn`; pivot `mlt_Latn → eng_Latn → tur_Latn` (English saved). Reverse direction too.
* **Metrics:** corpus BLEU (floor) + chrF++, paired bootstrap; pivot step 1 scored against the English original.
* **Judge:** Claude Sonnet 5.5, 3 rounds in fresh sessions (blind / swapped / with reference), hidden A/B key
  (`pivot/judge.py`). **Calibration:** blind bilingual review sheet + Cohen's kappa (`pivot/analyze.py`).

**Results:** [`pivot/results/report.md`](pivot/results/report.md) (numbers, judge rounds, calibration).
Headline: pivot beats direct on chrF++ in both directions (mt→tr 44.5 vs 42.2; tr→mt 43.8 vs 41.8). In tr→mt, BLEU
prefers direct (13.1 vs 12.8) only because 245/500 pivot outputs use OPUS-style split clitics (`il- ħalib`); after
detokenising, pivot also wins BLEU (14.7 vs 13.2), which is why BLEU is only the floor.

LLM judge (200 items per direction, final = same winner in all 3 rounds): pivot wins in both directions,
mt→tr 112 vs 47 (2 tie, 32 review), tr→mt 102 vs 51 (1 tie, 44 review). Position consistency 166/193 and 166/198;
reference conflicts 15/193 and 27/198 go to human review.

Run: `notebooks/run_pivot.ipynb` (Colab T4) → `python pivot/judge.py --dir mt-tr` → `python pivot/analyze.py`.

**Status / limitations:** both directions are fully judged. Human calibration (Cohen's kappa) waits for a reviewer
to fill `pivot/calibration/mt-tr_review.tsv` (Turkish outputs); nobody in the group speaks Maltese, so tr→mt cannot be
human-calibrated (`tr-mt_review.tsv` is left for a Maltese speaker). References were translated from English, which may favour the English pivot.

Earlier submission (Maltese → English medical MT, not allowed by the final brief): [docs/mt-en-medical.md](docs/mt-en-medical.md).
Docs: [research notes](docs/research.md) · [results of the earlier work](docs/results.md) · [contributions](contributions/)
