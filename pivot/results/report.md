# Direct vs English pivot: NLLB-200-distilled-600M, Maltese <-> Turkish

## Maltese -> Turkish (mlt_Latn -> tur_Latn), 500 frozen NTREX items

| route | BLEU (floor) | chrF++ |
|---|---|---|
| direct (mt->tr) | 12.68 | 42.18 |
| pivot (mt->en->tr) | 14.67 | 44.45 |

* Pivot step 1 (mt->en) against the English original: BLEU 47.49, chrF++ 68.94.
* Identical direct and pivot outputs: 23/500.
* Paired bootstrap (1,000 resamples, chrF++): direct beats pivot in 0.0 % of resamples.
* Run: facebook/nllb-200-distilled-600M @ f8d333a098, beam 4, seed 42, Tesla T4, 2026-12-14T14:15, seconds {'direct': 83.3, 'pivot': 130.3}.

**LLM judge** (193 judged items + 7 identical = tie):

| | direct | pivot | tie | review |
|---|---|---|---|---|
| round 1 (blind) | 62 | 121 | 10 | 0 |
| final (consistent and no reference conflict) | 47 | 112 | 2 | 32 |

* Position consistency (round 1 = round 2 after the swap): 166/193.
* Reference conflicts (round 3 differs from round 1), flagged for bilingual review: 15/193.

**Calibration** (40 held-out items): waiting for bilingual reviewer - fill `pivot/calibration/mt-tr_review.tsv` (column `choice`: X, Y or tie).

## Turkish -> Maltese (tur_Latn -> mlt_Latn), 500 frozen NTREX items

| route | BLEU (floor) | chrF++ |
|---|---|---|
| direct (tr->mt) | 13.14 | 41.81 |
| pivot (tr->en->mt) | 12.81 | 43.77 |

* Diagnostic, not the official score: 245 pivot vs 36 direct outputs contain OPUS-style split clitics (`il- ħalib`). After the same Maltese detokeniser as our first P4 (`src/common.py: clean_mt`): direct BLEU 13.23 / chrF++ 41.83, pivot BLEU 14.65 / chrF++ 44.27.
* Pivot step 1 (tr->en) against the English original: BLEU 29.17, chrF++ 55.17.
* Identical direct and pivot outputs: 8/500.
* Paired bootstrap (1,000 resamples, chrF++): direct beats pivot in 0.0 % of resamples.
* Run: facebook/nllb-200-distilled-600M @ f8d333a098, beam 4, seed 42, Tesla T4, 2026-12-14T14:20, seconds {'direct': 146.3, 'pivot': 158.5}.

**LLM judge** (198 judged items + 2 identical = tie):

| | direct | pivot | tie | review |
|---|---|---|---|---|
| round 1 (blind) | 64 | 121 | 11 | 2 |
| final (consistent and no reference conflict) | 51 | 102 | 1 | 44 |

* Position consistency (round 1 = round 2 after the swap): 166/198.
* Reference conflicts (round 3 differs from round 1), flagged for bilingual review: 27/198.

**Calibration** (40 held-out items): waiting for bilingual reviewer - fill `pivot/calibration/tr-mt_review.tsv` (column `choice`: X, Y or tie).
