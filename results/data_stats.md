# Data statistics (seed 42)

OPUS EMEA v3 en-mt: **989,913** aligned lines, of which **324,788** distinct pairs (67.2 % exact repeats), 612 medicine folders.

## Rows removed by the filters

| reason | rows |
|---|---|
| identical source and target (untranslated) | 141,153 |
| fewer than 3 English words (headers, numbers) | 124,136 |
| numbers differ between sides (misaligned / page numbers) | 58,713 |
| character length ratio outside 0.6-2.2 (misaligned) | 45,493 |
| no Maltese evidence on the Maltese side (untranslated) | 27,274 |
| longer than 150 words | 202 |
| Maltese letters on the English side | 20 |
| **kept** | **592,922** |

## Splits (whole medicines per split, then exact dedup, then near-duplicate leak check)

| split | medicines | rows | unique pairs | removed: near-copy of a train sentence | unseen | used |
|---|---|---|---|---|---|---|
| train | 522 | 517,620 | 173,960 | - | - | 173,960 |
| dev | 30 | 24,476 | 11,038 | 3861 | 7177 | 1,000 |
| test | 60 | 50,826 | 21,308 | 7506 | 13802 | 2,000 |

NTREX-128 newstest2019 mlt->eng: 1997 sentences (news; English is the original side).
