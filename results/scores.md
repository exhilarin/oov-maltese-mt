# Results (Maltese -> English)

### Baselines · EMEA held-out medicines (2,000 sent.)

| system | revision | params (M) | BLEU | chrF++ | COMET-22 | negation kept % | negation invented % | exact copy of reference, ≥15 words % | sent/s (T4) |
|---|---|---|---|---|---|---|---|---|---|
| facebook/nllb-200-distilled-1.3B | 7be3e246 | 1371 | 58.73 | 75.52 | 82.87 | 93.4 | 2.6 | 4.0 | 7.01 |
| facebook/nllb-200-distilled-600M | f8d333a0 | 615 | 53.64 | 72.41 | 81.54 | 92.6 | 1.9 | 1.5 | 13.34 |
| Helsinki-NLP/opus-mt-mt-en | cb8bd173 | 73 | 72.31 | 83.93 | 86.21 | 95.7 | 0.9 | 12.3 | 39.46 |

### Ours · EMEA held-out medicines (2,000 sent.)

| system | revision | params (M) | BLEU | chrF++ | COMET-22 | negation kept % | negation invented % | exact copy of reference, ≥15 words % | sent/s (T4) |
|---|---|---|---|---|---|---|---|---|---|
| nllb-600m-emea | local | 615 | 61.60 | 77.32 | 84.48 | 94.0 | 1.4 | 4.0 | 13.12 |

### Baselines · NTREX-128 news (1,997 sent.)

| system | revision | params (M) | BLEU | chrF++ | COMET-22 | negation kept % | negation invented % | exact copy of reference, ≥15 words % | sent/s (T4) |
|---|---|---|---|---|---|---|---|---|---|
| facebook/nllb-200-distilled-1.3B | 7be3e246 | 1371 | 52.83 | 71.91 | 81.65 | 94.6 | 2.7 | 1.3 | 8.86 |
| facebook/nllb-200-distilled-600M | f8d333a0 | 615 | 47.89 | 68.83 | 79.67 | 92.1 | 3.2 | 0.6 | 14.96 |
| Helsinki-NLP/opus-mt-mt-en | cb8bd173 | 73 | 33.67 | 62.19 | 73.64 | 96.2 | 4.8 | 0.0 | 23.12 |

### Ours · NTREX-128 news (1,997 sent.)

| system | revision | params (M) | BLEU | chrF++ | COMET-22 | negation kept % | negation invented % | exact copy of reference, ≥15 words % | sent/s (T4) |
|---|---|---|---|---|---|---|---|---|---|
| nllb-600m-emea | local | 615 | 42.98 | 65.72 | 78.03 | 92.4 | 3.2 | 0.4 | 13.44 |

### Negation minimal pairs (300 pairs, 53 held-out medicines)

| system | pair accuracy % | negative input, no negation in output % | positive input, negation in output % |
|---|---|---|---|
| madlad400-3b-mt | 85.7 | 2.0 | 12.7 |
| nllb-200-distilled-1.3B | 93.0 | 2.3 | 4.7 |
| nllb-200-distilled-600M | 96.0 | 2.3 | 2.0 |
| nllb-600m-emea (ours) | 97.7 | 1.7 | 1.7 |
| opus-mt-mt-en | 97.3 | 1.3 | 1.3 |

Paired bootstrap (1,000 resamples, chrF++), emea: nllb-600m-emea beats nllb-200-distilled-600M in 100.0 % of resamples.
Paired bootstrap (1,000 resamples, chrF++), ntrex: nllb-600m-emea beats nllb-200-distilled-600M in 0.0 % of resamples.

Signatures: BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` · chrF++: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
COMET: Unbabel/wmt22-comet-da, ×100.
Negation cues (English): not, no, never, none, nobody, nothing, neither, nor, cannot, without, n't.
Exact copy: share of test references with ≥15 words that the output reproduces character for character (a sign that the system saw the test text during training).
