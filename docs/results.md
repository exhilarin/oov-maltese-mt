
# Results and error analysis

All numbers: Maltese → English, beam 4, one Tesla T4, sacreBLEU 2.6.0 (BLEU and chrF++ signatures in
[`results/scores.md`](../results/scores.md)), COMET = Unbabel/wmt22-comet-da × 100.

## Main tables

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

## Reading the tables

* **Fine-tuning helps exactly where we trained it.** On 60 medicines the model never saw, NLLB-600M goes from
  72.4 to 77.3 chrF++, from 53.6 to 61.6 BLEU and from 81.5 to 84.5 COMET. That is above NLLB-1.3B (75.5 chrF++, 82.9 COMET), a model twice its size. The
  paired bootstrap prefers our model in 100 % of 1,000 resamples, so the gain is not luck in the sample.
* **It costs general quality.** On NTREX news the same model drops from 68.8 to 65.7 chrF++ and from 79.7 to 78.0 COMET (bootstrap: 0 % of
  resamples better). 3,000 steps of leaflet sentences push the model towards leaflet style.
* **OPUS-MT looks best on medicine but is the worst on news** (83.9 vs 62.2 chrF++). It reproduces 12.3 % of long
  (≥ 15 words) EMEA references character for character and 0.0 % of long news references. OPUS-MT is trained on
  OPUS, which includes EMEA, so many of our test sentences were in its training data. Our medicine split protects
  our own model's test, not a pre-trained baseline's. The clean comparisons are therefore (1) our model vs. its
  starting point NLLB-600M, which shares its pre-training, and (2) the news test.
* **All three metrics agree on the ranking** of the NLLB systems on both test sets, so the gain is not a
  surface-overlap artefact of BLEU.
* **Bigger is better among the general models:** NLLB-1.3B beats NLLB-600M on both tests (+3.1 chrF++ on EMEA,
  +3.1 on news) at half the speed (7.0 vs 13.3 sentences per second).

## Negation

* **Negation kept** (reference has *not / no / never / … / n't*; does the output?) is 92–96 % for all systems on
  EMEA. Ours raises NLLB-600M from 92.6 % to 94.0 % and lowers invented negations from 1.9 % to 1.4 %.
* **Minimal pairs** isolate polarity. Our model passes 97.7 % of the 300 pairs, OPUS-MT 97.3 %, NLLB-600M 96.0 %,
  NLLB-1.3B 93.0 %, and the largest model, MADLAD-400 3B, only 85.7 %.
* **MADLAD writes the warning it expects.** Its typical error is not dropping a negation (2.0 %) but adding one to a
  positive sentence (12.7 %):

| Maltese input (positive twin) | MADLAD output |
|---|---|
| Ġestjoni ta' doża eċċessiva **Hemm** antidotu speċifiku għal Preotact. | Overdose management There is **no** specific antidote for Preotact. |
| Myocet **għandu** jintuża f'nies li jistgħu jkunu sensittivi żżejjed (allerġiċi) għal doxorubicin … | Myocet should **not** be used in people who may be hypersensitive (allergic) to doxorubicin … |
| Nespo **għandu** effett fuq il-ħila tiegħek biex issuq jew li tħaddem magni. | Nespo has **no** effect on your ability to drive or use machines. |

  The positive twins are unusual leaflet sentences on purpose, and MADLAD "corrects" them to the familiar
  warning. For a reader this is the dangerous direction: the output is fluent and sounds right.
* **Failures shared by every system** come from sentences with a second negation. *Tużax Noxafil waqt it-tqala
  sakemm (ma) jkunx qallek it-tabib* — “do not use Noxafil in pregnancy unless/until your doctor tells you” — keeps
  *Do not use* in both outputs, so the lexical check cannot separate them. 1–2 of each system's failures are of this
  kind; they are a limit of the test, not of the models.

## Where fine-tuning helped and hurt (sentence chrF++, ours vs NLLB-600M)

Full lists: [`results/examples.md`](../results/examples.md).

**Helped most: medicine names and leaflet headings.** The base model translates brand names as words:

| Maltese | NLLB-600M | ours |
|---|---|---|
| KIF GĦANDEK TUŻA NEULASTA | How to Use Christmas | HOW TO USE NEULASTA |
| KIF GĦANDEK TIEĦU XAGRID | How to Eat Vegetables | HOW TO TAKE XAGRID |
| QABEL MA TIEĦU AXURA | Before Taking a Shower | BEFORE YOU TAKE AXURA |
| 60, 000 p. m. | Manufacture from materials of any heading, except that of iron or non-alloy steel … | 60,000 p. m. |

**Hurt most: valid paraphrases and non-leaflet text.** Many of the largest drops are correct translations in other
words (*Draw as much air into the syringe as the dose …* → *Withdraw the amount of air into the syringe equal to the
required dose …*), which a single reference punishes. Real errors appear in EMA administrative text that is not a
leaflet (*Purchases of new hardware for the operation of the Agency* → *New equipment for the Agency's operation*)
and on news.

## Limitations

* Baseline EMEA scores are inflated by training-data overlap; the news test is clean.
* One reference per sentence; BLEU and chrF++ punish paraphrases.
* The negation check is lexical, and the positive twins are rule-made.
* MADLAD was run only on the minimal pairs (fp32 3B ran out of memory on the full tests on a 16 GB T4).
* One fine-tuning run, one seed, no hyper-parameter search.
