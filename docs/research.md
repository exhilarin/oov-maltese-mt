# Research notes: why Maltese → English, which data, which models

## 1. The problem

**Task:** machine translation (MT) of **Maltese medicine information into English**: patient leaflets,
summaries of product characteristics and assessment reports of the European Medicines Agency (EMA).
**Direction:** Maltese → English. **Reader:** an English-speaking doctor, pharmacist or patient who needs to
know what the Maltese text says about a medicine. **Domain:** pharmaceutical regulatory text.

Why this direction and domain (Week 11, slide 37: "name the direction, audience, domain and context"):

* **The output can be judged by us.** None of us speaks Maltese, but all of us can read English. With English
  as the target, we can read every output and check it against the English reference.
* **Errors have a cost.** A leaflet sentence such as *M'għandekx tieħu Volibris jekk tkun tqila* ("Do not take
  Volibris if you are pregnant") turns dangerous if the negation is lost. This is the lecture's shuttle example
  (*uğramıyor* → "stops") in a medical setting, so the project measures negation on purpose.

## 2. Why Maltese

* **Low-resource.** About half a million speakers. Maltese is an official EU language, so EU/EMA texts exist
  in Maltese, but outside that there is very little parallel text. The course gives a bonus for low-resource languages.
* **Semitic grammar, Romance and English vocabulary.** Medical terms are often Italian- or English-like
  (*indeboliment renali*, *plaċebo*), while the grammar is Arabic-based. A model cannot rely on one "parent" language.
* **Negation is a circumfix.** Maltese negates a verb with *ma* before it and *-x* after it:
  *għandek* "you must" → *m'għandekx* "you must not"; *jista'* "can" → *ma jistax* "cannot".
  The negative and positive sentence differ by two short pieces. A system that underweights them reverses the instruction.
* **Spelling.** Letters ċ ġ ħ ż, the article joined with a hyphen (*il-kliewi*, *tal-qalb*) and elided
  prepositions with an apostrophe (*b'*, *f'*, *m'*, *ta'*). The OPUS release of EMEA breaks all three
  (*l- kliewi*, *ta ’*, *b 'Volibris*); our cleaning undoes this (`src/common.py`).

## 3. Data decision

| source | status | why |
|---|---|---|
| **OPUS EMEA v3** en-mt (Tiedemann, 2012) | **used: train / dev / test** | EMA documents, 989,913 aligned lines from 612 medicines; open; document IDs let us split by medicine |
| **NTREX-128** (Federmann et al., 2022) | **used: second test set** | 1,997 news sentences, professionally translated into Maltese; checks what fine-tuning does outside medicine |
| **Our negation minimal pairs** | **built by us** | 300 pairs from held-out medicines, see section 5 |
| FLORES-200 (NLLB Team, 2022) | not used | access is gated on the Hub; NTREX serves the same purpose |
| DGT, ParaCrawl, NLLB mined data | not used | legal / web text, not our domain; NLLB-mined data is part of the NLLB model's own training |
| EMA website PDFs (newer leaflets) | not used | the site blocks automated download (HTTP 429) |

**What we found in EMEA** (full numbers in `results/data_stats.md`):

* **67 % exact repeats.** Only 324,788 of the 989,913 lines are distinct pairs. Leaflets repeat the same
  boilerplate ("Keep this medicine out of the sight and reach of children") for every medicine.
* **Untranslated and misaligned rows.** 141k rows are identical on both sides (headers, numbers, untranslated text);
  58k rows have different numbers on the two sides (page numbers glued to sentences, shifted alignments).
* **Random splitting would leak.** If we split rows at random, the same boilerplate sentence sits in train and test
  (Week 11 slide 13). We therefore put **whole medicines** in one split (522 train, 30 dev, 60 test) and then delete
  every dev/test sentence whose letters-only form also occurs in train (7,506 test sentences removed).
* **The references are not perfect.** Some EMEA references disagree with the Maltese source (e.g. Maltese *erba' xhur*
  "four months" vs English "four weeks"). We keep such rows, because removing them would need a Maltese speaker;
  this lowers every system's score by the same amount.

## 4. Model choices

| model | params | type | why |
|---|---|---|---|
| Helsinki-NLP/opus-mt-mt-en (Tiedemann & Thottingal, 2020) | 77 M | Marian Transformer, Maltese→English only | small bilingual model trained on OPUS (likely including EMEA, see limitations) |
| facebook/nllb-200-distilled-600M (NLLB Team, 2022) | 600 M | multilingual Transformer, 200 languages | strong multilingual baseline; also the base of our own model |
| facebook/nllb-200-distilled-1.3B | 1.3 B | same family, larger | does size alone help? |
| google/madlad400-3b-mt (Kudugunta et al., 2023) | 3 B | T5, 400+ languages, web data | largest open MT model that fits a free T4 |

**Our model:** NLLB-200-distilled-600M fine-tuned on the cleaned EMEA train split (3,000 steps, batch 16, Adafactor,
learning rate 1e-4 with linear warm-up and decay, checkpoint chosen by chrF++ on 300 dev sentences from 30 unseen medicines).
Question: does in-domain data help on *new* medicines, what does it cost on news, and is negation handled better?

**Contamination note.** OPUS-MT and NLLB were trained on public parallel data that likely includes EMEA.
Our split by medicine and the near-duplicate check cannot undo what those models saw during pre-training.
The baselines may therefore look better on EMEA than on truly new text; NTREX (2022 release, news) is the control.

## 5. Evaluation design

* **Metrics.** sacreBLEU (BLEU, chrF++) with printed signatures, and COMET-22 (Rei et al., 2022), a learned metric that
  compares meaning rather than surface words. Week 11 slides 17-20 show why BLEU alone can reward a reversed instruction.
* **Negation kept / invented.** On the normal test sets: if the English reference contains a negation cue
  (not, no, never, cannot, without, …), does the output contain one too? If the reference has none, does the output invent one?
* **Negation minimal pairs** (Week 11, slides 21-22). From held-out medicines we take sentences with exactly one Maltese
  negation from a fixed list (*m'għandux, m'hemmx, m'għandekx, ma tkunx, m'huwiex, ma tistax*, …) and build the positive
  twin with a rule (*m'għandekx* → *għandek*). Both inputs are translated. A pair passes if the output for the negative
  input contains more negation cues than the output for the positive input. This needs no Maltese speaker to score,
  and it is exactly the "two inputs that differ only in polarity" test from the lecture.
  Limitation: positive twins are rule-made; a few may sound unnatural (*għandu ikun* instead of *għandu jkun*).
* **Significance.** Paired bootstrap resampling (Koehn, 2004), 1,000 resamples, chrF++: our model vs. the NLLB model it started from.

## 6. References

* Federmann, C., Kocmi, T., & Xin, Y. (2022). NTREX-128 – News Test References for MT Evaluation of 128 Languages. SUMEval 2022.
* Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP 2004.
* Kudugunta, S. et al. (2023). MADLAD-400: A Multilingual And Document-Level Large Audited Dataset. NeurIPS 2023 Datasets and Benchmarks.
* NLLB Team, Costa-jussà, M. R. et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation. arXiv:2207.04672.
* Papineni, K. et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL 2002.
* Popović, M. (2017). chrF++: words helping character n-grams. WMT 2017.
* Post, M. (2018). A Call for Clarity in Reporting BLEU Scores (sacreBLEU). WMT 2018.
* Rei, R. et al. (2022). COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task. WMT 2022.
* Tiedemann, J. (2012). Parallel Data, Tools and Interfaces in OPUS. LREC 2012.
* Tiedemann, J., & Thottingal, S. (2020). OPUS-MT – Building open translation services for the World. EAMT 2020.
* Week 11 slides, COE025 (30 November 2026): adequacy vs. fluency, grouped splits, clipped n-gram precision, polarity tests.
