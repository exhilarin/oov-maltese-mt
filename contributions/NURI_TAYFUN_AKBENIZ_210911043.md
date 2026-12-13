# Nuri Tayfun Akbeniz (210911043, @akbenizt)

**Role:** research and related work: task definition, data choice, models, evaluation design.

## What I did

* **Task definition.** Fixed direction, reader and domain (Week 11, slide 37): Maltese → English medicine
  information for English-reading doctors and patients, and why negation is the risk to measure.
* **Data survey.** Compared EMEA, NTREX-128, FLORES-200, DGT/ParaCrawl and the EMA website, and documented why
  EMEA + NTREX are used and what is wrong with raw EMEA (repeats, untranslated rows, imperfect references).
* **Models.** Checked which open MT models support Maltese (OPUS-MT, NLLB-200, MADLAD-400) and wrote the
  contamination note.
* **Related work.** Wrote `docs/research.md` with the references (BLEU, chrF++, sacreBLEU, COMET-22, bootstrap).

## Files

* `docs/research.md`
