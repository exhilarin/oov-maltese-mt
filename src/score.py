"""Score every results/preds/*.tsv the same way: sacreBLEU, chrF++, COMET (if comet_score.py ran) and negation checks.
Baselines and our own systems are in separate tables. Paired bootstrap: ours vs. the model it was fine-tuned from.
usage: python src/score.py  ->  results/scores.md, results/scores.json"""
import glob, json, os, random, sys

sys.path.insert(0, os.path.dirname(__file__))
from common import en_neg, read_tsv
import sacrebleu

OURS = ("nllb-600m-emea",)
BASE_OF = {"nllb-600m-emea": "nllb-200-distilled-600M"}
SET_NAMES = {"emea": "EMEA held-out medicines (2,000 sent.)", "ntrex": "NTREX-128 news (1,997 sent.)"}


def load(name, s):
    p = f"results/preds/{name}__{s}.tsv"
    return read_tsv(p) if os.path.exists(p) else None


def comet(name, s):
    p = f"results/preds/{name}__{s}.comet.json"
    return json.load(open(p))["system"] if os.path.exists(p) else None


def neg_stats(rows):
    """Reference has a negation cue -> does the output keep one? Reference has none -> does the output invent one?"""
    pos = [r for r in rows if en_neg(r["ref"]) > 0]
    zero = [r for r in rows if en_neg(r["ref"]) == 0]
    kept = sum(en_neg(r["hyp"]) > 0 for r in pos) / max(1, len(pos))
    invented = sum(en_neg(r["hyp"]) > 0 for r in zero) / max(1, len(zero))
    return 100 * kept, 100 * invented, len(pos)


def exact_long(rows, min_words=15):
    """Share of long references reproduced character for character: a memorisation signal (test text seen in training)."""
    long = [r for r in rows if len(r["ref"].split()) >= min_words]
    return 100 * sum(r["hyp"].strip() == r["ref"].strip() for r in long) / max(1, len(long))


def pair_stats(rows):
    by = {}
    for r in rows:
        by.setdefault(r["id"][:-4], {})[r["id"][-3:]] = r["hyp"]
    ok = sum(en_neg(p["neg"]) > en_neg(p["pos"]) for p in by.values())
    dropped = sum(en_neg(p["neg"]) == 0 for p in by.values())
    invented = sum(en_neg(p["pos"]) > 0 for p in by.values())
    n = len(by)
    return 100 * ok / n, 100 * dropped / n, 100 * invented / n, n


def bootstrap(a_rows, b_rows, n=1000, seed=0):
    """Share of paired resampled test sets on which system A has higher corpus chrF++ than system B.
    Sentence n-gram statistics are extracted once; a resample only sums them (sacreBLEU's own scoring code)."""
    m = sacrebleu.metrics.CHRF(word_order=2)
    ref = [[r["ref"] for r in a_rows]]
    sa = m._extract_corpus_statistics([r["hyp"] for r in a_rows], ref)
    sb = m._extract_corpus_statistics([r["hyp"] for r in b_rows], ref)
    rng = random.Random(seed); k = len(a_rows); wins = 0
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        fa = m._compute_score_from_stats([sum(c) for c in zip(*(sa[i] for i in idx))]).score
        fb = m._compute_score_from_stats([sum(c) for c in zip(*(sb[i] for i in idx))]).score
        wins += fa > fb
    return wins / n


names = sorted({os.path.basename(p).split("__")[0] for p in glob.glob("results/preds/*__*.tsv")})
out, md = {}, ["# Results (Maltese -> English)", ""]
sig = None
for s, title in SET_NAMES.items():
    tables = {"Baselines": [], "Ours": []}
    for n in names:
        rows = load(n, s)
        if not rows: continue
        meta = json.load(open(f"results/preds/{n}__{s}.json"))
        h, r = [x["hyp"] for x in rows], [x["ref"] for x in rows]
        bleu = sacrebleu.metrics.BLEU(); chrf = sacrebleu.metrics.CHRF(word_order=2)
        b, c = bleu.corpus_score(h, [r]), chrf.corpus_score(h, [r])
        sig = f"BLEU: `{bleu.get_signature()}` · chrF++: `{chrf.get_signature()}`"
        cm = comet(n, s)
        kept, inv, npos = neg_stats(rows)
        ex = exact_long(rows)
        res = {"exact_long": round(ex, 1), "bleu": round(b.score, 2), "chrf": round(c.score, 2), "comet": cm and round(100 * cm, 2),
               "neg_kept": round(kept, 1), "neg_invented": round(inv, 1), "sent_per_sec": meta["sent_per_sec"],
               "params_M": meta["params_M"], "revision": meta["revision"], "hardware": meta["hardware"]}
        if n in BASE_OF and load(BASE_OF[n], s):
            res["p_better_than_base"] = bootstrap(rows, load(BASE_OF[n], s))
        out[f"{n}__{s}"] = res
        tables["Ours" if n.startswith(OURS) else "Baselines"].append(
            f"| {meta['model']} | {meta['revision'][:8]} | {meta['params_M']} | {res['bleu']:.2f} | {res['chrf']:.2f} | "
            f"{'-' if cm is None else f'{100 * cm:.2f}'} | {kept:.1f} | {inv:.1f} | {ex:.1f} | {meta['sent_per_sec']} |")
    head = ("| system | revision | params (M) | BLEU | chrF++ | COMET-22 | negation kept % | negation invented % "
            "| exact copy of reference, ≥15 words % | sent/s (T4) |\n|---|---|---|---|---|---|---|---|---|---|")
    for k, v in tables.items():
        if v: md += [f"### {k} · {title}", "", head, *v, ""]
# negation minimal pairs
rows_md = []
for n in names:
    rows = load(n, "neg")
    if not rows: continue
    acc, dropped, inv, k = pair_stats(rows)
    out[f"{n}__neg"] = {"pair_acc": round(acc, 1), "neg_dropped": round(dropped, 1), "neg_on_positive": round(inv, 1)}
    rows_md.append(f"| {n}{' (ours)' if n.startswith(OURS) else ''} | {acc:.1f} | {dropped:.1f} | {inv:.1f} |")
if rows_md:
    md += [f"### Negation minimal pairs ({k} pairs, 53 held-out medicines)", "",
           "| system | pair accuracy % | negative input, no negation in output % | positive input, negation in output % |",
           "|---|---|---|---|", *rows_md, ""]
for n in names:
    for s in SET_NAMES:
        p = out.get(f"{n}__{s}", {}).get("p_better_than_base")
        if p is not None:
            md.append(f"Paired bootstrap (1,000 resamples, chrF++), {s}: {n} beats {BASE_OF[n]} in {100 * p:.1f} % of resamples.")
md += ["", f"Signatures: {sig}", "COMET: Unbabel/wmt22-comet-da, ×100.",
       "Negation cues (English): not, no, never, none, nobody, nothing, neither, nor, cannot, without, n't.",
       "Exact copy: share of test references with ≥15 words that the output reproduces character for character "
       "(a sign that the system saw the test text during training)."]
open("results/scores.md", "w").write("\n".join(md) + "\n")
json.dump(out, open("results/scores.json", "w"), indent=1)
print("\n".join(md))
