"""Examples for the error analysis: where fine-tuning helped / hurt (sentence chrF++), and negation failures.
usage: python src/error_analysis.py [--ours nllb-600m-emea --base nllb-200-distilled-600M]  ->  results/examples.md"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from common import en_neg, read_tsv
import sacrebleu

ap = argparse.ArgumentParser()
ap.add_argument("--ours", default="nllb-600m-emea"); ap.add_argument("--base", default="nllb-200-distilled-600M")
ap.add_argument("--k", type=int, default=6)
a = ap.parse_args()


def load(n, s):
    return read_tsv(f"results/preds/{n}__{s}.tsv")


def chrf(h, r):
    return sacrebleu.sentence_chrf(h, [r], word_order=2).score


md = ["# Example outputs", ""]
for s in ("emea", "ntrex"):
    o, b = load(a.ours, s), load(a.base, s)
    d = sorted(((chrf(x["hyp"], x["ref"]) - chrf(y["hyp"], y["ref"]), x, y) for x, y in zip(o, b)), key=lambda t: t[0])
    for title, part in (("fine-tuning helped most", d[::-1][:a.k]), ("fine-tuning hurt most", d[:a.k])):
        md += [f"## {s}: {title}", ""]
        for delta, x, y in part:
            md += [f"- **{x['id']}** (Δ chrF++ {delta:+.1f})", f"  - MT: {x['src']}", f"  - REF: {x['ref']}",
                   f"  - BASE: {y['hyp']}", f"  - OURS: {x['hyp']}", ""]
names = sorted({f.split("__")[0] for f in os.listdir("results/preds") if f.endswith("__neg.tsv")})
md += ["## Negation minimal pairs: failures", ""]
for n in names:
    rows = load(n, "neg"); by = {}
    for r in rows:
        by.setdefault(r["id"][:-4], {})[r["id"][-3:]] = r
    bad = [p for p in by.values() if en_neg(p["neg"]["hyp"]) <= en_neg(p["pos"]["hyp"])]
    md += [f"### {n}: {len(bad)} / {len(by)} pairs failed", ""]
    for p in bad[:3]:
        md += [f"- NEG IN: {p['neg']['src']}", f"  - OUT: {p['neg']['hyp']}", f"- POS IN: {p['pos']['src']}",
               f"  - OUT: {p['pos']['hyp']}", ""]
open("results/examples.md", "w").write("\n".join(md) + "\n")
print("\n".join(md[:60]))
