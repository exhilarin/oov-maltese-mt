"""Negation minimal pairs (Week 11, slides 21-22: "two inputs that differ only in polarity").
Take held-out EMEA test sentences with exactly one Maltese negation, remove it with a fixed rule
(m'għandekx -> għandek, ma jistax -> jista', ...), and keep everything else identical.
A system passes a pair if its English output for the negative input has MORE negation cues than for the positive one.
usage: python src/make_negation_suite.py  ->  data/negation/pairs.tsv"""
import os, random, re, sys

sys.path.insert(0, os.path.dirname(__file__))
from common import en_neg, mt_neg, read_tsv, write_tsv

# negative form -> positive form; only regular, frequent modal/copula forms (no vowel changes in the stem)
RULES = {
    "m'għandux": "għandu", "ma għandux": "għandu", "m'għandhomx": "għandhom", "ma għandhomx": "għandhom",
    "m'għandekx": "għandek", "ma għandekx": "għandek", "m'għandhiex": "għandha",
    "ma jistax": "jista'", "ma tistax": "tista'", "ma jistgħux": "jistgħu", "ma nistgħux": "nistgħu",
    "m'hemmx": "hemm", "ma hemmx": "hemm",
    "ma jkunx": "jkun", "ma tkunx": "tkun", "ma jkunux": "jkunu",
    "m'huwiex": "huwa", "m'hijiex": "hija", "m'humiex": "huma",
}
PAT = re.compile(r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(RULES, key=len, reverse=True)) + r")(?!\w)", re.I)


def positive(mt: str):
    ms = list(PAT.finditer(mt))
    if len(ms) != 1 or mt_neg(mt) != 1:  # exactly one negation, and it is one we can undo
        return None
    m = ms[0]
    rep = RULES[m.group(1).lower()]
    if m.group(1)[0].isupper():
        rep = rep[0].upper() + rep[1:]
    return mt[: m.start()] + rep + mt[m.end():]


if __name__ == "__main__":
    assert positive("Il-pazjenti m'għandhomx jieħdu Volibris.") == "Il-pazjenti għandhom jieħdu Volibris."
    assert positive("Ma jistax jintuża mal-alkoħol.") == "Jista' jintuża mal-alkoħol."
    assert positive("M'għandekx tieħu dan u qatt ma tistax") is None  # two negations -> skipped
    pool = read_tsv("data/emea/test_pool.tsv")
    pairs = []
    for r in pool:
        pos = positive(r["mt"])
        # the reference must agree: exactly one English negation cue, short enough to read in a slide
        if pos and en_neg(r["en"]) == 1 and len(r["mt"].split()) <= 40:
            pairs.append({"group": r["group"], "mt_neg": r["mt"], "mt_pos": pos, "en_ref_neg": r["en"]})
    random.Random(42).shuffle(pairs)
    pairs = pairs[:300]
    for i, p in enumerate(pairs):
        p["id"] = f"neg-{i:03d}"
    os.makedirs("data/negation", exist_ok=True)
    write_tsv("data/negation/pairs.tsv", pairs, ["id", "group", "mt_neg", "mt_pos", "en_ref_neg"])
    print(len(pairs), "pairs from", len({p["group"] for p in pairs}), "held-out medicines")
    for p in pairs[:5]:
        print(" -", p["mt_neg"], "\n +", p["mt_pos"], "\n  ", p["en_ref_neg"])
