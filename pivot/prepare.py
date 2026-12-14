"""Freeze the Maltese-Turkish test set before any output is seen.
NTREX-128 newstest2019 is multi-parallel: one English original, human translations into Maltese and Turkish,
same line = same sentence. We take 500 test items (seed 42) + 10 prompt-design items for the judge, and write a
SHA-256 of the test file so later edits are visible.
usage: python pivot/prepare.py  ->  pivot/data/{test,judge_dev}.tsv, pivot/data/FROZEN.txt"""
import hashlib, os, random, sys, urllib.request
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import NTREX, _common, write_tsv

RAW = "data/raw"; OUT = "pivot/data"; SEED = 42; N_TEST = 500; N_JUDGE_DEV = 10


def lines(code):
    p = os.path.join(RAW, f"ntrex.{code}")
    if not os.path.exists(p):
        os.makedirs(RAW, exist_ok=True)
        urllib.request.urlretrieve(NTREX.format(code if code == "src.eng" else f"ref.{code}"), p)
    return open(p, encoding="utf-8-sig").read().strip().split("\n")


mt, tr, en = lines("mlt"), lines("tur"), lines("src.eng")
assert len(mt) == len(tr) == len(en) == 1997, (len(mt), len(tr), len(en))
rows = [{"id": f"ntrex-{i:04d}", "mt": _common(m), "tr": _common(t), "en": _common(e)}
        for i, (m, t, e) in enumerate(zip(mt, tr, en))]
rows = [r for r in rows if r["mt"] and r["tr"] and len(r["en"].split()) >= 3]  # drop empty / headline fragments
random.Random(SEED).shuffle(rows)
test, judge_dev = rows[:N_TEST], rows[N_TEST:N_TEST + N_JUDGE_DEV]
os.makedirs(OUT, exist_ok=True)
F = ["id", "mt", "tr", "en"]
write_tsv(f"{OUT}/test.tsv", test, F)
write_tsv(f"{OUT}/judge_dev.tsv", judge_dev, F)
sha = hashlib.sha256(open(f"{OUT}/test.tsv", "rb").read()).hexdigest()
open(f"{OUT}/FROZEN.txt", "w").write(
    f"frozen {date.today()} before any system output\nsource: NTREX-128 newstest2019 (mlt, tur, eng)\n"
    f"usable rows {len(rows)} of 1997, seed {SEED}\ntest.tsv {len(test)} items sha256 {sha}\n"
    f"judge_dev.tsv {len(judge_dev)} items (only these were used to write the judge prompt)\n")
print(open(f"{OUT}/FROZEN.txt").read())
