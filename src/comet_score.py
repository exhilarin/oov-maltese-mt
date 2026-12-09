"""COMET-22 (Unbabel/wmt22-comet-da) for every prediction file of the EMEA and NTREX test sets.
Separate script because `pip install unbabel-comet` pins its own library versions: run it after all translation.
usage: python src/comet_score.py  ->  results/preds/<name>__<set>.comet.json"""
import glob, json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from common import read_tsv
from comet import download_model, load_from_checkpoint

model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
for p in sorted(glob.glob("results/preds/*__emea.tsv") + glob.glob("results/preds/*__ntrex.tsv")):
    out = p[:-4] + ".comet.json"
    if os.path.exists(out):
        continue
    rows = read_tsv(p)
    r = model.predict([{"src": x["src"], "mt": x["hyp"], "ref": x["ref"]} for x in rows], batch_size=64, gpus=1)
    json.dump({"system": r.system_score, "segments": [round(s, 4) for s in r.scores]}, open(out, "w"))
    print(os.path.basename(p), round(100 * r.system_score, 2))
