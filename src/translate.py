"""Translate one test set with one model (Maltese -> English), beam 4, and store hypotheses + run metadata.
usage: python src/translate.py MODEL --set emea|ntrex|dev|neg [--limit N] [--batch 16] [--name NAME]
  writes results/preds/<name>__<set>.tsv  (id, src, ref, hyp)  and  .json  (model, revision, speed, GPU)."""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from common import read_tsv, write_tsv

SETS = {"emea": "data/emea/test.tsv", "dev": "data/emea/dev.tsv", "ntrex": "data/ntrex/test.tsv",
        "neg": "data/negation/pairs.tsv"}


def load_set(name, limit=None):
    rows = read_tsv(SETS[name])
    if name == "neg":  # each pair -> two inputs that differ only in polarity
        rows = [{"id": r["id"] + s, "mt": r["mt" + s], "en": r["en_ref_neg"] if s == "_neg" else ""}
                for r in rows for s in ("_neg", "_pos")]
    return rows[:limit] if limit else rows


def short(model):
    return os.path.basename(model.rstrip("/"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--set", default="emea"); ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--name"); ap.add_argument("--fp32", action="store_true", help="T5/MADLAD overflow in fp16")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    rows = load_set(a.set, a.limit)
    kind = "nllb" if "nllb" in a.model.lower() or os.path.exists(os.path.join(a.model, "nllb.flag")) else \
        "madlad" if "madlad" in a.model.lower() else "marian"
    tok = AutoTokenizer.from_pretrained(a.model, **({"src_lang": "mlt_Latn"} if kind == "nllb" else {}))
    dtype = torch.float32 if a.fp32 or not torch.cuda.is_available() else torch.float16
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=dtype).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    gen = {"num_beams": a.beams, "max_new_tokens": 256}
    if kind == "nllb":
        gen["forced_bos_token_id"] = tok.convert_tokens_to_ids("eng_Latn")
    prefix = "<2en> " if kind == "madlad" else ""

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["mt"]))  # length-sorted batches, order restored
    hyps = [None] * len(rows)
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for b in range(0, len(order), a.batch):
        idx = order[b: b + a.batch]
        enc = tok([prefix + rows[i]["mt"] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=256).to(dev)
        with torch.inference_mode():
            out = model.generate(**enc, **gen)
        for i, h in zip(idx, tok.batch_decode(out, skip_special_tokens=True)):
            hyps[i] = h.strip()
        print(f"\r{b + len(idx)}/{len(rows)}", end="", flush=True)
    if dev == "cuda": torch.cuda.synchronize()
    secs = time.time() - t0
    print()

    name = a.name or short(a.model)
    os.makedirs("results/preds", exist_ok=True)
    write_tsv(f"results/preds/{name}__{a.set}.tsv",
              [{"id": r["id"], "src": r["mt"], "ref": r["en"], "hyp": h} for r, h in zip(rows, hyps)],
              ["id", "src", "ref", "hyp"])
    rev = "local"
    if not os.path.isdir(a.model):
        from huggingface_hub import HfApi
        rev = HfApi().model_info(a.model).sha
    meta = {"model": a.model, "revision": rev, "set": a.set, "segments": len(rows), "beams": a.beams,
            "dtype": str(dtype).replace("torch.", ""), "seconds": round(secs, 1),
            "sent_per_sec": round(len(rows) / secs, 2),
            "hardware": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6)}
    json.dump(meta, open(f"results/preds/{name}__{a.set}.json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
