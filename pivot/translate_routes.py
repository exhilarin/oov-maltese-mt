"""Direct vs English-pivot with ONE NLLB checkpoint, so the route is the only thing that changes.
direct: src -> tgt (one call).  pivot: src -> eng_Latn, then eng_Latn -> tgt (two calls, English kept).
Source code is set on the tokenizer, target code forced as first token (forced_bos_token_id). Beam 4 for all calls.
usage: python pivot/translate_routes.py --dir mt-tr|tr-mt [--limit N]  ->  pivot/results/<dir>.tsv + .json"""
import argparse, json, os, platform, random, sys, time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import read_tsv, write_tsv

MODEL = "facebook/nllb-200-distilled-600M"
CODE = {"mt": "mlt_Latn", "tr": "tur_Latn", "en": "eng_Latn"}
SEED, BEAMS, MAX_NEW, BATCH = 42, 4, 256, 16


def run(model, tok, texts, src, tgt):
    import torch
    tok.src_lang = CODE[src]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # length-sorted batches, order restored
    out = [None] * len(texts)
    for b in range(0, len(order), BATCH):
        idx = order[b:b + BATCH]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=256).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, num_beams=BEAMS, max_new_tokens=MAX_NEW,
                                 forced_bos_token_id=tok.convert_tokens_to_ids(CODE[tgt]))
        for i, h in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = h.strip()
        print(f"\r  {src}->{tgt} {b + len(idx)}/{len(texts)}", end="", flush=True)
    print()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True, choices=["mt-tr", "tr-mt"])
    ap.add_argument("--limit", type=int); a = ap.parse_args()
    import torch, transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(os.cpu_count())
    src, tgt = a.dir.split("-")
    rows = read_tsv("pivot/data/test.tsv")[:a.limit]
    path = snapshot_download(MODEL, allow_patterns=["*.json", "*.model", "pytorch_model.bin"])
    rev = os.path.basename(path)  # snapshot dir name = Hub commit sha
    tok = AutoTokenizer.from_pretrained(path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(path).eval().to(dev)  # fp32 on both, same numbers
    srcs = [r[src] for r in rows]
    t = {}
    t0 = time.time(); direct = run(model, tok, srcs, src, tgt); t["direct"] = time.time() - t0
    t0 = time.time(); eng = run(model, tok, srcs, src, "en"); piv = run(model, tok, eng, "en", tgt)
    t["pivot"] = time.time() - t0
    os.makedirs("pivot/results", exist_ok=True)
    write_tsv(f"pivot/results/{a.dir}.tsv",
              [{"id": r["id"], "src": r[src], "ref": r[tgt], "ref_en": r["en"], "direct": d, "pivot_en": e,
                "pivot": p} for r, d, e, p in zip(rows, direct, eng, piv)],
              ["id", "src", "ref", "ref_en", "direct", "pivot_en", "pivot"])
    meta = {"model": MODEL, "revision": rev, "direction": a.dir, "codes": [CODE[src], CODE[tgt]],
            "pivot": f"{CODE[src]} -> eng_Latn -> {CODE[tgt]}", "items": len(rows), "num_beams": BEAMS,
            "max_new_tokens": MAX_NEW, "batch": BATCH, "seed": SEED, "dtype": "float32",
            "hardware": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads(),
            "seconds": {k: round(v, 1) for k, v in t.items()}, "torch": torch.__version__,
            "transformers": transformers.__version__, "date": datetime.now().isoformat(timespec="minutes")}
    json.dump(meta, open(f"pivot/results/{a.dir}.json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
