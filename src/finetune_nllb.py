"""Our system: fine-tune NLLB-200-distilled-600M on the cleaned EMEA train split (Maltese -> English).
Checkpoint chosen by chrF++ on 300 dev sentences (dev = 30 medicines never seen in training); test is decoded once afterwards.
usage: python src/finetune_nllb.py --steps 3000 --out nllb-600m-emea"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.dirname(__file__))
from common import read_tsv

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="facebook/nllb-200-distilled-600M")
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--eval-every", type=int, default=500)
ap.add_argument("--dev-n", type=int, default=300); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="nllb-600m-emea")
a = ap.parse_args()

import numpy as np, sacrebleu, torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, set_seed)
from transformers.optimization import Adafactor

set_seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.base, src_lang="mlt_Latn", tgt_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(a.base)
model.config.dropout = 0.1
model.generation_config.forced_bos_token_id = tok.convert_tokens_to_ids("eng_Latn")
model.generation_config.num_beams = 1  # greedy for checkpoint selection (fast); test uses beam 4
model.generation_config.max_new_tokens = 200

need = a.steps * a.batch  # every training example is seen at most once
train = read_tsv("data/emea/train.tsv")[:need]
dev = read_tsv("data/emea/dev.tsv")
dev = random.Random(a.seed).sample(dev, a.dev_n)


def enc(b):
    return tok(b["mt"], text_target=b["en"], max_length=128, truncation=True)


cols = ["id", "group", "mt", "en"]
tr = Dataset.from_list(train).map(enc, batched=True, remove_columns=cols)
dv = Dataset.from_list(dev).map(enc, batched=True, remove_columns=cols)


def metrics(p):
    preds, labels = p
    preds = np.where(preds < 0, tok.pad_token_id, preds)
    labels = np.where(labels < 0, tok.pad_token_id, labels)
    h = tok.batch_decode(preds, skip_special_tokens=True)
    r = tok.batch_decode(labels, skip_special_tokens=True)
    return {"chrf": sacrebleu.corpus_chrf(h, [r], word_order=2).score, "bleu": sacrebleu.corpus_bleu(h, [r]).score}


args = Seq2SeqTrainingArguments(
    output_dir=a.out + "-ckpt", max_steps=a.steps, per_device_train_batch_size=a.batch, per_device_eval_batch_size=32,
    warmup_steps=200, lr_scheduler_type="linear", fp16=torch.cuda.is_available(),
    eval_strategy="steps", eval_steps=a.eval_every, save_steps=a.eval_every, save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="chrf", greater_is_better=True,
    predict_with_generate=True, logging_steps=50, report_to=[], seed=a.seed)
# no label smoothing and no model in the collator: the model shifts the labels itself (transformers 5 rejects
# decoder_input_ids from the collator together with its own decoder embeddings)
# Adafactor: optimizer state ~1/4 of AdamW, so a 600M model trains on a 16 GB T4
opt = Adafactor(model.parameters(), lr=a.lr, scale_parameter=False, relative_step=False, warmup_init=False)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tr, eval_dataset=dv, processing_class=tok,
                         data_collator=DataCollatorForSeq2Seq(tok), compute_metrics=metrics,
                         optimizers=(opt, None))
trainer.train()
trainer.save_model(a.out); tok.save_pretrained(a.out)
os.makedirs("results", exist_ok=True)
log = [x for x in trainer.state.log_history]
json.dump({"base": a.base, "steps": a.steps, "batch": a.batch, "lr": a.lr, "train_pairs_used": len(train),
           "dev_n": a.dev_n, "best_checkpoint": trainer.state.best_model_checkpoint,
           "best_dev_chrf": trainer.state.best_metric, "log": log},
          open("results/finetune_log.json", "w"), indent=1)
print("best", trainer.state.best_model_checkpoint, trainer.state.best_metric)
