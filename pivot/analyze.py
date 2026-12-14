"""Everything after translation and judging, for each direction found in pivot/results/:
1. BLEU (the floor) and chrF++ for direct vs pivot on the same items, paired bootstrap on chrF++.
2. Pivot step check: NTREX's English side is the ORIGINAL, so step 1 (source -> English) can be scored on its own.
3. Judge: decode letters with the key, position consistency (round 1 vs 2), reference conflicts (round 1 vs 3),
   final decision, flagged items.
4. Calibration: write a blind review sheet (own X/Y order, judge answers not shown); once a bilingual reviewer has
   filled the `choice` column, Cohen's kappa judge vs. human.
usage: python pivot/analyze.py  ->  pivot/results/report.md, pivot/results/summary.json, pivot/calibration/*"""
import glob, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import clean_mt, read_tsv, write_tsv
import re
import sacrebleu

N_CAL = 40
LANG = {"mt": "Maltese", "tr": "Turkish"}


def kappa(a, b):
    """Cohen's kappa for two label lists of equal length."""
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n / n
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


assert abs(kappa(list("aabb"), list("aabb")) - 1) < 1e-9 and abs(kappa(list("abab"), list("aabb"))) < 1e-9


def bootstrap(rows, n=1000, seed=0):
    m = sacrebleu.metrics.CHRF(word_order=2); ref = [[r["ref"] for r in rows]]
    sd = m._extract_corpus_statistics([r["direct"] for r in rows], ref)
    sp = m._extract_corpus_statistics([r["pivot"] for r in rows], ref)
    rng = random.Random(seed); k = len(rows); wins = 0
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        f = lambda st: m._compute_f_score([sum(c) for c in zip(*(st[i] for i in idx))])
        wins += f(sd) > f(sp)
    return 100 * wins / n


def metrics(hyps, refs):
    return {"BLEU": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "chrF++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2)}


def judge_stats(d, rows):
    p = f"pivot/judge/{d}.jsonl"
    if not os.path.exists(p):
        return None, {}
    key = json.load(open(f"pivot/judge/{d}.key.json"))
    by = {}
    for j in map(json.loads, open(p)):
        by.setdefault(j["id"], {})[j["round"]] = j

    def dec(i, rnd, c):  # letter -> system name; round 2 saw B first
        if c in ("tie", "review"):
            return c
        order = key[i] if rnd != 2 else key[i][::-1]
        return order[0] if c == "A" else order[1]

    final, out = {}, Counter()
    for r in rows:
        i = r["id"]
        if i not in key:
            continue
        if r["direct"] == r["pivot"]:
            final[i] = "tie"; out["identical"] += 1; continue
        if len(by.get(i, {})) < 3:
            continue
        r1, r2, r3 = (dec(i, k, by[i][k]["choice"]) for k in (1, 2, 3))
        out["r1_" + r1] += 1
        consistent = r1 == r2
        out["position_consistent"] += consistent
        conflict = r1 != r3
        out["ref_conflict"] += conflict
        final[i] = r1 if consistent and not conflict else "review"
        out["final_" + final[i]] += 1
    out["judged"] = sum(1 for i in final) - out["identical"]
    return final, dict(out)


def calibration(d, rows, final):
    os.makedirs("pivot/calibration", exist_ok=True)
    sheet, key_p = f"pivot/calibration/{d}_review.tsv", f"pivot/calibration/{d}_key.json"
    s, t = d.split("-")
    if not os.path.exists(sheet):
        pool = [r for r in rows if r["id"] in final and r["direct"] != r["pivot"]]
        pick = random.Random(7).sample(pool, min(N_CAL, len(pool)))
        rng = random.Random(8); key = {}; out = []
        for r in pick:
            key[r["id"]] = rng.choice([["direct", "pivot"], ["pivot", "direct"]])
            out.append({"id": r["id"], "source_" + s: r["src"], "english_original": r["ref_en"],
                        "reference_" + t: r["ref"], "X": r[key[r["id"]][0]], "Y": r[key[r["id"]][1]],
                        "choice": "", "note": ""})
        write_tsv(sheet, out, list(out[0]))
        json.dump(key, open(key_p, "w"), indent=0)
    key = json.load(open(key_p))
    filled = [r for r in read_tsv(sheet) if r["choice"].strip()]
    if not filled:
        return {"items": len(key), "status": "waiting for bilingual reviewer"}
    hum = {r["id"]: {"X": key[r["id"]][0], "Y": key[r["id"]][1]}.get(r["choice"].strip(), r["choice"].strip())
           for r in filled}
    ids = [i for i in hum if i in final]
    j = [final[i] if final[i] != "review" else "tie" for i in ids]  # a "review" item gets no winner
    h = [hum[i] for i in ids]
    dis = [{"id": i, "judge": final[i], "human": hum[i]} for i in ids if final[i] != hum[i]]
    return {"items": len(ids), "kappa": round(kappa(j, h), 3), "agreement_%": round(100 * sum(
        x == y for x, y in zip(j, h)) / len(ids), 1), "disagreements": dis}


def main():
    summary, md = {}, ["# Direct vs English pivot: NLLB-200-distilled-600M, Maltese <-> Turkish", ""]
    for p in sorted(glob.glob("pivot/results/*-*.tsv")):
        d = os.path.basename(p)[:-4]; s, t = d.split("-")
        rows = read_tsv(p); meta = json.load(open(p[:-4] + ".json"))
        refs = [r["ref"] for r in rows]
        res = {"direct": metrics([r["direct"] for r in rows], refs), "pivot": metrics([r["pivot"] for r in rows], refs)}
        step1 = metrics([r["pivot_en"] for r in rows], [r["ref_en"] for r in rows])
        same = sum(r["direct"] == r["pivot"] for r in rows)
        diag = None
        if t == "mt":  # NLLB sometimes writes OPUS-tokenised Maltese ("il- ħalib", "ta '"): a surface artefact
            split = lambda x: bool(re.search(r"\b\w+- \w|\w '", x))
            diag = {k: dict(metrics([clean_mt(r[k]) for r in rows], refs),
                            split_clitic_outputs=sum(split(r[k]) for r in rows)) for k in ("direct", "pivot")}
        boot = bootstrap(rows)
        final, js = judge_stats(d, rows)
        cal = calibration(d, rows, final) if final else None
        summary[d] = {"items": len(rows), "metrics": res, "pivot_step1_vs_english_original": step1,
                      "identical_outputs": same, "maltese_detok_diagnostic": diag, "direct_beats_pivot_chrF_bootstrap_%": boot, "judge": js,
                      "calibration": cal, "run": meta}
        md += [f"## {LANG[s]} -> {LANG[t]} ({meta['codes'][0]} -> {meta['codes'][1]}), {len(rows)} frozen NTREX items", "",
               "| route | BLEU (floor) | chrF++ |", "|---|---|---|",
               f"| direct ({s}->{t}) | {res['direct']['BLEU']} | {res['direct']['chrF++']} |",
               f"| pivot ({s}->en->{t}) | {res['pivot']['BLEU']} | {res['pivot']['chrF++']} |", "",
               *([f"* Diagnostic, not the official score: {diag['pivot']['split_clitic_outputs']} pivot vs "
                  f"{diag['direct']['split_clitic_outputs']} direct outputs contain OPUS-style split clitics (`il- ħalib`). "
                  f"After the same Maltese detokeniser as our first P4 (`src/common.py: clean_mt`): direct BLEU "
                  f"{diag['direct']['BLEU']} / chrF++ {diag['direct']['chrF++']}, pivot BLEU {diag['pivot']['BLEU']} / "
                  f"chrF++ {diag['pivot']['chrF++']}."] if diag else []),
               f"* Pivot step 1 ({s}->en) against the English original: BLEU {step1['BLEU']}, chrF++ {step1['chrF++']}.",
               f"* Identical direct and pivot outputs: {same}/{len(rows)}.",
               f"* Paired bootstrap (1,000 resamples, chrF++): direct beats pivot in {boot:.1f} % of resamples.",
               f"* Run: {meta['model']} @ {meta['revision'][:10]}, beam {meta['num_beams']}, seed {meta['seed']}, "
               f"{meta['hardware']}, {meta['date']}, seconds {meta['seconds']}.", ""]
        if js:
            k = js.get("judged", 0)
            md += [f"**LLM judge** ({k} judged items + {js.get('identical', 0)} identical = tie):", "",
                   "| | direct | pivot | tie | review |", "|---|---|---|---|---|",
                   "| round 1 (blind) | " + " | ".join(str(js.get("r1_" + c, 0)) for c in ("direct", "pivot", "tie", "review")) + " |",
                   "| final (consistent and no reference conflict) | " + " | ".join(
                       str(js.get("final_" + c, 0)) for c in ("direct", "pivot", "tie", "review")) + " |", "",
                   f"* Position consistency (round 1 = round 2 after the swap): {js.get('position_consistent', 0)}/{k}.",
                   f"* Reference conflicts (round 3 differs from round 1), flagged for bilingual review: "
                   f"{js.get('ref_conflict', 0)}/{k}.", ""]
        if cal:
            md += [f"**Calibration** ({cal['items']} held-out items): " + (
                f"Cohen's kappa {cal['kappa']}, agreement {cal['agreement_%']} %." if "kappa" in cal else cal["status"] +
                f" - fill `pivot/calibration/{d}_review.tsv` (column `choice`: X, Y or tie)."), ""]
    json.dump(summary, open("pivot/results/summary.json", "w"), indent=1, ensure_ascii=False)
    open("pivot/results/report.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
