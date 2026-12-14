"""LLM judge, three rounds, every call a fresh session (claude -p, no history, no tools, own system prompt).
Round 1: source + A + B, system names hidden, no reference.      -> A | B | tie | review
Round 2: same item, A and B swapped (fresh session).               -> same choice = no position bias
Round 3: round-1 order plus the human reference.                    -> conflict with round 1 = flag for review
The A/B mapping is drawn per item (seed 42) and written to judge/<dir>.key.json, which the judge never sees;
judgments in judge/<dir>.jsonl hold only letters. Resumable: finished (item, round) pairs are skipped.
usage: python pivot/judge.py --dir mt-tr [--n 200] [--workers 8]"""
import argparse, json, os, random, re, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import read_tsv

JUDGE = "claude-sonnet-5-5"
LANG = {"mt": "Maltese", "tr": "Turkish"}
SYSTEM = ("You are a careful bilingual translation judge. You compare two candidate translations of one sentence "
          "and decide which one a native reader of the target language would rather receive. Judge meaning first "
          "(additions, omissions, wrong facts, names, numbers, negation), then grammar and fluency. Answer only with "
          "the JSON object you are asked for.")
ASK = ('Answer with one JSON object: {{"choice": "A" | "B" | "tie" | "review", "reason": "<one short sentence>"}}. '
       '"tie" = equally good or equally bad. "review" = you are not confident (e.g. you cannot tell which meaning '
       'is right); a bilingual human will check it.')


def prompt(src_lang, tgt_lang, src, a, b, ref=None):
    p = f"Source ({src_lang}):\n{src}\n\n"
    if ref is not None:
        p += f"Human reference translation ({tgt_lang}):\n{ref}\n\n"
    return p + f"Translation A ({tgt_lang}):\n{a}\n\nTranslation B ({tgt_lang}):\n{b}\n\n" + ASK


def call(text):
    for _ in range(3):
        r = subprocess.run(["claude", "-p", "--model", JUDGE, "--output-format", "json", "--no-session-persistence",
                            "--tools", "", "--setting-sources", "", "--system-prompt", SYSTEM],
                           input=text, capture_output=True, text=True, cwd="/tmp", timeout=180)
        try:
            out = json.loads(r.stdout)["result"]
            j = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
            if j.get("choice") in ("A", "B", "tie", "review"):
                return j
        except Exception:
            pass
    return {"choice": "review", "reason": "judge output unparseable"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    s, t = a.dir.split("-")
    rows = read_tsv(f"pivot/results/{a.dir}.tsv")[:a.n]
    key_p, out_p = f"pivot/judge/{a.dir}.key.json", f"pivot/judge/{a.dir}.jsonl"
    if os.path.exists(key_p):
        key = json.load(open(key_p))
    else:
        rng = random.Random(42)
        key = {r["id"]: rng.choice([["direct", "pivot"], ["pivot", "direct"]]) for r in rows}
        json.dump(key, open(key_p, "w"), indent=0)
    done = set()
    if os.path.exists(out_p):
        done = {(j["id"], j["round"]) for j in map(json.loads, open(out_p))}
    jobs = []
    for r in rows:
        if r["direct"] == r["pivot"]:
            continue  # identical outputs: tie by construction, nothing to judge
        A, B = (r[key[r["id"]][0]], r[key[r["id"]][1]])
        for rnd, (x, y, ref) in {1: (A, B, None), 2: (B, A, None), 3: (A, B, r["ref"])}.items():
            if (r["id"], rnd) not in done:
                jobs.append((r["id"], rnd, prompt(LANG[s], LANG[t], r["src"], x, y, ref)))
    lock = threading.Lock(); n = [0]

    def work(job):
        j = call(job[2])
        with lock, open(out_p, "a") as f:
            f.write(json.dumps({"id": job[0], "round": job[1], **j}, ensure_ascii=False) + "\n")
            n[0] += 1; print(f"\r{n[0]}/{len(jobs)}", end="", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    print(f"\n{a.dir}: {len(jobs)} judgments written, judge {JUDGE}")


if __name__ == "__main__":
    main()
