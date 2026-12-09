"""Build the Maltese->English data: EMEA (cleaned, split by medicine) + NTREX-128 (news).
Every dropped row is counted with its reason -> results/data_stats.md.
usage: python src/prepare_data.py [--raw raw/]   (downloads ~46 MB from OPUS on first run)"""
import argparse, collections, gzip, io, json, os, random, re, sys, urllib.request, zipfile

sys.path.insert(0, os.path.dirname(__file__))
from common import EMEA_MOSES, EMEA_XML, NTREX, clean_en, clean_mt, write_tsv

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="raw")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--dev-size", type=int, default=1000)
ap.add_argument("--test-size", type=int, default=2000)
a = ap.parse_args()
os.makedirs(a.raw, exist_ok=True); os.makedirs("data", exist_ok=True); os.makedirs("results", exist_ok=True)


def fetch(url, name):
    p = os.path.join(a.raw, name)
    if not os.path.exists(p):
        print("download", url); urllib.request.urlretrieve(url, p)
    return p


# ---- 1. raw EMEA lines + the medicine each line comes from (OPUS document alignment, same order as moses) ----
z = zipfile.ZipFile(fetch(EMEA_MOSES, "emea.zip"))
en = io.TextIOWrapper(z.open("EMEA.en-mt.en"), encoding="utf-8").read().split("\n")
mt = io.TextIOWrapper(z.open("EMEA.en-mt.mt"), encoding="utf-8").read().split("\n")
prod, cur = [], None
for line in gzip.open(fetch(EMEA_XML, "en-mt.xml.gz"), "rt", encoding="utf-8"):
    m = re.search(r'fromDoc="en/([^"]+)"', line)
    if m:
        cur = "/".join(m.group(1).split("/")[:-1])  # .../EPAR/abilify/089304en1.xml.gz -> .../EPAR/abilify
    m = re.search(r'xtargets="([^"]*);([^"]*)"', line)
    if m and m.group(1).strip() and m.group(2).strip():
        prod.append(cur)
n = len(prod)
assert en[n:] in ([], [""]) and mt[n:] in ([], [""]), "moses and xml alignment disagree"
en, mt = en[:n], mt[:n]

# ---- 2. clean + filter (reasons counted) ----
MT_CHARS = re.compile(r"[ċġħżĊĠĦŻ]|\b(il|l|ta'|li|u|għal|tal|fil|huwa|jew)\b", re.I)
drop = collections.Counter()


def digits(s):
    return sorted(re.findall(r"\d+", s))


def reason(e, m):
    we, wm = e.split(), m.split()
    if not we or not wm: return "empty side"
    if e.lower() == m.lower(): return "identical source and target (untranslated)"
    if len(we) < 3: return "fewer than 3 English words (headers, numbers)"
    if len(we) > 150 or len(wm) > 150: return "longer than 150 words"
    r = len(m) / max(1, len(e))
    if r < 0.6 or r > 2.2: return "character length ratio outside 0.6-2.2 (misaligned)"
    if digits(e) != digits(m): return "numbers differ between sides (misaligned / page numbers)"
    if re.search(r"[ħġżċ]", e, re.I): return "Maltese letters on the English side"
    if len(wm) >= 6 and not MT_CHARS.search(m): return "no Maltese evidence on the Maltese side (untranslated)"
    return None


rows = []
for e, m, p in zip(en, mt, prod):
    e, m = clean_en(e), clean_mt(m)
    r = reason(e, m)
    if r: drop[r] += 1
    else: rows.append({"mt": m, "en": e, "group": p})
print(f"raw {n}, kept {len(rows)}")

# ---- 3. split by medicine (a whole product folder goes to one split), then dedup + leak removal ----
groups = sorted({r["group"] for r in rows})
random.Random(a.seed).shuffle(groups)
k = len(groups) // 20  # 5 % of medicines to dev, 10 % to test
dev_g, test_g = set(groups[:k]), set(groups[k:3 * k])


def key(s):  # near-duplicate key: case, digits and punctuation do not matter
    return re.sub(r"[\W\d_]+", " ", s.lower()).strip()


split = {"train": [], "dev": [], "test": []}
for r in rows:
    split["dev" if r["group"] in dev_g else "test" if r["group"] in test_g else "train"].append(r)
stats = {}
for s in split:  # exact duplicates inside a split (EMEA repeats leaflet boilerplate thousands of times)
    seen, out = set(), []
    for r in split[s]:
        if (r["mt"], r["en"]) not in seen:
            seen.add((r["mt"], r["en"])); out.append(r)
    stats[s] = {"rows_before_dedup": len(split[s]), "unique": len(out), "medicines": len({r["group"] for r in out})}
    split[s] = out
train_keys = {key(r["mt"]) for r in split["train"]} | {key(r["en"]) for r in split["train"]}
for s in ("dev", "test"):  # slide 13: a near-copy of a training sentence must not be in test
    out = [r for r in split[s] if key(r["mt"]) not in train_keys and key(r["en"]) not in train_keys]
    stats[s]["leaked_into_train_removed"] = len(split[s]) - len(out)
    split[s] = out
    size = a.dev_size if s == "dev" else a.test_size
    stats[s]["unseen"] = len(out)
    if s == "test":  # full unseen pool: source of the negation minimal pairs
        unseen_test = [dict(r, id=f"emea-testpool-{i:06d}") for i, r in enumerate(out)]
    split[s] = random.Random(a.seed).sample(out, min(size, len(out)))
random.Random(a.seed).shuffle(split["train"])
os.makedirs("data/emea", exist_ok=True)
for s, rs in split.items():
    for i, r in enumerate(rs):
        r["id"] = f"emea-{s}-{i:06d}"
    write_tsv(f"data/emea/{s}.tsv", rs, ["id", "group", "mt", "en"])
write_tsv("data/emea/test_pool.tsv", unseen_test, ["id", "group", "mt", "en"])

# ---- 4. NTREX-128 (general news; English original, Maltese is a human translation) ----
nm = open(fetch(NTREX.format("ref.mlt"), "ntrex.mlt"), encoding="utf-8-sig").read().strip().split("\n")
ne = open(fetch(NTREX.format("src.eng"), "ntrex.eng"), encoding="utf-8-sig").read().strip().split("\n")
assert len(nm) == len(ne) == 1997, (len(nm), len(ne))
os.makedirs("data/ntrex", exist_ok=True)
write_tsv("data/ntrex/test.tsv", [{"id": f"ntrex-{i:04d}", "group": "news", "mt": m.strip(), "en": e.strip()}
                                  for i, (m, e) in enumerate(zip(nm, ne))], ["id", "group", "mt", "en"])

# ---- 5. report ----
uniq_raw = len(set(zip(en, mt)))
md = [f"# Data statistics (seed {a.seed})", "",
      f"OPUS EMEA v3 en-mt: **{n:,}** aligned lines, of which **{uniq_raw:,}** distinct pairs "
      f"({100 * (1 - uniq_raw / n):.1f} % exact repeats), {len(set(prod))} medicine folders.", "",
      "## Rows removed by the filters", "", "| reason | rows |", "|---|---|"]
md += [f"| {r} | {c:,} |" for r, c in drop.most_common()] + [f"| **kept** | **{len(rows):,}** |", ""]
md += ["## Splits (whole medicines per split, then exact dedup, then near-duplicate leak check)", "",
       "| split | medicines | rows | unique pairs | removed: near-copy of a train sentence | unseen | used |",
       "|---|---|---|---|---|---|---|"]
for s in ("train", "dev", "test"):
    st = stats[s]
    md.append(f"| {s} | {st['medicines']} | {st['rows_before_dedup']:,} | {st['unique']:,} | "
              f"{st.get('leaked_into_train_removed', '-')} | {st.get('unseen', '-')} | {len(split[s]):,} |")
md += ["", f"NTREX-128 newstest2019 mlt->eng: {len(nm)} sentences (news; English is the original side).", ""]
open("results/data_stats.md", "w").write("\n".join(md))
json.dump({"raw": n, "distinct": uniq_raw, "medicines": len(set(prod)), "kept": len(rows), "dropped": dict(drop),
           "splits": {s: dict(stats[s], used=len(split[s])) for s in split}, "ntrex": len(nm)},
          open("results/data_stats.json", "w"), indent=1)
print("\n".join(md))
