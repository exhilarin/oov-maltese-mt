"""Shared text cleaning, negation cues and file helpers. Every system is scored through these functions."""
import re
import unicodedata

EMEA_MOSES = "https://object.pouta.csc.fi/OPUS-EMEA/v3/moses/en-mt.txt.zip"
EMEA_XML = "https://object.pouta.csc.fi/OPUS-EMEA/v3/xml/en-mt.xml.gz"
NTREX = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/newstest2019-{}.txt"


def _common(t: str) -> str:
    t = unicodedata.normalize("NFC", t).replace("’", "'").replace("‘", "'").replace(" ", " ")
    t = re.sub(r"(\d)\. (\d)", r"\1.\2", t)          # "0. 674" -> "0.674" (OPUS tokenizer artefact)
    t = re.sub(r"(\S)/ (?=\S)", r"\1/", t)            # "EMEA/ H/ C" -> "EMEA/H/C", "50 mg/ 850 mg"
    t = re.sub(r"\( (?=\S)|(?<=\S) \)", lambda m: m.group(0).strip(), t)
    return re.sub(r"\s+", " ", t).strip()


def clean_mt(t: str) -> str:
    """Undo OPUS tokenisation in Maltese: 'l- kliewi' -> 'l-kliewi', 'b 'Volibris' -> 'b'Volibris', 'ta ’ l-' -> 'ta' l-'."""
    t = _common(t)
    t = re.sub(r"\b(\w+)-\s+(?=\w)", r"\1-", t)       # article / clitic hyphen: il- , it- , tal- , għall-
    t = re.sub(r"\b((?:i|ta|fi|mi|bi|li|lil|ma|sa|għa|bħa|ġo)?(?:ll|l|t|d|s|r|n|ż|ċ|x|z)) - (?=\w)", r"\1-", t)  # "tal - qalb"
    t = re.sub(r"\b([bfmBFM])\s*'\s*", r"\1'", t)     # elided b', f', m' attach to the next word
    t = re.sub(r"(\w)\s*'(?=\s|$)", r"\1'", t)        # word-final apostrophe: ta ' -> ta'
    t = re.sub(r"(\w)\s+'\s*(?=\w)", r"\1' ", t)      # ta '4 mg -> ta' 4 mg
    return re.sub(r"\s+", " ", t).strip()


def clean_en(t: str) -> str:
    return _common(t)


# ---- negation (the lecture's "uğramıyor" problem) ----
EN_NEG = re.compile(r"\b(not|no|never|none|nobody|nothing|neither|nor|cannot|without)\b|n't\b", re.I)
MT_NEG = re.compile(r"\b(m'\w+x|ma \w+x|mhux|mhix|mhumiex|qatt|ebda|lanqas|ħadd|xejn|mingħajr)\b", re.I)


def en_neg(t: str) -> int:
    return len(EN_NEG.findall(t))


def mt_neg(t: str) -> int:
    return len(MT_NEG.findall(t))


def read_tsv(path):  # plain TSV, no quoting: text never contains tabs or newlines (write_tsv strips them)
    with open(path, encoding="utf-8") as f:
        head, *lines = f.read().rstrip("\n").split("\n")
    keys = head.split("\t")
    return [dict(zip(keys, l.split("\t"))) for l in lines]


def write_tsv(path, rows, fields):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(fields) + "\n")
        for r in rows:
            f.write("\t".join(re.sub(r"[\t\r\n]", " ", str(r[k])) for k in fields) + "\n")


if __name__ == "__main__":
    assert clean_mt("F' pazjenti b' indeboliment renali, il- ħtieġa ta ’ l- insulina") == \
        "F'pazjenti b'indeboliment renali, il-ħtieġa ta' l-insulina"
    assert clean_mt("trattament b 'Volibris għandu jinbeda") == "trattament b'Volibris għandu jinbeda"
    assert clean_mt("kull pillola ta '4 mg fiha 0. 674 mg") == "kull pillola ta' 4 mg fiha 0.674 mg"
    assert clean_mt("Dan jista ' jwassal") == "Dan jista' jwassal"
    assert clean_mt("attakk tal - qalb, għat - trattament, 10 - 20 mg") == "attakk tal-qalb, għat-trattament, 10 - 20 mg"
    assert clean_en("EMEA/ H/ C/ 471 and 50 mg/ 850 mg ( film )") == "EMEA/H/C/471 and 50 mg/850 mg (film)"
    assert en_neg("You must not take it and don't drive.") == 2 and en_neg("Take it.") == 0
    assert mt_neg("m'għandekx tieħu Volibris") == 1 and mt_neg("ma tistax issuq u qatt") == 2
    print("ok")
