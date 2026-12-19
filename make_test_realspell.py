"""Real-spelling test (data/v5/test_realspell.jsonl) from AI4Bharat Aksharantar (CC-BY), test split, source AK-NEI
(manually transliterated Indian named entities), Hindi/Tamil/Telugu/Bengali/Gujarati. Only entries whose romanization is a
known Indian first name (swami93/indian-names-1.5M, MIT; it holds no place names such as Patna or Nagpur) are used, and none whose romanization
appears anywhere in our training data. Pairs:
  SAME / SCRIPT_VARIANT        native-script name vs its real human romanization
  DIFFERENT / GIVEN_NAME_MISMATCH  native-script name vs the romanization of a DIFFERENT real name one letter away
                                   (edits that only add or drop a schwa 'a' or an 'h' inside the name are spelling variants, so excluded)
Both spellings come from real annotators, not from us. Built after v5 was trained."""
import json, random, csv, pathlib, hashlib
from collections import Counter
from make_data_v4 import row, toks_of, load
from evaluate import lev
R = pathlib.Path(__file__).parent; SRC = R / "data/v5/aksharantar_src"
names = {l.split(":", 1)[1].strip().lower() for l in open("/tmp/aks/n15.txt") if ":" in l}
NOT_PERSON = set("""ajmer amer artemis asahi aster banda betul bhopal bhuj bodh chandragiri cotton daman delta dhaka gati guna himachal
 kashmir kolkata kota life madurai mandi mathura matheran morena nabha panna patan path pradesh pudukkottai rohtak safari
 shalimar solara surat tirupati titan uttar vidisha karli alwar ambala haridwar nagpur shimla badami dharmapuri konark madina axis idea gail hercules cera nobel satin visaka bannari navkar bharat amaravati arena euro everest tyre vindhya islam harbour liberty""".split())  # places and common words, removed by hand
names = {n for n in names if len(n) >= 4 and n not in NOT_PERSON}
train = load(R / "data/v5/train_v5.jsonl"); T = toks_of(train)
def variant_edit(a, b):
    """True when a and b differ only by a spelling-variant edit: a schwa 'a' or an aspiration 'h' added or dropped inside the
    name (Sekhar/Shekhar, Ahmad/Ahamad, Keshri/Keshari). Those are the same name, so they are never used as DIFFERENT."""
    if len(a) > len(b): a, b = b, a
    if len(b) - len(a) != 1: return False
    for i in range(len(b)):
        if b[:i] + b[i + 1:] == a: return b[i] in "ah" and 0 < i < len(b) - 1
    return False
rng = random.Random(7); out = []
for lang in ["hin", "tam", "tel", "ben", "guj"]:
    rows = [json.loads(x) for x in open(SRC / f"{lang}_test.json")]
    ent = {}
    for r in rows:
        e = r["english word"].strip().lower(); n = r["native word"].strip()
        if r["source"] == "AK-NEI" and e.isalpha() and e in names and e not in T and n not in T: ent.setdefault(e, n)
    keys = sorted(ent); rng.shuffle(keys)
    same = keys[:30]
    for e in same: out.append({**row("real", 0, ent[e].strip(), e.title(), "SCRIPT_VARIANT"), "lang": lang, "src_id": e})
    diff = 0
    for e in keys:
        if diff >= 30: break
        near = [f for f in keys if f != e and len(e) >= 4 and lev(e, f) >= 1 - 1.0 / max(len(e), len(f)) and not variant_edit(e, f)]
        if near: f = rng.choice(near); out.append({**row("real", 0, ent[e], f.title(), "GIVEN_NAME_MISMATCH"), "lang": lang, "src_id": f"{e}|{f}"}); diff += 1
rng.shuffle(out)
for i, x in enumerate(out):
    x["id"] = f"real-{i:05d}"
    if rng.random() < .5: x["name_a"], x["name_b"] = x["name_b"], x["name_a"]
    x["prompt"] = x["prompt"].rsplit("\n\nName A:", 1)[0] + f"\n\nName A: {x['name_a']}\nName B: {x['name_b']}"
p = R / "data/v5/test_realspell.jsonl"; p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
meta = dict(rows=len(out), by_lang=dict(Counter(x["lang"] for x in out)), by_decision=dict(Counter(x["decision"] for x in out)),
            token_overlap_with_train_v5=len(toks_of(out) & T), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            source="ai4bharat/Aksharantar test split, source AK-NEI (CC-BY 4.0); first-name filter swami93/indian-names-1.5M")
(R / "data/v5/test_realspell_meta.json").write_text(json.dumps(meta, indent=1)); print(meta)
