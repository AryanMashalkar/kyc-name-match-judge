"""Optional deployment guardrails, applied to the model's answer (no retraining).
  strict()        high-security mode: any Latin-script pair the model calls SAME / SPELLING_VARIANT goes to review (NEEDS_PROOF).
  xscript_guard() cross-script minimal-pair guard (v6 work): when one name is in an Indic script and the other in Latin and the
                  model says SAME, compare how each given name ENDS (i-sound, e, a/inherent vowel, u, o, consonant). A conflict such
                  as कुमार (consonant) vs Kumari (i), or राणा (a) vs Rane (e), is the gender-suffix / final-vowel trap, so the pair
                  goes to review instead of being accepted. Consonant and a-endings are treated as compatible (राम = Ram/Rama).
  symmetric()     symmetry guard: if judge(A, B) and judge(B, A) disagree, answer NEEDS_PROOF.
python strict_mode.py   scores saved predictions with and without each guard."""
import re
from evaluate import load, D, parse, metrics, norm

def strict(g, p):
    if p[0] != "SAME" or p[1] != "SPELLING_VARIANT": return p
    if re.search(r"[^\x00-\x7f]", norm(g["name_a"]) + norm(g["name_b"])): return p
    return ("NEEDS_PROOF", "SPELLING_VARIANT")

TITLES = {"mr", "mrs", "ms", "shri", "smt", "sri", "kumari", "dr", "km", "late", "s/o", "d/o", "w/o", "c/o"}
I_SIGNS = "िीিীિીిీிீ"; E_SIGNS = "ेैেৈેૈెేైெேை"; U_SIGNS = "ुूুূુૂుూுூ"; O_SIGNS = "ोौোৌોૌొోౌொோௌ"
A_SIGNS = "ाাાాா"; HALANT = "्্્్్"[0:0] + "\u094d\u09cd\u0acd\u0c4d\u0bcd"
def end_class(tok):
    t = tok.strip(".,")
    if not t: return None
    c = t[-1]
    if c.isascii():
        t = t.lower()
        if t.endswith(("i", "ee", "y")): return "I"
        if t.endswith(("u", "oo")): return "U"
        if t.endswith("e"): return "E"
        if t.endswith("o"): return "O"
        return "A"   # a, aa, or consonant (inherent vowel): compatible with each other
    if c in I_SIGNS or c in "ইঈइईઇઈఇఈஇஈ": return "I"
    if c in E_SIGNS or c in "এऐएએఎఏஎஏ": return "E"
    if c in U_SIGNS: return "U"
    if c in O_SIGNS: return "O"
    return "A"       # aa sign, inherent vowel, or halant/pulli consonant
NATIVE_TITLES = {"श्री", "श्रीमती", "सुश्री", "डॉ", "स्व", "श्रीमान", "শ্রী", "শ্রীমতী", "શ્રી", "શ્રીમતી", "శ్రీ", "శ్రీమతి", "ஸ்ரீ", "திருமதி", "திரு"}
def toks(s): return [t for t in (x.strip(".,") for x in re.split(r"[\s,]+", norm(s))) if t and t not in TITLES and t not in NATIVE_TITLES]
def roman(tok):
    from indic_transliteration import sanscript as S
    o = ord(tok[0])
    sc = S.DEVANAGARI if o < 0x980 else S.BENGALI if o < 0xA00 else S.GUJARATI if 0xA80 <= o < 0xB00 else S.TAMIL if 0xB80 <= o < 0xC00 else S.TELUGU if 0xC00 <= o < 0xC80 else None
    return re.sub(r"[^a-z]", "", S.transliterate(tok, sc, S.HK).lower()) if sc else tok
def sim(a, b):
    from evaluate import lev
    return lev(a, b)
def xscript_guard(g, p):
    if p[0] != "SAME": return p
    a, b = toks(g["name_a"]), toks(g["name_b"])
    lat = [t for t in a + b if t.isascii()]; nat = [t for t in a + b if not t.isascii()]
    if not lat or not nat or (all(t.isascii() for t in a) == all(t.isascii() for t in b)): return p
    for x in lat:                                # align each Latin token to its closest native token
        y = max(nat, key=lambda t: sim(x, roman(t)))
        if sim(x, roman(y)) >= 0.5 and end_class(x) != end_class(y): return ("NEEDS_PROOF", p[1])
    return p

def symmetric(p_ab, p_ba): return p_ab if p_ab[0] == p_ba[0] else ("NEEDS_PROOF", p_ab[1])

SETS = [("test_v1", "test.jsonl", "release_v5/preds_v5_test_v1.jsonl"), ("test_v2", "test_v2.jsonl", "release_v5/preds_v5_test_v2.jsonl"),
        ("cross_script", "v3/test_xscript.jsonl", "release_v5/preds_v5_cross_script.jsonl"),
        ("ood_india", "v4/test_ood_india.jsonl", "release_v5/preds_v5_ood_india.jsonl"),
        ("docformat", "v5/test_docformat.jsonl", "release_v5/preds_v5_docformat.jsonl"),
        ("realspell230", "v5/test_realspell.jsonl", "release_v5/preds_v5_realspell.jsonl"),
        ("akblind200", "v6/test_akblind.jsonl", "release_v5/preds_v5_akblind.jsonl")]
if __name__ == "__main__":
    import sys, json, os
    tag = sys.argv[1] if len(sys.argv) > 1 else "v5"; res = {}
    for name, test, pf in SETS:
        pf = pf.replace("v5", tag)
        if not os.path.exists(pf): continue
        gold = load(D / test); out = {r["id"]: r["output"] for r in load(pf)}
        p = [parse(out[g["id"]]) for g in gold]
        rows = {"default": p, "xscript_guard": [xscript_guard(g, x) for g, x in zip(gold, p)],
                "strict+xscript": [xscript_guard(g, strict(g, x)) for g, x in zip(gold, p)]}
        res[name] = {k: metrics(gold, v) for k, v in rows.items()}
        print(f"{name:13} " + " | ".join(f"{k} F1 {m['macro_f1']} FA {m['false_accept_rate']}" for k, m in res[name].items()))
    json.dump(res, open(f"release_v6/strict_mode_{tag}.json", "w"), indent=1)
