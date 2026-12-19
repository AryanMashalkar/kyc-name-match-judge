VSUB = [set(p) for p in ["vw","bv","bw","iy","ck","kq","sz","jz","ou","ei","dt","gk","bp","ae","ao"]]
def kind(a, b):
    """classify a 1-edit pair of lowercase romanizations: 'variant' (same name) or a DIFFERENT category, else None"""
    a, b = a.lower(), b.lower()
    if a == b: return None
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        if len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]]: return "variant"
        if len(d) != 1: return None
        i = d[0]; x, y = a[i], b[i]
        if i == len(a) - 1 and x in "aeiou" and y in "aeiou":
            return "variant" if {x, y} in ({"a", "o"}, {"o", "u"}, {"i", "e"}) else "final_vowel"
        if {x, y} in VSUB: return "variant"
        if x in "aeiou" or y in "aeiou": return "vowel_change"
        return "consonant"
    s, l = (a, b) if len(a) < len(b) else (b, a)
    if len(l) - len(s) != 1: return None
    for i in range(len(l)):
        if l[:i] + l[i + 1:] == s:
            c = l[i]
            if c in "ah": return "variant"                       # schwa / aspiration anywhere
            if c == "s" and "h" in l[max(0, i - 1):i + 2]: return "variant"   # ksh/kh, sh/h
            if c == "y" and i > 0 and l[i - 1] == "i": return "variant"     # Priya/Pria
            if i > 0 and l[i - 1] == c: return "variant"          # doubled letter
            if i < len(l) - 1 and l[i + 1] == c: return "variant"
            if i == len(l) - 1 and c == "e": return "variant"           # silent final e (Silvi/Silvie)
            if i == len(l) - 1 and c == "i": return "gender_suffix"   # kumar/kumari, maheshwar/maheshwari
            if c in "aeiou": return "vowel_change"
            return "consonant"
    return None
