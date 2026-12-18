import json
import re
import unicodedata
from statistics import median

from rank_bm25 import BM25Okapi

from rag_core import DATA, SEUIL, charger_fiches, ouvrir_base

FICHIERS_QUESTIONS = ["questions.json", "questions_ayoub.json"]
STOP = set("""les des une pour dans que qui est mon mes ses aux avec sur par pas plus mais vous nous
ils elle son sont ces cet cette aussi comme tout tous leur leurs ton votre notre ete etre avoir fait
faire je tu il on de du la le un et en au ne se ce ou""".split())

sortie = []


def p(texte=""):
    print(texte)
    sortie.append(texte)


def tokens(texte):
    texte = unicodedata.normalize("NFD", texte.lower())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")  # enlève les accents
    return [m for m in re.findall(r"[a-z0-9]+", texte) if len(m) > 2 and m not in STOP]


def rang(classement, attendu):
    for i, id_ in enumerate(classement, 1):
        if id_ in attendu:
            return i
    return None


def resume(lignes, cle):
    n = len(lignes)
    tops = [sum(1 for l in lignes if l[cle] and l[cle] <= k) for k in (1, 3, 5)]
    mrr = sum(1 / l[cle] if l[cle] else 0 for l in lignes) / n
    return (f"top1 {tops[0]:>2}/{n} | top3 {tops[1]:>2}/{n} ({100 * tops[1] / n:.0f}%) | "
            f"top5 {tops[2]:>2}/{n} | MRR {mrr:.2f}")


# --- chargement ---
questions = []
for nom in FICHIERS_QUESTIONS:
    questions += json.loads((DATA / nom).read_text(encoding="utf-8"))
fiches = charger_fiches()
ids = [d.metadata["id"] for d in fiches]
bm25 = BM25Okapi([tokens(d.page_content) for d in fiches])
base = ouvrir_base()

# --- classements ---
lignes = []
for q in questions:
    res = base.similarity_search_with_score(q["question"], k=len(ids))  # classement complet
    class_vec = [d.metadata["id"] for d, _ in res]
    scores = bm25.get_scores(tokens(q["question"]))
    class_bm = [] if max(scores) <= 0 else [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])]
    lignes.append({**q, "top3": class_vec[:3], "dmin": res[0][1],
                   "rang_vec": rang(class_vec, q["attendu"]), "rang_bm": rang(class_bm, q["attendu"])})

vraies = [l for l in lignes if l["attendu"]]
hors = [l for l in lignes if not l["attendu"]]

# --- 1. détail ---
p(f"=== {len(vraies)} questions avec fiche attendue, {len(hors)} hors catalogue ===")
p("(rang = position de la première bonne fiche ; '-' = absente du classement)")
for l in vraies:
    v = l["rang_vec"] or "-"
    b = l["rang_bm"] or "-"
    drapeau = "" if l["rang_vec"] and l["rang_vec"] <= 3 else "  <-- RATE (top 3)"
    p(f"{l['id']} {l['type']:<7} attendu {','.join(l['attendu']):<8} vecteurs: rang {v!s:<2} | bm25: rang {b!s:<2}{drapeau}")

# --- 2. résumé ---
p("\n=== Résumé (recherche seule, sans LLM) ===")
for titre, sous in [("Toutes", vraies)] + [(t, [l for l in vraies if l["type"] == t]) for t in ("normal", "piege", "vague")]:
    if sous:
        p(f"[{titre}]")
        p(f"  embeddings : {resume(sous, 'rang_vec')}")
        p(f"  bm25       : {resume(sous, 'rang_bm')}")

# --- 3. seuil ---
d_vraies = sorted(l["dmin"] for l in vraies)
d_hors = sorted(l["dmin"] for l in hors)
p("\n=== Distance de la meilleure fiche (plus petit = plus proche) ===")
p(f"Vraies questions : min {d_vraies[0]:.3f} | médiane {median(d_vraies):.3f} | max {d_vraies[-1]:.3f}")
p(f"Hors catalogue   : min {d_hors[0]:.3f} | médiane {median(d_hors):.3f} | max {d_hors[-1]:.3f}")
for l in sorted(hors, key=lambda l: l["dmin"]):
    p(f"  {l['id']} hors catalogue : {l['dmin']:.3f}  (fiche la plus proche : {l['top3'][0]})")

p("\n=== Effet du seuil (refus si la meilleure distance > seuil) ===")
p("seuil | hors catalogue refusées (voulu) | vraies questions refusées à tort (à éviter)")
bas, haut = int(d_hors[0] * 100) - 2, int(d_vraies[-1] * 100) + 3
for s in range(bas, haut + 1):
    seuil = s / 100
    refus_hors = sum(d > seuil for d in d_hors)
    refus_tort = sum(d > seuil for d in d_vraies)
    p(f"{seuil:.2f} | {refus_hors}/{len(d_hors)} | {refus_tort}/{len(d_vraies)}")

p(f"\nVraies questions refusées avec le seuil actuel ({SEUIL}) :")
for l in vraies:
    if l["dmin"] > SEUIL:
        p(f"  {l['id']} {l['dmin']:.3f}  {l['question'][:70]}")

(DATA.parent / "resultats_eval.txt").write_text("\n".join(sortie), encoding="utf-8")
p("\n(résultats enregistrés dans resultats_eval.txt)")