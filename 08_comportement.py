import json
import os
import sys
import time

from rag_core import DATA, SEUIL, creer_chaine, ouvrir_base, repondre

jeu = sys.argv[1] if len(sys.argv) > 1 else "dev"
cas = [c for c in json.loads((DATA / "comportement.json").read_text(encoding="utf-8")) if c["jeu"] == jeu]
base, chaine = ouvrir_base(), creer_chaine()
print(f"jeu = {jeu} | prompt = {os.getenv('PROMPT_VERSION', 'v3')} | seuil = {SEUIL}\n")


def classer(r):
    if r["sources"]:
        return "recommander"
    return "clarifier" if "?" in r["reponse"] else "refuser"


resultats = []
for c in cas:
    r = repondre(base, chaine, c["question"])
    obtenu = classer(r)
    ok = obtenu == c["attendu"]
    resultats.append((c["attendu"], ok))
    print(f"{c['id']} {'OK' if ok else 'KO'}  attendu {c['attendu']:<11} obtenu {obtenu:<11} | {c['question']}")
    if not ok:
        print("     ->", r["reponse"].replace("\n", " ")[:220])
    if min(r["distances"]) <= SEUIL:  # un appel LLM a eu lieu
        time.sleep(12)  # 8 000 tokens par minute sur le quota gratuit

print(f"\nTotal : {sum(ok for _, ok in resultats)}/{len(resultats)}")
for classe in ("recommander", "clarifier", "refuser"):
    sous = [ok for a, ok in resultats if a == classe]
    print(f"  {classe:<12}: {sum(sous)}/{len(sous)}")