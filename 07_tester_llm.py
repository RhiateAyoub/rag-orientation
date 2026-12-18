import json
import sys
import time

from rag_core import DATA, SEUIL, creer_chaine, ouvrir_base, repondre

questions = {}
for nom in ("questions.json", "questions_ayoub.json"):
    for q in json.loads((DATA / nom).read_text(encoding="utf-8")):
        questions[q["id"]] = q

base, chaine = ouvrir_base(), creer_chaine()
print(f"seuil = {SEUIL}")
for id_ in sys.argv[1:]:
    q = questions.get(id_, {"type": "libre", "question": id_})
    r = repondre(base, chaine, q["question"])
    print(f"\n=== {id_} ({q['type']}) : {q['question']}")
    print(r["reponse"])
    print("Sources :", [s["id"] for s in r["sources"]] or "aucune", "| distances :", r["distances"])
    time.sleep(7)  # limite Groq : 10 requêtes par minute