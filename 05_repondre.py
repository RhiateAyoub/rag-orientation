import sys
from rag_core import ouvrir_base, creer_chaine, repondre

question = " ".join(sys.argv[1:])
resultat = repondre(ouvrir_base(), creer_chaine(), question)
print(resultat["reponse"])
print("\nSources :", [s["id"] for s in resultat["sources"]] or "aucune", "| distances :", resultat["distances"])
