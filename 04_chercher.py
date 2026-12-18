import sys
from rag_core import ouvrir_base

question = " ".join(sys.argv[1:])
base = ouvrir_base()
for doc, distance in base.similarity_search_with_score(question, k=3):
    print(f"{distance:.3f}  {doc.metadata['id']}  {doc.metadata['titre']}")