from rag_core import charger_fiches, ouvrir_base

docs = charger_fiches()
base = ouvrir_base()
base.reset_collection()  # repartir de zéro à chaque indexation
base.add_documents(docs, ids=[d.metadata["id"] for d in docs])
print(base._collection.count(), "fiches indexées")