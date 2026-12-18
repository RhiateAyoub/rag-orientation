from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")

# E5 attend les préfixes "passage: " (documents) et "query: " (questions)
formations = [
    "passage: Power BI : créer des tableaux de bord et analyser des données.",
    "passage: Développement web : HTML, CSS, JavaScript et React.",
    "passage: Anglais professionnel : préparation à la certification TOEIC.",
]
question = "query: Quelle est la recette du couscous ?"

doc_vecs = model.encode(formations, normalize_embeddings=True)
q_vec = model.encode(question, normalize_embeddings=True)

print("Dimension :", q_vec.shape)
for texte, score in zip(formations, doc_vecs @ q_vec):  # cosinus (vecteurs normalisés)
    print(f"{score:.3f}  {texte}")