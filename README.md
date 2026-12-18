# Assistant RAG d'orientation vers un catalogue de formations

Projet d'apprentissage (décembre 2026) : un assistant conversationnel en français qui analyse le besoin d'un prospect et l'oriente vers les formations pertinentes d'un catalogue, en s'appuyant uniquement sur les fiches du catalogue (architecture RAG).

> **Le catalogue est fictif** (24 fiches). Le projet vise à apprendre et à mesurer : embeddings, base vectorielle, LangChain, évaluation de la recherche et du comportement du LLM.

## Architecture

```mermaid
flowchart TD
    subgraph IDX["Indexation (03_index.py, une seule fois)"]
        J["data/formations.json"] --> D["24 Documents<br/>1 fiche = 1 chunk"]
        D --> EP["E5 multilingual-small<br/>préfixe passage:"]
    end
    EP --> C[("Chroma<br/>distance cosinus")]

    subgraph REQ["À chaque question"]
        U["Utilisateur"] --> S["Streamlit (app.py)"]
        S -->|"POST /chat"| A["FastAPI (api.py)"]
        A --> Q["E5 multilingual-small<br/>préfixe query:"]
    end
    Q --> C
    C -->|"top-3 + distances"| F{"meilleure distance<br/>au plus égale à 0,21 ?"}
    F -->|"non"| X["Refus direct<br/>(aucun appel LLM)"]
    F -->|"oui"| P["Prompt v3 + fiches retenues"]
    P --> L["LLM via Groq<br/>gpt-oss-20b, température 0"]
    L --> O["Réponse + sources citées<br/>(identifiants cités ∩ fiches transmises)"]
    X --> R["Réponse renvoyée par l'API<br/>et affichée dans Streamlit"]
    O --> R
```

Trois comportements sont voulus : **recommander** (1 à 3 formations, avec identifiants cités), **clarifier** (une seule question quand aucun sujet n'est nommé), **refuser** (demande hors catalogue).

## Choix techniques

| Sujet | Choix | Pourquoi |
|---|---|---|
| Découpage | 1 fiche = 1 chunk | Fiches courtes (bien sous les 512 tokens d'E5) ; un découpage plus fin séparerait des informations liées |
| Embeddings | `intfloat/multilingual-e5-small` (CPU) | Multilingue, 384 dimensions, léger ; préfixes `query:` / `passage:` obligatoires pour ce modèle |
| Base vectorielle | Chroma, distance cosinus | Locale et persistante ; score renvoyé = 1 − cosinus (plus petit = plus proche) |
| Récupération | k = 3 | Top 3 : 22/23 ; top 5 : 23/23. Compromis entre rappel, bruit pour le LLM et tokens (quota gratuit) |
| Garde-fou | Refus si la meilleure distance dépasse 0,21 | Filtre peu coûteux pour les demandes manifestement hors sujet ; le prompt gère les cas limites |
| LLM | `openai/gpt-oss-20b` via Groq (gratuit), configurable (`GROQ_MODEL`) | Quota gratuit ; changer de fournisseur ou de modèle ne demande que de la configuration |
| Prompt | v3 : trois cas ordonnés (hors catalogue, sujet nommé, aucun sujet) | Voir « Évaluation du comportement » |
| Sources | Identifiants cités par le LLM ∩ fiches transmises | Les identifiants inventés sont ignorés ; aucune source affichée après une clarification |
| API | FastAPI, modèle et base chargés une fois au démarrage | Évite de recharger E5 à chaque requête ; validation pydantic (422), erreur générique (502) |

## Évaluation

Jeu de 30 questions : 23 avec fiche(s) attendue(s) (dont 4 « pièges » proches de deux fiches et 2 questions vagues) et 7 hors catalogue. La recherche est évaluée sans LLM (`06_evaluer.py`, rapport dans `resultats_eval.txt`).

### Recherche : embeddings contre BM25 (23 questions)

| Méthode | Top 1 | Top 3 | Top 5 | MRR |
|---|---|---|---|---|
| Embeddings (E5-small + Chroma) | 17/23 | **22/23** | 23/23 | 0,85 |
| BM25 (mots-clés, sans lemmatisation) | 15/23 | 21/23 | 21/23 | 0,77 |

Sur les questions « normales », c'est une égalité (16/17 chacun). L'écart vient surtout des questions sans vocabulaire commun avec la fiche (ex. liens suspects dans les e-mails vs fiche « cybersécurité » : rang 2 contre rang 8) et des questions vagues. Avec 23 questions, un écart d'une question vaut environ 4 points : BM25 reste un concurrent sérieux sur ce petit catalogue.

La seule question ratée en top 3 : « comprendre comment utiliser ChatGPT » (bonne fiche au rang 4). Avec « IA générative » à la place de « ChatGPT », la bonne fiche passe en tête : le modèle relie mal les deux termes.

### Seuil de refus

Distance de la meilleure fiche : 0,134 à 0,196 pour les vraies questions, 0,180 à 0,235 pour les questions hors catalogue. Les plages se chevauchent : aucun seuil ne sépare tout.

| Seuil | Hors catalogue refusées | Vraies questions refusées à tort |
|---|---|---|
| 0,18 | 6/7 | 4/23 |
| 0,20 | 2/7 | 0/23 |
| **0,21 (retenu)** | 2/7 | 0/23 |

J'ai retenu 0,21 après avoir constaté que le LLM refuse correctement les 5 questions hors catalogue qui passent le filtre ; le seuil sert alors surtout à économiser des appels. La marge au-dessus du maximum des vraies questions (0,196) est faible et le seuil est calibré sur les mêmes 30 questions.

### Comportement du LLM (recommander / clarifier / refuser)

Jeux `dev` et `test` de 12 cas chacun (`data/comportement.json`, `08_comportement.py`). Le jeu `test` n'a été lancé qu'une fois par version.

| Prompt | dev | test |
|---|---|---|
| v2 | 6/12 | 10/12 |
| v3 | 12/12 (jeu utilisé pour concevoir la v3) | 12/12 |

La v2 posait des questions de clarification même quand un sujet ou un outil était nommé (« python », « Excel »). La recherche était correcte (diagnostic fait séparément) : le défaut venait du prompt. Le script mesure le type de réponse, pas sa justesse.

## Limites connues

- Catalogue fictif de 24 fiches ; jeu de 30 questions, dont 18 rédigées avec l'aide d'un assistant IA ; les jeux de comportement sont petits (12 + 12) et leurs labels sont des choix d'auteur.
- Le seuil est une distance absolue : elle varie avec la longueur et la formulation de la question (un détail précis peut l'augmenter).
- Pas de mémoire de conversation : chaque message est traité seul, d'où parfois des clarifications en boucle.
- Fidélité : le LLM reformule parfois au-delà de la fiche (reprend « ChatGPT » alors que la fiche ne le cite pas ; « optimiser » pour la fiche SQL).
- Le modèle E5-small associe mal certains termes (ChatGPT / IA générative).
- Quotas gratuits Groq observés en décembre 2026 : 10 requêtes/min, 100 requêtes/jour et 8 000 tokens/min par modèle.
- Aucune authentification ni déploiement ; usage local.

## Installation et lancement (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # puis renseigner GROQ_API_KEY
python 03_index.py          # indexe les 24 fiches dans chroma_db/
uvicorn api:app --port 8000 # terminal 1 (API ; documentation sur http://127.0.0.1:8000/docs)
streamlit run app.py        # terminal 2 (interface)
```

Évaluations :

```powershell
python 06_evaluer.py                    # recherche, BM25, seuil (aucun appel LLM)
python 08_comportement.py dev           # comportement du LLM (consomme le quota Groq)
python 08_comportement.py test
```

Variables d'environnement utiles (voir `.env.example`) : `GROQ_API_KEY`, `GROQ_MODEL`, `RAG_SEUIL`, `PROMPT_VERSION`.

## Structure

```
rag_core.py        chargement des fiches, embeddings E5, Chroma, prompt, fonction repondre()
api.py             API FastAPI (/chat, /health)
app.py             interface Streamlit
01_embeddings.py   premier contact avec les embeddings
03_index.py        indexation des fiches
04_chercher.py     recherche seule (distances)
05_repondre.py     question → réponse en ligne de commande
06_evaluer.py      évaluation de la recherche + BM25 + effet du seuil
07_tester_llm.py   passer des questions précises au LLM
08_comportement.py évaluation du comportement (dev / test)
data/              fiches, questions de test, jeux de comportement
```

## Pistes d'amélioration

Recherche hybride (BM25 + embeddings), reformulation de la requête, mémoire courte de conversation, évaluation automatique de la fidélité des réponses, nouveau jeu de test indépendant, conteneurisation (Docker), connexion à un outil d'automatisation (n8n).

## Méthode

Projet réalisé pour apprendre RAG, LangChain et les bases vectorielles, avec Claude (Anthropic) comme tuteur : concepts expliqués pas à pas, catalogue fictif et 18 des 30 questions de test rédigés avec son aide. Les 12 autres questions, la prédiction de résultats, l'exécution et l'interprétation des mesures sont de moi.