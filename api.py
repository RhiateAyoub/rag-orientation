import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_core import creer_chaine, ouvrir_base, repondre

logger = logging.getLogger("api")
etat = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    etat["base"] = ouvrir_base()      # chargé une seule fois, au démarrage
    etat["chaine"] = creer_chaine()
    yield
    etat.clear()


app = FastAPI(title="Assistant d'orientation", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)


class Source(BaseModel):
    id: str
    titre: str


class Reponse(BaseModel):
    reponse: str
    sources: list[Source]
    distances: list[float]


@app.get("/health")
def health():
    return {"statut": "ok", "fiches": etat["base"]._collection.count()}


@app.post("/chat", response_model=Reponse)
def chat(corps: Question):
    try:
        return repondre(etat["base"], etat["chaine"], corps.question.strip())
    except Exception as erreur:
        logger.exception("Échec du traitement de la question")
        raise HTTPException(status_code=502, detail="Erreur du service de génération.") from erreur