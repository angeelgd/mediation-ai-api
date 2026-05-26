from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import pickle
import numpy as np
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

with open('models/mejor_modelo.pkl', 'rb') as f:
    modelo = pickle.load(f)

embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

class Frase(BaseModel):
    texto: str

def limpiar(texto):
    texto = str(texto).lower().strip()
    texto = re.sub(r'[^\w\sáéíóúüñ¿?¡!.,]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/predecir")
def predecir(frase: Frase):
    texto_limpio = limpiar(frase.texto)
    vec = embedder.encode([texto_limpio])
    score = float(np.clip(modelo.predict(vec), 0, 100)[0])
    return {"score": round(score, 2)}
