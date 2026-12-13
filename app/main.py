"""Aplikasi web peringatan dini ISPU Jakarta (FastAPI + antarmuka Vue.js)."""
from datetime import date
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.predictor import Predictor

BASE = Path(__file__).resolve().parent.parent
app = FastAPI(title="Peringatan Dini ISPU Jakarta")
predictor = Predictor()


class Polutan(BaseModel):
    pm25: Optional[float] = Field(None, ge=0)
    pm10: Optional[float] = Field(None, ge=0)
    so2: Optional[float] = Field(None, ge=0)
    co: Optional[float] = Field(None, ge=0)
    o3: Optional[float] = Field(None, ge=0)
    no2: Optional[float] = Field(None, ge=0)


class Permintaan(BaseModel):
    stasiun: str
    tanggal: date
    hari_ini: Polutan
    sebelumnya: List[Polutan] = []


@app.get("/api/meta")
def meta():
    return predictor.meta()


@app.post("/api/predict")
def predict(req: Permintaan):
    try:
        return predictor.prediksi(
            req.stasiun, req.tanggal,
            req.hari_ini.model_dump(),
            [h.model_dump() for h in req.sebelumnya[:2]],
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
