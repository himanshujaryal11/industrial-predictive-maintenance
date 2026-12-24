"""Run: uvicorn api.main:app --reload"""
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.modeling.predict import Predictor

app = FastAPI(title="Predictive Maintenance API")


class Reading(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="allow")
    cycle: int = Field(ge=1)


class Request(BaseModel):
    unit: int
    readings: list[Reading] = Field(min_length=1, max_length=1000)


@lru_cache
def predictor():
    return Predictor()


@app.get("/health")
def health():
    return {"status": "ok", "model": predictor().meta["best_model"]}


@app.post("/predict")
def predict(req: Request):
    try:
        df = pd.DataFrame([r.model_dump() for r in req.readings]).assign(unit=req.unit)
        for s in predictor().meta["sensors"]:
            if s in df:
                df[s] = pd.to_numeric(df[s], errors="raise")
        return predictor().predict_latest(df)
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e))
