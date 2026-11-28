"""
FastAPI back end for the misinformation detector.

Loads the Assignment 2 model once at start-up (misinfo_utils.ModelHub) and serves it as a JSON API:
  GET    /health              is the server up and the model loaded?
  GET    /models              model types, modes and areas for the front end's menus
  POST   /predict             classify one text (saved to history)
  GET    /history             past predictions, newest first (filters: limit, label, model_type)
  GET    /history/{item_id}   one past prediction in full
  DELETE /history/{item_id}   remove one past prediction
  DELETE /history             clear all history
  GET    /model-info          Stage 7 test scores, for the performance chart
  GET    /topics              topic names per area
Every error is returned as {"error": CODE, "detail": message}.
"""

# torch must be imported first on Windows, otherwise loading it later can fail (shm.dll error)
import torch  # noqa: F401

import csv
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

import history
from validation import check_text

# Make misinfo_utils importable from the model repository (set MODEL_SRC to override, e.g. in Docker).
# misinfo_utils finds its project folder as "the folder above src", so no other setting is needed.
MODEL_SRC = os.environ.get("MODEL_SRC", r"D:\Misinformation_Detection_Model\src")
sys.path.insert(0, MODEL_SRC)
import misinfo_utils as mu  # noqa: E402  (must come after the sys.path line above)


# =====================================================================
# REQUEST BODY
# =====================================================================

class PredictRequest(BaseModel):
    """The JSON body POST /predict accepts. FastAPI checks types automatically
    (e.g. a missing "text" returns 422 before our code runs)."""
    text: str
    model_type: str = "distilbert"      # defaults match the API spec
    mode: str = "auto"
    area: Optional[str] = None          # only used in manual mode

    # The example shown in /docs instead of the "string" placeholders
    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "Drinking bleach cures the flu and protects you from every virus.",
                          "model_type": "distilbert", "mode": "auto", "area": None}]
        }
    }


# =====================================================================
# START-UP: everything slow or fixed is loaded once and kept in `state`
# =====================================================================

state = {}


def load_model_info():
    """Turn Stage 7's results_final.csv into the JSON shape of GET /model-info."""
    # utf-8-sig also reads files that start with an invisible "byte order mark" (e.g. after saving in Excel)
    with open(mu.find_file("results_final.csv"), newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)          # one dict per row, keyed by the header: system, liar, ..., mean over datasets
        rows = list(reader)
    name_col = reader.fieldnames[0]         # the first column holds the row names, whatever its header is
    names = {"Final ensemble": "Final model (router)"}   # nicer name for the chart; the expert rows keep theirs
    return {
        "metric": "macro F1 (test set)",
        "datasets": mu.DATASETS,
        "models": [{"name": names.get(r[name_col], r[name_col]),
                    "scores": {ds: float(r[ds]) for ds in mu.DATASETS},
                    "mean": float(r["mean over datasets"])}
                   for r in rows],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts (before "yield") and once when it stops (after "yield")."""
    history.init_db()                 # creates history.db and its table on first start-up
    mu.setup("07")                    # tells misinfo_utils where the saved model files are
    state["hub"] = mu.ModelHub()      # loads DistilBERT experts, router and calibrator (slow, so only once)
    state["model_info"] = load_model_info()                       # Stage 7 test scores, for the performance chart
    with open(mu.find_file("cluster_names.json")) as f:           # topic names per area, for GET /topics
        state["topics"] = json.load(f)
    yield                             # the server handles requests while paused here
    state.clear()                     # free the model when the server stops


app = FastAPI(title="Misinformation Detector API", lifespan=lifespan)

# Allow the React app to call this API from the browser (set ALLOWED_ORIGINS to change, e.g. when deployed;
# several addresses separated by commas)
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,           # only these pages may call the API
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

# =====================================================================
# ERRORS: every error leaves the API as {"error": CODE, "detail": message}
# =====================================================================

class ApiError(Exception):
    """An error we expect (bad input, model not ready, not found), with its HTTP status."""
    def __init__(self, status: int, code: str, detail: str):
        self.status, self.code, self.detail = status, code, detail


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status, content={"error": exc.code, "detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # FastAPI's own check (missing field, wrong type): keep only the first problem, in plain words
    first = exc.errors()[0]
    field = ".".join(str(p) for p in first["loc"] if p != "body")
    return JSONResponse(status_code=422, content={"error": "INVALID_INPUT", "detail": f"{field}: {first['msg']}"})


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    # FastAPI's own HTTP errors, e.g. an unknown URL (404) or a wrong method (405)
    codes = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}
    return JSONResponse(status_code=exc.status_code,
                        content={"error": codes.get(exc.status_code, "HTTP_ERROR"), "detail": str(exc.detail)})


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    # Anything we did not expect: a safe message for the user, the real error in the server log
    print("Unexpected error:", repr(exc))
    return JSONResponse(status_code=500, content={"error": "SERVER_ERROR", "detail": "Something went wrong. Please try again."})


def get_hub():
    """The loaded ModelHub, or a 503 error while it is still loading."""
    if "hub" not in state:
        raise ApiError(503, "MODEL_NOT_READY", "The model is still loading. Try again in a few seconds.")
    return state["hub"]


# =====================================================================
# ROUTES
# =====================================================================

@app.get("/health")
def health():
    """Lets the front end check the server is up and the model is ready."""
    return {
        "status": "ok",                          # the server answered, so it is running
        "model_loaded": "hub" in state,          # True once ModelHub has finished loading
        "device": mu.bert_device(),              # "cuda" with a GPU, otherwise "cpu"
    }


@app.get("/models")
def models():
    """The choices for the front end's dropdowns, straight from ModelHub."""
    return get_hub().available_models()


@app.post("/predict")
def predict(req: PredictRequest):
    """Classify one text and save it to history.
    A plain "def" (not async) makes FastAPI run the slow model call in a separate thread,
    so the server stays responsive."""
    hub = get_hub()
    try:
        text = check_text(req.text)                              # 5+ words, <= 5,000 chars, English
        hub.check_request(req.model_type, req.mode, req.area)    # valid model type / mode / area
    except ValueError as e:
        raise ApiError(422, "INVALID_INPUT", str(e))
    result = hub.predict([text], model_type=req.model_type, mode=req.mode, area=req.area)[0]
    return history.save({"text": text, **result})       # saved, then returned with its id and created_at


@app.get("/history")
def get_history(limit: int = Query(50, ge=1, le=200),     # ge/le: FastAPI returns 422 outside 1-200
                label: Optional[str] = None, model_type: Optional[str] = None):
    """Past predictions, newest first, optionally filtered by label and model type."""
    if label is not None and label not in ("reliable", "misleading"):
        raise ApiError(422, "INVALID_INPUT", "label must be 'reliable' or 'misleading'.")
    if model_type is not None and model_type not in mu.MODEL_TYPES:
        raise ApiError(422, "INVALID_INPUT", f"model_type must be one of {mu.MODEL_TYPES}.")
    return history.list_items(limit, label, model_type)


@app.get("/history/{item_id}")
def get_history_item(item_id: int):
    """One past prediction in full (the same shape as the POST /predict response)."""
    item = history.get(item_id)
    if item is None:
        raise ApiError(404, "NOT_FOUND", f"No prediction with id {item_id}.")
    return item


@app.delete("/history/{item_id}")
def delete_history_item(item_id: int):
    """Remove one past prediction."""
    if not history.delete(item_id):
        raise ApiError(404, "NOT_FOUND", f"No prediction with id {item_id}.")
    return {"deleted": item_id}


@app.delete("/history")
def clear_history():
    """Remove every past prediction; returns how many were removed."""
    return {"deleted": history.clear()}


@app.get("/model-info")
def model_info():
    """Stage 7 test scores (macro F1 per dataset), read once at start-up."""
    return state["model_info"]


@app.get("/topics")
def topics(area: Optional[str] = None):
    """Topic names per area, from cluster_names.json; all areas, or one with ?area=..."""
    if area is None:
        return state["topics"]
    if area not in state["topics"]:
        raise ApiError(422, "INVALID_INPUT", f"area must be one of {list(state['topics'])}.")
    return {area: state["topics"][area]}
