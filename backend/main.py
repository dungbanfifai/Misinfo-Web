"""
FastAPI back end for the misinformation detector.

Loads the Assignment 2 model once at start-up (misinfo_utils.ModelHub) and serves it as a JSON API:
  GET    /health              is the server up and the model loaded?
  GET    /models              model types, modes and areas for the front end's menus
  POST   /predict             classify one text (saved to history unless "save": false)
  POST   /extract/url         download a news page and return its article text
  POST   /extract/image       read the text in an uploaded image (OCR)
  POST   /verify              check a claim against trusted documents (RAG + Qwen LLM)
  GET    /history             past predictions, newest first (filters: limit, label, model_type, session_id, username)
  GET    /history/{item_id}   one past prediction in full
  DELETE /history/{item_id}   remove one past prediction (?username=: only if it is that user's)
  DELETE /history             clear all history, or only one session's and/or one user's
  POST   /users               create an account (username + password)
  POST   /users/login         check a username and password
  GET    /model-info          Stage 7 test scores, for the performance chart
  GET    /topics              topic names per area
Every error is returned as {"error": CODE, "detail": message}.
"""

# MKL (NumPy's maths library from conda) must not start its own OpenMP: PyTorch (from pip) already uses a
# different copy, and two copies crash the program ("OMP: Error #15"). Single-threaded MKL gives the same results.
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
# torch must be imported first on Windows, otherwise loading it later can fail (shm.dll error)
import torch  # noqa: E402

# RAG LLM switch, decided once at start-up. With an NVIDIA GPU (and the CUDA build of PyTorch) Qwen runs on
# the GPU and gives verdicts ("1"). Without one, /verify returns the matching trusted passages only ("0"),
# because Qwen on the CPU needs about 7 GB of RAM. Setting LOAD_REMOTE_QWEN in the terminal overrides this.
os.environ.setdefault("LOAD_REMOTE_QWEN", "1" if torch.cuda.is_available() else "0")

import csv
import json
import re
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

import extract_url
import extract_image
import history
import users
from errors import ApiError
from validation import check_text

# Make misinfo_utils importable from the model folder next to this back end
# (repo/backend/main.py -> repo/model/src). misinfo_utils then finds the saved model files in
# repo/model/outputs by itself ("the folder above src"), so no other setting is needed.
MODEL_SRC = Path(__file__).resolve().parents[1] / "model" / "src"
sys.path.insert(0, str(MODEL_SRC))
import misinfo_utils as mu  # noqa: E402  (must come after the sys.path line above)

# Keep the DistilBERT experts on the CPU even when a GPU exists: the GPU's memory is left for the RAG LLM
mu.bert_device = lambda: "cpu"

# The RAG system (evidence check) lives in repo/rag/rag_system; its documents and index are in repo/rag
RAG_DIR = Path(__file__).resolve().parents[1] / "rag"
sys.path.insert(0, str(RAG_DIR))
from rag_system import agent_controller as rag  # noqa: E402


# =====================================================================
# REQUEST BODY
# =====================================================================

SESSION_ID_PATTERN = r"^[A-Za-z0-9-]{1,64}$"   # e.g. a UUID


class PredictRequest(BaseModel):
    """The JSON body POST /predict accepts. FastAPI checks types automatically
    (e.g. a missing "text" returns 422 before our code runs)."""
    text: str
    model_type: str = "distilbert"      # defaults match the API spec
    mode: str = "auto"
    area: Optional[str] = None          # only used in manual mode
    save: bool = True                   # false: return the result without storing it (guest use)
    # Who made the scan and in which sign-in session, stored with it (set by the Node API, not by users)
    username: Optional[str] = Field(None, max_length=32)
    session_id: Optional[str] = Field(None, pattern=SESSION_ID_PATTERN)

    # The example shown in /docs instead of the "string" placeholders
    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "Drinking bleach cures the flu and protects you from every virus.",
                          "model_type": "distilbert", "mode": "auto", "area": None, "save": True}]
        }
    }


class VerifyRequest(BaseModel):
    """The JSON body POST /verify accepts."""
    text: str

    model_config = {"json_schema_extra": {"examples": [
        {"text": "Drinking warm water with lemon and baking soda every morning can kill the coronavirus."}]}}


class CredentialsRequest(BaseModel):
    """The JSON body POST /users and POST /users/login accept."""
    username: str = Field(max_length=32)
    password: str = Field(max_length=users.MAX_PASSWORD)

    model_config = {"json_schema_extra": {"examples": [{"username": "alex", "password": "a-long-password"}]}}


class UrlRequest(BaseModel):
    """The JSON body POST /extract/url accepts."""
    url: str

    model_config = {"json_schema_extra": {"examples": [{"url": "https://www.example.com/news/some-article"}]}}


# =====================================================================
# START-UP: everything slow or fixed is loaded once and kept in `state`
# =====================================================================

state = {}
llm_lock = threading.Lock()   # one LLM answer at a time: two at once would only make both slower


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
    users.init_db()                   # and the accounts table, in the same file
    mu.setup("07")                    # tells misinfo_utils where the saved model files are
    state["hub"] = mu.ModelHub()      # loads DistilBERT experts, router and calibrator (slow, so only once)
    extract_image._get_reader()       # loads EasyOCR now, so the first image is not slow
    rag.search_local_vector("start-up check", top_k=1)   # loads the embedding model and checks the index
    state["llm_loaded"] = rag.load_qwen_lora_model()[0] is not None   # loads Qwen if switched on (slow, once)
    state["model_info"] = load_model_info()                       # Stage 7 test scores, for the performance chart
    with open(mu.find_file("cluster_names.json")) as f:           # topic names per area, for GET /topics
        state["topics"] = json.load(f)
    yield                             # the server handles requests while paused here
    state.clear()                     # free the model when the server stops


app = FastAPI(title="Misinformation Detector API", lifespan=lifespan)

# Allow the React app (Create React App on port 3000) to call this API from the browser (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],   # only this page may call the API
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


# =====================================================================
# ERRORS: every error leaves the API as {"error": CODE, "detail": message}
# =====================================================================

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
        "llm_loaded": state.get("llm_loaded", False),   # True when /verify gives verdicts with Qwen
        "device": mu.bert_device(),              # where the DistilBERT classifiers run (always "cpu" in the back end)
        "llm_device": _llm_device(),             # where Qwen runs: "cuda" (GPU), "cpu", or None when switched off
    }


def _llm_device():
    """The device Qwen is loaded on, or None when the LLM is switched off."""
    model = rag._MODEL_CACHE.get("model")
    return None if model is None else next(model.parameters()).device.type

@app.get("/models")
def models():
    """The choices for the front end's dropdowns, straight from ModelHub."""
    return get_hub().available_models()


@app.post("/predict")
def predict(req: PredictRequest):
    """Classify one text and save it to history ("save": false skips saving; id and created_at are then null).
    A plain "def" (not async) makes FastAPI run the slow model call in a separate thread,
    so the server stays responsive."""
    hub = get_hub()
    try:
        text = check_text(req.text)                              # 5+ words, <= 5,000 chars, English
        hub.check_request(req.model_type, req.mode, req.area)    # valid model type / mode / area
    except ValueError as e:
        raise ApiError(422, "INVALID_INPUT", str(e))
    result = hub.predict([text], model_type=req.model_type, mode=req.mode, area=req.area)[0]
    if not req.save:   # same shape as a saved result
        return {"id": None, "created_at": None, "username": None, "session_id": None, "text": text, **result}
    return history.save({"text": text, **result}, req.username, req.session_id)   # saved, returned with its id


@app.get("/history")
def get_history(limit: int = Query(50, ge=1, le=200),     # ge/le: FastAPI returns 422 outside 1-200
                label: Optional[str] = None, model_type: Optional[str] = None,
                session_id: Optional[str] = Query(None, pattern=SESSION_ID_PATTERN),
                username: Optional[str] = Query(None, max_length=32)):
    """Past predictions, newest first, optionally filtered by label, model type, sign-in session and user."""
    if label is not None and label not in ("reliable", "misleading"):
        raise ApiError(422, "INVALID_INPUT", "label must be 'reliable' or 'misleading'.")
    if model_type is not None and model_type not in mu.MODEL_TYPES:
        raise ApiError(422, "INVALID_INPUT", f"model_type must be one of {mu.MODEL_TYPES}.")
    return history.list_items(limit, label, model_type, session_id, username)


@app.get("/history/{item_id}")
def get_history_item(item_id: int):
    """One past prediction in full (the same shape as the POST /predict response)."""
    item = history.get(item_id)
    if item is None:
        raise ApiError(404, "NOT_FOUND", f"No prediction with id {item_id}.")
    return item


@app.delete("/history/{item_id}")
def delete_history_item(item_id: int, username: Optional[str] = Query(None, max_length=32)):
    """Remove one past prediction; with username, only if it belongs to that user (otherwise 404)."""
    if not history.delete(item_id, username):
        raise ApiError(404, "NOT_FOUND", f"No prediction with id {item_id}.")
    return {"deleted": item_id}


@app.delete("/history")
def clear_history(session_id: Optional[str] = Query(None, pattern=SESSION_ID_PATTERN),
                  username: Optional[str] = Query(None, max_length=32)):
    """Remove every past prediction, or only one session's and/or one user's; returns how many were removed."""
    return {"deleted": history.clear(session_id, username)}


@app.post("/users", status_code=201)
def create_user(req: CredentialsRequest):
    """Create an account. 409 USERNAME_TAKEN when the name exists (in any letter case).
    A plain "def": hashing the password takes a moment, so FastAPI runs it in a separate thread."""
    return users.create(req.username.strip(), req.password)


@app.post("/users/login")
def login_user(req: CredentialsRequest):
    """Check a username and password; returns the username as registered, or 401 INVALID_CREDENTIALS."""
    username = users.authenticate(req.username.strip(), req.password)
    if username is None:
        raise ApiError(401, "INVALID_CREDENTIALS", "Wrong username or password.")
    return {"username": username}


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


@app.post("/extract/url")
def extract_from_url(req: UrlRequest):
    """Download a news page and return its article text, for the user to check and then send to POST /predict.
    A plain "def": downloading is slow, so FastAPI runs it in a separate thread."""
    return extract_url.extract_article(req.url)


@app.post("/extract/image")
def extract_from_image(file: UploadFile = File(...)):
    """Read the text in an uploaded image (PNG, JPEG or WebP, up to 5 MB), for the user to check and then
    send to POST /predict. A plain "def": OCR is slow, so FastAPI runs it in a separate thread."""
    data = file.file.read(extract_image.MAX_IMAGE_BYTES + 1)   # one byte over the limit is enough to detect "too large"
    return extract_image.extract_text(data, file.filename)


def _split_conclusion(conclusion: str) -> tuple[str, str]:
    """Turn the RAG answer ("Verdict: [FAKE NEWS]\nReasoning: ...") into (verdict, reasoning)."""
    found = re.search(r"\[(REAL NEWS|FAKE NEWS|UNVERIFIED)\]", conclusion)
    verdict = found.group(1).lower().replace(" ", "_") if found else "unverified"   # e.g. "fake_news"
    parts = re.split(r"(?i)reasoning:", conclusion, maxsplit=1)
    reasoning = parts[1].strip() if len(parts) == 2 else conclusion.strip()
    return verdict, reasoning


@app.post("/verify")
def verify(req: VerifyRequest):
    """Check a claim against the trusted reference documents (RAG): find the closest passages; when the LLM is
    switched on, Qwen also gives a verdict with reasons. Without close enough evidence the answer is "unverified".
    A plain "def": the LLM takes about 30 seconds on CPU, so FastAPI runs it in a separate thread."""
    if "llm_loaded" not in state:
        raise ApiError(503, "MODEL_NOT_READY", "The evidence checker is still loading. Try again in a few seconds.")
    try:
        text = check_text(req.text)                     # same rules as /predict: 5+ words, <= 5,000 chars, English
    except ValueError as e:
        raise ApiError(422, "INVALID_INPUT", str(e))
    with llm_lock:
        result = rag.verify_news(text)
    if not result["in_scope"]:                          # e.g. a maths question, not a news claim
        raise ApiError(422, "OUT_OF_SCOPE", "Please enter a news claim to check, not a question or homework.")
    if result.get("answered_by") == "evidence_only":   # LLM off: passages only, no verdict
        verdict, reasoning = None, "No verdict: these are the closest passages from the trusted documents."
    else:
        verdict, reasoning = _split_conclusion(result["conclusion"])
    return {
        "text": text,
        "verdict": verdict,                             # "real_news", "fake_news", "unverified", or None (evidence only)
        "reasoning": reasoning,
        "evidence": [{"source": e["source"], "page": e["page"], "distance": e["distance"], "text": e["text"]}
                     for e in result.get("evidence", [])],
        "best_distance": result["best_local_distance"],   # how close the best passage was (0 = same meaning)
        "llm_used": result.get("answered_by") == "qwen",   # True only when Qwen wrote this answer
    }
