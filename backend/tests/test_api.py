"""Integration tests for main.py: every route, through FastAPI's TestClient.

The real model is NOT loaded: the start-up code (lifespan) does not run, and a fake ModelHub is put into
`state` instead. The fake keeps the real ModelHub's checks (check_request, available_models) and only
replaces predict(), so the tests run in seconds. History uses a temporary database.
Run from backend/:  pytest tests/test_api.py -v
"""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import extract_image
import extract_url
import history
import users
import main
from rag_system import agent_controller as rag
import misinfo_utils as mu

VALID_TEXT = "The council approved a new budget for local schools on Monday."


class FakeHub(mu.ModelHub):
    """The real ModelHub's checks and menus, with a fake predict() (no model files are loaded)."""

    def __init__(self):                       # skips the real __init__, which loads the model
        self.order = list(mu.DATASETS)
        self.calls = []                       # every predict() call, so tests can check what was sent
        self.fail = False                     # set to True to make predict() crash

    def predict(self, texts, model_type="distilbert", mode="auto", area=None):
        self.calls.append({"texts": texts, "model_type": model_type, "mode": mode, "area": area})
        if self.fail:
            raise RuntimeError("model crashed")
        return [{
            "prob_misleading": 0.82, "label": "misleading", "model_type": model_type, "mode": mode,
            "area_used": area, "calibrated": model_type == "distilbert" and mode == "auto",
            "expert_probs": {ds: 0.8 for ds in mu.DATASETS},
            "detected_area": "liar", "detected_area_name": "Political statement",
            "area_confidence": 0.7, "unfamiliar": False,
            "area_probs": {ds: 0.25 for ds in mu.DATASETS},
            "topic": {"area": "liar", "cluster": 9, "topic": "Taxes and budgets"},
        } for _ in texts]


MODEL_INFO = {"metric": "macro F1 (test set)", "datasets": mu.DATASETS,
              "models": [{"name": "Final model (router)", "scores": {ds: 0.8 for ds in mu.DATASETS}, "mean": 0.8}]}
TOPICS = {"liar": {"9": "Taxes and budgets"}, "covid": {"1": "Health and prevention advice"}}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A ready server: fake model, test data for /model-info and /topics, empty temporary history."""
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "test_history.db")
    history.init_db()
    users.init_db()
    fake = FakeHub()
    monkeypatch.setitem(main.state, "hub", fake)        # removed again after each test
    monkeypatch.setitem(main.state, "model_info", MODEL_INFO)
    monkeypatch.setitem(main.state, "topics", TOPICS)
    monkeypatch.setitem(main.state, "llm_loaded", True)
    return fake


@pytest.fixture
def client(hub):
    # raise_server_exceptions=False: unexpected errors become a 500 response, as for a real user
    return TestClient(main.app, raise_server_exceptions=False)


def predict(client, **body):
    return client.post("/predict", json={"text": VALID_TEXT, **body})


def assert_error(response, status, code):
    """Every error must have this status and the shape {"error": CODE, "detail": message}."""
    assert response.status_code == status
    body = response.json()
    assert body["error"] == code
    assert isinstance(body["detail"], str) and body["detail"]


# ---------- /health and /models ----------

def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "llm_loaded": True,
                                            "device": mu.bert_device(), "llm_device": None}


def test_models_lists_the_menus(client):
    body = client.get("/models").json()
    assert [m["id"] for m in body["model_types"]] == mu.MODEL_TYPES
    assert body["modes"] == ["auto", "manual"]
    assert [a["id"] for a in body["areas"]] == mu.DATASETS


def test_while_model_is_loading(client, monkeypatch):
    # State transition: before ModelHub has loaded, /health says so and model routes answer 503
    monkeypatch.delitem(main.state, "hub")
    assert client.get("/health").json()["model_loaded"] is False
    assert_error(client.get("/models"), 503, "MODEL_NOT_READY")
    assert_error(predict(client), 503, "MODEL_NOT_READY")


# ---------- /predict: valid requests ----------

def test_predict_returns_result_and_saves_it(client, hub):
    response = predict(client)
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 1 and body["created_at"] and body["text"] == VALID_TEXT
    assert body["label"] == "misleading" and body["topic"]["topic"] == "Taxes and budgets"
    assert client.get("/history").json()["total"] == 1


def test_predict_without_saving(client, hub):
    body = predict(client, save=False).json()
    assert body["id"] is None and body["created_at"] is None and body["text"] == VALID_TEXT
    assert body["label"] == "misleading"
    assert client.get("/history").json()["total"] == 0


def test_predict_defaults(client, hub):
    predict(client)
    assert hub.calls == [{"texts": [VALID_TEXT], "model_type": "distilbert", "mode": "auto", "area": None}]


def test_text_is_cleaned_before_the_model(client, hub):
    predict(client, text=f"   {VALID_TEXT}  \n")
    assert hub.calls[0]["texts"] == [VALID_TEXT]


# ---------- /predict: decision table for model_type x mode x area ----------

@pytest.mark.parametrize("model_type, mode, area, status", [
    ("distilbert", "auto", None, 200),
    ("logreg", "auto", None, 200),
    ("lightgbm", "manual", "covid", 200),
    ("distilbert", "manual", "liar", 200),
    ("distilbert", "manual", None, 422),        # manual needs an area
    ("distilbert", "manual", "mars", 422),      # unknown area
    ("distilbert", "auto", "covid", 422),       # auto must not have an area
    ("gpt", "auto", None, 422),                 # unknown model type
    ("distilbert", "semi", None, 422),          # unknown mode
])
def test_model_mode_area_combinations(client, hub, model_type, mode, area, status):
    response = predict(client, model_type=model_type, mode=mode, area=area)
    assert response.status_code == status
    if status == 422:
        assert_error(response, 422, "INVALID_INPUT")
        assert hub.calls == []                  # the model was never called


# ---------- /predict: invalid input ----------

@pytest.mark.parametrize("text, words", [
    ("", "Please enter"),
    ("Too short to check", "at least 5 words"),
    ("word " * 1001, "at most 5,000 characters"),
    ("Chính phủ vừa công bố kế hoạch mới cho ngành y tế", "Only English"),
])
def test_invalid_text_is_rejected_and_not_saved(client, hub, text, words):
    response = predict(client, text=text)
    assert_error(response, 422, "INVALID_INPUT")
    assert words in response.json()["detail"]
    assert hub.calls == [] and client.get("/history").json()["total"] == 0


@pytest.mark.parametrize("body, field", [
    ({}, "text"),                               # missing text
    ({"text": 123}, "text"),                    # wrong type
    ({"text": VALID_TEXT, "mode": 5}, "mode"),
    ({"text": VALID_TEXT, "save": "maybe"}, "save"),
    ({"text": VALID_TEXT, "session_id": "x" * 65}, "session_id"),
    ({"text": VALID_TEXT, "session_id": "has spaces"}, "session_id"),
    ({"text": VALID_TEXT, "username": "u" * 65}, "username"),
])
def test_wrong_fields_are_rejected(client, body, field):
    response = client.post("/predict", json=body)
    assert_error(response, 422, "INVALID_INPUT")
    assert response.json()["detail"].startswith(f"{field}:")


def test_body_that_is_not_json(client):
    response = client.post("/predict", content=b'{"text": "unclosed', headers={"Content-Type": "application/json"})
    assert_error(response, 422, "INVALID_INPUT")


def test_unexpected_error_gives_safe_500(client, hub):
    hub.fail = True
    response = predict(client)
    assert_error(response, 500, "SERVER_ERROR")
    assert "crashed" not in response.json()["detail"]   # the internal error is not shown to the user


# ---------- /history ----------

def test_history_list_and_filters(client):
    predict(client)
    predict(client, model_type="logreg")
    assert client.get("/history").json()["total"] == 2
    assert client.get("/history", params={"model_type": "logreg"}).json()["total"] == 1
    assert client.get("/history", params={"label": "reliable"}).json()["total"] == 0
    assert len(client.get("/history", params={"limit": 1}).json()["items"]) == 1


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 201}, {"limit": "ten"},
                                    {"label": "fake"}, {"model_type": "gpt"}, {"session_id": "bad id!"}])
def test_history_bad_filters(client, params):
    assert_error(client.get("/history", params=params), 422, "INVALID_INPUT")


@pytest.mark.parametrize("limit", [1, 200])
def test_history_limit_boundaries_accepted(client, limit):
    assert client.get("/history", params={"limit": limit}).status_code == 200


def test_history_item_lifecycle(client):
    # State transition: saved -> read -> deleted -> gone
    item_id = predict(client).json()["id"]
    assert client.get(f"/history/{item_id}").json()["label"] == "misleading"
    assert client.delete(f"/history/{item_id}").json() == {"deleted": item_id}
    assert_error(client.get(f"/history/{item_id}"), 404, "NOT_FOUND")
    assert_error(client.delete(f"/history/{item_id}"), 404, "NOT_FOUND")


def test_history_id_must_be_a_number(client):
    assert_error(client.get("/history/abc"), 422, "INVALID_INPUT")


def test_clear_history(client):
    predict(client)
    predict(client)
    assert client.delete("/history").json() == {"deleted": 2}
    assert client.get("/history").json() == {"total": 0, "items": []}


def test_scans_are_grouped_by_session(client, hub):
    first = predict(client, username="admin", session_id="session-a").json()
    assert first["username"] == "admin" and first["session_id"] == "session-a"
    predict(client, username="admin", session_id="session-a")
    predict(client, username="admin", session_id="session-b")
    items = client.get("/history", params={"session_id": "session-a"}).json()
    assert items["total"] == 2 and {i["session_id"] for i in items["items"]} == {"session-a"}
    assert client.delete("/history", params={"session_id": "session-a"}).json() == {"deleted": 2}
    assert client.get("/history").json()["total"] == 1


def test_clear_rejects_a_bad_session_id(client):
    assert_error(client.delete("/history", params={"session_id": "bad id!"}), 422, "INVALID_INPUT")


# ---------- accounts and per-user history ----------

def test_register_and_login(client):
    response = client.post("/users", json={"username": "alex", "password": "correct-horse"})
    assert response.status_code == 201 and response.json()["username"] == "alex"
    assert client.post("/users/login", json={"username": "ALEX", "password": "correct-horse"}).json() == {"username": "alex"}
    assert_error(client.post("/users/login", json={"username": "alex", "password": "nope-nope"}), 401, "INVALID_CREDENTIALS")
    assert_error(client.post("/users", json={"username": "alex", "password": "other-pass"}), 409, "USERNAME_TAKEN")


@pytest.mark.parametrize("body", [{"username": "ab", "password": "long-enough"},
                                  {"username": "alex", "password": "short"},
                                  {"username": "alex"}, {"password": "long-enough"}])
def test_register_rejects_bad_input(client, body):
    assert_error(client.post("/users", json=body), 422, "INVALID_INPUT")


def test_each_user_sees_and_deletes_only_their_own_scans(client, hub):
    mine = predict(client, username="alex", session_id="s1").json()["id"]
    theirs = predict(client, username="sam", session_id="s2").json()["id"]
    listed = client.get("/history", params={"username": "alex"}).json()
    assert listed["total"] == 1 and listed["items"][0]["id"] == mine
    assert_error(client.delete(f"/history/{theirs}", params={"username": "alex"}), 404, "NOT_FOUND")
    assert client.delete("/history", params={"username": "alex"}).json() == {"deleted": 1}
    assert client.get("/history", params={"username": "sam"}).json()["total"] == 1


# ---------- /model-info and /topics ----------

def test_model_info(client):
    assert client.get("/model-info").json() == MODEL_INFO


def test_topics(client):
    assert client.get("/topics").json() == TOPICS
    assert client.get("/topics", params={"area": "covid"}).json() == {"covid": TOPICS["covid"]}
    assert_error(client.get("/topics", params={"area": "mars"}), 422, "INVALID_INPUT")


# ---------- /extract/url (the download itself is tested in test_extract_url.py) ----------

def test_extract_url_route(client, monkeypatch):
    fake_article = {"url": "https://news.example.com/a", "final_url": "https://news.example.com/a",
                    "title": "Budget", "site": "News", "date": None, "text": VALID_TEXT, "truncated": False}
    monkeypatch.setattr(extract_url, "extract_article", lambda url: fake_article)
    assert client.post("/extract/url", json={"url": "https://news.example.com/a"}).json() == fake_article


def test_extract_url_blocks_local_address(client):
    assert_error(client.post("/extract/url", json={"url": "http://127.0.0.1:8000/history"}), 422, "INVALID_URL")


def test_extract_url_needs_url(client):
    assert_error(client.post("/extract/url", json={}), 422, "INVALID_INPUT")


# ---------- /extract/image (the image checks are tested in test_extract_image.py) ----------

class FakeReader:
    def readtext(self, pixels, detail=0, paragraph=True):
        return [VALID_TEXT]


def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (200, 80), "white").save(buffer, "PNG")
    return buffer.getvalue()


def test_extract_image_route(client, monkeypatch):
    monkeypatch.setattr(extract_image, "_get_reader", lambda: FakeReader())
    response = client.post("/extract/image", files={"file": ("shot.png", png_bytes(), "image/png")})
    assert response.json() == {"filename": "shot.png", "text": VALID_TEXT, "truncated": False}


def test_extract_image_wrong_file(client, monkeypatch):
    monkeypatch.setattr(extract_image, "_get_reader", lambda: FakeReader())
    response = client.post("/extract/image", files={"file": ("notes.txt", b"just some text", "text/plain")})
    assert_error(response, 415, "UNSUPPORTED_FILE")


def test_extract_image_needs_file(client):
    response = client.post("/extract/image")
    assert_error(response, 422, "INVALID_INPUT")
    assert response.json()["detail"].startswith("file:")


# ---------- unknown routes and methods ----------

def test_unknown_route(client):
    assert_error(client.get("/does-not-exist"), 404, "NOT_FOUND")


def test_wrong_method(client):
    assert_error(client.get("/predict"), 405, "METHOD_NOT_ALLOWED")


# ---------- CORS (which web pages may call the API from a browser) ----------

def preflight(client, origin):
    """What a browser asks before sending a POST from another page."""
    return client.options("/predict", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                               "Access-Control-Request-Headers": "content-type"})


def test_cors_allows_the_react_app(client):
    response = preflight(client, "http://localhost:3000")
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_cors_blocks_other_websites(client):
    response = preflight(client, "http://evil.example.com")
    assert "access-control-allow-origin" not in response.headers


# ---------- /verify (RAG): the real pipeline is replaced with a fake, so Qwen is not loaded ----------

EVIDENCE = [{"text": "WHO: there is no evidence that lemon water kills viruses.", "source": "who.pdf",
             "page": 5, "distance": 0.26}]


def fake_rag(conclusion, in_scope=True, evidence=None, answered_by="qwen"):
    """A stand-in for rag.verify_news that returns a fixed answer and records the claims it was given."""
    calls = []

    def verify_news(text):
        calls.append(text)
        return {"query": text, "in_scope": in_scope, "source_used": "test", "best_local_distance": 0.26,
                "context": "", "evidence": evidence or [], "conclusion": conclusion, "answered_by": answered_by}
    return verify_news, calls


def test_verify_with_evidence(client, monkeypatch):
    verify_news, calls = fake_rag("Verdict: [FAKE NEWS]\nReasoning: The WHO says it does not work.", evidence=EVIDENCE)
    monkeypatch.setattr(rag, "verify_news", verify_news)
    response = client.post("/verify", json={"text": f"  {VALID_TEXT}  "})
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] == "fake_news"
    assert body["reasoning"] == "The WHO says it does not work."
    assert body["evidence"] == EVIDENCE
    assert calls == [VALID_TEXT]                    # the claim is cleaned before the RAG sees it


@pytest.mark.parametrize("conclusion, verdict", [
    ("Verdict: [REAL NEWS]\nReasoning: Confirmed.", "real_news"),
    ("Verdict: [UNVERIFIED]\nReasoning: No matching evidence.", "unverified"),
    ("The model forgot the format.", "unverified"),                              # no label at all
])
def test_verify_reads_every_answer_format(client, monkeypatch, conclusion, verdict):
    monkeypatch.setattr(rag, "verify_news", fake_rag(conclusion)[0])
    assert client.post("/verify", json={"text": VALID_TEXT}).json()["verdict"] == verdict


def test_verify_evidence_only_has_no_verdict(client, monkeypatch):
    # LLM switched off: the passages come back, but no verdict
    verify_news, _ = fake_rag("Evidence only: no verdict.", evidence=EVIDENCE, answered_by="evidence_only")
    monkeypatch.setattr(rag, "verify_news", verify_news)
    body = client.post("/verify", json={"text": VALID_TEXT}).json()
    assert body["verdict"] is None and body["llm_used"] is False
    assert body["evidence"] == EVIDENCE


def test_verify_out_of_scope(client, monkeypatch):
    monkeypatch.setattr(rag, "verify_news", fake_rag("[SERVICE REFUSED - OUT OF SCOPE]", in_scope=False)[0])
    assert_error(client.post("/verify", json={"text": VALID_TEXT}), 422, "OUT_OF_SCOPE")


@pytest.mark.parametrize("text", ["Too short to check", "Chính phủ vừa công bố kế hoạch mới cho ngành y tế"])
def test_verify_invalid_text_never_reaches_the_llm(client, monkeypatch, text):
    verify_news, calls = fake_rag("Verdict: [FAKE NEWS]")
    monkeypatch.setattr(rag, "verify_news", verify_news)
    assert_error(client.post("/verify", json={"text": text}), 422, "INVALID_INPUT")
    assert calls == []


def test_verify_while_loading(client, monkeypatch):
    monkeypatch.delitem(main.state, "llm_loaded")
    assert_error(client.post("/verify", json={"text": VALID_TEXT}), 503, "MODEL_NOT_READY")


def test_verify_needs_text(client):
    assert_error(client.post("/verify", json={}), 422, "INVALID_INPUT")
