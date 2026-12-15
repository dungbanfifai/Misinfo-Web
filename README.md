# Misinformation Detector

A web application that checks whether a news text or claim *looks* reliable or misleading. The user pastes a
text (or a link to a news article, or a screenshot), a FastAPI back end runs the AI model trained in Assignment 2, and the
result comes back with a calibrated score, the kind of text it resembles, its topic, and every expert model's
score. A second check, the **evidence check** (RAG), looks the claim up in trusted fact-checking documents and,
on a computer with an NVIDIA GPU, an LLM explains whether those documents support or contradict it. Signing in
is optional: guests can use every tool, and signed-in users' checks are saved to their own history.

> The model judges wording and writing style, not facts. It is only reliable for English text similar to its
> four training datasets: political statements, news articles, COVID-19 posts and celebrity/social news.

---

## Repository layout

```text
.
├── model/        Assignment 2: the machine-learning pipeline (notebooks, shared code, trained models, results)
├── backend/      Assignment 3: FastAPI server that loads the model from model/ and serves it as a JSON API
├── rag/          Assignment 3: evidence check (RAG): trusted documents, their search index and the LLM code
└── frontend/     Assignment 3: React app (Vite + Chart.js) and its Node API (server.mjs)
```

- **`model/`** has its own [README](model/README.md): datasets, the 7-stage pipeline, how the final model
  works, how to retrain it, and the results.
- **`backend/`** needs `model/src/misinfo_utils.py` with the trained files in `model/outputs/`, and the `rag/`
  folder; it finds both by itself because the folders sit side by side.

```text
backend/
├── main.py               start-up (loads the model and OCR once), routes, error handling
├── validation.py         text checks: 5+ words, at most 5,000 characters, English only
├── history.py            prediction history in SQLite (history.db, created automatically), with user and session
├── users.py              accounts: usernames and scrypt password hashes (also in history.db)
├── extract_url.py        downloads a news page safely and extracts the article text
├── extract_image.py      checks an uploaded image and reads its text with OCR
├── errors.py             the error type every module raises
├── requirements.txt      Python packages for the back end
└── tests/                automated tests (pytest), no model, LLM or internet needed
    ├── test_validation.py      text checks and truncation
    ├── test_history.py         saving, listing, filtering and deleting history
    ├── test_users.py           creating accounts, password checks, duplicate usernames
    ├── test_extract_url.py     link safety checks, download errors, article extraction
    ├── test_extract_image.py   image checks, size limits, image preparation
    └── test_api.py             every route through FastAPI's TestClient, with a fake model and a fake RAG
```

```text
rag/
├── rag_system/
│   ├── agent_controller.py   verify_news(): scope guardrail -> document search -> Qwen verdict
│   └── ingest.py             builds the search index from the PDFs (run again after changing docs_pdf/)
├── docs_pdf/                 the trusted documents: six PDFs on misinformation (COVID-19 myths, climate, AI media, ...)
└── chroma_vault/             the search index: 1,154 text passages and their embeddings
```

---

## What the website can do

| Feature | How |
|---|---|
| Check a text | `POST /predict`: label (reliable / misleading), score, detected kind of text, topic, each expert's score |
| Check a news link | `POST /extract/url` downloads the article and returns its text (API). The website sends links here too (via its Node API, which also keeps a list of approved sites), then checks the text |
| Check an image | `POST /extract/image` reads the text in a screenshot or photo (OCR with EasyOCR). On the website: "Read text from image" fills the text box for review |
| Check against trusted sources | `POST /verify` finds the closest passages in the trusted documents. With a GPU, the Qwen LLM also gives a verdict (real / fake / unverified) with reasons; without one, the passages are returned without a verdict |
| Choose how it is checked | **Auto** (recommended): a router detects the kind of text and weights four DistilBERT experts, with a calibrated score. **Manual**: the user picks the area and one expert answers |
| Choose the model type | DistilBERT (recommended) or, for comparison, Logistic Regression, Complement NB, Linear SVM, LightGBM |
| Topic of the text | Named K-Means topics per area (e.g. "FBI and justice investigations"); "No clear topic" when the text matches no area clearly |
| Accounts | `POST /users` creates an account and `POST /users/login` checks a password; the website then gives a sign-in token (8 hours) |
| History | Signed-in users' checks are saved (SQLite) with the username and sign-in session; list, filter, open or delete your own past checks. Guests' checks are not saved |
| Model performance | Test scores of the final model and each expert, for a chart |

The pipeline in `model/` also trains a truthfulness-score model (0–5, LIAR only), but the website does
**not** use it: it is too weak (R² ≈ 0.09) to show to users.

---

## Setup

### 1. Get the code and the model files

**From the submitted ZIP:** the ZIP holds the code and the small model files. The large files (the four DistilBERT
models and the four feature builders, about 1.6 GB) are too big for the submission and are on OneDrive:

**Download:** [model_weights.zip](https://github.com/dungbanfifai/Misinfo-Web/releases/tag/model-weights)

1. Download the `model_weights` folder and unzip it.
2. Copy its two folders, `04_features` and `05_models`, into `model/outputs/`. Choose **merge** if asked, so the
   files already in the ZIP stay.
3. Check that this file exists: `model/outputs/05_models/classification/covid/distilbert__covid/model.safetensors`

**From GitHub:** the trained models are stored with [Git LFS](https://git-lfs.com). Install Git LFS **before**
cloning, otherwise you get small placeholder files instead of the models:

```bash
git lfs install
git clone https://github.com/dungbanfifai/Misinfo-Web.git
```

If the model files are only a few hundred bytes after cloning, run `git lfs pull` inside the repository.

The evidence check's LLM (Qwen2.5-1.5B-Instruct) is not in either: it downloads from Hugging Face on the first
start with a GPU.

### 2. Python environment

Create the conda environment from the model folder (PyTorch, Transformers, scikit-learn, LightGBM, …), then
add the web packages:

```bash
conda env create -f model/environment.yml
conda activate misinfo
pip install -r backend/requirements.txt
```

### 3. Optional: GPU for the evidence check's verdicts

The evidence check's LLM (Qwen2.5-1.5B-Instruct) only runs on an **NVIDIA GPU** (it uses about 1.5 GB of video
memory in 4-bit form). On CPU it would need about 7 GB of RAM, so without a GPU `/verify` returns the matching
passages only. To use the GPU, install the CUDA build of PyTorch and `bitsandbytes`, preferably in a copy of the
environment so the working one stays untouched:

```bash
conda create --name misinfo-gpu --clone misinfo
conda activate misinfo-gpu
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132 --force-reinstall --no-deps
pip install bitsandbytes
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```

The back end switches the LLM on by itself when PyTorch can see a GPU. To force a mode, set `LOAD_REMOTE_QWEN`
to `1` (on) or `0` (off) in the terminal before starting the server. The first start with the LLM downloads
Qwen (about 3 GB) to the Hugging Face cache.

### 4. Run the back end

```bash
cd backend
python -m uvicorn main:app --port 8001
```

Add `--reload --reload-dir . --reload-dir ../rag` while editing code, so the server restarts when a file is
saved. `python -m uvicorn` (rather than plain `uvicorn`) makes sure the active environment's Python is used,
which matters in a cloned environment.

Loading everything takes from a few seconds (CPU) to a few minutes (first GPU start). Wait for `Application startup complete`, then open
**http://localhost:8001/docs** to see every endpoint and try it (Swagger UI); `http://localhost:8001/redoc`
shows the same documentation read-only.

- The **first** start-up downloads EasyOCR's model files (about 100 MB, to `.EasyOCR` in your user folder) and the
  search model `all-MiniLM-L6-v2` (about 90 MB, to the Hugging Face cache), so it needs internet and takes longer;
  later start-ups use the saved copies.
- `GET /health` shows what is loaded: `llm_loaded` is `true` when `/verify` gives verdicts, and `llm_device` says
  where the LLM runs (`cuda` for the GPU).
- Prediction history and user accounts are saved in `backend/history.db`, a single SQLite file created on first
  start-up. No database server is needed. Passwords are stored only as salted scrypt hashes. Do not share or
  submit `history.db`: it holds the accounts and their checks.
- The website does not call this API from the browser: its Node API (`frontend/server.mjs`) calls it server to
  server, so CORS does not apply. CORS only allows `http://localhost:3000` for direct browser calls.

### 5. Run the front end

With the `misinfo` environment active:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. `npm run dev` starts the FastAPI back end itself (port 8001), the Node API
(port 8000) and Vite (port 5173), so stop the back end from step 4 first, or keep it running and set
`MODEL_API_URL=http://127.0.0.1:8001` before `npm run dev`. Details, features and the route map are in
[frontend/README.md](frontend/README.md).

"Sign in" in the header opens a dialog to sign in or create an account (username 3–32 letters, digits, `.`, `-`
or `_`; password at least 8 characters). A sign-in lasts 8 hours. Set `AUTH_SECRET` in `frontend/.env` (any long
random text) to keep users signed in when the server restarts; without it, everyone is signed out at each restart.

### 6. Run the tests

```bash
cd backend
python -m pytest
cd ../frontend
npm test
```

The tests use a temporary database, a fake model, a fake OCR reader, a fake RAG and fake websites, so they run
in a few seconds, work offline and never touch `history.db`. Add `-v` to see each test's name and result, or run
one file with `python -m pytest tests/test_api.py -v`.

### 7. Rebuild the evidence index (only after changing the documents)

Put PDFs in `rag/docs_pdf/`, then from `rag/`:

```bash
python -m rag_system.ingest
```

---

## API

All requests and responses are JSON. Every error has the same shape:

```json
{"error": "INVALID_INPUT", "detail": "Text must contain at least 5 words."}
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Is the server up and the model loaded? |
| GET | `/models` | Model types, modes and areas for the menus |
| POST | `/predict` | Classify one text; saved to history unless `"save": false` |
| POST | `/extract/url` | Download a news article from a link and return its text |
| POST | `/extract/image` | Read the text in an uploaded image (OCR) |
| POST | `/verify` | Check a claim against the trusted documents (evidence + LLM verdict when available) |
| GET | `/history` | Past checks, newest first (filters: `limit`, `label`, `model_type`, `username`, `session_id`) |
| GET | `/history/{item_id}` | One past check in full |
| DELETE | `/history/{item_id}` | Remove one past check (with `username`: only if it is that user's) |
| DELETE | `/history` | Clear all history, or only one user's and/or one session's (`username`, `session_id`) |
| POST | `/users` | Create an account (`username`, `password`) |
| POST | `/users/login` | Check a username and password; returns the username as registered |
| GET | `/model-info` | Test scores of the final model and each expert |
| GET | `/topics` | Topic names per area (filter: `area`) |

Example `POST /predict` body:

```json
{"text": "Drinking bleach cures the flu and protects you from every virus.", "model_type": "distilbert", "mode": "auto"}
```

- `model_type`: `distilbert` (default), `logreg`, `complementnb`, `linearsvm`, `lightgbm`
- `mode`: `auto` (default) or `manual`; manual also needs `area`: `liar`, `welfake`, `covid` or `fakenewsnet`
- `save`: `true` (default) or `false` (return the result without storing it); `username` and `session_id` are
  stored with the check (the website's Node API sets them for signed-in users)
- Text rules: at least 5 words, at most 5,000 characters, English only

Example `POST /extract/url` body:

```json
{"url": "https://www.example.com/news/some-article"}
```

`POST /extract/image` takes a file upload (`multipart/form-data`) in a field named `file`: PNG, JPEG or WebP, up
to 5 MB. Both extract endpoints return the text for the user to review:

```json
{"filename": "screenshot.png", "text": "Nvidia CEO Jensen Huang told the Senate ...", "truncated": false}
```

`/extract/url` returns `url`, `final_url`, `title`, `site` and `date` instead of `filename`. `truncated` is `true`
when the text was cut to the 5,000-character limit.

Example `POST /verify` body and response (same text rules as `/predict`):

```json
{"text": "Drinking warm water with lemon and baking soda every morning can kill the coronavirus."}
```

```json
{
  "text": "Drinking warm water with lemon and baking soda every morning can kill the coronavirus.",
  "verdict": "fake_news",
  "reasoning": "The reference context states that ... there is zero scientific evidence ...",
  "evidence": [{"source": "verified_factcheck_reference_compendium.pdf", "page": 5, "distance": 0.3985,
                "text": "Mythbuster: Lemon, Warm Water, and Baking Soda DO NOT Cure Cancer or COVID-19 ..."}],
  "best_distance": 0.3985,
  "llm_used": true
}
```

- `verdict`: `real_news`, `fake_news`, `unverified` (no close enough passage, or the documents do not settle it),
  or `null` when the LLM is off (evidence only)
- `evidence`: the closest passages (source PDF, page, text); `distance` is 0 for the same meaning, 1 for
  unrelated, and passages over 0.60 are not used

| Status | `error` | When |
|---|---|---|
| 422 | `INVALID_INPUT` | Missing or wrong field, text too short or long, not English, invalid model type, mode or area |
| 422 | `INVALID_URL` | Not http(s), unknown website, or a local/private network address |
| 422 | `NO_TEXT_FOUND` | The page or image has fewer than 5 readable words |
| 422 | `OUT_OF_SCOPE` | `/verify` was given a question or homework (e.g. maths, coding) instead of a news claim |
| 401 | `INVALID_CREDENTIALS` | `/users/login`: wrong username or password (the same message for both) |
| 404 | `NOT_FOUND` | Unknown history id (or another user's) or URL |
| 409 | `USERNAME_TAKEN` | `/users`: the username already exists (in any letter case) |
| 413 | `FILE_TOO_LARGE` | The page is over 10 MB, or the image is over 5 MB or 25 megapixels |
| 415 | `UNSUPPORTED_FILE` | The link is not a web page (e.g. a PDF), or the upload is not a PNG/JPEG/WebP image or is damaged |
| 502 | `FETCH_FAILED` | The website refused the request or returned an error |
| 503 | `MODEL_NOT_READY` | The model or the evidence checker is still loading |
| 504 | `FETCH_TIMEOUT` | The website took longer than 10 seconds |
| 500 | `SERVER_ERROR` | Anything unexpected (details in the server terminal) |

---

## Limitations

- The model detects **misleading writing patterns**, not false facts; a well-written false claim can be
  labelled reliable, and an unusual true one misleading.
- English only, and best on text similar to the four training datasets (2016–2020 politics, news, COVID-19,
  celebrity news). Topics come from those datasets too, so newer subjects get the nearest old topic or
  "No clear topic".
- The link feature checks the **article's text**, not whether the website is trustworthy. Sites with
  paywalls, logins, bot protection or JavaScript-only pages cannot be read; paste the text instead.
- OCR works best on clear screenshots of printed text. Handwriting, stylised fonts, blurry photos and text over
  busy backgrounds read poorly, and small slips (a missing apostrophe or word) are normal, so the user should
  review the text before checking it.
- Only DistilBERT in auto mode gives a calibrated score; the other model types and manual mode return raw
  model scores (shown by `"calibrated": false`).
- The evidence check only knows what its six documents cover (mainly COVID-19 myths, climate change,
  AI-generated media and misinformation in general); anything else is `unverified`. Its verdicts come from a small
  LLM: on 9 test claims with evidence it was right 8 times, so the passages are shown for the user to check.
- LLM verdicts need an NVIDIA GPU; without one, `/verify` shows the passages only.
- Sign-in is for a local install: the FastAPI back end (port 8001) trusts the `username` that the website's Node
  API sends, and has no sign-in of its own. Signing out ends the session in the browser; there is no password reset.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not import module "main"` | Run the server from inside `backend/`, and check the file is `main.py` (not `main.py.txt`) |
| `No module named 'misinfo_utils'` | `backend/` and `model/` must stay side by side in this repository |
| `[WinError 127] ... shm.dll` when starting | Keep `import torch` as the first import in `main.py` (after the `MKL_THREADING_LAYER` line) |
| `OMP: Error #15: Initializing libomp.dll, but found libiomp5md.dll already initialized` | Two copies of OpenMP (from conda's NumPy/MKL and pip's PyTorch). `main.py` sets `MKL_THREADING_LAYER=SEQUENTIAL` before importing torch; keep those lines at the top. Do not use `KMP_DUPLICATE_LIB_OK=TRUE`: it can give wrong results |
| First start-up fails while downloading EasyOCR | The first start needs internet to download the OCR model; connect and start again |
| `UserWarning: ... pin_memory ...` or `... quantize_per_tensor ... deprecated` | Harmless EasyOCR warnings (EasyOCR runs on the CPU) |
| `Form data requires "python-multipart"` | `pip install -r backend/requirements.txt` (image upload needs `python-multipart`) |
| Server log shows `envs\misinfo\...` paths in the GPU environment, or `/health` shows `"llm_loaded": false` on a GPU computer | Start the server with `python -m uvicorn ...`: the plain `uvicorn` launcher copied by `conda create --clone` still points to the original environment's Python |
| `/verify` returns `"verdict": null` | The LLM is off: no GPU was found, or `LOAD_REMOTE_QWEN` is `0`. Check `torch.cuda.is_available()` in the active environment |
| `W... triton not found` in the log | Harmless on Windows (an optional GPU speed-up tool) |
| Model files are a few hundred bytes / loading fails | Git LFS was not installed before cloning: `git lfs install`, then `git lfs pull` |
| Browser or script: `ERR_CONNECTION_REFUSED` / `actively refused it` | The back end is not running or still loading; wait for `Application startup complete` (a few minutes on the first GPU start). If `/docs` works but the page cannot connect, start it with `--host localhost` |
| Browser: `blocked by CORS policy` | Open the front end at exactly `http://localhost:3000` |
| `"11: JSON decode error"` in Swagger | The request body is not valid JSON: use straight double quotes and no raw line breaks inside the text |
| `FETCH_FAILED` (HTTP 401/403) for a link | The website blocks automated access; try another site or paste the text |
