# Misinformation Detector — Web Application

A web application that checks whether a news text or claim *looks* reliable or misleading. A React front end
sends the text to a FastAPI back end, which runs the AI model from Assignment 2 and returns the result:
a label with a calibrated score, the kind of text it resembles, its topic, and every expert model's score.

The model itself is trained in a separate repository,
[Misinformation-Detection-Model](https://github.com/dungbanfifai/Misinformation-Detection-Model).
This repository holds only the web application, and loads the trained model from that repository.

> The model judges wording and writing style, not facts, and is only reliable for text similar to its four
> training datasets (political statements, news articles, COVID-19 posts, celebrity/social news). English only.

---

## Project layout

```text
misinfo-web/
├── backend/                 FastAPI server
│   ├── main.py              start-up (loads the model once), routes, error handling
│   ├── validation.py        text checks: 5+ words, at most 5,000 characters, English only
│   ├── history.py           prediction history in SQLite (history.db, created automatically)
│   └── requirements.txt     Python packages
├── frontend/                React app (Create React App) — not added yet
└── README.md
```

---

## Back end: set up and run

### 1. Get the model

The back end needs the trained model files (about 1.8 GB, stored with Git LFS). Install
[Git LFS](https://git-lfs.com) **before** cloning, otherwise you get small placeholder files instead of the models:

```bash
git lfs install
git clone https://github.com/dungbanfifai/Misinformation-Detection-Model.git
```

### 2. Python environment

Use the model repository's conda environment (it already has PyTorch, Transformers, scikit-learn and LightGBM),
then add the web packages:

```bash
conda activate misinfo
pip install -r backend/requirements.txt
```

### 3. Tell the back end where the model is

By default the back end looks for the model code in `D:\Misinformation_Detection_Model\src`. If your copy is
somewhere else, set `MODEL_SRC` to its `src` folder before starting:

```powershell
# Windows PowerShell
$env:MODEL_SRC = "C:\path\to\Misinformation-Detection-Model\src"
```

```bash
# macOS / Linux
export MODEL_SRC=/path/to/Misinformation-Detection-Model/src
```

### 4. Start the server

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Loading the model takes a few seconds on CPU. Wait for `Application startup complete`, then open
**http://localhost:8000/docs** to see every endpoint and try them (Swagger UI). `http://localhost:8000/redoc`
shows the same documentation as a read-only page.

The history database (`backend/history.db`) is a single SQLite file created on first start-up; no database
server needs to be installed.

### Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `MODEL_SRC` | `D:\Misinformation_Detection_Model\src` | The model repository's `src` folder |
| `ALLOWED_ORIGINS` | `http://localhost:3000` | Web pages allowed to call the API (CORS); several separated by commas |

---

## API

All requests and responses are JSON. Every error has the same shape:

```json
{"error": "INVALID_INPUT", "detail": "Text must contain at least 5 words."}
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Is the server up and the model loaded? |
| GET | `/models` | Model types, modes and areas for the front end's menus |
| POST | `/predict` | Classify one text; the result is saved to history |
| GET | `/history` | Past predictions, newest first (`limit`, `label`, `model_type` filters) |
| GET | `/history/{item_id}` | One past prediction in full |
| DELETE | `/history/{item_id}` | Remove one past prediction |
| DELETE | `/history` | Clear all history |
| GET | `/model-info` | Test scores of the final model and each expert, for the performance chart |
| GET | `/topics` | Topic names per area (`area` filter) |

Example request to `POST /predict`:

```json
{"text": "Drinking bleach cures the flu and protects you from every virus.", "model_type": "distilbert", "mode": "auto"}
```

- `model_type`: `distilbert` (recommended, calibrated in auto mode), `logreg`, `complementnb`, `linearsvm`, `lightgbm`
- `mode`: `auto` (the model detects the kind of text) or `manual` (also send `area`: `liar`, `welfake`, `covid` or
  `fakenewsnet`)

| Status | `error` | When |
|---|---|---|
| 422 | `INVALID_INPUT` | Missing or wrong field, text too short or long, not English, invalid model type, mode or area |
| 404 | `NOT_FOUND` | Unknown history id or URL |
| 503 | `MODEL_NOT_READY` | The model is still loading |
| 500 | `SERVER_ERROR` | Anything unexpected (details are in the server's terminal) |

Full request and response fields are in the team's API specification and on the `/docs` page.

---

## Front end

Not added yet. It will be a Create React App project in `frontend/`, running on `http://localhost:3000`
(the address the back end allows by default). Run the back end and the front end in two separate terminals.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not import module "main"` | Run `uvicorn` from inside `backend/`, and check the file is called `main.py` (not `main.py.txt`) |
| `No module named 'misinfo_utils'` | `MODEL_SRC` does not point to the model repository's `src` folder |
| `[WinError 127] ... shm.dll` when starting | Keep `import torch` as the first import in `main.py` |
| Model files are a few hundred bytes / loading fails | Git LFS was not installed before cloning the model repository: `git lfs install`, then `git lfs pull` in that repository |
| Browser: `ERR_CONNECTION_REFUSED` | The back end is not running or still loading; wait for `Application startup complete` |
| Browser: `blocked by CORS policy` | Open the front end at exactly `http://localhost:3000`, or add its address to `ALLOWED_ORIGINS` |
| `GET /favicon.ico 404` in the log | Harmless: the browser asking for a tab icon |