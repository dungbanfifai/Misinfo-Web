"""
misinfo_utils.py — shared code for the misinformation detection pipeline.


Used by every notebook, on Kaggle and locally:
  * Kaggle: upload this file as a Utility Script named "misinfo_utils" and attach it
    to each notebook (File -> Add utility script). Then `import misinfo_utils` works.
  * Local:  keep it in  <project>/src/  . Each notebook adds that folder to sys.path.

Contents
  1. Paths      setup(), find_file()           -> same code works on Kaggle and locally
  2. Constants  label conventions, LIAR score map
  3. Cleaning   clean_text(), dedup_key()
  4. Stage 1    make_row_ids(), clean_and_deduplicate(), save_clean_dataset()
  5. Stage 2+   read_csv(), save_csv(), split_three_ways(), file-name helpers
  6. Plots      plot_label_counts()
  7. Stage 4    style_features(), FeatureBuilder, feature file helpers
  8. Stage 5    model names, train_classic_for_all(), prediction files, DistilBERT helpers
  9. Metrics    clf_scores(), reg_scores(), mean_dataset_f1()
 10. Final      router, calibration, FinalModel: loads the chosen experts + combiner and predicts any text
 11. Website    ModelHub: any model type (auto/manual area) + topic of a text, loaded on first use
"""

import os
import re
import html
import random
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# =============================================================================
# 1. PATHS
# =============================================================================

# Each stage writes into its own folder locally (on Kaggle everything goes to /kaggle/working).
STAGE_FOLDERS = {
    "01": "01_preprocess", "02": "02_split", "03": "03_eda", "04": "04_features",
    "05": "05_models", "06": "06_ensemble", "07": "07_evaluation",
}

PATHS = {}   # filled by setup(); used by find_file()


def is_kaggle():
    """True when running inside a Kaggle notebook (MISINFO_ENV can force either mode for testing)."""
    forced = os.environ.get("MISINFO_ENV", "").lower()
    if forced in ("kaggle", "local"):
        return forced == "kaggle"
    return os.path.isdir("/kaggle/input")


def find_project_dir():
    """Local project folder = the folder that contains src/misinfo_utils.py."""
    if os.environ.get("MISINFO_PROJECT_DIR"):
        return Path(os.environ["MISINFO_PROJECT_DIR"]).resolve()
    return Path(__file__).resolve().parent.parent


def setup(stage, seed=SEED):
    """
    Call once at the top of every notebook, e.g. paths = setup("01a").
    Returns a dict with:
      env        "kaggle" or "local"
      read_dirs  folders searched (recursively) for input files
      write_dir  where this notebook saves its outputs
      fig_dir    write_dir/figures (created only when a figure is saved)
    """
    stage_key = str(stage)[:2]
    if stage_key not in STAGE_FOLDERS:
        raise ValueError(f"Unknown stage {stage!r}; expected one starting with {list(STAGE_FOLDERS)}")

    if is_kaggle():
        env = "kaggle"
        read_dirs = [Path(os.environ.get("MISINFO_INPUT_DIR", "/kaggle/input"))]
        write_dir = Path(os.environ.get("MISINFO_OUTPUT_DIR", "/kaggle/working"))
    else:
        env = "local"
        project = find_project_dir()
        read_dirs = [project / "data" / "raw", project / "outputs"]
        write_dir = project / "outputs" / STAGE_FOLDERS[stage_key]

    fig_dir = write_dir / "figures"
    write_dir.mkdir(parents=True, exist_ok=True)

    PATHS.clear()
    PATHS.update({"env": env, "stage": str(stage), "read_dirs": read_dirs,
                  "write_dir": write_dir, "fig_dir": fig_dir})
    set_seed(seed)

    print(f"misinfo_utils | stage {stage} | running on {env}")
    print("  read from :", ", ".join(str(d) for d in read_dirs))
    print("  write to  :", write_dir)
    return PATHS


def set_seed(seed=SEED):
    """Same random numbers on every run."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def list_input_files():
    """Every file under the read folders (useful to check inputs are attached)."""
    if not PATHS:
        raise RuntimeError("Call setup(...) first.")
    found = []
    for d in PATHS["read_dirs"]:
        if d.exists():
            found += [p for p in d.rglob("*") if p.is_file()]
    return sorted(found)


def find_file(*names, required=True):
    """
    Find an input file by NAME anywhere under the read folders, e.g. find_file("train.tsv").
    Several names = alternatives. Warns if the same name exists in more than one place,
    because then it is ambiguous which one is used.
    """
    wanted = {n.lower() for n in names}
    matches = [p for p in list_input_files() if p.name.lower() in wanted]
    if not matches:
        if required:
            raise FileNotFoundError(
                f"Could not find {names} under {[str(d) for d in PATHS['read_dirs']]}. "
                "On Kaggle: is the dataset/notebook added as an input? "
                "Locally: is the file in data/raw/ (or produced by an earlier stage)?")
        return None
    if len(matches) > 1:
        print(f"WARNING: {len(matches)} files named {matches[0].name}; using {matches[0]}")
    return matches[0]


def find_dir(name, required=True):
    """Like find_file, but for a FOLDER (e.g. a saved DistilBERT model)."""
    matches = []
    for d in PATHS["read_dirs"]:
        if d.exists():
            matches += [p for p in d.rglob(name) if p.is_dir()]
    if not matches:
        if required:
            raise FileNotFoundError(f"Could not find folder {name!r} under the read folders.")
        return None
    return sorted(matches)[0]


def output_path(filename, figure=False, subfolder=None):
    """Full path for a file this notebook writes (optionally inside a subfolder)."""
    folder = PATHS["fig_dir"] if figure else PATHS["write_dir"]
    if subfolder:
        folder = folder / subfolder
    folder.mkdir(parents=True, exist_ok=True)
    return folder / filename


# =============================================================================
# 2. CONSTANTS
# =============================================================================

LABEL_NAMES = {0: "reliable", 1: "misleading"}      # same convention in every dataset
DATASETS = ["liar", "welfake", "covid", "fakenewsnet"]
SPLITS = ["train", "val", "test"]

# LIAR six ratings -> 0-5 truthfulness score (regression target)
LIAR_SCORE = {"pants-fire": 0, "false": 1, "barely-true": 2,
              "half-true": 3, "mostly-true": 4, "true": 5}
SCORE_NAMES = {v: k for k, v in LIAR_SCORE.items()}
LIAR_HALF_TRUE_SCORE = 3   # kept for regression, excluded from classification

# Columns every <dataset>_cleaned.csv has, in this order (same schema for all four datasets)
CLEAN_COLUMNS = ["row_id", "text", "label", "score", "source_dataset", "sub_source",
                 "n_words", "had_url"]


# =============================================================================
# 3. TEXT CLEANING
# =============================================================================

URL_RE = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+|\b\S+\.(?:com|org|net|co)/\S*)", re.I)
HTML_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
HASHTAG_RE = re.compile(r"#\w+")
MENTION_RE = re.compile(r"@\w+")

# Phrases that reveal WHO published a text rather than WHAT it says.
# Removing them stops the models learning "Reuters = reliable" etc.
SOURCE_GIVEAWAYS = [
    r"^[^\n]{0,120}?\(Reuters\)\s*[-–—]\s*",    # "WASHINGTON (Reuters) - "
    r"\(Reuters\)",
    r"Reuters",
    r"\b21st Century Wire\b",
    r"\bFeatured image via\b[^\n.]*",
    r"\b(?:Photo|Image) (?:by|via|credit:?)\b[^\n.]*",
    r"\bGetty Images\b",
    r"tmsnrt\.rs\S*",          # Reuters short links, e.g. tmsnrt.rs/2abc
    r"21WIRE",                 # 21st Century Wire's short name
    r"Wikimedia Commons",      # image credit
    r"HollywoodLife",          # gossip site name
]
SOURCE_RE = [re.compile(p, re.I) for p in SOURCE_GIVEAWAYS]


def clean_text(text):
    """Remove HTML, links, hashtags, @mentions and source giveaways; tidy spaces.
    Case and stopwords are kept: TF-IDF lowercases itself and BERT needs the original text."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)            # &amp; -> &
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    for pattern in SOURCE_RE:
        text = pattern.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def dedup_key(text):
    """Lowercase letters and digits only, so near-identical copies count as duplicates."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def has_url(series):
    """True for texts containing a link (check BEFORE cleaning, which removes links)."""
    return series.astype(str).str.contains(r"https?://|www\.", regex=True)


# =============================================================================
# 4. PREPROCESSING STEPS SHARED BY THE FOUR DATASETS
# =============================================================================

def make_row_ids(n, dataset):
    """Stable IDs from the row's position in the RAW data, e.g. liar_000123."""
    return [f"{dataset}_{i:06d}" for i in range(n)]


def clean_and_deduplicate(df, min_words, target_col="label"):
    """
    Shared cleaning for one dataset. `df` needs: row_id, text, <target_col>.
    Steps (rows counted after each, for the report):
      1. drop rows with no target           (e.g. a rating not in the label map)
      2. clean the text, drop empty texts
      3. drop texts shorter than min_words
      4. drop texts that appear with DIFFERENT targets (label noise: all copies removed)
      5. drop exact/near duplicates (keep the first)
    target_col = "label" for most datasets, "score" for LIAR (so statements rated
    differently in different copies are removed).
    Returns (clean_df, log_dict).
    """
    log = {"loaded": len(df)}
    df = df.copy()

    df = df.dropna(subset=[target_col])
    log["after_missing_target"] = len(df)

    df["had_url"] = has_url(df["text"])
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    log["after_empty_text"] = len(df)

    df["n_words"] = df["text"].str.split().str.len()
    df = df[df["n_words"] >= min_words]
    log["after_min_length"] = len(df)

    df["key"] = df["text"].map(dedup_key)
    n_targets = df.groupby("key")[target_col].nunique()
    conflicting = set(n_targets[n_targets > 1].index)
    df = df[~df["key"].isin(conflicting)]
    log["after_conflict_removal"] = len(df)

    df = df.drop_duplicates("key", keep="first").drop(columns="key")
    log["after_dedup"] = len(df)
    return df, log


def to_clean_schema(df, dataset, sub_source=None):
    """Put the columns in the shared order; fill the ones a dataset does not have."""
    out = df.copy()
    out["source_dataset"] = dataset
    if "sub_source" not in out.columns:
        out["sub_source"] = sub_source or dataset
    if "score" not in out.columns:
        out["score"] = pd.NA
    out["label"] = out["label"].astype("Int64")      # whole numbers; empty allowed (LIAR half-true)
    out["score"] = out["score"].astype("Int64")
    return out[CLEAN_COLUMNS].reset_index(drop=True)


def save_clean_dataset(df, dataset):
    """Write <dataset>_cleaned.csv (the only file Stage 1 saves); check the schema first."""
    missing = [c for c in CLEAN_COLUMNS if c not in df.columns]
    assert not missing, f"missing columns: {missing}"
    assert df["row_id"].is_unique, "row_id must be unique"
    assert df["text"].str.len().gt(0).all(), "empty texts left"
    labels = set(df["label"].dropna().unique())
    assert labels <= {0, 1}, f"labels must be 0/1, found {labels}"

    data_path = output_path(f"{dataset}_cleaned.csv")
    df.to_csv(data_path, index=False)
    print(f"Saved {len(df):,} rows -> {data_path}")
    return data_path


# =============================================================================
# 5. FILES AND SPLITS (Stage 2 onwards)
# =============================================================================

def cleaned_file(dataset):
    """Stage 1 output name, e.g. liar_cleaned.csv"""
    return f"{dataset}_cleaned.csv"


def split_file(dataset, split):
    """Stage 2 classification split, e.g. covid_train.csv"""
    return f"{dataset}_{split}.csv"


def reg_split_file(split):
    """Stage 2 regression split (LIAR, all six ratings), e.g. liar_reg_test.csv"""
    return f"liar_reg_{split}.csv"


def read_csv(filename):
    """Read an input CSV found by name; keeps label/score as whole numbers with empty allowed."""
    df = pd.read_csv(find_file(filename))
    for col in ("label", "score"):
        if col in df.columns:
            df[col] = df[col].astype("Int64")
    return df


def save_csv(df, filename):
    """Write a CSV into this notebook's output folder."""
    path = output_path(filename)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):>7,} rows -> {path.name}")
    return path


def split_three_ways(df, strata, train=0.70, val=0.15, seed=SEED):
    """
    Stratified train / val / test split (default 70 / 15 / 15).
    `strata` = a column (Series) whose proportions are kept in all three parts.
    Returns a dict {"train": df, "val": df, "test": df}.
    """
    from sklearn.model_selection import train_test_split
    test = 1 - train - val
    train_df, rest = train_test_split(df, train_size=train, stratify=strata, random_state=seed)
    val_df, test_df = train_test_split(rest, test_size=test / (val + test),
                                       stratify=strata.loc[rest.index], random_state=seed)
    return {"train": train_df, "val": val_df, "test": test_df}


# =============================================================================
# 6. PLOTS
# =============================================================================

def plot_label_counts(frames, title, filename=None):
    """Side-by-side count plots, e.g. {"raw": raw_df, "clean": clean_df}. Rows without a label are skipped.
    Shown in the notebook; also saved as a figure only if `filename` is given."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 4), squeeze=False)
    for ax, (name, data) in zip(axes[0], frames.items()):
        labelled = data.dropna(subset=["label"]).copy()
        labelled["label_name"] = labelled["label"].astype(int).map(LABEL_NAMES)
        graph = sns.countplot(data=labelled, x="label_name", order=["reliable", "misleading"],
                              hue="label_name", palette={"reliable": "#4C9F70", "misleading": "#D1495B"},
                              legend=False, ax=ax)
        for container in graph.containers:
            graph.bar_label(container)
        graph.set_title(name)
        graph.set_xlabel("")
        for side in ("top", "right", "left"):
            graph.spines[side].set_visible(False)
    fig.suptitle(title)
    plt.tight_layout()
    if filename:
        path = output_path(filename, figure=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print("Saved figure:", path)
    plt.show()


# =============================================================================
# 7. FEATURES (Stage 4)
# =============================================================================

STYLE_FEATURE_NAMES = ["log_words", "log_chars", "exclamations", "questions", "caps_ratio",
                       "digit_ratio", "allcaps_word_ratio", "quote_ratio"]
FEATURE_KEYS = DATASETS + ["liar_reg"]      # one feature builder per dataset + one for LIAR regression


def style_features(texts):
    """8 numbers per text describing its writing style (not its words)."""
    rows = []
    for t in texts:
        n_chars = max(len(t), 1)
        words = t.split()
        letters = [c for c in t if c.isalpha()]
        rows.append([
            np.log1p(len(words)),                                                 # length in words
            np.log1p(n_chars),                                                    # length in characters
            t.count("!"),
            t.count("?"),
            sum(c.isupper() for c in letters) / max(len(letters), 1),             # capital-letter ratio
            sum(c.isdigit() for c in t) / n_chars,                                # digit ratio
            sum(w.isupper() and len(w) > 1 for w in words) / max(len(words), 1),  # ALL-CAPS words
            t.count('"') / n_chars,                                               # quotation marks
        ])
    return np.array(rows, dtype=float)


class FeatureBuilder:
    """
    Turns text into vectors. Fitted on ONE training part only, then used for any text.
      sparse(texts) -> TF-IDF vectors (one column per word / word pair)      for LogReg, NB, SVM, Ridge
      dense(texts)  -> 300 SVD numbers + 8 style numbers per text            for LightGBM, clustering
    """
    def __init__(self, svd_dims=300, max_features=200_000, seed=SEED):
        self.svd_dims, self.max_features, self.seed = svd_dims, max_features, seed

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import StandardScaler
        texts = list(texts)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                                     max_features=self.max_features)
        X = self.tfidf.fit_transform(texts)
        dims = max(2, min(self.svd_dims, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=self.seed).fit(X)
        self.scaler = StandardScaler().fit(style_features(texts))
        return self

    @property
    def n_svd(self):
        return self.svd.n_components

    def sparse(self, texts):
        return self.tfidf.transform(list(texts))

    def dense(self, texts, X_sparse=None):
        texts = list(texts)
        X_sparse = self.sparse(texts) if X_sparse is None else X_sparse
        return np.hstack([self.svd.transform(X_sparse), self.scaler.transform(style_features(texts))])


def builder_file(key):
    return f"features__{key}.joblib"


def tfidf_file(key, split):
    return f"X_tfidf__{key}__{split}.npz"


def dense_file(key, split):
    return f"X_dense__{key}__{split}.npy"


def load_builder(key):
    import joblib
    return joblib.load(find_file(builder_file(key)))


def load_tfidf(key, split):
    from scipy import sparse
    return sparse.load_npz(find_file(tfidf_file(key, split)))


def load_dense(key, split):
    return np.load(find_file(dense_file(key, split)))


def load_split(key, split):
    """Stage 2 rows for a dataset (or 'liar_reg') and split, in the same order as the feature matrices."""
    return read_csv(reg_split_file(split) if key == "liar_reg" else split_file(key, split))


# =============================================================================
# 8. MODELS AND PREDICTIONS (Stage 5)
# =============================================================================

CLF_MODELS = ["logreg", "complementnb", "linearsvm", "lightgbm", "distilbert"]
REG_MODELS = ["dummy_reg", "ridge_reg", "lightgbm_reg"]
MODEL_NAMES = {"logreg": "Logistic Regression", "complementnb": "Complement NB",
               "linearsvm": "Linear SVM", "lightgbm": "LightGBM", "distilbert": "DistilBERT",
               "dummy_reg": "Dummy (mean)", "ridge_reg": "Ridge", "lightgbm_reg": "LightGBM regressor",
               "average_reg": "Average (Ridge + LightGBM)"}
SPARSE_MODELS = {"logreg", "complementnb", "linearsvm", "dummy_reg", "ridge_reg"}   # use TF-IDF; others use dense


def checkpoint_file(model, trained_on):
    """e.g. linearsvm__covid.joblib"""
    return f"{model}__{trained_on}.joblib"


def bert_dir_name(trained_on):
    return f"distilbert__{trained_on}"


def pred_file(model, trained_on):
    """One file per checkpoint with its predictions on every dataset's val and test parts."""
    return f"pred__{model}__{trained_on}.csv"


def features_for(model, builder, texts):
    """The vectors a model expects: TF-IDF for SPARSE_MODELS, dense SVD + style for the rest."""
    return builder.sparse(texts) if model in SPARSE_MODELS else builder.dense(texts)


def prob_misleading(model, fitted, builder, texts):
    """P(misleading) for each text from a fitted classic model."""
    return fitted.predict_proba(features_for(model, builder, texts))[:, 1]


def train_classic_for_all(model, make_model, tune=None, datasets=DATASETS):
    """
    Stage 5 loop for one classic model type:
      for each dataset: fit on its training vectors (from Stage 4), save the checkpoint,
      then predict the val + test parts of ALL four datasets with that dataset's feature builder.
    make_model(params) -> an unfitted model.  tune = (estimator, param_grid) or None.
    Returns (val_f1 table: rows = trained on, columns = validated on, chosen params).
    """
    import time, joblib
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.metrics import f1_score

    texts = {(ds, s): load_split(ds, s) for ds in datasets for s in ("val", "test")}
    table, chosen = {}, {}
    for ds in datasets:
        t0 = time.time()
        builder = load_builder(ds)
        y_train = load_split(ds, "train")["label"].astype(int).values
        X_train = load_tfidf(ds, "train") if model in SPARSE_MODELS else load_dense(ds, "train")

        params = {}
        if tune is not None:
            estimator, grid = tune
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
            search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=cv, n_jobs=-1).fit(X_train, y_train)
            params = search.best_params_
        fitted = make_model(params).fit(X_train, y_train)
        joblib.dump(fitted, output_path(checkpoint_file(model, ds), subfolder=f"classification/{ds}"))
        chosen[ds] = params

        rows = []
        for (other, split), df in texts.items():
            p = prob_misleading(model, fitted, builder, df["text"])
            rows.append(pd.DataFrame({"row_id": df["row_id"], "tested_on": other, "split": split,
                                      "prob_misleading": p}))
        preds = pd.concat(rows, ignore_index=True)
        preds.to_csv(output_path(pred_file(model, ds), subfolder=f"classification/{ds}"), index=False)

        table[ds] = {}
        for other in datasets:
            mask = (preds["tested_on"] == other) & (preds["split"] == "val")
            table[ds][other] = f1_score(texts[(other, "val")]["label"].astype(int),
                                        (preds.loc[mask, "prob_misleading"] >= 0.5).astype(int), average="macro")
        print(f"{model:12s} trained on {ds:12s} {len(y_train):>6,} rows | params {params} | {time.time() - t0:.0f}s")
    val_f1 = pd.DataFrame(table).T.loc[datasets, datasets].round(4)
    val_f1.index.name, val_f1.columns.name = "trained on", "validated on"
    return val_f1, chosen


def load_predictions(model, trained_on, required=True):
    path = find_file(pred_file(model, trained_on), required=required)
    return None if path is None else pd.read_csv(path)


def bert_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_bert(trained_on):
    """Load a fine-tuned DistilBERT checkpoint folder saved by Stage 5."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    folder = find_dir(bert_dir_name(trained_on))
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(bert_device()).eval()
    return tokenizer, model


def bert_prob_misleading(tokenizer, model, texts, max_len=256, batch_size=64):
    """P(misleading) for each text from a DistilBERT checkpoint."""
    import torch
    out = []
    texts = list(texts)
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_len,
                            padding=True, return_tensors="pt").to(model.device)
            out.append(torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


# =============================================================================
# 9. METRICS
# =============================================================================

def clf_scores(y, p, threshold=0.5):
    """Classification metrics from true labels and P(misleading)."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "macro_F1": f1_score(y, pred, average="macro"),
            "ROC_AUC": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def reg_scores(y, p):
    """Regression metrics for the 0-5 score (predictions clipped to 0-5)."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0, 5)
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p), "within_1_level_%": 100 * float(np.mean(np.abs(y - p) <= 1))}


def mean_dataset_f1(y, p, groups, threshold=0.5):
    """Macro F1 per dataset, then averaged, so every dataset counts equally."""
    from sklearn.metrics import f1_score
    y, p, groups = np.asarray(y).astype(int), np.asarray(p), np.asarray(groups)
    return float(np.mean([f1_score(y[groups == g], (p[groups == g] >= threshold).astype(int), average="macro")
                          for g in np.unique(groups)]))


# =============================================================================
# 10. FINAL MODEL (Stages 6-7, and later the website)
# =============================================================================

FINAL_CONFIG = "final_model.json"
ROUTER_FILE = "router.joblib"
CALIBRATOR_FILE = "calibrator.joblib"
UNFAMILIAR_BELOW = 0.6    # router confidence below this = the text looks unlike all four datasets

# What each dataset's texts look like (shown on the website as the "area")
AREA_NAMES = {"liar": "Political statement", "welfake": "News article",
              "covid": "Health / COVID post", "fakenewsnet": "News / social media post"}


def to_logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(p, y, sample_weight=None):
    """Platt scaling: a tiny Logistic Regression that rescales a score so it behaves like a real probability."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1e6, max_iter=1000).fit(to_logit(p), y, sample_weight=sample_weight)


def make_router():
    """
    The router: a classifier whose label is the DATASET a text comes from (not true/false).
    Input = TF-IDF words + the 8 style numbers; output = P(each dataset). Fit it on the
    training parts of all four datasets, with the dataset name as the label.
    """
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.linear_model import LogisticRegression
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=100_000)
    style = make_pipeline(FunctionTransformer(style_features), StandardScaler())
    return make_pipeline(make_union(words, style),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def fit_router(texts, areas):
    """Fit the router (areas = the dataset name of each text) and drop a large unused attribute,
    so router.joblib stays small (TF-IDF otherwise stores every word it threw away)."""
    router = make_router().fit(list(texts), list(areas))
    words = router.steps[0][1].transformer_list[0][1]
    if hasattr(words, "stop_words_"):
        delattr(words, "stop_words_")
    return router


def router_probs(router, texts, order=DATASETS):
    """P(text comes from each dataset), one column per dataset in `order` (texts already cleaned)."""
    R = router.predict_proba(list(texts))
    return R[:, [list(router.classes_).index(ds) for ds in order]]


def route_combine(P, R, mode):
    """
    Combine expert scores P using router probabilities R (same column order).
      "route_hard": use only the expert of the most likely dataset
      "route_soft": weight every expert by how likely the text comes from its dataset
    """
    if mode == "route_hard":
        return P[np.arange(len(P)), R.argmax(axis=1)]
    return (P * R).sum(axis=1)


class FinalModel:
    """
    The website's classifier: one expert per dataset (chosen in Stage 6) + a combiner.
        fm = FinalModel(); fm.predict_proba(["some text", ...]) -> P(misleading) per text
        fm.predict_proba(texts, area="liar")  -> only that dataset's expert (the user chose the area)
        fm.explain(texts)                     -> detected area, router confidence, every expert's score
    Texts are cleaned with clean_text first, exactly as the training data was.
    """
    def __init__(self, bert_max_len=256):
        import json, joblib
        with open(find_file(FINAL_CONFIG)) as f:
            self.config = json.load(f)
        self.experts = self.config["experts"]            # {dataset: model}
        self.order = self.config["order"]                # dataset order of the combiner's inputs
        self.combiner = self.config["combiner"]
        self.bert_max_len = bert_max_len
        self.parts = {}
        for ds, model in self.experts.items():
            if model == "distilbert":
                self.parts[ds] = ("bert", load_bert(ds))
            else:
                self.parts[ds] = ("classic", (joblib.load(find_file(checkpoint_file(model, ds))), load_builder(ds)))
        self.blender = joblib.load(find_file(self.config["blender_file"])) if self.combiner == "blender" else None
        cal_file = self.config.get("calibrator_file")
        self.calibrator = joblib.load(find_file(cal_file)) if cal_file else None
        router_file = self.config.get("router_file")
        self.router = joblib.load(find_file(router_file)) if router_file else None
        self.unfamiliar_below = self.config.get("unfamiliar_below", UNFAMILIAR_BELOW)

    @staticmethod
    def _clean(texts):
        if isinstance(texts, str):                        # one text given without a list
            texts = [texts]
        return [clean_text(t) for t in texts]

    def _expert_probs(self, clean):
        cols = []
        for ds in self.order:
            kind, obj = self.parts[ds]
            if kind == "bert":
                cols.append(bert_prob_misleading(*obj, clean, max_len=self.bert_max_len))
            else:
                fitted, builder = obj
                cols.append(prob_misleading(self.experts[ds], fitted, builder, clean))
        return np.column_stack(cols)

    def expert_probs(self, texts):
        """One column per expert (in self.order): each expert's P(misleading)."""
        return self._expert_probs(self._clean(texts))

    def area_probs(self, texts):
        """One column per dataset (in self.order): how much each text looks like that dataset."""
        if self.router is None:
            raise RuntimeError("No router in final_model.json; rerun Stage 6 with the router cell.")
        return router_probs(self.router, self._clean(texts), self.order)

    def _combine(self, P, clean):
        if self.combiner == "blender":
            p = self.blender.predict_proba(P)[:, 1]
        elif self.combiner == "weighted":
            w = np.array([self.config["weights"][ds] for ds in self.order])
            p = P @ (w / w.sum())
        elif self.combiner in ("route_hard", "route_soft"):
            p = route_combine(P, router_probs(self.router, clean, self.order), self.combiner)
        else:
            p = P.mean(axis=1)                              # soft vote
        if self.calibrator is not None:
            p = self.calibrator.predict_proba(to_logit(p))[:, 1]
        return p

    def predict_proba(self, texts, area=None):
        """
        P(misleading) per text.
        area=None      -> the final model chosen in Stage 6 (calibrated)
        area="liar"... -> only that dataset's expert (its own score; the calibrator is not applied)
        """
        clean = self._clean(texts)
        if area is not None:
            if area not in self.order:
                raise ValueError(f"area must be one of {self.order}, got {area!r}")
            return self._expert_probs(clean)[:, self.order.index(area)]
        return self._combine(self._expert_probs(clean), clean)

    def predict(self, texts, threshold=0.5, area=None):
        return (self.predict_proba(texts, area=area) >= threshold).astype(int)

    def explain(self, texts, area=None):
        """One dict per text, for the website: score, label, detected area, every expert's score."""
        clean = self._clean(texts)
        P = self._expert_probs(clean)
        final = P[:, self.order.index(area)] if area else self._combine(P, clean)
        R = router_probs(self.router, clean, self.order) if self.router is not None else None
        rows = []
        for i in range(len(clean)):
            row = {"prob_misleading": float(final[i]),
                   "label": LABEL_NAMES[int(final[i] >= 0.5)],
                   "used": f"{area} expert (chosen by the user)" if area else f"final model ({self.combiner})",
                   "expert_probs": {ds: float(P[i, j]) for j, ds in enumerate(self.order)}}
            if R is not None:
                best = int(R[i].argmax())
                row.update({"detected_area": self.order[best],
                            "detected_area_name": AREA_NAMES.get(self.order[best], self.order[best]),
                            "area_confidence": float(R[i, best]),
                            "unfamiliar": bool(R[i, best] < self.unfamiliar_below),
                            "area_probs": {ds: float(R[i, j]) for j, ds in enumerate(self.order)}})
            rows.append(row)
        return rows


# =============================================================================
# 11. MODEL HUB (the website's single entry point)
# =============================================================================

CLASSIC_MODELS = ["logreg", "complementnb", "linearsvm", "lightgbm"]
MODEL_TYPES = ["distilbert"] + CLASSIC_MODELS
MODES = ["auto", "manual"]
CLUSTER_NAMES_FILE = "cluster_names.json"
NO_CLEAR_TOPIC = "No clear topic"   # topic shown in auto mode when the text matches no area clearly


class ModelHub:
    """
    Everything the website needs, in one object:
        hub = ModelHub()
        hub.predict(["some text"], model_type="distilbert", mode="auto")
        hub.predict(["some text"], model_type="logreg", mode="manual", area="covid")
        hub.topics(["some text"], areas=["covid"])
    The final DistilBERT model (with router and calibrator) loads at start-up. Classic models,
    feature builders and topic models load the first time they are needed, then stay in memory.
      mode="auto"   -> the router weights the four checkpoints of the chosen model type
      mode="manual" -> only the checkpoint of the chosen area
    Only "distilbert" + "auto" is calibrated (it is the final model chosen in Stage 6).
    In auto mode, an unfamiliar text (router unsure) gets the topic "No clear topic".
    """
    def __init__(self, bert_max_len=256):
        self.final = FinalModel(bert_max_len=bert_max_len)
        self.order = self.final.order
        if self.final.router is None:
            raise RuntimeError("final_model.json has no router; rerun Stage 6 with the router cell.")
        self._builders, self._classic, self._kmeans = {}, {}, {}
        self._cluster_names = None

    # ---------- loading on first use ----------
    def _builder(self, ds):
        if ds not in self._builders:
            self._builders[ds] = load_builder(ds)
        return self._builders[ds]

    def _classic_model(self, model, ds):
        import joblib
        if (model, ds) not in self._classic:
            self._classic[(model, ds)] = joblib.load(find_file(checkpoint_file(model, ds)))
        return self._classic[(model, ds)]

    def _topic_model(self, ds):
        import json, joblib
        if self._cluster_names is None:
            with open(find_file(CLUSTER_NAMES_FILE)) as f:
                self._cluster_names = json.load(f)
        if ds not in self._kmeans:
            self._kmeans[ds] = joblib.load(find_file(checkpoint_file("kmeans", ds)))
        return self._kmeans[ds], self._cluster_names[ds]

    def preload(self, classic=True, topics=True):
        """Load every classic model and topic model now (slower start-up, no wait for the first user)."""
        for ds in self.order:
            if classic or topics:
                self._builder(ds)
            if classic:
                for model in CLASSIC_MODELS:
                    self._classic_model(model, ds)
            if topics:
                self._topic_model(ds)

    # ---------- checks ----------
    def check_request(self, model_type="distilbert", mode="auto", area=None):
        """Raise ValueError with a clear message if the choice is not valid (the API turns it into a 422)."""
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}, got {model_type!r}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "manual" and area not in self.order:
            raise ValueError(f"mode 'manual' needs area, one of {self.order}, got {area!r}")
        if mode == "auto" and area is not None:
            raise ValueError("area is only used with mode 'manual'")

    def available_models(self):
        """What the website's menus can offer."""
        return {"model_types": [{"id": m, "name": MODEL_NAMES[m], "calibrated_in_auto": m == "distilbert"}
                                for m in MODEL_TYPES],
                "modes": MODES,
                "areas": [{"id": ds, "name": AREA_NAMES[ds]} for ds in self.order],
                "default": {"model_type": "distilbert", "mode": "auto"}}

    # ---------- scores ----------
    def _classic_probs(self, model, clean, areas):
        """One column per area in `areas`: that area's checkpoint of `model`."""
        return np.column_stack([prob_misleading(model, self._classic_model(model, ds), self._builder(ds), clean)
                                for ds in areas])

    def topics(self, texts, areas):
        """Topic of each text, using the k-means of the given area (one area per text)."""
        return self._topics(FinalModel._clean(texts), list(areas))

    def _topics(self, clean, areas):
        from sklearn.preprocessing import normalize
        if len(areas) != len(clean) or any(a not in self.order for a in areas):
            raise ValueError(f"give one area per text, each one of {self.order}")
        out = [None] * len(clean)
        for ds in set(areas):
            idx = [i for i, a in enumerate(areas) if a == ds]
            builder = self._builder(ds)
            X = normalize(builder.svd.transform(builder.sparse([clean[i] for i in idx])))   # same vectors as Stage 5 clustering
            kmeans, names = self._topic_model(ds)
            for i, c in zip(idx, kmeans.predict(X)):
                out[i] = {"area": ds, "cluster": int(c), "topic": names.get(str(int(c)), "General / other")}
        return out

    def predict(self, texts, model_type="distilbert", mode="auto", area=None, with_topic=True):
        """One dict per text: label, score, what was used, every checkpoint's score, detected area, topic."""
        self.check_request(model_type, mode, area)
        clean = FinalModel._clean(texts)
        if not clean:
            return []
        R = router_probs(self.final.router, clean, self.order)

        if model_type == "distilbert":
            P = self.final._expert_probs(clean)
        else:
            P = self._classic_probs(model_type, clean, self.order)

        if mode == "manual":
            final = P[:, self.order.index(area)]
        elif model_type == "distilbert":
            final = self.final._combine(P, clean)          # the Stage 6 final model (router + calibrator)
        else:
            final = route_combine(P, R, "route_soft")

        detected = [self.order[j] for j in R.argmax(axis=1)]
        topic_areas = [area] * len(clean) if mode == "manual" else detected
        topics = self._topics(clean, topic_areas) if with_topic else [None] * len(clean)
        if mode == "auto":
            # The router could not tell the area, so a topic from its guessed area's list would likely be wrong
            for i in range(len(clean)):
                if with_topic and R[i].max() < self.final.unfamiliar_below:
                    topics[i] = {"area": detected[i], "cluster": None, "topic": NO_CLEAR_TOPIC}

        rows = []
        for i in range(len(clean)):
            best = int(R[i].argmax())
            rows.append({
                "prob_misleading": float(final[i]),
                "label": LABEL_NAMES[int(final[i] >= 0.5)],
                "model_type": model_type,
                "mode": mode,
                "area_used": area if mode == "manual" else None,
                "calibrated": model_type == "distilbert" and mode == "auto" and self.final.calibrator is not None,
                "expert_probs": {ds: float(P[i, j]) for j, ds in enumerate(self.order)},
                "detected_area": detected[i],
                "detected_area_name": AREA_NAMES[detected[i]],
                "area_confidence": float(R[i, best]),
                "unfamiliar": bool(R[i, best] < self.final.unfamiliar_below),
                "area_probs": {ds: float(R[i, j]) for j, ds in enumerate(self.order)},
                "topic": topics[i],
            })
        return rows

