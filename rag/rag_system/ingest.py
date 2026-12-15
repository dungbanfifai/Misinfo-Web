"""Extract text from docs_pdf/, split into chunks, and index vectors into chroma_vault/."""

from __future__ import annotations

import json
import logging
import pickle
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# =====================================================================
# LOGGING AND CONFIGURATION CONSTANTS
# =====================================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DOCS_PDF_DIR: Path = PROJECT_ROOT / "docs_pdf"
CHROMA_VAULT_DIR: Path = PROJECT_ROOT / "chroma_vault"

CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME: str = "misinfo_knowledge_base"


# =====================================================================
# TEXT SPLITTING UTILITIES
# =====================================================================


class _FallbackRecursiveCharacterTextSplitter:
    """Lightweight recursive text splitter used when langchain-text-splitters is absent."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        separators: List[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if separators is not None:
            self.separators = separators
        else:
            self.separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        if text is None:
            raw_text = ""
        else:
            raw_text = text
        clean = raw_text.strip()
        if not clean:
            return []
        if len(clean) <= self.chunk_size:
            return [clean]

        chunks: List[str] = []
        start = 0
        text_len = len(clean)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                # Break at the nearest paragraph, line, or sentence boundary
                for sep in self.separators:
                    if not sep:
                        continue
                    sep_pos = clean.rfind(sep, start + self.chunk_overlap, end)
                    if sep_pos != -1 and sep_pos > start:
                        end = sep_pos + len(sep)
                        break

            piece = clean[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= text_len:
                break
            start = max(start + 1, end - self.chunk_overlap)

        return chunks


def _get_text_splitter(chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Return a LangChain RecursiveCharacterTextSplitter or the built-in fallback."""
    default_seps = ["\n\n", "\n", ". ", " ", ""]
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=default_seps,
            length_function=len,
        )
    except ImportError:
        pass

    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore

        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=default_seps,
            length_function=len,
        )
    except ImportError:
        return _FallbackRecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=default_seps,
        )


# =====================================================================
# PDF EXTRACTION AND CHUNKING
# =====================================================================


def _extract_pages_from_single_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """Extract page text and metadata from a single PDF using available backends."""
    pages: List[Dict[str, Any]] = []

    # 1. Try LangChain PyPDFLoader
    try:
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        for idx, doc in enumerate(docs):
            if doc.page_content:
                content = doc.page_content.strip()
            else:
                content = ""
            if content:
                page_no = int(doc.metadata.get("page", idx)) + 1
                pages.append(
                    {
                        "text": content,
                        "metadata": {"source": pdf_path.name, "page": page_no},
                    }
                )
        if pages:
            return pages
    except Exception:
        pass

    # 2. Try pypdf
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        for idx, page in enumerate(reader.pages):
            extracted = page.extract_text()
            if extracted:
                content = extracted.strip()
            else:
                content = ""
            if content:
                pages.append(
                    {
                        "text": content,
                        "metadata": {"source": pdf_path.name, "page": idx + 1},
                    }
                )
        if pages:
            return pages
    except Exception:
        pass

    # 3. Try PyMuPDF (fitz)
    try:
        import fitz

        with fitz.open(str(pdf_path)) as doc:
            for idx, page in enumerate(doc):
                extracted = page.get_text("text")
                if extracted:
                    content = extracted.strip()
                else:
                    content = ""
                if content:
                    pages.append(
                        {
                            "text": content,
                            "metadata": {"source": pdf_path.name, "page": idx + 1},
                        }
                    )
        if pages:
            return pages
    except Exception:
        pass

    # 4. Fallback parser for uncompressed PDF 1.4 BT/ET text blocks
    raw_bytes = pdf_path.read_bytes()
    raw_str = raw_bytes.decode("latin-1", errors="ignore")
    bt_blocks = re.findall(r"BT\s*(.*?)\s*ET", raw_str, flags=re.DOTALL)

    for idx, block in enumerate(bt_blocks, start=1):
        lines = re.findall(r"\((.*?)\)\s*Tj", block)
        cleaned_lines: List[str] = []
        for line in lines:
            unescaped = line.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
            cleaned_lines.append(unescaped)

        page_text = "\n".join(cleaned_lines).strip()
        if page_text:
            pages.append(
                {
                    "text": page_text,
                    "metadata": {"source": pdf_path.name, "page": idx},
                }
            )

    return pages


def load_pdf_documents(pdf_dir: Path = DOCS_PDF_DIR) -> List[Dict[str, Any]]:
    """Load all PDF documents from pdf_dir and return a list of page dicts."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_files: List[Path] = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        logger.warning(
            f"No PDF files found in '{pdf_dir}'. "
            "Run `python -m rag_system.download_docs` to populate reference PDFs."
        )
        return []

    raw_pages: List[Dict[str, Any]] = []
    for pdf_path in pdf_files:
        logger.info(f"Reading PDF: {pdf_path.name}")
        try:
            extracted = _extract_pages_from_single_pdf(pdf_path)
            raw_pages.extend(extracted)
        except Exception as exc:
            logger.error(f"Failed to read '{pdf_path.name}': {exc}")

    logger.info(f"Extracted {len(raw_pages)} pages from {len(pdf_files)} PDF files.")
    return raw_pages


def split_documents_into_chunks(
    pages: List[Dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Split extracted pages into overlapping text chunks with unique IDs."""
    if not pages:
        return []

    splitter = _get_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: List[Dict[str, Any]] = []

    for page_item in pages:
        page_text: str = page_item["text"]
        base_meta: Dict[str, Any] = page_item["metadata"]
        split_texts: List[str] = splitter.split_text(page_text)

        for sub_idx, chunk_text in enumerate(split_texts):
            clean_chunk = chunk_text.strip()
            if not clean_chunk:
                continue
            chunk_id = f"{base_meta['source']}_p{base_meta['page']}_c{sub_idx}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": clean_chunk,
                    "metadata": {
                        "source": base_meta["source"],
                        "page": base_meta["page"],
                        "chunk_index": sub_idx,
                    },
                }
            )

    logger.info(
        f"Split into {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap})."
    )
    return chunks


# =====================================================================
# VECTOR INDEXING AND CHROMADB PERSISTENCE
# =====================================================================


def _persist_local_chroma_vault_fallback(
    chunks: List[Dict[str, Any]],
    persist_dir: Path,
    collection_name: str,
    embedding_model_name: str,
) -> int:
    """Persist chunk vectors to SQLite and a pickle index when chromadb is not installed."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = persist_dir / "chroma.sqlite3"
    index_pkl_path = persist_dir / "local_vector_index.pkl"

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for item in chunks:
        ids.append(item["id"])
        documents.append(item["text"])
        metadatas.append(item["metadata"])

    vectorizer = None
    embeddings_matrix: np.ndarray

    try:
        from sentence_transformers import SentenceTransformer

        logger.info(f"Encoding chunks with SentenceTransformer ('{embedding_model_name}')...")
        st_model = SentenceTransformer(embedding_model_name)
        encoded = st_model.encode(documents, normalize_embeddings=True)
        embeddings_matrix = np.asarray(encoded, dtype=np.float32)
        backend_type = "sentence_transformers"
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        logger.info(f"Encoding chunks with L2-normalized TF-IDF for '{collection_name}'...")
        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
        )
        tfidf_mat = vectorizer.fit_transform(documents)
        embeddings_matrix = normalize(tfidf_mat, norm="l2").toarray().astype(np.float32)
        backend_type = "sklearn_l2_cosine"

    # Store chunks in SQLite
    conn = sqlite3.connect(str(sqlite_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chroma_chunks (
                id TEXT PRIMARY KEY,
                collection_name TEXT,
                document TEXT,
                metadata_json TEXT,
                embedding_blob BLOB
            )
            """
        )
        for item_id, doc_text, meta, vec in zip(ids, documents, metadatas, embeddings_matrix):
            cur.execute(
                """
                INSERT OR REPLACE INTO chroma_chunks
                (id, collection_name, document, metadata_json, embedding_blob)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    collection_name,
                    doc_text,
                    json.dumps(meta, ensure_ascii=False),
                    vec.tobytes(),
                ),
            )
        conn.commit()
    finally:
        conn.close()

    # Save pickle index for fast cosine retrieval
    payload = {
        "collection_name": collection_name,
        "embedding_model_name": embedding_model_name,
        "backend_type": backend_type,
        "ids": ids,
        "documents": documents,
        "metadatas": metadatas,
        "embeddings": embeddings_matrix,
        "vectorizer": vectorizer,
    }
    with open(index_pkl_path, "wb") as f:
        pickle.dump(payload, f)

    logger.info(
        f"Saved vector index to '{persist_dir}' ({len(ids)} chunks in '{collection_name}')."
    )
    return len(ids)


def ingest_to_chroma(
    chunks: List[Dict[str, Any]],
    persist_dir: Path = CHROMA_VAULT_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> int:
    """Encode text chunks and store them in ChromaDB at persist_dir."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    if not chunks:
        logger.warning("No chunks to ingest into ChromaDB.")
        return 0

    try:
        import chromadb
        from chromadb.utils import embedding_functions

        logger.info(f"Loading embedding model: '{embedding_model_name}'...")
        sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model_name
        )

        client = chromadb.PersistentClient(path=str(persist_dir))
        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=sentence_transformer_ef,
            metadata={"hnsw:space": "cosine"},
        )

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for item in chunks:
            ids.append(item["id"])
            documents.append(item["text"])
            metadatas.append(item["metadata"])

        batch_size: int = 128
        for start_idx in range(0, len(chunks), batch_size):
            end_idx = start_idx + batch_size
            collection.upsert(
                ids=ids[start_idx:end_idx],
                documents=documents[start_idx:end_idx],
                metadatas=metadatas[start_idx:end_idx],
            )

        total_records = collection.count()
        logger.info(
            f"Ingested vectors into ChromaDB ('{collection_name}': {total_records} chunks)."
        )
        return total_records

    except ImportError:
        return _persist_local_chroma_vault_fallback(
            chunks=chunks,
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
        )


def run_ingestion_pipeline() -> int:
    """Run the full PDF extraction, chunking, and vector ingestion pipeline."""
    logger.info("=== STARTING PDF INGESTION PIPELINE ===")
    pages = load_pdf_documents(DOCS_PDF_DIR)
    chunks = split_documents_into_chunks(
        pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    total_stored = ingest_to_chroma(
        chunks=chunks,
        persist_dir=CHROMA_VAULT_DIR,
        collection_name=COLLECTION_NAME,
        embedding_model_name=EMBEDDING_MODEL_NAME,
    )
    logger.info("=== FINISHED PDF INGESTION PIPELINE ===")
    return total_stored


if __name__ == "__main__":
    try:
        run_ingestion_pipeline()
    except Exception as error:
        logger.critical(f"Ingestion pipeline failed: {error}")
        sys.exit(1)
