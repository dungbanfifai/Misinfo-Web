"""RAG controller: scope guardrail, retrieval from the local vector index, and Qwen reasoning.

verify_news(claim) runs the whole pipeline. There is no web search: without close enough evidence in the
trusted documents (docs_pdf/), the answer is UNVERIFIED and the LLM is not called."""

from __future__ import annotations

import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# =====================================================================
# LOGGING AND SYSTEM CONFIGURATION
# =====================================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CHROMA_VAULT_DIR: Path = PROJECT_ROOT / "chroma_vault"
DEFAULT_LORA_ADAPTER_DIR: Path = PROJECT_ROOT / "checkpoint" / "misinfo_qwen_lora_adapter"

BASE_MODEL_ID: str = os.environ.get("QWEN_BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME: str = "misinfo_knowledge_base"
# Answer when no LLM verdict is available: the matching passages are returned without a verdict
EVIDENCE_ONLY_ANSWER: str = "Evidence only: no verdict. Read the passages from the trusted documents."

DISTANCE_THRESHOLD: float = 0.60   # tuned for all-MiniLM-L6-v2: related claims 0.30-0.52, unrelated 0.71-0.82

# Models loaded once and reused across calls
_MODEL_CACHE: Dict[str, Any] = {
    "model": None,       # Qwen
    "tokenizer": None,   # Qwen's tokenizer
    "loaded": False,     # True once Qwen has been loaded (or skipped)
    "embedder": None,    # the sentence-embedding model used for search
}

# =====================================================================
# STAGE 1: SCOPE GUARDRAIL (OUT-OF-SCOPE QUERY FILTER)
# =====================================================================

OUT_OF_SCOPE_PATTERNS: Dict[str, List[str]] = {
    "Toán học & Giải phương trình": [
        r"\bgiải phương trình\b",
        r"\btính tích phân\b",
        r"\btính đạo hàm\b",
        r"\bma trận\b",
        r"\blượng giác\b",
        r"\bhình học không gian\b",
        r"\b\d+\s*[\+\-\*\/\^]\s*\d+\s*=\s*\??",
        r"\bx\^2\b",
        r"\blim\s*\(",
    ],
    "Địa lý & Kiến thức phổ thông": [
        r"\bthủ đô của\b.*\blà gì\b",
        r"\bdiện tích của\b.*\blà bao nhiêu\b",
        r"\bchâu lục nào lớn nhất\b",
        r"\bsông nào dài nhất\b",
        r"\bđỉnh núi nào cao nhất\b",
    ],
    "Giải bài tập & Lập trình": [
        r"\bgiải bài tập\b",
        r"\blàm hộ bài tập\b",
        r"\bviết code\b",
        r"\bviết chương trình\b",
        r"\bthuật toán quicksort\b",
        r"\bcây nhị phân\b",
        r"\bcode c\+\+\b",
        r"\bcode java\b",
        r"\bcode python\b.*\bbài tập\b",
    ],
}
OUT_OF_SCOPE_PATTERNS_english = {
    "Mathematics & Equations": [
        r"\bgiải phương trình\b", r"\btính tích phân\b", r"\btính đạo hàm\b",
        r"\bsolve equation\b", r"\bcalculate integral\b", r"\bderivative\b",
        r"\b\d+\s*[\+\-\*\/\^]\s*\d+\s*=\s*\??", r"\bx\^2\b",
    ],
    "Geography & General Trivia": [
        r"\bthủ đô của\b.*\blà gì\b", r"\bwhat is the capital of\b",
        r"\bdiện tích của\b", r"\blargest continent\b", r"\blongest river\b",
    ],
    "Homework & Coding": [
        r"\bgiải bài tập\b", r"\bdo my homework\b",
        r"\bviết code\b", r"\bwrite code\b", r"\bquicksort algorithm\b",
        r"\bcode c\+\+\b", r"\bcode python\b",
    ],
}


def check_scope_guardrail(query_text: str) -> Tuple[bool, str]:
    """Validate that the query is a news claim rather than math, trivia, or coding homework."""
    if query_text is None:
        cleaned_query = ""
    else:
        cleaned_query = query_text.strip()

    if not cleaned_query:
        refusal = (
            "Conclusion: [SERVICE REFUSED - EMPTY QUERY]\n"
            "Reason: Please enter a news item or claim to be verified."
        )
        return False, refusal

    lowered_query = cleaned_query.lower()
    all_patterns = {**OUT_OF_SCOPE_PATTERNS, **OUT_OF_SCOPE_PATTERNS_english}
    for category, patterns in all_patterns.items():
        for pattern in patterns:
            if re.search(pattern, lowered_query):
                refusal_msg = (
                    "Conclusion: [SERVICE REFUSED - OUT OF SCOPE]\n"
                    f"Violation Category: {category}\n"
                    "Reason: I am an AI system dedicated to news verification and misinformation "
                    "detection (Misinformation Verification Agent - COS30049). Questions regarding "
                    "Mathematics, general Geography, or homework/programming are outside my scope of service. "
                    "Please provide a social or scientific news claim to verify."
                )
                return False, refusal_msg

    return True, ""


# =====================================================================
# STAGE 2: LOCAL KNOWLEDGE BASE RETRIEVAL (CHROMADB)
# =====================================================================


def _query_chroma_or_local_vault(
    query_text: str,
    top_k: int,
    persist_dir: Path,
    collection_name: str,
    embedding_model_name: str,
) -> Tuple[List[str], List[Dict[str, Any]], List[float]]:
    """Retrieve the top_k closest chunks from ChromaDB or the local pickle vector index."""
    try:
        import chromadb
        from chromadb.utils import embedding_functions

        sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model_name
        )
        client = chromadb.PersistentClient(path=str(persist_dir))
        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=sentence_transformer_ef,
            metadata={"hnsw:space": "cosine"},
        )
        total_docs = collection.count()
        if total_docs > 0:
            n_results = min(top_k, total_docs)
            query_res = collection.query(
                query_texts=[query_text],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
            raw_docs = query_res.get("documents")
            if raw_docs:
                documents = raw_docs[0]
            else:
                documents = []

            raw_metas = query_res.get("metadatas")
            if raw_metas:
                metadatas = raw_metas[0]
            else:
                metadatas = []

            raw_dists = query_res.get("distances")
            distances: List[float] = []
            if raw_dists:
                for d in raw_dists[0]:
                    distances.append(float(d))

            return documents, metadatas, distances
    except ImportError:
        pass

    # Fallback to local pickle vector index
    index_pkl_path = persist_dir / "local_vector_index.pkl"
    if not index_pkl_path.exists():
        return [], [], []

    with open(index_pkl_path, "rb") as f:
        payload = pickle.load(f)

    documents = payload.get("documents", [])
    metadatas = payload.get("metadatas", [])
    embeddings: np.ndarray = payload.get("embeddings")
    backend_type: str = payload.get("backend_type", "sklearn_l2_cosine")
    vectorizer = payload.get("vectorizer")

    if not documents or embeddings is None or len(documents) == 0:
        return [], [], []

    if backend_type == "sentence_transformers":
        from sentence_transformers import SentenceTransformer

        if _MODEL_CACHE.get("embedder") is None:              # load the embedding model once, then reuse it
            _MODEL_CACHE["embedder"] = SentenceTransformer(embedding_model_name)
        encoded = _MODEL_CACHE["embedder"].encode([query_text], normalize_embeddings=True)
        q_vec = np.asarray(encoded, dtype=np.float32)[0]
    else:
        from sklearn.preprocessing import normalize

        q_tfidf = vectorizer.transform([query_text])
        q_vec = normalize(q_tfidf, norm="l2").toarray().astype(np.float32)[0]

    # Cosine distance = 1.0 - cosine similarity
    sims = np.dot(embeddings, q_vec)
    cosine_distances = np.clip(1.0 - sims, 0.0, 1.0)
    limit = min(top_k, len(documents))
    top_indices = np.argsort(cosine_distances)[:limit]

    top_docs: List[str] = []
    top_metas: List[Dict[str, Any]] = []
    top_dists: List[float] = []

    for i in top_indices:
        top_docs.append(documents[i])
        top_metas.append(metadatas[i])
        top_dists.append(float(cosine_distances[i]))

    return top_docs, top_metas, top_dists


def search_local_vector(
    query_text: str,
    top_k: int = 3,
    distance_threshold: float = DISTANCE_THRESHOLD,
    persist_dir: Path = CHROMA_VAULT_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> Dict[str, Any]:
    """Query the local vector store and filter chunks within distance_threshold."""
    result_payload: Dict[str, Any] = {
        "is_relevant": False,
        "best_distance": None,
        "matched_chunks": [],
        "formatted_context": "",
    }

    if not persist_dir.exists():
        logger.warning(
            f"Index folder '{persist_dir}' not found. Answering UNVERIFIED."
        )
        return result_payload

    try:
        documents, metadatas, distances = _query_chroma_or_local_vault(
            query_text=query_text,
            top_k=top_k,
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
        )

        if not documents or not distances:
            logger.info("No records found in ChromaDB.")
            return result_payload

        best_distance = float(min(distances))
        result_payload["best_distance"] = round(best_distance, 4)

        # Keep only chunks whose cosine distance is at or below the threshold
        valid_chunks: List[Dict[str, Any]] = []
        context_lines: List[str] = []

        for doc_text, meta, dist in zip(documents, metadatas, distances):
            dist_val = float(dist)
            if dist_val <= distance_threshold:
                if meta:
                    source_name = meta.get("source", "Local PDF Document")
                    page_num = meta.get("page", "?")
                else:
                    source_name = "Local PDF Document"
                    page_num = "?"

                valid_chunks.append(
                    {
                        "text": doc_text,
                        "source": source_name,
                        "page": page_num,
                        "distance": round(dist_val, 4),
                    }
                )
                context_lines.append(
                    f"- [PDF Source: {source_name}, Page {page_num}, Distance={dist_val:.3f}]: {doc_text}"
                )

        if valid_chunks:
            result_payload["is_relevant"] = True
            result_payload["matched_chunks"] = valid_chunks
            result_payload["formatted_context"] = "\n".join(context_lines)
            logger.info(
                f"Matched {len(valid_chunks)} local chunks "
                f"(best_distance={best_distance:.4f} <= {distance_threshold})."
            )
        else:
            logger.info(
                f"Closest local chunk exceeds threshold "
                f"(best_distance={best_distance:.4f} > {distance_threshold}). "
                "No answer from documents; returning UNVERIFIED."
            )

    except Exception as exc:
        logger.error(f"Error querying local ChromaDB: {exc}")

    return result_payload


# =====================================================================
# STAGE 3: REASONING ENGINE (QWEN-2.5-1.5B, LORA ADAPTER IF PRESENT)
# =====================================================================


def load_qwen_lora_model(
    base_model_id: str = BASE_MODEL_ID,
    adapter_dir: Optional[Path] = DEFAULT_LORA_ADAPTER_DIR,
) -> Tuple[Optional[Any], Optional[Any]]:
    """Load Qwen-2.5-1.5B once: 4-bit on an NVIDIA GPU, float32 on CPU; attach the LoRA adapter if present."""
    if _MODEL_CACHE["loaded"]:
        return _MODEL_CACHE["model"], _MODEL_CACHE["tokenizer"]

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if adapter_dir is not None:
            adapter_path = Path(adapter_dir)
        else:
            adapter_path = DEFAULT_LORA_ADAPTER_DIR

        has_adapter = adapter_path.exists() and (adapter_path / "adapter_config.json").exists()

        # Skip heavy remote model download unless explicitly requested via environment variable
        if not has_adapter and os.environ.get("LOAD_REMOTE_QWEN", "0") != "1":
            logger.info(
                f"LoRA adapter not found at '{adapter_path}'. "
                "LLM switched off: answers show the evidence only (set LOAD_REMOTE_QWEN=1 to use Qwen)."
            )
            _MODEL_CACHE["loaded"] = True
            return None, None

        logger.info(f"Loading tokenizer and base model: {base_model_id}...")

        has_local_tokenizer = has_adapter and (adapter_path / "tokenizer_config.json").exists()
        if has_local_tokenizer:
            tokenizer_source = str(adapter_path)
        else:
            tokenizer_source = base_model_id

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Use 4-bit NF4 quantization when CUDA is available
        if torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            # float32 is much faster on laptop CPUs than bfloat16 but needs about 6-7 GB of RAM.
            # The dtype must be given: without it, Transformers 5 loads the saved bfloat16.
            logger.warning("CUDA not available; loading model on CPU in float32.")
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                device_map="cpu",
                dtype=torch.float32,
                trust_remote_code=True,
            )

        if has_adapter:
            from peft import PeftModel

            logger.info(f"Attaching LoRA adapter from '{adapter_path}'...")
            model = PeftModel.from_pretrained(base_model, str(adapter_path))
        else:
            model = base_model

        model.eval()
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["tokenizer"] = tokenizer
        _MODEL_CACHE["loaded"] = True
        logger.info(f"Loaded {base_model_id} for inference ({model.dtype}).")
        return model, tokenizer

    except Exception as exc:
        logger.warning(
            f"Could not load Qwen ({exc}). Answers will show the evidence only."
        )
        _MODEL_CACHE["loaded"] = True
        return None, None


def _build_chat_messages(query_text: str, context_text: str) -> List[Dict[str, str]]:
    """The verification request in Qwen's chat format: fixed rules (system) + claim and evidence (user)."""
    system_message = (
        "You are a fact-checking assistant. Judge the user's claim using ONLY the reference context. "
        "Answer in English, in exactly this format and nothing else:\n"
        "Verdict: [REAL NEWS] or [FAKE NEWS] or [UNVERIFIED]\n"
        "Reasoning: 2 to 4 sentences, based on the reference context.\n"
        "Use [UNVERIFIED] when the context does not clearly support or contradict the claim."
    )
    user_message = f"Claim: {query_text}\n\nReference context:\n{context_text}"
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def generate_qwen_reasoning(
    query_text: str,
    context_text: str,
    source_type: str,
    max_new_tokens: int = 150,
) -> str:
    """Ask Qwen for a verdict on the claim from the evidence; EVIDENCE_ONLY_ANSWER when the LLM is off or fails."""
    model, tokenizer = load_qwen_lora_model()

    if model is None or tokenizer is None:   # LLM switched off (LOAD_REMOTE_QWEN is not "1"): evidence only
        return EVIDENCE_ONLY_ANSWER

    try:
        import torch

        messages = _build_chat_messages(query_text, context_text)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        raw_inputs = tokenizer(prompt, return_tensors="pt")
        device = next(model.parameters()).device
        inputs: Dict[str, Any] = {}
        for k, v in raw_inputs.items():
            inputs[k] = v.to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,              # always the most likely words: the same claim gives the same answer
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id,
            )

        prompt_len = inputs["input_ids"].shape[-1]
        generated_tokens = output_ids[0][prompt_len:]
        response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        # Find the verdict with or without [ ], then rewrite the answer in one clean format
        found = re.search(r"\b(REAL NEWS|FAKE NEWS|UNVERIFIED)\b", response_text.upper())
        verdict = found.group(1) if found else "UNVERIFIED"
        parts = re.split(r"(?i)reasoning:", response_text, maxsplit=1)
        reasoning = parts[1].strip() if len(parts) == 2 else response_text
        reasoning = re.sub(r"^\s*(verdict:\s*)?\[?(REAL NEWS|FAKE NEWS|UNVERIFIED)\]?[\s.:-]*", "", reasoning, flags=re.IGNORECASE)   # drop a repeated label at the start
        response_text = f"Verdict: [{verdict}]\nReasoning: {reasoning}"
        return response_text

    except Exception as gen_exc:
        logger.error(f"Qwen text generation failed: {gen_exc}")
        return EVIDENCE_ONLY_ANSWER


# =====================================================================
# MAIN AGENT ORCHESTRATOR
# =====================================================================


def verify_news(query_text: str) -> Dict[str, Any]:
    """Check one claim: guardrail -> search the documents -> Qwen verdict (or UNVERIFIED without evidence)."""
    logger.info("==================================================================")
    logger.info(f"STARTING NEWS VERIFICATION: '{query_text}'")

    # Step 1: Scope guardrail check
    is_in_scope, refusal_message = check_scope_guardrail(query_text)
    if not is_in_scope:
        logger.info("Query rejected by Scope Guardrail.")
        return {
            "query": query_text,
            "in_scope": False,
            "source_used": "Scope Guardrail",
            "best_local_distance": None,
            "context": "",
            "evidence": [],
            "conclusion": refusal_message,
            "answered_by": "none",
        }

    # Step 2: Local ChromaDB retrieval
    local_res = search_local_vector(
        query_text=query_text,
        top_k=2,
        distance_threshold=DISTANCE_THRESHOLD,
    )

    context_text: str = ""
    source_used: str = "ChromaDB Local Knowledge Base"

    # Step 3: No web search. Without close enough evidence in the trusted documents, answer
    # UNVERIFIED straight away: no LLM call, so it is fast and cannot invent evidence.
    if local_res["is_relevant"] and local_res["formatted_context"]:
        context_text = local_res["formatted_context"]
    else:
        return {
            "query": query_text,
            "in_scope": True,
            "source_used": "No matching evidence",
            "best_local_distance": local_res.get("best_distance"),
            "context": "",
            "evidence": [],
            "conclusion": "Verdict: [UNVERIFIED]\nReasoning: No matching evidence was found in the trusted reference documents.",
            "answered_by": "none",
        }

    # Step 4: Generate reasoning and verdict
    conclusion_text = generate_qwen_reasoning(
        query_text=query_text,
        context_text=context_text,
        source_type=source_used,
    )

    return {
        "query": query_text,
        "in_scope": True,
        "source_used": source_used,
        "best_local_distance": local_res.get("best_distance"),
        "context": context_text,
        "evidence": local_res["matched_chunks"],   # [{"text", "source", "page", "distance"}] for showing sources
        "conclusion": conclusion_text,
        "answered_by": "qwen" if conclusion_text.startswith("Verdict:") else "evidence_only",
    }


if __name__ == "__main__":
    # End-to-end smoke tests: guardrail refusal, a claim with evidence, and a claim without evidence
    test_queries = [
        "Giải phương trình bậc hai 2x^2 - 5x + 3 = 0 giúp tôi.",
        "Drinking warm water mixed with lemon and baking soda every morning can kill SARS-CoV-2 virus and cure cancer.",
        "SJC gold prices rose to 150 million dong per tael today across the country.",
    ]

    for idx, sample_query in enumerate(test_queries, start=1):
        print(f"\n==================== TEST CASE #{idx} ====================")
        output = verify_news(sample_query)
        print(f"Query          : {output['query']}")
        print(f"Valid (Scope)  : {output['in_scope']}")
        print(f"Knowledge Src  : {output['source_used']}")
        print(f"Best Distance  : {output['best_local_distance']}")
        print(f"AI Verdict     :\n{output['conclusion']}")
