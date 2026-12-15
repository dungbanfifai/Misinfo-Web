"""RAG package for checking news claims against trusted documents (vector search + Qwen verdict)."""

from typing import Any

__all__ = [
    "load_pdf_documents",
    "split_documents_into_chunks",
    "ingest_to_chroma",
    "run_ingestion_pipeline",
    "check_scope_guardrail",
    "search_local_vector",
    "load_qwen_lora_model",
    "verify_news",
]


# =====================================================================
# LAZY MODULE ATTRIBUTE LOADER (PEP 562)
# =====================================================================


def __getattr__(name: str) -> Any:
    # Defer submodule imports to avoid runpy warnings when running python -m
    ingest_exports = {
        "load_pdf_documents",
        "split_documents_into_chunks",
        "ingest_to_chroma",
        "run_ingestion_pipeline",
    }
    if name in ingest_exports:
        from . import ingest

        return getattr(ingest, name)

    controller_exports = {
        "check_scope_guardrail",
        "search_local_vector",
            "load_qwen_lora_model",
        "verify_news",
    }
    if name in controller_exports:
        from . import agent_controller

        return getattr(agent_controller, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
