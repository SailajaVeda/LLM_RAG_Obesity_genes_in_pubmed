import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

# Default to a lightweight, free local model if EMBEDDING_PROVIDER is not set
DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings(provider: str | None = None):
    """Return an embedding model instance for either 'huggingface' (local/free) or 'openai'."""
    selected = (provider or os.getenv("EMBEDDING_PROVIDER", "huggingface")).strip().lower()

    if selected == "openai":
        return OpenAIEmbeddings()

    if selected in ("huggingface", "hf", "local"):
        model_name = os.getenv("HF_EMBEDDING_MODEL", DEFAULT_LOCAL_MODEL)
        return HuggingFaceEmbeddings(model_name=model_name)

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{selected}'. Use 'huggingface' or 'openai'."
    )
