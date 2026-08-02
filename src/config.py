"""Central application configuration, loaded from environment variables / a local .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings. Input: env vars / .env. Output: a validated settings object.

    pydantic-settings maps env vars case-insensitively, so GROQ_API_KEY -> groq_api_key.
    """

    # --- LLM providers ---
    groq_api_key: str = ""
    open_router_api_key: str = ""
    nvidia_nim_api_key: str = ""

    # --- Answer generation ---
    llm_provider: str = "groq"
    generator_model: str = "qwen/qwen3.6-27b"

    # --- Retrieval (ColQwen / ColSmol) ---
    retriever_model: str = "vidore/colSmol-256M"
    device: str = "cpu"

    # --- Vector store (Qdrant) ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "anythingrag_docs"

    # --- App / retrieval settings ---
    top_k: int = 3
    max_images: int = 3  # max page images sent to the vision LLM; keep <= the model's image limit
    pages_dir: str = "data/pages"

    # --- Knowledge graph (Phase 2) ---
    graph_path: str = "data/graph.gpickle"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


# Import this singleton everywhere:  from src.config import settings
settings = Settings()
