"""Settings read from the environment, plus tuning constants and the price table."""
import os
from dataclasses import dataclass
from functools import lru_cache

# --- Chunking -------------------------------------------------------------
CHARS_PER_TOKEN = 4          # rough English average; avoids shipping a tokenizer to serverless
CHUNK_TOKENS = 300          # ~1 short section per chunk: precise citations, small LLM prompts
CHUNK_OVERLAP_TOKENS = 50    # ~17% overlap

# --- Retrieval / rerank ---------------------------------------------------
EMBED_DIM = 1024             # must match vector(1024) in supabase/schema.sql
EMBED_BATCH = 96             # Cohere max texts per embed call
UPSERT_BATCH = 64
MMR_DIVERSITY = 0.3          # 0 = pure relevance, 1 = pure diversity
MMR_CANDIDATES = 30
RETRIEVE_K = 12
RERANK_TOP_N = 5
KEYWORD_K = 5                # extra BM25 candidates handed to the reranker (hybrid search)
MAX_SESSION_CHUNKS = 1000    # PostgREST's default row cap; BM25 scans the session's chunks in memory

# --- Limits ---------------------------------------------------------------
MAX_TEXT_CHARS = 200_000
MAX_QUERY_CHARS = 1_000
LLM_MAX_TOKENS = 700
HTTP_TIMEOUT_S = 30.0
HTTP_RETRIES = 3

# --- Rough list prices in USD, used for the on-screen estimate (free tiers bill $0) ---
PRICE_EMBED_PER_M_TOKENS = 0.12      # Cohere embed-v4.0 text
PRICE_RERANK_PER_K_SEARCHES = 2.00   # Cohere rerank-v3.5
PRICE_LLM_IN_PER_M = 0.15            # Groq gpt-oss-120b input
PRICE_LLM_OUT_PER_M = 0.60           # Groq gpt-oss-120b output


class ConfigError(RuntimeError):
    """Raised when a required environment variable is missing."""


@dataclass(frozen=True)
class Settings:
    supabase_url: str
    supabase_key: str
    cohere_api_key: str
    groq_api_key: str
    embed_model: str
    rerank_model: str
    llm_model: str
    min_relevance: float
    hybrid: bool = False         # BM25 + vector candidates; off by default: no measured gain on our eval (see README)


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"Missing environment variable {name} (see .env.example)")
    return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Read settings once per process.

    Raises:
        ConfigError: if a required key is missing.
    """
    return Settings(
        # accept the dashboard's "API URL" too, which ends in /rest/v1
        supabase_url=_required("SUPABASE_URL").rstrip("/").removesuffix("/rest/v1"),
        supabase_key=_required("SUPABASE_SECRET_KEY"),
        cohere_api_key=_required("COHERE_API_KEY"),
        groq_api_key=_required("GROQ_API_KEY"),
        embed_model=os.environ.get("EMBED_MODEL", "embed-v4.0"),
        rerank_model=os.environ.get("RERANK_MODEL", "rerank-v3.5"),
        llm_model=os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"),
        min_relevance=float(os.environ.get("MIN_RELEVANCE", "0.10")),
        hybrid=os.environ.get("HYBRID_SEARCH", "0").strip().lower() in ("1", "true", "on"),
    )
