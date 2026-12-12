"""
Deployment settings: things that differ between environments (laptop, CI,
production) but not in code. Read from environment variables.

Behaviour that affects answer quality (model, prompt, top_k) is NOT here:
it lives in rag_config.py, versioned and evaluated.

Environment variables (all optional):
    CODEBASE_ASSISTANT_CHROMA_PATH   where the Chroma index lives
    CODEBASE_ASSISTANT_COLLECTION    Chroma collection name

The Anthropic SDK reads ANTHROPIC_API_KEY itself, so it isn't repeated here.
"""
import functools
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute, based on this file's location, so the default works no matter
# which folder the process is started from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # No env_file: library code never reads .env. Entry points call
    # load_dotenv() for local development; production sets real env vars.
    model_config = SettingsConfigDict(env_prefix="CODEBASE_ASSISTANT_")

    chroma_path: Path = PROJECT_ROOT / "data" / "chroma"
    collection: str = "codebase"

    @field_validator("chroma_path")
    @classmethod
    def make_absolute(cls, path: Path) -> Path:
        """Resolve a relative env value once, at startup, so it can't drift."""
        return path.expanduser().resolve()


@functools.cache
def get_settings() -> Settings:
    """Settings for this process, read from the environment on first use."""
    return Settings()
