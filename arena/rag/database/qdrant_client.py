"""Build a Qdrant client from environment settings."""

import os
from pathlib import Path

from dotenv import dotenv_values
from qdrant_client import QdrantClient


def create_qdrant_client() -> QdrantClient:
    """Use process environment variables first, then the project root .env."""
    settings = dotenv_values(Path(__file__).resolve().parents[2] / ".env")
    url = os.environ.get("QDRANT_URL", settings.get("QDRANT_URL") or "http://localhost:6333")
    api_key = os.environ.get("QDRANT_API_KEY", settings.get("QDRANT_API_KEY") or "")
    return QdrantClient(url=url, api_key=api_key or None)
