"""Application configuration settings."""

import json
from typing import Any, Dict, List, Optional

from pydantic import Field, validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # Qdrant Configuration
    qdrant_host: str = Field(default="qdrant", description="Qdrant host")
    qdrant_port: int = Field(default=6333, description="Qdrant port")
    qdrant_collection_name: str = Field(
        default="documents", description="Qdrant collection name"
    )
    qdrant_timeout: int = Field(default=30, description="Qdrant timeout in seconds")

    # Ollama Configuration
    ollama_host: str = Field(default="ollama", description="Ollama host")
    ollama_port: int = Field(default=11434, description="Ollama port")
    llm_model: str = Field(default="llama3.2:3b", description="LLM model name")
    ollama_timeout: int = Field(default=300, description="Ollama timeout in seconds")

    # Embedding Configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2", description="Sentence transformer model"
    )
    embedding_dimension: int = Field(
        default=384, description="Embedding vector dimension"
    )
    embedding_device: str = Field(
        default="cpu", description="Device for embedding computation"
    )

    # Text Processing Configuration
    chunk_size: int = Field(
        default=1000, ge=100, le=5000, description="Text chunk size in characters"
    )
    chunk_overlap: int = Field(
        default=200, ge=0, le=1000, description="Text chunk overlap in characters"
    )
    max_chunks_per_document: int = Field(
        default=100, ge=1, le=1000, description="Maximum chunks per document"
    )

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, ge=1, le=65535, description="API port")
    log_level: str = Field(
        default="INFO",
        regex="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
        description="Logging level",
    )
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8080"],
        description="CORS origins",
    )

    # Performance Configuration
    max_concurrent_requests: int = Field(
        default=10, ge=1, le=100, description="Maximum concurrent requests"
    )
    request_timeout: int = Field(
        default=300, ge=30, le=3600, description="Request timeout in seconds"
    )
    vector_search_limit: int = Field(
        default=10, ge=1, le=100, description="Vector search result limit"
    )

    # Development Configuration
    environment: str = Field(
        default="development",
        regex="^(development|staging|production)$",
        description="Environment name",
    )
    debug: bool = Field(default=False, description="Debug mode")

    # Cache Configuration
    enable_caching: bool = Field(default=True, description="Enable response caching")
    cache_ttl: int = Field(default=3600, ge=60, description="Cache TTL in seconds")

    @validator("cors_origins", pre=True)
    def parse_cors_origins(cls, v: Any) -> List[str]:
        """Parse CORS origins from string or list."""
        if isinstance(v, str):
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    @validator("chunk_overlap")
    def validate_chunk_overlap(cls, v: int, values: Dict[str, Any]) -> int:
        """Validate that chunk overlap is less than chunk size."""
        chunk_size = values.get("chunk_size", 1000)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v

    @property
    def qdrant_url(self) -> str:
        """Get Qdrant URL."""
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def ollama_url(self) -> str:
        """Get Ollama URL."""
        return f"http://{self.ollama_host}:{self.ollama_port}"

    @property
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self.environment == "development"

    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.environment == "production"

    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                },
                "structured": {
                    "()": "structlog.stdlib.ProcessorFormatter",
                    "processor": "structlog.dev.ConsoleRenderer",
                },
            },
            "handlers": {
                "default": {
                    "formatter": "structured" if self.is_development else "default",
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stdout",
                },
            },
            "root": {
                "level": self.log_level,
                "handlers": ["default"],
            },
            "loggers": {
                "uvicorn": {"level": "INFO"},
                "uvicorn.error": {"level": "INFO"},
                "uvicorn.access": {"level": "INFO"},
                "qdrant_client": {"level": "WARNING"},
                "sentence_transformers": {"level": "WARNING"},
                "transformers": {"level": "WARNING"},
            },
        }

    class Config:
        """Pydantic configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        validate_assignment = True


# Global settings instance
settings = Settings()
