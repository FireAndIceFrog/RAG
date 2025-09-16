"""Utilities module for the RAG API."""

from .exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConfigurationError,
    DocumentProcessingError,
    DuplicateError,
    EmbeddingError,
    LLMError,
    NotFoundError,
    RAGException,
    RateLimitError,
    ServiceUnavailableError,
    ValidationError,
    VectorStoreError,
)
from .text_processing import (
    SmartTextChunker,
    TextChunker,
    create_text_chunker,
    extract_text_statistics,
)

__all__ = [
    # Exceptions
    "RAGException",
    "VectorStoreError",
    "EmbeddingError",
    "LLMError",
    "DocumentProcessingError",
    "ValidationError",
    "ConfigurationError",
    "ServiceUnavailableError",
    "RateLimitError",
    "AuthenticationError",
    "AuthorizationError",
    "NotFoundError",
    "DuplicateError",
    # Text processing
    "TextChunker",
    "SmartTextChunker",
    "create_text_chunker",
    "extract_text_statistics",
]
