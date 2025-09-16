"""Embedding service for generating vector embeddings."""

import logging
import time
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import settings
from ..utils.exceptions import RAGException

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings from text."""

    def __init__(self):
        """Initialize the embedding service."""
        self.model: Optional[SentenceTransformer] = None
        self.model_name = settings.embedding_model
        self.device = settings.embedding_device
        self.dimension = settings.embedding_dimension

    async def initialize(self) -> None:
        """Initialize the embedding model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
            
            # Verify model dimension matches settings
            test_embedding = self.model.encode(["test"])
            actual_dimension = len(test_embedding[0])
            
            if actual_dimension != self.dimension:
                logger.warning(
                    f"Model dimension {actual_dimension} differs from configured "
                    f"dimension {self.dimension}. Updating settings."
                )
                self.dimension = actual_dimension
                
            logger.info(f"Embedding model loaded successfully. Dimension: {self.dimension}")
            
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {str(e)}")
            raise RAGException(
                error_code="EmbeddingModelInitializationError",
                message=f"Failed to load embedding model: {self.model_name}",
                details={"error": str(e), "model": self.model_name}
            )

    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text.
        
        Args:
            text: Input text to embed
            
        Returns:
            List of floats representing the embedding vector
            
        Raises:
            RAGException: If embedding generation fails
        """
        if not self.model:
            raise RAGException(
                error_code="EmbeddingModelNotInitialized",
                message="Embedding model not initialized",
                details={"model": self.model_name}
            )
            
        if not text or not text.strip():
            raise RAGException(
                error_code="EmptyTextError",
                message="Cannot generate embedding for empty text",
                details={"text": text}
            )

        try:
            # Generate embedding
            embedding = self.model.encode([text.strip()])[0]
            
            # Convert to list and ensure proper format
            embedding_list = embedding.tolist()
            
            # Validate embedding
            if len(embedding_list) != self.dimension:
                raise RAGException(
                    error_code="EmbeddingDimensionError",
                    message=f"Generated embedding has wrong dimension",
                    details={
                        "expected": self.dimension,
                        "actual": len(embedding_list)
                    }
                )
            
            return embedding_list
            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
                
            logger.error(f"Failed to generate embedding: {str(e)}")
            raise RAGException(
                error_code="EmbeddingGenerationError",
                message="Failed to generate embedding",
                details={"error": str(e), "text_length": len(text)}
            )

    async def generate_batch_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            List of embedding vectors
            
        Raises:
            RAGException: If batch embedding generation fails
        """
        if not self.model:
            raise RAGException(
                error_code="EmbeddingModelNotInitialized",
                message="Embedding model not initialized",
                details={"model": self.model_name}
            )
            
        if not texts:
            return []
            
        # Filter out empty texts and track indices
        valid_texts = []
        valid_indices = []
        
        for i, text in enumerate(texts):
            if text and text.strip():
                valid_texts.append(text.strip())
                valid_indices.append(i)
            else:
                logger.warning(f"Skipping empty text at index {i}")

        if not valid_texts:
            raise RAGException(
                error_code="NoValidTextsError",
                message="No valid texts provided for embedding",
                details={"total_texts": len(texts), "valid_texts": 0}
            )

        try:
            # Generate embeddings for valid texts
            embeddings = self.model.encode(valid_texts)
            
            # Convert to list format
            embeddings_list = [emb.tolist() for emb in embeddings]
            
            # Create result list with None for invalid texts
            result = [None] * len(texts)
            for i, embedding in enumerate(embeddings_list):
                original_index = valid_indices[i]
                result[original_index] = embedding
            
            # Filter out None values for return
            valid_embeddings = [emb for emb in result if emb is not None]
            
            logger.info(f"Generated {len(valid_embeddings)} embeddings from {len(texts)} texts")
            return valid_embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {str(e)}")
            raise RAGException(
                error_code="BatchEmbeddingGenerationError",
                message="Failed to generate batch embeddings",
                details={
                    "error": str(e),
                    "text_count": len(texts),
                    "valid_text_count": len(valid_texts)
                }
            )

    async def compute_similarity(
        self, 
        embedding1: List[float], 
        embedding2: List[float]
    ) -> float:
        """Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score between 0 and 1
            
        Raises:
            RAGException: If similarity computation fails
        """
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Validate dimensions
            if len(vec1) != len(vec2):
                raise RAGException(
                    error_code="EmbeddingDimensionMismatch",
                    message="Embedding dimensions do not match",
                    details={
                        "embedding1_dim": len(vec1),
                        "embedding2_dim": len(vec2)
                    }
                )
            
            # Compute cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            
            # Ensure result is between 0 and 1
            similarity = max(0.0, min(1.0, float(similarity)))
            
            return similarity
            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
                
            logger.error(f"Failed to compute similarity: {str(e)}")
            raise RAGException(
                error_code="SimilarityComputationError",
                message="Failed to compute embedding similarity",
                details={"error": str(e)}
            )

    async def health_check(self) -> dict:
        """Check the health of the embedding service.
        
        Returns:
            Dictionary with health status information
        """
        try:
            if not self.model:
                return {
                    "status": "unhealthy",
                    "error": "Model not initialized",
                    "model": self.model_name
                }
            
            # Test embedding generation
            test_text = "Health check test"
            start_time = time.time()
            embedding = await self.generate_embedding(test_text)
            latency = time.time() - start_time
            
            return {
                "status": "healthy",
                "model": self.model_name,
                "device": self.device,
                "dimension": self.dimension,
                "latency": latency,
                "embedding_length": len(embedding)
            }
            
        except Exception as e:
            logger.error(f"Embedding service health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "model": self.model_name
            }

    async def cleanup(self) -> None:
        """Cleanup resources."""
        try:
            if self.model:
                # Clear model from memory
                del self.model
                self.model = None
                logger.info("Embedding model cleanup completed")
                
        except Exception as e:
            logger.error(f"Error during embedding service cleanup: {str(e)}")


# Global embedding service instance
embedding_service = EmbeddingService()
