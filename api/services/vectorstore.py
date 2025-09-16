"""Vector store service for Qdrant operations."""

import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ..config import settings
from ..utils.exceptions import RAGException

logger = logging.getLogger(__name__)

class VectorStoreService:
    """Service for managing vector storage operations with Qdrant."""

    def __init__(self):
        """Initialize the vector store service."""
        self.client: Optional[QdrantClient] = None
        self.collection_name = settings.qdrant_collection_name
        self.embedding_dimension = settings.embedding_dimension
        self.host = settings.qdrant_host
        self.port = settings.qdrant_port

    async def initialize(self) -> None:
        """Initialize connection to Qdrant and create collection if needed."""
        try:
            logger.info(f"Connecting to Qdrant at {self.host}:{self.port}")
            self.client = QdrantClient(
                host=self.host,
                port=self.port,
                timeout=settings.qdrant_timeout
            )
            
            # Test connection
            collections = self.client.get_collections()
            logger.info(f"Connected to Qdrant. Found {len(collections.collections)} collections")
            
            # Create collection if it doesn't exist
            await self._ensure_collection_exists()
            
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant connection: {str(e)}")
            raise RAGException(
                error_code="VectorStoreConnectionError",
                message="Failed to connect to Qdrant vector database",
                details={"error": str(e), "host": self.host, "port": self.port}
            )

    async def _ensure_collection_exists(self) -> None:
        """Ensure the collection exists, create if not."""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating collection: {self.collection_name}")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.embedding_dimension,
                        distance=models.Distance.COSINE
                    ),
                    optimizers_config=models.OptimizersConfig(
                        default_segment_number=2,
                        max_segment_size_kb=None,
                        memmap_threshold_kb=None,
                        indexing_threshold_kb=20000,
                        flush_interval_sec=5,
                        max_optimization_threads=1
                    ),
                    hnsw_config=models.HnswConfig(
                        m=16,
                        ef_construct=100,
                        full_scan_threshold=10000,
                        max_indexing_threads=0,
                        on_disk=False
                    )
                )
                logger.info(f"Collection {self.collection_name} created successfully")
            else:
                logger.info(f"Collection {self.collection_name} already exists")
                
        except Exception as e:
            logger.error(f"Failed to ensure collection exists: {str(e)}")
            raise RAGException(
                error_code="CollectionCreationError",
                message="Failed to create or verify collection",
                details={"error": str(e), "collection": self.collection_name}
            )

    async def _store_vectors(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadata: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """Store vectors in the database.
        
        Args:
            texts: List of text content
            embeddings: List of embedding vectors
            metadata: List of metadata dictionaries
            ids: Optional list of custom IDs, will generate if not provided
            
        Returns:
            List of stored vector IDs
            
        Raises:
            RAGException: If storing vectors fails
        """
        if not self.client:
            raise RAGException(
                error_code="VectorStoreNotInitialized",
                message="Vector store not initialized",
                details={"collection": self.collection_name}
            )
            
        if not texts or not embeddings or not metadata:
            raise RAGException(
                error_code="EmptyDataError",
                message="Cannot store empty data",
                details={"texts_count": len(texts), "embeddings_count": len(embeddings)}
            )
            
        if len(texts) != len(embeddings) or len(texts) != len(metadata):
            raise RAGException(
                error_code="DataLengthMismatchError",
                message="Data arrays must have the same length",
                details={
                    "texts_count": len(texts),
                    "embeddings_count": len(embeddings),
                    "metadata_count": len(metadata)
                }
            )

        try:
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in range(len(texts))]
            elif len(ids) != len(texts):
                raise RAGException(
                    error_code="IDLengthMismatchError",
                    message="IDs array must have the same length as texts",
                    details={"ids_count": len(ids), "texts_count": len(texts)}
                )

            # Prepare points for upload
            points = []
            for i, (text, embedding, meta, point_id) in enumerate(zip(texts, embeddings, metadata, ids)):
                # Add text content to metadata
                full_metadata = {**meta, "content": text}
                
                point = models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=full_metadata
                )
                points.append(point)

            # Upload points to Qdrant
            result = self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            if result.status != models.UpdateStatus.COMPLETED:
                raise RAGException(
                    error_code="VectorUploadError",
                    message="Failed to upload vectors to Qdrant",
                    details={"status": result.status, "operation_id": result.operation_id}
                )
            
            logger.info(f"Successfully stored {len(points)} vectors in collection {self.collection_name}")
            return ids
            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
                
            logger.error(f"Failed to store vectors: {str(e)}")
            raise RAGException(
                error_code="VectorStoreError",
                message="Failed to store vectors in database",
                details={"error": str(e), "vectors_count": len(texts)}
            )

    async def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        similarity_threshold: float = 0.0,
        collection_name: Optional[str] = None,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors using similarity threshold.
        
        Args:
            query_embedding: Query vector
            top_k: Maximum number of results
            similarity_threshold: Minimum similarity score
            collection_name: Optional collection name
            filter_conditions: Optional metadata filters
            
        Returns:
            List of search results with content, metadata, and scores
            
        Raises:
            RAGException: If search fails
        """
        return await self.search_vectors(
            query_embedding=query_embedding,
            limit=top_k,
            score_threshold=similarity_threshold,
            filter_conditions=filter_conditions,
            collection_name=collection_name
        )

    async def search_vectors(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.0,
        filter_conditions: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors.
        
        Args:
            query_embedding: Query vector
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_conditions: Optional metadata filters
            
        Returns:
            List of search results with content, metadata, and scores
            
        Raises:
            RAGException: If search fails
        """
        if not self.client:
            raise RAGException(
                error_code="VectorStoreNotInitialized",
                message="Vector store not initialized",
                details={"collection": self.collection_name}
            )
            
        if not query_embedding:
            raise RAGException(
                error_code="EmptyQueryEmbeddingError",
                message="Query embedding cannot be empty",
                details={"embedding_length": len(query_embedding)}
            )

        try:
            # Prepare search filter
            search_filter = None
            if filter_conditions:
                search_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key=key,
                            match=models.MatchValue(value=value)
                        ) for key, value in filter_conditions.items()
                    ]
                )

            # Perform search
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=search_filter,
                with_payload=True,
                with_vectors=False
            )
            
            # Format results
            results = []
            for result in search_results:
                formatted_result = {
                    "id": str(result.id),
                    "content": result.payload.get("content", ""),
                    "metadata": {k: v for k, v in result.payload.items() if k != "content"},
                    "score": float(result.score)
                }
                results.append(formatted_result)
            
            logger.info(f"Found {len(results)} similar vectors (threshold: {score_threshold})")
            return results
            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
                
            logger.error(f"Failed to search vectors: {str(e)}")
            raise RAGException(
                error_code="VectorSearchError",
                message="Failed to search vectors in database",
                details={"error": str(e), "limit": limit, "threshold": score_threshold}
            )

    async def delete_vectors(self, ids: List[str]) -> int:
        """Delete vectors by IDs.
        
        Args:
            ids: List of vector IDs to delete
            
        Returns:
            Number of vectors successfully deleted
            
        Raises:
            RAGException: If deletion fails
        """
        if not self.client:
            raise RAGException(
                error_code="VectorStoreNotInitialized",
                message="Vector store not initialized",
                details={"collection": self.collection_name}
            )
            
        if not ids:
            return 0

        try:
            result = self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=ids)
            )
            
            if result.status != models.UpdateStatus.COMPLETED:
                raise RAGException(
                    error_code="VectorDeletionError",
                    message="Failed to delete vectors from Qdrant",
                    details={"status": result.status, "operation_id": result.operation_id}
                )
            
            logger.info(f"Successfully deleted {len(ids)} vectors")
            return len(ids)
            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
                
            logger.error(f"Failed to delete vectors: {str(e)}")
            raise RAGException(
                error_code="VectorDeletionError",
                message="Failed to delete vectors from database",
                details={"error": str(e), "ids_count": len(ids)}
            )

    async def store_chunks(self, chunks: List[Any], collection_name: Optional[str] = None) -> None:
        """Store document chunks in the vector database.
        
        Args:
            chunks: List of DocumentChunkModel objects
            collection_name: Optional collection name
            
        Raises:
            RAGException: If storing chunks fails
        """
        if not chunks:
            return
        
        try:
            texts = []
            embeddings = []
            metadata = []
            ids = []
            
            for chunk in chunks:
                texts.append(chunk.content)
                embeddings.append(chunk.embedding)
                metadata.append({
                    **chunk.metadata,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "start_position": chunk.start_position,
                    "end_position": chunk.end_position,
                })
                ids.append(chunk.id)
            
            await self._store_vectors(
                texts=texts,
                embeddings=embeddings,
                metadata=metadata,
                ids=ids
            )
            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
            raise RAGException(
                error_code="ChunkStorageError",
                message="Failed to store document chunks",
                details={"error": str(e), "chunks_count": len(chunks)}
            )

    async def list_collections(self) -> List[str]:
        """List all available collections.
        
        Returns:
            List of collection names
            
        Raises:
            RAGException: If listing collections fails
        """
        if not self.client:
            raise RAGException(
                error_code="VectorStoreNotInitialized",
                message="Vector store not initialized"
            )
        
        try:
            collections = self.client.get_collections()
            return [col.name for col in collections.collections]
            
        except Exception as e:
            logger.error(f"Failed to list collections: {str(e)}")
            raise RAGException(
                error_code="CollectionListError",
                message="Failed to list collections",
                details={"error": str(e)}
            )

    async def get_document_chunks(
        self, 
        document_id: str, 
        collection_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Get all chunks for a specific document.
        
        Args:
            document_id: ID of the document
            collection_name: Optional collection name
            
        Returns:
            List of document chunks
            
        Raises:
            RAGException: If getting document chunks fails
        """
        if not self.client:
            raise RAGException(
                error_code="VectorStoreNotInitialized",
                message="Vector store not initialized"
            )
        
        try:
            # Search for chunks with matching document_id
            search_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id)
                    )
                ]
            )
            
            # Scroll through all results for this document
            scroll_result = self.client.scroll(
                collection_name=collection_name or self.collection_name,
                scroll_filter=search_filter,
                limit=1000,  # Large limit to get all chunks
                with_payload=True,
                with_vectors=False
            )
            
            chunks = []
            for point in scroll_result[0]:  # scroll_result is (points, next_page_offset)
                chunk_data = {
                    "id": str(point.id),
                    "content": point.payload.get("content", ""),
                    "metadata": {k: v for k, v in point.payload.items() if k != "content"}
                }
                chunks.append(chunk_data)
            
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to get document chunks: {str(e)}")
            raise RAGException(
                error_code="DocumentChunksRetrievalError",
                message="Failed to get document chunks",
                details={"error": str(e), "document_id": document_id}
            )

    async def get_collection_info(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        """Get information about the collection.
        
        Returns:
            Dictionary with collection statistics
            
        Raises:
            RAGException: If getting collection info fails
        """
        if not self.client:
            raise RAGException(
                error_code="VectorStoreNotInitialized",
                message="Vector store not initialized",
                details={"collection": self.collection_name}
            )

        try:
            # Get collection info
            collection_info = self.client.get_collection(self.collection_name)
            
            return {
                "collection_name": self.collection_name,
                "vectors_count": collection_info.vectors_count or 0,
                "indexed_documents": collection_info.points_count or 0,
                "dimension": self.embedding_dimension,
                "distance_metric": "cosine",
                "status": collection_info.status.value if collection_info.status else "unknown"
            }
            
        except Exception as e:
            logger.error(f"Failed to get collection info: {str(e)}")
            raise RAGException(
                error_code="CollectionInfoError",
                message="Failed to get collection information",
                details={"error": str(e), "collection": self.collection_name}
            )

    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the vector store.
        
        Returns:
            Dictionary with health status information
        """
        try:
            if not self.client:
                return {
                    "status": "unhealthy",
                    "error": "Client not initialized",
                    "collection": self.collection_name
                }
            
            # Test basic operations
            start_time = time.time()
            collections = self.client.get_collections()
            latency = time.time() - start_time
            
            collection_names = [col.name for col in collections.collections]
            collection_exists = self.collection_name in collection_names
            
            if not collection_exists:
                return {
                    "status": "unhealthy",
                    "error": f"Collection {self.collection_name} does not exist",
                    "latency": latency,
                    "available_collections": collection_names
                }
            
            # Get collection info
            collection_info = await self.get_collection_info()
            
            return {
                "status": "healthy",
                "latency": latency,
                "collection": self.collection_name,
                "vectors_count": collection_info["vectors_count"],
                "indexed_documents": collection_info["indexed_documents"],
                "host": self.host,
                "port": self.port
            }
            
        except Exception as e:
            logger.error(f"Vector store health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "collection": self.collection_name
            }

    async def cleanup(self) -> None:
        """Cleanup resources."""
        try:
            if self.client:
                self.client.close()
                self.client = None
                logger.info("Vector store connection closed")
                
        except Exception as e:
            logger.error(f"Error during vector store cleanup: {str(e)}")

# Global vector store service instance
vector_store = VectorStoreService()
