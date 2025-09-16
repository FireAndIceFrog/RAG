"""Query endpoints for the RAG API."""

import logging
import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query

from ..models.requests import QueryRequest
from ..models.responses import QueryResponse, SearchResponse, DocumentChunk
from ..services.document_processor import document_processor
from ..services.embeddings import embedding_service
from ..services.vectorstore import vector_store
from ..services.llm import llm_service
from ..utils.exceptions import RAGException

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Query documents using RAG (Retrieval-Augmented Generation).
    
    Args:
        request: QueryRequest with query text and parameters
        
    Returns:
        QueryResponse with generated answer and sources
        
    Raises:
        HTTPException: If query processing fails
    """
    start_time = time.time()
    
    try:
        # Initialize services if needed
        if not embedding_service.model:
            await embedding_service.initialize()
        
        if not vector_store.client:
            await vector_store.initialize()
        
        if not llm_service.client:
            await llm_service.initialize()
        
        # Generate embedding for the query
        query_embedding = await embedding_service.generate_embedding(request.query)
        
        # Search for similar documents
        search_results = await vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
        )
        
        # Convert search results to DocumentChunk format
        source_chunks = []
        context_parts = []
        
        for result in search_results:
            chunk = DocumentChunk(
                id=result.get("id", "unknown"),
                content=result.get("content", ""),
                metadata=result.get("metadata", {}),
                score=result.get("score", 0.0),
            )
            source_chunks.append(chunk)
            
            # Add to context for LLM
            context_parts.append(result.get("content", ""))
        
        # Prepare context for LLM
        context = "\n\n".join(context_parts)
        
        # Truncate context if it exceeds the window
        if len(context) > request.context_window:
            context = context[:request.context_window]
            logger.warning(f"Context truncated to {request.context_window} characters")
        
        # Generate answer using LLM
        answer = await llm_service.generate_answer(
            query=request.query,
            context=context,
        )
        
        processing_time = time.time() - start_time
        
        # Create response
        response = QueryResponse(
            answer=answer,
            sources=source_chunks,
            query=request.query,
            metadata={
                "model_used": llm_service.model_name,
                "context_length": len(context),
                "sources_count": len(source_chunks),
                "similarity_threshold": request.similarity_threshold,
                "top_k": request.top_k,
            },
            processing_time=processing_time,
        )
        
        logger.info(
            f"Query processed successfully: '{request.query[:50]}...' "
            f"with {len(source_chunks)} sources in {processing_time:.2f}s"
        )
        
        return response
        
    except RAGException as e:
        logger.error(f"RAG error during query: {e.message}")
        raise HTTPException(status_code=500, detail=e.message)
        
    except Exception as e:
        logger.error(f"Unexpected error during query: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during query processing"
        )

@router.post("/search", response_model=SearchResponse)
async def search_documents(
    query: str = Query(..., description="Search query text"),
    top_k: int = Query(default=10, ge=1, le=50, description="Number of results to return"),
    similarity_threshold: float = Query(
        default=0.0, ge=0.0, le=1.0, description="Minimum similarity score"
    ),
    include_embeddings: bool = Query(
        default=False, description="Whether to include embeddings in response"
    ),
    collection_name: Optional[str] = Query(
        default=None, description="Collection to search in"
    ),
) -> SearchResponse:
    """Search for similar documents without LLM generation.
    
    Args:
        query: Search query text
        top_k: Number of results to return
        similarity_threshold: Minimum similarity score
        include_embeddings: Whether to include embeddings
        collection_name: Collection to search in
        
    Returns:
        SearchResponse with search results
        
    Raises:
        HTTPException: If search fails
    """
    start_time = time.time()
    
    try:
        # Initialize services if needed
        if not embedding_service.model:
            await embedding_service.initialize()
        
        if not vector_store.client:
            await vector_store.initialize()
        
        # Generate embedding for the query
        query_embedding = await embedding_service.generate_embedding(query)
        
        # Search for similar documents
        search_results = await vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            collection_name=collection_name,
        )
        
        # Convert search results to DocumentChunk format
        result_chunks = []
        for result in search_results:
            chunk = DocumentChunk(
                id=result.get("id", "unknown"),
                content=result.get("content", ""),
                metadata=result.get("metadata", {}),
                score=result.get("score", 0.0),
                embedding=result.get("embedding") if include_embeddings else None,
            )
            result_chunks.append(chunk)
        
        processing_time = time.time() - start_time
        
        # Create response
        response = SearchResponse(
            results=result_chunks,
            query=query,
            total_results=len(result_chunks),
            processing_time=processing_time,
            metadata={
                "similarity_threshold": similarity_threshold,
                "search_collection": collection_name or "documents",
                "include_embeddings": include_embeddings,
            }
        )
        
        logger.info(
            f"Search completed: '{query[:50]}...' "
            f"returned {len(result_chunks)} results in {processing_time:.2f}s"
        )
        
        return response
        
    except RAGException as e:
        logger.error(f"RAG error during search: {e.message}")
        raise HTTPException(status_code=500, detail=e.message)
        
    except Exception as e:
        logger.error(f"Unexpected error during search: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during search"
        )

@router.get("/collections/info")
async def get_collection_info(
    collection_name: Optional[str] = Query(
        default=None, description="Collection name to get info for"
    ),
) -> dict:
    """Get information about document collections.
    
    Args:
        collection_name: Optional collection name (default collection if not provided)
        
    Returns:
        Collection information
        
    Raises:
        HTTPException: If collection info retrieval fails
    """
    try:
        # Initialize vector store if needed
        if not vector_store.client:
            await vector_store.initialize()
        
        # Get collection info
        collection_info = await vector_store.get_collection_info(collection_name)
        
        if not collection_info:
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_name or 'documents'}' not found"
            )
        
        return collection_info
        
    except HTTPException:
        raise
    except RAGException as e:
        logger.error(f"RAG error getting collection info: {e.message}")
        raise HTTPException(status_code=500, detail=e.message)
        
    except Exception as e:
        logger.error(f"Error getting collection info: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Error retrieving collection information"
        )

@router.get("/collections/list")
async def list_collections() -> dict:
    """List all available collections.
    
    Returns:
        List of collection names and basic info
        
    Raises:
        HTTPException: If listing fails
    """
    try:
        # Initialize vector store if needed
        if not vector_store.client:
            await vector_store.initialize()
        
        # List collections
        collections = await vector_store.list_collections()
        
        return {
            "collections": collections,
            "total_count": len(collections),
        }
        
    except RAGException as e:
        logger.error(f"RAG error listing collections: {e.message}")
        raise HTTPException(status_code=500, detail=e.message)
        
    except Exception as e:
        logger.error(f"Error listing collections: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Error listing collections"
        )

@router.get("/documents/{document_id}")
async def get_document_chunks(
    document_id: str,
    collection_name: Optional[str] = Query(
        default=None, description="Collection containing the document"
    ),
) -> dict:
    """Get all chunks for a specific document.
    
    Args:
        document_id: ID of the document to retrieve
        collection_name: Collection containing the document
        
    Returns:
        Document chunks information
        
    Raises:
        HTTPException: If document retrieval fails
    """
    try:
        # Initialize vector store if needed
        if not vector_store.client:
            await vector_store.initialize()
        
        # Get document chunks
        chunks = await vector_store.get_document_chunks(
            document_id=document_id,
            collection_name=collection_name,
        )
        
        if not chunks:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{document_id}' not found"
            )
        
        # Convert to DocumentChunk format
        result_chunks = []
        for chunk_data in chunks:
            chunk = DocumentChunk(
                id=chunk_data.get("id", "unknown"),
                content=chunk_data.get("content", ""),
                metadata=chunk_data.get("metadata", {}),
            )
            result_chunks.append(chunk)
        
        return {
            "document_id": document_id,
            "chunks": result_chunks,
            "total_chunks": len(result_chunks),
            "collection_name": collection_name or "documents",
        }
        
    except HTTPException:
        raise
    except RAGException as e:
        logger.error(f"RAG error getting document chunks: {e.message}")
        raise HTTPException(status_code=500, detail=e.message)
        
    except Exception as e:
        logger.error(f"Error getting document chunks: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Error retrieving document chunks"
        )

@router.get("/health")
async def query_health_check() -> dict:
    """Check health of query services.
    
    Returns:
        Health status of query components
    """
    try:
        # Check individual services
        embedding_health = await embedding_service.health_check()
        vector_store_health = await vector_store.health_check()
        llm_health = await llm_service.health_check()
        
        # Overall health
        all_healthy = all([
            embedding_health.get("status") == "healthy",
            vector_store_health.get("status") == "healthy",
            llm_health.get("status") == "healthy",
        ])
        
        return {
            "status": "healthy" if all_healthy else "unhealthy",
            "components": {
                "embedding_service": embedding_health,
                "vector_store": vector_store_health,
                "llm_service": llm_health,
            },
            "timestamp": time.time(),
        }
        
    except Exception as e:
        logger.error(f"Query health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": time.time(),
        }
