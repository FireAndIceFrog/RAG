"""Document ingestion endpoints for the RAG API."""

import logging
import time
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from ..models.requests import IngestRequest, BatchIngestRequest
from ..models.responses import IngestResponse, BatchIngestResponse
from ..services.document_processor import document_processor
from ..utils.exceptions import DocumentProcessingError, ValidationError

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/upload", response_model=IngestResponse)
async def upload_document(
    file: UploadFile = File(..., description="Document file to upload"),
    metadata: Optional[str] = Form(
        default=None, 
        description="JSON string of additional metadata for the document"
    ),
    collection_name: Optional[str] = Form(
        default=None,
        description="Collection name to store the document in"
    ),
) -> IngestResponse:
    """Upload and process a document file.
    
    Args:
        file: The document file to upload
        metadata: Optional JSON metadata as string
        collection_name: Optional collection name
        
    Returns:
        IngestResponse with processing details
        
    Raises:
        HTTPException: If processing fails
    """
    start_time = time.time()
    
    try:
        # Parse metadata if provided
        parsed_metadata = None
        if metadata:
            import json
            try:
                parsed_metadata = json.loads(metadata)
            except json.JSONDecodeError as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid JSON metadata: {str(e)}"
                )
        
        # Initialize processor if needed
        if not document_processor.text_chunker:
            await document_processor.initialize()
        
        # Process the file
        document, status = await document_processor.process_file(
            file=file,
            metadata=parsed_metadata,
            collection_name=collection_name,
        )
        
        processing_time = time.time() - start_time
        
        # Create response
        response = IngestResponse(
            message="Document successfully ingested",
            document_id=document.id,
            chunks_created=status.chunks_created,
            vectors_stored=status.vectors_stored,
            processing_time=processing_time,
            metadata={
                "collection_name": collection_name or "documents",
                "filename": file.filename,
                "content_type": file.content_type,
                "status": status.status,
            }
        )
        
        logger.info(
            f"Successfully processed document {document.id} "
            f"from file '{file.filename}' in {processing_time:.2f}s"
        )
        
        return response
        
    except ValidationError as e:
        logger.error(f"Validation error: {e.message}")
        raise HTTPException(status_code=400, detail=e.message)
        
    except DocumentProcessingError as e:
        logger.error(f"Document processing error: {e.message}")
        raise HTTPException(status_code=500, detail=e.message)
        
    except Exception as e:
        logger.error(f"Unexpected error during document upload: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during document processing"
        )

@router.post("/text", response_model=IngestResponse)
async def ingest_text(request: IngestRequest) -> IngestResponse:
    """Ingest text content directly.
    
    Args:
        request: IngestRequest with text content and metadata
        
    Returns:
        IngestResponse with processing details
        
    Raises:
        HTTPException: If processing fails
    """
    start_time = time.time()
    
    try:
        # Initialize processor if needed
        if not document_processor.text_chunker:
            await document_processor.initialize()
        
        # Process the text
        document, status = await document_processor.process_text(
            text=request.content,
            metadata=request.metadata,
            document_id=request.document_id,
        )
        
        processing_time = time.time() - start_time
        
        # Create response
        response = IngestResponse(
            message="Text content successfully ingested",
            document_id=document.id,
            chunks_created=status.chunks_created,
            vectors_stored=status.vectors_stored,
            processing_time=processing_time,
            metadata={
                "collection_name": "documents",
                "source": "direct_text",
                "content_length": len(request.content),
                "status": status.status,
            }
        )
        
        logger.info(
            f"Successfully processed text document {document.id} "
            f"with {len(request.content)} characters in {processing_time:.2f}s"
        )
        
        return response
        
    except ValidationError as e:
        logger.error(f"Validation error: {e.message}")
        raise HTTPException(status_code=400, detail=e.message)
        
    except DocumentProcessingError as e:
        logger.error(f"Document processing error: {e.message}")
        raise HTTPException(status_code=500, detail=e.message)
        
    except Exception as e:
        logger.error(f"Unexpected error during text ingestion: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during text processing"
        )

@router.post("/batch", response_model=BatchIngestResponse)
async def batch_ingest(request: BatchIngestRequest) -> BatchIngestResponse:
    """Ingest multiple documents in batch.
    
    Args:
        request: BatchIngestRequest with multiple documents
        
    Returns:
        BatchIngestResponse with batch processing details
        
    Raises:
        HTTPException: If batch processing fails
    """
    start_time = time.time()
    
    try:
        # Initialize processor if needed
        if not document_processor.text_chunker:
            await document_processor.initialize()
        
        documents_processed = 0
        total_chunks_created = 0
        total_vectors_stored = 0
        failed_documents = []
        
        # Process each document
        for doc_request in request.documents:
            try:
                document, status = await document_processor.process_text(
                    text=doc_request.content,
                    metadata=doc_request.metadata,
                    collection_name=request.collection_name,
                    document_id=doc_request.document_id,
                )
                
                documents_processed += 1
                total_chunks_created += status.chunks_created
                total_vectors_stored += status.vectors_stored
                
                logger.info(f"Processed document {document.id} in batch")
                
            except Exception as e:
                logger.error(f"Failed to process document in batch: {str(e)}")
                doc_id = doc_request.document_id or "unknown"
                failed_documents.append(doc_id)
        
        processing_time = time.time() - start_time
        
        # Create response
        response = BatchIngestResponse(
            message=f"Batch ingestion completed: {documents_processed}/{len(request.documents)} documents processed",
            documents_processed=documents_processed,
            total_chunks_created=total_chunks_created,
            total_vectors_stored=total_vectors_stored,
            processing_time=processing_time,
            failed_documents=failed_documents,
            metadata={
                "collection_name": request.collection_name or "documents",
                "total_documents": len(request.documents),
                "success_rate": documents_processed / len(request.documents),
            }
        )
        
        logger.info(
            f"Batch ingestion completed: {documents_processed}/{len(request.documents)} "
            f"documents processed in {processing_time:.2f}s"
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Unexpected error during batch ingestion: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during batch processing"
        )

@router.get("/status/{document_id}")
async def get_processing_status(document_id: str) -> dict:
    """Get processing status for a document.
    
    Args:
        document_id: ID of the document to check
        
    Returns:
        Processing status information
        
    Raises:
        HTTPException: If document not found
    """
    try:
        status = await document_processor.get_processing_status(document_id)
        
        if not status:
            raise HTTPException(
                status_code=404,
                detail=f"Processing status not found for document {document_id}"
            )
        
        return {
            "document_id": status.document_id,
            "status": status.status,
            "stage": status.stage,
            "progress": status.progress,
            "chunks_created": status.chunks_created,
            "vectors_stored": status.vectors_stored,
            "error_message": status.error_message,
            "created_at": status.created_at,
            "updated_at": status.updated_at,
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting processing status: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Error retrieving processing status"
        )

@router.get("/health")
async def ingest_health_check() -> dict:
    """Check health of ingestion services.
    
    Returns:
        Health status of ingestion components
    """
    try:
        health_info = await document_processor.health_check()
        return health_info
        
    except Exception as e:
        logger.error(f"Ingestion health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": time.time(),
        }
