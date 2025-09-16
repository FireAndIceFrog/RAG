"""Document processing pipeline for the RAG system."""

import hashlib
import logging
import mimetypes
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import chardet
from fastapi import UploadFile

from ..config import settings
from ..models.documents import (
    Document,
    DocumentChunkModel,
    ProcessingStatus,
)
from ..utils.exceptions import (
    DocumentProcessingError,
    ValidationError,
    RAGException,
)
from ..utils.text_processing import (
    create_text_chunker,
    extract_text_statistics,
    TextChunker,
)
from .embeddings import embedding_service
from .vectorstore import vector_store

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Service for processing documents into the RAG system."""

    # Supported file types
    SUPPORTED_TEXT_TYPES = {
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".csv": "text/csv",
        ".json": "application/json",
        ".xml": "application/xml",
        ".html": "text/html",
        ".htm": "text/html",
    }

    # Maximum file size (10MB by default)
    MAX_FILE_SIZE = 10 * 1024 * 1024

    def __init__(self):
        """Initialize the document processor."""
        self.text_chunker: Optional[TextChunker] = None
        self._processing_status: Dict[str, ProcessingStatus] = {}

    async def initialize(self) -> None:
        """Initialize the document processor."""
        try:
            # Initialize text chunker with smart strategy
            self.text_chunker = create_text_chunker(
                strategy="smart",
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            
            # Ensure embedding service is initialized
            if not embedding_service.model:
                await embedding_service.initialize()
            
            # Ensure vector store is initialized
            if not vector_store.client:
                await vector_store.initialize()
            
            logger.info("Document processor initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize document processor: {str(e)}")
            raise DocumentProcessingError(
                f"Failed to initialize document processor: {str(e)}",
                stage="initialization"
            ) from e

    async def process_file(
        self,
        file: UploadFile,
        metadata: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None,
    ) -> Tuple[Document, ProcessingStatus]:
        """Process a single uploaded file.
        
        Args:
            file: The uploaded file to process
            metadata: Additional metadata for the document
            collection_name: Name of the collection to store in
            
        Returns:
            Tuple of (Document, ProcessingStatus)
            
        Raises:
            DocumentProcessingError: If file processing fails
            ValidationError: If file validation fails
        """
        document_id = str(uuid.uuid4())
        
        try:
            # Create initial processing status
            status = ProcessingStatus(
                document_id=document_id,
                status="processing",
                stage="validation",
                progress=0.0,
            )
            self._processing_status[document_id] = status
            
            # Validate file
            await self._validate_file(file)
            status.stage = "text_extraction"
            status.progress = 0.1
            
            # Extract text content
            content = await self._extract_text_content(file)
            status.stage = "preprocessing"
            status.progress = 0.3
            
            # Create document
            document = Document(
                id=document_id,
                content=content,
                metadata=metadata or {},
                source=file.filename,
            )
            
            # Add file metadata
            document.metadata.update({
                "filename": file.filename,
                "content_type": file.content_type,
                "file_size": len(content),
                "processing_timestamp": datetime.utcnow().isoformat(),
            })
            
            # Extract text statistics
            stats = extract_text_statistics(content)
            document.metadata["text_stats"] = stats
            
            status.stage = "chunking"
            status.progress = 0.4
            
            # Process document into chunks
            await self._process_document_chunks(
                document, 
                status, 
                collection_name or settings.qdrant_collection_name
            )
            
            # Mark as completed
            status.mark_completed()
            
            logger.info(
                f"Successfully processed file '{file.filename}' "
                f"into {status.chunks_created} chunks"
            )
            
            return document, status
            
        except Exception as e:
            # Mark processing as failed
            error_msg = f"Failed to process file '{file.filename}': {str(e)}"
            if document_id in self._processing_status:
                self._processing_status[document_id].mark_failed(error_msg)
            
            if isinstance(e, (DocumentProcessingError, ValidationError)):
                raise
            
            logger.error(error_msg)
            raise DocumentProcessingError(
                error_msg,
                document_id=document_id,
                stage="file_processing"
            ) from e

    async def process_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None,
        document_id: Optional[str] = None,
    ) -> Tuple[Document, ProcessingStatus]:
        """Process raw text content.
        
        Args:
            text: The text content to process
            metadata: Additional metadata for the document
            collection_name: Name of the collection to store in
            document_id: Optional document ID (generates one if not provided)
            
        Returns:
            Tuple of (Document, ProcessingStatus)
            
        Raises:
            DocumentProcessingError: If text processing fails
            ValidationError: If text validation fails
        """
        doc_id = document_id or str(uuid.uuid4())
        
        try:
            # Validate text
            if not text or not text.strip():
                raise ValidationError("Text content cannot be empty", field="text")
            
            # Create initial processing status
            status = ProcessingStatus(
                document_id=doc_id,
                status="processing",
                stage="preprocessing",
                progress=0.1,
            )
            self._processing_status[doc_id] = status
            
            # Create document
            document = Document(
                id=doc_id,
                content=text.strip(),
                metadata=metadata or {},
                source="direct_text",
            )
            
            # Add text metadata
            stats = extract_text_statistics(text)
            document.metadata.update({
                "text_stats": stats,
                "processing_timestamp": datetime.utcnow().isoformat(),
            })
            
            status.stage = "chunking"
            status.progress = 0.3
            
            # Process document into chunks
            await self._process_document_chunks(
                document, 
                status, 
                collection_name or settings.qdrant_collection_name
            )
            
            # Mark as completed
            status.mark_completed()
            
            logger.info(
                f"Successfully processed text document "
                f"into {status.chunks_created} chunks"
            )
            
            return document, status
            
        except Exception as e:
            # Mark processing as failed
            error_msg = f"Failed to process text: {str(e)}"
            if doc_id in self._processing_status:
                self._processing_status[doc_id].mark_failed(error_msg)
            
            if isinstance(e, (DocumentProcessingError, ValidationError)):
                raise
            
            logger.error(error_msg)
            raise DocumentProcessingError(
                error_msg,
                document_id=doc_id,
                stage="text_processing"
            ) from e

    async def process_batch(
        self,
        files: List[UploadFile],
        metadata: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None,
    ) -> List[Tuple[Document, ProcessingStatus]]:
        """Process multiple files in batch.
        
        Args:
            files: List of files to process
            metadata: Common metadata for all documents
            collection_name: Name of the collection to store in
            
        Returns:
            List of (Document, ProcessingStatus) tuples
        """
        results = []
        
        for file in files:
            try:
                document, status = await self.process_file(
                    file, metadata, collection_name
                )
                results.append((document, status))
                
            except Exception as e:
                logger.error(f"Failed to process file '{file.filename}': {str(e)}")
                # Create failed status for this file
                failed_status = ProcessingStatus(
                    document_id=str(uuid.uuid4()),
                    status="failed",
                    stage="file_processing",
                    error_message=str(e),
                )
                failed_status.mark_failed(str(e))
                results.append((None, failed_status))
        
        return results

    async def get_processing_status(self, document_id: str) -> Optional[ProcessingStatus]:
        """Get processing status for a document.
        
        Args:
            document_id: ID of the document
            
        Returns:
            ProcessingStatus if found, None otherwise
        """
        return self._processing_status.get(document_id)

    async def _validate_file(self, file: UploadFile) -> None:
        """Validate uploaded file.
        
        Args:
            file: The file to validate
            
        Raises:
            ValidationError: If file validation fails
        """
        # Check if file has content
        if not file.filename:
            raise ValidationError("File must have a filename", field="filename")
        
        # Check file extension
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in self.SUPPORTED_TEXT_TYPES:
            raise ValidationError(
                f"Unsupported file type: {file_ext}. "
                f"Supported types: {list(self.SUPPORTED_TEXT_TYPES.keys())}",
                field="file_type",
                value=file_ext
            )
        
        # Check file size
        if hasattr(file, 'size') and file.size:
            if file.size > self.MAX_FILE_SIZE:
                raise ValidationError(
                    f"File size ({file.size} bytes) exceeds maximum "
                    f"allowed size ({self.MAX_FILE_SIZE} bytes)",
                    field="file_size",
                    value=file.size
                )

    async def _extract_text_content(self, file: UploadFile) -> str:
        """Extract text content from uploaded file.
        
        Args:
            file: The file to extract text from
            
        Returns:
            Extracted text content
            
        Raises:
            DocumentProcessingError: If text extraction fails
        """
        try:
            # Read file content
            content_bytes = await file.read()
            
            # Detect encoding
            encoding_result = chardet.detect(content_bytes)
            encoding = encoding_result.get('encoding', 'utf-8')
            
            # Decode content
            try:
                content = content_bytes.decode(encoding)
            except UnicodeDecodeError:
                # Fallback to utf-8 with error replacement
                content = content_bytes.decode('utf-8', errors='replace')
                logger.warning(
                    f"Used fallback encoding for file '{file.filename}'"
                )
            
            # Basic content validation
            if not content.strip():
                raise DocumentProcessingError(
                    f"File '{file.filename}' appears to be empty",
                    stage="text_extraction"
                )
            
            return content.strip()
            
        except Exception as e:
            if isinstance(e, DocumentProcessingError):
                raise
            
            raise DocumentProcessingError(
                f"Failed to extract text from file '{file.filename}': {str(e)}",
                stage="text_extraction"
            ) from e

    async def _process_document_chunks(
        self,
        document: Document,
        status: ProcessingStatus,
        collection_name: str,
    ) -> None:
        """Process document into chunks and store in vector database.
        
        Args:
            document: The document to process
            status: Processing status to update
            collection_name: Name of the collection to store in
            
        Raises:
            DocumentProcessingError: If chunk processing fails
        """
        try:
            # Create text chunks
            chunk_data = self.text_chunker.chunk_text(
                document.content,
                metadata=document.metadata
            )
            
            if len(chunk_data) > settings.max_chunks_per_document:
                logger.warning(
                    f"Document {document.id} has {len(chunk_data)} chunks, "
                    f"exceeding maximum of {settings.max_chunks_per_document}"
                )
                chunk_data = chunk_data[:settings.max_chunks_per_document]
            
            status.progress = 0.5
            status.stage = "embedding_generation"
            
            # Create chunk models
            chunks: List[DocumentChunkModel] = []
            chunk_texts: List[str] = []
            
            for chunk_info in chunk_data:
                chunk = DocumentChunkModel(
                    document_id=document.id,
                    content=chunk_info["content"],
                    metadata=chunk_info["metadata"],
                    chunk_index=chunk_info["chunk_index"],
                    start_position=chunk_info["start_position"],
                    end_position=chunk_info["end_position"],
                )
                chunks.append(chunk)
                chunk_texts.append(chunk.content)
            
            status.chunks_created = len(chunks)
            status.progress = 0.6
            
            # Generate embeddings for all chunks
            embeddings = await embedding_service.generate_batch_embeddings(chunk_texts)
            
            # Add embeddings to chunks
            for i, chunk in enumerate(chunks):
                if i < len(embeddings):
                    chunk.embedding = embeddings[i]
            
            status.progress = 0.8
            status.stage = "vector_storage"
            
            # Store chunks in vector database
            await vector_store.store_chunks(chunks, collection_name)
            
            status.vectors_stored = len(chunks)
            status.progress = 0.9
            
            logger.info(
                f"Successfully processed document {document.id} "
                f"into {len(chunks)} chunks with embeddings"
            )
            
        except Exception as e:
            raise DocumentProcessingError(
                f"Failed to process document chunks: {str(e)}",
                document_id=document.id,
                stage="chunk_processing"
            ) from e

    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the document processor.
        
        Returns:
            Dictionary with health status information
        """
        try:
            # Check dependencies
            embedding_health = await embedding_service.health_check()
            vector_store_health = await vector_store.health_check()
            
            # Check text chunker
            chunker_healthy = self.text_chunker is not None
            
            # Overall health
            is_healthy = (
                embedding_health.get("status") == "healthy" and
                vector_store_health.get("status") == "healthy" and
                chunker_healthy
            )
            
            return {
                "status": "healthy" if is_healthy else "unhealthy",
                "components": {
                    "text_chunker": "healthy" if chunker_healthy else "unhealthy",
                    "embedding_service": embedding_health,
                    "vector_store": vector_store_health,
                },
                "supported_file_types": list(self.SUPPORTED_TEXT_TYPES.keys()),
                "max_file_size": self.MAX_FILE_SIZE,
                "active_processing_jobs": len(self._processing_status),
            }
            
        except Exception as e:
            logger.error(f"Document processor health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "components": {
                    "text_chunker": "unknown",
                    "embedding_service": "unknown",
                    "vector_store": "unknown",
                },
            }

    async def cleanup(self) -> None:
        """Cleanup resources."""
        try:
            # Clear processing status
            self._processing_status.clear()
            
            # Cleanup dependencies
            await embedding_service.cleanup()
            await vector_store.cleanup()
            
            self.text_chunker = None
            
            logger.info("Document processor cleanup completed")
            
        except Exception as e:
            logger.error(f"Error during document processor cleanup: {str(e)}")

# Global document processor instance
document_processor = DocumentProcessor()
