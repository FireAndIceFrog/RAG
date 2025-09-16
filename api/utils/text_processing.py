"""Text processing utilities for document chunking and preprocessing."""

import re
from typing import Any, Dict, List, Optional, Tuple

from langchain.text_splitter import RecursiveCharacterTextSplitter

from ..config import settings
from .exceptions import DocumentProcessingError, ValidationError

class TextChunker:
    """Text chunking utility with configurable strategies."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
        length_function: callable = len,
    ) -> None:
        """Initialize text chunker.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting
            length_function: Function to measure text length
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        
        # Default separators for hierarchical splitting
        self.separators = separators or [
            "\n\n",  # Paragraphs
            "\n",    # Lines
            ". ",    # Sentences
            "! ",    # Exclamations
            "? ",    # Questions
            "; ",    # Semicolons
            ", ",    # Commas
            " ",     # Spaces
            "",      # Characters
        ]
        
        self._validate_parameters()
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=self.length_function,
            separators=self.separators,
        )

    def _validate_parameters(self) -> None:
        """Validate chunking parameters."""
        if self.chunk_size <= 0:
            raise ValidationError("chunk_size must be positive", field="chunk_size")
        
        if self.chunk_overlap < 0:
            raise ValidationError("chunk_overlap cannot be negative", field="chunk_overlap")
        
        if self.chunk_overlap >= self.chunk_size:
            raise ValidationError(
                "chunk_overlap must be less than chunk_size",
                field="chunk_overlap"
            )

    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Split text into chunks with metadata.
        
        Args:
            text: The text to chunk
            metadata: Additional metadata to include with chunks
            
        Returns:
            List of chunk dictionaries with content, metadata, and positions
            
        Raises:
            DocumentProcessingError: If text chunking fails
        """
        if not text.strip():
            raise ValidationError("Text cannot be empty", field="text")
        
        try:
            # Clean and preprocess text
            cleaned_text = self._preprocess_text(text)
            
            # Split text into chunks
            chunks = self._text_splitter.split_text(cleaned_text)
            
            # Create chunk objects with metadata and positions
            chunk_objects = []
            current_position = 0
            
            for i, chunk_content in enumerate(chunks):
                # Find the actual position in the original text
                start_pos = cleaned_text.find(chunk_content, current_position)
                if start_pos == -1:
                    # Fallback to current position if exact match not found
                    start_pos = current_position
                
                end_pos = start_pos + len(chunk_content)
                
                chunk_metadata = {
                    "chunk_index": i,
                    "start_position": start_pos,
                    "end_position": end_pos,
                    "length": len(chunk_content),
                    "word_count": len(chunk_content.split()),
                }
                
                # Add original metadata
                if metadata:
                    chunk_metadata.update(metadata)
                
                chunk_objects.append({
                    "content": chunk_content,
                    "metadata": chunk_metadata,
                    "chunk_index": i,
                    "start_position": start_pos,
                    "end_position": end_pos,
                })
                
                current_position = end_pos - self.chunk_overlap
            
            return chunk_objects
            
        except Exception as e:
            raise DocumentProcessingError(
                f"Failed to chunk text: {str(e)}",
                stage="text_chunking"
            ) from e

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text before chunking.
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Cleaned and preprocessed text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters except newlines and tabs
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Remove trailing whitespace from lines
        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        
        return text.strip()

    def estimate_chunks(self, text: str) -> int:
        """Estimate the number of chunks that will be created.
        
        Args:
            text: The text to estimate chunks for
            
        Returns:
            Estimated number of chunks
        """
        if not text.strip():
            return 0
        
        text_length = self.length_function(text)
        effective_chunk_size = self.chunk_size - self.chunk_overlap
        
        if effective_chunk_size <= 0:
            return 1
        
        estimated_chunks = max(1, (text_length + effective_chunk_size - 1) // effective_chunk_size)
        return estimated_chunks

class SmartTextChunker(TextChunker):
    """Enhanced text chunker with semantic awareness."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize smart text chunker."""
        super().__init__(**kwargs)
        
        # Sentence boundary patterns
        self.sentence_patterns = [
            r'(?<=[.!?])\s+(?=[A-Z])',  # After sentence punctuation
            r'(?<=\w\.)\s+(?=[A-Z])',   # After abbreviations
            r'(?<=[.!?])\s*\n+',        # Sentence break with newline
        ]
        
        # Paragraph patterns
        self.paragraph_patterns = [
            r'\n\s*\n',  # Empty lines
            r'\n(?=\s*[A-Z])',  # Line break before capital letter
        ]

    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Split text with semantic awareness.
        
        Args:
            text: The text to chunk
            metadata: Additional metadata to include with chunks
            
        Returns:
            List of semantically-aware chunks
        """
        # First, try semantic chunking
        try:
            return self._semantic_chunk(text, metadata)
        except Exception:
            # Fall back to standard chunking
            return super().chunk_text(text, metadata)

    def _semantic_chunk(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Perform semantic-aware chunking.
        
        Args:
            text: The text to chunk
            metadata: Additional metadata
            
        Returns:
            List of semantic chunks
        """
        cleaned_text = self._preprocess_text(text)
        
        # First split by paragraphs
        paragraphs = self._split_by_paragraphs(cleaned_text)
        
        chunks = []
        current_chunk = ""
        current_position = 0
        chunk_index = 0
        
        for paragraph in paragraphs:
            paragraph_start = cleaned_text.find(paragraph, current_position)
            
            # If adding this paragraph would exceed chunk size, finalize current chunk
            if (current_chunk and 
                len(current_chunk) + len(paragraph) > self.chunk_size):
                
                # Finalize current chunk
                chunk_end = paragraph_start
                chunks.append(self._create_chunk(
                    current_chunk,
                    chunk_index,
                    current_position,
                    chunk_end,
                    metadata
                ))
                
                chunk_index += 1
                current_chunk = ""
                current_position = max(0, chunk_end - self.chunk_overlap)
            
            # Add paragraph to current chunk
            if current_chunk:
                current_chunk += "\n\n" + paragraph
            else:
                current_chunk = paragraph
                if not current_position:
                    current_position = paragraph_start
        
        # Add final chunk if it exists
        if current_chunk:
            chunks.append(self._create_chunk(
                current_chunk,
                chunk_index,
                current_position,
                len(cleaned_text),
                metadata
            ))
        
        return chunks

    def _split_by_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs.
        
        Args:
            text: Text to split
            
        Returns:
            List of paragraphs
        """
        # Split by double newlines first
        paragraphs = re.split(r'\n\s*\n', text)
        
        # Clean up paragraphs
        cleaned_paragraphs = []
        for para in paragraphs:
            para = para.strip()
            if para:
                cleaned_paragraphs.append(para)
        
        return cleaned_paragraphs

    def _create_chunk(
        self,
        content: str,
        index: int,
        start_pos: int,
        end_pos: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a chunk object.
        
        Args:
            content: Chunk content
            index: Chunk index
            start_pos: Start position in text
            end_pos: End position in text
            metadata: Additional metadata
            
        Returns:
            Chunk dictionary
        """
        chunk_metadata = {
            "chunk_index": index,
            "start_position": start_pos,
            "end_position": end_pos,
            "length": len(content),
            "word_count": len(content.split()),
            "sentence_count": len(re.findall(r'[.!?]+', content)),
        }
        
        if metadata:
            chunk_metadata.update(metadata)
        
        return {
            "content": content.strip(),
            "metadata": chunk_metadata,
            "chunk_index": index,
            "start_position": start_pos,
            "end_position": end_pos,
        }

def create_text_chunker(
    strategy: str = "smart",
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    **kwargs: Any,
) -> TextChunker:
    """Factory function to create text chunkers.
    
    Args:
        strategy: Chunking strategy ("basic" or "smart")
        chunk_size: Chunk size (uses settings default if None)
        chunk_overlap: Chunk overlap (uses settings default if None)
        **kwargs: Additional arguments for the chunker
        
    Returns:
        Text chunker instance
        
    Raises:
        ValidationError: If strategy is unknown
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap
    
    if strategy == "basic":
        return TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            **kwargs
        )
    elif strategy == "smart":
        return SmartTextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            **kwargs
        )
    else:
        raise ValidationError(
            f"Unknown chunking strategy: {strategy}",
            field="strategy",
            value=strategy
        )

def extract_text_statistics(text: str) -> Dict[str, Any]:
    """Extract statistics from text.
    
    Args:
        text: Text to analyze
        
    Returns:
        Dictionary of text statistics
    """
    if not text:
        return {
            "char_count": 0,
            "word_count": 0,
            "sentence_count": 0,
            "paragraph_count": 0,
            "line_count": 0,
        }
    
    # Basic counts
    char_count = len(text)
    word_count = len(text.split())
    line_count = text.count('\n') + 1
    
    # Sentence count (approximate)
    sentence_count = len(re.findall(r'[.!?]+', text))
    
    # Paragraph count (approximate)
    paragraph_count = len(re.split(r'\n\s*\n', text.strip()))
    
    return {
        "char_count": char_count,
        "word_count": word_count,
        "sentence_count": sentence_count,
        "paragraph_count": paragraph_count,
        "line_count": line_count,
        "avg_words_per_sentence": word_count / max(1, sentence_count),
        "avg_chars_per_word": char_count / max(1, word_count),
    }
