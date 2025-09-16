"""Custom exception classes for the RAG API."""

from typing import Any, Dict, Optional

class RAGException(Exception):
    """Base exception class for RAG API errors."""

    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize RAG exception.
        
        Args:
            message: Human-readable error message
            error_code: Machine-readable error code
            details: Additional error details
        """
        super().__init__(message)
        self.message = message
        self.error_code = error_code or self.__class__.__name__
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary representation."""
        return {
            "error": self.error_code,
            "message": self.message,
            "details": self.details,
        }

class VectorStoreError(RAGException):
    """Raised when vector store operations fail."""
    
    def __init__(
        self,
        message: str,
        operation: Optional[str] = None,
        collection: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize vector store error.
        
        Args:
            message: Error message
            operation: The operation that failed
            collection: The collection involved
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if operation:
            details["operation"] = operation
        if collection:
            details["collection"] = collection
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class EmbeddingError(RAGException):
    """Raised when embedding generation fails."""
    
    def __init__(
        self,
        message: str,
        model: Optional[str] = None,
        text_length: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize embedding error.
        
        Args:
            message: Error message
            model: The embedding model that failed
            text_length: Length of text that failed to embed
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if model:
            details["model"] = model
        if text_length is not None:
            details["text_length"] = text_length
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class LLMError(RAGException):
    """Raised when LLM operations fail."""
    
    def __init__(
        self,
        message: str,
        model: Optional[str] = None,
        prompt_length: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize LLM error.
        
        Args:
            message: Error message
            model: The LLM model that failed
            prompt_length: Length of prompt that failed
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if model:
            details["model"] = model
        if prompt_length is not None:
            details["prompt_length"] = prompt_length
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class DocumentProcessingError(RAGException):
    """Raised when document processing fails."""
    
    def __init__(
        self,
        message: str,
        document_id: Optional[str] = None,
        stage: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize document processing error.
        
        Args:
            message: Error message
            document_id: ID of document that failed to process
            stage: Processing stage where error occurred
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if document_id:
            details["document_id"] = document_id
        if stage:
            details["stage"] = stage
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class ValidationError(RAGException):
    """Raised when input validation fails."""
    
    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize validation error.
        
        Args:
            message: Error message
            field: The field that failed validation
            value: The invalid value
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if field:
            details["field"] = field
        if value is not None:
            details["value"] = str(value)
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class ConfigurationError(RAGException):
    """Raised when configuration is invalid."""
    
    def __init__(
        self,
        message: str,
        setting: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize configuration error.
        
        Args:
            message: Error message
            setting: The configuration setting that is invalid
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if setting:
            details["setting"] = setting
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class ServiceUnavailableError(RAGException):
    """Raised when an external service is unavailable."""
    
    def __init__(
        self,
        message: str,
        service: Optional[str] = None,
        endpoint: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize service unavailable error.
        
        Args:
            message: Error message
            service: The service that is unavailable
            endpoint: The specific endpoint that failed
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if service:
            details["service"] = service
        if endpoint:
            details["endpoint"] = endpoint
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class RateLimitError(RAGException):
    """Raised when rate limits are exceeded."""
    
    def __init__(
        self,
        message: str,
        limit: Optional[int] = None,
        window: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize rate limit error.
        
        Args:
            message: Error message
            limit: The rate limit that was exceeded
            window: The time window for the rate limit
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if limit is not None:
            details["limit"] = limit
        if window is not None:
            details["window"] = window
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class AuthenticationError(RAGException):
    """Raised when authentication fails."""
    pass

class AuthorizationError(RAGException):
    """Raised when authorization fails."""
    pass

class NotFoundError(RAGException):
    """Raised when a requested resource is not found."""
    
    def __init__(
        self,
        message: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize not found error.
        
        Args:
            message: Error message
            resource_type: Type of resource that was not found
            resource_id: ID of resource that was not found
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if resource_type:
            details["resource_type"] = resource_type
        if resource_id:
            details["resource_id"] = resource_id
        kwargs["details"] = details
        super().__init__(message, **kwargs)

class DuplicateError(RAGException):
    """Raised when attempting to create a duplicate resource."""
    
    def __init__(
        self,
        message: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize duplicate error.
        
        Args:
            message: Error message
            resource_type: Type of resource that is duplicate
            resource_id: ID of duplicate resource
            **kwargs: Additional arguments for parent class
        """
        details = kwargs.get("details", {})
        if resource_type:
            details["resource_type"] = resource_type
        if resource_id:
            details["resource_id"] = resource_id
        kwargs["details"] = details
        super().__init__(message, **kwargs)
