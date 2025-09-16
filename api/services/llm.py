"""LLM service for Ollama integration."""

import json
import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from ..config import settings
from ..utils.exceptions import RAGException

logger = logging.getLogger(__name__)

class LLMService:
    """Service for interacting with Ollama LLM."""

    def __init__(self):
        """Initialize the LLM service."""
        self.base_url = settings.ollama_url
        self.model_name = settings.llm_model
        self.timeout = settings.ollama_timeout
        self.client: Optional[httpx.AsyncClient] = None

    async def initialize(self) -> None:
        """Initialize the LLM service."""
        try:
            logger.info(f"Initializing LLM service with model: {self.model_name}")
            
            # Create HTTP client
            self.client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout
            )
            
            # Check if Ollama is available
            await self._health_check_ollama()
            
            # Check if model is available
            await self._ensure_model_available()
            
            logger.info("LLM service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM service: {str(e)}")
            raise RAGException(
                error_code="LLMServiceInitializationError",
                message="Failed to initialize LLM service",
                details={"error": str(e), "model": self.model_name, "base_url": self.base_url}
            )

    async def _health_check_ollama(self) -> None:
        """Check if Ollama server is available."""
        try:
            response = await self.client.get("/api/tags")
            response.raise_for_status()
            logger.info("Ollama server is available")
        except Exception as e:
            raise RAGException(
                error_code="OllamaConnectionError",
                message="Cannot connect to Ollama server",
                details={"error": str(e), "base_url": self.base_url}
            )

    async def _ensure_model_available(self) -> None:
        """Ensure the specified model is available."""
        try:
            # Get list of available models
            response = await self.client.get("/api/tags")
            response.raise_for_status()
            
            models_data = response.json()
            available_models = [model["name"] for model in models_data.get("models", [])]
            
            if self.model_name not in available_models:
                logger.warning(f"Model {self.model_name} not found. Available models: {available_models}")
                
                # Try to pull the model
                logger.info(f"Attempting to pull model: {self.model_name}")
                await self._pull_model()
            else:
                logger.info(f"Model {self.model_name} is available")
                
        except Exception as e:
            if isinstance(e, RAGException):
                raise
            raise RAGException(
                error_code="ModelAvailabilityError",
                message="Failed to check model availability",
                details={"error": str(e), "model": self.model_name}
            )

    async def _pull_model(self) -> None:
        """Pull the model from Ollama registry."""
        try:
            logger.info(f"Pulling model {self.model_name}...")
            
            # Start model pull
            response = await self.client.post(
                "/api/pull",
                json={"name": self.model_name},
                timeout=600  # 10 minutes for model download
            )
            response.raise_for_status()
            
            # The response is a stream of JSON objects
            for line in response.text.split('\n'):
                if line.strip():
                    try:
                        data = json.loads(line)
                        if data.get("status"):
                            logger.info(f"Model pull status: {data['status']}")
                        if data.get("error"):
                            raise RAGException(
                                error_code="ModelPullError",
                                message="Failed to pull model",
                                details={"error": data["error"], "model": self.model_name}
                            )
                    except json.JSONDecodeError:
                        continue
            
            logger.info(f"Successfully pulled model {self.model_name}")
            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
            raise RAGException(
                error_code="ModelPullError",
                message="Failed to pull model from registry",
                details={"error": str(e), "model": self.model_name}
            )

    async def generate_answer(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.1
    ) -> str:
        """Generate an answer using the LLM with context.
        
        Args:
            query: User query
            context: Context string
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generated answer string
            
        Raises:
            RAGException: If answer generation fails
        """
        context_list = [context] if context else []
        result = await self.generate_response(
            query=query,
            context=context_list,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return result.get("response", "")

    async def generate_response(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        """Generate a response using the LLM.
        
        Args:
            query: User query
            context: List of context chunks
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Dictionary with generated response and metadata
            
        Raises:
            RAGException: If response generation fails
        """
        if not self.client:
            raise RAGException(
                error_code="LLMServiceNotInitialized",
                message="LLM service not initialized",
                details={"model": self.model_name}
            )
            
        if not query or not query.strip():
            raise RAGException(
                error_code="EmptyQueryError",
                message="Query cannot be empty",
                details={"query": query}
            )

        try:
            start_time = time.time()
            
            # Prepare context text
            context_text = ""
            if context:
                context_text = "\n\n".join([f"Context {i+1}: {chunk}" for i, chunk in enumerate(context)])
            
            # Build prompt
            if system_prompt is None:
                system_prompt = """You are a helpful AI assistant. Use the provided context to answer the user's question accurately and comprehensively. 

Guidelines:
- Base your answer primarily on the provided context
- If the context doesn't contain enough information, say so clearly
- Be concise but thorough
- Maintain a helpful and professional tone
- If asked about something not in the context, acknowledge the limitation"""

            prompt = f"""System: {system_prompt}

Context:
{context_text}

User Question: {query}

Please provide a helpful answer based on the context above."""

            # Prepare request payload
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                    "stop": ["Human:", "User:", "Assistant:"]
                },
                "stream": False
            }
            
            logger.info(f"Sending request to Ollama for model {self.model_name}")
            logger.debug(f"Prompt length: {len(prompt)} characters")
            
            # Make request to Ollama
            response = await self.client.post(
                "/api/generate",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            response_data = response.json()
            
            logger.info("Received response from Ollama")
            
            # Check for errors in response
            if "error" in response_data:
                raise RAGException(
                    error_code="LLMGenerationError",
                    message="Error from Ollama during response generation",
                    details={"error": response_data["error"], "model": self.model_name}
                )
            
            # Extract generated text
            generated_text = response_data.get("response", "").strip()
            if not generated_text:
                raise RAGException(
                    error_code="EmptyResponseError",
                    message="Received empty response from LLM",
                    details={"model": self.model_name, "response_data": response_data}
                )
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Prepare response
            result = {
                "response": generated_text,
                "model": self.model_name,
                "processing_time": processing_time,
                "usage": {
                    "prompt_tokens": response_data.get("prompt_eval_count", 0),
                    "completion_tokens": response_data.get("eval_count", 0),
                    "total_tokens": response_data.get("prompt_eval_count", 0) + response_data.get("eval_count", 0)
                },
                "context_used": len(context) > 0,
                "context_chunks": len(context)
            }
            
            logger.info(f"Generated response in {processing_time:.2f}s with {len(generated_text)} characters")
            return result
            
        except httpx.TimeoutException:
            raise RAGException(
                error_code="LLMTimeoutError",
                message="Request to LLM timed out",
                details={"model": self.model_name, "timeout": self.timeout}
            )
        except httpx.HTTPStatusError as e:
            raise RAGException(
                error_code="LLMHTTPError",
                message="HTTP error from LLM service",
                details={
                    "model": self.model_name,
                    "status_code": e.response.status_code,
                    "response": e.response.text
                }
            )
        except Exception as e:
            if isinstance(e, RAGException):
                raise
            logger.error(f"Unexpected error during LLM generation: {str(e)}")
            raise RAGException(
                error_code="LLMUnexpectedError",
                message="Unexpected error during response generation",
                details={"error": str(e), "model": self.model_name}
            )

    async def generate_streaming_response(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.1
    ) -> Any:
        """Generate a streaming response using the LLM.
        
        Args:
            query: User query
            context: List of context chunks
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Yields:
            Dictionary chunks with partial responses
            
        Raises:
            RAGException: If response generation fails
        """
        if not self.client:
            raise RAGException(
                error_code="LLMServiceNotInitialized",
                message="LLM service not initialized",
                details={"model": self.model_name}
            )
            
        if not query or not query.strip():
            raise RAGException(
                error_code="EmptyQueryError",
                message="Query cannot be empty",
                details={"query": query}
            )

        try:
            # Prepare context text
            context_text = ""
            if context:
                context_text = "\n\n".join([f"Context {i+1}: {chunk}" for i, chunk in enumerate(context)])
            
            # Build prompt
            if system_prompt is None:
                system_prompt = """You are a helpful AI assistant. Use the provided context to answer the user's question accurately and comprehensively. 

Guidelines:
- Base your answer primarily on the provided context
- If the context doesn't contain enough information, say so clearly
- Be concise but thorough
- Maintain a helpful and professional tone
- If asked about something not in the context, acknowledge the limitation"""

            prompt = f"""System: {system_prompt}

Context:
{context_text}

User Question: {query}

Please provide a helpful answer based on the context above."""

            # Prepare request payload for streaming
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                    "stop": ["Human:", "User:", "Assistant:"]
                },
                "stream": True
            }
            
            logger.info(f"Starting streaming request to Ollama for model {self.model_name}")
            
            # Make streaming request to Ollama
            async with self.client.stream(
                "POST",
                "/api/generate",
                json=payload,
                timeout=self.timeout
            ) as response:
                response.raise_for_status()
                
                accumulated_text = ""
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            
                            if data.get("error"):
                                raise RAGException(
                                    error_code="LLMGenerationError",
                                    message="Error from Ollama during streaming",
                                    details={"error": data["error"], "model": self.model_name}
                                )
                            
                            if "response" in data:
                                chunk_text = data["response"]
                                accumulated_text += chunk_text
                                
                                yield {
                                    "chunk": chunk_text,
                                    "accumulated": accumulated_text,
                                    "done": data.get("done", False),
                                    "model": self.model_name
                                }
                                
                                if data.get("done", False):
                                    logger.info(f"Streaming completed with {len(accumulated_text)} characters")
                                    break
                                    
                        except json.JSONDecodeError:
                            continue
                            
        except Exception as e:
            if isinstance(e, RAGException):
                raise
            logger.error(f"Error during streaming generation: {str(e)}")
            raise RAGException(
                error_code="LLMStreamingError",
                message="Error during streaming response generation",
                details={"error": str(e), "model": self.model_name}
            )

    async def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model.
        
        Returns:
            Dictionary with model information
            
        Raises:
            RAGException: If model information cannot be retrieved
        """
        if not self.client:
            raise RAGException(
                error_code="LLMServiceNotInitialized",
                message="LLM service not initialized",
                details={"model": self.model_name}
            )

        try:
            response = await self.client.post(
                "/api/show",
                json={"name": self.model_name}
            )
            response.raise_for_status()
            model_info = response.json()
            
            return {
                "name": model_info.get("name", self.model_name),
                "size": model_info.get("size", 0),
                "digest": model_info.get("digest", ""),
                "details": model_info.get("details", {}),
                "model_info": model_info.get("model_info", {})
            }
            
        except Exception as e:
            logger.error(f"Failed to get model info: {str(e)}")
            raise RAGException(
                error_code="ModelInfoError",
                message="Failed to retrieve model information",
                details={"error": str(e), "model": self.model_name}
            )

    async def list_available_models(self) -> List[Dict[str, Any]]:
        """List all available models in Ollama.
        
        Returns:
            List of available models with their information
            
        Raises:
            RAGException: If models cannot be listed
        """
        if not self.client:
            raise RAGException(
                error_code="LLMServiceNotInitialized",
                message="LLM service not initialized"
            )

        try:
            response = await self.client.get("/api/tags")
            response.raise_for_status()
            
            models_data = response.json()
            models = models_data.get("models", [])
            
            return [
                {
                    "name": model.get("name", ""),
                    "size": model.get("size", 0),
                    "digest": model.get("digest", ""),
                    "modified_at": model.get("modified_at", "")
                }
                for model in models
            ]
            
        except Exception as e:
            logger.error(f"Failed to list models: {str(e)}")
            raise RAGException(
                error_code="ModelListError",
                message="Failed to list available models",
                details={"error": str(e)}
            )

    async def health_check(self) -> Dict[str, Any]:
        """Perform a health check of the LLM service.
        
        Returns:
            Dictionary with health status information
        """
        try:
            if not self.client:
                return {
                    "status": "unhealthy",
                    "error": "LLM service not initialized",
                    "model": self.model_name
                }
            
            # Check Ollama connectivity
            response = await self.client.get("/api/tags")
            response.raise_for_status()
            
            # Check model availability
            models_data = response.json()
            available_models = [model["name"] for model in models_data.get("models", [])]
            model_available = self.model_name in available_models
            
            return {
                "status": "healthy" if model_available else "degraded",
                "model": self.model_name,
                "model_available": model_available,
                "available_models": available_models,
                "ollama_version": models_data.get("version", "unknown")
            }
            
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "model": self.model_name
            }

    async def cleanup(self) -> None:
        """Cleanup resources."""
        await self.close()

    async def close(self) -> None:
        """Close the LLM service and cleanup resources."""
        if self.client:
            await self.client.aclose()
            self.client = None
            logger.info("LLM service closed successfully")

    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()


# Global LLM service instance
llm_service = LLMService()
