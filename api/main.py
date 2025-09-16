"""Main FastAPI application entry point."""

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import settings
from .models import ErrorResponse
from .utils.exceptions import RAGException

# Configure logging
logging.basicConfig(level=getattr(logging, settings.log_level))
logger = logging.getLogger(__name__)

# Application startup time
startup_time = datetime.utcnow()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting RAG API application")
    
    try:
        # Initialize services
        from .services.embeddings import embedding_service
        from .services.vectorstore import vector_store
        from .services.llm import llm_service
        from .services.document_processor import document_processor
        
        logger.info("Initializing embedding service...")
        await embedding_service.initialize()
        
        logger.info("Initializing vector store...")
        await vector_store.initialize()
        
        logger.info("Initializing LLM service...")
        await llm_service.initialize()
        
        logger.info("Initializing document processor...")
        await document_processor.initialize()
        
        logger.info("All services initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {str(e)}")
        # Continue startup even if some services fail to initialize
        # Individual endpoints will handle service initialization as needed
    
    yield
    
    # Shutdown
    logger.info("Shutting down RAG API application")
    
    try:
        # Cleanup services
        logger.info("Cleaning up services...")
        await document_processor.cleanup()
        await embedding_service.cleanup()
        await vector_store.cleanup()
        await llm_service.cleanup()
        
        logger.info("Service cleanup completed")
        
    except Exception as e:
        logger.error(f"Error during service cleanup: {str(e)}")

# Create FastAPI application
app = FastAPI(
    title="RAG API",
    description="Local RAG implementation with Ollama and Qdrant",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add processing time header to responses."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response

@app.exception_handler(RAGException)
async def rag_exception_handler(request: Request, exc: RAGException) -> JSONResponse:
    """Handle custom RAG exceptions."""
    logger.error(f"RAG Exception: {exc.message}", extra={"details": exc.details})
    
    status_code = 400
    if "NotFound" in exc.error_code:
        status_code = 404
    elif "Authentication" in exc.error_code:
        status_code = 401
    elif "Authorization" in exc.error_code:
        status_code = 403
    elif "RateLimit" in exc.error_code:
        status_code = 429
    elif "ServiceUnavailable" in exc.error_code:
        status_code = 503
    
    error_response = ErrorResponse(
        error=exc.error_code,
        message=exc.message,
        details=exc.details,
        timestamp=datetime.utcnow(),
    )
    
    return JSONResponse(
        status_code=status_code,
        content=error_response.dict(),
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    
    error_response = ErrorResponse(
        error="InternalServerError",
        message="An internal server error occurred",
        timestamp=datetime.utcnow(),
    )
    
    return JSONResponse(
        status_code=500,
        content=error_response.dict(),
    )

@app.get("/")
async def root() -> Dict[str, Any]:
    """Root endpoint with basic API information."""
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    
    return {
        "message": "RAG API is running",
        "version": "0.1.0",
        "status": "healthy",
        "uptime": uptime,
        "docs_url": "/docs",
        "redoc_url": "/redoc",
    }

@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Basic health check endpoint."""
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    
    # TODO: Add actual service health checks
    services = [
        {
            "name": "api",
            "status": "healthy",
            "details": {"uptime": uptime},
        }
    ]
    
    return {
        "status": "healthy",
        "services": services,
        "timestamp": datetime.utcnow().isoformat(),
        "uptime": uptime,
        "version": "0.1.0",
    }

# Import and include routers
from .routers import health_router, ingest_router, query_router

app.include_router(health_router, prefix="/api/v1/health", tags=["health"])
app.include_router(ingest_router, prefix="/api/v1/ingest", tags=["ingestion"])
app.include_router(query_router, prefix="/api/v1/query", tags=["query"])

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.is_development,
        log_level=settings.log_level.lower(),
    )
