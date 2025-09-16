"""Health check endpoints for the RAG API."""

import logging
import time
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Query

from ..models.requests import HealthCheckRequest
from ..models.responses import HealthResponse, ServiceHealth
from ..services.document_processor import document_processor
from ..services.embeddings import embedding_service
from ..services.vectorstore import vector_store
from ..services.llm import llm_service

logger = logging.getLogger(__name__)

router = APIRouter()

# Application startup time for uptime calculation
startup_time = datetime.utcnow()

@router.get("/", response_model=HealthResponse)
async def comprehensive_health_check(
    services: Optional[List[str]] = Query(
        default=None,
        description="Specific services to check (api, embedding, vectorstore, llm, document_processor)"
    ),
    detailed: bool = Query(
        default=False,
        description="Whether to return detailed health information"
    ),
) -> HealthResponse:
    """Comprehensive health check for all RAG services.
    
    Args:
        services: Optional list of specific services to check
        detailed: Whether to include detailed information
        
    Returns:
        HealthResponse with overall system health
    """
    start_time = time.time()
    
    # Calculate uptime
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    
    # Define services to check
    services_to_check = services or ["api", "embedding", "vectorstore", "llm", "document_processor"]
    
    service_health_list = []
    overall_healthy = True
    
    # Check API service (always healthy if we're responding)
    if "api" in services_to_check:
        api_health = ServiceHealth(
            name="api",
            status="healthy",
            latency=time.time() - start_time,
            details={
                "uptime": uptime,
                "version": "0.1.0",
                "endpoints_active": True,
            } if detailed else {},
        )
        service_health_list.append(api_health)
    
    # Check embedding service
    if "embedding" in services_to_check:
        try:
            embedding_health_data = await embedding_service.health_check()
            embedding_health = ServiceHealth(
                name="embedding",
                status=embedding_health_data.get("status", "unknown"),
                latency=embedding_health_data.get("latency"),
                details=embedding_health_data if detailed else {},
            )
            service_health_list.append(embedding_health)
            
            if embedding_health.status != "healthy":
                overall_healthy = False
                
        except Exception as e:
            logger.error(f"Embedding service health check failed: {str(e)}")
            embedding_health = ServiceHealth(
                name="embedding",
                status="unhealthy",
                details={"error": str(e)} if detailed else {},
            )
            service_health_list.append(embedding_health)
            overall_healthy = False
    
    # Check vector store service
    if "vectorstore" in services_to_check:
        try:
            vectorstore_health_data = await vector_store.health_check()
            vectorstore_health = ServiceHealth(
                name="vectorstore",
                status=vectorstore_health_data.get("status", "unknown"),
                latency=vectorstore_health_data.get("latency"),
                details=vectorstore_health_data if detailed else {},
            )
            service_health_list.append(vectorstore_health)
            
            if vectorstore_health.status != "healthy":
                overall_healthy = False
                
        except Exception as e:
            logger.error(f"Vector store health check failed: {str(e)}")
            vectorstore_health = ServiceHealth(
                name="vectorstore",
                status="unhealthy",
                details={"error": str(e)} if detailed else {},
            )
            service_health_list.append(vectorstore_health)
            overall_healthy = False
    
    # Check LLM service
    if "llm" in services_to_check:
        try:
            llm_health_data = await llm_service.health_check()
            llm_health = ServiceHealth(
                name="llm",
                status=llm_health_data.get("status", "unknown"),
                latency=llm_health_data.get("latency"),
                details=llm_health_data if detailed else {},
            )
            service_health_list.append(llm_health)
            
            if llm_health.status != "healthy":
                overall_healthy = False
                
        except Exception as e:
            logger.error(f"LLM service health check failed: {str(e)}")
            llm_health = ServiceHealth(
                name="llm",
                status="unhealthy",
                details={"error": str(e)} if detailed else {},
            )
            service_health_list.append(llm_health)
            overall_healthy = False
    
    # Check document processor service
    if "document_processor" in services_to_check:
        try:
            doc_processor_health_data = await document_processor.health_check()
            doc_processor_health = ServiceHealth(
                name="document_processor",
                status=doc_processor_health_data.get("status", "unknown"),
                details=doc_processor_health_data if detailed else {},
            )
            service_health_list.append(doc_processor_health)
            
            if doc_processor_health.status != "healthy":
                overall_healthy = False
                
        except Exception as e:
            logger.error(f"Document processor health check failed: {str(e)}")
            doc_processor_health = ServiceHealth(
                name="document_processor",
                status="unhealthy",
                details={"error": str(e)} if detailed else {},
            )
            service_health_list.append(doc_processor_health)
            overall_healthy = False
    
    # Create overall health response
    response = HealthResponse(
        status="healthy" if overall_healthy else "degraded",
        services=service_health_list,
        uptime=uptime,
        version="0.1.0",
    )
    
    total_latency = time.time() - start_time
    logger.info(f"Health check completed in {total_latency:.3f}s - Status: {response.status}")
    
    return response

@router.get("/quick")
async def quick_health_check() -> dict:
    """Quick health check that only verifies API is responding.
    
    Returns:
        Basic health status
    """
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    
    return {
        "status": "healthy",
        "uptime": uptime,
        "timestamp": datetime.utcnow().isoformat(),
        "version": "0.1.0",
        "message": "RAG API is responding",
    }

@router.get("/services/{service_name}")
async def service_specific_health_check(service_name: str) -> dict:
    """Check health of a specific service.
    
    Args:
        service_name: Name of the service to check
        
    Returns:
        Service-specific health information
    """
    service_name = service_name.lower()
    
    try:
        if service_name == "embedding":
            return await embedding_service.health_check()
        
        elif service_name == "vectorstore":
            return await vector_store.health_check()
        
        elif service_name == "llm":
            return await llm_service.health_check()
        
        elif service_name == "document_processor":
            return await document_processor.health_check()
        
        elif service_name == "api":
            uptime = (datetime.utcnow() - startup_time).total_seconds()
            return {
                "status": "healthy",
                "service": "api",
                "uptime": uptime,
                "version": "0.1.0",
                "timestamp": datetime.utcnow().isoformat(),
            }
        
        else:
            return {
                "status": "error",
                "message": f"Unknown service: {service_name}",
                "available_services": ["api", "embedding", "vectorstore", "llm", "document_processor"],
            }
    
    except Exception as e:
        logger.error(f"Health check failed for service {service_name}: {str(e)}")
        return {
            "status": "unhealthy",
            "service": service_name,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat(),
        }

@router.get("/dependencies")
async def check_dependencies() -> dict:
    """Check external dependencies (Qdrant, Ollama, etc.).
    
    Returns:
        Status of external dependencies
    """
    dependencies = {}
    
    try:
        # Check Qdrant
        if vector_store.client:
            qdrant_health = await vector_store.health_check()
            dependencies["qdrant"] = {
                "status": qdrant_health.get("status", "unknown"),
                "details": qdrant_health.get("details", {}),
            }
        else:
            dependencies["qdrant"] = {
                "status": "not_initialized",
                "message": "Vector store client not initialized",
            }
        
        # Check Ollama
        if llm_service.client:
            ollama_health = await llm_service.health_check()
            dependencies["ollama"] = {
                "status": ollama_health.get("status", "unknown"),
                "details": ollama_health.get("details", {}),
            }
        else:
            dependencies["ollama"] = {
                "status": "not_initialized",
                "message": "LLM service client not initialized",
            }
        
        # Check embedding model
        if embedding_service.model:
            embedding_health = await embedding_service.health_check()
            dependencies["embedding_model"] = {
                "status": embedding_health.get("status", "unknown"),
                "model": embedding_health.get("model", "unknown"),
            }
        else:
            dependencies["embedding_model"] = {
                "status": "not_initialized",
                "message": "Embedding model not loaded",
            }
        
        # Overall dependency status
        all_healthy = all(
            dep.get("status") == "healthy" 
            for dep in dependencies.values()
        )
        
        return {
            "status": "healthy" if all_healthy else "degraded",
            "dependencies": dependencies,
            "timestamp": datetime.utcnow().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Dependency check failed: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "dependencies": dependencies,
            "timestamp": datetime.utcnow().isoformat(),
        }

@router.get("/readiness")
async def readiness_check() -> dict:
    """Check if the application is ready to serve requests.
    
    Returns:
        Readiness status
    """
    try:
        # Check if all critical services are initialized
        checks = {
            "embedding_service": embedding_service.model is not None,
            "vector_store": vector_store.client is not None,
            "llm_service": llm_service.client is not None,
            "document_processor": document_processor.text_chunker is not None,
        }
        
        all_ready = all(checks.values())
        
        return {
            "status": "ready" if all_ready else "not_ready",
            "checks": checks,
            "ready_services": sum(checks.values()),
            "total_services": len(checks),
            "timestamp": datetime.utcnow().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Readiness check failed: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat(),
        }

@router.get("/liveness")
async def liveness_check() -> dict:
    """Check if the application is alive and responding.
    
    Returns:
        Liveness status
    """
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    
    return {
        "status": "alive",
        "uptime": uptime,
        "timestamp": datetime.utcnow().isoformat(),
        "version": "0.1.0",
    }
