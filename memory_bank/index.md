# RAG Implementation Documentation

## Overview
This document provides comprehensive documentation for a local RAG (Retrieval-Augmented Generation) implementation using Ollama, Docker, and Qdrant vector database.

## Architecture

### System Components
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   FastAPI App   │◄──►│  Qdrant Vector  │    │  Ollama LLM     │
│   (Port 8000)   │    │  DB (Port 6333) │    │  (Port 11434)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                    ┌─────────────────┐
                    │ Docker Network  │
                    │   (Internal)    │
                    └─────────────────┘
```

### Technology Stack
- **Vector Database**: Qdrant (lightweight, Docker-native)
- **Embedding Model**: `all-MiniLM-L6-v2` (22MB, fast inference)
- **LLM**: Ollama with `llama3.2:3b` (2GB, good for local deployment)
- **Backend**: FastAPI with Python 3.11
- **Containerization**: Docker Compose
- **Testing**: pytest with comprehensive coverage

## Infrastructure Requirements

### System Requirements
- **Docker & Docker Compose**: Latest versions
- **Minimum Hardware**: 8GB RAM, 4GB free disk space
- **Recommended**: 16GB RAM for optimal performance
- **GPU**: Optional (CUDA support for faster inference)

### Resource Allocation
| Service | Memory | Storage | Purpose |
|---------|--------|---------|---------|
| Qdrant | ~512MB | ~100MB+ | Vector storage |
| Ollama | 2-4GB | ~2GB | LLM inference |
| FastAPI | ~256MB | ~100MB | API server |
| **Total** | **3-5GB** | **~3GB** | **Complete stack** |

## Folder Structure

```
RAG/
├── memory_bank/
│   └── index.md                    # This documentation file
├── docker-compose.yml              # Service orchestration
├── .env.example                    # Environment variables template
├── .gitignore                      # Git ignore rules
├── README.md                       # Quick start guide
├── api/                            # Main application directory
│   ├── Dockerfile                  # API service container
│   ├── requirements.txt            # Production dependencies
│   ├── requirements-dev.txt        # Development/testing dependencies
│   ├── pyproject.toml             # Project configuration
│   ├── main.py                    # FastAPI application entry point
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py            # Application configuration
│   ├── models/                    # Pydantic data models
│   │   ├── __init__.py
│   │   ├── requests.py            # API request models
│   │   ├── responses.py           # API response models
│   │   └── documents.py           # Document models
│   ├── services/                  # Business logic services
│   │   ├── __init__.py
│   │   ├── embeddings.py          # Embedding generation service
│   │   ├── vectorstore.py         # Qdrant vector operations
│   │   ├── llm.py                # Ollama LLM integration
│   │   └── document_processor.py  # Document processing pipeline
│   ├── utils/                     # Utility functions
│   │   ├── __init__.py
│   │   ├── text_processing.py     # Text chunking and preprocessing
│   │   ├── logging.py            # Logging configuration
│   │   └── exceptions.py         # Custom exception classes
│   ├── routers/                   # API route handlers
│   │   ├── __init__.py
│   │   ├── health.py             # Health check endpoints
│   │   ├── ingest.py             # Document ingestion endpoints
│   │   └── query.py              # RAG query endpoints
│   └── __tests__/                # Test directory (mirrors src structure)
│       ├── __init__.py
│       ├── conftest.py           # Pytest configuration and fixtures
│       ├── models/
│       │   ├── __init__.py
│       │   ├── test_requests.py
│       │   ├── test_responses.py
│       │   └── test_documents.py
│       ├── services/
│       │   ├── __init__.py
│       │   ├── test_embeddings.py
│       │   ├── test_vectorstore.py
│       │   ├── test_llm.py
│       │   └── test_document_processor.py
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── test_text_processing.py
│       │   ├── test_logging.py
│       │   └── test_exceptions.py
│       ├── routers/
│       │   ├── __init__.py
│       │   ├── test_health.py
│       │   ├── test_ingest.py
│       │   └── test_query.py
│       └── test_main.py          # Integration tests
├── FilesToProcess/                # Documents to be processed
│   └── thingsToDoInAuckland.txt
└── docs/                         # Additional documentation
    ├── api.md                    # API documentation
    ├── deployment.md             # Deployment guide
    └── troubleshooting.md        # Common issues and solutions
```

## Code Style Guidelines

### Python Style Standards
- **PEP 8**: Follow Python Enhancement Proposal 8 for code style
- **Line Length**: Maximum 88 characters (Black formatter standard)
- **Import Order**: isort with Black compatibility
- **Naming Conventions**:
  - Classes: `PascalCase`
  - Functions/Variables: `snake_case`
  - Constants: `UPPER_SNAKE_CASE`
  - Private methods: `_leading_underscore`

### Type Hints
All code must include comprehensive type hints:

```python
from typing import List, Dict, Optional, Union, Any, Tuple
from pydantic import BaseModel

# Function signatures
async def process_document(
    document_text: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> List[Dict[str, Any]]:
    """Process document with proper type hints."""
    pass

# Class definitions
class DocumentChunk(BaseModel):
    text: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None
```

### Documentation Standards
- **Docstrings**: Google-style docstrings for all public functions/classes
- **Comments**: Explain why, not what
- **README**: Each module should have clear purpose documentation

```python
def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text into overlapping chunks for better context preservation.
    
    Args:
        text: The input text to be chunked
        chunk_size: Maximum number of characters per chunk
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of text chunks with specified overlap
        
    Raises:
        ValueError: If chunk_size is less than overlap
    """
    pass
```

### Error Handling
- **Custom Exceptions**: Create domain-specific exceptions
- **Logging**: Comprehensive logging with appropriate levels
- **Graceful Degradation**: Handle failures gracefully

```python
class VectorStoreError(Exception):
    """Raised when vector store operations fail."""
    pass

class EmbeddingError(Exception):
    """Raised when embedding generation fails."""
    pass
```

## Testing Strategy

### Testing Framework
- **pytest**: Primary testing framework
- **pytest-asyncio**: For async function testing
- **pytest-cov**: Code coverage reporting
- **httpx**: For FastAPI endpoint testing
- **pytest-mock**: Mocking framework

### Test Categories

#### 1. Unit Tests
- Test individual functions and classes in isolation
- Mock external dependencies
- Fast execution (< 1s per test)

```python
@pytest.mark.asyncio
async def test_generate_embedding():
    """Test embedding generation with mocked model."""
    # Test implementation
    pass
```

#### 2. Integration Tests
- Test service-to-service communication
- Use test databases/containers
- Validate data flow between components

#### 3. API Tests
- Test FastAPI endpoints
- Validate request/response schemas
- Test error handling

```python
def test_query_endpoint(test_client, sample_data):
    """Test RAG query endpoint."""
    response = test_client.post("/query", json={"query": "test"})
    assert response.status_code == 200
```

### Test Configuration
```python
# conftest.py
import pytest
from fastapi.testclient import TestClient
from api.main import app

@pytest.fixture
def test_client():
    """FastAPI test client."""
    return TestClient(app)

@pytest.fixture
def mock_vector_store():
    """Mock vector store for testing."""
    pass
```

### Coverage Requirements
- **Minimum Coverage**: 80%
- **Critical Paths**: 95% coverage for core services
- **Reports**: HTML and terminal coverage reports

## API Specification

### Endpoints

#### Health Check
```
GET /health
Response: {"status": "healthy", "services": {...}}
```

#### Document Ingestion
```
POST /ingest
Content-Type: multipart/form-data
Body: files[], metadata
Response: {"message": "Documents processed", "count": 5}
```

#### RAG Query
```
POST /query
Content-Type: application/json
Body: {"query": "string", "top_k": 5, "include_metadata": true}
Response: {
  "answer": "string",
  "sources": [...],
  "metadata": {...}
}
```

#### Collection Info
```
GET /collections/info
Response: {
  "collection_name": "documents",
  "vectors_count": 1234,
  "indexed_documents": 56
}
```

## Development Workflow

### Setup
1. Clone repository
2. Copy `.env.example` to `.env`
3. Run `docker-compose up --build`
4. Access API at `http://localhost:8000`

### Development Commands
```bash
# Start development environment
docker-compose -f docker-compose.dev.yml up

# Run tests
docker-compose exec api pytest --cov=api

# Format code
docker-compose exec api black api/
docker-compose exec api isort api/

# Type checking
docker-compose exec api mypy api/
```

### CI/CD Pipeline
1. **Linting**: Black, isort, flake8
2. **Type Checking**: mypy
3. **Testing**: pytest with coverage
4. **Security**: bandit security scanning
5. **Build**: Docker image creation

## Configuration Management

### Environment Variables
```bash
# .env file
QDRANT_HOST=qdrant
QDRANT_PORT=6333
OLLAMA_HOST=ollama
OLLAMA_PORT=11434
LOG_LEVEL=INFO
EMBEDDING_MODEL=all-MiniLM-L6-v2
LLM_MODEL=llama3.2:3b
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

### Settings Management
```python
from pydantic import BaseSettings

class Settings(BaseSettings):
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333
    ollama_host: str = "ollama"
    ollama_port: int = 11434
    
    class Config:
        env_file = ".env"
```

## Performance Considerations

### Optimization Strategies
- **Caching**: Cache embeddings and frequent queries
- **Batch Processing**: Process multiple documents together
- **Async Operations**: Use async/await for I/O operations
- **Connection Pooling**: Reuse database connections

### Monitoring
- **Health Checks**: Service availability monitoring
- **Metrics**: Response times, error rates
- **Logging**: Structured logging with correlation IDs

## Security

### Best Practices
- **Input Validation**: Validate all user inputs
- **Rate Limiting**: Prevent API abuse
- **CORS**: Configure appropriate CORS policies
- **Secrets Management**: Use environment variables for secrets

## Troubleshooting

### Common Issues
1. **Out of Memory**: Reduce batch sizes, check model requirements
2. **Slow Queries**: Optimize vector search parameters
3. **Connection Errors**: Verify service networking in Docker
4. **Model Loading**: Check Ollama model availability

### Debug Commands
```bash
# Check service logs
docker-compose logs qdrant
docker-compose logs ollama
docker-compose logs api

# Test connectivity
curl http://localhost:6333/collections
curl http://localhost:11434/api/tags
curl http://localhost:8000/health
```

This documentation serves as the complete reference for the RAG implementation, ensuring consistent development practices and providing clear guidance for setup, development, and maintenance.
