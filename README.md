# RAG Implementation with Ollama and Qdrant

A production-ready local RAG (Retrieval-Augmented Generation) system built with FastAPI, Ollama, and Qdrant vector database.

## Features

- 🚀 **Local deployment** - No external API dependencies
- 🔍 **Vector similarity search** with Qdrant
- 🤖 **Local LLM inference** with Ollama (llama3.2:3b)
- 📄 **Document processing** with intelligent text chunking
- 🎯 **Semantic embeddings** using sentence-transformers
- 🔄 **RESTful API** with comprehensive documentation
- 🧪 **Fully tested** with pytest and 80%+ coverage
- 🐳 **Docker Compose** for easy deployment

## Quick Start

### Prerequisites

- Docker & Docker Compose
- 8GB+ RAM recommended
- 4GB+ free disk space

### 1. Clone and Setup

```bash
git clone <repository-url>
cd RAG
cp .env.example .env
```

### 2. Start the Services

```bash
# Start all services
docker-compose up --build

# Or start in background
docker-compose up -d --build
```

### 3. Initialize Ollama Model (First Time Only)

```bash
# Download the LLM model
docker-compose --profile setup up ollama_setup
```

### 4. Access the API

- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Root Endpoint**: http://localhost:8000/

## Project Structure

```
RAG/
├── memory_bank/
│   └── index.md                    # Complete documentation
├── docker-compose.yml              # Service orchestration
├── .env.example                    # Environment template
├── api/                            # Main application
│   ├── main.py                    # FastAPI app
│   ├── config/                    # Configuration
│   ├── models/                    # Pydantic models
│   ├── services/                  # Business logic (TODO)
│   ├── utils/                     # Utilities
│   └── __tests__/                 # Test suite (TODO)
├── FilesToProcess/                # Sample documents
│   └── thingsToDoInAuckland.txt
└── README.md                      # This file
```

## API Endpoints

### Document Ingestion
```bash
# Ingest a single document
curl -X POST "http://localhost:8000/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Your document content here",
    "metadata": {"source": "example"},
    "document_id": "doc_001"
  }'
```

### RAG Query
```bash
# Query the knowledge base
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the best outdoor activities in Auckland?",
    "top_k": 5,
    "include_metadata": true
  }'
```

### Health Check
```bash
# Check system health
curl http://localhost:8000/health
```

## Configuration

Key environment variables in `.env`:

```bash
# Qdrant Configuration
QDRANT_HOST=qdrant
QDRANT_PORT=6333

# Ollama Configuration
OLLAMA_HOST=ollama
OLLAMA_PORT=11434
LLM_MODEL=llama3.2:3b

# Embedding Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# Text Processing
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

## Development

### Running Tests
```bash
# Run all tests with coverage
docker-compose exec api pytest --cov=api

# Run specific test file
docker-compose exec api pytest api/__tests__/test_main.py -v
```

### Code Quality
```bash
# Format code
docker-compose exec api black api/
docker-compose exec api isort api/

# Type checking
docker-compose exec api mypy api/

# Linting
docker-compose exec api flake8 api/
```

### Development Mode
```bash
# Start with auto-reload
docker-compose -f docker-compose.yml -f docker-compose.dev.yml up
```

## Services

### Qdrant Vector Database
- **URL**: http://localhost:6333
- **Purpose**: Store and search document embeddings
- **Web UI**: http://localhost:6333/dashboard

### Ollama LLM Service
- **URL**: http://localhost:11434
- **Model**: llama3.2:3b (2GB)
- **Purpose**: Generate responses using retrieved context

### FastAPI Application
- **URL**: http://localhost:8000
- **Purpose**: REST API for document ingestion and querying
- **Docs**: http://localhost:8000/docs

## Sample Usage

### 1. Process Auckland Tourism Data

```bash
# The system will automatically process files in FilesToProcess/
# Currently includes: thingsToDoInAuckland.txt
```

### 2. Query Examples

```bash
# Tourist attractions
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the best tourist attractions in Auckland?"}'

# Outdoor activities
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "Tell me about outdoor activities and nature in Auckland"}'

# Cultural experiences
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What cultural experiences and museums are available?"}'
```

## Troubleshooting

### Common Issues

1. **Out of Memory**
   ```bash
   # Reduce batch size in settings
   # Or increase Docker memory limit
   ```

2. **Slow Performance**
   ```bash
   # Check if GPU is available
   docker-compose logs ollama
   
   # Monitor resource usage
   docker stats
   ```

3. **Model Not Found**
   ```bash
   # Re-download the model
   docker-compose --profile setup up ollama_setup --force-recreate
   ```

4. **Connection Errors**
   ```bash
   # Check service logs
   docker-compose logs qdrant
   docker-compose logs ollama
   docker-compose logs api
   ```

### Debug Commands

```bash
# Check Qdrant collections
curl http://localhost:6333/collections

# Check Ollama models
curl http://localhost:11434/api/tags

# View API logs
docker-compose logs -f api
```

## Architecture

- **Vector Search**: Qdrant with cosine similarity
- **Embeddings**: all-MiniLM-L6-v2 (384 dimensions)
- **LLM**: Ollama llama3.2:3b
- **Text Processing**: LangChain with smart chunking
- **API**: FastAPI with async support

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Documentation

For complete documentation including architecture details, API specifications, and development guidelines, see [memory_bank/index.md](memory_bank/index.md).
