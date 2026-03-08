# Trademarkia Project

A semantic search and caching system built with FastAPI that uses sentence embeddings and clustering to provide efficient query processing with intelligent caching.

## Features

- **Semantic Search**: Uses sentence transformers for embedding-based search
- **Intelligent Caching**: Implements semantic cache with cosine similarity matching
- **Clustering**: Gaussian Mixture Model for document clustering and cache organization
- **REST API**: FastAPI-based web service with endpoints for querying and cache management
- **Docker Support**: Containerized deployment with Docker

## Project Structure

```
trademarkia/
├── src/
│   ├── api.py              # FastAPI application and endpoints
│   ├── semantic_cache.py   # Semantic caching implementation
│   ├── clustering.py       # GMM clustering for documents
│   ├── embeddings.py       # Text embedding utilities
│   ├── load_data.py        # Data loading utilities
│   └── vector_store.py     # Vector storage operations
├── data/                   # Data and model files
├── requirements.txt        # Python dependencies
├── Dockerfile             # Docker configuration
└── README.md              # This file
```

## Installation

### Prerequisites

- Python 3.8+
- Docker (optional, for containerized deployment)

### Local Setup

1. Clone the repository:
```bash
git clone https://github.com/2005-ab/Trademarkia_project.git
cd Trademarkia_project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Docker Setup

Build and run with Docker:
```bash
docker build -t trademarkia .
docker run -p 8000:8000 trademarkia
```

## Usage

### Running the Application

Start the FastAPI server:
```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

### API Endpoints

#### POST /query
Submit a semantic search query.

**Request:**
```json
{
    "query": "your search query here"
}
```

**Response:**
```json
{
    "query": "your search query here",
    "cache_hit": false,
    "matched_query": null,
    "similarity_score": 0.0,
    "result": "Semantic search results for: your search query here",
    "dominant_cluster": 7
}
```

#### GET /cache/stats
Get cache performance statistics.

**Response:**
```json
{
    "total_entries": 150,
    "hit_count": 45,
    "miss_count": 30,
    "hit_rate": 0.6
}
```

#### DELETE /cache
Clear the semantic cache.

**Response:**
```json
{
    "message": "Cache cleared"
}
```

## How It Works

1. **Embedding Generation**: Text queries are converted to embeddings using the `all-MiniLM-L6-v2` model
2. **Dimensionality Reduction**: PCA reduces embedding dimensions for efficient clustering
3. **Clustering**: Gaussian Mixture Model groups similar embeddings into clusters
4. **Semantic Caching**: Queries are cached by cluster with similarity-based lookup
5. **Cache Hits**: Similar queries (≥85% similarity) return cached results for improved performance

## Data Processing

The system is designed to work with text documents, particularly news group data. To process new data:

1. Place documents in the `data/` directory
2. Use the clustering module to train new models:
```bash
python src/clustering.py
```

## Performance Features

- **Cache Hit Rate**: Monitors cache effectiveness with hit/miss statistics
- **Similarity Threshold**: Configurable similarity threshold (default: 0.85)
- **Cluster-based Organization**: Efficient cache organization by semantic clusters
- **Dimensionality Reduction**: PCA for improved clustering performance

## Dependencies

- FastAPI: Web framework for the API
- sentence-transformers: Text embedding generation
- scikit-learn: Machine learning utilities (clustering, PCA, similarity)
- numpy: Numerical computations
- pickle: Model serialization

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.
