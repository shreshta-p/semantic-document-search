"""
FastAPI application for semantic search
"""

from fastapi import FastAPI, HTTPException, Query
from search_engine import SearchEngine
import os


# Initialize FastAPI app
app = FastAPI(
    title="Semantic Search Engine",
    description="A simple semantic search engine for .txt files",
    version="1.0.0"
)

# Initialize search engine (lazy loading)
search_engine = None


def get_search_engine():
    """
    Lazy initialization of search engine
    """
    global search_engine
    if search_engine is None:
        if not os.path.exists("index.faiss") or not os.path.exists("chunks.json"):
            raise HTTPException(
                status_code=503,
                detail="Search index not found. Please run 'python index_builder.py' first."
            )
        search_engine = SearchEngine()
    return search_engine


@app.get("/")
def root():
    """
    Root endpoint with basic information
    """
    return {
        "message": "Semantic Search Engine API",
        "endpoints": {
            "/search": "Search for relevant chunks (GET with ?q=query)",
            "/health": "Health check endpoint"
        }
    }


@app.get("/health")
def health_check():
    """
    Health check endpoint
    """
    try:
        get_search_engine()
        return {"status": "healthy", "index_loaded": True}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@app.get("/search")
def search(
    q: str = Query(..., description="The search query"),
    top_k: int = Query(5, ge=1, le=20, description="Number of results to return")
):
    """
    Search endpoint

    Args:
        q: The search query string
        top_k: Number of top results to return (default: 5, max: 20)

    Returns:
        JSON response with search results
    """
    try:
        # Get search engine instance
        engine = get_search_engine()

        # Perform search
        results = engine.search(q, top_k=top_k)

        return {
            "query": q,
            "num_results": len(results),
            "results": results
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    print("Starting Semantic Search API server...")
    print("API will be available at: http://localhost:8000")
    print("Interactive docs at: http://localhost:8000/docs")

    uvicorn.run(app, host="0.0.0.0", port=8000)
