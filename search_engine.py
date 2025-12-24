"""
Search Engine module
Loads FAISS index and provides semantic search functionality
"""

import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict


class SearchEngine:
    def __init__(self, index_path: str = "index.faiss", metadata_path: str = "chunks.json"):
        """
        Initialize the search engine

        Args:
            index_path: Path to the FAISS index file
            metadata_path: Path to the chunks metadata JSON file
        """
        print("Loading FAISS index...")
        self.index = faiss.read_index(index_path)

        print("Loading chunks metadata...")
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)

        print("Loading embedding model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

        print("Search engine ready!")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant chunks given a query

        Args:
            query: The search query string
            top_k: Number of top results to return

        Returns:
            List of dictionaries containing search results with score, file, and chunk
        """
        # Embed the query
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')

        # Search in FAISS index
        distances, indices = self.index.search(query_embedding, top_k)

        # Prepare results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.chunks):  # Validate index
                results.append({
                    "score": float(1 / (1 + distances[0][i])),  # Convert distance to similarity score
                    "file": self.chunks[idx]["file"],
                    "chunk": self.chunks[idx]["text"]
                })

        return results
