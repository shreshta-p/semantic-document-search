"""
Index Builder
Loads .txt, .pdf, and .docx files, splits them into chunks, creates embeddings, and builds FAISS index
"""

import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from PyPDF2 import PdfReader
from docx import Document


def extract_text_from_pdf(filepath: str) -> str:
    """
    Extract text from a PDF file

    Args:
        filepath: Path to the PDF file

    Returns:
        Extracted text content
    """
    try:
        reader = PdfReader(filepath)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""


def extract_text_from_docx(filepath: str) -> str:
    """
    Extract text from a DOCX file

    Args:
        filepath: Path to the DOCX file

    Returns:
        Extracted text content
    """
    try:
        doc = Document(filepath)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        print(f"Error extracting text from DOCX: {e}")
        return ""


def load_documents(data_folder: str = "data") -> List[Dict[str, str]]:
    """
    Load all supported files (.txt, .pdf, .docx) from the data folder and subdirectories

    Args:
        data_folder: Path to folder containing document files

    Returns:
        List of dictionaries with 'file', 'category', and 'content' keys
    """
    documents = []
    supported_extensions = {'.txt', '.pdf', '.docx'}

    if not os.path.exists(data_folder):
        print(f"Warning: {data_folder} folder does not exist. Creating it...")
        os.makedirs(data_folder)
        return documents

    # Walk through all subdirectories
    for root, dirs, files in os.walk(data_folder):
        # Determine category from subfolder name
        category = os.path.basename(root) if root != data_folder else "General"

        for filename in files:
            filepath = os.path.join(root, filename)
            file_ext = os.path.splitext(filename)[1].lower()

            if file_ext not in supported_extensions:
                continue

            try:
                content = ""

                if file_ext == '.txt':
                    # Load text file
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()

                elif file_ext == '.pdf':
                    # Extract text from PDF
                    content = extract_text_from_pdf(filepath)

                elif file_ext == '.docx':
                    # Extract text from DOCX
                    content = extract_text_from_docx(filepath)

                if content.strip():  # Only add if content is not empty
                    documents.append({
                        'file': filename,
                        'category': category,
                        'content': content
                    })
                    print(f"Loaded: [{category}] {filename}")
                else:
                    print(f"Warning: {filename} appears to be empty or unreadable")

            except Exception as e:
                print(f"Error loading {filename}: {e}")

    return documents


def chunk_text(text: str, chunk_size: int = 400) -> List[str]:
    """
    Split text into chunks of approximately chunk_size characters

    Args:
        text: The text to split
        chunk_size: Target size for each chunk

    Returns:
        List of text chunks
    """
    # Simple chunking by splitting on sentences and grouping
    sentences = text.replace('\n', ' ').split('. ')
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # Add sentence to current chunk
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + ". "
        else:
            # Save current chunk and start a new one
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "

    # Add the last chunk
    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def build_index(data_folder: str = "data"):
    """
    Main function to build the FAISS index

    Args:
        data_folder: Path to folder containing document files (.txt, .pdf, .docx)
    """
    print("=" * 50)
    print("Starting index building process...")
    print("=" * 50)

    # Step 1: Load all supported documents
    print("\n[1/5] Loading documents (.txt, .pdf, .docx)...")
    documents = load_documents(data_folder)

    if not documents:
        print("No supported files found! Please add .txt, .pdf, or .docx files to the /data/ folder.")
        return

    print(f"Loaded {len(documents)} files.")

    # Step 2: Split into chunks
    print("\n[2/5] Splitting documents into chunks...")
    all_chunks = []

    for doc in documents:
        chunks = chunk_text(doc['content'])
        for chunk in chunks:
            all_chunks.append({
                'file': doc['file'],
                'category': doc['category'],
                'text': chunk
            })

    print(f"Created {len(all_chunks)} chunks.")

    # Step 3: Load embedding model
    print("\n[3/5] Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Model loaded!")

    # Step 4: Create embeddings
    print("\n[4/5] Creating embeddings...")
    texts = [chunk['text'] for chunk in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')

    print(f"Created embeddings with shape: {embeddings.shape}")

    # Step 5: Build FAISS index
    print("\n[5/5] Building FAISS index...")
    dimension = embeddings.shape[1]  # Should be 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatL2(dimension)  # L2 distance (Euclidean)
    index.add(embeddings)

    print(f"FAISS index built with {index.ntotal} vectors.")

    # Save index
    print("\nSaving FAISS index to 'index.faiss'...")
    faiss.write_index(index, "index.faiss")

    # Save chunks metadata
    print("Saving chunks metadata to 'chunks.json'...")
    with open("chunks.json", 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("Index building complete!")
    print("=" * 50)
    print(f"\nFiles created:")
    print("  - index.faiss (vector index)")
    print("  - chunks.json (metadata)")


if __name__ == "__main__":
    build_index()
