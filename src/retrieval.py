
"""
Local Retrieval Module
Zomato Order Intelligence Platform - Part D

Components:
1. Help-centre document loading and validation
2. Recursive character splitting
3. MiniLM sentence embeddings
4. ChromaDB persistent vector storage
5. Cosine similarity retrieval
6. Metadata-filtered retrieval

Embedding model:
sentence-transformers/all-MiniLM-L6-v2

Vector dimension: 384
Distance metric: cosine
"""

import json
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "help_center.json"
CHROMA_PATH = ROOT / "chroma_store"

COLLECTION_NAME = "help_center"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)
CROSS_ENCODER_MODEL_NAME = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

EMBEDDING_DIMENSION = 384

CHUNK_SIZE = 300

RANDOM_STATE = 42


# ============================================================
# 1. LOAD AND VALIDATE DOCUMENTS
# ============================================================

def load_documents():
    """
    Load and validate help-centre documents.

    Expected format:
    [
        {
            "doc_id": "ZPOL-RF-01",
            "text": "Refund policy..."
        }
    ]

    Category is extracted from the document ID.
    Example: ZPOL-RF-01 -> RF
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Help-centre data not found: {DATA_PATH}"
        )

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if not isinstance(documents, list):
        raise ValueError(
            "help_center.json must contain a list."
        )

    if not documents:
        raise ValueError(
            "No help-centre documents found."
        )

    validated_documents = []
    seen_ids = set()

    for document in documents:

        if not isinstance(document, dict):
            raise ValueError(
                "Every document must be a JSON object."
            )

        doc_id = document.get("doc_id")
        text = document.get("text")

        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(
                "Document has a missing or invalid doc_id."
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Document {doc_id} has empty text."
            )

        if doc_id in seen_ids:
            raise ValueError(
                f"Duplicate document ID: {doc_id}"
            )

        if not doc_id.startswith("ZPOL-"):
            raise ValueError(
                f"Invalid policy ID format: {doc_id}"
            )

        parts = doc_id.split("-")

        if len(parts) != 3:
            raise ValueError(
                f"Unexpected policy ID structure: {doc_id}"
            )

        category = parts[1]

        if len(category) != 2:
            raise ValueError(
                f"Invalid policy category: {doc_id}"
            )

        seen_ids.add(doc_id)

        validated_documents.append({
            "doc_id": doc_id,
            "text": text.strip(),
            "category": category,
        })

    return validated_documents


# ============================================================
# 2. RECURSIVE CHARACTER SPLITTER
# ============================================================

def recursive_character_split(
    text,
    chunk_size=CHUNK_SIZE,
):
    """
    Split text recursively using these separators:

    1. Paragraph boundary
    2. Newline
    3. Space
    4. Character boundary

    Current policy documents are expected to remain
    single chunks because their indexed strings are
    shorter than 300 characters.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than zero."
        )

    if len(text) <= chunk_size:
        return [text]

    separators = [
        "\n\n",
        "\n",
        " ",
        "",
    ]

    def split_recursively(value, separator_index):

        if len(value) <= chunk_size:
            return [value]

        if separator_index >= len(separators):
            return [
                value[i:i + chunk_size]
                for i in range(0, len(value), chunk_size)
            ]

        separator = separators[separator_index]

        if separator == "":
            parts = list(value)
        else:
            parts = value.split(separator)

        if len(parts) <= 1:
            return split_recursively(
                value,
                separator_index + 1,
            )

        chunks = []
        current = ""

        for part in parts:

            if current:
                candidate = current + separator + part
            else:
                candidate = part

            if len(candidate) <= chunk_size:
                current = candidate

            else:

                if current:
                    chunks.extend(
                        split_recursively(
                            current,
                            separator_index + 1,
                        )
                    )

                if len(part) > chunk_size:
                    chunks.extend(
                        split_recursively(
                            part,
                            separator_index + 1,
                        )
                    )

                    current = ""

                else:
                    current = part

        if current:
            chunks.extend(
                split_recursively(
                    current,
                    separator_index + 1,
                )
            )

        return chunks

    return split_recursively(text, 0)


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

def load_embedding_model():
    """
    Load MiniLM on CPU.

    The model produces 384-dimensional embeddings.
    """

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu",
    )

    dimension = model.get_embedding_dimension()

    if dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension "
            f"{EMBEDDING_DIMENSION}, received {dimension}."
        )

    return model


def load_cross_encoder(model_name: str = CROSS_ENCODER_MODEL_NAME):
    """Load local cross-encoder reranker on CPU."""
    return CrossEncoder(model_name, device="cpu")


# ============================================================
# 4. GENERATE NORMALISED EMBEDDINGS
# ============================================================

def create_embeddings(model, texts):
    """
    Generate L2-normalised sentence embeddings.

    Assertions:
    - Output must be a two-dimensional matrix.
    - Dimension must equal 384.
    - Every vector must have unit norm within 1e-6.
    """

    if not texts:
        raise ValueError(
            "Cannot generate embeddings for empty input."
        )

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embedding output must be a 2D matrix."
        )

    if embeddings.shape != (
        len(texts),
        EMBEDDING_DIMENSION,
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-6,
    ):
        raise ValueError(
            "Embedding vectors are not unit-normalised."
        )

    return embeddings


# ============================================================
# 5. BUILD PERSISTENT CHROMADB INDEX
# ============================================================

def build_index(rebuild=True):
    """
    Build a persistent ChromaDB collection.

    If rebuild=True:
        Delete the existing help_center collection
        and recreate it.

    Returns:
        Dictionary containing client, collection,
        documents, indexed texts, embeddings and model.
    """

    documents = load_documents()

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # ChromaDB 1.5.x returns collection names as strings.
    existing_collections = client.list_collections()

    if (
        rebuild
        and COLLECTION_NAME in existing_collections
    ):
        client.delete_collection(
            name=COLLECTION_NAME
        )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        },
    )

    # Required indexed format:
    # "<doc_id>: <text>"
    indexed_texts = [
        f"{document['doc_id']}: {document['text']}"
        for document in documents
    ]

    document_ids = [
        document["doc_id"]
        for document in documents
    ]

    metadata = [
        {
            "category": document["category"]
        }
        for document in documents
    ]

    # Apply recursive character splitting.
    all_chunks = []

    for indexed_text in indexed_texts:

        chunks = recursive_character_split(
            indexed_text,
            chunk_size=CHUNK_SIZE,
        )

        all_chunks.append(chunks)

    # Each policy must remain one chunk.
    if not all(
        len(chunks) == 1
        for chunks in all_chunks
    ):
        raise ValueError(
            "A policy was split into multiple chunks. "
            "Review the indexing logic."
        )

    flattened_chunks = [
        chunks[0]
        for chunks in all_chunks
    ]

    if flattened_chunks != indexed_texts:
        raise ValueError(
            "Chunking modified the original document text."
        )

    # Load embedding model.
    model = load_embedding_model()

    # Generate document embeddings.
    embeddings = create_embeddings(
        model,
        flattened_chunks,
    )

    # Validate counts.
    assert len(document_ids) == len(documents)
    assert len(metadata) == len(documents)
    assert len(embeddings) == len(documents)

    # Add documents to ChromaDB.
    collection.add(
        ids=document_ids,
        documents=flattened_chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadata,
    )

    indexed_count = collection.count()

    if indexed_count != len(documents):
        raise AssertionError(
            f"Expected {len(documents)} documents, "
            f"found {indexed_count}."
        )

    return {
        "client": client,
        "collection": collection,
        "documents": documents,
        "indexed_texts": indexed_texts,
        "embeddings": embeddings,
        "model": model,
    }


# ============================================================
# 6. OPEN EXISTING COLLECTION
# ============================================================

def get_collection():
    """
    Connect to an existing persistent ChromaDB collection.

    Does not rebuild the index.
    """

    if not CHROMA_PATH.exists():
        raise FileNotFoundError(
            "ChromaDB storage does not exist. "
            "Run scripts/partD_build_index.py first."
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )

    except Exception as error:
        raise RuntimeError(
            "Could not find the help_center collection. "
            "Build the index first."
        ) from error

    return client, collection


# ============================================================
# 7. DENSE COSINE RETRIEVAL
# ============================================================

def retrieve(
    question,
    model,
    collection,
    top_k=3,
    category=None,
):
    """
    Retrieve policy documents using dense cosine search.

    Parameters:
        question:
            User's question.

        model:
            Loaded SentenceTransformer model.

        collection:
            ChromaDB collection.

        top_k:
            Number of documents to retrieve.

        category:
            Optional category filter.
            Example: RF, PY, DL.

    Returns:
        List of retrieved documents with:
        - doc_id
        - document
        - category
        - distance
        - similarity

    ChromaDB cosine distance:
        distance = 1 - cosine_similarity

    Therefore:
        similarity = 1 - distance
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "Question must be a non-empty string."
        )

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError(
            "top_k must be a positive integer."
        )

    query_embedding = create_embeddings(
        model,
        [question],
    )[0]

    query_arguments = {
        "query_embeddings": [
            query_embedding.tolist()
        ],
        "n_results": min(
            top_k,
            collection.count(),
        ),
        "include": [
            "documents",
            "metadatas",
            "distances",
        ],
    }

    if category is not None:

        if not isinstance(category, str):
            raise ValueError(
                "Category must be a string."
            )

        query_arguments["where"] = {
            "category": category
        }

    results = collection.query(
        **query_arguments
    )

    retrieved_documents = []

    if not results["ids"] or not results["ids"][0]:
        return retrieved_documents

    for index, doc_id in enumerate(results["ids"][0]):

        distance = float(
            results["distances"][0][index]
        )

        similarity = 1.0 - distance

        document = results["documents"][0][index]

        metadata = results["metadatas"][0][index]

        retrieved_documents.append({
            "doc_id": doc_id,
            "document": document,
            "category": metadata["category"],
            "distance": distance,
            "similarity": similarity,
        })

    return retrieved_documents
