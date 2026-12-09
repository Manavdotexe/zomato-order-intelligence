
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval import (
    build_index,
    retrieve,
    CHUNK_SIZE,
)


def main():

    print("=" * 65)
    print("PART D - BUILD LOCAL RETRIEVAL INDEX")
    print("=" * 65)

    # 1. Build the persistent ChromaDB index.
    result = build_index(rebuild=True)

    collection = result["collection"]
    documents = result["documents"]
    indexed_texts = result["indexed_texts"]
    embeddings = result["embeddings"]
    model = result["model"]

    # 2. Document count.
    print("\nDOCUMENT INDEXING")
    print("-" * 45)

    print("Source documents:", len(documents))
    print("Indexed documents:", collection.count())

    assert len(documents) == 18
    assert collection.count() == 18

    print("All 18 documents indexed successfully.")

    # 3. Verify embedding dimensions.
    print("\nEMBEDDING VALIDATION")
    print("-" * 45)

    print("Embedding model:", model.get_embedding_dimension())
    print("Embedding matrix shape:", embeddings.shape)

    assert embeddings.shape == (18, 384)

    norms = np.linalg.norm(embeddings, axis=1)

    print("Minimum vector norm:", float(norms.min()))
    print("Maximum vector norm:", float(norms.max()))

    assert np.allclose(norms, 1.0, atol=1e-6)

    print("All vectors are unit-normalised.")

    # 4. Document lengths and chunking.
    print("\nDOCUMENT LENGTH AND CHUNKING")
    print("-" * 45)

    text_lengths = [
        len(document["text"])
        for document in documents
    ]

    indexed_lengths = [
        len(text)
        for text in indexed_texts
    ]

    longest_text = max(text_lengths)
    longest_indexed = max(indexed_lengths)

    print("Longest policy text:", longest_text, "characters")
    print("Longest indexed string:", longest_indexed, "characters")
    print("Recursive splitter chunk size:", CHUNK_SIZE)

    # Verify that every document remains a single chunk.
    from src.retrieval import recursive_character_split

    chunk_counts = [
        len(recursive_character_split(
            text,
            chunk_size=CHUNK_SIZE,
        ))
        for text in indexed_texts
    ]

    print("Total chunks:", sum(chunk_counts))
    print("Documents split into multiple chunks:",
          sum(count > 1 for count in chunk_counts))

    assert all(count == 1 for count in chunk_counts)

    print(
        "All policies remain single chunks. "
        "Splitting these short, self-contained policies "
        "would unnecessarily separate policy identifiers "
        "from their rules."
    )

    # 5. Category metadata verification.
    print("\nCATEGORY METADATA")
    print("-" * 45)

    category_counts = {}

    for document in documents:
        category = document["category"]
        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    for category, count in sorted(category_counts.items()):
        print(f"{category}: {count} documents")

    # 6. Metadata-filtered retrieval.
    print("\nMETADATA-FILTERED RETRIEVAL")
    print("-" * 45)

    question = "How long until my cancelled order's money comes back?"

    results = retrieve(
        question=question,
        model=model,
        collection=collection,
        top_k=3,
        category="RF",
    )

    print("Question:", question)
    print("Metadata filter: category = RF")

    for rank, item in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print("Document ID:", item["doc_id"])
        print("Category:", item["category"])
        print("Cosine distance:", round(item["distance"], 6))
        print("Cosine similarity:", round(item["similarity"], 6))
        print("Document:", item["document"])

        assert item["category"] == "RF"

    # 7. Final verification.
    print("\n" + "=" * 65)
    print("RETRIEVAL INDEX BUILD COMPLETED")
    print("=" * 65)

    print("Persistent location:", ROOT / "chroma_store")
    print("Collection: help_center")
    print("Distance metric: cosine")
    print("Documents indexed:", collection.count())
    print("Embedding dimension: 384")


if __name__ == "__main__":
    main()
