
import sys
import gc
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval import (
    load_documents,
    load_embedding_model,
    get_collection,
    retrieve,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
REPORT_DIR = ROOT / "reports"

TOP_K = 10
RRF_K = 60
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text):
    """Tokenize text using the required lowercase alphanumeric pattern."""
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(rankings, k=60):
    """
    Combine ranked lists using Reciprocal Rank Fusion.

    Each ranking is a list of document IDs ordered from best to worst.
    """
    scores = {}

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (
                1.0 / (k + rank)
            )

    return sorted(
        scores.keys(),
        key=lambda doc_id: scores[doc_id],
        reverse=True,
    )


def calculate_metrics(ranks):
    """Calculate HitRate@3 and Mean Reciprocal Rank."""
    total = len(ranks)

    hits_at_3 = sum(
        rank is not None and rank <= 3
        for rank in ranks
    )

    reciprocal_ranks = [
        1.0 / rank if rank is not None else 0.0
        for rank in ranks
    ]

    return {
        "HitRate@3": hits_at_3 / total,
        "MRR": float(np.mean(reciprocal_ranks)),
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PART D - RETRIEVAL STRATEGIES EVALUATION")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load documents and golden questions
    # ---------------------------------------------------------

    print("\n1. LOADING DATA")
    print("-" * 50)

    documents = load_documents()

    import json

    with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
        golden_questions = json.load(file)

    assert len(golden_questions) == 16, (
        f"Expected 16 golden questions, got {len(golden_questions)}"
    )

    document_map = {
        doc["doc_id"]: f'{doc["doc_id"]}: {doc["text"]}'
        for doc in documents
    }

    assert len(document_map) == len(documents)
    assert all(
        item["expected_doc_id"] in document_map
        for item in golden_questions
    ), "A golden expected_doc_id is missing from the policy corpus."

    print(f"Policy documents: {len(documents)}")
    print(f"Golden questions: {len(golden_questions)}")

    # ---------------------------------------------------------
    # 2. Build BM25 index
    # ---------------------------------------------------------

    print("\n2. BUILDING BM25 INDEX")
    print("-" * 50)

    doc_ids = list(document_map.keys())
    corpus_texts = [document_map[doc_id] for doc_id in doc_ids]
    tokenized_corpus = [tokenize(text) for text in corpus_texts]

    bm25 = BM25Okapi(tokenized_corpus)

    print(f"BM25 documents indexed: {len(tokenized_corpus)}")

    # ---------------------------------------------------------
    # 3. Dense retrieval
    # ---------------------------------------------------------

    print("\n3. RUNNING DENSE RETRIEVAL")
    print("-" * 50)

    client, collection = get_collection()
    embedding_model = load_embedding_model()

    dense_rankings = []
    bm25_rankings = []

    for index, item in enumerate(golden_questions, start=1):
        question = item["question"]

        results = retrieve(
            question=question,
            model=embedding_model,
            collection=collection,
            top_k=TOP_K,
        )

        dense_ids = [result["doc_id"] for result in results]
        dense_rankings.append(dense_ids)

        # BM25 retrieval
        query_tokens = tokenize(question)
        bm25_scores = bm25.get_scores(query_tokens)

        # Keep only documents with positive BM25 scores.
        positive_indices = [
            i for i, score in enumerate(bm25_scores)
            if score > 0
        ]

        positive_indices.sort(
            key=lambda i: bm25_scores[i],
            reverse=True,
        )

        bm25_ids = [
            doc_ids[i]
            for i in positive_indices[:TOP_K]
        ]

        bm25_rankings.append(bm25_ids)

        print(f"Question {index:02d}/16 completed")

    print("Dense retrieval completed.")
    print("BM25 retrieval completed.")

    # Release the embedding model before loading the reranker.
    del embedding_model
    gc.collect()

    # ---------------------------------------------------------
    # 4. Hybrid retrieval using RRF
    # ---------------------------------------------------------

    print("\n4. RUNNING HYBRID RETRIEVAL (RRF)")
    print("-" * 50)

    hybrid_rankings = []

    for dense_ids, bm25_ids in zip(
        dense_rankings,
        bm25_rankings,
    ):
        fused = reciprocal_rank_fusion(
            rankings=[dense_ids, bm25_ids],
            k=RRF_K,
        )

        hybrid_rankings.append(fused[:TOP_K])

    print("RRF fusion completed.")
    print(f"RRF constant k: {RRF_K}")

    # ---------------------------------------------------------
    # 5. Hybrid + cross-encoder reranking
    # ---------------------------------------------------------

    print("\n5. LOADING CROSS-ENCODER RERANKER")
    print("-" * 50)

    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(
        RERANKER_NAME,
        device="cpu",
    )

    print(f"Reranker loaded: {RERANKER_NAME}")

    reranked_rankings = []

    for index, item in enumerate(golden_questions, start=1):
        question = item["question"]
        candidates = hybrid_rankings[index - 1]

        pairs = [
            (question, document_map[doc_id])
            for doc_id in candidates
        ]

        scores = reranker.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        ordered = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )

        reranked_rankings.append([
            doc_id for doc_id, score in ordered
        ])

        print(f"Question {index:02d}/16 reranked")

    del reranker
    gc.collect()

    print("Cross-encoder reranking completed.")

    # ---------------------------------------------------------
    # 6. Evaluate all four strategies
    # ---------------------------------------------------------

    print("\n6. CALCULATING RETRIEVAL METRICS")
    print("-" * 50)

    strategies = {
        "Dense": dense_rankings,
        "BM25": bm25_rankings,
        "Hybrid_RRF": hybrid_rankings,
        "Hybrid_Reranked": reranked_rankings,
    }

    metric_rows = []
    detailed_rows = []

    for strategy_name, rankings in strategies.items():
        ranks = []

        for index, item in enumerate(golden_questions):
            expected = item["expected_doc_id"]
            ranking = rankings[index]

            if expected in ranking:
                rank = ranking.index(expected) + 1
            else:
                rank = None

            ranks.append(rank)

            detailed_rows.append({
                "question_id": index + 1,
                "question": item["question"],
                "expected_doc_id": expected,
                "strategy": strategy_name,
                "expected_rank": rank if rank is not None else "MISS",
                "hit_at_3": (
                    rank is not None and rank <= 3
                ),
                "top_10_results": " | ".join(ranking),
            })

        metrics = calculate_metrics(ranks)

        metric_rows.append({
            "strategy": strategy_name,
            "HitRate@3": metrics["HitRate@3"],
            "MRR": metrics["MRR"],
        })

    metrics_df = pd.DataFrame(metric_rows)
    details_df = pd.DataFrame(detailed_rows)

    metrics_df.to_csv(
        REPORT_DIR / "partD_retrieval_metrics.csv",
        index=False,
    )

    details_df.to_csv(
        REPORT_DIR / "partD_retrieval_rankings.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 7. Failure analysis
    # ---------------------------------------------------------

    print("\n7. RETRIEVAL FAILURE ANALYSIS")
    print("-" * 50)

    failure_rows = []

    for index, item in enumerate(golden_questions):
        expected = item["expected_doc_id"]

        row = {
            "question_id": index + 1,
            "question": item["question"],
            "expected_doc_id": expected,
        }

        has_failure = False

        for strategy_name, rankings in strategies.items():
            ranking = rankings[index]

            rank = (
                ranking.index(expected) + 1
                if expected in ranking
                else None
            )

            row[f"{strategy_name}_rank"] = (
                rank if rank is not None else "MISS"
            )

            row[f"{strategy_name}_miss_at_3"] = (
                rank is None or rank > 3
            )

            if rank is None or rank > 3:
                has_failure = True

        if has_failure:
            failure_rows.append(row)

    failures_df = pd.DataFrame(failure_rows)

    failures_df.to_csv(
        REPORT_DIR / "partD_retrieval_failures.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 8. Display results
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("RETRIEVAL PERFORMANCE SUMMARY")
    print("=" * 70)

    print(
        metrics_df.to_string(
            index=False,
            formatters={
                "HitRate@3": "{:.4f}".format,
                "MRR": "{:.4f}".format,
            },
        )
    )

    print("\n" + "=" * 70)
    print("EXPECTED DOCUMENT RANKS")
    print("=" * 70)

    for index, item in enumerate(golden_questions):
        print(f"\nQ{index + 1}: {item['question']}")
        print(f"Expected: {item['expected_doc_id']}")

        for strategy_name, rankings in strategies.items():
            ranking = rankings[index]

            if item["expected_doc_id"] in ranking:
                rank = ranking.index(item["expected_doc_id"]) + 1
                print(f"  {strategy_name}: Rank {rank}")
            else:
                print(f"  {strategy_name}: MISS (outside top 10)")

    print("\n" + "=" * 70)
    print("FAILURES: EXPECTED DOCUMENT OUTSIDE TOP 3")
    print("=" * 70)

    if failures_df.empty:
        print("No top-3 failures across the four strategies.")
    else:
        print(
            failures_df[
                ["question_id", "expected_doc_id"]
                + [
                    f"{name}_rank"
                    for name in strategies
                ]
            ].to_string(index=False)
        )

    print("\nREPORTS SAVED")
    print("-" * 50)
    print("reports/partD_retrieval_metrics.csv")
    print("reports/partD_retrieval_rankings.csv")
    print("reports/partD_retrieval_failures.csv")

    print("\nRETRIEVAL EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
