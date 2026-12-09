
"""Part D Task 4: Grounded Answers and Similarity Threshold Guardrail."""

from pathlib import Path
import sys
import json
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval import (
    load_documents,
    load_embedding_model,
    get_collection,
    retrieve,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
REPORT_DIR = ROOT / "reports"

REFUSAL = "I don't have information about that. Please contact support."

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
TOP_K = 10

# Resources initialized once.
documents = []
documents_by_id = {}
embedding_model = None
collection = None
bm25 = None
cross_encoder = None
prompt_template = ""

# Cache retrieval to avoid repeating model inference.
retrieval_cache = {}


def tokenize(text):
    """Tokenize text using the Part D Task 3 convention."""
    return re.findall(r"[a-z0-9]+", text.lower())


def initialize():
    """Load datasets, retrieval resources, models and prompt."""

    global documents
    global documents_by_id
    global embedding_model
    global collection
    global bm25
    global cross_encoder
    global prompt_template

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(GOLDEN_PATH, encoding="utf-8-sig") as file:
        golden = json.load(file)

    with open(OOS_PATH, encoding="utf-8-sig") as file:
        oos = json.load(file)

    assert len(golden) == 16, "Expected 16 golden questions."
    assert len(oos) == 8, "Expected 8 OOS questions."

    with open(PROMPT_PATH, encoding="utf-8-sig") as file:
        prompt_template = file.read()

    assert "{context}" in prompt_template
    assert "{question}" in prompt_template

    documents = load_documents()

    documents_by_id = {
        doc["doc_id"]: doc for doc in documents
    }

    embedding_model = load_embedding_model()

    # IMPORTANT: get_collection() returns (client, collection).
    _, collection = get_collection()

    collection_count = collection.count()

    assert collection_count == len(documents), (
        f"Chroma count {collection_count} does not match "
        f"source document count {len(documents)}."
    )

    # Build BM25 corpus using exact indexed document strings.
    bm25_corpus = [
        tokenize(f"{doc['doc_id']}: {doc['text']}")
        for doc in documents
    ]

    bm25 = BM25Okapi(bm25_corpus)

    cross_encoder = CrossEncoder(
        CROSS_ENCODER_NAME,
        device="cpu",
    )

    print(f"Golden questions: {len(golden)}")
    print(f"OOS questions: {len(oos)}")
    print(f"Policy documents: {len(documents)}")
    print(f"Chroma collection count: {collection_count}")
    print("Embedding model loaded.")
    print("BM25 index loaded.")
    print("Cross-encoder loaded.")
    print("RAG prompt loaded and validated.")

    return golden, oos


def retrieve_best(question):
    """
    Dense + BM25 retrieval, RRF fusion and cross-encoder reranking.

    Dense similarity is retained separately for the threshold
    guardrail.
    """

    if question in retrieval_cache:
        return retrieval_cache[question]

    dense_results = retrieve(
        question,
        embedding_model,
        collection,
        top_k=TOP_K,
    )

    if not dense_results:
        result = {
            "dense_similarity": 0.0,
            "best_doc_id": None,
            "context": "",
            "reranked_doc_ids": [],
        }

        retrieval_cache[question] = result
        return result

    # Highest cosine similarity from dense retrieval.
    dense_similarity = max(
        float(item["similarity"])
        for item in dense_results
    )

    # Dense contribution to RRF.
    rrf_scores = {}

    for rank, item in enumerate(dense_results, start=1):
        doc_id = item["doc_id"]

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )

    # BM25 contribution to RRF.
    query_tokens = tokenize(question)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_order = np.argsort(bm25_scores)[::-1]

    positive_bm25 = [
        int(index)
        for index in bm25_order
        if bm25_scores[index] > 0
    ][:TOP_K]

    for rank, index in enumerate(positive_bm25, start=1):
        doc_id = documents[index]["doc_id"]

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )

    # Select RRF candidates.
    candidates = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True,
    )[:TOP_K]

    # Cross-encoder reranking.
    pairs = [
        (
            question,
            f"{doc_id}: {documents_by_id[doc_id]['text']}",
        )
        for doc_id in candidates
    ]

    cross_scores = cross_encoder.predict(
        pairs,
        show_progress_bar=False,
    )

    reranked = sorted(
        zip(candidates, cross_scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    reranked_doc_ids = [
        doc_id for doc_id, score in reranked
    ]

    best_doc_id = (
        reranked_doc_ids[0]
        if reranked_doc_ids
        else None
    )

    context = (
        documents_by_id[best_doc_id]["text"]
        if best_doc_id
        else ""
    )

    result = {
        "dense_similarity": dense_similarity,
        "best_doc_id": best_doc_id,
        "context": context,
        "reranked_doc_ids": reranked_doc_ids,
    }

    retrieval_cache[question] = result
    return result


def generate_grounded_stub(prompt, context):
    """
    Deterministic extractive fallback.

    This project currently uses no generative LLM.
    Returning the retrieved policy text prevents the fallback
    from inventing policies or unsupported details.
    """

    if not context:
        return REFUSAL

    return context.strip()


def answer(question, threshold=0.35):
    """
    Retrieve and rerank policy context, apply the dense similarity
    threshold, and return a grounded answer or exact refusal.
    """

    result = retrieve_best(question)

    if result["dense_similarity"] < threshold:
        return REFUSAL

    if not result["context"]:
        return REFUSAL

    formatted_prompt = prompt_template.format(
        context=result["context"],
        question=question,
    )

    return generate_grounded_stub(
        formatted_prompt,
        result["context"],
    )


def evaluate_thresholds(golden, oos):
    """Evaluate the six thresholds on the same 24 questions."""

    threshold_rows = []

    for threshold in THRESHOLDS:

        golden_answered = 0
        oos_refused = 0
        near_refused = 0
        far_refused = 0

        # Evaluate answerable golden questions.
        for item in golden:

            response = answer(
                item["question"],
                threshold,
            )

            if response != REFUSAL:
                golden_answered += 1

        # Evaluate unanswerable OOS questions.
        for item in oos:

            response = answer(
                item["question"],
                threshold,
            )

            if response == REFUSAL:

                oos_refused += 1

                if item["type"] == "near":
                    near_refused += 1

                elif item["type"] == "far":
                    far_refused += 1

        golden_share = golden_answered / len(golden)
        oos_share = oos_refused / len(oos)

        combined_correct = golden_answered + oos_refused

        combined_rate = (
            combined_correct / (len(golden) + len(oos))
        )

        threshold_rows.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_total": len(golden),
            "golden_answered_share": golden_share,
            "oos_refused": oos_refused,
            "oos_total": len(oos),
            "oos_refused_share": oos_share,
            "near_oos_refused": near_refused,
            "far_oos_refused": far_refused,
            "combined_correct": combined_correct,
            "combined_total": len(golden) + len(oos),
            "combined_correct_rate": combined_rate,
        })

        print(
            f"Threshold {threshold:.2f} | "
            f"Golden answered: {golden_answered}/16 | "
            f"OOS refused: {oos_refused}/8 | "
            f"Combined: {combined_rate:.3f}"
        )

    # Highest combined rate; ties are resolved by lower threshold.
    best_row = sorted(
        threshold_rows,
        key=lambda row: (
            -row["combined_correct_rate"],
            row["threshold"],
        ),
    )[0]

    best_threshold = best_row["threshold"]

    # Create detailed predictions at the selected threshold.
    predictions = []

    for item in golden:

        result = retrieve_best(item["question"])

        response = answer(
            item["question"],
            best_threshold,
        )

        predictions.append({
            "question_id": "",
            "question": item["question"],
            "group": "golden",
            "expected_doc_id": item["expected_doc_id"],
            "retrieved_doc_id": result["best_doc_id"],
            "dense_similarity": result["dense_similarity"],
            "decision": (
                "answered" if response != REFUSAL else "refused"
            ),
            "answer": response,
        })

    for item in oos:

        result = retrieve_best(item["question"])

        response = answer(
            item["question"],
            best_threshold,
        )

        predictions.append({
            "question_id": item["id"],
            "question": item["question"],
            "group": f"oos_{item['type']}",
            "expected_doc_id": "",
            "retrieved_doc_id": result["best_doc_id"],
            "dense_similarity": result["dense_similarity"],
            "decision": (
                "refused" if response == REFUSAL else "answered"
            ),
            "answer": response,
        })

    # Save threshold metrics.
    metrics_path = REPORT_DIR / "partD_grounded_thresholds.csv"

    pd.DataFrame(threshold_rows).to_csv(
        metrics_path,
        index=False,
    )

    # Save predictions at the selected threshold.
    predictions_path = REPORT_DIR / "partD_grounded_answers.csv"

    pd.DataFrame(predictions).to_csv(
        predictions_path,
        index=False,
    )

    # Write analysis report.
    report_path = REPORT_DIR / "partD_grounded_analysis.md"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write(
            "# Part D — Grounded Answers and Threshold Guardrail\n\n"
        )

        file.write("## Method\n\n")

        file.write(
            "Questions are retrieved using dense cosine similarity "
            "and BM25. Their rankings are combined using Reciprocal "
            "Rank Fusion (RRF, k=60), then reranked using a "
            "cross-encoder. The maximum dense cosine similarity "
            "is used independently by the threshold guardrail.\n\n"
        )

        file.write(
            "The answer generator is a deterministic extractive "
            "stub. It returns the selected policy text without "
            "using a generative language model.\n\n"
        )

        file.write("## Threshold results\n\n")

        file.write(
            "| Threshold | Golden answered | OOS refused | "
            "Combined correct |\n"
        )

        file.write("|---:|---:|---:|---:|\n")

        for row in threshold_rows:

            file.write(
                f"| {row['threshold']:.2f} "
                f"| {row['golden_answered']}/16 "
                f"| {row['oos_refused']}/8 "
                f"| {row['combined_correct_rate']:.3f} |\n"
            )

        file.write("\n## Selected threshold\n\n")

        file.write(
            f"The selected threshold is **{best_threshold:.2f}**, "
            f"with a combined correct-behaviour rate of "
            f"**{best_row['combined_correct_rate']:.3f}** "
            f"({best_row['combined_correct']}/"
            f"{best_row['combined_total']}).\n\n"
        )

        file.write("## Interpretation\n\n")

        file.write(
            "A lower threshold allows more questions through, "
            "which can improve answer coverage but may allow "
            "unanswerable questions to receive unsupported policy "
            "responses. A higher threshold refuses more questions, "
            "which can improve out-of-scope protection but may also "
            "reject legitimate questions. The selected threshold "
            "balances these behaviours on the 24-question evaluation "
            "set. Results are specific to the synthetic dataset.\n"
        )

    print("\nSelected threshold:", best_threshold)

    print(
        "Combined correct behaviour:",
        f"{best_row['combined_correct_rate']:.3f}",
    )

    print("\nReports saved:")
    print(metrics_path)
    print(predictions_path)
    print(report_path)

    return best_threshold


def main():

    print("=" * 65)
    print("PART D TASK 4: GROUNDED ANSWER EVALUATION")
    print("=" * 65)

    golden, oos = initialize()

    print("\nRunning threshold sweep...\n")

    best_threshold = evaluate_thresholds(golden, oos)

    print("\nTask 4 evaluation completed.")
    print(f"Selected similarity threshold: {best_threshold:.2f}")


if __name__ == "__main__":
    main()
