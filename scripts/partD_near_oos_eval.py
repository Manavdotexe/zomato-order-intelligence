"""Part D Phase D1: Systematic near-OOS abstention threshold evaluation.

Read-only evaluation over the existing 16 golden and 8 OOS questions using the
existing ChromaDB index, MiniLM dense embeddings, BM25, RRF (k=60), and
cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

Does not rebuild ChromaDB, modify datasets, or alter production `/support/ask`.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval import (  # noqa: E402
    CROSS_ENCODER_MODEL_NAME,
    get_collection,
    load_documents,
    load_embedding_model,
    retrieve,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
RRF_K = 60
TOP_K = 10


def tokenize(text: str) -> list[str]:
    """Tokenize text identically to the Part D retrieval scripts."""
    return re.findall(r"[a-z0-9]+", text.lower())


def collect_retrieval_signals() -> list[dict]:
    """Compute dense, reranked-dense, cross-encoder, and gap signals for 24 queries."""
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8-sig"))
    oos = json.loads(OOS_PATH.read_text(encoding="utf-8-sig"))
    docs = load_documents()
    docs_by_id = {doc["doc_id"]: doc for doc in docs}

    emb_model = load_embedding_model()
    _, collection = get_collection()
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_NAME, device="cpu")
    bm25 = BM25Okapi([tokenize(f"{doc['doc_id']}: {doc['text']}") for doc in docs])

    queries: list[tuple[str, str, str, str]] = [
        ("golden", f"Q{idx:02d}", item["question"], item["expected_doc_id"])
        for idx, item in enumerate(golden, start=1)
    ]
    queries.extend(
        (f"oos_{item['type']}", item["id"], item["question"], "")
        for item in oos
    )

    scored: list[dict] = []
    for group, qid, question, expected_id in queries:
        dense_results = retrieve(
            question=question,
            model=emb_model,
            collection=collection,
            top_k=TOP_K,
        )
        dense_by_id = {
            item["doc_id"]: float(item["similarity"]) for item in dense_results
        }
        dense_ids = [item["doc_id"] for item in dense_results]

        bm25_scores = bm25.get_scores(tokenize(question))
        positive_indices = sorted(
            (i for i, score in enumerate(bm25_scores) if score > 0),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:TOP_K]
        bm25_ids = [docs[i]["doc_id"] for i in positive_indices]

        rrf_scores: dict[str, float] = {}
        for ranking in (dense_ids, bm25_ids):
            for rank, doc_id in enumerate(ranking, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)

        candidates = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:TOP_K]
        pairs = [
            (question, f"{doc_id}: {docs_by_id[doc_id]['text']}")
            for doc_id in candidates
        ]
        ce_scores = cross_encoder.predict(pairs, show_progress_bar=False)
        reranked = sorted(
            zip(candidates, ce_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        top1_id, top1_ce = reranked[0][0], float(reranked[0][1])
        top2_ce = float(reranked[1][1]) if len(reranked) > 1 else -999.0

        scored.append(
            {
                "group": group,
                "qid": qid,
                "expected_id": expected_id,
                "retrieved_id": top1_id,
                "dense_max": float(dense_results[0]["similarity"]),
                "dense_reranked": dense_by_id.get(top1_id, 0.0),
                "ce_top1": top1_ce,
                "ce_gap": top1_ce - top2_ce,
            }
        )

    return scored


def evaluate_rule(scored: list[dict], accept_fn) -> dict:
    """Compute golden/near-OOS/far-OOS acceptance and refusal counts."""
    golden_rows = [r for r in scored if r["group"] == "golden"]
    near_rows = [r for r in scored if r["group"] == "oos_near"]
    far_rows = [r for r in scored if r["group"] == "oos_far"]

    golden_accepted = sum(1 for r in golden_rows if accept_fn(r))
    near_accepted = sum(1 for r in near_rows if accept_fn(r))
    far_accepted = sum(1 for r in far_rows if accept_fn(r))

    false_refusals = len(golden_rows) - golden_accepted
    false_accepts = near_accepted + far_accepted
    oos_refused = (len(near_rows) - near_accepted) + (len(far_rows) - far_accepted)
    combined_correct = golden_accepted + oos_refused

    return {
        "golden_accepted": golden_accepted,
        "golden_total": len(golden_rows),
        "false_refusals": false_refusals,
        "near_accepted": near_accepted,
        "near_total": len(near_rows),
        "far_accepted": far_accepted,
        "far_total": len(far_rows),
        "false_accepts": false_accepts,
        "oos_refused": oos_refused,
        "combined_correct": combined_correct,
        "combined_rate": combined_correct / len(scored),
    }


def main() -> None:
    scored = collect_retrieval_signals()

    print("=" * 88)
    print("PART D PHASE D1 - SYSTEMATIC NEAR-OOS ABSTENTION EVALUATION (24 QUERIES)")
    print("=" * 88)

    configs: list[tuple[str, object]] = []
    for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        configs.append((f"dense_max >= {t:.2f}", lambda r, t=t: r["dense_max"] >= t))
    for t in (0.25, 0.28, 0.29, 0.30, 0.35):
        configs.append((f"dense_reranked >= {t:.2f}", lambda r, t=t: r["dense_reranked"] >= t))
    for t in (-11.5, -11.0, -10.5, -10.0, -8.0, -6.0, -4.0, -2.0):
        configs.append(
            (
                f"dense_max >= 0.25 & ce_top1 >= {t:.1f}",
                lambda r, t=t: r["dense_max"] >= 0.25 and r["ce_top1"] >= t,
            )
        )
    for t in (0.00, 0.05, 0.10, 0.25, 0.50):
        configs.append(
            (
                f"dense_max >= 0.25 & ce_gap >= {t:.2f}",
                lambda r, t=t: r["dense_max"] >= 0.25 and r["ce_gap"] >= t,
            )
        )

    for label, fn in configs:
        m = evaluate_rule(scored, fn)
        print(
            f"{label:<36} | golden={m['golden_accepted']:2d}/16 (false_ref={m['false_refusals']:2d}) | "
            f"near_acc={m['near_accepted']}/4 | far_acc={m['far_accepted']}/4 | "
            f"false_acc={m['false_accepts']}/8 | comb={m['combined_correct']:2d}/24 ({m['combined_rate']:.2%})"
        )


if __name__ == "__main__":
    main()
