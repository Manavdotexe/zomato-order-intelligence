"""Offline Guarded RAG Evaluation Runner (Phase 4.3A Prototype)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.guarded_rag import (
    DEFAULT_MAX_NEW_TOKENS,
    GuardedRAGResponse,
    RetrievalStrategy,
    SupportContextRetriever,
    VALID_STRATEGIES,
    answer_with_guarded_rag,
)
from src.llm import get_local_llm

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
REPORT_DIR = ROOT / "reports"


def load_benchmark_questions() -> list[dict[str, Any]]:
    """Load the 16 golden and 8 OOS benchmark questions unchanged."""
    with open(GOLDEN_PATH, encoding="utf-8-sig") as f:
        golden = json.load(f)
    with open(OOS_PATH, encoding="utf-8-sig") as f:
        oos = json.load(f)

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(golden, start=1):
        rows.append(
            {
                "question_id": f"Q{idx:02d}",
                "question_type": "golden",
                "question": str(item["question"]),
                "expected_doc_id": str(item["expected_doc_id"]),
            }
        )
    for item in oos:
        rows.append(
            {
                "question_id": str(item["id"]),
                "question_type": f"oos_{item['type']}",
                "question": str(item["question"]),
                "expected_doc_id": "",
            }
        )
    return rows


def select_questions(
    questions: list[dict[str, Any]],
    *,
    mode: str,
    limit: int | None,
) -> list[dict[str, Any]]:
    """Select all 24 questions for full mode or a balanced subset for pilot mode."""
    if mode == "full":
        return questions[:limit] if limit else questions

    max_items = limit if (limit is not None and limit > 0) else 3
    golden = [q for q in questions if q["question_type"] == "golden"]
    oos = [q for q in questions if q["question_type"].startswith("oos_")]
    selected: list[dict[str, Any]] = []
    if golden:
        selected.append(golden[0])
    if len(golden) > 3 and max_items >= 3:
        selected.append(golden[3])
    if oos and len(selected) < max_items:
        selected.append(oos[0])
    for q in questions:
        if len(selected) >= max_items:
            break
        if q not in selected:
            selected.append(q)
    return selected[:max_items]


def response_to_record(
    q: dict[str, Any],
    rrf_ids: list[str],
    reranked_ids: list[str],
    res: GuardedRAGResponse,
) -> dict[str, Any]:
    """Serialize response and diagnostics into a flat, privacy-safe record."""
    v = res.verification
    return {
        "question_id": q["question_id"],
        "question_type": q["question_type"],
        "expected_doc_id": q["expected_doc_id"],
        "strategy": res.strategy,
        "retrieved_doc_ids": " | ".join(res.retrieved_doc_ids),
        "rrf_ranking": " | ".join(rrf_ids),
        "reranked_ranking": " | ".join(reranked_ids),
        "max_dense_similarity": round(res.max_dense_similarity, 6),
        "model_id": res.model_id,
        "raw_output": res.raw_output,
        "parsed_answer": res.parsed_answer,
        "parsed_citations": " | ".join(res.parsed_citations),
        "parsed_abstained": res.parsed_abstained,
        "verification_status": v.verification_status,
        "verification_passed": v.passed,
        "citation_valid": v.citation_valid,
        "evidence_support_status": v.evidence_support_status,
        "contradiction_detected": v.contradiction_detected,
        "unsupported_claims": " | ".join(v.unsupported_claims),
        "manual_review_required": v.manual_review_required,
        "rejection_reasons": "; ".join(v.rejection_reasons),
        "final_safe_answer": res.final_answer,
        "final_citations": " | ".join(res.final_citations),
        "final_abstained": res.final_abstained,
        "abstention_reason": res.abstention_reason or "",
        "is_genuine_llm": res.is_genuine_llm,
        "used_fallback": res.used_fallback,
        "latency_seconds": round(res.latency_seconds, 6),
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "generation_error": res.generation_error or "",
    }


def run_guarded_evaluation(
    *,
    strategies: tuple[RetrievalStrategy, ...],
    mode: str = "pilot",
    limit: int | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    local_files_only: bool = True,
    save_csv_path: Path | None = None,
) -> pd.DataFrame:
    """Run guarded RAG across selected questions and retrieval strategies."""
    questions = select_questions(
        load_benchmark_questions(),
        mode=mode,
        limit=limit,
    )
    need_reranker = any(
        s in ("cross_encoder_top1", "cross_encoder_top3") for s in strategies
    )
    retriever = SupportContextRetriever(load_reranker=need_reranker)
    loaded = get_local_llm(local_files_only=local_files_only)
    print(
        f"Loaded LLM singleton: {loaded.model_id} "
        f"(load_seconds={loaded.load_seconds:.2f}) | mode={mode} | "
        f"questions={len(questions)} | strategies={list(strategies)}"
    )

    records: list[dict[str, Any]] = []
    for strategy in strategies:
        print(f"\n=== GUARDED RAG STRATEGY: {strategy} ===")
        for q in questions:
            ctx = retriever.retrieve_context(q["question"], strategy=strategy)
            res = answer_with_guarded_rag(
                q["question"],
                ctx,
                corpus_doc_ids=retriever.corpus_doc_ids,
                max_new_tokens=max_new_tokens,
                local_files_only=local_files_only,
            )
            rec = response_to_record(q, ctx.rrf_ids, ctx.reranked_ids, res)
            records.append(rec)
            print(
                f"  {rec['question_id']} ({rec['question_type']}) | "
                f"status={rec['verification_status']} | abstained={rec['final_abstained']} | "
                f"cites={rec['final_citations'] or '[]'} | t={rec['latency_seconds']:.2f}s"
            )

    df = pd.DataFrame(records)
    if save_csv_path is not None:
        save_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv_path, index=False)
        print(f"\nSaved guarded RAG records to: {save_csv_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the offline guarded Qwen RAG prototype."
    )
    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot",
        help="Use 'pilot' for quick smoke checks or 'full' for 24-question eval.",
    )
    parser.add_argument(
        "--strategy",
        choices=["all", *VALID_STRATEGIES],
        default="cross_encoder_top1",
        help="Retrieval-context strategy or 'all'.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on questions run (defaults to 3 in pilot mode).",
    )
    parser.add_argument(
        "--save-csv",
        type=str,
        default="",
        help="Optional CSV output path (never overwrites Phase 4.2 pilot files).",
    )
    args = parser.parse_args()

    selected_strategies: tuple[RetrievalStrategy, ...] = (
        VALID_STRATEGIES
        if args.strategy == "all"
        else (args.strategy,)  # type: ignore[assignment]
    )
    save_path = Path(args.save_csv) if args.save_csv.strip() else None
    if save_path is None and args.mode == "full":
        save_path = REPORT_DIR / "partD_guarded_rag_predictions.csv"

    run_guarded_evaluation(
        strategies=selected_strategies,
        mode=args.mode,
        limit=args.limit,
        save_csv_path=save_path,
    )


if __name__ == "__main__":
    main()
