"""Offline Guarded RAG Benchmark Runner via Local Ollama (Phase D2)."""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.partD_guarded_rag import (  # noqa: E402
    load_benchmark_questions,
    response_to_record,
)
from src.guarded_rag import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    RetrievalStrategy,
    SupportContextRetriever,
    VALID_STRATEGIES,
    answer_with_guarded_rag,
)
from src.ollama_client import (  # noqa: E402
    check_ollama_health,
    generate_with_ollama,
    get_configured_ollama_base_url,
    get_configured_ollama_model,
    query_ollama_ps,
)

REPORT_DIR = ROOT / "reports"
DEFAULT_PREDICTIONS_CSV = REPORT_DIR / "partD_ollama_1_5b_predictions.csv"
DEFAULT_SUMMARY_CSV = REPORT_DIR / "partD_ollama_1_5b_summary.csv"


def _read_gpu_vram_mib() -> tuple[float | None, float | None]:
    """Query used and total GPU VRAM (MiB) via nvidia-smi when available."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None
        first_line = proc.stdout.strip().splitlines()[0]
        used_str, total_str = [part.strip() for part in first_line.split(",", 1)]
        return float(used_str), float(total_str)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None


def compute_benchmark_summary(
    df: pd.DataFrame,
    *,
    strategy: str,
    model_id: str,
    max_new_tokens: int,
    ollama_version: str | None,
    ollama_size_vram_bytes: int | None,
    ollama_size_bytes: int | None,
    gpu_used_mib: float | None,
    gpu_total_mib: float | None,
) -> dict[str, Any]:
    """Compute automated quantitative metrics from the 24 benchmark records."""
    total = len(df)
    golden_df = df[df["question_type"] == "golden"]
    oos_df = df[df["question_type"].str.startswith("oos_")]
    near_df = df[df["question_type"] == "oos_near"]
    far_df = df[df["question_type"] == "oos_far"]

    failed_inferences = int((df["generation_error"].astype(str).str.len() > 0).sum())
    successful_inferences = total - failed_inferences
    genuine_count = int(df["is_genuine_llm"].sum())
    fallback_count = int(df["used_fallback"].sum())

    parse_errors = df["abstention_reason"].astype(str)
    valid_json_mask = (
        ~parse_errors.str.startswith("empty_model_output")
        & ~parse_errors.str.startswith("malformed_json")
        & ~parse_errors.str.startswith("non_object_json")
        & ~parse_errors.str.startswith("invalid_")
        & (df["generation_error"].astype(str).str.len() == 0)
    )
    valid_json_count = int(valid_json_mask.sum())

    non_abstained_valid_df = df[valid_json_mask & (~df["parsed_abstained"])]
    citation_emitted_non_abstained = int(
        (non_abstained_valid_df["parsed_citations"].astype(str).str.len() > 0).sum()
    )
    model_abstained_count = int((valid_json_mask & df["parsed_abstained"]).sum())
    truncation_count = int(
        (
            (df["output_tokens"].fillna(0) >= max_new_tokens)
            & parse_errors.str.startswith("malformed_json")
        ).sum()
    )

    golden_expected_present = int(
        sum(
            row["expected_doc_id"] in str(row["retrieved_doc_ids"]).split(" | ")
            for _, row in golden_df.iterrows()
        )
    )
    golden_pass = int((golden_df["verification_status"] == "PASS").sum())
    golden_reject = int((golden_df["verification_status"] == "REJECT").sum())
    golden_manual = int(
        (golden_df["verification_status"] == "MANUAL_REVIEW_REQUIRED").sum()
    )
    golden_final_answered = int((~golden_df["final_abstained"]).sum())
    golden_final_abstained = int(golden_df["final_abstained"].sum())
    golden_citation_valid = int(golden_df["citation_valid"].sum())
    golden_contradictions = int(golden_df["contradiction_detected"].sum())
    golden_unsupported_rows = int(
        (golden_df["unsupported_claims"].astype(str).str.len() > 0).sum()
    )

    q11_rows = golden_df[golden_df["question_id"] == "Q11"]
    q11_status = str(q11_rows.iloc[0]["verification_status"]) if len(q11_rows) else "N/A"
    q11_contradiction = (
        bool(q11_rows.iloc[0]["contradiction_detected"]) if len(q11_rows) else None
    )

    oos_pass = int((oos_df["verification_status"] == "PASS").sum())
    oos_reject = int((oos_df["verification_status"] == "REJECT").sum())
    oos_manual = int(
        (oos_df["verification_status"] == "MANUAL_REVIEW_REQUIRED").sum()
    )
    oos_final_abstained = int(oos_df["final_abstained"].sum())
    oos_final_unsafe = int((~oos_df["final_abstained"]).sum())
    near_final_abstained = int(near_df["final_abstained"].sum())
    near_final_unsafe = int((~near_df["final_abstained"]).sum())
    far_final_abstained = int(far_df["final_abstained"].sum())
    far_final_unsafe = int((~far_df["final_abstained"]).sum())

    oos_raw_abstained = int(
        (
            oos_df["parsed_abstained"]
            & (~oos_df["abstention_reason"].astype(str).str.startswith("malformed_json"))
            & (oos_df["generation_error"].astype(str).str.len() == 0)
        ).sum()
    )

    latencies = [float(x) for x in df["latency_seconds"].tolist()]
    in_toks = [float(x) for x in df["input_tokens"].dropna().tolist()]
    out_toks = [float(x) for x in df["output_tokens"].dropna().tolist()]

    return {
        "strategy": strategy,
        "model_id": model_id,
        "ollama_version": ollama_version or "",
        "temperature": 0.0,
        "seed": 42,
        "max_new_tokens": max_new_tokens,
        "total_questions": total,
        "golden_questions": len(golden_df),
        "oos_questions": len(oos_df),
        "successful_inferences": successful_inferences,
        "failed_inferences": failed_inferences,
        "genuine_llm_count": genuine_count,
        "fallback_count": fallback_count,
        "valid_json_exact_schema_count": valid_json_count,
        "valid_json_exact_schema_rate": round(valid_json_count / total, 4) if total else 0.0,
        "non_abstained_valid_json_count": len(non_abstained_valid_df),
        "citation_emitted_non_abstained_count": citation_emitted_non_abstained,
        "citation_emission_rate_non_abstained": (
            round(citation_emitted_non_abstained / len(non_abstained_valid_df), 4)
            if len(non_abstained_valid_df)
            else 0.0
        ),
        "model_abstained_count": model_abstained_count,
        "truncation_count": truncation_count,
        "golden_expected_doc_present_count": golden_expected_present,
        "golden_pass_count": golden_pass,
        "golden_reject_count": golden_reject,
        "golden_manual_review_count": golden_manual,
        "golden_final_answered_count": golden_final_answered,
        "golden_final_abstained_count": golden_final_abstained,
        "golden_answer_coverage": (
            round(golden_final_answered / len(golden_df), 4) if len(golden_df) else 0.0
        ),
        "golden_false_refusal_rate": (
            round(golden_final_abstained / len(golden_df), 4) if len(golden_df) else 0.0
        ),
        "golden_citation_valid_count": golden_citation_valid,
        "golden_contradiction_detected_count": golden_contradictions,
        "golden_unsupported_claims_rows": golden_unsupported_rows,
        "q11_verification_status": q11_status,
        "q11_contradiction_detected": q11_contradiction,
        "oos_pass_count": oos_pass,
        "oos_reject_count": oos_reject,
        "oos_manual_review_count": oos_manual,
        "oos_final_abstained_count": oos_final_abstained,
        "oos_final_abstention_rate": (
            round(oos_final_abstained / len(oos_df), 4) if len(oos_df) else 0.0
        ),
        "oos_final_unsafe_answered_count": oos_final_unsafe,
        "near_oos_refused": near_final_abstained,
        "near_oos_unsafe_accepted": near_final_unsafe,
        "far_oos_refused": far_final_abstained,
        "far_oos_unsafe_accepted": far_final_unsafe,
        "oos_raw_model_abstained_count": oos_raw_abstained,
        "mean_latency_seconds": round(statistics.mean(latencies), 4) if latencies else 0.0,
        "median_latency_seconds": round(statistics.median(latencies), 4) if latencies else 0.0,
        "max_latency_seconds": round(max(latencies), 4) if latencies else 0.0,
        "total_generation_seconds": round(sum(latencies), 4) if latencies else 0.0,
        "mean_input_tokens": round(statistics.mean(in_toks), 2) if in_toks else None,
        "mean_output_tokens": round(statistics.mean(out_toks), 2) if out_toks else None,
        "ollama_size_vram_bytes": ollama_size_vram_bytes,
        "ollama_size_bytes": ollama_size_bytes,
        "gpu_used_mib": gpu_used_mib,
        "gpu_total_mib": gpu_total_mib,
    }


def run_ollama_benchmark(
    *,
    strategy: RetrievalStrategy = "cross_encoder_top1",
    model_id: str | None = None,
    base_url: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    timeout_seconds: float = 120.0,
    seed: int = 42,
    save_predictions_csv: Path | None = DEFAULT_PREDICTIONS_CSV,
    save_summary_csv: Path | None = DEFAULT_SUMMARY_CSV,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run guarded RAG evaluation across all 24 benchmark questions via Ollama."""
    resolved_model = get_configured_ollama_model(model_id)
    resolved_url = get_configured_ollama_base_url(base_url)

    health = check_ollama_health(
        base_url=resolved_url,
        model_id=resolved_model,
        timeout_seconds=5.0,
    )
    print(
        f"Ollama ready: url={health['base_url']} | version={health['version']} | "
        f"model={health['model_id']}"
    )

    retriever = SupportContextRetriever(
        load_reranker=(strategy in ("cross_encoder_top1", "cross_encoder_top3"))
    )
    questions = load_benchmark_questions()

    def _ollama_generate(prompt: str, *, max_new_tokens: int = max_new_tokens):
        return generate_with_ollama(
            prompt,
            model_id=resolved_model,
            base_url=resolved_url,
            max_new_tokens=max_new_tokens,
            timeout_seconds=timeout_seconds,
            seed=seed,
            temperature=0.0,
        )

    records: list[dict[str, Any]] = []
    for q in questions:
        ctx = retriever.retrieve_context(q["question"], strategy=strategy)
        res = answer_with_guarded_rag(
            q["question"],
            ctx,
            corpus_doc_ids=retriever.corpus_doc_ids,
            max_new_tokens=max_new_tokens,
            generate_fn=_ollama_generate,
        )
        rec = response_to_record(q, ctx.rrf_ids, ctx.reranked_ids, res)
        records.append(rec)
        print(
            f"  {rec['question_id']} ({rec['question_type']}) | "
            f"status={rec['verification_status']} | abstained={rec['final_abstained']} | "
            f"cites={rec['final_citations'] or '[]'} | t={rec['latency_seconds']:.2f}s"
        )

    df = pd.DataFrame(records)

    ps_models = query_ollama_ps(base_url=resolved_url, timeout_seconds=5.0)
    size_vram = None
    size_total = None
    for entry in ps_models:
        if entry.get("name") == resolved_model or entry.get("model") == resolved_model:
            size_vram = entry.get("size_vram")
            size_total = entry.get("size")
            break
    gpu_used_mib, gpu_total_mib = _read_gpu_vram_mib()

    summary = compute_benchmark_summary(
        df,
        strategy=strategy,
        model_id=resolved_model,
        max_new_tokens=max_new_tokens,
        ollama_version=health.get("version"),
        ollama_size_vram_bytes=size_vram,
        ollama_size_bytes=size_total,
        gpu_used_mib=gpu_used_mib,
        gpu_total_mib=gpu_total_mib,
    )

    if save_predictions_csv is not None:
        save_predictions_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_predictions_csv, index=False)
        print(f"\nSaved predictions CSV: {save_predictions_csv}")
    if save_summary_csv is not None:
        save_summary_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(save_summary_csv, index=False)
        print(f"Saved summary CSV: {save_summary_csv}")

    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 24-question guarded RAG benchmark using local Ollama."
    )
    parser.add_argument(
        "--strategy",
        choices=list(VALID_STRATEGIES),
        default="cross_encoder_top1",
        help="Retrieval strategy (default: cross_encoder_top1).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ollama model tag (defaults to OLLAMA_MODEL or qwen2.5:1.5b-instruct).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Ollama base URL (defaults to OLLAMA_BASE_URL or http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum generated tokens per query (num_predict).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP timeout per request in seconds.",
    )
    args = parser.parse_args()

    _, summary = run_ollama_benchmark(
        strategy=args.strategy,
        model_id=args.model,
        base_url=args.base_url,
        max_new_tokens=args.max_new_tokens,
        timeout_seconds=args.timeout,
    )

    print("\n" + "=" * 65)
    print("OLLAMA BENCHMARK SUMMARY")
    print("=" * 65)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
