"""Run genuine local Qwen LLM-as-a-judge evaluation on the 8 human-graded cases."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm import get_local_llm
from src.llm_judge import (
    DEFAULT_JUDGE_MAX_NEW_TOKENS,
    JUDGE_DIMENSIONS,
    evaluate_answer_with_llm_judge,
)

HUMAN_TEMPLATE_PATH = ROOT / "reports" / "partD_human_judgements_template.csv"
DET_SCORES_PATH = ROOT / "reports" / "partD_judge_scores.csv"
LLM_SCORES_OUT = ROOT / "reports" / "partD_llm_judge_scores.csv"
LLM_SUMMARY_OUT = ROOT / "reports" / "partD_llm_judge_summary.csv"


def run_llm_judge_evaluation(
    *,
    max_new_tokens: int = DEFAULT_JUDGE_MAX_NEW_TOKENS,
    local_files_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the 8 human-graded questions using the local Qwen singleton."""
    human_df = pd.read_csv(HUMAN_TEMPLATE_PATH)
    det_df = pd.read_csv(DET_SCORES_PATH)

    if len(human_df) != 8:
        raise ValueError(
            f"Expected 8 rows in {HUMAN_TEMPLATE_PATH}, found {len(human_df)}."
        )

    human_df["human_accuracy_score"] = pd.to_numeric(
        human_df["human_accuracy_score"], errors="raise"
    ).astype(int)

    det_by_qid = {
        int(row["question_id"]): row
        for _, row in det_df.iterrows()
    }

    loaded = get_local_llm(local_files_only=local_files_only)
    print(
        f"Loaded local LLM judge singleton: {loaded.model_id} "
        f"(load_seconds={loaded.load_seconds:.2f})"
    )

    records: list[dict[str, object]] = []
    for _, row in human_df.iterrows():
        qid = int(row["question_id"])
        det_row = det_by_qid[qid]
        res = evaluate_answer_with_llm_judge(
            question_id=qid,
            question=str(row["question"]),
            expected_doc_id=str(row["expected_doc_id"]),
            expected_policy=str(row["expected_policy"]),
            retrieved_doc_id=str(row["retrieved_doc_id"]),
            retrieved_policy=str(row["retrieved_policy"]),
            assistant_answer=str(row["assistant_answer"]),
            max_new_tokens=max_new_tokens,
            local_files_only=local_files_only,
        )
        if not res.is_genuine_llm or res.used_fallback:
            raise RuntimeError(f"Non-genuine LLM result returned for Q{qid:02d}")

        human_acc = int(row["human_accuracy_score"])
        llm_acc = res.scores["accuracy"].score if res.scores else None
        acc_diff = abs(llm_acc - human_acc) if llm_acc is not None else None

        record: dict[str, object] = {
            "question_id": qid,
            "question": str(row["question"]),
            "expected_doc_id": str(row["expected_doc_id"]),
            "retrieved_doc_id": str(row["retrieved_doc_id"]),
            "model_id": res.model_id,
            "is_genuine_llm": res.is_genuine_llm,
            "used_fallback": res.used_fallback,
            "latency_seconds": round(res.latency_seconds, 4),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "parse_status": res.parse_status,
            "schema_valid": res.schema_valid,
            "human_accuracy_score": human_acc,
            "human_reason": str(row["human_reason"]),
            "det_judge_accuracy_score": int(det_row["accuracy"]),
            "llm_vs_human_accuracy_abs_diff": acc_diff,
            "error": res.error or "",
            "raw_output": res.raw_output,
        }
        for dim in JUDGE_DIMENSIONS:
            if res.scores is not None:
                record[f"llm_{dim}_score"] = res.scores[dim].score
                record[f"llm_{dim}_reason"] = res.scores[dim].reason
            else:
                record[f"llm_{dim}_score"] = None
                record[f"llm_{dim}_reason"] = ""
            record[f"det_judge_{dim}_score"] = int(det_row[dim])

        records.append(record)
        print(
            f"  Q{qid:02d} | valid={res.schema_valid} ({res.parse_status}) | "
            f"llm_acc={llm_acc} vs human_acc={human_acc} | "
            f"t={res.latency_seconds:.2f}s"
        )

    scores_df = pd.DataFrame(records)
    scores_df.to_csv(LLM_SCORES_OUT, index=False)

    summary_rows: list[dict[str, object]] = []
    for dim in JUDGE_DIMENSIONS:
        col = f"llm_{dim}_score"
        valid_vals = pd.to_numeric(scores_df[col], errors="coerce").dropna()
        det_vals = pd.to_numeric(scores_df[f"det_judge_{dim}_score"], errors="coerce")
        valid_mask = scores_df[col].notna()
        det_valid = pd.to_numeric(
            scores_df.loc[valid_mask, f"det_judge_{dim}_score"], errors="coerce"
        )

        det_mae = (
            float((valid_vals - det_valid).abs().mean())
            if len(valid_vals) > 0
            else None
        )
        det_exact = (
            float((valid_vals == det_valid).mean())
            if len(valid_vals) > 0
            else None
        )
        det_within1 = (
            float(((valid_vals - det_valid).abs() <= 1).mean())
            if len(valid_vals) > 0
            else None
        )

        row_sum: dict[str, object] = {
            "dimension": dim,
            "evaluated_count": len(scores_df),
            "valid_count": int(len(valid_vals)),
            "invalid_count": int(len(scores_df) - len(valid_vals)),
            "llm_mean_score": round(float(valid_vals.mean()), 4) if len(valid_vals) else None,
            "llm_min_score": int(valid_vals.min()) if len(valid_vals) else None,
            "llm_max_score": int(valid_vals.max()) if len(valid_vals) else None,
            "det_mean_score_8rows": round(float(det_vals.mean()), 4),
            "llm_vs_det_mae": round(det_mae, 4) if det_mae is not None else None,
            "llm_vs_det_exact_agreement": round(det_exact, 4) if det_exact is not None else None,
            "llm_vs_det_within_1_agreement": round(det_within1, 4) if det_within1 is not None else None,
        }

        if dim == "accuracy":
            human_valid = pd.to_numeric(
                scores_df.loc[valid_mask, "human_accuracy_score"], errors="coerce"
            )
            row_sum["human_scores_available"] = int(len(scores_df))
            row_sum["human_mean_score"] = round(float(scores_df["human_accuracy_score"].mean()), 4)
            if len(valid_vals) > 0:
                abs_err = (valid_vals - human_valid).abs()
                row_sum["llm_vs_human_mae"] = round(float(abs_err.mean()), 4)
                row_sum["llm_vs_human_exact_agreement"] = round(float((abs_err == 0).mean()), 4)
                row_sum["llm_vs_human_within_1_agreement"] = round(float((abs_err <= 1).mean()), 4)
            else:
                row_sum["llm_vs_human_mae"] = None
                row_sum["llm_vs_human_exact_agreement"] = None
                row_sum["llm_vs_human_within_1_agreement"] = None
        else:
            row_sum["human_scores_available"] = 0
            row_sum["human_mean_score"] = None
            row_sum["llm_vs_human_mae"] = None
            row_sum["llm_vs_human_exact_agreement"] = None
            row_sum["llm_vs_human_within_1_agreement"] = None

        summary_rows.append(row_sum)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(LLM_SUMMARY_OUT, index=False)

    print(f"\nSaved LLM judge per-row scores: {LLM_SCORES_OUT.relative_to(ROOT)}")
    print(f"Saved LLM judge summary:        {LLM_SUMMARY_OUT.relative_to(ROOT)}")
    print("\n--- LLM JUDGE SUMMARY (EXPERIMENTAL 0.5B MODEL, 8 ROWS) ---")
    print(summary_df.to_string(index=False))
    return scores_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local Qwen LLM-as-a-judge evaluation on the 8 human-graded answers."
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_JUDGE_MAX_NEW_TOKENS,
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face Hub lookup if model cache is not yet local.",
    )
    args = parser.parse_args()
    run_llm_judge_evaluation(
        max_new_tokens=args.max_new_tokens,
        local_files_only=not args.allow_download,
    )


if __name__ == "__main__":
    main()
