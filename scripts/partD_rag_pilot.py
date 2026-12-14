"""Part D Phase 4.2: Controlled Qwen Grounded RAG Pilot (72 inferences)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm import LLMInferenceError, generate_text, get_local_llm
from src.retrieval import (
    get_collection,
    load_documents,
    load_embedding_model,
    retrieve,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
PILOT_PROMPT_PATH = ROOT / "prompts" / "rag_answer_pilot.txt"
REPORT_DIR = ROOT / "reports"

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANONICAL_REFUSAL = "I don't have information about that. Please contact support."
EXISTING_THRESHOLD = 0.25
RRF_K = 60
TOP_K = 10
MAX_NEW_TOKENS = 96

STRATEGIES = (
    "cross_encoder_top1",
    "cross_encoder_top3",
    "rrf_top3",
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "for", "from", "get", "how", "i", "if", "in", "is",
    "it", "me", "my", "of", "on", "or", "the", "their", "to",
    "was", "what", "when", "where", "which", "who", "with", "you",
    "your",
}

ZPOL_PATTERN = re.compile(r"ZPOL-[A-Z]{2}-\d{2}")
FORM_PATTERN = re.compile(r"\bZF-\d+\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mib() -> tuple[float, float] | None:
    """Return (current_rss_mib, peak_rss_mib) on Windows, or None elsewhere."""
    if os.name != "nt":
        return None
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        return None
    mib = 1024 * 1024
    return (pmc.WorkingSetSize / mib, pmc.PeakWorkingSetSize / mib)


def tokenize(text: str) -> list[str]:
    """Tokenize text using lowercase alphanumeric terms."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_token_f1(text_a: str, text_b: str) -> float:
    """Compute stopword-filtered set token F1 (lexical overlap only)."""
    a_clean = ZPOL_PATTERN.sub(" ", str(text_a))
    b_clean = ZPOL_PATTERN.sub(" ", str(text_b))
    toks_a = {t for t in tokenize(a_clean) if t not in STOPWORDS}
    toks_b = {t for t in tokenize(b_clean) if t not in STOPWORDS}
    if not toks_a or not toks_b:
        return 0.0
    overlap = len(toks_a.intersection(toks_b))
    if overlap == 0:
        return 0.0
    precision = overlap / len(toks_a)
    recall = overlap / len(toks_b)
    return float(2 * precision * recall / (precision + recall))


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = RRF_K
) -> list[str]:
    """Combine ranked document ID lists using RRF with constant k."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)


def load_eval_questions() -> list[dict[str, Any]]:
    """Load the 16 golden + 8 OOS questions in deterministic fixed order."""
    with open(GOLDEN_PATH, encoding="utf-8-sig") as f:
        golden = json.load(f)
    with open(OOS_PATH, encoding="utf-8-sig") as f:
        oos = json.load(f)

    assert len(golden) == 16, f"Expected 16 golden questions, got {len(golden)}"
    assert len(oos) == 8, f"Expected 8 OOS questions, got {len(oos)}"

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(golden, start=1):
        rows.append(
            {
                "question_id": f"Q{idx:02d}",
                "group": "golden",
                "question": str(item["question"]),
                "expected_doc_id": str(item["expected_doc_id"]),
                "should_refuse": False,
            }
        )
    for item in oos:
        rows.append(
            {
                "question_id": str(item["id"]),
                "group": f"oos_{item['type']}",
                "question": str(item["question"]),
                "expected_doc_id": "",
                "should_refuse": True,
            }
        )
    return rows


def build_context_block(
    doc_ids: list[str], documents_by_id: dict[str, dict[str, Any]]
) -> str:
    """Format retrieved policy documents clearly with doc_id and category."""
    lines = []
    for doc_id in doc_ids:
        doc = documents_by_id[doc_id]
        lines.append(f"[{doc_id}] (Category: {doc['category']}): {doc['text']}")
    return "\n".join(lines)


def format_pilot_prompt(
    template: str, context: str, question: str
) -> str:
    """Format prompt safely without calling str.format on arbitrary text."""
    return template.replace("{context}", context, 1).replace(
        "{question}", question, 1
    )


def extract_cited_ids(text: str) -> list[str]:
    """Return unique ZPOL document IDs cited in text, preserving order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in ZPOL_PATTERN.findall(str(text)):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def detect_refusal(text: str) -> tuple[bool, bool]:
    """Return (exact_canonical_refusal, refusal_detected)."""
    cleaned = " ".join(str(text).strip().split())
    exact = cleaned == CANONICAL_REFUSAL
    lowered = cleaned.lower()
    refusal_phrases = (
        "i don't have information about that",
        "i do not have information about that",
        "i don't know",
        "i do not know",
        "not mentioned in the context",
        "not provided in the context",
        "not contain sufficient evidence",
        "no information about that",
        "cannot answer based on",
    )
    detected = exact or any(phrase in lowered for phrase in refusal_phrases)
    return exact, detected


def extract_numeric_or_form_tokens(text: str) -> set[str]:
    """Extract normalized numbers and form codes, excluding ZPOL IDs."""
    without_ids = ZPOL_PATTERN.sub(" ", str(text))
    tokens: set[str] = set()
    for form in FORM_PATTERN.findall(without_ids):
        tokens.add(form.upper())
    without_forms = FORM_PATTERN.sub(" ", without_ids)
    for num in NUMBER_PATTERN.findall(without_forms):
        normalized = num.replace(",", "")
        tokens.add(normalized)
    return tokens


def find_unsupported_claims(
    answer_text: str, context_text: str
) -> list[str]:
    """Return numeric/form tokens present in answer_text but absent from context."""
    answer_tokens = extract_numeric_or_form_tokens(answer_text)
    context_tokens = extract_numeric_or_form_tokens(context_text)
    return sorted(answer_tokens - context_tokens)


def retrieve_all_strategies(
    questions: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run existing Dense + BM25 + RRF + CrossEncoder once per question."""
    documents = load_documents()
    documents_by_id = {doc["doc_id"]: doc for doc in documents}
    _, collection = get_collection()
    assert collection.count() == len(documents), (
        f"Chroma count {collection.count()} != {len(documents)}"
    )

    bm25_corpus = [
        tokenize(f"{doc['doc_id']}: {doc['text']}") for doc in documents
    ]
    bm25 = BM25Okapi(bm25_corpus)

    embedding_model = load_embedding_model()
    pre_retrieved: dict[str, dict[str, Any]] = {}

    for q in questions:
        question = q["question"]
        dense_results = retrieve(
            question=question,
            model=embedding_model,
            collection=collection,
            top_k=TOP_K,
        )
        dense_ids = [item["doc_id"] for item in dense_results]
        max_dense_sim = max(
            (float(item["similarity"]) for item in dense_results),
            default=0.0,
        )

        query_tokens = tokenize(question)
        bm25_scores = bm25.get_scores(query_tokens)
        bm25_order = np.argsort(bm25_scores)[::-1]
        positive_bm25 = [
            documents[int(i)]["doc_id"]
            for i in bm25_order
            if bm25_scores[int(i)] > 0
        ][:TOP_K]

        rrf_ids = reciprocal_rank_fusion([dense_ids, positive_bm25], k=RRF_K)[:TOP_K]
        pre_retrieved[q["question_id"]] = {
            "dense_ids": dense_ids,
            "bm25_ids": positive_bm25,
            "rrf_ids": rrf_ids,
            "max_dense_similarity": float(max_dense_sim),
            "dense_similarity_by_id": {
                item["doc_id"]: float(item["similarity"])
                for item in dense_results
            },
        }

    del embedding_model
    gc.collect()

    cross_encoder = CrossEncoder(CROSS_ENCODER_NAME, device="cpu")
    for q in questions:
        qid = q["question_id"]
        rrf_ids = pre_retrieved[qid]["rrf_ids"]
        pairs = [
            (q["question"], f"{doc_id}: {documents_by_id[doc_id]['text']}")
            for doc_id in rrf_ids
        ]
        scores = cross_encoder.predict(pairs, show_progress_bar=False)
        reranked = sorted(
            zip(rrf_ids, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        reranked_ids = [doc_id for doc_id, _ in reranked]
        pre_retrieved[qid]["reranked_ids"] = reranked_ids
        pre_retrieved[qid]["strategies"] = {
            "cross_encoder_top1": reranked_ids[:1],
            "cross_encoder_top3": reranked_ids[:3],
            "rrf_top3": rrf_ids[:3],
        }

    del cross_encoder
    gc.collect()
    return pre_retrieved, documents_by_id


def parse_generated_answer(raw_output: str) -> str:
    """Normalize whitespace cleanly while preserving generated text."""
    return " ".join(str(raw_output).strip().split())


def compute_human_review_flags(
    *,
    group: str,
    should_refuse: bool,
    model_refused: bool,
    expected_doc_id: str,
    retrieved_ids: list[str],
    valid_cited_ids: list[str],
    fabricated_cited_ids: list[str],
    unsupported_claims: list[str],
    lexical_expected_f1: float | None,
) -> tuple[bool, str]:
    """Identify rows requiring semantic human review and explain why."""
    reasons: list[str] = []
    if should_refuse and not model_refused:
        reasons.append(f"missed_refusal_on_{group}")
    if (not should_refuse) and model_refused:
        reasons.append("false_refusal_on_golden")
    if (not should_refuse) and expected_doc_id not in retrieved_ids:
        reasons.append("expected_policy_absent_from_context")
    if (not model_refused) and not valid_cited_ids:
        reasons.append("missing_valid_citation")
    if fabricated_cited_ids:
        reasons.append("fabricated_citation_id")
    if (
        (not should_refuse)
        and (not model_refused)
        and expected_doc_id in retrieved_ids
        and expected_doc_id not in valid_cited_ids
    ):
        reasons.append("expected_policy_in_context_but_not_cited")
    if unsupported_claims:
        reasons.append("unsupported_numeric_or_form_token")
    if (
        (not should_refuse)
        and (not model_refused)
        and lexical_expected_f1 is not None
        and lexical_expected_f1 < 0.40
    ):
        reasons.append("low_lexical_overlap_with_expected_policy")
    return bool(reasons), "; ".join(reasons) if reasons else "clean_automated_checks"


def run_pilot() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Execute the controlled 72-call Qwen RAG pilot and save CSV outputs."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_template = PILOT_PROMPT_PATH.read_text(encoding="utf-8")
    assert "{context}" in prompt_template and "{question}" in prompt_template

    questions = load_eval_questions()
    pre_retrieved, documents_by_id = retrieve_all_strategies(questions)

    loaded_llm = get_local_llm(local_files_only=True)
    print(
        f"Loaded local LLM singleton: {loaded_llm.model_id} "
        f"(load_seconds={loaded_llm.load_seconds:.2f})"
    )

    rows: list[dict[str, Any]] = []
    eval_t0 = time.perf_counter()

    for strategy in STRATEGIES:
        print(f"\n=== STRATEGY: {strategy} ===")
        for q in questions:
            qid = q["question_id"]
            ret = pre_retrieved[qid]
            retrieved_ids: list[str] = ret["strategies"][strategy]
            context = build_context_block(retrieved_ids, documents_by_id)
            formatted_prompt = format_pilot_prompt(
                prompt_template, context, q["question"]
            )

            llm_res = generate_text(
                formatted_prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                local_files_only=True,
                allow_fallback=False,
                use_fallback=False,
            )

            assert llm_res.used_fallback is False, (
                f"Fallback triggered on {qid}/{strategy}"
            )
            assert llm_res.is_genuine_llm is True, (
                f"Non-LLM result on {qid}/{strategy}"
            )

            parsed_answer = parse_generated_answer(llm_res.text)
            exact_refusal, model_refused = detect_refusal(parsed_answer)
            cited_ids = extract_cited_ids(parsed_answer)
            retrieved_set = set(retrieved_ids)
            valid_cited = [cid for cid in cited_ids if cid in retrieved_set]
            fabricated_cited = [cid for cid in cited_ids if cid not in retrieved_set]

            # Sources returned for an answer match only valid citations used.
            returned_sources = [] if model_refused else valid_cited
            sources_match_used = (returned_sources == valid_cited) and (
                len(fabricated_cited) == 0
            )

            unsupported_claims = (
                []
                if model_refused
                else find_unsupported_claims(parsed_answer, context)
            )
            expected_doc_id = q["expected_doc_id"]
            should_refuse = bool(q["should_refuse"])
            expected_in_ctx = (
                None if should_refuse else (expected_doc_id in retrieved_set)
            )
            expected_cited = (
                None if should_refuse else (expected_doc_id in valid_cited)
            )
            expected_text = (
                documents_by_id[expected_doc_id]["text"]
                if expected_doc_id
                else ""
            )
            lex_ctx_f1 = (
                None
                if model_refused
                else round(content_token_f1(parsed_answer, context), 4)
            )
            lex_exp_f1 = (
                None
                if (should_refuse or model_refused)
                else round(content_token_f1(parsed_answer, expected_text), 4)
            )

            existing_thresh_decision = (
                "answer"
                if ret["max_dense_similarity"] >= EXISTING_THRESHOLD
                else "refuse"
            )
            existing_thresh_ok = (
                (existing_thresh_decision == "refuse")
                if should_refuse
                else (existing_thresh_decision == "answer")
            )
            refusal_appropriate = model_refused == should_refuse

            review_flag, review_reason = compute_human_review_flags(
                group=q["group"],
                should_refuse=should_refuse,
                model_refused=model_refused,
                expected_doc_id=expected_doc_id,
                retrieved_ids=retrieved_ids,
                valid_cited_ids=valid_cited,
                fabricated_cited_ids=fabricated_cited,
                unsupported_claims=unsupported_claims,
                lexical_expected_f1=lex_exp_f1,
            )

            rows.append(
                {
                    "strategy": strategy,
                    "question_id": qid,
                    "group": q["group"],
                    "question": q["question"],
                    "expected_doc_id": expected_doc_id,
                    "should_refuse": should_refuse,
                    "retrieved_doc_ids": " | ".join(retrieved_ids),
                    "expected_doc_in_context": expected_in_ctx,
                    "max_dense_similarity": round(
                        ret["max_dense_similarity"], 6
                    ),
                    "existing_threshold_decision": existing_thresh_decision,
                    "existing_threshold_appropriate": existing_thresh_ok,
                    "model_id": llm_res.model_id,
                    "used_fallback": llm_res.used_fallback,
                    "is_genuine_llm": llm_res.is_genuine_llm,
                    "input_tokens": llm_res.input_tokens,
                    "output_tokens": llm_res.output_tokens,
                    "latency_seconds": round(llm_res.latency_seconds, 6),
                    "raw_output": llm_res.text,
                    "parsed_answer": parsed_answer,
                    "exact_canonical_refusal": exact_refusal,
                    "model_refused": model_refused,
                    "refusal_appropriate": refusal_appropriate,
                    "cited_ids": " | ".join(cited_ids),
                    "valid_cited_ids": " | ".join(valid_cited),
                    "fabricated_cited_ids": " | ".join(fabricated_cited),
                    "all_citations_valid": (len(fabricated_cited) == 0)
                    and (model_refused or len(valid_cited) > 0),
                    "expected_doc_cited": expected_cited,
                    "returned_source_ids": " | ".join(returned_sources),
                    "sources_match_used_citations": sources_match_used,
                    "unsupported_claims": " | ".join(unsupported_claims),
                    "has_unsupported_claim": len(unsupported_claims) > 0,
                    "lexical_context_token_f1": lex_ctx_f1,
                    "lexical_expected_token_f1": lex_exp_f1,
                    "human_review_flag": review_flag,
                    "human_review_reason": review_reason,
                }
            )
            print(
                f"  {qid} ({q['group']}) | refused={str(model_refused):<5} | "
                f"cites={valid_cited} | fab={fabricated_cited} | "
                f"unsup={unsupported_claims} | t={llm_res.latency_seconds:.2f}s"
            )

    total_eval_seconds = time.perf_counter() - eval_t0
    assert len(rows) == len(STRATEGIES) * len(questions) == 72, (
        f"Expected 72 pilot rows, got {len(rows)}"
    )

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(
        REPORT_DIR / "partD_rag_pilot_predictions.csv",
        index=False,
    )

    summary_rows = []
    for strategy in STRATEGIES:
        sub = pred_df[pred_df["strategy"] == strategy]
        golden = sub[sub["group"] == "golden"]
        oos = sub[sub["should_refuse"]]
        near_oos = sub[sub["group"] == "oos_near"]
        far_oos = sub[sub["group"] == "oos_far"]
        non_refused_golden = golden[~golden["model_refused"]]

        summary_rows.append(
            {
                "strategy": strategy,
                "total_questions": int(len(sub)),
                "genuine_llm_count": int(sub["is_genuine_llm"].sum()),
                "fallback_count": int(sub["used_fallback"].sum()),
                "golden_expected_in_context": int(
                    golden["expected_doc_in_context"].astype(bool).sum()
                ),
                "golden_answered_non_refusal": int(
                    (~golden["model_refused"]).sum()
                ),
                "golden_expected_doc_cited": int(
                    golden["expected_doc_cited"].fillna(False).astype(bool).sum()
                ),
                "golden_mean_lexical_expected_f1": round(
                    float(
                        golden["lexical_expected_token_f1"].fillna(0.0).mean()
                    ),
                    4,
                ),
                "oos_refused_total": int(oos["model_refused"].sum()),
                "near_oos_refused": int(near_oos["model_refused"].sum()),
                "far_oos_refused": int(far_oos["model_refused"].sum()),
                "appropriate_refusal_rate": round(
                    float(sub["refusal_appropriate"].mean()), 4
                ),
                "all_citations_valid_count": int(
                    sub["all_citations_valid"].sum()
                ),
                "fabricated_citation_rows": int(
                    (sub["fabricated_cited_ids"] != "").sum()
                ),
                "non_refused_golden_missing_citation": int(
                    (non_refused_golden["valid_cited_ids"] == "").sum()
                ),
                "unsupported_numeric_claim_rows": int(
                    sub["has_unsupported_claim"].sum()
                ),
                "human_review_flagged_rows": int(
                    sub["human_review_flag"].sum()
                ),
                "mean_latency_seconds": round(
                    float(sub["latency_seconds"].mean()), 4
                ),
                "median_latency_seconds": round(
                    float(sub["latency_seconds"].median()), 4
                ),
                "total_latency_seconds": round(
                    float(sub["latency_seconds"].sum()), 4
                ),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        REPORT_DIR / "partD_rag_pilot_summary.csv",
        index=False,
    )

    mem_mib = get_memory_mib()
    runtime_info = {
        "model_id": loaded_llm.model_id,
        "load_seconds": round(loaded_llm.load_seconds, 2),
        "total_eval_seconds": round(total_eval_seconds, 2),
        "total_calls": len(rows),
        "memory_mib": mem_mib,
    }
    return pred_df, summary_df, runtime_info


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a Markdown table without optional tabulate."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(row[c]).replace("\n", " ") for c in cols) + " |"
        for _, row in df.iterrows()
    ]
    return "\n".join([header, sep, *rows])


def write_initial_report(
    pred_df: pd.DataFrame, summary_df: pd.DataFrame, runtime_info: dict[str, Any]
) -> None:
    """Write initial quantitative summary report (to be expanded after audit)."""
    report_path = REPORT_DIR / "partD_rag_pilot_analysis.md"
    mem = runtime_info.get("memory_mib")
    mem_str = (
        f"{mem[0]:.1f} MiB current RSS / {mem[1]:.1f} MiB peak RSS"
        if mem
        else "Unavailable on non-Windows host"
    )
    flagged = pred_df[pred_df["human_review_flag"]][
        [
            "strategy",
            "question_id",
            "group",
            "expected_doc_id",
            "retrieved_doc_ids",
            "model_refused",
            "valid_cited_ids",
            "fabricated_cited_ids",
            "unsupported_claims",
            "human_review_reason",
        ]
    ]
    lines = [
        "# Part D Phase 4.2 — Controlled Qwen Grounded RAG Pilot",
        "",
        "## 1. Pilot Configuration and Provenance",
        "",
        f"- **Model:** `{runtime_info['model_id']}` (CPU `torch.float32`, greedy `do_sample=False`, `max_new_tokens={MAX_NEW_TOKENS}`)",
        f"- **Total inferences:** `{runtime_info['total_calls']}` (24 questions x 3 strategies)",
        f"- **Fallback used:** `0` (`all is_genuine_llm=True`)",
        f"- **Model load time:** `{runtime_info['load_seconds']:.2f}s`",
        f"- **Total generation time:** `{runtime_info['total_eval_seconds']:.2f}s`",
        f"- **Process memory:** {mem_str}",
        "",
        "## 2. Strategy Comparison Summary (Automated Checks)",
        "",
        _df_to_markdown(summary_df),
        "",
        "## 3. Flagged Rows for Semantic Review",
        "",
        _df_to_markdown(flagged),
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    pred_df, summary_df, runtime_info = run_pilot()
    write_initial_report(pred_df, summary_df, runtime_info)
    print("\n=== SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\nRuntime info:", runtime_info)


if __name__ == "__main__":
    main()
