"""Experimental offline guarded RAG retrieval, generation, and safe handling."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Callable, Literal

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.llm import LLMInferenceError, LLMResult, generate_text
from src.rag_verifier import CANONICAL_REFUSAL, VerificationResult, verify_grounded_answer
from src.retrieval import (
    get_collection,
    load_documents,
    load_embedding_model,
    retrieve,
)

ROOT = Path(__file__).resolve().parents[1]
GUARDED_PROMPT_PATH = ROOT / "prompts" / "rag_answer_guarded.txt"

RetrievalStrategy = Literal[
    "cross_encoder_top1",
    "cross_encoder_top3",
    "rrf_top3",
]

VALID_STRATEGIES: tuple[RetrievalStrategy, ...] = (
    "cross_encoder_top1",
    "cross_encoder_top3",
    "rrf_top3",
)

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
TOP_K = 10
DEFAULT_MAX_NEW_TOKENS = 160
REQUIRED_JSON_KEYS = {"answer", "citations", "abstained", "abstention_reason"}
BRACKETED_ZPOL_PATTERN = re.compile(r"^\[(ZPOL-[A-Z]{2}-\d{2})\]$")


@dataclass(frozen=True)
class RetrievalContext:
    """Ranked retrieved context bundle for one query and strategy."""

    question: str
    strategy: RetrievalStrategy
    retrieved_docs: list[dict[str, Any]]
    max_dense_similarity: float
    dense_ids: list[str]
    bm25_ids: list[str]
    rrf_ids: list[str]
    reranked_ids: list[str]
    context_text: str


@dataclass(frozen=True)
class ParsedGeneration:
    """Validated structured output parsed from raw LLM JSON."""

    answer: str
    citations: list[str]
    abstained: bool
    abstention_reason: str | None
    parse_error: str | None = None


@dataclass(frozen=True)
class GuardedRAGResponse:
    """Complete safe response separating customer output from diagnostics."""

    # Customer-facing fields
    final_answer: str
    final_citations: list[str]
    final_abstained: bool
    # Provenance & verification diagnostics (internal only)
    abstention_reason: str | None
    strategy: RetrievalStrategy
    retrieved_doc_ids: list[str]
    max_dense_similarity: float
    model_id: str
    raw_output: str
    parsed_answer: str
    parsed_citations: list[str]
    parsed_abstained: bool
    verification: VerificationResult
    is_genuine_llm: bool
    used_fallback: bool
    latency_seconds: float
    input_tokens: int | None
    output_tokens: int | None
    generation_error: str | None = None


def tokenize(text: str) -> list[str]:
    """Tokenize text using lowercase alphanumeric terms."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = RRF_K
) -> list[str]:
    """Combine ranked document ID lists using RRF with constant k."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)


def build_context_text(docs: list[dict[str, Any]]) -> str:
    """Format supplied policy documents cleanly with ID and category."""
    return "\n".join(
        f"[{doc['doc_id']}] (Category: {doc['category']}): {doc['text']}"
        for doc in docs
    )


def format_guarded_prompt(
    template: str, context: str, question: str
) -> str:
    """Safely format prompt placeholders without using str.format()."""
    if "{context}" not in template or "{question}" not in template:
        raise ValueError("Prompt template must contain {context} and {question}.")
    return template.replace("{context}", context, 1).replace(
        "{question}", question, 1
    )


def _strip_outer_json_fence(raw_output: str) -> str:
    """Strip outer Markdown ```json / ``` fence when entire reply is fenced."""
    stripped = str(raw_output).strip()
    if len(stripped) < 6 or not (
        stripped.startswith("```") and stripped.endswith("```")
    ):
        return stripped
    after_open = stripped[3:-3]
    lower = after_open.lower()
    if lower.startswith("json") and (
        len(after_open) == 4 or after_open[4].isspace() or after_open[4] == "{"
    ):
        inner = after_open[4:].strip()
    elif after_open and (after_open[0].isspace() or after_open[0] == "{"):
        inner = after_open.strip()
    else:
        return stripped
    if not inner or "```" in inner:
        return stripped
    return inner


def parse_guarded_json(raw_output: str) -> ParsedGeneration:
    """Parse and schema-validate raw JSON model output strictly."""
    if not isinstance(raw_output, str) or not raw_output.strip():
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="empty_model_output",
            parse_error="empty_model_output",
        )

    candidate = _strip_outer_json_fence(raw_output)
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError) as exc:
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="malformed_json",
            parse_error=f"malformed_json:{exc.msg}",
        )

    if not isinstance(parsed, dict):
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="non_object_json",
            parse_error="non_object_json",
        )

    keys = set(parsed.keys())
    if keys != REQUIRED_JSON_KEYS:
        missing = sorted(REQUIRED_JSON_KEYS - keys)
        extra = sorted(keys - REQUIRED_JSON_KEYS)
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="invalid_json_schema",
            parse_error=f"invalid_keys:missing={missing},extra={extra}",
        )

    answer = parsed["answer"]
    citations = parsed["citations"]
    abstained = parsed["abstained"]
    abstention_reason = parsed["abstention_reason"]

    if not isinstance(answer, str):
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="invalid_answer_type",
            parse_error="answer_not_string",
        )

    if not isinstance(citations, list) or not all(
        isinstance(c, str) for c in citations
    ):
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="invalid_citations_type",
            parse_error="citations_not_list_of_strings",
        )

    if not isinstance(abstained, bool):
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="invalid_abstained_type",
            parse_error="abstained_not_boolean",
        )

    if abstention_reason is not None and not isinstance(abstention_reason, str):
        return ParsedGeneration(
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="invalid_abstention_reason_type",
            parse_error="abstention_reason_invalid_type",
        )

    clean_answer = " ".join(answer.strip().split())
    clean_citations: list[str] = []
    for raw_citation in citations:
        stripped_citation = raw_citation.strip()
        bracket_match = BRACKETED_ZPOL_PATTERN.match(stripped_citation)
        clean_citations.append(
            bracket_match.group(1) if bracket_match else stripped_citation
        )

    return ParsedGeneration(
        answer=clean_answer,
        citations=clean_citations,
        abstained=abstained,
        abstention_reason=(
            abstention_reason.strip() if isinstance(abstention_reason, str) else None
        ),
        parse_error=None,
    )


class SupportContextRetriever:
    """
    Reusable retrieval interface wrapping existing Part D retrieval components.

    Preserves exact embedding, ChromaDB, BM25, RRF (k=60), and cross-encoder
    algorithms while exposing configurable context selection.
    """

    def __init__(self, *, load_reranker: bool = True) -> None:
        self.documents = load_documents()
        self.documents_by_id = {doc["doc_id"]: doc for doc in self.documents}
        self.corpus_doc_ids = set(self.documents_by_id.keys())
        _, self.collection = get_collection()
        if self.collection.count() != len(self.documents):
            raise RuntimeError(
                f"Chroma count {self.collection.count()} != {len(self.documents)}"
            )
        self.embedding_model = load_embedding_model()
        bm25_corpus = [
            tokenize(f"{doc['doc_id']}: {doc['text']}")
            for doc in self.documents
        ]
        self.bm25 = BM25Okapi(bm25_corpus)
        self.cross_encoder = (
            CrossEncoder(CROSS_ENCODER_NAME, device="cpu")
            if load_reranker
            else None
        )

    def retrieve_context(
        self,
        question: str,
        strategy: RetrievalStrategy = "cross_encoder_top1",
    ) -> RetrievalContext:
        """Retrieve ranked context documents according to the chosen strategy."""
        if strategy not in VALID_STRATEGIES:
            raise ValueError(f"Unsupported retrieval strategy: {strategy}")

        dense_results = retrieve(
            question=question,
            model=self.embedding_model,
            collection=self.collection,
            top_k=TOP_K,
        )
        dense_ids = [item["doc_id"] for item in dense_results]
        dense_sim_by_id = {
            item["doc_id"]: float(item["similarity"]) for item in dense_results
        }
        max_dense_sim = max(dense_sim_by_id.values(), default=0.0)

        query_tokens = tokenize(question)
        bm25_scores = self.bm25.get_scores(query_tokens)
        positive_indices = [
            i for i, score in enumerate(bm25_scores) if score > 0
        ]
        # Python Timsort preserves corpus order on exact ties (matches Task 3).
        positive_indices.sort(key=lambda i: float(bm25_scores[i]), reverse=True)
        bm25_ids = [self.documents[i]["doc_id"] for i in positive_indices[:TOP_K]]

        rrf_ids = reciprocal_rank_fusion([dense_ids, bm25_ids], k=RRF_K)[:TOP_K]
        rrf_rank_map = {doc_id: idx for idx, doc_id in enumerate(rrf_ids, start=1)}

        reranked_ids: list[str] = []
        rerank_score_map: dict[str, float] = {}
        rerank_rank_map: dict[str, int] = {}

        if strategy in ("cross_encoder_top1", "cross_encoder_top3"):
            if self.cross_encoder is None:
                self.cross_encoder = CrossEncoder(
                    CROSS_ENCODER_NAME, device="cpu"
                )
            pairs = [
                (question, f"{doc_id}: {self.documents_by_id[doc_id]['text']}")
                for doc_id in rrf_ids
            ]
            scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
            reranked = sorted(
                zip(rrf_ids, scores),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            reranked_ids = [doc_id for doc_id, _ in reranked]
            rerank_score_map = {
                doc_id: float(score) for doc_id, score in reranked
            }
            rerank_rank_map = {
                doc_id: idx for idx, doc_id in enumerate(reranked_ids, start=1)
            }

        if strategy == "cross_encoder_top1":
            selected_ids = reranked_ids[:1]
        elif strategy == "cross_encoder_top3":
            selected_ids = reranked_ids[:3]
        else:
            selected_ids = rrf_ids[:3]

        retrieved_docs = [
            {
                "doc_id": doc_id,
                "category": self.documents_by_id[doc_id]["category"],
                "text": self.documents_by_id[doc_id]["text"],
                "dense_similarity": dense_sim_by_id.get(doc_id),
                "rrf_rank": rrf_rank_map.get(doc_id),
                "rerank_rank": rerank_rank_map.get(doc_id),
                "rerank_score": rerank_score_map.get(doc_id),
            }
            for doc_id in selected_ids
        ]

        return RetrievalContext(
            question=question,
            strategy=strategy,
            retrieved_docs=retrieved_docs,
            max_dense_similarity=float(max_dense_sim),
            dense_ids=dense_ids,
            bm25_ids=bm25_ids,
            rrf_ids=rrf_ids,
            reranked_ids=reranked_ids,
            context_text=build_context_text(retrieved_docs),
        )


def answer_with_guarded_rag(
    question: str,
    retrieval_context: RetrievalContext,
    *,
    corpus_doc_ids: set[str] | None = None,
    prompt_path: Path = GUARDED_PROMPT_PATH,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    local_files_only: bool = True,
    generate_fn: Callable[..., LLMResult] | None = None,
) -> GuardedRAGResponse:
    """
    Generate a structured answer using genuine LLM inference and verify it.

    Never falls back silently to deterministic/extractive text; failures,
    invalid JSON, rejections, and MANUAL_REVIEW_REQUIRED statuses all resolve
    safely to CANONICAL_REFUSAL.
    """
    template = prompt_path.read_text(encoding="utf-8")
    formatted_prompt = format_guarded_prompt(
        template,
        retrieval_context.context_text,
        question,
    )
    retrieved_ids = [d["doc_id"] for d in retrieval_context.retrieved_docs]

    try:
        if generate_fn is not None:
            llm_res = generate_fn(
                formatted_prompt,
                max_new_tokens=max_new_tokens,
            )
        else:
            llm_res = generate_text(
                formatted_prompt,
                max_new_tokens=max_new_tokens,
                local_files_only=local_files_only,
                allow_fallback=False,
                use_fallback=False,
            )
    except (LLMInferenceError, Exception) as exc:
        verification = verify_grounded_answer(
            question=question,
            answer="",
            citations=[],
            abstained=True,
            abstention_reason="model_inference_failed",
            supplied_context_docs=retrieval_context.retrieved_docs,
            corpus_doc_ids=corpus_doc_ids,
            generation_error=str(exc),
        )
        return GuardedRAGResponse(
            final_answer=CANONICAL_REFUSAL,
            final_citations=[],
            final_abstained=True,
            abstention_reason=f"generation_failed:{exc}",
            strategy=retrieval_context.strategy,
            retrieved_doc_ids=retrieved_ids,
            max_dense_similarity=retrieval_context.max_dense_similarity,
            model_id="none",
            raw_output="",
            parsed_answer="",
            parsed_citations=[],
            parsed_abstained=True,
            verification=verification,
            is_genuine_llm=False,
            used_fallback=False,
            latency_seconds=0.0,
            input_tokens=None,
            output_tokens=None,
            generation_error=str(exc),
        )

    if llm_res.used_fallback or not llm_res.is_genuine_llm:
        raise LLMInferenceError(
            "Guarded RAG prototype must not accept fallback output as genuine LLM output."
        )

    parsed = parse_guarded_json(llm_res.text)
    verification = verify_grounded_answer(
        question=question,
        answer=parsed.answer,
        citations=parsed.citations,
        abstained=parsed.abstained,
        abstention_reason=parsed.abstention_reason,
        supplied_context_docs=retrieval_context.retrieved_docs,
        corpus_doc_ids=corpus_doc_ids,
        parse_error=parsed.parse_error,
    )

    if verification.passed and not parsed.abstained:
        final_answer = parsed.answer
        final_citations = list(parsed.citations)
        final_abstained = False
        final_reason = None
    elif parsed.abstained and verification.passed:
        final_answer = CANONICAL_REFUSAL
        final_citations = []
        final_abstained = True
        final_reason = parsed.abstention_reason or "model_abstained_insufficient_evidence"
    else:
        final_answer = CANONICAL_REFUSAL
        final_citations = []
        final_abstained = True
        final_reason = (
            "; ".join(verification.rejection_reasons)
            or parsed.abstention_reason
            or verification.verification_status
        )

    return GuardedRAGResponse(
        final_answer=final_answer,
        final_citations=final_citations,
        final_abstained=final_abstained,
        abstention_reason=final_reason,
        strategy=retrieval_context.strategy,
        retrieved_doc_ids=retrieved_ids,
        max_dense_similarity=retrieval_context.max_dense_similarity,
        model_id=llm_res.model_id,
        raw_output=llm_res.text,
        parsed_answer=parsed.answer,
        parsed_citations=parsed.citations,
        parsed_abstained=parsed.abstained,
        verification=verification,
        is_genuine_llm=llm_res.is_genuine_llm,
        used_fallback=llm_res.used_fallback,
        latency_seconds=llm_res.latency_seconds,
        input_tokens=llm_res.input_tokens,
        output_tokens=llm_res.output_tokens,
        generation_error=None,
    )
