from scripts.partD_rag_pilot import (
    CANONICAL_REFUSAL,
    STRATEGIES,
    build_context_block,
    compute_human_review_flags,
    content_token_f1,
    detect_refusal,
    extract_cited_ids,
    find_unsupported_claims,
    format_pilot_prompt,
    load_eval_questions,
    reciprocal_rank_fusion,
)


def test_load_eval_questions_counts_and_groups():
    rows = load_eval_questions()
    assert len(rows) == 24
    assert sum(not r["should_refuse"] for r in rows) == 16
    assert sum(r["group"] == "oos_near" for r in rows) == 4
    assert sum(r["group"] == "oos_far" for r in rows) == 4


def test_strategies_and_rrf_preserve_ranking_order():
    assert STRATEGIES == ("cross_encoder_top1", "cross_encoder_top3", "rrf_top3")
    fused = reciprocal_rank_fusion(
        [["ZPOL-RF-01", "ZPOL-DL-01"], ["ZPOL-DL-01", "ZPOL-PY-01"]],
        k=60,
    )
    assert fused[0] == "ZPOL-DL-01"


def test_context_and_prompt_formatting_preserves_braces():
    docs = {
        "ZPOL-RF-01": {"doc_id": "ZPOL-RF-01", "category": "RF", "text": "Refund within 24 hours."},
        "ZPOL-PY-01": {"doc_id": "ZPOL-PY-01", "category": "PY", "text": "Reversed within 3 working days."},
    }
    ctx = build_context_block(["ZPOL-RF-01", "ZPOL-PY-01"], docs)
    assert "[ZPOL-RF-01] (Category: RF): Refund within 24 hours." in ctx
    assert "[ZPOL-PY-01] (Category: PY): Reversed within 3 working days." in ctx

    prompt = format_pilot_prompt(
        "Ctx:\n{context}\nQ: {question}\nA:",
        ctx,
        "Can I use {braces} in my question?",
    )
    assert "Can I use {braces} in my question?" in prompt
    assert "{context}" not in prompt and "{question}" not in prompt


def test_citation_extraction_and_fabricated_detection():
    answer = "Delay credit applies after 30 minutes [ZPOL-DL-01], not [ZPOL-XX-99] or [ZPOL-DL-01]."
    cites = extract_cited_ids(answer)
    assert cites == ["ZPOL-DL-01", "ZPOL-XX-99"]


def test_refusal_detection_canonical_and_paraphrased():
    exact, detected = detect_refusal(CANONICAL_REFUSAL)
    assert exact is True and detected is True

    exact2, detected2 = detect_refusal("I do not know because the context does not mention birthdays.")
    assert exact2 is False and detected2 is True

    exact3, detected3 = detect_refusal("Refunds take 5 to 7 working days [ZPOL-RF-02].")
    assert exact3 is False and detected3 is False


def test_unsupported_numeric_claims_ignore_zpol_ids():
    context = "[ZPOL-PY-02] (Category: PY): Cash on delivery is not available for orders above INR 3,000."
    supported_answer = "Orders above INR 3,000 cannot use cash on delivery [ZPOL-PY-02]."
    assert find_unsupported_claims(supported_answer, context) == []

    hallucinated_answer = "Orders above INR 5,000 receive a 10 percent discount after 48 hours [ZPOL-PY-02]."
    assert find_unsupported_claims(hallucinated_answer, context) == ["10", "48", "5000"]


def test_human_review_flags_catch_missed_refusals_and_missing_citations():
    flagged, reason = compute_human_review_flags(
        group="oos_near",
        should_refuse=True,
        model_refused=False,
        expected_doc_id="",
        retrieved_ids=["ZPOL-PY-02"],
        valid_cited_ids=[],
        fabricated_cited_ids=["ZPOL-ZZ-01"],
        unsupported_claims=["5000"],
        lexical_expected_f1=None,
    )
    assert flagged is True
    assert "missed_refusal_on_oos_near" in reason
    assert "missing_valid_citation" in reason
    assert "fabricated_citation_id" in reason
    assert "unsupported_numeric_or_form_token" in reason

    assert content_token_f1("INR 75 delay credit", "delay credit of INR 75") == 1.0
